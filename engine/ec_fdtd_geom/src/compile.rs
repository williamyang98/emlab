//! Compiles a [`GeometryScene`] (geometry plus semantic features) into an `ec_fdtd_3d`
//! [`DiscreteScene`],
//! and attaches its sources and probes to a running [`Simulation`].
//!
//! ```ignore
//! let compiled = CompiledScene::compile(&scene, &mesh_config, &CompileConfig::default())?;
//! let mut sim = compiled.setup.bake_simulation(stream)?;
//! let attached = compiled.attach(&mut sim)?;
//! let port = attached.port(port_handle).unwrap();
//! sim.update_source(port.source.unwrap(), port.source_value(v_open));
//! ```
//!
//! # How features lower
//!
//! | Feature | DiscreteScene (CPU) | Attached at runtime |
//! |---|---|---|
//! | `Port` | a resistor of `impedance_ohms` across its edges | a current source on the same edges (a Norton source, if excited), a voltage probe and a current probe |
//! | `LumpedLoad` | an R/C/L element across its edges | — |
//! | `Excitation` | — | a current source on its edges |
//! | `Observable::Field` | — | a probe on the edges (electric) or faces (magnetic) in the region |
//! | `Observable::Voltage` | — | a mean edge-voltage probe scaled by the path length in cells |
//! | `Observable::Current` | — | an edge-current probe on the one or two cell layers either side of the surface |
//! | `Observable::FarField` | — | an NTFF Huygens-box probe |
//!
//! A current source adds the same value to every edge in its block, so a block `N` edges wide
//! carries `N ×` the per-edge value; `source_per_amp` converts a total current into that per-edge
//! value.

use std::collections::HashMap;
use std::fmt::Write as _;

use cgmath::Vector3;
use ec_fdtd_3d::{
    DEFAULT_COURANT_NUMBER, DiscreteScene, FieldComponent, LumpedElement, LumpedKind,
    NtffProbeHandle, NtffProbeSpec, ProbeHandle, ProbeReduction, ProbeSpec, Simulation,
    SourceHandle, SourceSpec,
};
use em_geom::{
    AnchorSource, EntityId, ExcitationHandle, Feature, FieldQuantity, GeometryScene, GradedGrid3D,
    Handle, IndexBlock, Load, LumpedLoadHandle, MeshConfig, NodeBox, ObservableHandle, Observe,
    PortHandle, Reduction, Snap,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::FdtdGeomResult,
    rasterize::{RasteriseConfig, RasterisedScene},
};

/// Options for [`CompiledScene::compile`].
#[derive(Clone, Debug)]
pub struct CompileConfig {
    pub raster: RasteriseConfig,
    /// Courant number for the exported [`DiscreteScene`].
    pub courant_number: f64,
    /// How feature loci snap to the grid. `Exact` always works on generated grids, because
    /// every feature face is a mesh anchor; uniform grids may need a rounding snap.
    pub snap: Snap,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            raster: RasteriseConfig::default(),
            courant_number: DEFAULT_COURANT_NUMBER,
            snap: Snap::Exact,
        }
    }
}

/// A probe spec plus the factor that turns its raw reduced value into physical units.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaledProbeSpec {
    pub spec: ProbeSpec,
    pub scale: f64,
}

/// What one feature lowered into.
#[derive(Clone, Debug, PartialEq)]
// A scene has a handful of features, so the size gap between variants does not matter here.
#[allow(clippy::large_enum_variant)]
pub enum LoweredFeature {
    Port {
        direction: Axis3D,
        edges: IndexBlock,
        impedance_ohms: f64,
        /// Index into `setup.lumped_elements`.
        lumped_index: usize,
        /// `Some` if the port is excited.
        source: Option<SourceSpec>,
        source_per_amp: f64,
        voltage: ScaledProbeSpec,
        current: ScaledProbeSpec,
    },
    Load {
        direction: Axis3D,
        edges: IndexBlock,
        /// Index into `setup.lumped_elements`.
        lumped_index: usize,
    },
    Excitation {
        direction: Axis3D,
        edges: IndexBlock,
        source: SourceSpec,
        source_per_amp: f64,
    },
    Probe(ScaledProbeSpec),
    FarField(NtffProbeSpec),
}

/// One feature after compilation.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledFeature {
    pub id: EntityId,
    pub label: String,
    /// The feature's snapped node box.
    pub node_box: NodeBox,
    pub lowered: LoweredFeature,
}

/// A compiled scene: the FDTD [`DiscreteScene`], the rasterised geometry it came from, and every
/// feature's resolved grid box and lowering, all keyed by entity id.
pub struct CompiledScene {
    pub raster: RasterisedScene,
    pub setup: DiscreteScene,
    /// Features in declaration order.
    pub features: Vec<CompiledFeature>,
    feature_index: HashMap<EntityId, usize>,
    /// `scene.describe(id)` for every op and feature, captured at compile time.
    descriptions: Vec<(EntityId, String)>,
}

impl CompiledScene {
    /// Meshes, rasterises, and lowers `scene` (geometry and features) into a [`DiscreteScene`].
    pub fn compile(
        scene: &GeometryScene,
        mesh_config: &MeshConfig,
        config: &CompileConfig,
    ) -> FdtdGeomResult<Self> {
        let raster = RasterisedScene::build(scene, mesh_config, &config.raster)?;
        Self::from_raster(scene, raster, config)
    }

    /// Lowers `scene`'s features on top of an existing rasterisation, e.g. one made on a
    /// [`GradedGrid3D::uniform`] grid with [`RasterisedScene::rasterise_onto`].
    pub fn from_raster(
        scene: &GeometryScene,
        raster: RasterisedScene,
        config: &CompileConfig,
    ) -> FdtdGeomResult<Self> {
        scene.validate()?;
        let mut setup = raster.to_setup(config.courant_number)?;
        let grid = raster.grid();
        let map = grid.map();

        let mut features = Vec::with_capacity(scene.features().len());
        for (id, feature) in scene.feature_entries() {
            let node_box = map.feature_box(scene, id, config.snap)?;
            let lowered = lower_feature(feature, node_box, grid, &mut setup)?;
            features.push(CompiledFeature {
                id,
                label: feature.label().to_owned(),
                node_box,
                lowered,
            });
        }
        setup.validate()?;

        let feature_index = features
            .iter()
            .enumerate()
            .map(|(i, f)| (f.id, i))
            .collect();
        let descriptions = scene
            .op_ids()
            .iter()
            .chain(scene.feature_ids())
            .map(|&id| (id, scene.describe(id)))
            .collect();
        Ok(Self {
            raster,
            setup,
            features,
            feature_index,
            descriptions,
        })
    }

    pub fn grid(&self) -> &GradedGrid3D {
        self.raster.grid()
    }

    /// The compiled form of a feature.
    pub fn feature(&self, id: impl Into<EntityId>) -> Option<&CompiledFeature> {
        self.feature_index
            .get(&id.into())
            .map(|&i| &self.features[i])
    }

    /// Registers every source and probe the features need on `sim` (baked from
    /// [`setup`](Self::setup)) and returns their runtime handles, keyed by entity id.
    pub fn attach(&self, sim: &mut Simulation) -> FdtdGeomResult<Attached> {
        let mut by_id = HashMap::with_capacity(self.features.len());
        let mut sources = Vec::new();
        for f in &self.features {
            let attached = match &f.lowered {
                LoweredFeature::Port {
                    impedance_ohms,
                    source,
                    source_per_amp,
                    voltage,
                    current,
                    ..
                } => {
                    let source = match source {
                        Some(s) => {
                            let h = sim.add_source(s.clone())?;
                            sources.push(h);
                            Some(h)
                        }
                        None => None,
                    };
                    AttachedFeature::Port(PortRuntime {
                        source,
                        voltage: attach_probe(sim, voltage)?,
                        current: attach_probe(sim, current)?,
                        impedance_ohms: *impedance_ohms,
                        source_per_amp: *source_per_amp,
                    })
                }
                LoweredFeature::Load { .. } => continue,
                LoweredFeature::Excitation {
                    source,
                    source_per_amp,
                    ..
                } => {
                    let h = sim.add_source(source.clone())?;
                    sources.push(h);
                    AttachedFeature::Excitation(ExcitationRuntime {
                        source: h,
                        source_per_amp: *source_per_amp,
                    })
                }
                LoweredFeature::Probe(p) => {
                    AttachedFeature::Observable(ObservableRuntime::Probe(attach_probe(sim, p)?))
                }
                LoweredFeature::FarField(spec) => AttachedFeature::Observable(
                    ObservableRuntime::FarField(sim.add_probe(spec.clone())?),
                ),
            };
            by_id.insert(f.id, attached);
        }
        Ok(Attached { by_id, sources })
    }

    /// A multi-line explanation of what `id` became: for an op, its owned cells, derived PEC
    /// items, and the grid lines it anchored; for a feature, its grid box and lowering.
    pub fn explain(&self, id: impl Into<EntityId>) -> String {
        let id = id.into();
        let mut out = String::new();
        let Some((_, desc)) = self.descriptions.iter().find(|(i, _)| *i == id) else {
            return format!("{id} was not in the scene when it was compiled");
        };
        let _ = writeln!(out, "{desc}");
        let grid = self.grid();
        let map = grid.map();

        if let Some(f) = self.feature(id) {
            let b = &f.node_box;
            let phys = map.aabb(b);
            let _ = writeln!(
                out,
                "  node box {:?}..={:?}  ({:?} .. {:?} m)",
                arr(b.lo),
                arr(b.hi),
                arr(phys.min),
                arr(phys.max),
            );
            match &f.lowered {
                LoweredFeature::Port {
                    direction,
                    edges,
                    impedance_ohms,
                    lumped_index,
                    source,
                    voltage,
                    current,
                    ..
                } => {
                    let _ = writeln!(
                        out,
                        "  port {impedance_ohms} Ω along {}: {}",
                        direction.label(),
                        block_str(edges, "edges")
                    );
                    let _ = writeln!(out, "  setup.lumped_elements[{lumped_index}] (resistor)");
                    match source {
                        Some(s) => {
                            let _ = writeln!(out, "  source \"{}\" on the same edges", s.label);
                        }
                        None => {
                            let _ = writeln!(out, "  passive (no source)");
                        }
                    }
                    let _ = writeln!(out, "  {}", probe_str(voltage));
                    let _ = writeln!(out, "  {}", probe_str(current));
                }
                LoweredFeature::Load {
                    direction,
                    edges,
                    lumped_index,
                } => {
                    let _ = writeln!(
                        out,
                        "  load along {}: {}\n  setup.lumped_elements[{lumped_index}] = {:?}",
                        direction.label(),
                        block_str(edges, "edges"),
                        self.setup.lumped_elements[*lumped_index].kind
                    );
                }
                LoweredFeature::Excitation {
                    direction,
                    edges,
                    source,
                    ..
                } => {
                    let _ = writeln!(
                        out,
                        "  source \"{}\" along {}: {}",
                        source.label,
                        direction.label(),
                        block_str(edges, "edges")
                    );
                }
                LoweredFeature::Probe(p) => {
                    let _ = writeln!(out, "  {}", probe_str(p));
                }
                LoweredFeature::FarField(spec) => {
                    let _ = writeln!(
                        out,
                        "  NTFF box offset {:?} size {:?} cells, {} frequencies",
                        arr(spec.offset),
                        arr(spec.size),
                        spec.freqs_hz.len()
                    );
                }
            }
            return out;
        }

        let owned = self.raster.raster.owned_cell_counts();
        let counts = owned.get(&id).copied().unwrap_or_default();
        let _ = writeln!(
            out,
            "  owns {} volume cells and {} sheet cells",
            counts.volume, counts.sheet
        );
        let derived = self.raster.derived_from(id);
        if !derived.pec_sheets.is_empty() {
            let _ = writeln!(out, "  setup.pec_sheets{:?}", derived.pec_sheets);
        }
        if !derived.pec_lumped.is_empty() {
            let _ = writeln!(out, "  setup.lumped_elements{:?} (PEC)", derived.pec_lumped);
        }
        for axis in Axis3D::ALL {
            let lines: Vec<usize> = grid
                .anchors_from(axis, AnchorSource::Op(id))
                .map(|a| a.line_index)
                .collect();
            if !lines.is_empty() {
                let _ = writeln!(out, "  anchors grid lines {}={lines:?}", axis.label());
            }
        }
        out
    }

    /// A summary of the whole compilation: grid, timestep, and one line per op and feature.
    pub fn report(&self) -> String {
        let mut out = String::new();
        let g = self.grid();
        let s = g.size;
        let _ = writeln!(
            out,
            "grid {}×{}×{} cells ({} total), boundary cells -{:?} +{:?}, dt = {:.4e} s",
            s.x,
            s.y,
            s.z,
            s.x * s.y * s.z,
            arr(g.boundary_cells.neg),
            arr(g.boundary_cells.pos),
            self.setup.dt
        );
        let _ = writeln!(
            out,
            "{} PEC sheets, {} lumped elements",
            self.setup.pec_sheets.len(),
            self.setup.lumped_elements.len()
        );
        let owned = self.raster.raster.owned_cell_counts();
        for (id, desc) in &self.descriptions {
            if let Some(f) = self.feature(*id) {
                let what = match &f.lowered {
                    LoweredFeature::Port { source, .. } => {
                        if source.is_some() {
                            "port (driven)"
                        } else {
                            "port (passive)"
                        }
                    }
                    LoweredFeature::Load { .. } => "lumped load",
                    LoweredFeature::Excitation { .. } => "source",
                    LoweredFeature::Probe(_) => "probe",
                    LoweredFeature::FarField(_) => "NTFF probe",
                };
                let _ = writeln!(
                    out,
                    "{desc}: {what} at nodes {:?}..={:?}",
                    arr(f.node_box.lo),
                    arr(f.node_box.hi)
                );
            } else {
                let c = owned.get(id).copied().unwrap_or_default();
                let _ = writeln!(out, "{desc}: {} volume / {} sheet cells", c.volume, c.sheet);
            }
        }
        out
    }
}

/// Runtime handles for every attached feature.
pub struct Attached {
    by_id: HashMap<EntityId, AttachedFeature>,
    sources: Vec<SourceHandle>,
}

/// The runtime side of one feature.
pub enum AttachedFeature {
    Port(PortRuntime),
    Excitation(ExcitationRuntime),
    Observable(ObservableRuntime),
}

impl Attached {
    pub fn get(&self, id: impl Into<EntityId>) -> Option<&AttachedFeature> {
        self.by_id.get(&id.into())
    }

    pub fn port(&self, h: PortHandle) -> Option<&PortRuntime> {
        match self.get(h)? {
            AttachedFeature::Port(p) => Some(p),
            _ => None,
        }
    }

    pub fn excitation(&self, h: ExcitationHandle) -> Option<&ExcitationRuntime> {
        match self.get(h)? {
            AttachedFeature::Excitation(e) => Some(e),
            _ => None,
        }
    }

    pub fn observable(&self, h: ObservableHandle) -> Option<&ObservableRuntime> {
        match self.get(h)? {
            AttachedFeature::Observable(o) => Some(o),
            _ => None,
        }
    }

    /// Every registered source (driven ports and excitations), in declaration order.
    pub fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    /// Every registered scalar probe, for scenario plumbing that samples or flushes them all.
    pub fn probes(&self) -> Vec<&ProbeHandle> {
        let mut out = Vec::new();
        for f in self.by_id.values() {
            match f {
                AttachedFeature::Port(p) => {
                    out.push(&p.voltage.handle);
                    out.push(&p.current.handle);
                }
                AttachedFeature::Observable(ObservableRuntime::Probe(p)) => out.push(&p.handle),
                _ => {}
            }
        }
        out
    }
}

/// A probe handle plus the factor that turns its raw value into physical units.
#[derive(Clone)]
pub struct ScaledProbe {
    pub handle: ProbeHandle,
    pub scale: f64,
}

impl ScaledProbe {
    /// `(time, value)` samples from the probe's accumulated CPU history, scaled.
    pub fn history(&self) -> Vec<(f64, f64)> {
        self.handle
            .history()
            .iter()
            .map(|s| (s.time, f64::from(s.value) * self.scale))
            .collect()
    }
}

/// A port's runtime handles.
#[derive(Clone)]
pub struct PortRuntime {
    /// The Norton source current, if the port is excited.
    pub source: Option<SourceHandle>,
    /// Voltage across the port along its direction.
    pub voltage: ScaledProbe,
    /// Current through the port along its direction.
    pub current: ScaledProbe,
    pub impedance_ohms: f64,
    /// Per-edge source value for one amp of total port current.
    pub source_per_amp: f64,
}

impl PortRuntime {
    /// The source value for an open-circuit (Thévenin) voltage `v_open`: the Norton current
    /// `v_open / Z` spread over the port's parallel edges.
    pub fn source_value(&self, v_open: f64) -> f32 {
        (v_open / self.impedance_ohms * self.source_per_amp) as f32
    }

    /// `(V(t), I(t))` from the probes' CPU histories, truncated to the shorter of the two.
    pub fn extract_vi_from_history(&self) -> (Vec<f64>, Vec<f64>) {
        let v: Vec<f64> = self.voltage.history().into_iter().map(|(_, v)| v).collect();
        let i: Vec<f64> = self.current.history().into_iter().map(|(_, i)| i).collect();
        let n = v.len().min(i.len());
        (v[..n].to_vec(), i[..n].to_vec())
    }
}

/// An excitation's runtime handle.
#[derive(Clone, Copy, Debug)]
pub struct ExcitationRuntime {
    pub source: SourceHandle,
    /// Per-edge source value for one amp of total current.
    pub source_per_amp: f64,
}

impl ExcitationRuntime {
    /// The source value that drives `amps` of total current.
    pub fn source_value(&self, amps: f64) -> f32 {
        (amps * self.source_per_amp) as f32
    }
}

/// An observable's runtime handle.
#[derive(Clone)]
pub enum ObservableRuntime {
    Probe(ScaledProbe),
    FarField(NtffProbeHandle),
}

fn attach_probe(sim: &mut Simulation, p: &ScaledProbeSpec) -> FdtdGeomResult<ScaledProbe> {
    Ok(ScaledProbe {
        handle: sim.add_probe(p.spec.clone())?,
        scale: p.scale,
    })
}

fn u32v(v: Vector3<usize>) -> Vector3<u32> {
    v.map(|x| x as u32)
}

fn block_str(b: &IndexBlock, what: &str) -> String {
    format!(
        "{} {what} at {:?} size {:?}",
        b.len(),
        arr(b.offset),
        arr(b.size)
    )
}

fn probe_str(p: &ScaledProbeSpec) -> String {
    format!(
        "probe \"{}\" {:?} {:?} offset {:?} size {:?} ×{}",
        p.spec.label,
        p.spec.field,
        p.spec.reduction,
        arr(p.spec.offset),
        arr(p.spec.size),
        p.scale
    )
}

/// Number of parallel edges in an edge block along `direction` (the product of its extents
/// across `direction`).
fn parallel_edges(edges: &IndexBlock, direction: Axis3D) -> usize {
    let (a, b) = direction.curl_axes();
    edges.size.get_axis(a) * edges.size.get_axis(b)
}

fn lumped_kind(load: &Load) -> LumpedKind {
    let f = |v: Option<f64>| v.map(|x| x as f32);
    match (load.r_ohms, load.c_farads, load.l_henries) {
        (Some(r), None, None) => LumpedKind::Resistor(r as f32),
        (None, Some(c), None) => LumpedKind::Capacitor(c as f32),
        (None, None, Some(l)) => LumpedKind::Inductor(l as f32),
        (r, c, l) => LumpedKind::ParallelRlc {
            r_ohms: f(r),
            c_farads: f(c),
            l_henries: f(l),
        },
    }
}

fn reduction(r: Reduction) -> ProbeReduction {
    match r {
        Reduction::Sum => ProbeReduction::Sum,
        Reduction::Mean => ProbeReduction::Mean,
        Reduction::MaxAbs => ProbeReduction::MaxAbs,
        Reduction::SumSquares => ProbeReduction::SumSquares,
    }
}

/// Clamps a possibly-empty block to at least one element per axis, staying inside `shape`.
fn at_least_one(mut b: IndexBlock, shape: Vector3<usize>) -> IndexBlock {
    for axis in Axis3D::ALL {
        if *b.size.get_axis(axis) == 0 {
            let n = *shape.get_axis(axis);
            let o = b.offset.get_axis_mut(axis);
            *o = (*o).min(n - 1);
            *b.size.get_axis_mut(axis) = 1;
        }
    }
    b
}

/// The probe for the current through a node plane `plane` of `b` (flat on `normal`): the
/// circuital edge currents on the one or two cell layers either side, averaged.
fn current_through(
    label: String,
    b: &NodeBox,
    normal: Axis3D,
    grid: &GradedGrid3D,
) -> ScaledProbeSpec {
    let n = *grid.size.get_axis(normal);
    let plane = *b.lo.get_axis(normal);
    let first = plane.saturating_sub(1);
    let last = plane.min(n - 1);
    let layers = last - first + 1;
    let mut block = b.nodes();
    *block.offset.get_axis_mut(normal) = first;
    *block.size.get_axis_mut(normal) = layers;
    ScaledProbeSpec {
        spec: ProbeSpec::box_probe(
            label,
            FieldComponent::EdgeCurrent(normal),
            u32v(block.offset),
            u32v(block.size),
            ProbeReduction::Sum,
        ),
        scale: 1.0 / layers as f64,
    }
}

/// The probe for the voltage across `b` along `direction`: mean edge voltage times the number
/// of series edges.
fn voltage_across(label: String, b: &NodeBox, direction: Axis3D) -> ScaledProbeSpec {
    let edges = b.edges(direction);
    ScaledProbeSpec {
        spec: ProbeSpec::box_probe(
            label,
            FieldComponent::Voltage(direction),
            u32v(edges.offset),
            u32v(edges.size),
            ProbeReduction::Mean,
        ),
        scale: b.extent(direction) as f64,
    }
}

fn lower_feature(
    feature: &Feature,
    b: NodeBox,
    grid: &GradedGrid3D,
    setup: &mut DiscreteScene,
) -> FdtdGeomResult<LoweredFeature> {
    let size = grid.size;
    Ok(match feature {
        Feature::Port(p) => {
            let dir = p.direction;
            let edges = b.edges(dir);
            let lumped_index = setup.add_lumped_element(LumpedElement::resistor(
                dir,
                u32v(edges.offset),
                u32v(edges.size),
                p.impedance_ohms as f32,
            ))?;
            let source = p.excited.then(|| {
                SourceSpec::new(
                    format!("{}/source", p.label),
                    u32v(edges.offset),
                    u32v(edges.size),
                    dir,
                    0.0,
                )
            });
            // The current through the port: one series layer of edges in the middle.
            let mut mid = b;
            let mid_cell = b.lo.get_axis(dir) + b.extent(dir) / 2;
            *mid.lo.get_axis_mut(dir) = mid_cell;
            *mid.hi.get_axis_mut(dir) = mid_cell;
            let i_block = mid.nodes();
            LoweredFeature::Port {
                direction: dir,
                edges,
                impedance_ohms: p.impedance_ohms,
                lumped_index,
                source,
                source_per_amp: 1.0 / parallel_edges(&edges, dir) as f64,
                voltage: voltage_across(format!("{}/v", p.label), &b, dir),
                current: ScaledProbeSpec {
                    spec: ProbeSpec::box_probe(
                        format!("{}/i", p.label),
                        FieldComponent::EdgeCurrent(dir),
                        u32v(i_block.offset),
                        u32v(i_block.size),
                        ProbeReduction::Sum,
                    ),
                    scale: 1.0,
                },
            }
        }
        Feature::LumpedLoad(l) => {
            let edges = b.edges(l.direction);
            let lumped_index = setup.add_lumped_element(LumpedElement {
                direction: l.direction,
                offset: u32v(edges.offset),
                size: u32v(edges.size),
                kind: lumped_kind(&l.load),
            })?;
            LoweredFeature::Load {
                direction: l.direction,
                edges,
                lumped_index,
            }
        }
        Feature::Excitation(e) => {
            let edges = b.edges(e.direction);
            LoweredFeature::Excitation {
                direction: e.direction,
                edges,
                source: SourceSpec::new(
                    e.label.clone(),
                    u32v(edges.offset),
                    u32v(edges.size),
                    e.direction,
                    0.0,
                ),
                source_per_amp: 1.0 / parallel_edges(&edges, e.direction) as f64,
            }
        }
        Feature::Observable(o) => match &o.observe {
            Observe::Field {
                quantity,
                reduction: r,
                ..
            } => {
                let (field, block, scale) = match *quantity {
                    FieldQuantity::Electric(a) => {
                        let block = at_least_one(b.edges(a), a.edge_shape(size));
                        // Edge voltage / edge length = E (exact for uniform spacing along `a`).
                        let dl: f64 = grid.spacing.get_axis(a)[block.range(a)].iter().sum::<f64>()
                            / *block.size.get_axis(a) as f64;
                        (FieldComponent::Voltage(a), block, 1.0 / dl)
                    }
                    FieldQuantity::Magnetic(a) => {
                        let block = at_least_one(b.faces(a), a.face_shape(size));
                        (FieldComponent::Current(a), block, 1.0)
                    }
                };
                LoweredFeature::Probe(ScaledProbeSpec {
                    spec: ProbeSpec::box_probe(
                        o.label.clone(),
                        field,
                        u32v(block.offset),
                        u32v(block.size),
                        reduction(*r),
                    ),
                    scale,
                })
            }
            Observe::Voltage { direction, .. } => {
                LoweredFeature::Probe(voltage_across(o.label.clone(), &b, *direction))
            }
            Observe::Current { normal, .. } => {
                LoweredFeature::Probe(current_through(o.label.clone(), &b, *normal, grid))
            }
            Observe::FarField { freqs_hz, .. } => {
                LoweredFeature::FarField(NtffProbeSpec::box_region(
                    o.label.clone(),
                    u32v(b.lo),
                    u32v(b.hi - b.lo),
                    freqs_hz.clone(),
                ))
            }
        },
    })
}

/// Typed lookups on [`CompiledScene`] for the lowered form of a feature.
impl CompiledScene {
    pub fn port(&self, h: PortHandle) -> Option<&CompiledFeature> {
        self.typed(h)
    }

    pub fn load(&self, h: LumpedLoadHandle) -> Option<&CompiledFeature> {
        self.typed(h)
    }

    pub fn excitation(&self, h: ExcitationHandle) -> Option<&CompiledFeature> {
        self.typed(h)
    }

    pub fn observable(&self, h: ObservableHandle) -> Option<&CompiledFeature> {
        self.typed(h)
    }

    fn typed<T>(&self, h: Handle<T>) -> Option<&CompiledFeature> {
        self.feature(h)
    }
}

fn arr<T: Copy>(v: Vector3<T>) -> [T; 3] {
    [v.x, v.y, v.z]
}
