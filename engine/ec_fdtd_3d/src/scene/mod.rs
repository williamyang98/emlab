//! [`ContinuousScene`]: an FDTD scene declared in metres, meshed by
//! [`Mesher::mesh`](crate::Mesher::mesh) into a [`DiscreteScene`](crate::DiscreteScene).
//!
//! Shapes are painted in the order they are added (painter's algorithm): a later shape overwrites
//! earlier ones where they overlap, and [`remove`](ContinuousScene::remove) carves material back
//! to air. Ports, loads, sources, probes and far-field boxes are placed by their physical region;
//! the mesher puts grid lines on every region face, so they land exactly on the grid.
//!
//! Every `add_*` returns an id that stays valid through meshing and baking: the same id indexes
//! the [`DiscreteScene`](crate::DiscreteScene) lists, the [`MeshReport`](crate::MeshReport)
//! traces, and the [`Simulation`](crate::Simulation) handles.

mod material;
mod shape;

use std::collections::HashMap;

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};
use rf_math::CopperSurface;

pub(crate) use material::validate_loss_tangent;
pub use material::{Material, MaterialId, MaterialKind, MaterialVisual};
pub use shape::{Aabb, Profile2d, Shape, sheet_point_to_3d, sheet_tangential_axes};

use crate::{
    error::{FdtdError, FdtdResult},
    features::{FarFieldId, LinePortId, LoadId, PortId, ProbeId, SceneId, ShapeId, SourceId},
    lumped::LumpedKind,
    probes::ProbeReduction,
};

/// One painter's step.
#[derive(Clone, Debug, PartialEq)]
pub enum CsgOp {
    /// Paints `material` wherever `shape` is inside.
    Add { shape: Shape, material: MaterialId },
    /// Carves `shape` back to air. With `target`, only where the current material is `target`.
    Remove {
        shape: Shape,
        target: Option<MaterialId>,
        /// What is left where solid material is taken away: air, or a filler.
        fill: MaterialId,
    },
}

impl CsgOp {
    pub fn shape(&self) -> &Shape {
        match self {
            Self::Add { shape, .. } | Self::Remove { shape, .. } => shape,
        }
    }
}

/// A lumped port: a resistor across `region` along `direction`, optionally driven, with
/// voltage and current probes.
#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    pub region: Aabb,
    pub direction: Axis3D,
    pub impedance_ohms: f64,
    pub driven: bool,
}

/// A lumped R/L/C element across `region` along `direction`.
#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    pub region: Aabb,
    pub direction: Axis3D,
    pub kind: LumpedKind,
}

/// An ideal source across `region` along `direction`. Its waveform is set on the simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub region: Aabb,
    pub direction: Axis3D,
}

/// What a probe records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Measure {
    /// The electric field along an axis (V/m), reduced over the region.
    Electric(Axis3D, ProbeReduction),
    /// The magnetic loop current along an axis, reduced over the region.
    Magnetic(Axis3D, ProbeReduction),
    /// The voltage `∫E·dl` across the region along an axis, averaged over its cross-section.
    Voltage(Axis3D),
    /// The total current through the region (flat on the axis), positive along the axis.
    Current(Axis3D),
}

/// A probe over `region`.
#[derive(Clone, Debug, PartialEq)]
pub struct Probe {
    pub region: Aabb,
    pub measure: Measure,
}

/// The closed box a far-field transform integrates over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FarFieldRegion {
    /// A box in metres (must have thickness on every axis).
    Box(Aabb),
    /// The grid without its PML, shrunk by this many cells on every face.
    Inset(usize),
}

impl From<Aabb> for FarFieldRegion {
    fn from(b: Aabb) -> Self {
        Self::Box(b)
    }
}

/// A far-field (NTFF) box recorded at `freqs_hz`.
#[derive(Clone, Debug, PartialEq)]
pub struct FarField {
    pub region: FarFieldRegion,
    pub freqs_hz: Vec<f64>,
    /// When set, the DFT is leaky: older samples fade with this e-folding time in seconds, so
    /// the spectrum tracks a changing excitation. `None` keeps a plain running DFT.
    pub decay_time_s: Option<f64>,
}

/// A transmission-line measurement plane: the voltage from `reference` to `signal` and the
/// current around `signal`, co-located on the plane `axis = at`.
///
/// `signal` must lie wholly on the positive side of `reference` along one axis across `axis`
/// (the gap axis), like a trace above its ground. The current loop surrounds the signal by
/// `margin_across` either side and `margin_above` beyond its far face. The excitation is a
/// separate [`add_source`](ContinuousScene::add_source).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinePort {
    /// The propagation axis.
    pub axis: Axis3D,
    /// Position of the measurement plane along `axis` (metres).
    pub at: f64,
    pub signal: ShapeId,
    pub reference: ShapeId,
    /// Loop clearance either side of the signal, across the line (metres).
    pub margin_across: f64,
    /// Loop clearance beyond the signal's far face along the gap axis (metres).
    pub margin_above: f64,
}

impl LinePort {
    /// A plane at `axis = at` measuring `signal` against `reference`, with no loop margins.
    pub fn new(axis: Axis3D, at: f64, signal: ShapeId, reference: ShapeId) -> Self {
        Self {
            axis,
            at,
            signal,
            reference,
            margin_across: 0.0,
            margin_above: 0.0,
        }
    }

    /// Loop clearance around the signal: `across` either side, `above` beyond its far face.
    pub fn margins(mut self, across: f64, above: f64) -> Self {
        self.margin_across = across;
        self.margin_above = above;
        self
    }
}

/// How a [`LinePort`] sits in the scene, resolved from its conductors' bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LinePortLayout {
    /// The axis from reference to signal.
    pub gap: Axis3D,
    /// The remaining axis, across the line.
    pub across: Axis3D,
    pub signal: Aabb,
    pub reference: Aabb,
    /// The measured cross-section: flat on the port's axis, spanning the reference's near face
    /// to the signal's far face plus `margin_above`, and the signal's width plus `margin_across`.
    pub region: Aabb,
}

/// Semantic role of a declared [`Shape`] in a [`ContinuousScene`] (for PCB/RF visualisation and
/// inspector grouping; has no effect on FDTD physics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShapeRole {
    Trace,
    Pad,
    Pour,
    Via,
    Dielectric,
    #[default]
    Other,
}

impl ShapeRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Trace => "Trace",
            Self::Pad => "Pad",
            Self::Pour => "Pour",
            Self::Via => "Via",
            Self::Dielectric => "Dielectric",
            Self::Other => "Other",
        }
    }
}

/// Optional semantic metadata attached to a declared [`ShapeId`] in a [`ContinuousScene`].
///
/// Decouples visual grouping, netlist highlighting, and layer colouring from physical
/// [`Material`] deduplication.
///
/// @design(pcb_visualisation#semantic-metadata-live-colour-modes)
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShapeMeta {
    /// Electrical net name (e.g. `"/D+"`, `"GND"`).
    pub net: Option<String>,
    /// PCB or stackup layer name (e.g. `"F.Cu"`, `"B.Cu"`, `"In1.Cu"`).
    pub layer: Option<String>,
    /// Optional 0-based copper layer index for shared PCB palette lookup (`0` = top copper, …).
    pub layer_index: Option<u16>,
    /// Semantic role (trace, pad, pour, via, dielectric, other).
    pub role: ShapeRole,
    /// Optional explicit view-space depth priority override in `[0.0, 1.0]`.
    /// When `None`, 3D renderers derive priority from [`Self::role`].
    pub depth_priority: Option<f32>,
    /// Optional explicit RGBA display colour override.
    /// When `None`, PCB views resolve colour live from the active `PcbTheme` palette.
    pub color: Option<[f32; 4]>,
}

/// An FDTD scene in metres: shapes in painter's order plus ports, loads, sources, probes and
/// far-field boxes.
#[derive(Clone, Debug)]
pub struct ContinuousScene {
    materials: Vec<Material>,
    ops: Vec<CsgOp>,
    pub ports: Vec<Port>,
    pub loads: Vec<Load>,
    pub sources: Vec<Source>,
    pub probes: Vec<Probe>,
    pub far_fields: Vec<FarField>,
    pub line_ports: Vec<LinePort>,
    /// What all of its copper ([`MaterialKind::Pec`]) loses. Without, it is perfect.
    pub copper_surface: Option<CopperSurface>,
    labels: HashMap<SceneId, String>,
    shape_meta: HashMap<ShapeId, ShapeMeta>,
}

impl Default for ContinuousScene {
    fn default() -> Self {
        Self::new()
    }
}

fn id_u32(len: usize) -> u32 {
    u32::try_from(len).expect("more than u32::MAX scene declarations")
}

impl ContinuousScene {
    /// An empty scene filled with air.
    pub fn new() -> Self {
        Self {
            materials: vec![Material::air()],
            ops: Vec::new(),
            ports: Vec::new(),
            loads: Vec::new(),
            sources: Vec::new(),
            probes: Vec::new(),
            far_fields: Vec::new(),
            line_ports: Vec::new(),
            copper_surface: None,
            labels: HashMap::new(),
            shape_meta: HashMap::new(),
        }
    }

    /// Attaches semantic PCB/RF metadata (net, layer, role, colour) to a declared [`ShapeId`].
    pub fn set_meta(&mut self, id: ShapeId, meta: ShapeMeta) {
        self.shape_meta.insert(id, meta);
    }

    /// Returns the semantic metadata attached to `id`, if any.
    pub fn meta(&self, id: ShapeId) -> Option<&ShapeMeta> {
        self.shape_meta.get(&id)
    }

    /// Sorted, deduplicated list of electrical net names present in this scene's shape metadata.
    pub fn net_names(&self) -> Vec<String> {
        let mut nets: Vec<String> = self
            .shape_meta
            .values()
            .filter_map(|m| m.net.as_ref().filter(|s| !s.is_empty()).cloned())
            .collect();
        nets.sort();
        nets.dedup();
        nets
    }

    /// Deduplicated list of layer names present in this scene's shape metadata, in declaration order.
    pub fn layer_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for i in 0..self.ops.len() {
            if let Some(layer) = self
                .shape_meta
                .get(&ShapeId(i as u32))
                .and_then(|m| m.layer.as_deref())
                .filter(|s| !s.is_empty())
                && !out.iter().any(|existing: &String| existing == layer)
            {
                out.push(layer.to_owned());
            }
        }
        out
    }

    /// The palette index of `material`, adding it if no equal material is registered yet.
    fn material_id(&mut self, material: Material) -> MaterialId {
        if let Some(i) = self.materials.iter().position(|m| *m == material) {
            return MaterialId(i as u16);
        }
        let id = u16::try_from(self.materials.len()).expect("more than 65535 distinct materials");
        self.materials.push(material);
        MaterialId(id)
    }

    fn push_op(&mut self, op: CsgOp) -> ShapeId {
        self.ops.push(op);
        ShapeId(id_u32(self.ops.len() - 1))
    }

    /// Paints `material` inside `shape`, over everything added before it.
    pub fn add(&mut self, material: Material, shape: Shape) -> ShapeId {
        let material = self.material_id(material);
        self.push_op(CsgOp::Add { shape, material })
    }

    /// Carves `shape` back to air, whatever material is there.
    pub fn remove(&mut self, shape: Shape) -> ShapeId {
        self.push_op(CsgOp::Remove {
            shape,
            target: None,
            fill: MaterialId::AIR,
        })
    }

    /// Carves `shape` back to air only where the current material is `material`.
    pub fn remove_from(&mut self, material: Material, shape: Shape) -> ShapeId {
        let target = Some(self.material_id(material));
        self.push_op(CsgOp::Remove { shape, target, fill: MaterialId::AIR })
    }

    /// Replaces `material` with `fill` inside `shape`: a hole in a solid copper layer that the
    /// board's resin flows into, say. A sheet of `material` is carved away, as by
    /// [`Self::remove_from`].
    pub fn replace(&mut self, material: Material, fill: Material, shape: Shape) -> ShapeId {
        let target = Some(self.material_id(material));
        let fill = self.material_id(fill);
        self.push_op(CsgOp::Remove { shape, target, fill })
    }

    /// A driven lumped port of `impedance_ohms` across `region` along `direction`.
    pub fn add_port(
        &mut self,
        region: impl Into<Aabb>,
        direction: Axis3D,
        impedance_ohms: f64,
    ) -> PortId {
        self.ports.push(Port {
            region: region.into(),
            direction,
            impedance_ohms,
            driven: true,
        });
        PortId(id_u32(self.ports.len() - 1))
    }

    /// Like [`add_port`](Self::add_port), without a source: a matched load with V/I probes.
    pub fn add_passive_port(
        &mut self,
        region: impl Into<Aabb>,
        direction: Axis3D,
        impedance_ohms: f64,
    ) -> PortId {
        let id = self.add_port(region, direction, impedance_ohms);
        self.ports[id.index()].driven = false;
        id
    }

    /// A lumped element across `region` along `direction`.
    ///
    /// `region` needs length along `direction`. Across it, a box spreads the element over a block
    /// of parallel edges, a zero-thickness box over a sheet of them, and a zero-width box puts it
    /// on a single line of edges. The value is the element's total: the solver divides it over
    /// the series and parallel edges it lands on.
    pub fn add_load(
        &mut self,
        region: impl Into<Aabb>,
        direction: Axis3D,
        kind: LumpedKind,
    ) -> LoadId {
        self.loads.push(Load {
            region: region.into(),
            direction,
            kind,
        });
        LoadId(id_u32(self.loads.len() - 1))
    }

    /// A resistor of `ohms` across `region` along `direction`; see [`add_load`](Self::add_load).
    pub fn add_resistor(&mut self, region: impl Into<Aabb>, direction: Axis3D, ohms: f32) -> LoadId {
        self.add_load(region, direction, LumpedKind::Resistor(ohms))
    }

    /// A capacitor of `farads` across `region` along `direction`.
    pub fn add_capacitor(
        &mut self,
        region: impl Into<Aabb>,
        direction: Axis3D,
        farads: f32,
    ) -> LoadId {
        self.add_load(region, direction, LumpedKind::Capacitor(farads))
    }

    /// An inductor of `henries` across `region` along `direction`.
    pub fn add_inductor(
        &mut self,
        region: impl Into<Aabb>,
        direction: Axis3D,
        henries: f32,
    ) -> LoadId {
        self.add_load(region, direction, LumpedKind::Inductor(henries))
    }

    /// A short circuit (PEC edges) across `region` along `direction`.
    pub fn add_short(&mut self, region: impl Into<Aabb>, direction: Axis3D) -> LoadId {
        self.add_load(region, direction, LumpedKind::Pec)
    }

    /// An ideal source across `region` along `direction`.
    pub fn add_source(&mut self, region: impl Into<Aabb>, direction: Axis3D) -> SourceId {
        self.sources.push(Source {
            region: region.into(),
            direction,
        });
        SourceId(id_u32(self.sources.len() - 1))
    }

    /// A probe recording `measure` over `region`.
    pub fn add_probe(&mut self, region: impl Into<Aabb>, measure: Measure) -> ProbeId {
        self.probes.push(Probe {
            region: region.into(),
            measure,
        });
        ProbeId(id_u32(self.probes.len() - 1))
    }

    /// A transmission-line measurement plane; see [`LinePort`].
    pub fn add_line_port(&mut self, port: LinePort) -> LinePortId {
        self.line_ports.push(port);
        LinePortId(id_u32(self.line_ports.len() - 1))
    }

    /// Resolves `port`'s gap axis and measured cross-section from its conductors' bounds.
    pub(crate) fn line_port_layout(&self, port: &LinePort) -> FdtdResult<LinePortLayout> {
        let bounds = |id: ShapeId, what: &str| {
            self.op(id)
                .map(|op| op.shape().aabb())
                .ok_or_else(|| FdtdError::InvalidScene(format!("its {what} {id:?} is not a shape")))
        };
        let signal = bounds(port.signal, "signal")?;
        let reference = bounds(port.reference, "reference")?;
        for (name, m) in [("margin_across", port.margin_across), ("margin_above", port.margin_above)] {
            if !m.is_finite() || m < 0.0 {
                return Err(FdtdError::InvalidScene(format!("{name} must be >= 0 (got {m})")));
            }
        }
        if !port.at.is_finite() {
            return Err(FdtdError::InvalidScene("the plane position must be finite".to_owned()));
        }
        let (s_lo, s_hi) = signal.axis_range(port.axis);
        if port.at < s_lo || port.at > s_hi {
            return Err(FdtdError::InvalidScene(format!(
                "the plane {}={} is outside the signal's extent [{s_lo}, {s_hi}]",
                port.axis.label(),
                port.at
            )));
        }
        let (u, v) = port.axis.curl_axes();
        // Two sheets on the same plane aren't above each other
        let above = |a: Axis3D| {
            let ((lo, hi), (ref_lo, ref_hi)) = (signal.axis_range(a), reference.axis_range(a));
            lo >= ref_hi && hi > ref_lo
        };
        let gap = match (above(u), above(v)) {
            (true, false) => u,
            (false, true) => v,
            _ => {
                return Err(FdtdError::InvalidScene(format!(
                    "the signal must lie wholly on the positive side of the reference along \
                     exactly one of {} and {}",
                    u.label(),
                    v.label()
                )));
            }
        };
        let across = if gap == u { v } else { u };
        let mut lo = Vector3::new(0.0, 0.0, 0.0);
        let mut hi = Vector3::new(0.0, 0.0, 0.0);
        *lo.get_axis_mut(port.axis) = port.at;
        *hi.get_axis_mut(port.axis) = port.at;
        *lo.get_axis_mut(gap) = reference.axis_range(gap).1;
        *hi.get_axis_mut(gap) = signal.axis_range(gap).1 + port.margin_above;
        *lo.get_axis_mut(across) = signal.axis_range(across).0 - port.margin_across;
        *hi.get_axis_mut(across) = signal.axis_range(across).1 + port.margin_across;
        Ok(LinePortLayout {
            gap,
            across,
            signal,
            reference,
            region: Aabb::new(lo, hi),
        })
    }

    /// A far-field box recording at `freqs_hz`. The mesher works out how many timesteps to leave
    /// between samples from its highest frequency, so nothing above that should be driven. Call
    /// `sample_probe` after every step, and it skips the ones in between.
    pub fn add_far_field(
        &mut self,
        region: impl Into<FarFieldRegion>,
        freqs_hz: Vec<f64>,
    ) -> FarFieldId {
        self.far_fields.push(FarField {
            region: region.into(),
            freqs_hz,
            decay_time_s: None,
        });
        FarFieldId(id_u32(self.far_fields.len() - 1))
    }

    /// Makes far-field box `id` a leaky DFT whose older samples fade with e-folding time
    /// `time_s` seconds, so its pattern follows a steered or retuned excitation. The mesher turns
    /// it into a decay per sample once the timestep is known.
    ///
    /// # Panics
    /// If `id` was not returned by this scene's [`add_far_field`](Self::add_far_field).
    pub fn far_field_decay_time(&mut self, id: FarFieldId, time_s: f64) -> &mut Self {
        self.far_fields[id.index()].decay_time_s = Some(time_s);
        self
    }

    /// Names a declaration for reports and debugging. Labels are optional.
    pub fn label(&mut self, id: impl Into<SceneId>, label: impl Into<String>) -> &mut Self {
        self.labels.insert(id.into(), label.into());
        self
    }

    /// The label given to `id`, if any.
    pub fn label_of(&self, id: impl Into<SceneId>) -> Option<&str> {
        self.labels.get(&id.into()).map(String::as_str)
    }

    /// The first shape labelled `label`.
    pub fn find_shape(&self, label: &str) -> FdtdResult<ShapeId> {
        self.find("shape", label, self.shape_ids())
    }

    /// The first port labelled `label`.
    pub fn find_port(&self, label: &str) -> FdtdResult<PortId> {
        self.find("port", label, (0..self.ports.len()).map(|i| PortId(i as u32)))
    }

    /// The first source labelled `label`.
    pub fn find_source(&self, label: &str) -> FdtdResult<SourceId> {
        self.find("source", label, (0..self.sources.len()).map(|i| SourceId(i as u32)))
    }

    /// The first probe labelled `label`.
    pub fn find_probe(&self, label: &str) -> FdtdResult<ProbeId> {
        self.find("probe", label, (0..self.probes.len()).map(|i| ProbeId(i as u32)))
    }

    /// The first far-field box labelled `label`.
    pub fn find_far_field(&self, label: &str) -> FdtdResult<FarFieldId> {
        let ids = (0..self.far_fields.len()).map(|i| FarFieldId(i as u32));
        self.find("far-field box", label, ids)
    }

    /// The first line port labelled `label`.
    pub fn find_line_port(&self, label: &str) -> FdtdResult<LinePortId> {
        let ids = (0..self.line_ports.len()).map(|i| LinePortId(i as u32));
        self.find("line port", label, ids)
    }

    fn find<I: Copy + Into<SceneId>>(
        &self,
        kind: &str,
        label: &str,
        mut ids: impl Iterator<Item = I>,
    ) -> FdtdResult<I> {
        ids.find(|&id| self.label_of(id) == Some(label))
            .ok_or_else(|| FdtdError::InvalidScene(format!("no {kind} is labelled '{label}'")))
    }

    /// `port #0 "feed"` when labelled, otherwise `port #0`.
    pub fn describe(&self, id: impl Into<SceneId>) -> String {
        let id = id.into();
        match self.labels.get(&id) {
            Some(label) => format!("{id} \"{label}\""),
            None => format!("{id}"),
        }
    }

    /// Name used for spec labels: the label if given, otherwise e.g. `port0`.
    pub(crate) fn spec_label(&self, id: SceneId) -> String {
        if let Some(label) = self.labels.get(&id) {
            return label.clone();
        }
        let (kind, i) = match id {
            SceneId::Shape(i) => ("shape", i.index()),
            SceneId::Port(i) => ("port", i.index()),
            SceneId::Load(i) => ("load", i.index()),
            SceneId::Source(i) => ("source", i.index()),
            SceneId::Probe(i) => ("probe", i.index()),
            SceneId::FarField(i) => ("far_field", i.index()),
            SceneId::LinePort(i) => ("line_port", i.index()),
        };
        format!("{kind}{i}")
    }

    /// The material palette; [`MaterialId`] indexes it and entry `0` is air.
    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub fn material(&self, id: MaterialId) -> Option<&Material> {
        self.materials.get(id.index())
    }

    /// Painter's steps in order; [`ShapeId`] indexes this list.
    pub fn ops(&self) -> &[CsgOp] {
        &self.ops
    }

    pub fn op(&self, id: ShapeId) -> Option<&CsgOp> {
        self.ops.get(id.index())
    }

    /// `(id, op)` pairs in painter's order.
    pub fn shapes(&self) -> impl ExactSizeIterator<Item = (ShapeId, &CsgOp)> + '_ {
        self.ops
            .iter()
            .enumerate()
            .map(|(i, op)| (ShapeId(i as u32), op))
    }

    /// The physical box a declaration occupies, as declared (a shape's bounding box, a feature's
    /// region). `None` for unknown ids and inset far fields.
    pub fn bounds_of(&self, id: impl Into<SceneId>) -> Option<Aabb> {
        match id.into() {
            SceneId::Shape(i) => self.op(i).map(|op| op.shape().aabb()),
            SceneId::Port(i) => self.ports.get(i.index()).map(|p| p.region),
            SceneId::Load(i) => self.loads.get(i.index()).map(|l| l.region),
            SceneId::Source(i) => self.sources.get(i.index()).map(|s| s.region),
            SceneId::Probe(i) => self.probes.get(i.index()).map(|p| p.region),
            SceneId::FarField(i) => match self.far_fields.get(i.index())?.region {
                FarFieldRegion::Box(b) => Some(b),
                FarFieldRegion::Inset(_) => None,
            },
            SceneId::LinePort(i) => {
                let port = self.line_ports.get(i.index())?;
                self.line_port_layout(port).ok().map(|l| l.region)
            }
        }
    }

    /// Every shape id, in painter's order.
    pub fn shape_ids(&self) -> impl Iterator<Item = ShapeId> + '_ {
        (0..self.ops.len()).map(|i| ShapeId(i as u32))
    }

    /// Every feature id: ports, loads, sources, probes, far fields, then line ports, each in
    /// declaration order.
    pub fn feature_ids(&self) -> impl Iterator<Item = SceneId> + '_ {
        (0..self.ports.len())
            .map(|i| SceneId::Port(PortId(i as u32)))
            .chain((0..self.loads.len()).map(|i| SceneId::Load(LoadId(i as u32))))
            .chain((0..self.sources.len()).map(|i| SceneId::Source(SourceId(i as u32))))
            .chain((0..self.probes.len()).map(|i| SceneId::Probe(ProbeId(i as u32))))
            .chain((0..self.far_fields.len()).map(|i| SceneId::FarField(FarFieldId(i as u32))))
            .chain((0..self.line_ports.len()).map(|i| SceneId::LinePort(LinePortId(i as u32))))
    }

    /// Whether `id` names a shape or feature of this scene.
    pub fn contains(&self, id: impl Into<SceneId>) -> bool {
        let id = id.into();
        match id {
            SceneId::Shape(s) => s.index() < self.ops.len(),
            _ => self.feature_ids().any(|f| f == id),
        }
    }

    /// Every feature id with a physical region, in declaration order.
    pub(crate) fn feature_regions(&self) -> Vec<(SceneId, Aabb)> {
        self.feature_ids()
            .filter_map(|id| Some((id, self.bounds_of(id)?)))
            .collect()
    }

    /// The union of every shape's bounding box.
    pub fn bounds(&self) -> FdtdResult<Aabb> {
        let mut boxes = self.ops.iter().map(|op| op.shape().aabb());
        let first = boxes
            .next()
            .ok_or_else(|| FdtdError::InvalidScene("the scene has no shapes".to_owned()))?;
        Ok(boxes.fold(first, Aabb::union))
    }

    /// Checks every material, shape, region and value.
    pub fn validate(&self) -> FdtdResult<()> {
        for m in &self.materials {
            m.validate()?;
        }
        let fail = |id: SceneId, msg: String| {
            FdtdError::InvalidScene(format!("{}: {msg}", self.describe(id)))
        };
        for (id, op) in self.shapes() {
            op.shape()
                .validate()
                .map_err(|e| fail(id.into(), e.to_string()))?;
        }
        for (i, port) in self.line_ports.iter().enumerate() {
            self.line_port_layout(port)
                .map_err(|e| fail(LinePortId(i as u32).into(), e.to_string()))?;
        }
        for (id, b) in self.feature_regions() {
            b.validate().map_err(|e| fail(id, e.to_string()))?;
        }
        for (i, p) in self.ports.iter().enumerate() {
            if !p.impedance_ohms.is_finite() || p.impedance_ohms <= 0.0 {
                let msg = format!(
                    "impedance must be finite and > 0 (got {})",
                    p.impedance_ohms
                );
                return Err(fail(PortId(i as u32).into(), msg));
            }
        }
        for (i, f) in self.far_fields.iter().enumerate() {
            if f.freqs_hz.is_empty() || f.freqs_hz.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                let msg = "needs at least one finite frequency > 0".to_owned();
                return Err(fail(FarFieldId(i as u32).into(), msg));
            }
            if let Some(t) = f.decay_time_s
                && (!t.is_finite() || t <= 0.0)
            {
                let msg = format!("decay time must be finite and > 0 (got {t})");
                return Err(fail(FarFieldId(i as u32).into(), msg));
            }
        }
        Ok(())
    }

    /// The volumetric material at `p`, and the shape that last changed it (the `add` that painted
    /// it or the `remove` that carved it). Sheets are ignored.
    pub fn eval_volume(&self, p: Vector3<f64>) -> (MaterialId, Option<ShapeId>) {
        Self::eval_volume_of(self.shapes(), |_, shape| shape.contains_volume(p))
    }

    /// [`Self::eval_volume`] with only `shapes`, which must hold all that contain the point, in order. `holds` says
    /// which of them do.
    pub(crate) fn eval_volume_of<'a>(
        shapes: impl Iterator<Item = (ShapeId, &'a CsgOp)>,
        holds: impl Fn(ShapeId, &Shape) -> bool,
    ) -> (MaterialId, Option<ShapeId>) {
        let mut current = MaterialId::AIR;
        let mut owner = None;
        for (id, op) in shapes.filter(|(_, op)| !op.shape().is_sheet()) {
            match op {
                CsgOp::Add { shape, material } => {
                    if holds(id, shape) {
                        current = *material;
                        owner = Some(id);
                    }
                }
                CsgOp::Remove { shape, target, fill } => {
                    if target.is_none_or(|t| t == current) && holds(id, shape) {
                        current = *fill;
                        owner = Some(id);
                    }
                }
            }
        }
        (current, owner)
    }

    /// The sheet material on plane `normal = plane_coord` at tangential `(u, v)`, and the shape
    /// that last changed it. A later `remove` (a sheet on the plane, or a solid containing the
    /// point strictly inside, by more than `tol`) carves the sheet away; a solid that only
    /// touches the plane with a face leaves it.
    pub fn eval_sheet(
        &self,
        normal: Axis3D,
        plane_coord: f64,
        u: f64,
        v: f64,
        tol: f64,
    ) -> (Option<MaterialId>, Option<ShapeId>) {
        Self::eval_sheet_of(self.shapes(), |_, shape| shape.reaches_sheet((normal, plane_coord), [u, v], tol))
    }

    /// [`Self::eval_sheet`] with only `shapes`, which must hold all that reach the point, in order. `reaches` says which
    /// of them do.
    pub(crate) fn eval_sheet_of<'a>(
        shapes: impl Iterator<Item = (ShapeId, &'a CsgOp)>,
        reaches: impl Fn(ShapeId, &Shape) -> bool,
    ) -> (Option<MaterialId>, Option<ShapeId>) {
        let mut current: Option<MaterialId> = None;
        let mut owner = None;
        for (id, op) in shapes {
            match op {
                CsgOp::Add { shape, material } => {
                    if shape.is_sheet() && reaches(id, shape) {
                        current = Some(*material);
                        owner = Some(id);
                    }
                }
                CsgOp::Remove { shape, target, .. } => {
                    if current.is_some_and(|cur| target.is_none_or(|t| t == cur)) && reaches(id, shape) {
                        current = None;
                        owner = Some(id);
                    }
                }
            }
        }
        (current, owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_fills_solids_and_carves_sheets() {
        let mut scene = ContinuousScene::new();
        let resin = Material::dielectric("resin", 4.4, 0.0, 1.0, [0.5; 4]);
        scene.add(Material::pec(), Shape::cuboid([0.0; 3], [2.0, 2.0, 1.0]));
        scene.add(Material::pec(), Shape::sheet_xy(3.0, (0.0, 2.0), (0.0, 2.0)));
        let hole = scene.replace(
            Material::pec(),
            resin.clone(),
            Shape::cuboid([0.5, 0.5, -1.0], [1.5, 1.5, 4.0]),
        );
        let (inside, owner) = scene.eval_volume(Vector3::new(1.0, 1.0, 0.5));
        assert_eq!((scene.material(inside), owner), (Some(&resin), Some(hole)));
        // Only the metal is replaced: the air above it stays.
        assert_eq!(scene.eval_volume(Vector3::new(1.0, 1.0, 2.0)).0, MaterialId::AIR);
        assert_eq!(scene.eval_sheet(Axis3D::Z, 3.0, 1.0, 1.0, 1e-9), (None, Some(hole)));
        assert!(scene.eval_sheet(Axis3D::Z, 3.0, 0.2, 0.2, 1e-9).0.is_some());
    }
}
