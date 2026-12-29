//! Samples a [`ContinuousScene`] onto a [`MeshGrid`] and writes the [`DiscreteScene`]:
//! subcell-averaged ε/σ/μ, PEC sheets, volumetric PEC edges, and every feature snapped to the
//! grid.

use std::collections::{BTreeMap, BTreeSet};

use cgmath::Vector3;
use gpu_common::primitives::{AsNdArrayShape, Axis3D, HasAxis3D};
use ndarray::{Array1, Array3};

use super::{
    Mesher, cut,
    grid::{IndexBlock, MeshGrid, NodeBox},
    report::{MeshReport, SheetPlane},
};
use crate::{
    cpml::{PmlConfig, PmlFaceThickness},
    cut_copper::{CutCopper, flatten},
    error::{FdtdError, FdtdResult},
    features::{
        FarFieldId, LinePortId, LinePortSpec, LoadId, LumpedPortSpec, PortId, ProbeId,
        ScaledProbeSpec, SceneId,
    },
    features::{ShapeId, SourceId},
    field_component::FieldComponent,
    grid::{AIR_EPSILON_R, VACUUM_MU_R},
    lumped::{LumpedElement, LumpedKind, PecSheet},
    ntff::NtffProbeSpec,
    probes::{ProbeReduction, ProbeSpec},
    runner::{DiscreteScene, SourceSpec},
    scene::{
        Aabb, ContinuousScene, CsgOp, FarFieldRegion, LinePort, MaterialId, MaterialKind, Measure,
        sheet_tangential_axes,
    },
};

/// Per-cell results of sampling the volume.
pub(super) struct Volume {
    pub materials: Array3<u16>,
    pub owners: Array3<Option<ShapeId>>,
    pub epsilon_r: Array3<f32>,
    pub sigma_k: Array3<f32>,
    pub mu_r: Array3<f32>,
    pub loss_tangent: Array3<f32>,
    /// Subcell samples per cell (`subcell_samples³`).
    pub samples_per_cell: u32,
    /// Sample counts per material, by material id, for every cell holding more than one.
    pub mixed_cells: BTreeMap<[usize; 3], Vec<(MaterialId, u32)>>,
}

impl Volume {
    pub fn set_cell(&mut self, idx: [usize; 3], props: CellProps) {
        self.epsilon_r[idx] = props.epsilon_r;
        self.sigma_k[idx] = props.sigma_k;
        self.mu_r[idx] = props.mu_r;
        self.loss_tangent[idx] = props.loss / props.epsilon_r;
    }
}

/// What the material of a cell is to the solver.
#[derive(Clone, Copy, Debug)]
pub(super) struct CellProps {
    epsilon_r: f32,
    sigma_k: f32,
    mu_r: f32,
    /// `epsilon_r * loss_tangent`, which can be averaged. The loss tangent can't.
    loss: f32,
}

impl CellProps {
    /// Of a perfect conductor it is air, as that is applied to the edges.
    pub fn of(scene: &ContinuousScene, id: MaterialId) -> Self {
        match scene.material(id).expect("scene materials are valid").kind {
            MaterialKind::Dielectric { epsilon_r, sigma_k, mu_r, loss_tangent } => {
                Self { epsilon_r, sigma_k, mu_r, loss: epsilon_r * loss_tangent }
            }
            MaterialKind::Pec => Self { epsilon_r: AIR_EPSILON_R, sigma_k: 0.0, mu_r: VACUUM_MU_R, loss: 0.0 },
        }
    }

    /// Weighted by how often each was found.
    pub fn mean(found: impl Iterator<Item = (Self, u32)>) -> Self {
        let (mut sum, mut total) = ([0.0f64; 4], 0.0);
        for (props, count) in found {
            let count = f64::from(count);
            for (sum, value) in sum.iter_mut().zip([props.epsilon_r, props.sigma_k, props.mu_r, props.loss]) {
                *sum += f64::from(value) * count;
            }
            total += count;
        }
        let [epsilon_r, sigma_k, mu_r, loss] = sum.map(|sum| (sum / total) as f32);
        Self { epsilon_r, sigma_k, mu_r, loss }
    }
}

pub(super) fn discretise(
    mesher: &Mesher,
    scene: &ContinuousScene,
    grid: MeshGrid,
    mut warnings: Vec<String>,
) -> FdtdResult<(DiscreteScene, MeshReport)> {
    gpu_common::profile_scope!("Mesher::rasterise");
    let mut volume = sample_volume(scene, &grid, mesher.subcell_samples);
    let sheet_planes = sample_sheets(scene, &grid, mesher.sheet_tolerance)?;
    let (pec_sheets, pec_sheet_sources) = pec_sheets(scene, &sheet_planes);
    let (pec_edges, pec_edge_sources) = solid_pec_edges(scene, &volume);
    let cut_copper = if mesher.cut_copper {
        cut::cut_copper(scene, &grid, &mut volume, &sheet_planes, mesher)
    } else {
        CutCopper::default()
    };

    let mut d = DiscreteScene::new(grid.size);
    let spacing = |a: Axis3D| Array1::from_iter(grid.spacing.get_axis(a).iter().map(|&v| v as f32));
    d.set_spacing(spacing(Axis3D::X), spacing(Axis3D::Y), spacing(Axis3D::Z))?;
    d.set_courant_number(mesher.courant_number)?;
    d.epsilon_r = volume.epsilon_r.clone();
    d.sigma_k = volume.sigma_k.clone();
    d.mu_r = volume.mu_r.clone();
    d.loss_tangent = volume.loss_tangent.clone();
    d.pml = pml_config(&grid, &mesher.pml_settings);
    for sheet in pec_sheets {
        d.add_pec_sheet(sheet)?;
    }
    let mut lumped_sources: Vec<Vec<SceneId>> = Vec::new();
    for (element, sources) in pec_edges.into_iter().zip(pec_edge_sources) {
        d.add_lumped_element(element)?;
        lumped_sources.push(sources.into_iter().map(SceneId::from).collect());
    }

    // After the sheets and the solid copper, as it replaces a part of them
    d.cut_copper = cut_copper;
    d.copper_surface = scene.copper_surface;

    let mut f = Features {
        scene,
        grid: &grid,
        snapped: Vec::new(),
        warnings: Vec::new(),
    };
    for (i, p) in scene.ports.iter().enumerate() {
        let id = SceneId::Port(PortId(i as u32));
        let edges = f
            .snap(id, p.region, Need::Length(p.direction))?
            .edges(p.direction);
        let label = scene.spec_label(id);
        let spec = LumpedPortSpec::new(
            label,
            p.direction,
            edges.offset_u32(),
            edges.size_u32(),
            p.impedance_ohms as f32,
        );
        d.add_port(if p.driven { spec } else { spec.passive() })?;
    }
    for (i, l) in scene.loads.iter().enumerate() {
        let id = SceneId::Load(LoadId(i as u32));
        let edges = f
            .snap(id, l.region, Need::Length(l.direction))?
            .edges(l.direction);
        d.add_lumped_element(LumpedElement {
            direction: l.direction,
            offset: edges.offset_u32(),
            size: edges.size_u32(),
            kind: l.kind,
        })?;
        lumped_sources.push(vec![id]);
    }
    for (i, s) in scene.sources.iter().enumerate() {
        let id = SceneId::Source(SourceId(i as u32));
        let edges = f
            .snap(id, s.region, Need::Length(s.direction))?
            .edges(s.direction);
        let label = scene.spec_label(id);
        d.add_source(SourceSpec::new(
            label,
            edges.offset_u32(),
            edges.size_u32(),
            s.direction,
            0.0,
        ))?;
    }
    for (i, p) in scene.probes.iter().enumerate() {
        let id = SceneId::Probe(ProbeId(i as u32));
        let need = match p.measure {
            Measure::Voltage(a) => Need::Length(a),
            Measure::Current(n) => Need::Flat(n),
            Measure::Electric(..) | Measure::Magnetic(..) => Need::Nothing,
        };
        let b = f.snap(id, p.region, need)?;
        d.add_probe(probe_spec(scene.spec_label(id), &b, p.measure, &grid))?;
    }
    for (i, ff) in scene.far_fields.iter().enumerate() {
        let id = SceneId::FarField(FarFieldId(i as u32));
        let b = match ff.region {
            FarFieldRegion::Box(region) => f.snap(id, region, Need::Closed)?,
            FarFieldRegion::Inset(cells) => {
                let b = inset_box(&grid, cells).ok_or_else(|| {
                    FdtdError::Meshing(format!(
                        "{}: an inset of {cells} cells leaves no interior",
                        scene.describe(id)
                    ))
                })?;
                f.snapped.push((id, b));
                b
            }
        };
        let mut spec = NtffProbeSpec::box_region(
            scene.spec_label(id),
            b.lo.map(|v| v as u32),
            (b.hi - b.lo).map(|v| v as u32),
            ff.freqs_hz.clone(),
        );
        let f_max_hz = ff.freqs_hz.iter().copied().fold(mesher.f_max_hz, f64::max);
        let stride = NtffProbeSpec::steps_between_samples(f_max_hz, d.dt);
        spec = spec.with_sample_stride(stride);
        if let Some(t) = ff.decay_time_s {
            spec = spec.with_decay((-(stride as f64) * d.dt / t).exp() as f32);
        }
        d.add_far_field(spec)?;
    }
    for (i, port) in scene.line_ports.iter().enumerate() {
        let id = SceneId::LinePort(LinePortId(i as u32));
        let spec = line_port_spec(&mut f, &d.cut_copper, id, port)?;
        d.add_line_port(spec)?;
    }
    d.validate()?;

    warnings.append(&mut f.warnings);
    let snapped = f.snapped;
    let report = MeshReport::build(
        scene,
        grid,
        volume,
        sheet_planes,
        pec_sheet_sources,
        lumped_sources,
        snapped,
        warnings,
    );
    Ok((d, report))
}

/// `settings` with its thickness replaced by the grid's extruded boundary cells.
fn pml_config(grid: &MeshGrid, settings: &PmlConfig) -> PmlConfig {
    let mut pml = settings.clone();
    pml.thickness = Vector3::from_axes(|a| {
        let (neg, pos) = grid.boundary_cells.axis(a);
        PmlFaceThickness { neg, pos }
    });
    pml
}

pub(super) fn is_pec(scene: &ContinuousScene, id: MaterialId) -> bool {
    scene
        .material(id)
        .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
}

/// From the centre of the first interior cell to the centre of the last, per axis. Clamping onto
/// cell centres rather than onto the interior's faces keeps the point strictly inside shapes
/// that end on a domain face, which contain their `min` face but not their `max`.
pub(super) fn interior_bounds(grid: &MeshGrid) -> Aabb {
    let inner = grid.interior();
    let centre = |n: Vector3<usize>| Vector3::from_axes(|a| grid.cell_center(a, *n.get_axis(a)));
    Aabb::new(
        centre(inner.lo),
        centre(inner.hi.map(|n| n.saturating_sub(1))),
    )
}

/// `p` moved onto the outermost interior cell along every axis where it lies in the PML, so a
/// boundary cell takes the material of the domain-face cell it extends: structures that reach
/// the face (a line, a substrate, a ground plane) continue through the absorber instead of
/// stopping at it.
pub(super) fn onto_interior(inner: &Aabb, p: Vector3<f64>) -> Vector3<f64> {
    Vector3::from_axes(|a| {
        let (lo, hi) = inner.axis_range(a);
        p.get_axis(a).clamp(lo, hi)
    })
}

/// A shape of the scene and its bounding box.
pub(super) struct Placed<'a> {
    pub id: ShapeId,
    pub op: &'a CsgOp,
    bounds: Aabb,
}

impl<'a> Placed<'a> {
    /// The shapes of `scene`, in its order.
    pub fn all_of(scene: &'a ContinuousScene) -> Vec<Self> {
        scene.shapes().map(|(id, op)| Self { id, op, bounds: op.shape().aabb() }).collect()
    }

    /// Whether the shape may contain a point of the interval from `lo` to `hi` along `axis`.
    pub fn reaches(&self, axis: Axis3D, (lo, hi): (f64, f64)) -> bool {
        /// More than rounding errors in a bounding box (metres).
        const TOLERANCE_M: f64 = 1.0e-9;
        let (min, max) = self.bounds.axis_range(axis);
        lo <= max + TOLERANCE_M && hi >= min - TOLERANCE_M
    }
}

/// Samples every cell at `n_sub³` points. The cell's material is the most-sampled one (ties to
/// the higher id), its owner the shape owning most samples of that material (ties to the later
/// shape), and ε, σ, μ and the loss the mean over all samples. Samples in the PML are taken on the
/// domain face they extend ([`onto_interior`]).
pub(super) fn sample_volume(scene: &ContinuousScene, grid: &MeshGrid, n_sub: usize) -> Volume {
    let inner = interior_bounds(grid);
    let shape = grid.size.into_ndarray_shape();
    let mut v = Volume {
        materials: Array3::zeros(shape),
        owners: Array3::from_elem(shape, None),
        epsilon_r: Array3::from_elem(shape, AIR_EPSILON_R),
        sigma_k: Array3::zeros(shape),
        mu_r: Array3::from_elem(shape, VACUUM_MU_R),
        loss_tangent: Array3::zeros(shape),
        samples_per_cell: (n_sub * n_sub * n_sub) as u32,
        mixed_cells: BTreeMap::new(),
    };
    let inv_n = 1.0 / n_sub as f64;
    // Shape ids are painter's positions, so "later shape" is the larger id; `None` ranks lowest.
    let rank = |o: Option<ShapeId>| o.map_or(0, |id| id.index() + 1);
    let mut counts: Vec<(MaterialId, u32)> = Vec::new();
    let mut owner_counts: Vec<(MaterialId, Option<ShapeId>, u32)> = Vec::new();

    // Only the shapes that reach a cell matter to it. Most are small, or on another layer.
    let mut solids = Placed::all_of(scene);
    solids.retain(|solid| !solid.op.shape().is_sheet());
    let extent = |axis: Axis3D, start: f64, width: f64| {
        let (lo, hi) = inner.axis_range(axis);
        (start.clamp(lo, hi), (start + width).clamp(lo, hi))
    };
    for k in 0..grid.size.z {
        let (z0, dz) = (grid.lines.z[k], grid.spacing.z[k]);
        let in_layer: Vec<&Placed> =
            solids.iter().filter(|s| s.reaches(Axis3D::Z, extent(Axis3D::Z, z0, dz))).collect();
        for j in 0..grid.size.y {
            let (y0, dy) = (grid.lines.y[j], grid.spacing.y[j]);
            let in_row: Vec<&Placed> = in_layer
                .iter()
                .copied()
                .filter(|s| s.reaches(Axis3D::Y, extent(Axis3D::Y, y0, dy)))
                .collect();
            for i in 0..grid.size.x {
                let (x0, dx) = (grid.lines.x[i], grid.spacing.x[i]);
                let along_x = extent(Axis3D::X, x0, dx);
                let eval = |p: Vector3<f64>| {
                    let in_cell = in_row.iter().filter(|s| s.reaches(Axis3D::X, along_x));
                    ContinuousScene::eval_volume_of(in_cell.map(|s| (s.id, s.op)), |_, shape| shape.contains_volume(p))
                };
                let idx = [k, j, i];
                if n_sub == 1 {
                    let p = Vector3::new(x0 + 0.5 * dx, y0 + 0.5 * dy, z0 + 0.5 * dz);
                    let (mat, owner) = eval(onto_interior(&inner, p));
                    v.materials[idx] = mat.0;
                    v.owners[idx] = owner;
                    v.set_cell(idx, CellProps::of(scene, mat));
                    continue;
                }

                counts.clear();
                owner_counts.clear();
                for sz in 0..n_sub {
                    let pz = z0 + (sz as f64 + 0.5) * inv_n * dz;
                    for sy in 0..n_sub {
                        let py = y0 + (sy as f64 + 0.5) * inv_n * dy;
                        for sx in 0..n_sub {
                            let px = x0 + (sx as f64 + 0.5) * inv_n * dx;
                            let p = onto_interior(&inner, Vector3::new(px, py, pz));
                            let (mat, owner) = eval(p);
                            match counts.iter_mut().find(|(m, _)| *m == mat) {
                                Some(c) => c.1 += 1,
                                None => counts.push((mat, 1)),
                            }
                            match owner_counts
                                .iter_mut()
                                .find(|(m, o, _)| *m == mat && *o == owner)
                            {
                                Some(c) => c.2 += 1,
                                None => owner_counts.push((mat, owner, 1)),
                            }
                        }
                    }
                }
                let dominant = counts
                    .iter()
                    .max_by_key(|&&(m, n)| (n, m))
                    .map_or(MaterialId::AIR, |&(m, _)| m);
                v.materials[idx] = dominant.0;
                v.owners[idx] = owner_counts
                    .iter()
                    .filter(|(m, _, _)| *m == dominant)
                    .max_by_key(|&&(_, o, n)| (n, rank(o)))
                    .and_then(|&(_, o, _)| o);
                v.set_cell(idx, CellProps::mean(counts.iter().map(|&(m, n)| (CellProps::of(scene, m), n))));
                if counts.len() > 1 {
                    let mut mix = counts.clone();
                    mix.sort_by_key(|&(m, _)| m);
                    v.mixed_cells.insert(idx, mix);
                }
            }
        }
    }
    v
}

/// Samples every grid plane an added sheet lies on, at each tangential cell centre.
fn sample_sheets(
    scene: &ContinuousScene,
    grid: &MeshGrid,
    tol: f64,
) -> FdtdResult<Vec<SheetPlane>> {
    let mut planes: BTreeSet<(u8, usize)> = BTreeSet::new();
    for (id, op) in scene.shapes() {
        if let CsgOp::Add { shape, .. } = op
            && let Some((normal, coord)) = shape.sheet_plane()
        {
            let (line, err) = grid.nearest_line(normal, coord);
            if err.abs() > tol {
                return Err(FdtdError::Meshing(format!(
                    "{} at {}={coord} is {err} from the nearest grid line (tolerance {tol})",
                    scene.describe(id),
                    normal.label()
                )));
            }
            planes.insert((normal as u8, line));
        }
    }

    let inner = interior_bounds(grid);
    let mut out = Vec::with_capacity(planes.len());
    for (axis, plane_index) in planes {
        let normal = Axis3D::ALL[axis as usize];
        let (u_ax, v_ax) = sheet_tangential_axes(normal);
        let coord = grid.lines.get_axis(normal)[plane_index];
        let (nu, nv) = (*grid.size.get_axis(u_ax), *grid.size.get_axis(v_ax));
        let mut cells = vec![None; nu * nv];
        let mut owners = vec![None; nu * nv];
        // Like the volume, sheets that reach a domain face continue through the PML.
        let (u_lo, u_hi) = inner.axis_range(u_ax);
        let (v_lo, v_hi) = inner.axis_range(v_ax);
        for iv in 0..nv {
            let v_mid = grid.cell_center(v_ax, iv).clamp(v_lo, v_hi);
            for iu in 0..nu {
                let u_mid = grid.cell_center(u_ax, iu).clamp(u_lo, u_hi);
                let (mat, owner) = scene.eval_sheet(normal, coord, u_mid, v_mid, tol);
                cells[iv * nu + iu] = mat;
                owners[iv * nu + iu] = owner;
            }
        }
        out.push(SheetPlane {
            normal,
            plane_index,
            nu,
            nv,
            cells,
            owners,
        });
    }
    Ok(out)
}

fn unique(mut ids: Vec<ShapeId>) -> Vec<ShapeId> {
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Greedy maximal rectangles over the PEC cells of every sheet plane, with the shapes owning
/// each rectangle's cells.
fn pec_sheets(
    scene: &ContinuousScene,
    planes: &[SheetPlane],
) -> (Vec<PecSheet>, Vec<Vec<ShapeId>>) {
    let mut sheets = Vec::new();
    let mut sources = Vec::new();
    for plane in planes {
        let (nu, nv) = (plane.nu, plane.nv);
        let mut mask: Vec<bool> = plane
            .cells
            .iter()
            .map(|c| c.is_some_and(|id| is_pec(scene, id)))
            .collect();
        for iv in 0..nv {
            let mut iu = 0;
            while iu < nu {
                if !mask[iv * nu + iu] {
                    iu += 1;
                    continue;
                }
                let u_start = iu;
                while iu < nu && mask[iv * nu + iu] {
                    iu += 1;
                }
                let mut v_end = iv + 1;
                while v_end < nv && (u_start..iu).all(|u| mask[v_end * nu + u]) {
                    v_end += 1;
                }
                let mut owners = Vec::new();
                for v in iv..v_end {
                    for u in u_start..iu {
                        mask[v * nu + u] = false;
                        owners.extend(plane.owner(u, v));
                    }
                }
                sheets.push(PecSheet {
                    normal: plane.normal,
                    plane_index: plane.plane_index,
                    u_range: u_start..iu,
                    v_range: iv..v_end,
                });
                sources.push(unique(owners));
            }
        }
    }
    (sheets, sources)
}

/// PEC edges around the volumetric PEC cells, packed into greedy maximal boxes of cells that one
/// shape owns, with that shape. Each box gives three elements (its `x`, `y` and `z` edges).
///
/// A box of cells shorts exactly the edges its cells would one by one, so the packing changes
/// only how many elements there are: a cylinder along `z` is one box per row of its cross-section
/// instead of one per row per layer. Boxes never span two shapes, so every element traces back to
/// one declaration.
fn solid_pec_edges(
    scene: &ContinuousScene,
    volume: &Volume,
) -> (Vec<LumpedElement>, Vec<Vec<ShapeId>>) {
    let mats = &volume.materials;
    let (nz, ny, nx) = mats.dim();
    let pec: Vec<bool> = (0..scene.materials().len())
        .map(|m| is_pec(scene, MaterialId(m as u16)))
        .collect();
    // The box a cell can join: `Some(owner)` for a PEC cell, `None` for anything else.
    let group = |k: usize, j: usize, i: usize| {
        pec.get(usize::from(mats[[k, j, i]]))
            .copied()
            .unwrap_or(false)
            .then(|| volume.owners[[k, j, i]])
    };
    let mut claimed = Array3::from_elem((nz, ny, nx), false);
    let mut elements = Vec::new();
    let mut sources = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if claimed[[k, j, i]] {
                    continue;
                }
                let Some(owner) = group(k, j, i) else {
                    continue;
                };
                let free = |kk: usize, jj: usize, ii: usize| {
                    !claimed[[kk, jj, ii]] && group(kk, jj, ii) == Some(owner)
                };
                // Grow along x, then whole rows along y, then whole slabs along z.
                let mut i1 = i + 1;
                while i1 < nx && free(k, j, i1) {
                    i1 += 1;
                }
                let mut j1 = j + 1;
                while j1 < ny && (i..i1).all(|ii| free(k, j1, ii)) {
                    j1 += 1;
                }
                let mut k1 = k + 1;
                while k1 < nz && (j..j1).all(|jj| (i..i1).all(|ii| free(k1, jj, ii))) {
                    k1 += 1;
                }
                for kk in k..k1 {
                    for jj in j..j1 {
                        for ii in i..i1 {
                            claimed[[kk, jj, ii]] = true;
                        }
                    }
                }
                let (sx, sy, sz) = ((i1 - i) as u32, (j1 - j) as u32, (k1 - k) as u32);
                let offset = Vector3::new(i as u32, j as u32, k as u32);
                sources.extend(std::iter::repeat_n(owner.into_iter().collect(), 3));
                for (direction, size) in [
                    (Axis3D::X, Vector3::new(sx, sy + 1, sz + 1)),
                    (Axis3D::Y, Vector3::new(sx + 1, sy, sz + 1)),
                    (Axis3D::Z, Vector3::new(sx + 1, sy + 1, sz)),
                ] {
                    elements.push(LumpedElement {
                        direction,
                        offset,
                        size,
                        kind: LumpedKind::Pec,
                    });
                }
            }
        }
    }
    (elements, sources)
}

/// What a feature's snapped box must look like.
#[derive(Clone, Copy)]
enum Need {
    Nothing,
    /// At least one cell along the axis.
    Length(Axis3D),
    /// Flat on the axis.
    Flat(Axis3D),
    /// At least one cell along every axis.
    Closed,
}

struct Features<'a> {
    scene: &'a ContinuousScene,
    grid: &'a MeshGrid,
    snapped: Vec<(SceneId, NodeBox)>,
    warnings: Vec<String>,
}

impl Features<'_> {
    /// Snaps `region` to the nearest grid lines, checks its shape, and warns when a snapped
    /// extent differs from the declared one by more than 10%.
    fn snap(&mut self, id: SceneId, region: crate::scene::Aabb, need: Need) -> FdtdResult<NodeBox> {
        let who = || self.scene.describe(id);
        let b = self
            .grid
            .snap_box(region)
            .map_err(|e| FdtdError::Meshing(format!("{}: {e}", who())))?;
        let short = |a: Axis3D| {
            FdtdError::Meshing(format!(
                "{}: snapped to zero length along {}; refine the grid there",
                who(),
                a.label()
            ))
        };
        match need {
            Need::Nothing => {}
            Need::Length(a) if b.is_flat(a) => return Err(short(a)),
            Need::Flat(a) if !b.is_flat(a) => {
                return Err(FdtdError::Meshing(format!(
                    "{}: a current surface must be flat on {}",
                    who(),
                    a.label()
                )));
            }
            Need::Closed => {
                if let Some(a) = Axis3D::ALL.into_iter().find(|&a| b.is_flat(a)) {
                    return Err(short(a));
                }
            }
            Need::Length(_) | Need::Flat(_) => {}
        }
        let snapped = self.grid.aabb(&b);
        for a in Axis3D::ALL {
            let declared = region.axis_range(a).1 - region.axis_range(a).0;
            let got = snapped.axis_range(a).1 - snapped.axis_range(a).0;
            if declared > 0.0 && (got - declared).abs() > 0.1 * declared {
                self.warnings.push(format!(
                    "{} snapped from {:.4} mm to {:.4} mm along {}",
                    who(),
                    declared * 1e3,
                    got * 1e3,
                    a.label()
                ));
            }
        }
        self.snapped.push((id, b));
        Ok(b)
    }
}

/// `b` clipped to the grid's extent.
fn clip_to_grid(grid: &MeshGrid, b: Aabb) -> Aabb {
    let g = grid.bounds();
    let mut out = b;
    for axis in Axis3D::ALL {
        let (lo, hi) = g.axis_range(axis);
        let a = out.min.get_axis_mut(axis);
        *a = a.clamp(lo, hi);
        let a = out.max.get_axis_mut(axis);
        *a = a.clamp(lo, hi);
    }
    out
}

/// Lowers a [`LinePort`] to its voltage and current probes on the snapped grid.
fn line_port_spec(f: &mut Features, cut: &CutCopper, id: SceneId, port: &LinePort) -> FdtdResult<LinePortSpec> {
    let (scene, grid) = (f.scene, f.grid);
    let who = || scene.describe(id);
    let fail = |msg: String| FdtdError::Meshing(format!("{}: {msg}", who()));
    let layout = scene
        .line_port_layout(port)
        .map_err(|e| fail(e.to_string()))?;
    let b = f.snap(id, clip_to_grid(grid, layout.region), Need::Flat(port.axis))?;
    let s = grid
        .snap_box(clip_to_grid(grid, layout.signal))
        .map_err(|e| fail(e.to_string()))?;
    let (p, gap, across) = (port.axis, layout.gap, layout.across);
    let size = grid.size;
    let n = |v: Vector3<usize>, a: Axis3D| *v.get_axis(a);

    let plane = n(b.lo, p);
    if plane < 1 || plane >= n(size, p) {
        return Err(fail(format!(
            "the plane snapped to node {plane} on {}; the current needs an edge either side",
            p.label()
        )));
    }
    let ref_face = n(b.lo, gap);
    let sig_face = n(s.lo, gap);
    if sig_face <= ref_face {
        return Err(fail(format!(
            "the gap between reference and signal snapped to zero length along {}",
            gap.label()
        )));
    }
    let label = scene.spec_label(id);
    let at = |pv: usize, gv: usize, wv: usize| {
        let mut v = Vector3::new(0u32, 0, 0);
        *v.get_axis_mut(p) = pv as u32;
        *v.get_axis_mut(gap) = gv as u32;
        *v.get_axis_mut(across) = wv as u32;
        v
    };

    // Voltage: the line across the gap, under the middle of the signal.
    let w_centre = (n(s.lo, across) + n(s.hi, across)) / 2;
    // Where a slanted side cuts the last edge, some of the voltage is on that edge. It is 0 on edges inside of copper.
    let r = grid
        .snap_box(clip_to_grid(grid, layout.reference))
        .map_err(|e| fail(e.to_string()))?;
    let is_cut = |node: usize| {
        let edge = at(plane, node, w_centre).map(|v| v as usize);
        cut.free_edge(gap, flatten(gap.edge_shape(size), edge)).is_some_and(|free| free > 0.0)
    };
    let (mut v_lo, mut v_hi) = (ref_face, sig_face);
    while v_lo > (n(r.lo, gap) + ref_face) / 2 && is_cut(v_lo - 1) {
        v_lo -= 1;
    }
    while v_hi < (sig_face + n(s.hi, gap)) / 2 && is_cut(v_hi) {
        v_hi += 1;
    }
    let voltage = ProbeSpec::line_voltage(
        format!("{label}_v"),
        gap,
        at(plane, v_lo, w_centre),
        (v_hi - v_lo) as u32,
    );

    // Current: the loop around the signal, on the edges either side of the plane.
    let w0 = n(b.lo, across).max(1);
    let w1 = n(b.hi, across).min(n(size, across) - 1);
    let g1 = n(b.hi, gap).min(n(size, gap) - 1);
    if w1 < w0 || g1 < sig_face {
        return Err(fail(
            "the current loop around the signal is empty".to_owned(),
        ));
    }
    let current = ProbeSpec::edge_current(
        format!("{label}_i"),
        p,
        at(plane - 1, sig_face, w0),
        at(2, g1 - sig_face + 1, w1 - w0 + 1),
    );
    Ok(LinePortSpec {
        label,
        axis: p,
        plane_index: plane,
        voltage,
        current,
    })
}

/// The grid interior shrunk by `cells` on every face, if anything is left.
fn inset_box(grid: &MeshGrid, cells: usize) -> Option<NodeBox> {
    let inner = grid.interior();
    let fits = Axis3D::ALL.into_iter().all(|a| inner.extent(a) > 2 * cells);
    let c = Vector3::new(cells, cells, cells);
    fits.then(|| NodeBox {
        lo: inner.lo + c,
        hi: inner.hi - c,
    })
}

/// Clamps a possibly empty block to at least one element per axis, inside `shape`.
fn at_least_one(mut b: IndexBlock, shape: Vector3<usize>) -> IndexBlock {
    for axis in Axis3D::ALL {
        if *b.size.get_axis(axis) == 0 {
            let o = b.offset.get_axis_mut(axis);
            *o = (*o).min(shape.get_axis(axis) - 1);
            *b.size.get_axis_mut(axis) = 1;
        }
    }
    b
}

fn probe_spec(label: String, b: &NodeBox, measure: Measure, grid: &MeshGrid) -> ScaledProbeSpec {
    let spec = |field, block: IndexBlock, reduction| {
        ProbeSpec::box_probe(
            label.clone(),
            field,
            block.offset_u32(),
            block.size_u32(),
            reduction,
        )
    };
    let size = grid.size;
    match measure {
        Measure::Electric(a, r) => {
            let block = at_least_one(b.edges(a), a.edge_shape(size));
            // Edge voltage / edge length = E (exact for uniform spacing along `a`).
            let dl = grid.spacing.get_axis(a)[block.range(a)].iter().sum::<f64>()
                / *block.size.get_axis(a) as f64;
            ScaledProbeSpec {
                spec: spec(FieldComponent::Voltage(a), block, r),
                scale: 1.0 / dl,
            }
        }
        Measure::Magnetic(a, r) => {
            let block = at_least_one(b.faces(a), a.face_shape(size));
            spec(FieldComponent::Current(a), block, r).into()
        }
        Measure::Voltage(a) => ScaledProbeSpec {
            spec: spec(FieldComponent::Voltage(a), b.edges(a), ProbeReduction::Mean),
            scale: b.extent(a) as f64,
        },
        Measure::Current(n) => {
            // The circuital edge currents on the one or two cell layers either side of the
            // plane, averaged.
            let plane = *b.lo.get_axis(n);
            let first = plane.saturating_sub(1);
            let last = plane.min(size.get_axis(n) - 1);
            let layers = last - first + 1;
            let mut block = b.nodes();
            *block.offset.get_axis_mut(n) = first;
            *block.size.get_axis_mut(n) = layers;
            ScaledProbeSpec {
                spec: spec(FieldComponent::EdgeCurrent(n), block, ProbeReduction::Sum),
                scale: 1.0 / layers as f64,
            }
        }
    }
}
