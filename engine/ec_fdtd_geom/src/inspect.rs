//! CPU-side scene inspection for debugging views: every drawable thing from every pipeline stage
//! (CSG ops, semantic features, lowered FDTD items), tagged with the [`EntityId`] that produced
//! it, plus ray picking against the scene and the raster.
//!
//! Renderers draw [`InspectItem`]s; UIs turn clicks into [`PickHit`]s / [`CellHit`]s and keep a
//! single selection keyed by entity id, so selecting something in one view highlights everything
//! derived from it in every other view. Nothing here touches the GPU.

use cgmath::{InnerSpace, Vector3};
use em_geom::{
    Aabb, AnchorSource, CsgOp, EntityId, Feature, GeometryScene, GradedGrid3D, GridAnchor,
    MaterialId, NodeBox, SceneRaster,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::Array3;

use crate::compile::{CompiledScene, LoweredFeature};

/// Which pipeline stage an item belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// A CSG op as declared.
    Csg,
    /// A semantic feature as snapped to the grid.
    Feature,
    /// Something the FDTD lowering created (PEC sheet rectangle, lumped edge block).
    Lowered,
}

/// What an [`InspectItem`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ItemKind {
    AddOp,
    SubtractOp,
    Port,
    Load,
    Excitation,
    Observable,
    /// `setup.pec_sheets[index]`.
    PecSheet {
        index: usize,
    },
    /// `setup.lumped_elements[index]`.
    LumpedElement {
        index: usize,
    },
}

/// One drawable, pickable item.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectItem {
    /// The entity this item comes from.
    pub id: EntityId,
    pub stage: Stage,
    pub kind: ItemKind,
    pub label: String,
    /// Physical extent in metres (flat on an axis for sheets, planes, and points).
    pub aabb: Aabb,
    /// Acting direction for two-terminal features and lumped elements.
    pub direction: Option<Axis3D>,
}

/// A ray hit on an entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    pub id: EntityId,
    pub kind: ItemKind,
    /// Distance along the (normalised) ray, in metres.
    pub t: f64,
}

/// A ray hit on a raster cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellHit {
    pub cell: Vector3<usize>,
    pub t: f64,
    pub material: MaterialId,
    pub owner: Option<EntityId>,
}

/// Every inspectable item of a scene and (optionally) its compilation.
#[derive(Clone, Debug, Default)]
pub struct SceneInspector {
    pub items: Vec<InspectItem>,
}

impl SceneInspector {
    /// Items for the scene's ops and, if `compiled` is given, its features and lowered items.
    pub fn new(scene: &GeometryScene, compiled: Option<&CompiledScene>) -> Self {
        let mut items = Vec::new();
        for (id, op) in scene.entries() {
            items.push(InspectItem {
                id,
                stage: Stage::Csg,
                kind: match op {
                    CsgOp::Add { .. } => ItemKind::AddOp,
                    CsgOp::Subtract { .. } => ItemKind::SubtractOp,
                },
                label: scene.describe(id),
                aabb: op.primitive().aabb(),
                direction: None,
            });
        }
        if let Some(c) = compiled {
            push_compiled(scene, c, &mut items);
        }
        Self { items }
    }

    /// Every item derived from `id`, in any stage.
    pub fn items_for(&self, id: EntityId) -> impl Iterator<Item = &InspectItem> + '_ {
        self.items.iter().filter(move |i| i.id == id)
    }

    /// All entities hit by a ray from `origin` along `dir`, nearest first.
    ///
    /// Ops are hit on their exact primitive surface (sphere tracing the primitive's SDF, with
    /// sheets thickened by `tolerance`); features are hit on their snapped boxes, also thickened
    /// by `tolerance` so flat ports and probes stay clickable.
    pub fn pick(
        &self,
        scene: &GeometryScene,
        origin: Vector3<f64>,
        dir: Vector3<f64>,
        tolerance: f64,
    ) -> Vec<PickHit> {
        let dir = dir.normalize();
        let mut hits = Vec::new();
        for item in &self.items {
            let t = match item.stage {
                Stage::Csg => scene
                    .op_index(item.id)
                    .map(|i| &scene.ops()[i])
                    .and_then(|op| {
                        trace_primitive(op.primitive(), &item.aabb, origin, dir, tolerance)
                    }),
                Stage::Feature => {
                    ray_box(origin, dir, &inflate(item.aabb, tolerance)).map(|(t0, _)| t0)
                }
                Stage::Lowered => None,
            };
            if let Some(t) = t {
                hits.push(PickHit {
                    id: item.id,
                    kind: item.kind,
                    t,
                });
            }
        }
        hits.sort_by(|a, b| a.t.total_cmp(&b.t));
        hits
    }
}

/// The first non-air cell along a ray through `raster`'s grid (by exact DDA over the grid
/// lines), with its material and owning op.
pub fn pick_cell(raster: &SceneRaster, origin: Vector3<f64>, dir: Vector3<f64>) -> Option<CellHit> {
    let grid = &raster.grid;
    let dir = dir.normalize();
    let (t0, t1) = ray_box(origin, dir, &grid.bounds())?;
    let mut t = t0.max(0.0);
    let span = t1 - t;
    let p = origin + dir * (t + span * 1e-9);
    let mut cell = Vector3::new(0usize, 0, 0);
    for axis in Axis3D::ALL {
        let lines = grid.lines.get_axis(axis);
        let n = *grid.size.get_axis(axis);
        let c = lines
            .partition_point(|&v| v <= *p.get_axis(axis))
            .saturating_sub(1);
        *cell.get_axis_mut(axis) = c.min(n - 1);
    }
    let step = |axis: Axis3D| {
        if *dir.get_axis(axis) >= 0.0 {
            1isize
        } else {
            -1
        }
    };
    let next_t = |axis: Axis3D, c: usize| -> f64 {
        let d = *dir.get_axis(axis);
        if d.abs() < 1e-300 {
            return f64::INFINITY;
        }
        let lines = grid.lines.get_axis(axis);
        let plane = if d > 0.0 { lines[c + 1] } else { lines[c] };
        (plane - origin.get_axis(axis)) / d
    };
    let mut t_next = Vector3::new(
        next_t(Axis3D::X, cell.x),
        next_t(Axis3D::Y, cell.y),
        next_t(Axis3D::Z, cell.z),
    );
    let max_steps = grid.size.x + grid.size.y + grid.size.z + 3;
    for _ in 0..max_steps {
        let m = raster.cell_materials[[cell.z, cell.y, cell.x]];
        if m != MaterialId::AIR.0 {
            return Some(CellHit {
                cell,
                t,
                material: MaterialId(m),
                owner: raster.cell_owner[[cell.z, cell.y, cell.x]],
            });
        }
        let axis = if t_next.x <= t_next.y && t_next.x <= t_next.z {
            Axis3D::X
        } else if t_next.y <= t_next.z {
            Axis3D::Y
        } else {
            Axis3D::Z
        };
        t = *t_next.get_axis(axis);
        if t > t1 {
            return None;
        }
        let c = *cell.get_axis(axis) as isize + step(axis);
        if c < 0 || c >= *grid.size.get_axis(axis) as isize {
            return None;
        }
        *cell.get_axis_mut(axis) = c as usize;
        *t_next.get_axis_mut(axis) = next_t(axis, c as usize);
    }
    None
}

fn inflate(b: Aabb, d: f64) -> Aabb {
    let v = Vector3::new(d, d, d);
    Aabb::new(b.min - v, b.max + v)
}

/// Entry and exit distances of a ray through a box, if it hits in front of the origin.
fn ray_box(origin: Vector3<f64>, dir: Vector3<f64>, b: &Aabb) -> Option<(f64, f64)> {
    let mut t0 = f64::NEG_INFINITY;
    let mut t1 = f64::INFINITY;
    for axis in Axis3D::ALL {
        let o = *origin.get_axis(axis);
        let d = *dir.get_axis(axis);
        let (lo, hi) = (*b.min.get_axis(axis), *b.max.get_axis(axis));
        if d.abs() < 1e-300 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let (a, c) = ((lo - o) / d, (hi - o) / d);
        t0 = t0.max(a.min(c));
        t1 = t1.min(a.max(c));
    }
    (t1 >= t0.max(0.0)).then_some((t0.max(0.0), t1))
}

/// Sphere-traces `prim`'s SDF between the ray's entry and exit of its (inflated) AABB.
fn trace_primitive(
    prim: &em_geom::Primitive,
    aabb: &Aabb,
    origin: Vector3<f64>,
    dir: Vector3<f64>,
    tolerance: f64,
) -> Option<f64> {
    let (mut t, t_end) = ray_box(origin, dir, &inflate(*aabb, tolerance))?;
    let shell = if prim.is_sheet() {
        tolerance
    } else {
        tolerance * 1e-3
    };
    for _ in 0..256 {
        let d = prim.sdf(origin + dir * t);
        if d <= shell {
            return Some(t);
        }
        t += (d - shell).max(tolerance * 1e-3);
        if t > t_end {
            return None;
        }
    }
    None
}

fn node_box_aabb(grid: &GradedGrid3D, b: &NodeBox) -> Aabb {
    grid.map().aabb(b)
}

fn push_compiled(scene: &GeometryScene, c: &CompiledScene, items: &mut Vec<InspectItem>) {
    let grid = c.grid();
    for f in &c.features {
        let Some(feature) = scene.feature(f.id) else {
            continue;
        };
        let (kind, direction) = match feature {
            Feature::Port(p) => (ItemKind::Port, Some(p.direction)),
            Feature::LumpedLoad(l) => (ItemKind::Load, Some(l.direction)),
            Feature::Excitation(e) => (ItemKind::Excitation, Some(e.direction)),
            Feature::Observable(_) => (ItemKind::Observable, None),
        };
        items.push(InspectItem {
            id: f.id,
            stage: Stage::Feature,
            kind,
            label: scene.describe(f.id),
            aabb: node_box_aabb(grid, &f.node_box),
            direction,
        });
        let lumped = match &f.lowered {
            LoweredFeature::Port { lumped_index, .. }
            | LoweredFeature::Load { lumped_index, .. } => Some(*lumped_index),
            _ => None,
        };
        if let Some(index) = lumped {
            let e = &c.setup.lumped_elements[index];
            items.push(InspectItem {
                id: f.id,
                stage: Stage::Lowered,
                kind: ItemKind::LumpedElement { index },
                label: format!("setup.lumped_elements[{index}]"),
                aabb: node_box_aabb(grid, &edge_block_nodes(e.direction, e.offset, e.size)),
                direction: Some(e.direction),
            });
        }
    }
    for (index, (sheet, sources)) in c
        .raster
        .pec_sheets
        .iter()
        .zip(&c.raster.pec_sheet_sources)
        .enumerate()
    {
        let (u, v) = em_geom::sheet_tangential_axes(sheet.normal);
        let mut lo = Vector3::new(0, 0, 0);
        let mut hi = Vector3::new(0, 0, 0);
        *lo.get_axis_mut(sheet.normal) = sheet.plane_index;
        *hi.get_axis_mut(sheet.normal) = sheet.plane_index;
        *lo.get_axis_mut(u) = sheet.u_range.start;
        *hi.get_axis_mut(u) = sheet.u_range.end;
        *lo.get_axis_mut(v) = sheet.v_range.start;
        *hi.get_axis_mut(v) = sheet.v_range.end;
        let aabb = node_box_aabb(grid, &NodeBox { lo, hi });
        for &id in sources {
            items.push(InspectItem {
                id,
                stage: Stage::Lowered,
                kind: ItemKind::PecSheet { index },
                label: format!("setup.pec_sheets[{index}]"),
                aabb,
                direction: None,
            });
        }
    }
    for (index, (e, sources)) in c
        .raster
        .pec_lumped
        .iter()
        .zip(&c.raster.pec_lumped_sources)
        .enumerate()
    {
        let aabb = node_box_aabb(grid, &edge_block_nodes(e.direction, e.offset, e.size));
        for &id in sources {
            items.push(InspectItem {
                id,
                stage: Stage::Lowered,
                kind: ItemKind::LumpedElement { index },
                label: format!("setup.lumped_elements[{index}] (PEC)"),
                aabb,
                direction: Some(e.direction),
            });
        }
    }
}

/// The node box spanned by an edge block along `direction`: cells along it, nodes across.
fn edge_block_nodes(direction: Axis3D, offset: Vector3<u32>, size: Vector3<u32>) -> NodeBox {
    let lo = offset.map(|v| v as usize);
    let mut hi = (offset + size).map(|v| v as usize);
    for axis in Axis3D::ALL {
        if axis != direction {
            *hi.get_axis_mut(axis) -= 1;
        }
    }
    NodeBox { lo, hi }
}

/// Why a grid line is where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LineKind {
    /// Forced by one or more [`AnchorSource`]s (op faces, feature faces, overrides, domain ends).
    Anchor,
    /// Placed by the grader between two anchors.
    Fill,
    /// Inside the extruded boundary cells (the PML for time-domain grids).
    Boundary,
}

/// One grid line on one axis, with what placed it and the cells either side.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshLine {
    pub axis: Axis3D,
    /// Index into `grid.lines[axis]`.
    pub index: usize,
    pub coord: f64,
    pub kind: LineKind,
    /// Sources of the anchor at this line (empty unless `kind == Anchor`).
    pub sources: Vec<AnchorSource>,
    /// Width of the cell ending at this line.
    pub cell_below: Option<f64>,
    /// Width of the cell starting at this line.
    pub cell_above: Option<f64>,
}

impl MeshLine {
    /// Grading ratio across this line (`>= 1`; `1` at the ends of the grid).
    pub fn ratio(&self) -> f64 {
        match (self.cell_below, self.cell_above) {
            (Some(a), Some(b)) => a.max(b) / a.min(b),
            _ => 1.0,
        }
    }
}

/// Every grid line on `axis`, in order.
pub fn mesh_lines(grid: &GradedGrid3D, axis: Axis3D) -> Vec<MeshLine> {
    let lines = grid.lines.get_axis(axis);
    let spacing = grid.spacing.get_axis(axis);
    let n = *grid.size.get_axis(axis);
    let (neg, pos) = (
        *grid.boundary_cells.neg.get_axis(axis),
        *grid.boundary_cells.pos.get_axis(axis),
    );
    lines
        .iter()
        .enumerate()
        .map(|(index, &coord)| {
            let anchor = grid.anchor_at_line(axis, index);
            let kind = if index < neg || index > n - pos {
                LineKind::Boundary
            } else if anchor.is_some() {
                LineKind::Anchor
            } else {
                LineKind::Fill
            };
            MeshLine {
                axis,
                index,
                coord,
                kind,
                sources: anchor.map(|a| a.sources.clone()).unwrap_or_default(),
                cell_below: index.checked_sub(1).map(|i| spacing[i]),
                cell_above: spacing.get(index).copied(),
            }
        })
        .collect()
}

/// Every anchor `id` (an op or a feature) placed, per axis.
pub fn entity_anchors(grid: &GradedGrid3D, id: EntityId) -> Vec<(Axis3D, &GridAnchor)> {
    let mut out = Vec::new();
    for axis in Axis3D::ALL {
        for source in [AnchorSource::Op(id), AnchorSource::Feature(id)] {
            out.extend(grid.anchors_from(axis, source).map(|a| (axis, a)));
        }
    }
    out
}

/// A short human-readable name for an anchor source.
pub fn describe_source(scene: &GeometryScene, source: AnchorSource) -> String {
    match source {
        AnchorSource::DomainBoundary => "domain boundary".to_owned(),
        AnchorSource::Op(id) | AnchorSource::Feature(id) => scene.describe(id),
        AnchorSource::Override(i) => format!("mesh override [{i}]"),
    }
}

/// A per-cell scalar for colouring or reading out the raster as the solver sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellQuantity {
    /// Relative permittivity after subcell averaging (`setup.epsilon_r`).
    EpsilonR,
    /// Conductivity in S/m after subcell averaging (`setup.sigma_k`).
    SigmaK,
    /// Relative permeability after subcell averaging (`setup.mu_r`).
    MuR,
    /// Share of the cell's subcell samples that hit its dominant material: `1` for a clean
    /// cell, lower where the cell straddles a material boundary.
    DominantFraction,
}

impl CellQuantity {
    pub const ALL: [Self; 4] = [
        Self::EpsilonR,
        Self::SigmaK,
        Self::MuR,
        Self::DominantFraction,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::EpsilonR => "εr",
            Self::SigmaK => "σ (S/m)",
            Self::MuR => "μr",
            Self::DominantFraction => "dominant fraction",
        }
    }
}

/// `quantity` for every cell, shaped `[nz, ny, nx]` like the `DiscreteScene` arrays.
pub fn cell_quantity(compiled: &CompiledScene, quantity: CellQuantity) -> Array3<f32> {
    match quantity {
        CellQuantity::EpsilonR => compiled.setup.epsilon_r.clone(),
        CellQuantity::SigmaK => compiled.setup.sigma_k.clone(),
        CellQuantity::MuR => compiled.setup.mu_r.clone(),
        CellQuantity::DominantFraction => {
            let raster = &compiled.raster.raster;
            let total = raster.samples_per_cell() as f32;
            let mut out = Array3::from_elem(raster.cell_materials.dim(), 1.0f32);
            for (&[k, j, i], samples) in &raster.mixed_cells {
                let max = samples.iter().map(|&(_, n)| n).max().unwrap_or(0);
                out[[k, j, i]] = max as f32 / total;
            }
            out
        }
    }
}

/// `(min, max)` of `values` over the raster's non-air cells (the ones a view draws), or `None`
/// if every cell is air.
pub fn solid_range(raster: &SceneRaster, values: &Array3<f32>) -> Option<(f32, f32)> {
    raster
        .cell_materials
        .iter()
        .zip(values.iter())
        .filter(|&(&m, _)| m != MaterialId::AIR.0)
        .map(|(_, &v)| v)
        .fold(None, |acc, v| match acc {
            None => Some((v, v)),
            Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
        })
}

/// The materials in cell `cell` and the share of subcell samples each covers, largest first.
pub fn cell_composition(raster: &SceneRaster, cell: Vector3<usize>) -> Vec<(MaterialId, f32)> {
    let total = raster.samples_per_cell() as f32;
    let mut out: Vec<(MaterialId, f32)> = raster
        .cell_samples(cell.z, cell.y, cell.x)
        .iter()
        .map(|&(m, n)| (m, n as f32 / total))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}
