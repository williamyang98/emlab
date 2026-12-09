//! CPU-side scene inspection for the geometry inspector: every drawable thing from every stage
//! (shapes, feature regions as snapped, and the `DiscreteScene` entries they became), tagged with
//! the [`SceneId`] that produced it, plus ray picking against the scene and the meshed cells.
//!
//! Renderers draw [`InspectItem`]s; the UI turns clicks into [`PickHit`]s / [`CellHit`]s and keeps
//! a single selection keyed by scene id, so selecting something in one view highlights everything
//! derived from it in every other view. Nothing here touches the GPU.

use cgmath::{InnerSpace, Vector3};
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, Element, MeshGrid, MeshReport, NodeBox, SceneId, Shape,
    ShapeId,
    mesher::{AnchorSource, GridAnchor},
    scene::{CsgOp, MaterialId, sheet_tangential_axes},
};
use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::Array3;

/// Which stage an item belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// A shape as declared.
    Csg,
    /// A feature region as snapped to the grid.
    Feature,
    /// A `DiscreteScene` entry meshing created (PEC sheet rectangle, lumped edge block, port).
    Lowered,
}

/// What an [`InspectItem`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ItemKind {
    AddOp,
    RemoveOp,
    Port,
    Load,
    Source,
    Probe,
    FarField,
    LinePort,
    /// `pec_sheets[index]`.
    PecSheet {
        index: usize,
    },
    /// `lumped_elements[index]`.
    LumpedElement {
        index: usize,
    },
    /// `ports[index]` (a lumped element applied at bake).
    PortElement {
        index: usize,
    },
}

/// One drawable, pickable item.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectItem {
    /// The declaration this item comes from.
    pub id: SceneId,
    pub stage: Stage,
    pub kind: ItemKind,
    pub label: String,
    /// Physical extent in metres (flat on an axis for sheets, planes, and points).
    pub aabb: Aabb,
    /// Acting direction for two-terminal features and lumped elements.
    pub direction: Option<Axis3D>,
}

/// A ray hit on a declaration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    pub id: SceneId,
    pub kind: ItemKind,
    /// Distance along the (normalised) ray, in metres.
    pub t: f64,
}

/// A ray hit on a meshed cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellHit {
    pub cell: Vector3<usize>,
    pub t: f64,
    pub material: MaterialId,
    pub owner: Option<ShapeId>,
}

/// Every inspectable item of a scene and (optionally) its meshing.
#[derive(Clone, Debug, Default)]
pub struct SceneInspector {
    pub items: Vec<InspectItem>,
}

impl SceneInspector {
    /// Items for the scene's shapes and, if `meshed` is given, its snapped features and the
    /// `DiscreteScene` entries each declaration became.
    pub fn new(scene: &ContinuousScene, meshed: Option<(&DiscreteScene, &MeshReport)>) -> Self {
        let mut items = Vec::new();
        for (shape, op) in scene.shape_ids().zip(scene.ops()) {
            let id = SceneId::from(shape);
            items.push(InspectItem {
                id,
                stage: Stage::Csg,
                kind: match op {
                    CsgOp::Add { .. } => ItemKind::AddOp,
                    CsgOp::Remove { .. } => ItemKind::RemoveOp,
                },
                label: scene.describe(id),
                aabb: op.shape().aabb(),
                direction: None,
            });
        }
        if let Some((d, r)) = meshed {
            push_meshed(scene, d, r, &mut items);
        }
        Self { items }
    }

    /// Every item derived from `id`, in any stage.
    pub fn items_for(&self, id: SceneId) -> impl Iterator<Item = &InspectItem> + '_ {
        self.items.iter().filter(move |i| i.id == id)
    }

    /// All declarations hit by a ray from `origin` along `dir`, nearest first.
    ///
    /// Shapes are hit on their exact surface (sphere tracing the SDF, with sheets thickened by
    /// `tolerance`); features are hit on their snapped boxes, also thickened by `tolerance` so
    /// flat ports and probes stay clickable.
    pub fn pick(
        &self,
        scene: &ContinuousScene,
        origin: Vector3<f64>,
        dir: Vector3<f64>,
        tolerance: f64,
    ) -> Vec<PickHit> {
        let dir = dir.normalize();
        let mut hits = Vec::new();
        for item in &self.items {
            let t = match (item.stage, item.id) {
                (Stage::Csg, SceneId::Shape(s)) => scene
                    .op(s)
                    .and_then(|op| trace_shape(op.shape(), &item.aabb, origin, dir, tolerance)),
                (Stage::Feature, _) => {
                    ray_box(origin, dir, &inflate(item.aabb, tolerance)).map(|(t0, _)| t0)
                }
                _ => None,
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

/// The first non-air cell along a ray through the meshed grid (by exact DDA over the grid lines),
/// with its material and owning shape.
pub fn pick_cell(report: &MeshReport, origin: Vector3<f64>, dir: Vector3<f64>) -> Option<CellHit> {
    let grid = &report.grid;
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
    let mut t_next = Vector3::from_axes(|a| next_t(a, *cell.get_axis(a)));
    let max_steps = grid.size.x + grid.size.y + grid.size.z + 3;
    for _ in 0..max_steps {
        let m = report.cell_materials[[cell.z, cell.y, cell.x]];
        if m != MaterialId::AIR.0 {
            return Some(CellHit {
                cell,
                t,
                material: MaterialId(m),
                owner: report.cell_owner[[cell.z, cell.y, cell.x]],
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

/// Sphere-traces `shape`'s SDF between the ray's entry and exit of its (inflated) AABB.
fn trace_shape(
    shape: &Shape,
    aabb: &Aabb,
    origin: Vector3<f64>,
    dir: Vector3<f64>,
    tolerance: f64,
) -> Option<f64> {
    let (mut t, t_end) = ray_box(origin, dir, &inflate(*aabb, tolerance))?;
    let shell = if shape.is_sheet() {
        tolerance
    } else {
        tolerance * 1e-3
    };
    for _ in 0..256 {
        let d = shape.sdf(origin + dir * t);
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

fn push_meshed(
    scene: &ContinuousScene,
    d: &DiscreteScene,
    r: &MeshReport,
    items: &mut Vec<InspectItem>,
) {
    let grid = &r.grid;
    for trace in r.traces() {
        let id = trace.id;
        if let Some(snapped) = trace.snapped {
            let (kind, direction) = match id {
                SceneId::Port(p) => (
                    ItemKind::Port,
                    scene.ports.get(p.index()).map(|p| p.direction),
                ),
                SceneId::Load(l) => (
                    ItemKind::Load,
                    scene.loads.get(l.index()).map(|l| l.direction),
                ),
                SceneId::Source(s) => (
                    ItemKind::Source,
                    scene.sources.get(s.index()).map(|s| s.direction),
                ),
                SceneId::Probe(_) => (ItemKind::Probe, None),
                SceneId::FarField(_) => (ItemKind::FarField, None),
                SceneId::LinePort(p) => (
                    ItemKind::LinePort,
                    scene.line_ports.get(p.index()).map(|p| p.axis),
                ),
                SceneId::Shape(_) => continue,
            };
            items.push(InspectItem {
                id,
                stage: Stage::Feature,
                kind,
                label: trace.name.clone(),
                aabb: snapped,
                direction,
            });
        }
        for &element in &trace.elements {
            let (kind, label, aabb, direction) = match element {
                Element::PecSheet(index) => {
                    let sheet = &d.pec_sheets[index];
                    let (u, v) = sheet_tangential_axes(sheet.normal);
                    let mut lo = Vector3::new(0, 0, 0);
                    let mut hi = Vector3::new(0, 0, 0);
                    *lo.get_axis_mut(sheet.normal) = sheet.plane_index;
                    *hi.get_axis_mut(sheet.normal) = sheet.plane_index;
                    *lo.get_axis_mut(u) = sheet.u_range.start;
                    *hi.get_axis_mut(u) = sheet.u_range.end;
                    *lo.get_axis_mut(v) = sheet.v_range.start;
                    *hi.get_axis_mut(v) = sheet.v_range.end;
                    (
                        ItemKind::PecSheet { index },
                        format!("pec_sheets[{index}]"),
                        grid.aabb(&NodeBox { lo, hi }),
                        None,
                    )
                }
                Element::Lumped(index) => {
                    let e = &d.lumped_elements[index];
                    let pec = if matches!(id, SceneId::Shape(_)) {
                        " (PEC)"
                    } else {
                        ""
                    };
                    (
                        ItemKind::LumpedElement { index },
                        format!("lumped_elements[{index}]{pec}"),
                        grid.aabb(&edge_block_nodes(e.direction, e.offset, e.size)),
                        Some(e.direction),
                    )
                }
                Element::Port(index) => {
                    let p = &d.ports[index];
                    (
                        ItemKind::PortElement { index },
                        format!("ports[{index}]"),
                        grid.aabb(&edge_block_nodes(p.direction, p.offset, p.size)),
                        Some(p.direction),
                    )
                }
                Element::Source(_)
                | Element::Probe(_)
                | Element::FarField(_)
                | Element::LinePort(_) => continue,
            };
            items.push(InspectItem {
                id,
                stage: Stage::Lowered,
                kind,
                label,
                aabb,
                direction,
            });
        }
    }
}

/// Why a grid line is where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LineKind {
    /// Forced by one or more [`AnchorSource`]s (shape faces, feature faces, refinements, domain
    /// ends).
    Anchor,
    /// Placed by the grader between two anchors.
    Fill,
    /// Inside the PML cells.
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
pub fn mesh_lines(grid: &MeshGrid, axis: Axis3D) -> Vec<MeshLine> {
    let lines = grid.lines.get_axis(axis);
    let spacing = grid.spacing.get_axis(axis);
    let n = *grid.size.get_axis(axis);
    let (neg, pos) = grid.boundary_cells.axis(axis);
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

/// Every anchor `id` placed, per axis.
pub fn entity_anchors(grid: &MeshGrid, id: SceneId) -> Vec<(Axis3D, &GridAnchor)> {
    let mut out = Vec::new();
    for axis in Axis3D::ALL {
        out.extend(
            grid.anchors
                .get_axis(axis)
                .iter()
                .filter(|a| a.sources.contains(&AnchorSource::Declared(id)))
                .map(|a| (axis, a)),
        );
    }
    out
}

/// A short human-readable name for an anchor source.
pub fn describe_source(scene: &ContinuousScene, source: AnchorSource) -> String {
    match source {
        AnchorSource::Domain => "domain boundary".to_owned(),
        AnchorSource::Declared(id) => scene.describe(id),
        AnchorSource::Refinement(i) => format!("refinement [{i}]"),
    }
}

/// A per-cell scalar for colouring or reading out the mesh as the solver sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellQuantity {
    /// Relative permittivity after subcell averaging (`epsilon_r`).
    EpsilonR,
    /// Conductivity in S/m after subcell averaging (`sigma_k`).
    SigmaK,
    /// Relative permeability after subcell averaging (`mu_r`).
    MuR,
    /// Share of the cell's subcell samples that hit its dominant material: `1` for a clean
    /// cell, lower where the cell straddles a material boundary.
    DominantFraction,
}

impl CellQuantity {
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
pub fn cell_quantity(d: &DiscreteScene, r: &MeshReport, quantity: CellQuantity) -> Array3<f32> {
    match quantity {
        CellQuantity::EpsilonR => d.epsilon_r.clone(),
        CellQuantity::SigmaK => d.sigma_k.clone(),
        CellQuantity::MuR => d.mu_r.clone(),
        CellQuantity::DominantFraction => r.dominant_fraction(),
    }
}

/// `(min, max)` of `values` over the non-air cells (the ones a view draws), or `None` if every
/// cell is air.
pub fn solid_range(r: &MeshReport, values: &Array3<f32>) -> Option<(f32, f32)> {
    r.cell_materials
        .iter()
        .zip(values.iter())
        .filter(|&(&m, _)| m != MaterialId::AIR.0)
        .map(|(_, &v)| v)
        .fold(None, |acc, v| match acc {
            None => Some((v, v)),
            Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
        })
}
