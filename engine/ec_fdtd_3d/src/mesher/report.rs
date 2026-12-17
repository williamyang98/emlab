//! [`MeshReport`]: how a [`ContinuousScene`] was discretised, for debugging and inspection.

use std::{collections::BTreeMap, fmt};

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::Array3;

use super::{
    check::Violation,
    grid::{AnchorSource, MeshGrid, NodeBox},
    rasterise::Volume,
};
use crate::{
    features::{SceneId, ShapeId},
    scene::{Aabb, ContinuousScene, CsgOp, MaterialId, sheet_tangential_axes},
};

/// The sheet material on one grid plane, per tangential cell.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetPlane {
    pub normal: Axis3D,
    /// Grid line index along `normal`.
    pub plane_index: usize,
    /// Cell counts along `sheet_tangential_axes(normal)`.
    pub nu: usize,
    pub nv: usize,
    /// Sheet material per tangential cell (index `iv * nu + iu`), or `None` where there is none.
    pub cells: Vec<Option<MaterialId>>,
    /// Shape that last changed each cell: the sheet that placed it, or the removal that carved it.
    pub owners: Vec<Option<ShapeId>>,
}

impl SheetPlane {
    pub fn get(&self, iu: usize, iv: usize) -> Option<MaterialId> {
        self.cells[iv * self.nu + iu]
    }

    pub fn owner(&self, iu: usize, iv: usize) -> Option<ShapeId> {
        self.owners[iv * self.nu + iu]
    }
}

/// An entry of the [`DiscreteScene`](crate::DiscreteScene) that a declaration produced, by index
/// into the matching list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Element {
    PecSheet(usize),
    Lumped(usize),
    Port(usize),
    Source(usize),
    Probe(usize),
    FarField(usize),
    LinePort(usize),
}

/// What one declaration became on the grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub id: SceneId,
    /// `scene.describe(id)`.
    pub name: String,
    /// The declared box in metres (a shape's bounding box, a feature's region).
    pub declared_bounds: Aabb,
    /// Shapes: the smallest node box covering the declared bounds. Features: the snapped box.
    pub cells: NodeBox,
    /// Cells (volume or sheet) this shape still owns after painter's order.
    pub owned_cells: usize,
    /// Shapes: declared vs discretised volume (m³), or area (m²) for sheets.
    pub extent: Option<(f64, f64)>,
    /// Features: the snapped box in metres.
    pub snapped: Option<Aabb>,
    /// The `DiscreteScene` entries it produced.
    pub elements: Vec<Element>,
    /// Grid lines it made the mesher place, as `(axis, line)`.
    pub anchors: Vec<(Axis3D, usize)>,
}

impl fmt::Display for Trace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mm =
            |v: Vector3<f64>| format!("[{:.4}, {:.4}, {:.4}] mm", v.x * 1e3, v.y * 1e3, v.z * 1e3);
        let arr = |v: Vector3<usize>| [v.x, v.y, v.z];
        writeln!(f, "{}", self.name)?;
        let b = self.declared_bounds;
        writeln!(f, "  declared {} .. {}", mm(b.min), mm(b.max))?;
        writeln!(
            f,
            "  nodes {:?} ..= {:?}",
            arr(self.cells.lo),
            arr(self.cells.hi)
        )?;
        if let Some(s) = self.snapped {
            writeln!(f, "  snapped {} .. {}", mm(s.min), mm(s.max))?;
        }
        if let Some((declared, got)) = self.extent {
            let pct = if declared > 0.0 {
                100.0 * (got / declared - 1.0)
            } else {
                0.0
            };
            writeln!(
                f,
                "  owns {} cells; size {declared:.4e} declared, {got:.4e} on the grid ({pct:+.1}%)",
                self.owned_cells
            )?;
        }
        writeln!(f, "  elements {:?}", self.elements)?;
        write!(f, "  anchors {:?}", self.anchors)
    }
}

/// The size of a mesh and what is doubtful about it, light enough to keep with a run's results.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSummary {
    pub grid_size: [usize; 3],
    pub cells: usize,
    pub min_cell_m: f64,
    pub max_cell_m: f64,
    pub dt_s: f64,
    pub warnings: Vec<String>,
}

/// How [`Mesher::mesh`](super::Mesher::mesh) discretised a scene.
#[derive(Clone, Debug)]
pub struct MeshReport {
    /// The grid in metres, with the reason for every anchor line.
    pub grid: MeshGrid,
    /// Dominant material per cell (`[nz, ny, nx]`).
    pub cell_materials: Array3<u16>,
    /// Shape that won each cell (`[nz, ny, nx]`), `None` where no shape touched it.
    pub cell_owner: Array3<Option<ShapeId>>,
    /// Every grid plane an added sheet lies on, sorted by `(normal, plane_index)`.
    pub sheet_planes: Vec<SheetPlane>,
    /// Shapes behind each `DiscreteScene::pec_sheets` entry (index-aligned).
    pub pec_sheet_sources: Vec<Vec<ShapeId>>,
    /// Declarations behind each `DiscreteScene::lumped_elements` entry (index-aligned).
    pub lumped_sources: Vec<Vec<SceneId>>,
    /// Guideline violations, large snaps, shapes that lost all their cells, and `violations`.
    pub warnings: Vec<String>,
    /// Where the generated grid breaks a PIT-007 rule its mesher enabled
    /// ([`Mesher::check`](super::Mesher::check)). Empty from `mesh_onto`.
    pub violations: Vec<Violation>,
    /// Subcell samples per cell (`subcell_samples³`).
    pub samples_per_cell: u32,
    /// Sample counts per material, by material id, for every cell that straddles materials.
    pub mixed_cells: BTreeMap<[usize; 3], Vec<(MaterialId, u32)>>,
    traces: BTreeMap<SceneId, Trace>,
}

impl MeshReport {
    /// `dt_s` is the time step of the simulation that runs on this mesh.
    pub fn summary(&self, dt_s: f64) -> MeshSummary {
        let spacing = &self.grid.spacing;
        let (min_cell_m, max_cell_m) = spacing
            .x
            .iter()
            .chain(&spacing.y)
            .chain(&spacing.z)
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), &d| {
                (lo.min(d), hi.max(d))
            });
        let s = self.grid.size;
        MeshSummary {
            grid_size: [s.x, s.y, s.z],
            cells: s.x * s.y * s.z,
            min_cell_m,
            max_cell_m,
            dt_s,
            warnings: self.warnings.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        scene: &ContinuousScene,
        grid: MeshGrid,
        volume: Volume,
        sheet_planes: Vec<SheetPlane>,
        pec_sheet_sources: Vec<Vec<ShapeId>>,
        lumped_sources: Vec<Vec<SceneId>>,
        snapped: Vec<(SceneId, NodeBox)>,
        mut warnings: Vec<String>,
    ) -> Self {
        // Owned cells and their volume (solids) or area (sheets) per shape.
        let n_ops = scene.ops().len();
        let mut owned = vec![(0usize, 0.0f64, 0usize, 0.0f64); n_ops];
        for ((k, j, i), owner) in volume.owners.indexed_iter() {
            if let Some(id) = owner {
                let o = &mut owned[id.index()];
                o.0 += 1;
                o.1 += grid.cell_volume(Vector3::new(i, j, k));
            }
        }
        for plane in &sheet_planes {
            let (u_ax, v_ax) = sheet_tangential_axes(plane.normal);
            for iv in 0..plane.nv {
                for iu in 0..plane.nu {
                    if let Some(id) = plane.owner(iu, iv) {
                        let o = &mut owned[id.index()];
                        o.2 += 1;
                        o.3 += grid.spacing.get_axis(u_ax)[iu] * grid.spacing.get_axis(v_ax)[iv];
                    }
                }
            }
        }

        let mut anchors: BTreeMap<SceneId, Vec<(Axis3D, usize)>> = BTreeMap::new();
        for axis in Axis3D::ALL {
            for a in grid.anchors.get_axis(axis) {
                for s in &a.sources {
                    if let AnchorSource::Declared(id) = s {
                        anchors.entry(*id).or_default().push((axis, a.line));
                    }
                }
            }
        }
        let mut elements: BTreeMap<SceneId, Vec<Element>> = BTreeMap::new();
        for (i, ids) in pec_sheet_sources.iter().enumerate() {
            for id in ids {
                elements
                    .entry((*id).into())
                    .or_default()
                    .push(Element::PecSheet(i));
            }
        }
        for (i, ids) in lumped_sources.iter().enumerate() {
            for id in ids {
                elements.entry(*id).or_default().push(Element::Lumped(i));
            }
        }

        let mut traces = BTreeMap::new();
        for (id, op) in scene.shapes() {
            let sid = SceneId::Shape(id);
            let shape = op.shape();
            let bounds = shape.aabb();
            let (cells, vol, sheet_cells, area) = owned[id.index()];
            let got = if shape.is_sheet() { area } else { vol };
            if cells + sheet_cells == 0 && matches!(op, CsgOp::Add { .. }) {
                warnings.push(format!(
                    "{} owns no cells: it is painted over or smaller than a cell",
                    scene.describe(id)
                ));
            }
            traces.insert(
                sid,
                Trace {
                    id: sid,
                    name: scene.describe(id),
                    declared_bounds: bounds,
                    cells: grid.cover_box(bounds),
                    owned_cells: cells + sheet_cells,
                    extent: Some((shape.measure(), got)),
                    snapped: None,
                    elements: elements.remove(&sid).unwrap_or_default(),
                    anchors: anchors.remove(&sid).unwrap_or_default(),
                },
            );
        }
        for (id, b) in snapped {
            let mut el = elements.remove(&id).unwrap_or_default();
            match id {
                SceneId::Port(i) => el.push(Element::Port(i.index())),
                SceneId::Source(i) => el.push(Element::Source(i.index())),
                SceneId::Probe(i) => el.push(Element::Probe(i.index())),
                SceneId::FarField(i) => el.push(Element::FarField(i.index())),
                SceneId::LinePort(i) => el.push(Element::LinePort(i.index())),
                SceneId::Load(_) | SceneId::Shape(_) => {}
            }
            let snapped = grid.aabb(&b);
            traces.insert(
                id,
                Trace {
                    id,
                    name: scene.describe(id),
                    declared_bounds: scene.bounds_of(id).unwrap_or(snapped),
                    cells: b,
                    owned_cells: 0,
                    extent: None,
                    snapped: Some(snapped),
                    elements: el,
                    anchors: anchors.remove(&id).unwrap_or_default(),
                },
            );
        }

        Self {
            grid,
            cell_materials: volume.materials,
            cell_owner: volume.owners,
            samples_per_cell: volume.samples_per_cell,
            mixed_cells: volume.mixed_cells,
            sheet_planes,
            pec_sheet_sources,
            lumped_sources,
            warnings,
            violations: Vec::new(),
            traces,
        }
    }

    /// What `id` became on the grid. `None` for ids not in the meshed scene.
    pub fn trace(&self, id: impl Into<SceneId>) -> Option<&Trace> {
        self.traces.get(&id.into())
    }

    /// Every trace, shapes first, in id order.
    pub fn traces(&self) -> impl Iterator<Item = &Trace> + '_ {
        self.traces.values()
    }

    /// The shape that won cell `[i, j, k]`, if any.
    pub fn owner(&self, cell: Vector3<usize>) -> Option<ShapeId> {
        self.cell_owner
            .get([cell.z, cell.y, cell.x])
            .copied()
            .flatten()
    }

    /// The materials in `cell` and the share of its subcell samples each covers, largest first.
    pub fn cell_composition(&self, cell: Vector3<usize>) -> Vec<(MaterialId, f32)> {
        let total = self.samples_per_cell as f32;
        let mut out: Vec<(MaterialId, f32)> = match self.mixed_cells.get(&[cell.z, cell.y, cell.x])
        {
            Some(mix) => mix.iter().map(|&(m, n)| (m, n as f32 / total)).collect(),
            None => self
                .cell_materials
                .get([cell.z, cell.y, cell.x])
                .map(|&m| vec![(MaterialId(m), 1.0)])
                .unwrap_or_default(),
        };
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Share of each cell's subcell samples that hit its dominant material (`[nz, ny, nx]`): `1`
    /// for a clean cell, lower where it straddles a material boundary.
    pub fn dominant_fraction(&self) -> Array3<f32> {
        let total = self.samples_per_cell as f32;
        let mut out = Array3::from_elem(self.cell_materials.dim(), 1.0f32);
        for (&idx, mix) in &self.mixed_cells {
            out[idx] = mix.iter().map(|&(_, n)| n).max().unwrap_or(0) as f32 / total;
        }
        out
    }

    /// `true` when meshing raised no warnings.
    pub fn is_clean(&self) -> bool {
        self.warnings.is_empty()
    }
}
