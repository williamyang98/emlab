//! Solver-neutral rasterisation of a [`GeometryScene`] onto a [`GradedGrid3D`].
//!
//! [`SceneRaster`] records *which material is where* and nothing else: the dominant material of
//! every cell, the material sample counts inside cells that straddle a boundary, and the material
//! of every zero-thickness sheet on each grid plane a sheet touches. Turning that into solver
//! inputs (averaged permittivity, PEC edges, Dirichlet nodes, complex admittances, ...) is the
//! job of each solver adapter, because the right averaging and conductor representation differ
//! between solvers.
//!
//! Every cell and sheet cell also records its *owner*: the [`EntityId`] of the op that last
//! changed it, so any solver input derived from the raster can be traced back to its source.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
};

use cgmath::Vector3;
use gpu_common::primitives::{AsNdArrayShape, Axis3D, HasAxis3D};
use ndarray::Array3;

use crate::{
    error::{GeomError, GeomResult},
    id::EntityId,
    material::MaterialId,
    mesher::{GradedGrid3D, MeshConfig, MeshPolicy},
    primitive::{Primitive, sheet_tangential_axes},
    scene::{CsgOp, GeometryScene},
};

/// Controls how a [`GeometryScene`] is sampled onto a [`GradedGrid3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterConfig {
    /// Subcell midpoint quadrature samples per axis (`1` = cell center, `2` = 2×2×2, `4` = 4×4×4).
    pub subcell_samples: usize,
    /// Coordinate tolerance for snapping `Primitive::Sheet` planes to grid lines.
    pub sheet_tolerance: f64,
}

impl Default for RasterConfig {
    fn default() -> Self {
        Self {
            subcell_samples: 1,
            sheet_tolerance: 1e-7,
        }
    }
}

/// Material of every zero-thickness sheet on one grid plane.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetPlane {
    pub normal: Axis3D,
    /// Grid line index along `normal`.
    pub plane_index: usize,
    /// Tangential cell counts along `sheet_tangential_axes(normal)`.
    pub nu: usize,
    pub nv: usize,
    /// Sheet material covering each tangential cell (index `iv * nu + iu`), sampled at the cell
    /// center after every painter's op, or `None` where no sheet remains.
    pub cells: Vec<Option<MaterialId>>,
    /// Op that last changed each tangential cell: the `Add` that placed the sheet, or the
    /// `Subtract` that carved it away. `None` where no op touched the cell.
    pub owners: Vec<Option<EntityId>>,
}

impl SheetPlane {
    pub fn get(&self, iu: usize, iv: usize) -> Option<MaterialId> {
        self.cells[iv * self.nu + iu]
    }

    pub fn owner(&self, iu: usize, iv: usize) -> Option<EntityId> {
        self.owners[iv * self.nu + iu]
    }
}

/// Solver-neutral material classification of a scene on a grid.
#[derive(Clone, Debug)]
pub struct SceneRaster {
    pub grid: GradedGrid3D,
    /// Subcell samples per axis used to build this raster.
    pub subcell_samples: usize,
    /// Dominant volumetric material per cell (`shape = [nz, ny, nx]`); ties go to the higher id.
    pub cell_materials: Array3<u16>,
    /// Op that painted each cell's dominant material (`shape = [nz, ny, nx]`): the `Add` that
    /// placed it, or the `Subtract` that carved it back to air. With subcell sampling, the op
    /// owning the most samples of the dominant material (ties go to the later op). `None` where
    /// no op touched the cell.
    pub cell_owner: Array3<Option<EntityId>>,
    /// Per-material sample counts for cells whose subcell samples hit more than one material,
    /// keyed by `[k, j, i]`, in first-sampled order. Every other cell is entirely
    /// `cell_materials[[k, j, i]]`.
    pub mixed_cells: MixedCells,
    /// Every grid plane touched by an `Add` sheet op, sorted by `(normal, plane_index)`.
    pub sheet_planes: Vec<SheetPlane>,
}

impl SceneRaster {
    /// Generates a grid with `mesh_config` and rasterises `scene` onto it.
    pub fn build<P: MeshPolicy>(
        scene: &GeometryScene,
        mesh_config: &MeshConfig<P>,
        config: &RasterConfig,
    ) -> GeomResult<Self> {
        let grid = GradedGrid3D::generate(scene, mesh_config)?;
        Self::rasterise_onto(scene, grid, config)
    }

    /// Rasterises `scene` onto an already-generated grid.
    pub fn rasterise_onto(
        scene: &GeometryScene,
        grid: GradedGrid3D,
        config: &RasterConfig,
    ) -> GeomResult<Self> {
        scene.validate()?;
        if config.subcell_samples == 0 {
            return Err(GeomError::Rasterise(
                "subcell_samples must be >= 1".to_owned(),
            ));
        }
        let volume = classify_volume(scene, &grid, config.subcell_samples);
        let sheet_planes = classify_sheets(scene, &grid, config.sheet_tolerance)?;
        Ok(Self {
            grid,
            subcell_samples: config.subcell_samples,
            cell_materials: volume.materials,
            cell_owner: volume.owners,
            mixed_cells: volume.mixed,
            sheet_planes,
        })
    }

    /// Total samples taken per cell (`subcell_samples^3`).
    pub fn samples_per_cell(&self) -> u32 {
        (self.subcell_samples * self.subcell_samples * self.subcell_samples) as u32
    }

    /// `(material, sample count)` pairs for cell `[k, j, i]`; counts sum to
    /// [`samples_per_cell`](Self::samples_per_cell).
    pub fn cell_samples(&self, k: usize, j: usize, i: usize) -> Cow<'_, [(MaterialId, u32)]> {
        match self.mixed_cells.get(&[k, j, i]) {
            Some(samples) => Cow::Borrowed(samples),
            None => Cow::Owned(vec![(
                MaterialId(self.cell_materials[[k, j, i]]),
                self.samples_per_cell(),
            )]),
        }
    }

    /// Number of cells (volume) and sheet cells owned by each op. Ops that own nothing (fully
    /// overpainted, or too small for the grid) are absent.
    pub fn owned_cell_counts(&self) -> BTreeMap<EntityId, OwnedCells> {
        let mut out: BTreeMap<EntityId, OwnedCells> = BTreeMap::new();
        for id in self.cell_owner.iter().flatten() {
            out.entry(*id).or_default().volume += 1;
        }
        for plane in &self.sheet_planes {
            for id in plane.owners.iter().flatten() {
                out.entry(*id).or_default().sheet += 1;
            }
        }
        out
    }
}

/// Cells owned by one op, see [`SceneRaster::owned_cell_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnedCells {
    pub volume: usize,
    pub sheet: usize,
}

/// Per-material sample counts for mixed cells, keyed by `[k, j, i]`.
pub type MixedCells = BTreeMap<[usize; 3], Vec<(MaterialId, u32)>>;

struct VolumeClassification {
    materials: Array3<u16>,
    owners: Array3<Option<EntityId>>,
    mixed: MixedCells,
}

fn classify_volume(
    scene: &GeometryScene,
    grid: &GradedGrid3D,
    n_sub: usize,
) -> VolumeClassification {
    let shape = grid.size.into_ndarray_shape();
    let mut materials = Array3::<u16>::zeros(shape);
    let mut owners = Array3::<Option<EntityId>>::from_elem(shape, None);
    let mut mixed = MixedCells::new();
    let inv_n = 1.0 / (n_sub as f64);
    // Painter's position of each op, for "later op wins" owner tie-breaks.
    let order: HashMap<EntityId, usize> = scene
        .op_ids()
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let rank = |owner: Option<EntityId>| owner.map_or(0, |id| order[&id] + 1);
    let mut counts: Vec<(MaterialId, u32)> = Vec::new();
    let mut owner_counts: Vec<(MaterialId, Option<EntityId>, u32)> = Vec::new();

    for k in 0..grid.size.z {
        let z0 = grid.lines.z[k];
        let dz = grid.spacing.z[k];
        for j in 0..grid.size.y {
            let y0 = grid.lines.y[j];
            let dy = grid.spacing.y[j];
            for i in 0..grid.size.x {
                let x0 = grid.lines.x[i];
                let dx = grid.spacing.x[i];

                if n_sub == 1 {
                    let p = Vector3::new(x0 + 0.5 * dx, y0 + 0.5 * dy, z0 + 0.5 * dz);
                    let (mat, owner) = scene.eval_volume(p);
                    materials[[k, j, i]] = mat.0;
                    owners[[k, j, i]] = owner;
                    continue;
                }

                counts.clear();
                owner_counts.clear();
                for sz in 0..n_sub {
                    let pz = z0 + ((sz as f64) + 0.5) * inv_n * dz;
                    for sy in 0..n_sub {
                        let py = y0 + ((sy as f64) + 0.5) * inv_n * dy;
                        for sx in 0..n_sub {
                            let px = x0 + ((sx as f64) + 0.5) * inv_n * dx;
                            let (mat_id, owner) = scene.eval_volume(Vector3::new(px, py, pz));
                            if let Some(entry) = counts.iter_mut().find(|(id, _)| *id == mat_id) {
                                entry.1 += 1;
                            } else {
                                counts.push((mat_id, 1));
                            }
                            if let Some(entry) = owner_counts
                                .iter_mut()
                                .find(|(m, o, _)| *m == mat_id && *o == owner)
                            {
                                entry.2 += 1;
                            } else {
                                owner_counts.push((mat_id, owner, 1));
                            }
                        }
                    }
                }

                // Majority material ID (ties broken toward higher/later material ID).
                let dominant = counts
                    .iter()
                    .max_by_key(|&&(id, count)| (count, id))
                    .map_or(MaterialId::AIR, |&(id, _)| id);
                materials[[k, j, i]] = dominant.0;
                owners[[k, j, i]] = owner_counts
                    .iter()
                    .filter(|(m, _, _)| *m == dominant)
                    .max_by_key(|&&(_, o, n)| (n, rank(o)))
                    .and_then(|&(_, o, _)| o);
                if counts.len() > 1 {
                    mixed.insert([k, j, i], counts.clone());
                }
            }
        }
    }
    VolumeClassification {
        materials,
        owners,
        mixed,
    }
}

fn classify_sheets(
    scene: &GeometryScene,
    grid: &GradedGrid3D,
    sheet_tol: f64,
) -> GeomResult<Vec<SheetPlane>> {
    // Collect unique `(axis_id, plane_index)` planes touched by any `Add` sheet op.
    let mut touched_planes: BTreeSet<(u8, usize)> = BTreeSet::new();
    for (id, op) in scene.entries() {
        if let CsgOp::Add {
            primitive: Primitive::Sheet { normal, coord, .. },
            ..
        } = op
        {
            let (plane_idx, err) = grid.nearest_line(*normal, *coord);
            if err.abs() > sheet_tol {
                return Err(GeomError::Rasterise(format!(
                    "Sheet op {} on axis {} at {coord} did not snap within tolerance ({sheet_tol}); nearest grid line error is {err}",
                    scene.describe(id),
                    normal.label()
                )));
            }
            touched_planes.insert((*normal as u8, plane_idx));
        }
    }

    let mut planes = Vec::with_capacity(touched_planes.len());
    for (axis_raw, plane_index) in touched_planes {
        let normal = match axis_raw {
            0 => Axis3D::X,
            1 => Axis3D::Y,
            _ => Axis3D::Z,
        };
        let (u_ax, v_ax) = sheet_tangential_axes(normal);
        let plane_coord = grid.lines.get_axis(normal)[plane_index];
        let nu = *grid.size.get_axis(u_ax);
        let nv = *grid.size.get_axis(v_ax);

        let mut cells = vec![None; nu * nv];
        let mut owners = vec![None; nu * nv];
        for iv in 0..nv {
            let v_mid = grid.cell_center(v_ax, iv);
            for iu in 0..nu {
                let u_mid = grid.cell_center(u_ax, iu);
                let (mat, owner) = scene.eval_sheet(normal, plane_coord, u_mid, v_mid, sheet_tol);
                cells[iv * nu + iu] = mat;
                owners[iv * nu + iu] = owner;
            }
        }
        planes.push(SheetPlane {
            normal,
            plane_index,
            nu,
            nv,
            cells,
            owners,
        });
    }
    Ok(planes)
}
