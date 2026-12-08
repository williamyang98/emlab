use std::collections::BTreeSet;

use cgmath::Vector3;
use ec_fdtd_3d::{
    AIR_EPSILON_R, COPPER_SIGMA, LumpedElement, LumpedKind, PecSheet, Setup, VACUUM_MU_R,
    cpml::PmlConfig,
};
use gpu_common::primitives::{AsNdArrayShape, Axis3D, HasAxis3D};
use ndarray::{Array1, Array3};

use crate::{
    error::{GeomError, GeomResult},
    material::{MaterialId, MaterialKind},
    mesher::{GradedGrid3D, MeshConfig},
    primitive::{Primitive, sheet_tangential_axes},
    scene::{CsgOp, GeometryScene},
};

/// Bit flags stored in `pec_face_flags` (and bits `16..18` of packed GPU `cell_data`).
pub const PEC_FACE_NEG_X: u8 = 1 << 0;
pub const PEC_FACE_NEG_Y: u8 = 1 << 1;
pub const PEC_FACE_NEG_Z: u8 = 1 << 2;

/// Controls how a [`GeometryScene`] is rasterised onto a [`GradedGrid3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasteriseConfig {
    /// Subcell midpoint quadrature samples per axis (`1` = cell center, `2` = 2×2×2, `4` = 4×4×4).
    pub subcell_samples: usize,
    /// When `true`, volumetric `MaterialKind::Pec` cells emit exact `LumpedKind::Pec` edge
    /// overrides on `Setup`; when `false`, they fall back to `COPPER_SIGMA` conductivity.
    pub solid_pec_as_lumped: bool,
    /// Coordinate tolerance for snapping `Primitive::Sheet` planes to grid lines.
    pub sheet_tolerance: f64,
}

impl Default for RasteriseConfig {
    fn default() -> Self {
        Self {
            subcell_samples: 1,
            solid_pec_as_lumped: true,
            sheet_tolerance: 1e-7,
        }
    }
}

/// GPU-ready packed rectilinear Yee grid for the Phase 2 DDA raystepper shader.
#[derive(Clone, Debug)]
pub struct PackedYeeGrid {
    pub size: Vector3<u32>,
    /// Concatenated `[x_lines (nx+1) | y_lines (ny+1) | z_lines (nz+1)]` in physical meters.
    pub grid_lines: Vec<f32>,
    pub x_offset: u32,
    pub y_offset: u32,
    pub z_offset: u32,
    /// One `u32` per cell in `k * ny * nx + j * nx + i` order:
    /// - bits `0..15`: `MaterialId` (`0` = Air)
    /// - bits `16..18`: `PEC_FACE_NEG_{X,Y,Z}` zero-thickness PEC sheet flags
    pub cell_data: Vec<u32>,
}

/// Result of rasterising a [`GeometryScene`] onto a [`GradedGrid3D`].
#[derive(Clone, Debug)]
pub struct RasterisedScene {
    pub grid: GradedGrid3D,
    /// Per-cell material ID (`shape = [nz, ny, nx]`).
    pub cell_materials: Array3<u16>,
    /// Cell-centered relative permittivity (`shape = [nz, ny, nx]`).
    pub epsilon_r: Array3<f32>,
    /// Cell-centered conductivity in S/m (`shape = [nz, ny, nx]`).
    pub sigma_k: Array3<f32>,
    /// Cell-centered relative permeability (`shape = [nz, ny, nx]`).
    pub mu_r: Array3<f32>,
    /// Zero-thickness 2D PEC sheets on Yee grid planes (decomposed from masked sheet planes).
    pub pec_sheets: Vec<PecSheet>,
    /// Per-cell low-face PEC flags (`shape = [nz, ny, nx]`), using `PEC_FACE_NEG_{X,Y,Z}`.
    pub pec_face_flags: Array3<u8>,
    /// Volumetric PEC edge overrides (populated when `solid_pec_as_lumped` is `true`).
    pub pec_lumped: Vec<LumpedElement>,
    /// CPML boundary configuration matching `grid.pml_cells`.
    pub pml: PmlConfig,
}

impl RasterisedScene {
    /// Generates a graded grid via [`GradedGrid3D::generate`] and rasterises `scene` onto it.
    pub fn build(
        scene: &GeometryScene,
        mesh_config: &MeshConfig,
        raster_config: &RasteriseConfig,
    ) -> GeomResult<Self> {
        let grid = GradedGrid3D::generate(scene, mesh_config)?;
        let pml = mesh_config.to_pml_config();
        Self::rasterise_onto(scene, grid, pml, raster_config)
    }

    /// Rasterises `scene` onto an already-generated [`GradedGrid3D`].
    pub fn rasterise_onto(
        scene: &GeometryScene,
        grid: GradedGrid3D,
        pml: PmlConfig,
        config: &RasteriseConfig,
    ) -> GeomResult<Self> {
        scene.validate()?;
        if config.subcell_samples == 0 {
            return Err(GeomError::Rasterise(
                "subcell_samples must be >= 1".to_owned(),
            ));
        }

        let shape = grid.size.into_ndarray_shape();
        let mut cell_materials = Array3::<u16>::zeros(shape);
        let mut epsilon_r = Array3::<f32>::from_elem(shape, AIR_EPSILON_R);
        let mut sigma_k = Array3::<f32>::zeros(shape);
        let mut mu_r = Array3::<f32>::from_elem(shape, VACUUM_MU_R);
        let mut pec_face_flags = Array3::<u8>::zeros(shape);

        let n_sub = config.subcell_samples;
        let inv_n = 1.0 / (n_sub as f64);
        let total_sub = (n_sub * n_sub * n_sub) as f64;

        // 1. Rasterise volumetric cells.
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
                        let mat_id = scene.eval_volume_material(p);
                        cell_materials[[k, j, i]] = mat_id.0;
                        let (er, sk, mr) = material_cell_props(scene, mat_id, config);
                        epsilon_r[[k, j, i]] = er;
                        sigma_k[[k, j, i]] = sk;
                        mu_r[[k, j, i]] = mr;
                    } else {
                        let mut sum_er = 0.0f64;
                        let mut sum_sk = 0.0f64;
                        let mut sum_mr = 0.0f64;
                        let mut counts: Vec<(u16, usize)> = Vec::new();

                        for sz in 0..n_sub {
                            let pz = z0 + ((sz as f64) + 0.5) * inv_n * dz;
                            for sy in 0..n_sub {
                                let py = y0 + ((sy as f64) + 0.5) * inv_n * dy;
                                for sx in 0..n_sub {
                                    let px = x0 + ((sx as f64) + 0.5) * inv_n * dx;
                                    let mat_id = scene.eval_volume_material(Vector3::new(px, py, pz));
                                    let (er, sk, mr) = material_cell_props(scene, mat_id, config);
                                    sum_er += er as f64;
                                    sum_sk += sk as f64;
                                    sum_mr += mr as f64;
                                    if let Some(entry) = counts.iter_mut().find(|(id, _)| *id == mat_id.0) {
                                        entry.1 += 1;
                                    } else {
                                        counts.push((mat_id.0, 1));
                                    }
                                }
                            }
                        }

                        // Majority material ID (ties broken toward higher/later material ID).
                        let dominant = counts
                            .into_iter()
                            .max_by_key(|&(id, count)| (count, id))
                            .map_or(0, |(id, _)| id);
                        cell_materials[[k, j, i]] = dominant;
                        epsilon_r[[k, j, i]] = (sum_er / total_sub) as f32;
                        sigma_k[[k, j, i]] = (sum_sk / total_sub) as f32;
                        mu_r[[k, j, i]] = (sum_mr / total_sub) as f32;
                    }
                }
            }
        }

        // 2. Rasterise zero-thickness 2D PEC sheets onto exact Yee planes.
        let pec_sheets = rasterise_pec_sheets(scene, &grid, config.sheet_tolerance, &mut pec_face_flags)?;

        // 3. Emit run-length-merged volumetric PEC LumpedElements if requested.
        let pec_lumped = if config.solid_pec_as_lumped {
            build_solid_pec_lumped(scene, &cell_materials, grid.size)
        } else {
            Vec::new()
        };

        Ok(Self {
            grid,
            cell_materials,
            epsilon_r,
            sigma_k,
            mu_r,
            pec_sheets,
            pec_face_flags,
            pec_lumped,
            pml,
        })
    }

    /// Exports this rasterised scene into a validated pure-CPU [`ec_fdtd_3d::Setup`].
    pub fn to_setup(&self, courant_number: f64) -> GeomResult<Setup> {
        let mut setup = Setup::new(self.grid.size);
        let dx = Array1::from_vec(self.grid.spacing.x.iter().map(|&v| v as f32).collect());
        let dy = Array1::from_vec(self.grid.spacing.y.iter().map(|&v| v as f32).collect());
        let dz = Array1::from_vec(self.grid.spacing.z.iter().map(|&v| v as f32).collect());
        setup.set_spacing(dx, dy, dz)?;
        setup.set_courant_number(courant_number)?;
        setup.epsilon_r = self.epsilon_r.clone();
        setup.sigma_k = self.sigma_k.clone();
        setup.mu_r = self.mu_r.clone();
        setup.pml = self.pml.clone();
        for sheet in &self.pec_sheets {
            setup.add_pec_sheet(sheet.clone())?;
        }
        for elem in &self.pec_lumped {
            setup.add_lumped_element(elem.clone())?;
        }
        setup.validate()?;
        Ok(setup)
    }

    /// Packs the non-uniform Yee grid and cell material/PEC flags for GPU DDA raystepping.
    pub fn pack_for_gpu(&self) -> PackedYeeGrid {
        let nx = self.grid.size.x;
        let ny = self.grid.size.y;
        let nz = self.grid.size.z;

        let x_offset = 0u32;
        let y_offset = self.grid.lines.x.len() as u32;
        let z_offset = y_offset + (self.grid.lines.y.len() as u32);

        let mut grid_lines =
            Vec::with_capacity(self.grid.lines.x.len() + self.grid.lines.y.len() + self.grid.lines.z.len());
        grid_lines.extend(self.grid.lines.x.iter().map(|&v| v as f32));
        grid_lines.extend(self.grid.lines.y.iter().map(|&v| v as f32));
        grid_lines.extend(self.grid.lines.z.iter().map(|&v| v as f32));

        let mut cell_data = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let mat = self.cell_materials[[k, j, i]] as u32;
                    let flags = self.pec_face_flags[[k, j, i]] as u32;
                    cell_data.push(mat | (flags << 16));
                }
            }
        }

        PackedYeeGrid {
            size: Vector3::new(nx as u32, ny as u32, nz as u32),
            grid_lines,
            x_offset,
            y_offset,
            z_offset,
            cell_data,
        }
    }
}

fn material_cell_props(
    scene: &GeometryScene,
    mat_id: MaterialId,
    config: &RasteriseConfig,
) -> (f32, f32, f32) {
    let mat = scene
        .material(mat_id)
        .expect("validated scene material ID must exist");
    match mat.kind {
        MaterialKind::Dielectric {
            epsilon_r,
            sigma_k,
            mu_r,
        } => (epsilon_r, sigma_k, mu_r),
        MaterialKind::Pec => {
            let sigma = if config.solid_pec_as_lumped {
                0.0
            } else {
                COPPER_SIGMA
            };
            (AIR_EPSILON_R, sigma, VACUUM_MU_R)
        }
    }
}

fn rasterise_pec_sheets(
    scene: &GeometryScene,
    grid: &GradedGrid3D,
    sheet_tol: f64,
    pec_face_flags: &mut Array3<u8>,
) -> GeomResult<Vec<PecSheet>> {
    // Collect unique `(axis_id, plane_index)` planes touched by any Sheet op.
    let mut touched_planes: BTreeSet<(u8, usize)> = BTreeSet::new();
    for op in scene.ops() {
        if let CsgOp::Add {
            primitive: Primitive::Sheet { normal, coord, .. },
            material,
            ..
        } = op
        {
            let is_pec = scene
                .material(*material)
                .is_some_and(|m| matches!(m.kind, MaterialKind::Pec));
            if !is_pec {
                continue;
            }
            let (plane_idx, err) = grid.nearest_line(*normal, *coord);
            if err.abs() > sheet_tol {
                return Err(GeomError::Rasterise(format!(
                    "Sheet plane on axis {} at {coord} did not snap within tolerance ({sheet_tol}); nearest grid line error is {err}",
                    normal.label()
                )));
            }
            touched_planes.insert((*normal as u8, plane_idx));
        }
    }

    let mut sheets = Vec::new();
    for (axis_raw, plane_idx) in touched_planes {
        let normal = match axis_raw {
            0 => Axis3D::X,
            1 => Axis3D::Y,
            _ => Axis3D::Z,
        };
        let (u_ax, v_ax) = sheet_tangential_axes(normal);
        let plane_coord = grid.lines.get_axis(normal)[plane_idx];
        let nu = *grid.size.get_axis(u_ax);
        let nv = *grid.size.get_axis(v_ax);

        let mut mask = vec![false; nu * nv];
        for iv in 0..nv {
            let v_mid = grid.cell_center(v_ax, iv);
            for iu in 0..nu {
                let u_mid = grid.cell_center(u_ax, iu);
                if let Some(mat_id) =
                    scene.eval_sheet_material(normal, plane_coord, u_mid, v_mid, sheet_tol)
                    && scene
                        .material(mat_id)
                        .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
                {
                    mask[iv * nu + iu] = true;
                    // Mark low-face PEC flag for the DDA shader when plane_idx < grid.size[normal].
                    match normal {
                        Axis3D::X if plane_idx < grid.size.x => {
                            pec_face_flags[[iv, iu, plane_idx]] |= PEC_FACE_NEG_X;
                        }
                        Axis3D::Y if plane_idx < grid.size.y => {
                            pec_face_flags[[iv, plane_idx, iu]] |= PEC_FACE_NEG_Y;
                        }
                        Axis3D::Z if plane_idx < grid.size.z => {
                            pec_face_flags[[plane_idx, iv, iu]] |= PEC_FACE_NEG_Z;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Greedy maximal rectangle decomposition into `ec_fdtd_3d::PecSheet`s.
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
                let u_end = iu;

                let mut v_end = iv + 1;
                'extend_v: while v_end < nv {
                    for u in u_start..u_end {
                        if !mask[v_end * nu + u] {
                            break 'extend_v;
                        }
                    }
                    v_end += 1;
                }

                for v in iv..v_end {
                    for u in u_start..u_end {
                        mask[v * nu + u] = false;
                    }
                }

                sheets.push(PecSheet {
                    normal,
                    plane_index: plane_idx,
                    u_range: u_start..u_end,
                    v_range: iv..v_end,
                });
            }
        }
    }

    Ok(sheets)
}

fn build_solid_pec_lumped(
    scene: &GeometryScene,
    cell_materials: &Array3<u16>,
    size: Vector3<usize>,
) -> Vec<LumpedElement> {
    let mut elements = Vec::new();
    let is_pec_mat = |id: u16| -> bool {
        scene
            .material(MaterialId(id))
            .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
    };

    // Run-length merge contiguous PEC cells along X to keep LumpedElement count compact.
    for k in 0..size.z {
        for j in 0..size.y {
            let mut i = 0;
            while i < size.x {
                if !is_pec_mat(cell_materials[[k, j, i]]) {
                    i += 1;
                    continue;
                }
                let i_start = i;
                while i < size.x && is_pec_mat(cell_materials[[k, j, i]]) {
                    i += 1;
                }
                let run = (i - i_start) as u32;
                let off = Vector3::new(i_start as u32, j as u32, k as u32);
                // Zero all X, Y, Z voltage edges bounding/inside cells [i_start..i, j, k].
                elements.push(LumpedElement {
                    direction: Axis3D::X,
                    offset: off,
                    size: Vector3::new(run, 2, 2),
                    kind: LumpedKind::Pec,
                });
                elements.push(LumpedElement {
                    direction: Axis3D::Y,
                    offset: off,
                    size: Vector3::new(run + 1, 1, 2),
                    kind: LumpedKind::Pec,
                });
                elements.push(LumpedElement {
                    direction: Axis3D::Z,
                    offset: off,
                    size: Vector3::new(run + 1, 2, 1),
                    kind: LumpedKind::Pec,
                });
            }
        }
    }
    elements
}
