//! Lowers a solver-neutral [`SceneRaster`] into equivalent-circuit FDTD inputs: subcell-averaged
//! ε/σ/μ, zero-thickness `PecSheet` rectangles, volumetric PEC edge overrides, and the CPML
//! config, then exports a validated [`ec_fdtd_3d::DiscreteScene`].

use cgmath::Vector3;
use ec_fdtd_3d::{
    AIR_EPSILON_R, COPPER_SIGMA, DiscreteScene, LumpedElement, LumpedKind, PecSheet, VACUUM_MU_R,
    cpml::PmlConfig,
};
use em_geom::{
    EntityId, GeometryScene, GradedGrid3D, MaterialId, MaterialKind, MeshConfig, RasterConfig,
    SceneRaster,
};
use gpu_common::primitives::{AsNdArrayShape, Axis3D};
use ndarray::{Array1, Array3};

use crate::{error::FdtdGeomResult, pml::pml_config};

/// Bit flags stored in `pec_face_flags` (and bits `16..18` of packed GPU `cell_data`).
pub const PEC_FACE_NEG_X: u8 = 1 << 0;
pub const PEC_FACE_NEG_Y: u8 = 1 << 1;
pub const PEC_FACE_NEG_Z: u8 = 1 << 2;

/// Controls how a [`GeometryScene`] is rasterised and lowered onto a Yee grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasteriseConfig {
    /// Solver-neutral sampling settings (subcell samples, sheet snapping tolerance).
    pub raster: RasterConfig,
    /// When `true`, volumetric `MaterialKind::Pec` cells emit exact `LumpedKind::Pec` edge
    /// overrides on `DiscreteScene`; when `false`, they fall back to `COPPER_SIGMA` conductivity.
    pub solid_pec_as_lumped: bool,
}

impl Default for RasteriseConfig {
    fn default() -> Self {
        Self {
            raster: RasterConfig::default(),
            solid_pec_as_lumped: true,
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

/// FDTD items derived from one entity, see [`RasterisedScene::derived_from`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DerivedItems {
    /// Indices into `RasterisedScene::pec_sheets` / `DiscreteScene::pec_sheets`.
    pub pec_sheets: Vec<usize>,
    /// Indices into `RasterisedScene::pec_lumped` / `DiscreteScene::lumped_elements`.
    pub pec_lumped: Vec<usize>,
}

/// A [`SceneRaster`] lowered into FDTD inputs.
#[derive(Clone, Debug)]
pub struct RasterisedScene {
    /// The solver-neutral raster this was lowered from (grid, cell materials, sheet planes).
    pub raster: SceneRaster,
    /// Cell-centered relative permittivity (`shape = [nz, ny, nx]`).
    pub epsilon_r: Array3<f32>,
    /// Cell-centered conductivity in S/m (`shape = [nz, ny, nx]`).
    pub sigma_k: Array3<f32>,
    /// Cell-centered relative permeability (`shape = [nz, ny, nx]`).
    pub mu_r: Array3<f32>,
    /// Zero-thickness 2D PEC sheets on Yee grid planes (decomposed from masked sheet planes).
    pub pec_sheets: Vec<PecSheet>,
    /// Ops whose sheet cells make up each entry of `pec_sheets` (index-aligned, sorted, unique).
    /// `to_setup` adds sheets in order, so index `i` also matches `setup.pec_sheets[i]`.
    pub pec_sheet_sources: Vec<Vec<EntityId>>,
    /// Per-cell low-face PEC flags (`shape = [nz, ny, nx]`), using `PEC_FACE_NEG_{X,Y,Z}`.
    pub pec_face_flags: Array3<u8>,
    /// Volumetric PEC edge overrides (populated when `solid_pec_as_lumped` is `true`).
    pub pec_lumped: Vec<LumpedElement>,
    /// Ops owning the cells behind each entry of `pec_lumped` (index-aligned, sorted, unique).
    /// `to_setup` adds these first, so index `i` also matches `setup.lumped_elements[i]`.
    pub pec_lumped_sources: Vec<Vec<EntityId>>,
    /// CPML boundary configuration matching `grid.boundary_cells`.
    pub pml: PmlConfig,
}

impl RasterisedScene {
    /// Generates a graded grid with the time-domain `mesh_config`, rasterises `scene` onto it,
    /// and lowers the result.
    pub fn build(
        scene: &GeometryScene,
        mesh_config: &MeshConfig,
        config: &RasteriseConfig,
    ) -> FdtdGeomResult<Self> {
        let grid = GradedGrid3D::generate(scene, mesh_config)?;
        let pml = pml_config(mesh_config.policy.pml_cells);
        Self::rasterise_onto(scene, grid, pml, config)
    }

    /// Rasterises `scene` onto an already-generated grid and lowers the result.
    pub fn rasterise_onto(
        scene: &GeometryScene,
        grid: GradedGrid3D,
        pml: PmlConfig,
        config: &RasteriseConfig,
    ) -> FdtdGeomResult<Self> {
        let raster = SceneRaster::rasterise_onto(scene, grid, &config.raster)?;
        Ok(Self::lower(scene, raster, pml, config.solid_pec_as_lumped))
    }

    /// Lowers an existing solver-neutral `raster` of `scene` into FDTD inputs.
    pub fn lower(
        scene: &GeometryScene,
        raster: SceneRaster,
        pml: PmlConfig,
        solid_pec_as_lumped: bool,
    ) -> Self {
        let (epsilon_r, sigma_k, mu_r) = lower_cell_properties(scene, &raster, solid_pec_as_lumped);
        let (pec_sheets, pec_sheet_sources, pec_face_flags) = lower_pec_sheets(scene, &raster);
        let (pec_lumped, pec_lumped_sources) = if solid_pec_as_lumped {
            build_solid_pec_lumped(scene, &raster)
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            raster,
            epsilon_r,
            sigma_k,
            mu_r,
            pec_sheets,
            pec_sheet_sources,
            pec_face_flags,
            pec_lumped,
            pec_lumped_sources,
            pml,
        }
    }

    /// Indices into `pec_sheets` and `pec_lumped` (and therefore into the exported
    /// `DiscreteScene`'s
    /// `pec_sheets` / `lumped_elements`) that `id` contributed to.
    pub fn derived_from(&self, id: impl Into<EntityId>) -> DerivedItems {
        let id = id.into();
        let pick = |sources: &[Vec<EntityId>]| -> Vec<usize> {
            sources
                .iter()
                .enumerate()
                .filter(|(_, s)| s.binary_search(&id).is_ok())
                .map(|(i, _)| i)
                .collect()
        };
        DerivedItems {
            pec_sheets: pick(&self.pec_sheet_sources),
            pec_lumped: pick(&self.pec_lumped_sources),
        }
    }

    /// The Yee grid (including extruded PML cells).
    pub fn grid(&self) -> &GradedGrid3D {
        &self.raster.grid
    }

    /// Dominant material ID per cell (`shape = [nz, ny, nx]`).
    pub fn cell_materials(&self) -> &Array3<u16> {
        &self.raster.cell_materials
    }

    /// Exports this rasterised scene into a validated pure-CPU [`ec_fdtd_3d::DiscreteScene`].
    pub fn to_setup(&self, courant_number: f64) -> FdtdGeomResult<DiscreteScene> {
        let grid = self.grid();
        let mut setup = DiscreteScene::new(grid.size);
        let dx = Array1::from_vec(grid.spacing.x.iter().map(|&v| v as f32).collect());
        let dy = Array1::from_vec(grid.spacing.y.iter().map(|&v| v as f32).collect());
        let dz = Array1::from_vec(grid.spacing.z.iter().map(|&v| v as f32).collect());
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
        let grid = self.grid();
        let nx = grid.size.x;
        let ny = grid.size.y;
        let nz = grid.size.z;

        let x_offset = 0u32;
        let y_offset = grid.lines.x.len() as u32;
        let z_offset = y_offset + (grid.lines.y.len() as u32);

        let mut grid_lines =
            Vec::with_capacity(grid.lines.x.len() + grid.lines.y.len() + grid.lines.z.len());
        grid_lines.extend(grid.lines.x.iter().map(|&v| v as f32));
        grid_lines.extend(grid.lines.y.iter().map(|&v| v as f32));
        grid_lines.extend(grid.lines.z.iter().map(|&v| v as f32));

        let cell_materials = self.cell_materials();
        let mut cell_data = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let mat = cell_materials[[k, j, i]] as u32;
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

fn is_pec(scene: &GeometryScene, id: MaterialId) -> bool {
    scene
        .material(id)
        .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
}

/// FDTD `(epsilon_r, sigma_k, mu_r)` for one material. Volumetric PEC is either represented by
/// edge overrides (zero conductivity here) or approximated as copper.
fn material_cell_props(
    scene: &GeometryScene,
    mat_id: MaterialId,
    solid_pec_as_lumped: bool,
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
            let sigma = if solid_pec_as_lumped {
                0.0
            } else {
                COPPER_SIGMA
            };
            (AIR_EPSILON_R, sigma, VACUUM_MU_R)
        }
    }
}

/// Cell-centered ε/σ/μ: the cell's material when sampled once, otherwise the arithmetic mean
/// over all subcell samples.
fn lower_cell_properties(
    scene: &GeometryScene,
    raster: &SceneRaster,
    solid_pec_as_lumped: bool,
) -> (Array3<f32>, Array3<f32>, Array3<f32>) {
    let grid = &raster.grid;
    let shape = grid.size.into_ndarray_shape();
    let mut epsilon_r = Array3::<f32>::from_elem(shape, AIR_EPSILON_R);
    let mut sigma_k = Array3::<f32>::zeros(shape);
    let mut mu_r = Array3::<f32>::from_elem(shape, VACUUM_MU_R);
    let total_sub = raster.samples_per_cell() as f64;

    for k in 0..grid.size.z {
        for j in 0..grid.size.y {
            for i in 0..grid.size.x {
                let (er, sk, mr) = if raster.subcell_samples == 1 {
                    let id = MaterialId(raster.cell_materials[[k, j, i]]);
                    material_cell_props(scene, id, solid_pec_as_lumped)
                } else {
                    let mut sum = (0.0f64, 0.0f64, 0.0f64);
                    for &(id, count) in raster.cell_samples(k, j, i).iter() {
                        let (er, sk, mr) = material_cell_props(scene, id, solid_pec_as_lumped);
                        let n = count as f64;
                        sum.0 += er as f64 * n;
                        sum.1 += sk as f64 * n;
                        sum.2 += mr as f64 * n;
                    }
                    (
                        (sum.0 / total_sub) as f32,
                        (sum.1 / total_sub) as f32,
                        (sum.2 / total_sub) as f32,
                    )
                };
                epsilon_r[[k, j, i]] = er;
                sigma_k[[k, j, i]] = sk;
                mu_r[[k, j, i]] = mr;
            }
        }
    }
    (epsilon_r, sigma_k, mu_r)
}

/// Sorted, deduplicated owner ids.
fn unique_sources(mut ids: Vec<EntityId>) -> Vec<EntityId> {
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Decomposes the PEC cells of every sheet plane into maximal `PecSheet` rectangles (with the
/// ops owning each rectangle's cells) and sets the matching low-face flags for the DDA shader.
fn lower_pec_sheets(
    scene: &GeometryScene,
    raster: &SceneRaster,
) -> (Vec<PecSheet>, Vec<Vec<EntityId>>, Array3<u8>) {
    let grid = &raster.grid;
    let mut pec_face_flags = Array3::<u8>::zeros(grid.size.into_ndarray_shape());
    let mut sheets = Vec::new();
    let mut sources = Vec::new();

    for plane in &raster.sheet_planes {
        let (normal, plane_idx, nu, nv) = (plane.normal, plane.plane_index, plane.nu, plane.nv);
        let mut mask: Vec<bool> = plane
            .cells
            .iter()
            .map(|cell| cell.is_some_and(|id| is_pec(scene, id)))
            .collect();

        // Mark low-face PEC flags for the DDA shader when plane_idx < grid.size[normal].
        for iv in 0..nv {
            for iu in 0..nu {
                if !mask[iv * nu + iu] {
                    continue;
                }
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

                let mut owners = Vec::new();
                for v in iv..v_end {
                    for u in u_start..u_end {
                        mask[v * nu + u] = false;
                        owners.extend(plane.owner(u, v));
                    }
                }

                sheets.push(PecSheet {
                    normal,
                    plane_index: plane_idx,
                    u_range: u_start..u_end,
                    v_range: iv..v_end,
                });
                sources.push(unique_sources(owners));
            }
        }
    }

    (sheets, sources, pec_face_flags)
}

/// Run-length merged volumetric PEC edge overrides, with the ops owning each run's cells.
fn build_solid_pec_lumped(
    scene: &GeometryScene,
    raster: &SceneRaster,
) -> (Vec<LumpedElement>, Vec<Vec<EntityId>>) {
    let cell_materials = &raster.cell_materials;
    let size = raster.grid.size;
    let mut elements = Vec::new();
    let mut sources = Vec::new();
    let is_pec_mat = |id: u16| -> bool { is_pec(scene, MaterialId(id)) };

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
                let run_sources = unique_sources(
                    (i_start..i)
                        .filter_map(|ii| raster.cell_owner[[k, j, ii]])
                        .collect(),
                );
                sources.extend(std::iter::repeat_n(run_sources, 3));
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
    (elements, sources)
}
