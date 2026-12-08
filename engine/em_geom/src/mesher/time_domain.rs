use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    constants::C0,
    error::{GeomError, GeomResult},
    material::MaterialKind,
    mesher::{FaceSpec, GridConfig, MeshDiagnostics, MeshPolicy},
    primitive::{Aabb, Primitive, sheet_tangential_axes},
    scene::{CsgOp, GeometryScene},
};

/// Configuration for the FDTD Thirds Rule at 2D metal (`Primitive::Sheet` + `MaterialKind::Pec`)
/// edges (@pitfall(PIT-007)).
///
/// At 2D metal edges, strong singular transverse electric fields cause naive on-edge grid lines
/// to shift line impedance and effective permittivity. Placing a straddling cell `1/3` inside and
/// `2/3` outside the metal edge significantly improves microstrip/patch accuracy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThirdsRuleConfig {
    /// Enables 1/3-inside / 2/3-outside straddling cells on interior 2D PEC sheet edges.
    pub enabled: bool,
    /// Optional explicit straddling cell width `delta_e` (meters). When `None`, derived
    /// automatically from `min(sheet_span / 6.0, local_wavelength_step / 2.0)`.
    pub edge_resolution: Option<f64>,
}

/// [`MeshPolicy`] for the time-domain equivalent-circuit FDTD solver (@pitfall(PIT-007)).
///
/// - Cell width is bounded by `lambda_min / cells_per_wavelength` using the local material
///   refractive index `sqrt(epsilon_r * mu_r)`.
/// - `pml_cells` CPML cells are extruded on each face and stay part of the grid.
/// - With `auto_pml_quarter_wave_padding` and `f_min_hz`, PML-terminated faces get at least
///   `lambda_max / 4` air clearance.
/// - The Thirds Rule places straddling grid lines at interior 2D PEC sheet edges.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeDomainMeshPolicy {
    /// Maximum excited simulation frequency in Hz (defines shortest wavelength `lambda_min`).
    pub f_max_hz: f64,
    /// Optional lowest frequency of interest in Hz (defines `lambda_max = c0 / f_min` for
    /// quarter-wave PML clearance checks and `auto_pml_quarter_wave_padding`).
    pub f_min_hz: Option<f64>,
    /// Target minimum number of cells per shortest local wavelength (`lambda_min / N`).
    /// Must be `>= 10` for FDTD stability/dispersion; `>= 15` is recommended.
    pub cells_per_wavelength: f64,
    /// When `true` and `f_min_hz` is `Some(f_min)`, any face with `pml_cells > 0` automatically
    /// receives at least `lambda_max / 4 = c0 / (4 * f_min)` air clearance to the PML.
    pub auto_pml_quarter_wave_padding: bool,
    /// Uniform CPML absorbing cells extruded outside the padded domain on each face.
    pub pml_cells: FaceSpec<usize>,
    /// Thirds Rule configuration for 2D metal (`Primitive::Sheet` + `Pec`) edges.
    pub thirds_rule: ThirdsRuleConfig,
}

impl TimeDomainMeshPolicy {
    /// Defaults for a given maximum simulation frequency `f_max_hz`: 15 cells per wavelength,
    /// no PML, no quarter-wave clearance, Thirds Rule off.
    pub fn for_max_frequency(f_max_hz: f64) -> Self {
        Self {
            f_max_hz,
            f_min_hz: None,
            cells_per_wavelength: 15.0,
            auto_pml_quarter_wave_padding: false,
            pml_cells: FaceSpec::uniform(0),
            thirds_rule: ThirdsRuleConfig::default(),
        }
    }

    /// Precision RF band defaults (`f_min_hz..=f_max_hz`): 15 cells per wavelength, 8 PML cells
    /// per face with automatic `lambda_max / 4` clearance, and the 2D metal Thirds Rule enabled
    /// (@pitfall(PIT-007)).
    pub fn for_rf_band(f_min_hz: f64, f_max_hz: f64) -> Self {
        Self {
            f_max_hz,
            f_min_hz: Some(f_min_hz),
            cells_per_wavelength: 15.0,
            auto_pml_quarter_wave_padding: true,
            pml_cells: FaceSpec::uniform(8),
            thirds_rule: ThirdsRuleConfig {
                enabled: true,
                edge_resolution: None,
            },
        }
    }

    /// Maximum free-space cell spacing `c0 / (f_max * cells_per_wavelength)`, capped by
    /// `grid.max_cell_size`.
    pub fn free_space_max_step(&self, grid: &GridConfig) -> f64 {
        let h = C0 / (self.f_max_hz * self.cells_per_wavelength);
        match grid.max_cell_size {
            Some(cap) => h.min(cap),
            None => h,
        }
    }
}

impl MeshPolicy for TimeDomainMeshPolicy {
    fn validate(&self) -> GeomResult<()> {
        if !self.f_max_hz.is_finite() || self.f_max_hz <= 0.0 {
            return Err(GeomError::InvalidMeshConfig(format!(
                "f_max_hz must be finite and > 0 (got {})",
                self.f_max_hz
            )));
        }
        if let Some(f_min) = self.f_min_hz
            && (!f_min.is_finite() || f_min <= 0.0 || f_min > self.f_max_hz)
        {
            return Err(GeomError::InvalidMeshConfig(format!(
                "f_min_hz must be finite, > 0, and <= f_max_hz (got {f_min} vs {})",
                self.f_max_hz
            )));
        }
        if let Some(de) = self.thirds_rule.edge_resolution
            && (!de.is_finite() || de <= 0.0)
        {
            return Err(GeomError::InvalidMeshConfig(format!(
                "thirds_rule.edge_resolution must be finite and > 0 (got {de})"
            )));
        }
        if !self.cells_per_wavelength.is_finite() || self.cells_per_wavelength <= 0.0 {
            return Err(GeomError::InvalidMeshConfig(format!(
                "cells_per_wavelength must be finite and > 0 (got {})",
                self.cells_per_wavelength
            )));
        }
        Ok(())
    }

    /// `lambda_max / 4` on every PML-terminated face when `auto_pml_quarter_wave_padding` and
    /// `f_min_hz` are set (@pitfall(PIT-007)), otherwise zero.
    fn min_padding(&self) -> FaceSpec<f64> {
        let qwave = if self.auto_pml_quarter_wave_padding {
            self.f_min_hz.map_or(0.0, |f_min| C0 / (4.0 * f_min))
        } else {
            0.0
        };
        let mut padding = FaceSpec::uniform(0.0);
        for axis in Axis3D::ALL {
            let (pml_n, pml_p) = self.pml_cells.axis(axis);
            if pml_n > 0 {
                *padding.neg.get_axis_mut(axis) = qwave;
            }
            if pml_p > 0 {
                *padding.pos.get_axis_mut(axis) = qwave;
            }
        }
        padding
    }

    /// Thirds Rule anchors for 2D PEC sheets (@pitfall(PIT-007)): replaces interior tangential
    /// sheet edge anchors with a straddling cell placed 1/3 inside and 2/3 outside the metal edge.
    fn op_anchors(
        &self,
        scene: &GeometryScene,
        op: &CsgOp,
        axis: Axis3D,
        padded_domain: Aabb,
        grid: &GridConfig,
        out: &mut Vec<f64>,
    ) -> bool {
        if !self.thirds_rule.enabled {
            return false;
        }
        let CsgOp::Add {
            primitive:
                Primitive::Sheet {
                    normal,
                    coord,
                    u_range,
                    v_range,
                },
            material,
            ..
        } = op
        else {
            return false;
        };
        if !scene
            .material(*material)
            .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
        {
            return false;
        }

        let snap_tolerance = grid.snap_tolerance;
        let (domain_lo, domain_hi) = padded_domain.axis_range(axis);
        let (u_ax, v_ax) = sheet_tangential_axes(*normal);
        if axis == *normal {
            out.push(*coord);
        } else if axis == u_ax || axis == v_ax {
            let (lo, hi) = if axis == u_ax { *u_range } else { *v_range };
            let span = hi - lo;
            let auto_delta = (span / 6.0).min(self.free_space_max_step(grid) * 0.5);
            let delta_e = self
                .thirds_rule
                .edge_resolution
                .unwrap_or(auto_delta)
                .min(span * 0.75)
                .max(grid.min_cell_size);

            // @pitfall(PIT-007): Thirds Rule — place grid lines 2/3 outside and 1/3 inside
            // interior 2D metal edges so Yee cell-center rasterisation starts/ends 1/3 inside.
            let lo_out = lo - (2.0 / 3.0) * delta_e;
            let lo_in = lo + (1.0 / 3.0) * delta_e;
            if lo_out > domain_lo + snap_tolerance {
                out.push(lo_out);
                out.push(lo_in);
            } else {
                out.push(lo);
            }

            let hi_in = hi - (1.0 / 3.0) * delta_e;
            let hi_out = hi + (2.0 / 3.0) * delta_e;
            if hi_out < domain_hi - snap_tolerance {
                out.push(hi_in);
                out.push(hi_out);
            } else {
                out.push(hi);
            }
        }
        true
    }

    /// `lambda_min / cells_per_wavelength` using the largest refractive index among `Add` ops
    /// whose AABB overlaps the interval midpoint on `axis`.
    fn max_step(
        &self,
        scene: &GeometryScene,
        axis: Axis3D,
        interval: (f64, f64),
        grid: &GridConfig,
    ) -> f64 {
        let (a, b) = interval;
        let mid = 0.5 * (a + b);
        let mut max_n = 1.0f64;
        for op in scene.ops() {
            let (p_lo, p_hi) = op.primitive().aabb().axis_range(axis);
            let overlaps =
                mid >= p_lo - grid.snap_tolerance && mid <= p_hi + grid.snap_tolerance;
            if overlaps
                && let CsgOp::Add { material, .. } = op
                && let Some(mat) = scene.material(*material)
            {
                max_n = max_n.max(mat.kind.refractive_index());
            }
        }
        C0 / (self.f_max_hz * max_n * self.cells_per_wavelength)
    }

    fn boundary_cells(&self) -> FaceSpec<usize> {
        self.pml_cells
    }

    /// Checks against standard 3D FDTD meshing guidelines (@pitfall(PIT-007)): cells per
    /// wavelength, adjacent-cell grading ratio, and `lambda / 4` clearance to every PML face.
    fn diagnostics(&self, grid: &GridConfig) -> MeshDiagnostics {
        let mut warnings = Vec::new();
        if self.cells_per_wavelength < 10.0 {
            warnings.push(format!(
                "cells_per_wavelength ({:.1}) is below the FDTD minimum of 10 (recommended >= 15); expect severe numerical dispersion",
                self.cells_per_wavelength
            ));
        } else if self.cells_per_wavelength < 15.0 {
            warnings.push(format!(
                "cells_per_wavelength ({:.1}) is below the recommended 15 cells/lambda_min",
                self.cells_per_wavelength
            ));
        }
        if grid.max_grading_ratio > 2.0 {
            warnings.push(format!(
                "max_grading_ratio ({:.2}) exceeds 2.0; neighboring cells should not differ by more than ~2x to avoid spurious reflections",
                grid.max_grading_ratio
            ));
        }
        let eff_pad = grid.padding_at_least(self.min_padding());
        let ref_freq = self.f_min_hz.unwrap_or(self.f_max_hz);
        let qwave = C0 / (4.0 * ref_freq);
        for axis in Axis3D::ALL {
            let (pml_n, pml_p) = self.pml_cells.axis(axis);
            let (pad_n, pad_p) = eff_pad.axis(axis);
            if pml_n > 0 && pad_n < qwave * (1.0 - 1e-6) {
                warnings.push(format!(
                    "-{} PML clearance ({:.2} mm) is below lambda/4 ({:.2} mm at {:.2} GHz)",
                    axis.label(),
                    pad_n * 1e3,
                    qwave * 1e3,
                    ref_freq * 1e-9
                ));
            }
            if pml_p > 0 && pad_p < qwave * (1.0 - 1e-6) {
                warnings.push(format!(
                    "+{} PML clearance ({:.2} mm) is below lambda/4 ({:.2} mm at {:.2} GHz)",
                    axis.label(),
                    pad_p * 1e3,
                    qwave * 1e3,
                    ref_freq * 1e-9
                ));
            }
        }
        MeshDiagnostics { warnings }
    }
}
