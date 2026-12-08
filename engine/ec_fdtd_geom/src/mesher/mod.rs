mod anchors;
mod grade_1d;

use std::ops::Range;

use cgmath::Vector3;
use ec_fdtd_3d::cpml::{PmlConfig, PmlFaceThickness};
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{GeomError, GeomResult},
    mesher::{
        anchors::collect_axis_anchors,
        grade_1d::{IntervalSpec, generate_graded_1d},
    },
    primitive::Aabb,
    scene::{CsgOp, GeometryScene},
};

/// Speed of light in vacuum (m/s).
pub const C0: f64 = 299_792_458.0;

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

/// Non-fatal FDTD meshing guideline advisories produced by [`MeshConfig::check_fdtd_guidelines`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshDiagnostics {
    pub warnings: Vec<String>,
}

impl MeshDiagnostics {
    pub fn is_clean(&self) -> bool {
        self.warnings.is_empty()
    }
}

/// Per-face specification across the 6 domain faces (`-X/+X`, `-Y/+Y`, `-Z/+Z`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSpec<T> {
    pub neg: Vector3<T>,
    pub pos: Vector3<T>,
}

impl<T: Copy> FaceSpec<T> {
    pub const fn uniform(v: T) -> Self {
        Self {
            neg: Vector3::new(v, v, v),
            pos: Vector3::new(v, v, v),
        }
    }

    pub const fn new(neg: Vector3<T>, pos: Vector3<T>) -> Self {
        Self { neg, pos }
    }

    pub fn axis(&self, axis: Axis3D) -> (T, T) {
        (*self.neg.get_axis(axis), *self.pos.get_axis(axis))
    }
}

/// Explicit per-axis interval constraint (e.g. "at least 6 cells across a microstrip trace").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisIntervalOverride {
    pub axis: Axis3D,
    pub start: f64,
    pub end: f64,
    pub min_cells: Option<usize>,
    pub max_step: Option<f64>,
}

impl AxisIntervalOverride {
    pub fn min_cells(axis: Axis3D, start: f64, end: f64, min_cells: usize) -> Self {
        Self {
            axis,
            start,
            end,
            min_cells: Some(min_cells),
            max_step: None,
        }
    }

    pub fn max_step(axis: Axis3D, start: f64, end: f64, max_step: f64) -> Self {
        Self {
            axis,
            start,
            end,
            min_cells: None,
            max_step: Some(max_step),
        }
    }

    pub fn validate(&self) -> GeomResult<()> {
        if !self.start.is_finite() || !self.end.is_finite() || self.start >= self.end {
            return Err(GeomError::InvalidMeshConfig(format!(
                "AxisIntervalOverride on {} requires finite start < end (got {}..{})",
                self.axis.label(),
                self.start,
                self.end
            )));
        }
        if let Some(n) = self.min_cells
            && n == 0
        {
            return Err(GeomError::InvalidMeshConfig(format!(
                "AxisIntervalOverride min_cells on {} must be >= 1",
                self.axis.label()
            )));
        }
        if let Some(s) = self.max_step
            && (!s.is_finite() || s <= 0.0)
        {
            return Err(GeomError::InvalidMeshConfig(format!(
                "AxisIntervalOverride max_step on {} must be finite and > 0 (got {s})",
                self.axis.label()
            )));
        }
        Ok(())
    }
}

/// Parameters controlling automatic graded Yee-grid generation (@pitfall(PIT-007)).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshConfig {
    /// Maximum excited simulation frequency in Hz (defines shortest wavelength `lambda_min`).
    pub f_max_hz: f64,
    /// Optional lowest frequency of interest in Hz (defines `lambda_max = c0 / f_min` for
    /// quarter-wave PML clearance checks and `auto_pml_quarter_wave_padding`).
    pub f_min_hz: Option<f64>,
    /// Target minimum number of cells per shortest local wavelength (`lambda_min / N`).
    /// Must be `>= 10` for FDTD stability/dispersion; `>= 15` is recommended.
    pub cells_per_wavelength: f64,
    /// Maximum allowed width ratio between any two adjacent cells (`>= 1.0`, keep `<= 2.0`).
    pub max_grading_ratio: f64,
    /// Optional global upper bound on cell width (meters).
    pub max_cell_size: Option<f64>,
    /// Hard lower bound on target cell size (meters) to protect CFL timestep.
    pub min_cell_size: f64,
    /// Distance threshold below which nearby feature anchors merge into one grid line.
    pub snap_tolerance: f64,
    /// Extra air padding (meters) added outside the scene's bounding box on each face.
    pub padding: FaceSpec<f64>,
    /// When `true` and `f_min_hz` is `Some(f_min)`, any face with `pml_cells > 0` automatically
    /// receives at least `lambda_max / 4 = c0 / (4 * f_min)` air clearance to the PML.
    pub auto_pml_quarter_wave_padding: bool,
    /// Uniform CPML absorbing cells extruded outside the padded domain on each face.
    pub pml_cells: FaceSpec<usize>,
    /// Thirds Rule configuration for 2D metal (`Primitive::Sheet` + `Pec`) edges.
    pub thirds_rule: ThirdsRuleConfig,
    /// Explicit per-axis interval overrides (`min_cells` / `max_step`).
    pub overrides: Vec<AxisIntervalOverride>,
}

impl MeshConfig {
    /// Sensible defaults for a given maximum simulation frequency `f_max_hz`.
    pub fn for_max_frequency(f_max_hz: f64) -> Self {
        Self {
            f_max_hz,
            f_min_hz: None,
            cells_per_wavelength: 15.0,
            max_grading_ratio: 1.3,
            max_cell_size: None,
            min_cell_size: 1e-9,
            snap_tolerance: 1e-9,
            padding: FaceSpec::uniform(0.0),
            auto_pml_quarter_wave_padding: false,
            pml_cells: FaceSpec::uniform(0),
            thirds_rule: ThirdsRuleConfig::default(),
            overrides: Vec::new(),
        }
    }

    /// Precision RF band defaults (`f_min_hz..=f_max_hz`): `cells_per_wavelength = 15`,
    /// `max_grading_ratio = 1.3`, automatic `lambda_max / 4` PML clearance, and the 2D metal
    /// Thirds Rule enabled (@pitfall(PIT-007)).
    pub fn for_rf_band(f_min_hz: f64, f_max_hz: f64) -> Self {
        Self {
            f_max_hz,
            f_min_hz: Some(f_min_hz),
            cells_per_wavelength: 15.0,
            max_grading_ratio: 1.3,
            max_cell_size: None,
            min_cell_size: 1e-9,
            snap_tolerance: 1e-9,
            padding: FaceSpec::uniform(0.0),
            auto_pml_quarter_wave_padding: true,
            pml_cells: FaceSpec::uniform(8),
            thirds_rule: ThirdsRuleConfig {
                enabled: true,
                edge_resolution: None,
            },
            overrides: Vec::new(),
        }
    }

    pub fn validate(&self) -> GeomResult<()> {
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
        if !self.max_grading_ratio.is_finite() || self.max_grading_ratio < 1.0 {
            return Err(GeomError::InvalidMeshConfig(format!(
                "max_grading_ratio must be finite and >= 1.0 (got {})",
                self.max_grading_ratio
            )));
        }
        if let Some(m) = self.max_cell_size
            && (!m.is_finite() || m <= 0.0)
        {
            return Err(GeomError::InvalidMeshConfig(format!(
                "max_cell_size must be finite and > 0 (got {m})"
            )));
        }
        if !self.min_cell_size.is_finite() || self.min_cell_size <= 0.0 {
            return Err(GeomError::InvalidMeshConfig(format!(
                "min_cell_size must be finite and > 0 (got {})",
                self.min_cell_size
            )));
        }
        if !self.snap_tolerance.is_finite() || self.snap_tolerance < 0.0 {
            return Err(GeomError::InvalidMeshConfig(format!(
                "snap_tolerance must be finite and >= 0 (got {})",
                self.snap_tolerance
            )));
        }
        for axis in Axis3D::ALL {
            let (p_neg, p_pos) = self.padding.axis(axis);
            if !p_neg.is_finite() || p_neg < 0.0 || !p_pos.is_finite() || p_pos < 0.0 {
                return Err(GeomError::InvalidMeshConfig(format!(
                    "padding on axis {} must be finite and >= 0",
                    axis.label()
                )));
            }
        }
        for ov in &self.overrides {
            ov.validate()?;
        }
        Ok(())
    }

    /// Effective per-face air padding (meters), incorporating `lambda_max / 4` PML clearance
    /// when `auto_pml_quarter_wave_padding` and `f_min_hz` are set (@pitfall(PIT-007)).
    pub fn effective_padding(&self) -> FaceSpec<f64> {
        let qwave = if self.auto_pml_quarter_wave_padding {
            self.f_min_hz.map_or(0.0, |f_min| C0 / (4.0 * f_min))
        } else {
            0.0
        };
        let mut neg = self.padding.neg;
        let mut pos = self.padding.pos;
        for axis in Axis3D::ALL {
            let (pml_n, pml_p) = self.pml_cells.axis(axis);
            if pml_n > 0 {
                let p = neg.get_axis_mut(axis);
                *p = p.max(qwave);
            }
            if pml_p > 0 {
                let p = pos.get_axis_mut(axis);
                *p = p.max(qwave);
            }
        }
        FaceSpec::new(neg, pos)
    }

    /// Checks this configuration against standard 3D FDTD meshing guidelines (@pitfall(PIT-007))
    /// and returns any non-fatal advisories.
    pub fn check_fdtd_guidelines(&self) -> MeshDiagnostics {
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
        if self.max_grading_ratio > 2.0 {
            warnings.push(format!(
                "max_grading_ratio ({:.2}) exceeds 2.0; neighboring cells should not differ by more than ~2x to avoid spurious reflections",
                self.max_grading_ratio
            ));
        }
        let eff_pad = self.effective_padding();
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

    /// Maximum free-space cell spacing `c0 / (f_max * cells_per_wavelength)`.
    pub fn free_space_max_step(&self) -> f64 {
        let h = C0 / (self.f_max_hz * self.cells_per_wavelength);
        match self.max_cell_size {
            Some(cap) => h.min(cap),
            None => h,
        }
    }

    /// Builds a matching `ec_fdtd_3d::cpml::PmlConfig` for the configured `pml_cells`.
    pub fn to_pml_config(&self) -> PmlConfig {
        let mut pml = PmlConfig::disabled();
        pml.thickness = Vector3::new(
            PmlFaceThickness {
                neg: self.pml_cells.neg.x,
                pos: self.pml_cells.pos.x,
            },
            PmlFaceThickness {
                neg: self.pml_cells.neg.y,
                pos: self.pml_cells.pos.y,
            },
            PmlFaceThickness {
                neg: self.pml_cells.neg.z,
                pos: self.pml_cells.pos.z,
            },
        );
        pml
    }
}

/// Generated 3D rectilinear Yee grid in physical coordinates (meters).
#[derive(Clone, Debug, PartialEq)]
pub struct GradedGrid3D {
    pub size: Vector3<usize>,
    /// Per-axis cell widths (`len == size[axis]`).
    pub spacing: Vector3<Vec<f64>>,
    /// Per-axis cumulative grid line coordinates (`len == size[axis] + 1`).
    pub lines: Vector3<Vec<f64>>,
    /// PML cell counts extruded at the boundaries of each axis.
    pub pml_cells: FaceSpec<usize>,
}

impl GradedGrid3D {
    /// Generates a smoothly graded 3D Yee grid for `scene` according to `config`.
    pub fn generate(scene: &GeometryScene, config: &MeshConfig) -> GeomResult<Self> {
        scene.validate()?;
        config.validate()?;

        let raw_bounds = scene.effective_bounds()?;
        let eff_padding = config.effective_padding();
        let padded_domain = Aabb::new(
            raw_bounds.min - eff_padding.neg,
            raw_bounds.max + eff_padding.pos,
        );

        let mut spacing = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut lines = Vector3::new(Vec::new(), Vec::new(), Vec::new());

        for axis in Axis3D::ALL {
            let (dx, axis_lines) = generate_axis(scene, config, padded_domain, axis)?;
            *spacing.get_axis_mut(axis) = dx;
            *lines.get_axis_mut(axis) = axis_lines;
        }

        let size = Vector3::new(spacing.x.len(), spacing.y.len(), spacing.z.len());
        Ok(Self {
            size,
            spacing,
            lines,
            pml_cells: config.pml_cells,
        })
    }

    /// Physical domain AABB spanned by the generated grid (including any extruded PML).
    pub fn bounds(&self) -> Aabb {
        Aabb::new(
            Vector3::new(
                *self.lines.x.first().expect("non-empty x lines"),
                *self.lines.y.first().expect("non-empty y lines"),
                *self.lines.z.first().expect("non-empty z lines"),
            ),
            Vector3::new(
                *self.lines.x.last().expect("non-empty x lines"),
                *self.lines.y.last().expect("non-empty y lines"),
                *self.lines.z.last().expect("non-empty z lines"),
            ),
        )
    }

    /// Center coordinate of cell `idx` along `axis`.
    pub fn cell_center(&self, axis: Axis3D, idx: usize) -> f64 {
        let l = self.lines.get_axis(axis);
        0.5 * (l[idx] + l[idx + 1])
    }

    /// Returns the grid line index closest to `coord` along `axis`, along with the signed error.
    pub fn nearest_line(&self, axis: Axis3D, coord: f64) -> (usize, f64) {
        let l = self.lines.get_axis(axis);
        let pos = l.partition_point(|&v| v < coord);
        if pos == 0 {
            (0, l[0] - coord)
        } else if pos >= l.len() {
            let last = l.len() - 1;
            (last, l[last] - coord)
        } else {
            let d_prev = (l[pos - 1] - coord).abs();
            let d_curr = (l[pos] - coord).abs();
            if d_prev <= d_curr {
                (pos - 1, l[pos - 1] - coord)
            } else {
                (pos, l[pos] - coord)
            }
        }
    }

    /// Maps a physical interval `[lo, hi]` along `axis` to the half-open Yee cell index range.
    pub fn span_to_cell_range(&self, axis: Axis3D, lo: f64, hi: f64) -> Range<usize> {
        let (i0, _) = self.nearest_line(axis, lo);
        let (i1, _) = self.nearest_line(axis, hi);
        let n = *self.size.get_axis(axis);
        i0.min(n)..i1.min(n)
    }

    /// Maximum adjacent cell width ratio observed on `axis`.
    pub fn max_ratio_on_axis(&self, axis: Axis3D) -> f64 {
        let ds = self.spacing.get_axis(axis);
        ds.windows(2)
            .map(|w| w[0].max(w[1]) / w[0].min(w[1]))
            .fold(1.0f64, f64::max)
    }
}

fn generate_axis(
    scene: &GeometryScene,
    config: &MeshConfig,
    padded_domain: Aabb,
    axis: Axis3D,
) -> GeomResult<(Vec<f64>, Vec<f64>)> {
    // Collect explicit override endpoints along this axis.
    let mut override_coords = Vec::new();
    for ov in &config.overrides {
        if ov.axis == axis {
            override_coords.push(ov.start);
            override_coords.push(ov.end);
        }
    }

    let base_air_step = config.free_space_max_step();
    let anchors = collect_axis_anchors(scene, axis, padded_domain, &override_coords, config)?;

    let m = anchors.len() - 1;
    let mut intervals = Vec::with_capacity(m);

    for k in 0..m {
        let a = anchors[k];
        let b = anchors[k + 1];
        let length = b - a;
        let mid = 0.5 * (a + b);

        // 1. Local material wavelength limit: find max refractive index among primitives whose
        //    AABB overlaps this interval on `axis`.
        let mut max_n = 1.0f64;
        let mut max_step = base_air_step;
        let mut min_cells = 1usize;

        for op in scene.ops() {
            let (p_lo, p_hi) = op.primitive().aabb().axis_range(axis);
            let overlaps = mid >= p_lo - config.snap_tolerance && mid <= p_hi + config.snap_tolerance;
            if !overlaps {
                continue;
            }
            if let CsgOp::Add { material, .. } = op
                && let Some(mat) = scene.material(*material)
            {
                max_n = max_n.max(mat.kind.refractive_index());
            }
            // Apply per-primitive mesh hints across the primitive's full span on this axis.
            if let Some(hint) = op.mesh_hint() {
                let span = p_hi - p_lo;
                if span > config.snap_tolerance {
                    if let Some(n_cells) = *hint.min_cells.get_axis(axis) {
                        max_step = max_step.min(span / (n_cells as f64));
                        if (a - p_lo).abs() <= config.snap_tolerance
                            && (b - p_hi).abs() <= config.snap_tolerance
                        {
                            min_cells = min_cells.max(n_cells);
                        }
                    }
                    if let Some(step) = *hint.max_step.get_axis(axis) {
                        max_step = max_step.min(step);
                    }
                }
            }
        }

        let wavelength_step = C0 / (config.f_max_hz * max_n * config.cells_per_wavelength);
        max_step = max_step.min(wavelength_step);

        // 2. Apply explicit AxisIntervalOverrides covering this interval.
        for ov in &config.overrides {
            if ov.axis != axis {
                continue;
            }
            if mid >= ov.start - config.snap_tolerance && mid <= ov.end + config.snap_tolerance {
                let ov_span = ov.end - ov.start;
                if let Some(n_cells) = ov.min_cells {
                    max_step = max_step.min(ov_span / (n_cells as f64));
                    if (a - ov.start).abs() <= config.snap_tolerance
                        && (b - ov.end).abs() <= config.snap_tolerance
                    {
                        min_cells = min_cells.max(n_cells);
                    }
                }
                if let Some(step) = ov.max_step {
                    max_step = max_step.min(step);
                }
            }
        }

        max_step = max_step.max(config.min_cell_size);
        intervals.push(IntervalSpec {
            length,
            max_step,
            min_cells,
        });
    }

    let (pml_neg, pml_pos) = config.pml_cells.axis(axis);
    generate_graded_1d(
        &anchors,
        &intervals,
        config.max_grading_ratio,
        pml_neg,
        pml_pos,
        axis.label(),
    )
}
