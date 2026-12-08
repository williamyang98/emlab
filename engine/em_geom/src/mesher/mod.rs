//! Automatic smoothly graded rectilinear grid generation.
//!
//! The mesher is split into a solver-neutral core and a per-solver [`MeshPolicy`]:
//!
//! - [`GridConfig`] holds the settings every solver shares (grading ratio, global cell-size
//!   bounds, snapping, padding, explicit interval overrides).
//! - A [`MeshPolicy`] adds the physics-specific rules (wavelength sizing, extra anchors, boundary
//!   extrusion such as a PML, guideline diagnostics). [`TimeDomainMeshPolicy`] is the policy for
//!   the time-domain EC-FDTD solver.
//! - [`MeshConfig`] pairs the two, and [`GradedGrid3D::generate`] runs the core with the policy.

mod anchors;
mod grade_1d;
mod policy;
mod time_domain;

use std::ops::Range;

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

pub use anchors::{AnchorSource, GridAnchor};
pub use policy::MeshPolicy;
pub use time_domain::{ThirdsRuleConfig, TimeDomainMeshPolicy};

use crate::{
    error::{GeomError, GeomResult},
    mesher::{
        anchors::{AxisAnchors, collect_axis_anchors},
        grade_1d::{IntervalSpec, extrude_and_build_lines, generate_graded_1d},
    },
    primitive::Aabb,
    scene::GeometryScene,
};

/// Non-fatal meshing guideline advisories produced by [`MeshConfig::diagnostics`].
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

/// Solver-neutral settings for the rectilinear grid core.
#[derive(Clone, Debug, PartialEq)]
pub struct GridConfig {
    /// Maximum allowed width ratio between any two adjacent cells (`>= 1.0`, keep `<= 2.0`).
    /// Exactly `1.0` subdivides every interval uniformly at the finest required step.
    pub max_grading_ratio: f64,
    /// Optional global upper bound on cell width (meters).
    pub max_cell_size: Option<f64>,
    /// Hard lower bound on target cell size (meters), e.g. to protect an FDTD CFL timestep.
    pub min_cell_size: f64,
    /// Distance threshold below which nearby feature anchors merge into one grid line.
    pub snap_tolerance: f64,
    /// Extra air padding (meters) added outside the scene's bounding box on each face. A policy
    /// may raise this per face via [`MeshPolicy::min_padding`].
    pub padding: FaceSpec<f64>,
    /// Explicit per-axis interval overrides (`min_cells` / `max_step`).
    pub overrides: Vec<AxisIntervalOverride>,
}

impl Default for GridConfig {
    /// `max_grading_ratio = 1.3`, no `max_cell_size`, `1 nm` minimum cell and snap tolerance,
    /// no padding, no overrides.
    fn default() -> Self {
        Self {
            max_grading_ratio: 1.3,
            max_cell_size: None,
            min_cell_size: 1e-9,
            snap_tolerance: 1e-9,
            padding: FaceSpec::uniform(0.0),
            overrides: Vec::new(),
        }
    }
}

impl GridConfig {
    pub fn validate(&self) -> GeomResult<()> {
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

    /// Per-face padding raised to at least `min` on each face.
    pub fn padding_at_least(&self, min: FaceSpec<f64>) -> FaceSpec<f64> {
        let mut neg = self.padding.neg;
        let mut pos = self.padding.pos;
        for axis in Axis3D::ALL {
            let (min_n, min_p) = min.axis(axis);
            let n = neg.get_axis_mut(axis);
            *n = n.max(min_n);
            let p = pos.get_axis_mut(axis);
            *p = p.max(min_p);
        }
        FaceSpec::new(neg, pos)
    }
}

/// Grid generation settings: solver-neutral [`GridConfig`] plus a solver-specific
/// [`MeshPolicy`] (time-domain FDTD by default) (@pitfall(PIT-007)).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshConfig<P = TimeDomainMeshPolicy> {
    pub grid: GridConfig,
    pub policy: P,
}

impl<P: MeshPolicy> MeshConfig<P> {
    pub fn new(grid: GridConfig, policy: P) -> Self {
        Self { grid, policy }
    }

    pub fn validate(&self) -> GeomResult<()> {
        self.policy.validate()?;
        self.grid.validate()
    }

    /// Effective per-face air padding (meters): [`GridConfig::padding`] raised to the policy's
    /// [`MeshPolicy::min_padding`] (e.g. `lambda_max / 4` PML clearance, @pitfall(PIT-007)).
    pub fn effective_padding(&self) -> FaceSpec<f64> {
        self.grid.padding_at_least(self.policy.min_padding())
    }

    /// Non-fatal guideline advisories from the policy (for time-domain FDTD: cells per
    /// wavelength, grading ratio, and PML clearance).
    pub fn diagnostics(&self) -> MeshDiagnostics {
        self.policy.diagnostics(&self.grid)
    }
}

impl MeshConfig<TimeDomainMeshPolicy> {
    /// Time-domain FDTD defaults for a maximum simulation frequency `f_max_hz`
    /// ([`GridConfig::default`] + [`TimeDomainMeshPolicy::for_max_frequency`]).
    pub fn for_max_frequency(f_max_hz: f64) -> Self {
        Self::new(
            GridConfig::default(),
            TimeDomainMeshPolicy::for_max_frequency(f_max_hz),
        )
    }

    /// Time-domain FDTD precision RF band defaults ([`GridConfig::default`] +
    /// [`TimeDomainMeshPolicy::for_rf_band`]) (@pitfall(PIT-007)).
    pub fn for_rf_band(f_min_hz: f64, f_max_hz: f64) -> Self {
        Self::new(
            GridConfig::default(),
            TimeDomainMeshPolicy::for_rf_band(f_min_hz, f_max_hz),
        )
    }
}

/// Generated 3D rectilinear grid in physical coordinates (meters).
#[derive(Clone, Debug, PartialEq)]
pub struct GradedGrid3D {
    pub size: Vector3<usize>,
    /// Per-axis cell widths (`len == size[axis]`).
    pub spacing: Vector3<Vec<f64>>,
    /// Per-axis cumulative grid line coordinates (`len == size[axis] + 1`).
    pub lines: Vector3<Vec<f64>>,
    /// Cells the policy extruded outside the padded domain on each face (the PML for
    /// time-domain grids). They are included in `size`, `spacing`, and `lines`, so index `0`
    /// lies inside the `-` boundary layer.
    pub boundary_cells: FaceSpec<usize>,
    /// Per-axis anchor lines, in increasing coordinate order, each tagged with the entities
    /// (ops, overrides, domain ends) that forced it. Lines between anchors are grading fill.
    pub anchors: Vector3<Vec<GridAnchor>>,
}

impl GradedGrid3D {
    /// Generates a smoothly graded 3D grid for `scene`: the generic core places anchors, sizes
    /// and grades every interval, and `config.policy` supplies the physics-specific rules.
    pub fn generate<P: MeshPolicy>(
        scene: &GeometryScene,
        config: &MeshConfig<P>,
    ) -> GeomResult<Self> {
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
        let mut anchors = Vector3::new(Vec::new(), Vec::new(), Vec::new());

        for axis in Axis3D::ALL {
            let (dx, axis_lines, axis_anchors) =
                generate_axis(scene, &config.grid, &config.policy, padded_domain, axis)?;
            *spacing.get_axis_mut(axis) = dx;
            *lines.get_axis_mut(axis) = axis_lines;
            *anchors.get_axis_mut(axis) = axis_anchors;
        }

        let size = Vector3::new(spacing.x.len(), spacing.y.len(), spacing.z.len());
        Ok(Self {
            size,
            spacing,
            lines,
            boundary_cells: config.policy.boundary_cells(),
            anchors,
        })
    }

    /// The anchor placed at grid line `line` on `axis`, if that line is an anchor rather than
    /// grading fill.
    pub fn anchor_at_line(&self, axis: Axis3D, line: usize) -> Option<&GridAnchor> {
        let anchors = self.anchors.get_axis(axis);
        anchors
            .binary_search_by_key(&line, |a| a.line_index)
            .ok()
            .map(|i| &anchors[i])
    }

    /// Every anchor on `axis` that `source` contributed to.
    pub fn anchors_from(
        &self,
        axis: Axis3D,
        source: AnchorSource,
    ) -> impl Iterator<Item = &GridAnchor> + '_ {
        self.anchors
            .get_axis(axis)
            .iter()
            .filter(move |a| a.sources.binary_search(&source).is_ok())
    }

    /// Physical domain AABB spanned by the generated grid (including any extruded boundary
    /// cells).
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

    /// Maps a physical interval `[lo, hi]` along `axis` to the half-open cell index range.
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

fn generate_axis<P: MeshPolicy + ?Sized>(
    scene: &GeometryScene,
    grid: &GridConfig,
    policy: &P,
    padded_domain: Aabb,
    axis: Axis3D,
) -> GeomResult<(Vec<f64>, Vec<f64>, Vec<GridAnchor>)> {
    // Collect explicit override endpoints along this axis.
    let mut override_coords = Vec::new();
    for (i, ov) in grid.overrides.iter().enumerate() {
        if ov.axis == axis {
            override_coords.push((ov.start, AnchorSource::Override(i)));
            override_coords.push((ov.end, AnchorSource::Override(i)));
        }
    }

    let AxisAnchors {
        coords: anchors,
        sources: anchor_sources,
    } = collect_axis_anchors(scene, axis, padded_domain, &override_coords, grid, policy)?;

    let m = anchors.len() - 1;
    let mut intervals = Vec::with_capacity(m);

    for k in 0..m {
        let a = anchors[k];
        let b = anchors[k + 1];
        let length = b - a;
        let mid = 0.5 * (a + b);

        let mut max_step = grid.max_cell_size.unwrap_or(f64::INFINITY);
        let mut min_cells = 1usize;

        // 1. Per-primitive mesh hints across each overlapping primitive's full span on this axis.
        for op in scene.ops() {
            let Some(hint) = op.mesh_hint() else {
                continue;
            };
            let (p_lo, p_hi) = op.primitive().aabb().axis_range(axis);
            let overlaps = mid >= p_lo - grid.snap_tolerance && mid <= p_hi + grid.snap_tolerance;
            let span = p_hi - p_lo;
            if !overlaps || span <= grid.snap_tolerance {
                continue;
            }
            if let Some(n_cells) = *hint.min_cells.get_axis(axis) {
                max_step = max_step.min(span / (n_cells as f64));
                if (a - p_lo).abs() <= grid.snap_tolerance
                    && (b - p_hi).abs() <= grid.snap_tolerance
                {
                    min_cells = min_cells.max(n_cells);
                }
            }
            if let Some(step) = *hint.max_step.get_axis(axis) {
                max_step = max_step.min(step);
            }
        }

        // 2. Physics-driven limit from the solver policy (e.g. local wavelength).
        max_step = max_step.min(policy.max_step(scene, axis, (a, b), grid));

        // 3. Explicit AxisIntervalOverrides covering this interval.
        for ov in &grid.overrides {
            if ov.axis != axis {
                continue;
            }
            if mid >= ov.start - grid.snap_tolerance && mid <= ov.end + grid.snap_tolerance {
                let ov_span = ov.end - ov.start;
                if let Some(n_cells) = ov.min_cells {
                    max_step = max_step.min(ov_span / (n_cells as f64));
                    if (a - ov.start).abs() <= grid.snap_tolerance
                        && (b - ov.end).abs() <= grid.snap_tolerance
                    {
                        min_cells = min_cells.max(n_cells);
                    }
                }
                if let Some(step) = ov.max_step {
                    max_step = max_step.min(step);
                }
            }
        }

        max_step = max_step.max(grid.min_cell_size);
        intervals.push(IntervalSpec {
            length,
            max_step,
            min_cells,
        });
    }

    let (inner_dx, counts) =
        generate_graded_1d(&anchors, &intervals, grid.max_grading_ratio, axis.label())?;
    let (neg, pos) = policy.boundary_cells().axis(axis);

    let mut line_index = neg;
    let mut grid_anchors = Vec::with_capacity(anchors.len());
    for (k, (coord, sources)) in anchors.iter().copied().zip(anchor_sources).enumerate() {
        grid_anchors.push(GridAnchor {
            coord,
            line_index,
            sources,
        });
        line_index += counts.get(k).copied().unwrap_or(0);
    }

    let (dx, lines) = extrude_and_build_lines(anchors[0], inner_dx, neg, pos);
    Ok((dx, lines, grid_anchors))
}
