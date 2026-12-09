//! [`Mesher`]: turns a [`ContinuousScene`] in metres into a [`DiscreteScene`] on a smoothly graded
//! rectilinear grid, plus a [`MeshReport`] saying how every declaration was discretised.
//!
//! Grid generation (@pitfall(PIT-007)):
//!
//! 1. **Anchors.** Every shape face, feature region face, refinement box face and domain end
//!    becomes a grid line, so declarations land exactly on the grid. With the thirds rule, the
//!    in-plane edges of PEC sheets are replaced by a line 1/3 inside and one 2/3 outside the
//!    edge.
//! 2. **Cell size.** Between two anchors, cells are at most `lambda_min / cells_per_wavelength`
//!    using the largest refractive index of any shape there, and at most any refinement's limit.
//! 3. **Grading.** Adjacent cells differ by at most `max_ratio`.
//! 4. **PML.** `pml` cells are extruded outside the padded domain on each face. They take the
//!    material and sheets of the outermost interior cell, so whatever reaches a face (a line, a
//!    substrate, a ground plane) continues through the absorber.

mod grade;
mod grid;
mod rasterise;
mod report;

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

pub use grid::{AnchorSource, FaceSpec, GridAnchor, IndexBlock, MeshGrid, NodeBox};
pub use report::{Element, MeshReport, SheetPlane, Trace};

use crate::{
    cpml::PmlConfig,
    error::{FdtdError, FdtdResult},
    features::{SceneId, ShapeId},
    grid::DEFAULT_COURANT_NUMBER,
    runner::DiscreteScene,
    scene::{Aabb, ContinuousScene, CsgOp, MaterialKind, Shape, sheet_tangential_axes},
};

/// Speed of light in vacuum (m/s).
const C0: f64 = 299_792_458.0;

/// The region a [`Refinement`] applies to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Region {
    /// A box in metres. Its faces become grid lines.
    Box(Aabb),
    /// A shape's bounding box, resolved when meshing.
    Shape(ShapeId),
}

impl From<Aabb> for Region {
    fn from(b: Aabb) -> Self {
        Self::Box(b)
    }
}

impl From<ShapeId> for Region {
    fn from(id: ShapeId) -> Self {
        Self::Shape(id)
    }
}

/// A local cell-size limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    /// Cells no wider than this (metres).
    MaxStep(f64),
    /// At least this many cells across the region.
    MinCells(usize),
}

/// A local limit on one axis of the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refinement {
    pub region: Region,
    pub axis: Axis3D,
    pub limit: Limit,
}

/// Meshing settings for the time-domain EC-FDTD solver, as a builder.
///
/// ```ignore
/// let mesher = Mesher::new(10e9).min_frequency(1e9).max_ratio(1.5).pml(8);
/// let (discrete, report) = mesher.mesh(&scene)?;
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Mesher {
    /// Highest excited frequency (Hz); sets the shortest wavelength.
    pub f_max_hz: f64,
    /// Lowest frequency of interest (Hz); sets the quarter-wave PML clearance.
    pub f_min_hz: Option<f64>,
    /// Cells per shortest local wavelength. At least 10, 15 recommended.
    pub cells_per_wavelength: f64,
    /// Cell width in the scene's densest material (metres). When set, it replaces
    /// `cells_per_wavelength` at meshing time with whatever gives this width there
    /// ([`resolved`](Mesher::resolved)), so other materials keep the same cells per wavelength.
    pub resolution: Option<f64>,
    /// Largest ratio between adjacent cell widths (`>= 1`, keep `<= 2`). `1` gives uniform
    /// cells within each anchor interval.
    pub max_ratio: f64,
    /// Global upper bound on cell width (metres).
    pub max_cell: Option<f64>,
    /// Lower bound on cell width (metres), protecting the CFL timestep.
    pub min_cell: f64,
    /// Anchors closer than this (metres) merge into one grid line.
    pub snap_tolerance: f64,
    /// Air padding around the scene's shapes (metres).
    pub padding: FaceSpec<f64>,
    /// With `f_min_hz`, raise the padding on PML faces to `lambda_max / 4`.
    pub quarter_wave_padding: bool,
    /// CPML cells extruded outside the padded domain.
    pub pml: FaceSpec<usize>,
    /// Straddle the in-plane edges of PEC sheets 1/3 inside, 2/3 outside (@pitfall(PIT-007)).
    pub thirds_rule: bool,
    /// Width of the straddling cell; derived from the sheet and wavelength when `None`.
    pub thirds_edge: Option<f64>,
    /// Local limits, applied in addition to the wavelength rule.
    pub refinements: Vec<Refinement>,
    /// Material samples per cell per axis; ε/σ/μ are averaged over them.
    pub subcell_samples: usize,
    /// Sheets snap to a grid plane within this distance (metres).
    pub sheet_tolerance: f64,
    /// Courant number of the produced [`DiscreteScene`].
    pub courant_number: f64,
    /// CPML settings of the produced [`DiscreteScene`]; their thickness is replaced by the
    /// grid's boundary cells (`pml` for generated grids).
    pub pml_settings: PmlConfig,
}

impl Mesher {
    /// Defaults for a highest frequency `f_max_hz`: 15 cells per wavelength, ratio 1.3, no
    /// padding, no PML, thirds rule off, one sample per cell.
    pub fn new(f_max_hz: f64) -> Self {
        Self {
            f_max_hz,
            f_min_hz: None,
            cells_per_wavelength: 15.0,
            resolution: None,
            max_ratio: 1.3,
            max_cell: None,
            min_cell: 1e-9,
            snap_tolerance: 1e-9,
            padding: FaceSpec::uniform(0.0),
            quarter_wave_padding: false,
            pml: FaceSpec::uniform(0),
            thirds_rule: false,
            thirds_edge: None,
            refinements: Vec::new(),
            subcell_samples: 1,
            sheet_tolerance: 1e-7,
            courant_number: DEFAULT_COURANT_NUMBER,
            pml_settings: PmlConfig::disabled(),
        }
    }

    /// RF band defaults: [`new`](Self::new) plus `f_min_hz`, 8 PML cells with quarter-wave
    /// clearance, and the thirds rule (@pitfall(PIT-007)).
    pub fn rf_band(f_min_hz: f64, f_max_hz: f64) -> Self {
        Self::new(f_max_hz)
            .min_frequency(f_min_hz)
            .pml(8)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    pub fn max_frequency(mut self, hz: f64) -> Self {
        self.f_max_hz = hz;
        self
    }

    pub fn min_frequency(mut self, hz: f64) -> Self {
        self.f_min_hz = Some(hz);
        self
    }

    pub fn cells_per_wavelength(mut self, n: f64) -> Self {
        self.cells_per_wavelength = n;
        self
    }

    /// Cells `metres` wide in the scene's densest material, graded by refractive index elsewhere
    /// (see [`resolution`](Mesher::resolution)).
    pub fn resolution(mut self, metres: f64) -> Self {
        self.resolution = Some(metres);
        self
    }

    /// This mesher with [`resolution`](Mesher::resolution) turned into the
    /// `cells_per_wavelength` that gives it in `scene`'s densest material. Without a
    /// resolution it is returned unchanged.
    pub fn resolved(&self, scene: &ContinuousScene) -> Self {
        let mut m = self.clone();
        if let Some(h) = self.resolution {
            let n_max = scene
                .ops()
                .iter()
                .filter_map(|op| match op {
                    CsgOp::Add { material, .. } => scene.material(*material),
                    _ => None,
                })
                .map(|mat| mat.kind.refractive_index())
                .fold(1.0f64, f64::max);
            m.cells_per_wavelength = C0 / (self.f_max_hz * n_max * h);
        }
        m
    }

    pub fn max_ratio(mut self, ratio: f64) -> Self {
        self.max_ratio = ratio;
        self
    }

    pub fn max_cell(mut self, metres: f64) -> Self {
        self.max_cell = Some(metres);
        self
    }

    pub fn min_cell(mut self, metres: f64) -> Self {
        self.min_cell = metres;
        self
    }

    /// The same air padding on every face.
    pub fn padding(mut self, metres: f64) -> Self {
        self.padding = FaceSpec::uniform(metres);
        self
    }

    /// Air padding below (`neg`) and above (`pos`) the scene along `axis`, leaving the other
    /// axes as they are.
    pub fn padding_axis(mut self, axis: Axis3D, neg: f64, pos: f64) -> Self {
        *self.padding.neg.get_axis_mut(axis) = neg;
        *self.padding.pos.get_axis_mut(axis) = pos;
        self
    }

    pub fn quarter_wave_padding(mut self, on: bool) -> Self {
        self.quarter_wave_padding = on;
        self
    }

    /// The same number of PML cells on every face.
    pub fn pml(mut self, cells: usize) -> Self {
        self.pml = FaceSpec::uniform(cells);
        self
    }

    /// PML cells on both faces of `axis`, leaving the other axes as they are.
    pub fn pml_axis(mut self, axis: Axis3D, cells: usize) -> Self {
        *self.pml.neg.get_axis_mut(axis) = cells;
        *self.pml.pos.get_axis_mut(axis) = cells;
        self
    }

    pub fn thirds_rule(mut self, on: bool) -> Self {
        self.thirds_rule = on;
        self
    }

    /// Width of the thirds-rule straddling cell (metres).
    pub fn thirds_edge(mut self, metres: f64) -> Self {
        self.thirds_edge = Some(metres);
        self
    }

    /// Cells no wider than `max_step` (metres) inside `region`, on every axis it has thickness.
    pub fn refine(self, region: impl Into<Region>, max_step: f64) -> Self {
        let region = region.into();
        Axis3D::ALL
            .into_iter()
            .fold(self, |m, axis| m.max_step(region, axis, max_step))
    }

    /// Cells no wider than `max_step` (metres) across `region` along `axis`.
    pub fn max_step(mut self, region: impl Into<Region>, axis: Axis3D, max_step: f64) -> Self {
        self.refinements.push(Refinement {
            region: region.into(),
            axis,
            limit: Limit::MaxStep(max_step),
        });
        self
    }

    /// At least `n` cells across `region` along `axis`.
    pub fn min_cells(mut self, region: impl Into<Region>, axis: Axis3D, n: usize) -> Self {
        self.refinements.push(Refinement {
            region: region.into(),
            axis,
            limit: Limit::MinCells(n),
        });
        self
    }

    pub fn subcell_samples(mut self, n: usize) -> Self {
        self.subcell_samples = n;
        self
    }

    pub fn courant_number(mut self, c: f64) -> Self {
        self.courant_number = c;
        self
    }

    /// CPML grading and background settings (for example `epsilon_r_eff` for a substrate that
    /// runs into the PML). The thickness comes from the grid, not from `settings`.
    pub fn pml_settings(mut self, settings: PmlConfig) -> Self {
        self.pml_settings = settings;
        self
    }

    /// Meshes `scene`: generates the grid, rasterises the shapes, and snaps every feature.
    pub fn mesh(&self, scene: &ContinuousScene) -> FdtdResult<(DiscreteScene, MeshReport)> {
        let m = self.resolved(scene);
        let grid = m.generate(scene)?;
        rasterise::discretise(&m, scene, grid, m.guideline_warnings())
    }

    /// Discretises `scene` onto a given `grid` (for example [`MeshGrid::uniform`]) instead of
    /// generating one: only the sampling settings, `courant_number` and the grid's own boundary
    /// cells apply, so the report carries no grid-generation guideline warnings. Scenes that must
    /// reproduce a hand-indexed grid exactly use this.
    pub fn mesh_onto(
        &self,
        scene: &ContinuousScene,
        grid: MeshGrid,
    ) -> FdtdResult<(DiscreteScene, MeshReport)> {
        scene.validate()?;
        self.validate_sampling()?;
        rasterise::discretise(self, scene, grid, Vec::new())
    }

    /// Generates only the grid for `scene`.
    pub fn grid(&self, scene: &ContinuousScene) -> FdtdResult<MeshGrid> {
        self.resolved(scene).generate(scene)
    }

    fn generate(&self, scene: &ContinuousScene) -> FdtdResult<MeshGrid> {
        scene.validate()?;
        self.validate(scene)?;
        let bounds = scene.bounds()?;
        let pad = self.effective_padding();
        let domain = Aabb::new(bounds.min - pad.neg, bounds.max + pad.pos);
        let mut spacing = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut lines = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut anchors = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        for axis in Axis3D::ALL {
            let (dx, l, a) = self.generate_axis(scene, domain, axis)?;
            *spacing.get_axis_mut(axis) = dx;
            *lines.get_axis_mut(axis) = l;
            *anchors.get_axis_mut(axis) = a;
        }
        Ok(MeshGrid {
            size: Vector3::from_axes(|a| spacing.get_axis(a).len()),
            spacing,
            lines,
            boundary_cells: self.pml,
            anchors,
        })
    }

    fn validate(&self, scene: &ContinuousScene) -> FdtdResult<()> {
        let fail = |msg: String| Err(FdtdError::Meshing(msg));
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(self.f_max_hz) {
            return fail(format!("max frequency must be > 0 (got {})", self.f_max_hz));
        }
        if let Some(f) = self.f_min_hz
            && (!positive(f) || f > self.f_max_hz)
        {
            return fail(format!("min frequency must be in (0, f_max] (got {f})"));
        }
        if !positive(self.cells_per_wavelength) {
            return fail("cells_per_wavelength must be > 0".to_owned());
        }
        if self.resolution.is_some_and(|h| !positive(h)) {
            return fail("resolution must be > 0".to_owned());
        }
        if !self.max_ratio.is_finite() || self.max_ratio < 1.0 {
            return fail(format!("max_ratio must be >= 1 (got {})", self.max_ratio));
        }
        if self.max_cell.is_some_and(|m| !positive(m)) || !positive(self.min_cell) {
            return fail("max_cell and min_cell must be > 0".to_owned());
        }
        if self.thirds_edge.is_some_and(|m| !positive(m)) {
            return fail("thirds_edge must be > 0".to_owned());
        }
        if !self.snap_tolerance.is_finite() || self.snap_tolerance < 0.0 {
            return fail("snap_tolerance must be >= 0".to_owned());
        }
        for axis in Axis3D::ALL {
            let (n, p) = self.padding.axis(axis);
            if !(n.is_finite() && n >= 0.0 && p.is_finite() && p >= 0.0) {
                return fail(format!("padding on {} must be >= 0", axis.label()));
            }
        }
        self.validate_sampling()?;
        for (i, r) in self.refinements.iter().enumerate() {
            let bad = match r.limit {
                Limit::MaxStep(s) => !positive(s),
                Limit::MinCells(n) => n == 0,
            };
            let missing = matches!(r.region, Region::Shape(id) if scene.op(id).is_none());
            if bad || missing {
                return fail(format!("refinement {i} is invalid: {r:?}"));
            }
        }
        Ok(())
    }

    /// Checks the settings that apply when discretising onto any grid.
    fn validate_sampling(&self) -> FdtdResult<()> {
        if self.subcell_samples == 0 {
            return Err(FdtdError::Meshing("subcell_samples must be >= 1".to_owned()));
        }
        if !self.sheet_tolerance.is_finite() || self.sheet_tolerance < 0.0 {
            return Err(FdtdError::Meshing("sheet_tolerance must be >= 0".to_owned()));
        }
        Ok(())
    }

    /// Padding raised to `lambda_max / 4` on PML faces when `quarter_wave_padding` is on.
    pub fn effective_padding(&self) -> FaceSpec<f64> {
        let qwave = match (self.quarter_wave_padding, self.f_min_hz) {
            (true, Some(f)) => C0 / (4.0 * f),
            _ => 0.0,
        };
        let mut pad = self.padding;
        for axis in Axis3D::ALL {
            let (pml_n, pml_p) = self.pml.axis(axis);
            if pml_n > 0 {
                let n = pad.neg.get_axis_mut(axis);
                *n = n.max(qwave);
            }
            if pml_p > 0 {
                let p = pad.pos.get_axis_mut(axis);
                *p = p.max(qwave);
            }
        }
        pad
    }

    /// Cell width for `cells_per_wavelength` in vacuum, capped by `max_cell`.
    fn free_space_step(&self) -> f64 {
        let h = C0 / (self.f_max_hz * self.cells_per_wavelength);
        self.max_cell.map_or(h, |cap| h.min(cap))
    }

    /// Advisories against standard FDTD meshing guidelines (@pitfall(PIT-007)).
    pub fn guideline_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        let cpw = self.cells_per_wavelength;
        if cpw < 10.0 {
            out.push(format!(
                "cells_per_wavelength ({cpw:.1}) is below the FDTD minimum of 10 (recommended \
                 >= 15); expect severe numerical dispersion"
            ));
        } else if cpw < 15.0 {
            out.push(format!(
                "cells_per_wavelength ({cpw:.1}) is below the recommended 15 cells/lambda_min"
            ));
        }
        if self.max_ratio > 2.0 {
            out.push(format!(
                "max_ratio ({:.2}) exceeds 2.0; neighbouring cells should not differ by more \
                 than ~2x to avoid spurious reflections",
                self.max_ratio
            ));
        }
        let pad = self.effective_padding();
        let f_ref = self.f_min_hz.unwrap_or(self.f_max_hz);
        let qwave = C0 / (4.0 * f_ref);
        for axis in Axis3D::ALL {
            let (pml_n, pml_p) = self.pml.axis(axis);
            let (pad_n, pad_p) = pad.axis(axis);
            for (sign, pml, pad) in [("-", pml_n, pad_n), ("+", pml_p, pad_p)] {
                if pml > 0 && pad < qwave * (1.0 - 1e-6) {
                    out.push(format!(
                        "{sign}{} PML clearance ({:.2} mm) is below lambda/4 ({:.2} mm at \
                         {:.2} GHz)",
                        axis.label(),
                        pad * 1e3,
                        qwave * 1e3,
                        f_ref * 1e-9
                    ));
                }
            }
        }
        out
    }

    fn region_range(&self, scene: &ContinuousScene, region: Region, axis: Axis3D) -> (f64, f64) {
        match region {
            Region::Box(b) => b.axis_range(axis),
            Region::Shape(id) => scene
                .op(id)
                .expect("validated")
                .shape()
                .aabb()
                .axis_range(axis),
        }
    }

    /// Thirds-rule anchors for a PEC sheet (@pitfall(PIT-007)), or `None` if the rule does not
    /// apply to `op`.
    fn thirds_anchors(
        &self,
        scene: &ContinuousScene,
        op: &CsgOp,
        axis: Axis3D,
        domain: Aabb,
    ) -> Option<Vec<f64>> {
        let CsgOp::Add {
            shape:
                Shape::Sheet {
                    normal,
                    coord,
                    u_range,
                    v_range,
                },
            material,
        } = op
        else {
            return None;
        };
        let is_pec = scene
            .material(*material)
            .is_some_and(|m| matches!(m.kind, MaterialKind::Pec));
        if !self.thirds_rule || !is_pec {
            return None;
        }
        let (u_ax, _) = sheet_tangential_axes(*normal);
        if axis == *normal {
            return Some(vec![*coord]);
        }
        let tol = self.snap_tolerance;
        let (domain_lo, domain_hi) = domain.axis_range(axis);
        let (lo, hi) = if axis == u_ax { *u_range } else { *v_range };
        let span = hi - lo;
        let auto = (span / 6.0).min(self.free_space_step() * 0.5);
        let delta = self
            .thirds_edge
            .unwrap_or(auto)
            .min(span * 0.75)
            .max(self.min_cell);

        // @pitfall(PIT-007): Thirds Rule — place grid lines 2/3 outside and 1/3 inside
        // interior 2D metal edges so Yee cell-center rasterisation starts/ends 1/3 inside.
        let mut out = Vec::with_capacity(4);
        let lo_out = lo - (2.0 / 3.0) * delta;
        if lo_out > domain_lo + tol {
            out.extend([lo_out, lo + (1.0 / 3.0) * delta]);
        } else {
            out.push(lo);
        }
        let hi_out = hi + (2.0 / 3.0) * delta;
        if hi_out < domain_hi - tol {
            out.extend([hi - (1.0 / 3.0) * delta, hi_out]);
        } else {
            out.push(hi);
        }
        Some(out)
    }

    /// Sorted, merged anchor coordinates on `axis` with the sources of each.
    fn axis_anchors(
        &self,
        scene: &ContinuousScene,
        domain: Aabb,
        axis: Axis3D,
    ) -> FdtdResult<Vec<(f64, Vec<AnchorSource>)>> {
        let tol = self.snap_tolerance;
        let (lo, hi) = domain.axis_range(axis);
        if !lo.is_finite() || !hi.is_finite() || hi - lo <= tol {
            return Err(FdtdError::Meshing(format!(
                "{}: the padded domain [{lo}, {hi}] has no extent; add padding",
                axis.label()
            )));
        }
        let mut raw = vec![(lo, AnchorSource::Domain), (hi, AnchorSource::Domain)];
        let mut coords = Vec::new();
        for (id, op) in scene.shapes() {
            coords.clear();
            match self.thirds_anchors(scene, op, axis, domain) {
                Some(c) => coords = c,
                None => op.shape().collect_anchors(axis, &mut coords),
            }
            let src = AnchorSource::Declared(id.into());
            raw.extend(coords.iter().map(|&x| (x, src)));
        }
        for (id, b) in scene.feature_regions() {
            let (a, b) = b.axis_range(axis);
            raw.push((a, AnchorSource::Declared(id)));
            if b > a {
                raw.push((b, AnchorSource::Declared(id)));
            }
        }
        for (i, r) in self.refinements.iter().enumerate() {
            if let (Region::Box(b), true) = (r.region, r.axis == axis) {
                let (a, b) = b.axis_range(axis);
                raw.extend([
                    (a, AnchorSource::Refinement(i)),
                    (b, AnchorSource::Refinement(i)),
                ]);
            }
        }

        // Keep finite anchors inside the domain, sorted by coordinate (stable), and merge those
        // within `tol`, keeping the exact domain ends. A merged anchor keeps every source.
        raw.retain(|&(x, _)| x.is_finite() && x >= lo - tol && x <= hi + tol);
        raw.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, Vec<AnchorSource>)> = vec![(lo, Vec::new())];
        let mut hi_sources = Vec::new();
        for (x, src) in raw {
            if x <= lo + tol {
                merged[0].1.push(src);
            } else if x >= hi - tol {
                hi_sources.push(src);
            } else if x - merged.last().expect("starts with lo").0 > tol {
                merged.push((x, vec![src]));
            } else {
                merged.last_mut().expect("starts with lo").1.push(src);
            }
        }
        merged.push((hi, hi_sources));
        for (_, s) in &mut merged {
            s.sort_unstable();
            s.dedup();
        }
        Ok(merged)
    }

    /// Cell widths, grid lines and anchors on one axis.
    fn generate_axis(
        &self,
        scene: &ContinuousScene,
        domain: Aabb,
        axis: Axis3D,
    ) -> FdtdResult<(Vec<f64>, Vec<f64>, Vec<GridAnchor>)> {
        let anchors = self.axis_anchors(scene, domain, axis)?;
        let coords: Vec<f64> = anchors.iter().map(|a| a.0).collect();
        let tol = self.snap_tolerance;
        let near = |x: f64, y: f64| (x - y).abs() <= tol;

        let mut intervals = Vec::with_capacity(coords.len() - 1);
        for w in coords.windows(2) {
            let (a, b) = (w[0], w[1]);
            let mid = 0.5 * (a + b);
            let mut max_step = self.max_cell.unwrap_or(f64::INFINITY);
            let mut min_cells = 1usize;

            for r in self.refinements.iter().filter(|r| r.axis == axis) {
                let (r_lo, r_hi) = self.region_range(scene, r.region, axis);
                let span = r_hi - r_lo;
                if span <= tol || mid < r_lo - tol || mid > r_hi + tol {
                    continue;
                }
                match r.limit {
                    Limit::MaxStep(s) => max_step = max_step.min(s),
                    Limit::MinCells(n) => {
                        max_step = max_step.min(span / n as f64);
                        if near(a, r_lo) && near(b, r_hi) {
                            min_cells = min_cells.max(n);
                        }
                    }
                }
            }

            // Wavelength rule: the largest refractive index of any shape spanning `mid`.
            let mut n_max = 1.0f64;
            for op in scene.ops() {
                let (p_lo, p_hi) = op.shape().aabb().axis_range(axis);
                if let CsgOp::Add { material, .. } = op
                    && mid >= p_lo - tol
                    && mid <= p_hi + tol
                    && let Some(m) = scene.material(*material)
                {
                    n_max = n_max.max(m.kind.refractive_index());
                }
            }
            max_step = max_step.min(C0 / (self.f_max_hz * n_max * self.cells_per_wavelength));

            intervals.push(grade::IntervalSpec {
                length: b - a,
                max_step: max_step.max(self.min_cell),
                min_cells,
            });
        }

        let (inner, counts) =
            grade::generate_graded_1d(&coords, &intervals, self.max_ratio, axis.label())?;
        let (neg, pos) = self.pml.axis(axis);
        let mut line = neg;
        let mut grid_anchors = Vec::with_capacity(anchors.len());
        for (k, (coord, sources)) in anchors.into_iter().enumerate() {
            grid_anchors.push(GridAnchor {
                coord,
                line,
                sources,
            });
            line += counts.get(k).copied().unwrap_or(0);
        }
        let (dx, lines) = grade::extrude_and_build_lines(coords[0], inner, neg, pos);
        Ok((dx, lines, grid_anchors))
    }
}

/// A shape's id as an anchor source, for looking up the lines it created.
impl From<ShapeId> for AnchorSource {
    fn from(id: ShapeId) -> Self {
        Self::Declared(SceneId::Shape(id))
    }
}
