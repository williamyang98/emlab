//! [`Mesher2d`]: turns a [`ContinuousScene2d`] in metres into a [`DiscreteScene2d`] on a
//! smoothly graded rectilinear grid, plus a [`MeshReport2d`].

mod discrete;
mod grade;
mod report;

pub use discrete::DiscreteScene2d;
pub use report::MeshReport2d;

use std::f64::consts::TAU;

use crate::{
    Axis2d, CoordSystem2d, EdgeSpec, ElectrostaticError, Grid2d, OuterBoundary,
    scene::{Aabb2d, ContinuousScene2d, CsgOp2d, MaterialId, NetId, ShapeId},
};

/// A scene and what [`Mesher2d::mesh`] made of it.
pub type Meshed2d = (ContinuousScene2d, DiscreteScene2d, MeshReport2d);

/// The region a [`Refinement2d`] applies to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Region2d {
    /// An explicit 2D bounding box in metres.
    Box(Aabb2d),
    /// A declared shape's bounding box, resolved at meshing time.
    Shape(ShapeId),
}

impl From<Aabb2d> for Region2d {
    fn from(b: Aabb2d) -> Self {
        Self::Box(b)
    }
}

impl From<ShapeId> for Region2d {
    fn from(id: ShapeId) -> Self {
        Self::Shape(id)
    }
}

/// A local cell-size constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit2d {
    /// Cells no wider than this (metres).
    MaxStep(f64),
    /// At least this many cells spanning the region along the axis.
    MinCells(usize),
}

/// A local refinement constraint on one axis of the 2D grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refinement2d {
    pub region: Region2d,
    pub axis: Axis2d,
    pub limit: Limit2d,
}

/// Meshing settings for the 2D electrostatic finite-volume solver, as a builder.
#[derive(Clone, Debug, PartialEq)]
pub struct Mesher2d {
    /// Global upper bound on cell width (metres).
    pub max_cell: f64,
    /// Lower bound on cell width (metres).
    pub min_cell: f64,
    /// Largest allowed ratio between adjacent cell widths (`>= 1.0`).
    pub max_ratio: f64,
    /// Anchors closer than this (metres) merge into a single grid line.
    pub snap_tolerance: f64,
    /// Distance tolerance (metres) for snapping nodes onto conductor boundaries / segments.
    pub segment_tolerance: f64,
    /// Open-air padding around the scene's bounding box (metres) per edge.
    pub padding: EdgeSpec<f64>,
    /// Outer-perimeter boundary conditions per edge (defaults to [`OuterBoundary::Neumann`]).
    pub outer_boundaries: EdgeSpec<OuterBoundary>,
    /// Local cell-size / cell-count refinements.
    pub refinements: Vec<Refinement2d>,
    /// Widest cell (metres) next to a sharp outer corner of a conductor, where the field peaks.
    /// `None` treats corners like the rest of the scene.
    pub corner_cell: Option<f64>,
    /// Supersampling points per cell per axis when rasterising dielectric $\varepsilon_r$.
    pub subcell_samples: usize,
}

impl Default for Mesher2d {
    fn default() -> Self {
        Self::new()
    }
}

impl Mesher2d {
    /// Creates a mesher with sensible defaults (`max_ratio = 1.3`, `subcell_samples = 3`,
    /// `Neumann` outer boundaries).
    pub fn new() -> Self {
        Self {
            max_cell: 1e-3,
            min_cell: 1e-9,
            max_ratio: 1.3,
            snap_tolerance: 1e-9,
            segment_tolerance: 1e-7,
            padding: EdgeSpec::uniform(0.0),
            outer_boundaries: EdgeSpec::uniform(OuterBoundary::Neumann),
            refinements: Vec::new(),
            corner_cell: None,
            subcell_samples: 3,
        }
    }

    pub fn max_cell(mut self, metres: f64) -> Self {
        self.max_cell = metres;
        self
    }

    pub fn min_cell(mut self, metres: f64) -> Self {
        self.min_cell = metres;
        self
    }

    pub fn max_ratio(mut self, ratio: f64) -> Self {
        self.max_ratio = ratio;
        self
    }

    pub fn snap_tolerance(mut self, metres: f64) -> Self {
        self.snap_tolerance = metres;
        self
    }

    pub fn segment_tolerance(mut self, metres: f64) -> Self {
        self.segment_tolerance = metres;
        self
    }

    /// Same open-air padding on all four outer edges.
    pub fn padding(mut self, metres: f64) -> Self {
        self.padding = EdgeSpec::uniform(metres);
        self
    }

    /// Padding below (`neg`) and above (`pos`) the scene along `axis`.
    pub fn padding_axis(mut self, axis: Axis2d, neg: f64, pos: f64) -> Self {
        self.padding.set_axis(axis, neg, pos);
        self
    }

    /// Same outer boundary condition on all four edges.
    pub fn outer_boundary(mut self, boundary: OuterBoundary) -> Self {
        self.outer_boundaries = EdgeSpec::uniform(boundary);
        self
    }

    /// Per-edge outer boundary conditions.
    pub fn outer_boundaries(mut self, boundaries: EdgeSpec<OuterBoundary>) -> Self {
        self.outer_boundaries = boundaries;
        self
    }

    /// Cells no wider than `max_step` (metres) inside `region` along both axes.
    pub fn refine(self, region: impl Into<Region2d>, max_step: f64) -> Self {
        let region = region.into();
        self.max_step(region, Axis2d::X, max_step)
            .max_step(region, Axis2d::Y, max_step)
    }

    /// Cells no wider than `max_step` (metres) across `region` along `axis`.
    pub fn max_step(mut self, region: impl Into<Region2d>, axis: Axis2d, max_step: f64) -> Self {
        self.refinements.push(Refinement2d {
            region: region.into(),
            axis,
            limit: Limit2d::MaxStep(max_step),
        });
        self
    }

    /// At least `n` cells across `region` along `axis`.
    pub fn min_cells(mut self, region: impl Into<Region2d>, axis: Axis2d, n: usize) -> Self {
        self.refinements.push(Refinement2d {
            region: region.into(),
            axis,
            limit: Limit2d::MinCells(n),
        });
        self
    }

    /// Cells no wider than `metres` next to every sharp outer corner of a conductor, growing from
    /// there by at most [`Self::max_ratio`].
    ///
    /// The field peaks at such a corner, which is what limits the accuracy of a trace's impedance.
    pub fn corner_cell(mut self, metres: f64) -> Self {
        self.corner_cell = Some(metres);
        self
    }

    pub fn subcell_samples(mut self, n: usize) -> Self {
        self.subcell_samples = n;
        self
    }

    /// Generates a graded grid for `scene` and rasterises it into `(DiscreteScene2d, MeshReport2d)`.
    pub fn mesh(
        &self,
        scene: &ContinuousScene2d,
    ) -> Result<(DiscreteScene2d, MeshReport2d), ElectrostaticError> {
        scope::scope!("Mesher2d::mesh");
        scene.validate()?;
        self.validate(scene)?;
        let grid = self.generate_grid(scene)?;
        self.rasterise(scene, grid)
    }

    /// Rasterises `scene` directly onto an explicit `grid`.
    pub fn mesh_onto(
        &self,
        scene: &ContinuousScene2d,
        grid: Grid2d,
    ) -> Result<(DiscreteScene2d, MeshReport2d), ElectrostaticError> {
        scope::scope!("Mesher2d::mesh_onto");
        scene.validate()?;
        if self.subcell_samples == 0 {
            return Err(ElectrostaticError::Meshing(
                "subcell_samples must be >= 1".to_owned(),
            ));
        }
        self.rasterise(scene, grid)
    }

    fn validate(&self, scene: &ContinuousScene2d) -> Result<(), ElectrostaticError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(self.max_cell) || !positive(self.min_cell) || self.min_cell > self.max_cell {
            return Err(ElectrostaticError::Meshing(format!(
                "invalid cell bounds: min_cell={}, max_cell={}",
                self.min_cell, self.max_cell
            )));
        }
        if let Some(corner) = self.corner_cell
            && !positive(corner)
        {
            return Err(ElectrostaticError::Meshing(format!(
                "corner_cell must be > 0 (got {corner})"
            )));
        }
        if !self.max_ratio.is_finite() || self.max_ratio < 1.0 {
            return Err(ElectrostaticError::Meshing(format!(
                "max_ratio must be >= 1 (got {})",
                self.max_ratio
            )));
        }
        if !self.snap_tolerance.is_finite() || self.snap_tolerance < 0.0 {
            return Err(ElectrostaticError::Meshing(
                "snap_tolerance must be >= 0".to_owned(),
            ));
        }
        if !self.segment_tolerance.is_finite() || self.segment_tolerance < 0.0 {
            return Err(ElectrostaticError::Meshing(
                "segment_tolerance must be >= 0".to_owned(),
            ));
        }
        if self.subcell_samples == 0 {
            return Err(ElectrostaticError::Meshing(
                "subcell_samples must be >= 1".to_owned(),
            ));
        }
        for axis in Axis2d::ALL {
            let (neg, pos) = self.padding.axis(axis);
            if !neg.is_finite() || neg < 0.0 || !pos.is_finite() || pos < 0.0 {
                return Err(ElectrostaticError::Meshing(format!(
                    "padding on {} must be >= 0",
                    axis.label()
                )));
            }
        }
        for (idx, r) in self.refinements.iter().enumerate() {
            let bad = match r.limit {
                Limit2d::MaxStep(s) => !positive(s),
                Limit2d::MinCells(n) => n == 0,
            };
            let missing = matches!(r.region, Region2d::Shape(id) if scene.op(id).is_none());
            if bad || missing {
                return Err(ElectrostaticError::Meshing(format!(
                    "refinement #{idx} is invalid: {r:?}"
                )));
            }
        }
        Ok(())
    }

    fn region_range(scene: &ContinuousScene2d, region: Region2d, axis: Axis2d) -> (f64, f64) {
        match region {
            Region2d::Box(b) => b.axis_range(axis),
            Region2d::Shape(id) => scene
                .op(id)
                .expect("validated")
                .shape()
                .aabb()
                .axis_range(axis),
        }
    }

    fn generate_grid(&self, scene: &ContinuousScene2d) -> Result<Grid2d, ElectrostaticError> {
        let bounds = scene.bounds()?;
        let mut domain_min = [
            bounds.min[0] - self.padding.neg_x,
            bounds.min[1] - self.padding.neg_y,
        ];
        let domain_max = [
            bounds.max[0] + self.padding.pos_x,
            bounds.max[1] + self.padding.pos_y,
        ];
        // In cylindrical axisymmetric mode, clamp r_min >= 0 so the symmetry axis is preserved.
        if scene.coord_system() == CoordSystem2d::Cylindrical {
            domain_min[0] = domain_min[0].max(0.0);
        }
        let domain = Aabb2d::new(domain_min, domain_max);
        let corners = self.sharp_corners(scene, domain);

        let dx = self.generate_axis(scene, domain, &corners, Axis2d::X)?;
        let dy = self.generate_axis(scene, domain, &corners, Axis2d::Y)?;
        Grid2d::graded_at(domain.min, dx, dy)
    }

    /// The outer corners of conductors that [`Self::corner_cell`] refines, and none without it.
    ///
    /// Leaves out corners on the edge of the domain, where a plane is cut off, and those that other
    /// metal buries or makes flush.
    fn sharp_corners(&self, scene: &ContinuousScene2d, domain: Aabb2d) -> Vec<[f64; 2]> {
        const DIRECTIONS: usize = 32;
        let Some(corner_cell) = self.corner_cell else {
            return Vec::new();
        };
        let tol = self.snap_tolerance;
        let inside = |p: &[f64; 2]| {
            (0..2).all(|a| p[a] > domain.min[a] + tol && p[a] < domain.max[a] - tol)
        };
        let is_sharp = |p: &[f64; 2]| {
            let metal = (0..DIRECTIONS)
                .filter(|&k| {
                    let (sin, cos) = (TAU * k as f64 / DIRECTIONS as f64).sin_cos();
                    let q = [p[0] + 0.5 * corner_cell * cos, p[1] + 0.5 * corner_cell * sin];
                    scene.eval_conductor(q, tol, self.segment_tolerance).is_some()
                })
                .count();
            // A flat surface has metal in half of the directions
            (1..DIRECTIONS / 2 - 1).contains(&metal)
        };
        let mut corners = Vec::new();
        for (_, op) in scene.shapes() {
            if !matches!(op, CsgOp2d::AddDielectric { .. }) {
                op.shape().collect_corners(&mut corners);
            }
        }
        corners.retain(|p| inside(p) && is_sharp(p));
        corners
    }

    fn generate_axis(
        &self,
        scene: &ContinuousScene2d,
        domain: Aabb2d,
        corners: &[[f64; 2]],
        axis: Axis2d,
    ) -> Result<Vec<f64>, ElectrostaticError> {
        let tol = self.snap_tolerance;
        let (lo, hi) = domain.axis_range(axis);
        if hi - lo <= tol {
            return Err(ElectrostaticError::Meshing(format!(
                "{}: padded domain [{lo}, {hi}] has no extent; add padding",
                axis.label()
            )));
        }

        let mut raw = vec![lo, hi];
        for (_, op) in scene.shapes() {
            op.shape().collect_anchors(axis, &mut raw);
        }
        for r in &self.refinements {
            if r.axis == axis
                && let Region2d::Box(b) = r.region
            {
                let (a, b) = b.axis_range(axis);
                raw.push(a);
                raw.push(b);
            }
        }

        raw.retain(|&x| x.is_finite() && x >= lo - tol && x <= hi + tol);
        raw.sort_by(f64::total_cmp);

        let mut coords = vec![lo];
        for x in raw {
            let last = *coords.last().expect("non-empty");
            if x <= lo + tol || x >= hi - tol {
                continue;
            }
            if x - last > tol {
                coords.push(x);
            }
        }
        coords.push(hi);

        let near = |a: f64, b: f64| (a - b).abs() <= tol;
        let mut specs = Vec::with_capacity(coords.len() - 1);
        for w in coords.windows(2) {
            let (a, b) = (w[0], w[1]);
            let mid = 0.5 * (a + b);
            let mut max_step = self.max_cell;
            let mut min_cells = 1usize;

            for r in self.refinements.iter().filter(|r| r.axis == axis) {
                let (r_lo, r_hi) = Self::region_range(scene, r.region, axis);
                let span = r_hi - r_lo;
                if span <= tol || mid < r_lo - tol || mid > r_hi + tol {
                    continue;
                }
                match r.limit {
                    Limit2d::MaxStep(s) => max_step = max_step.min(s),
                    Limit2d::MinCells(n) => {
                        max_step = max_step.min(span / n as f64);
                        if near(a, r_lo) && near(b, r_hi) {
                            min_cells = min_cells.max(n);
                        }
                    }
                }
            }

            specs.push(grade::IntervalSpec {
                length: b - a,
                max_step: max_step.max(self.min_cell),
                min_cells,
            });
        }

        let corner_cell = self.corner_cell.unwrap_or(f64::INFINITY).max(self.min_cell);
        let line_steps: Vec<f64> = coords
            .iter()
            .map(|&x| {
                let at_corner = corners.iter().any(|c| near(c[axis.index()], x));
                if at_corner { corner_cell } else { f64::INFINITY }
            })
            .collect();

        let (widths, _counts) =
            grade::generate_graded_1d(&specs, &line_steps, self.max_ratio, axis.label())?;
        Ok(widths)
    }

    fn rasterise(
        &self,
        scene: &ContinuousScene2d,
        grid: Grid2d,
    ) -> Result<(DiscreteScene2d, MeshReport2d), ElectrostaticError> {
        let nx = grid.nx();
        let ny = grid.ny();
        let mx = grid.mx();
        let my = grid.my();
        let samples = self.subcell_samples;

        // 1. Rasterise per-cell relative permittivity and dominant material with AABB culling
        //    and fast-path uniform-rect classification before falling back to subcell supersampling.
        let mut eps_r = vec![1.0; grid.num_cells()];
        let has_loss = scene.materials().iter().any(|m| m.loss_tangent > 0.0);
        let mut eps_loss = vec![0.0; if has_loss { grid.num_cells() } else { 0 }];
        let mut cell_material = vec![MaterialId::AIR; grid.num_cells()];
        let mut mat_counts = vec![0usize; scene.materials().len().max(1)];
        let mat_eps: Vec<f64> = scene.materials().iter().map(|m| m.epsilon_r).collect();
        let mat_loss: Vec<f64> = scene.materials().iter().map(|m| m.epsilon_r * m.loss_tangent).collect();
        let diel_ops: Vec<(Aabb2d, &CsgOp2d)> = scene
            .ops()
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    CsgOp2d::AddDielectric { .. }
                        | CsgOp2d::Remove {
                            target: None | Some(crate::RemoveTarget::Dielectric(_)),
                            ..
                        }
                )
            })
            .map(|op| (op.shape().aabb(), op))
            .collect();
        let mut row_diel_ops: Vec<(Aabb2d, &CsgOp2d)> = Vec::with_capacity(diel_ops.len());
        let mut cell_diel_ops: Vec<&CsgOp2d> = Vec::with_capacity(diel_ops.len());

        for j in 0..ny {
            let y0 = grid.node_y(j);
            let dy = grid.dy()[j];
            let y1 = y0 + dy;
            row_diel_ops.clear();
            for &(aabb, op) in &diel_ops {
                if aabb.max[1] >= y0 && aabb.min[1] <= y1 {
                    row_diel_ops.push((aabb, op));
                }
            }
            if row_diel_ops.is_empty() {
                continue;
            }
            for i in 0..nx {
                let x0 = grid.node_x(i);
                let dx = grid.dx()[i];
                let x1 = x0 + dx;
                cell_diel_ops.clear();
                for &(aabb, op) in &row_diel_ops {
                    if aabb.max[0] >= x0 && aabb.min[0] <= x1 {
                        cell_diel_ops.push(op);
                    }
                }
                if cell_diel_ops.is_empty() {
                    continue;
                }
                let cell_idx = grid.cell_index(i, j);
                // Fast path: if the topmost overlapping op is a rectangle completely covering
                // this cell, every subcell sample has the exact same material.
                if let Some(CsgOp2d::AddDielectric {
                    shape: crate::Shape2d::Rect { min, max },
                    material,
                }) = cell_diel_ops.last().copied()
                    && min[0] <= x0
                    && x1 <= max[0]
                    && min[1] <= y0
                    && y1 <= max[1]
                {
                    eps_r[cell_idx] = mat_eps[material.index()];
                    if has_loss {
                        eps_loss[cell_idx] = mat_loss[material.index()];
                    }
                    cell_material[cell_idx] = *material;
                    continue;
                }

                let mut sum_eps = 0.0;
                mat_counts.fill(0);
                for sy in 0..samples {
                    let y = y0 + dy * (sy as f64 + 0.5) / samples as f64;
                    for sx in 0..samples {
                        let x = x0 + dx * (sx as f64 + 0.5) / samples as f64;
                        let mut current = MaterialId::AIR;
                        for &op in &cell_diel_ops {
                            match op {
                                CsgOp2d::AddDielectric { shape, material } => {
                                    if shape.contains_area([x, y], 0.0) {
                                        current = *material;
                                    }
                                }
                                CsgOp2d::Remove { shape, target } => {
                                    let applies = match target {
                                        None => true,
                                        Some(crate::RemoveTarget::Dielectric(mat)) => {
                                            *mat == current
                                        }
                                        Some(crate::RemoveTarget::Net(_)) => false,
                                    };
                                    if applies && shape.contains_area([x, y], 0.0) {
                                        current = MaterialId::AIR;
                                    }
                                }
                                CsgOp2d::AddConductor { .. } => {}
                            }
                        }
                        sum_eps += mat_eps[current.index()];
                        mat_counts[current.index()] += 1;
                    }
                }
                eps_r[cell_idx] = sum_eps / (samples * samples) as f64;
                if has_loss {
                    let sum: f64 = mat_counts.iter().zip(&mat_loss).map(|(&count, loss)| count as f64 * loss).sum();
                    eps_loss[cell_idx] = sum / (samples * samples) as f64;
                }
                // Pick the most frequent material in this cell (ties break toward later non-air).
                let mut best_id = MaterialId::AIR;
                let mut best_count = 0usize;
                for (m_idx, &count) in mat_counts.iter().enumerate() {
                    if count > 0 && count >= best_count {
                        best_count = count;
                        best_id = MaterialId(m_idx as u16);
                    }
                }
                cell_material[cell_idx] = best_id;
            }
        }

        // 2. Rasterise per-node conductor net membership with per-row AABB culling
        let mut node_net: Vec<Option<NetId>> = vec![None; grid.num_nodes()];
        let mut net_nodes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); scene.nets().len()];
        let node_tol = self.snap_tolerance;
        let seg_tol = self.segment_tolerance;
        let cond_pad = node_tol.max(seg_tol);
        let cond_ops: Vec<(Aabb2d, &CsgOp2d)> = scene
            .ops()
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    CsgOp2d::AddConductor { .. }
                        | CsgOp2d::Remove {
                            target: None | Some(crate::RemoveTarget::Net(_)),
                            ..
                        }
                )
            })
            .map(|op| {
                let b = op.shape().aabb();
                let expanded = Aabb2d::new(
                    [b.min[0] - cond_pad, b.min[1] - cond_pad],
                    [b.max[0] + cond_pad, b.max[1] + cond_pad],
                );
                (expanded, op)
            })
            .collect();
        let mut row_cond_ops: Vec<(Aabb2d, &CsgOp2d)> = Vec::with_capacity(cond_ops.len());

        for j in 0..my {
            let y = grid.node_y(j);
            row_cond_ops.clear();
            for &(aabb, op) in &cond_ops {
                if y >= aabb.min[1] && y <= aabb.max[1] {
                    row_cond_ops.push((aabb, op));
                }
            }
            if row_cond_ops.is_empty() {
                continue;
            }
            for i in 0..mx {
                let x = grid.node_x(i);
                let mut current: Option<NetId> = None;
                for &(aabb, op) in &row_cond_ops {
                    if x < aabb.min[0] || x > aabb.max[0] {
                        continue;
                    }
                    match op {
                        CsgOp2d::AddConductor { shape, net } => {
                            let hit = if shape.is_segment() {
                                shape.contains_segment([x, y], seg_tol)
                            } else {
                                shape.contains_area([x, y], node_tol)
                            };
                            if hit {
                                current = Some(*net);
                            }
                        }
                        CsgOp2d::Remove { shape, target } => {
                            let applies = match target {
                                None => current.is_some(),
                                Some(crate::RemoveTarget::Net(net)) => current == Some(*net),
                                Some(crate::RemoveTarget::Dielectric(_)) => false,
                            };
                            if applies {
                                let hit = if shape.is_segment() {
                                    shape.contains_segment([x, y], seg_tol)
                                } else {
                                    shape.sdf([x, y]) < -node_tol
                                };
                                if hit {
                                    current = None;
                                }
                            }
                        }
                        CsgOp2d::AddDielectric { .. } => {}
                    }
                }
                if let Some(net) = current {
                    node_net[grid.node_index(i, j)] = Some(net);
                    net_nodes[net.index()].push((i, j));
                }
            }
        }

        // 3. Find where conductor surfaces cross the edges between metal and free nodes
        let mut open_x = vec![1.0; grid.num_nodes()];
        let mut open_y = vec![1.0; grid.num_nodes()];
        for j in 0..my {
            for i in 0..mx {
                let a = grid.node_index(i, j);
                let open = |ni: usize, nj: usize| {
                    let pa = [grid.node_x(i), grid.node_y(j)];
                    let pb = [grid.node_x(ni), grid.node_y(nj)];
                    match (node_net[a], node_net[grid.node_index(ni, nj)]) {
                        (Some(_), None) => self.open_fraction(scene, pa, pb),
                        (None, Some(_)) => self.open_fraction(scene, pb, pa),
                        _ => 1.0,
                    }
                };
                if i < nx {
                    open_x[a] = open(i + 1, j);
                }
                if j < ny {
                    open_y[a] = open(i, j + 1);
                }
            }
        }

        // 4. Enforce Neumann on r = 0 symmetry axis in cylindrical mode
        let mut outer_boundaries = self.outer_boundaries;
        let mut warnings = Vec::new();
        if scene.coord_system() == CoordSystem2d::Cylindrical
            && grid.node_x(0).abs() <= self.snap_tolerance
            && outer_boundaries.neg_x != OuterBoundary::Neumann
        {
            warnings.push(
                "cylindrical mode overrides -r outer boundary at r = 0 to Neumann".to_owned(),
            );
            outer_boundaries.neg_x = OuterBoundary::Neumann;
        }

        // 5. Build MeshReport2d
        let min_dx = grid.dx().iter().copied().fold(f64::INFINITY, f64::min);
        let max_dx = grid.dx().iter().copied().fold(0.0_f64, f64::max);
        let min_dy = grid.dy().iter().copied().fold(f64::INFINITY, f64::min);
        let max_dy = grid.dy().iter().copied().fold(0.0_f64, f64::max);
        let max_aspect_ratio = (max_dx / min_dy).max(max_dy / min_dx);

        let mut net_node_counts = Vec::with_capacity(scene.nets().len());
        for (idx, name) in scene.nets().iter().enumerate() {
            let id = NetId(idx as u32);
            let count = net_nodes[idx].len();
            // A line without ground has the net, but no copper on it
            let has_shapes = scene
                .ops()
                .iter()
                .any(|op| matches!(op, CsgOp2d::AddConductor { net, .. } if *net == id));
            if count == 0 && has_shapes {
                warnings.push(format!("net #{idx} \"{name}\" has 0 rasterised nodes"));
            }
            net_node_counts.push((id, name.clone(), count));
        }
        if grid.num_nodes() > 100_000 {
            warnings.push(format!(
                "grid has {} nodes (> 100,000); the solve may be slow",
                grid.num_nodes()
            ));
        }

        let report = MeshReport2d {
            nx,
            ny,
            num_cells: grid.num_cells(),
            num_nodes: grid.num_nodes(),
            min_dx,
            max_dx,
            min_dy,
            max_dy,
            max_aspect_ratio,
            net_node_counts,
            warnings,
        };

        let discrete = DiscreteScene2d {
            grid,
            coord_system: scene.coord_system(),
            outer_boundaries,
            eps_r,
            eps_loss,
            cell_material,
            net_names: scene.nets().to_vec(),
            node_net,
            net_nodes,
            open_x,
            open_y,
            slants: discrete::Slant::all_in(scene),
        };

        Ok((discrete, report))
    }

    /// The fraction of the edge from a `metal` node to a `free` one that is outside metal.
    fn open_fraction(&self, scene: &ContinuousScene2d, metal: [f64; 2], free: [f64; 2]) -> f64 {
        /// Nearer than this, the surface is as good as on the node. Keeps the weights finite.
        const SMALLEST: f64 = 1e-4;
        // Much tighter than the tolerances for nodes, which would make every conductor bigger
        let tol = 1e-3 * self.snap_tolerance;

        let (mut inside, mut outside) = (0.0_f64, 1.0_f64);
        for _ in 0..40 {
            let t = 0.5 * (inside + outside);
            let p = [
                metal[0] + t * (free[0] - metal[0]),
                metal[1] + t * (free[1] - metal[1]),
            ];
            if scene.eval_conductor(p, tol, tol).is_some() {
                inside = t;
            } else {
                outside = t;
            }
        }
        // A surface on the node, to within rounding, leaves the whole edge open
        if inside < 1e-6 { 1.0 } else { (1.0 - inside).max(SMALLEST) }
    }
}
