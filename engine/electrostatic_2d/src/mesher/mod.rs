//! [`Mesher2d`]: turns a [`ContinuousScene2d`] in metres into a [`DiscreteScene2d`] on a
//! smoothly graded rectilinear grid, plus a [`MeshReport2d`].

mod discrete;
mod grade;
mod report;

pub use discrete::DiscreteScene2d;
pub use report::MeshReport2d;

use crate::{
    Axis2d, CoordSystem2d, EdgeSpec, ElectrostaticError, Grid2d, OuterBoundary,
    scene::{Aabb2d, ContinuousScene2d, MaterialId, NetId, ShapeId},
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

    /// Per-edge open-air padding.
    pub fn padding_edges(mut self, padding: EdgeSpec<f64>) -> Self {
        self.padding = padding;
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

    pub fn subcell_samples(mut self, n: usize) -> Self {
        self.subcell_samples = n;
        self
    }

    /// Generates a graded grid for `scene` and rasterises it into `(DiscreteScene2d, MeshReport2d)`.
    pub fn mesh(
        &self,
        scene: &ContinuousScene2d,
    ) -> Result<(DiscreteScene2d, MeshReport2d), ElectrostaticError> {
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

        let dx = self.generate_axis(scene, domain, Axis2d::X)?;
        let dy = self.generate_axis(scene, domain, Axis2d::Y)?;
        Grid2d::graded_at(domain.min, dx, dy)
    }

    fn generate_axis(
        &self,
        scene: &ContinuousScene2d,
        domain: Aabb2d,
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

        let (widths, _counts) = grade::generate_graded_1d(&specs, self.max_ratio, axis.label())?;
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

        // 1. Rasterise per-cell relative permittivity and dominant material with subcell supersampling
        let mut eps_r = vec![1.0; grid.num_cells()];
        let mut cell_material = vec![MaterialId::AIR; grid.num_cells()];
        let mut mat_counts = vec![0usize; scene.materials().len().max(1)];
        for j in 0..ny {
            let y0 = grid.node_y(j);
            let dy = grid.dy()[j];
            for i in 0..nx {
                let x0 = grid.node_x(i);
                let dx = grid.dx()[i];
                let mut sum_eps = 0.0;
                mat_counts.fill(0);
                for sy in 0..samples {
                    let y = y0 + dy * (sy as f64 + 0.5) / samples as f64;
                    for sx in 0..samples {
                        let x = x0 + dx * (sx as f64 + 0.5) / samples as f64;
                        let mat_id = scene.eval_dielectric([x, y]);
                        sum_eps += scene.material(mat_id).expect("valid material").epsilon_r;
                        mat_counts[mat_id.index()] += 1;
                    }
                }
                let cell_idx = grid.cell_index(i, j);
                eps_r[cell_idx] = sum_eps / (samples * samples) as f64;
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

        // 2. Rasterise per-node conductor net membership
        let mut node_net: Vec<Option<NetId>> = vec![None; grid.num_nodes()];
        let mut net_nodes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); scene.nets().len()];
        let node_tol = self.snap_tolerance;
        let seg_tol = self.segment_tolerance;

        for j in 0..my {
            let y = grid.node_y(j);
            for i in 0..mx {
                let x = grid.node_x(i);
                if let Some(net) = scene.eval_conductor([x, y], node_tol, seg_tol) {
                    node_net[grid.node_index(i, j)] = Some(net);
                    net_nodes[net.index()].push((i, j));
                }
            }
        }

        // 3. Enforce Neumann on r = 0 symmetry axis in cylindrical mode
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

        // 4. Build MeshReport2d
        let min_dx = grid.dx().iter().copied().fold(f64::INFINITY, f64::min);
        let max_dx = grid.dx().iter().copied().fold(0.0_f64, f64::max);
        let min_dy = grid.dy().iter().copied().fold(f64::INFINITY, f64::min);
        let max_dy = grid.dy().iter().copied().fold(0.0_f64, f64::max);
        let max_aspect_ratio = (max_dx / min_dy).max(max_dy / min_dx);

        let mut net_node_counts = Vec::with_capacity(scene.nets().len());
        for (idx, name) in scene.nets().iter().enumerate() {
            let id = NetId(idx as u32);
            let count = net_nodes[idx].len();
            if count == 0 {
                warnings.push(format!("net #{idx} \"{name}\" has 0 rasterised nodes"));
            }
            net_node_counts.push((id, name.clone(), count));
        }
        if grid.num_nodes() > 100_000 {
            warnings.push(format!(
                "grid has {} nodes (> 100,000); sparse LU solve may be slow",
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
            cell_material,
            net_names: scene.nets().to_vec(),
            node_net,
            net_nodes,
        };

        Ok((discrete, report))
    }
}
