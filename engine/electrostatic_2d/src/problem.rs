use std::f64::consts::PI;
use std::ops::RangeInclusive;

use serde::{Deserialize, Serialize};

use crate::{CoordSystem2d, EdgeSpec, ElectrostaticError, Grid2d};

/// Boundary condition applied to unforced nodes on an outer edge of the domain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum OuterBoundary {
    /// Homogeneous Neumann ($\partial V / \partial n = 0$, zero normal flux across the wall).
    ///
    /// Default choice for open-air padded domains, symmetry planes, and the $r = 0$ axis.
    Neumann,
    /// Grounded or fixed Dirichlet potential $V = v_{\text{wall}}$ on unforced nodes along the edge.
    ///
    /// Models a metallic shielding enclosure.
    Dirichlet(f64),
    /// Ghost-grounded boundary ($V = 0$ one cell outside the domain), matching the implicit
    /// boundary behaviour of the 3D draft shaders (`electrostatic_3d`).
    GhostZero,
}

/// Complete specification of a 2D inhomogeneous electrostatic boundary-value problem.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Problem2d {
    grid: Grid2d,
    coord_system: CoordSystem2d,
    /// Per-cell relative permittivity $\varepsilon_r$ in row-major cell order (`nx * ny`).
    eps_r: Vec<f64>,
    /// Per-node forcing potential (`Some(v_in)` for Dirichlet conductor nodes, `None` for free nodes).
    forcing: Vec<Option<f64>>,
    outer_boundary: EdgeSpec<OuterBoundary>,
}

impl Problem2d {
    /// Creates a new Cartesian free-space ($\varepsilon_r = 1$) problem on `grid` with no forcing
    /// nodes and [`OuterBoundary::Neumann`] on all four outer edges.
    pub fn new(grid: Grid2d) -> Self {
        Self::with_coord_system(grid, CoordSystem2d::Cartesian)
    }

    /// Creates a new free-space problem on `grid` with the specified [`CoordSystem2d`].
    pub fn with_coord_system(grid: Grid2d, coord_system: CoordSystem2d) -> Self {
        let num_cells = grid.num_cells();
        let num_nodes = grid.num_nodes();
        Self {
            grid,
            coord_system,
            eps_r: vec![1.0; num_cells],
            forcing: vec![None; num_nodes],
            outer_boundary: EdgeSpec::uniform(OuterBoundary::Neumann),
        }
    }

    #[inline]
    pub fn grid(&self) -> &Grid2d {
        &self.grid
    }

    #[inline]
    pub fn coord_system(&self) -> CoordSystem2d {
        self.coord_system
    }

    pub fn set_coord_system(&mut self, coord_system: CoordSystem2d) -> &mut Self {
        self.coord_system = coord_system;
        self
    }

    #[inline]
    pub fn outer_boundaries(&self) -> EdgeSpec<OuterBoundary> {
        self.outer_boundary
    }

    /// Sets the same outer-perimeter boundary condition on all four edges.
    pub fn set_outer_boundary(&mut self, boundary: OuterBoundary) -> &mut Self {
        self.outer_boundary = EdgeSpec::uniform(boundary);
        self
    }

    /// Sets per-edge outer-perimeter boundary conditions (`-x`, `+x`, `-y`, `+y`).
    pub fn set_outer_boundaries(&mut self, boundaries: EdgeSpec<OuterBoundary>) -> &mut Self {
        self.outer_boundary = boundaries;
        self
    }

    /// Returns the relative permittivity $\varepsilon_r$ of cell `(i, j)`.
    #[inline]
    pub fn cell_eps_r(&self, i: usize, j: usize) -> f64 {
        self.eps_r[self.grid.cell_index(i, j)]
    }

    /// Raw per-cell relative permittivity slice in row-major cell order.
    #[inline]
    pub fn eps_r_slice(&self) -> &[f64] {
        &self.eps_r
    }

    /// Sets the relative permittivity $\varepsilon_r$ of cell `(i, j)`.
    pub fn set_cell_eps_r(&mut self, i: usize, j: usize, eps_r: f64) -> &mut Self {
        let idx = self.grid.cell_index(i, j);
        self.eps_r[idx] = eps_r;
        self
    }

    /// Fills an inclusive cell rectangle `i_range x j_range` with relative permittivity `eps_r`.
    pub fn fill_cells_eps_r(
        &mut self,
        i_range: RangeInclusive<usize>,
        j_range: RangeInclusive<usize>,
        eps_r: f64,
    ) -> &mut Self {
        for j in j_range {
            for i in i_range.clone() {
                self.set_cell_eps_r(i, j, eps_r);
            }
        }
        self
    }

    /// Returns a copy of this problem with every cell set to vacuum ($\varepsilon_r = 1$).
    ///
    /// Useful for quasi-TEM inductance extraction $L = \mu_0 \varepsilon_0 C_0^{-1}$.
    pub fn with_vacuum_dielectric(&self) -> Self {
        let mut copy = self.clone();
        copy.eps_r.fill(1.0);
        copy
    }

    /// Returns the explicit forcing potential at node `(i, j)`, if any.
    #[inline]
    pub fn forcing_at(&self, i: usize, j: usize) -> Option<f64> {
        self.forcing[self.grid.node_index(i, j)]
    }

    /// Raw forcing slice in row-major node order (`(nx + 1) * (ny + 1)`).
    #[inline]
    pub fn forcing(&self) -> &[Option<f64>] {
        &self.forcing
    }

    /// Forces node `(i, j)` to a fixed Dirichlet potential `voltage` (volts).
    pub fn set_forcing(&mut self, i: usize, j: usize, voltage: f64) -> &mut Self {
        let idx = self.grid.node_index(i, j);
        self.forcing[idx] = Some(voltage);
        self
    }

    /// Clears any explicit forcing potential at node `(i, j)`.
    pub fn clear_forcing(&mut self, i: usize, j: usize) -> &mut Self {
        let idx = self.grid.node_index(i, j);
        self.forcing[idx] = None;
        self
    }

    /// Forces an inclusive rectangle of nodes `i_range x j_range` to `voltage` (volts).
    pub fn set_forcing_rect(
        &mut self,
        i_range: RangeInclusive<usize>,
        j_range: RangeInclusive<usize>,
        voltage: f64,
    ) -> &mut Self {
        for j in j_range {
            for i in i_range.clone() {
                self.set_forcing(i, j, voltage);
            }
        }
        self
    }

    /// Effective forcing potential at node `(i, j)`, taking any [`OuterBoundary::Dirichlet`] edges
    /// into account. Explicit `forcing` takes precedence over outer-wall Dirichlet.
    #[inline]
    pub(crate) fn effective_forcing(&self, i: usize, j: usize) -> Option<f64> {
        if let Some(v) = self.forcing_at(i, j) {
            return Some(v);
        }
        let nx = self.grid.nx();
        let ny = self.grid.ny();
        if i == 0
            && let OuterBoundary::Dirichlet(v) = self.outer_boundary.neg_x
        {
            return Some(v);
        }
        if i == nx
            && let OuterBoundary::Dirichlet(v) = self.outer_boundary.pos_x
        {
            return Some(v);
        }
        if j == 0
            && let OuterBoundary::Dirichlet(v) = self.outer_boundary.neg_y
        {
            return Some(v);
        }
        if j == ny
            && let OuterBoundary::Dirichlet(v) = self.outer_boundary.pos_y
        {
            return Some(v);
        }
        None
    }

    /// Validates coordinate constraints, permittivities, forcing values, and solvability.
    pub fn validate(&self) -> Result<(), ElectrostaticError> {
        if self.coord_system == CoordSystem2d::Cylindrical && self.grid.node_x(0) < 0.0 {
            return Err(ElectrostaticError::NegativeCylindricalRadius {
                r_min: self.grid.node_x(0),
            });
        }

        let nx = self.grid.nx();
        let ny = self.grid.ny();
        for j in 0..ny {
            for i in 0..nx {
                let eps = self.cell_eps_r(i, j);
                if !eps.is_finite() || eps <= 0.0 {
                    return Err(ElectrostaticError::InvalidPermittivity { i, j, value: eps });
                }
            }
        }

        for edge in [
            self.outer_boundary.neg_x,
            self.outer_boundary.pos_x,
            self.outer_boundary.neg_y,
            self.outer_boundary.pos_y,
        ] {
            if let OuterBoundary::Dirichlet(v) = edge
                && !v.is_finite()
            {
                return Err(ElectrostaticError::InvalidForcingPotential {
                    i: 0,
                    j: 0,
                    value: v,
                });
            }
        }

        let mut has_dirichlet = [
            self.outer_boundary.neg_x,
            self.outer_boundary.pos_x,
            self.outer_boundary.neg_y,
            self.outer_boundary.pos_y,
        ]
        .into_iter()
        .any(|b| matches!(b, OuterBoundary::Dirichlet(_) | OuterBoundary::GhostZero));

        for j in 0..self.grid.my() {
            for i in 0..self.grid.mx() {
                if let Some(v) = self.forcing_at(i, j) {
                    if !v.is_finite() {
                        return Err(ElectrostaticError::InvalidForcingPotential { i, j, value: v });
                    }
                    has_dirichlet = true;
                }
            }
        }

        if !has_dirichlet {
            return Err(ElectrostaticError::NoForcingNodes);
        }
        Ok(())
    }

    /// Dimensionless integrated flux weight $w_x / \varepsilon_0$ (Cartesian) or
    /// $w_r / \varepsilon_0$ (Cylindrical) along the horizontal edge connecting `(i, j)` to
    /// `(i + 1, j)` (`0 <= i < N_x`, `0 <= j <= N_y`).
    ///
    /// Implements @equation(6.1.5) and @equation(6.2.2) (Cartesian) or @equation(6.2.8)
    /// (Cylindrical), divided by $\varepsilon_0$.
    #[inline]
    pub(crate) fn flux_weight_x(&self, i: usize, j: usize) -> f64 {
        let dx_edge = self.grid.dx()[i];
        let dy = self.grid.dy();
        let ny = self.grid.ny();

        let mut eps_dy = 0.0;
        if j < ny {
            eps_dy += 0.5 * dy[j] * self.cell_eps_r(i, j);
        }
        if j > 0 {
            eps_dy += 0.5 * dy[j - 1] * self.cell_eps_r(i, j - 1);
        }

        let base = eps_dy / dx_edge;
        match self.coord_system {
            CoordSystem2d::Cartesian => base,
            CoordSystem2d::Cylindrical => {
                // Circumference 2 * pi * r_{i+1/2} at radial face midpoint: @equation(6.2.8)
                let r_mid = 0.5 * (self.grid.node_x(i) + self.grid.node_x(i + 1));
                2.0 * PI * r_mid * base
            }
        }
    }

    /// Dimensionless integrated flux weight $w_y / \varepsilon_0$ (Cartesian) or
    /// $w_z / \varepsilon_0$ (Cylindrical) along the vertical edge connecting `(i, j)` to
    /// `(i, j + 1)` (`0 <= i <= N_x`, `0 <= j < N_y`).
    ///
    /// Implements @equation(6.1.6) and @equation(6.2.3) (Cartesian) or @equation(6.2.9)
    /// (Cylindrical), divided by $\varepsilon_0$.
    #[inline]
    pub(crate) fn flux_weight_y(&self, i: usize, j: usize) -> f64 {
        let dy_edge = self.grid.dy()[j];
        let dx = self.grid.dx();
        let nx = self.grid.nx();

        match self.coord_system {
            CoordSystem2d::Cartesian => {
                let mut eps_dx = 0.0;
                if i < nx {
                    eps_dx += 0.5 * dx[i] * self.cell_eps_r(i, j);
                }
                if i > 0 {
                    eps_dx += 0.5 * dx[i - 1] * self.cell_eps_r(i - 1, j);
                }
                eps_dx / dy_edge
            }
            CoordSystem2d::Cylindrical => {
                // Exact annular ring areas pi*(r_{i+1/2}^2 - r_i^2) and pi*(r_i^2 - r_{i-1/2}^2):
                // @equation(6.2.9)
                let r_i = self.grid.node_x(i);
                let mut eps_area = 0.0;
                if i < nx {
                    let r_hi = 0.5 * (r_i + self.grid.node_x(i + 1));
                    eps_area += PI * (r_hi * r_hi - r_i * r_i) * self.cell_eps_r(i, j);
                }
                if i > 0 {
                    let r_lo = 0.5 * (self.grid.node_x(i - 1) + r_i);
                    eps_area += PI * (r_i * r_i - r_lo * r_lo) * self.cell_eps_r(i - 1, j);
                }
                eps_area / dy_edge
            }
        }
    }
}
