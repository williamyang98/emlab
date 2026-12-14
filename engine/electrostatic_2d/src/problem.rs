use std::ops::RangeInclusive;

use crate::{ElectrostaticError, Grid2d};

/// Boundary condition applied to unforced nodes on the outer perimeter of the domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OuterBoundary {
    /// Homogeneous Neumann ($\partial V / \partial n = 0$, zero normal flux across the domain wall).
    ///
    /// Default choice for open-air padded domains (stretched outer cells) and symmetry planes.
    Neumann,
    /// Grounded or fixed Dirichlet potential $V = v_{\text{wall}}$ on all unforced perimeter nodes.
    ///
    /// Models a metallic shielding enclosure.
    Dirichlet(f64),
    /// Ghost-grounded boundary ($V = 0$ one cell outside the domain), matching the implicit
    /// boundary behaviour of the 3D draft shaders (`electrostatic_3d`).
    GhostZero,
}

/// Complete specification of a 2D inhomogeneous electrostatic boundary-value problem.
#[derive(Clone, Debug)]
pub struct Problem2d {
    grid: Grid2d,
    /// Per-cell relative permittivity $\varepsilon_r$ in row-major cell order (`nx * ny`).
    eps_r: Vec<f64>,
    /// Per-node forcing potential (`Some(v_in)` for Dirichlet conductor nodes, `None` for free nodes).
    forcing: Vec<Option<f64>>,
    outer_boundary: OuterBoundary,
}

impl Problem2d {
    /// Creates a new free-space ($\varepsilon_r = 1$) problem on `grid` with no forcing nodes
    /// and [`OuterBoundary::Neumann`] on the outer perimeter.
    pub fn new(grid: Grid2d) -> Self {
        let num_cells = grid.num_cells();
        let num_nodes = grid.num_nodes();
        Self {
            grid,
            eps_r: vec![1.0; num_cells],
            forcing: vec![None; num_nodes],
            outer_boundary: OuterBoundary::Neumann,
        }
    }

    #[inline]
    pub fn grid(&self) -> &Grid2d {
        &self.grid
    }

    #[inline]
    pub fn outer_boundary(&self) -> OuterBoundary {
        self.outer_boundary
    }

    /// Sets the outer-perimeter boundary condition for unforced boundary nodes.
    pub fn set_outer_boundary(&mut self, boundary: OuterBoundary) -> &mut Self {
        self.outer_boundary = boundary;
        self
    }

    /// Returns the relative permittivity $\varepsilon_r$ of cell `(i, j)`.
    #[inline]
    pub fn cell_eps_r(&self, i: usize, j: usize) -> f64 {
        self.eps_r[self.grid.cell_index(i, j)]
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

    /// Effective forcing potential at node `(i, j)`, taking [`OuterBoundary::Dirichlet`] into account.
    #[inline]
    pub(crate) fn effective_forcing(&self, i: usize, j: usize) -> Option<f64> {
        if let Some(v) = self.forcing_at(i, j) {
            return Some(v);
        }
        if let OuterBoundary::Dirichlet(v_wall) = self.outer_boundary
            && self.grid.is_perimeter_node(i, j)
        {
            return Some(v_wall);
        }
        None
    }

    /// Validates all permittivities, forcing values, and solvability constraints.
    pub fn validate(&self) -> Result<(), ElectrostaticError> {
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

        if let OuterBoundary::Dirichlet(v) = self.outer_boundary
            && !v.is_finite()
        {
            return Err(ElectrostaticError::InvalidForcingPotential {
                i: 0,
                j: 0,
                value: v,
            });
        }

        let mut has_dirichlet = matches!(
            self.outer_boundary,
            OuterBoundary::Dirichlet(_) | OuterBoundary::GhostZero
        );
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

    /// Dimensionless integrated flux weight $w_x / \varepsilon_0$ along the horizontal edge
    /// connecting node `(i, j)` to node `(i + 1, j)` (`0 <= i < N_x`, `0 <= j <= N_y`).
    ///
    /// Implements @equation(6.1.5) and @equation(6.2.2) divided by $\varepsilon_0$, clipped to
    /// the interior half-cell when `j == 0` or `j == N_y`.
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
        eps_dy / dx_edge
    }

    /// Dimensionless integrated flux weight $w_y / \varepsilon_0$ along the vertical edge
    /// connecting node `(i, j)` to node `(i, j + 1)` (`0 <= i <= N_x`, `0 <= j < N_y`).
    ///
    /// Implements @equation(6.1.6) and @equation(6.2.3) divided by $\varepsilon_0$, clipped to
    /// the interior half-cell when `i == 0` or `i == N_x`.
    #[inline]
    pub(crate) fn flux_weight_y(&self, i: usize, j: usize) -> f64 {
        let dy_edge = self.grid.dy()[j];
        let dx = self.grid.dx();
        let nx = self.grid.nx();

        let mut eps_dx = 0.0;
        if i < nx {
            eps_dx += 0.5 * dx[i] * self.cell_eps_r(i, j);
        }
        if i > 0 {
            eps_dx += 0.5 * dx[i - 1] * self.cell_eps_r(i - 1, j);
        }
        eps_dx / dy_edge
    }
}
