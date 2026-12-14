use crate::{EPSILON_0, Grid2d, OuterBoundary, Problem2d};

/// Solved 2D electrostatic scalar potential field and derived field/charge queries.
#[derive(Clone, Debug)]
pub struct Solution2d {
    problem: Problem2d,
    voltage: Vec<f64>,
}

impl Solution2d {
    pub(crate) fn new(problem: Problem2d, voltage: Vec<f64>) -> Self {
        Self { problem, voltage }
    }

    #[inline]
    pub fn problem(&self) -> &Problem2d {
        &self.problem
    }

    #[inline]
    pub fn grid(&self) -> &Grid2d {
        self.problem.grid()
    }

    /// Solved voltage vector in row-major node order (`m = i + j * (N_x + 1)`).
    #[inline]
    pub fn voltages(&self) -> &[f64] {
        &self.voltage
    }

    /// Voltage $V^{i,j}$ at node `(i, j)` in volts.
    #[inline]
    pub fn voltage(&self, i: usize, j: usize) -> f64 {
        self.voltage[self.grid().node_index(i, j)]
    }

    /// Edge electric field $E_x^{i+\frac{1}{2}, j} = -(V^{i+1,j} - V^{i,j}) / \Delta x^{i+\frac{1}{2}}$
    /// in V/m (`0 <= i < N_x`, `0 <= j <= N_y`).
    ///
    /// Implements @equation(6.1.1).
    #[inline]
    pub fn ex(&self, i: usize, j: usize) -> f64 {
        -(self.voltage(i + 1, j) - self.voltage(i, j)) / self.grid().dx()[i]
    }

    /// Edge electric field $E_y^{i, j+\frac{1}{2}} = -(V^{i,j+1} - V^{i,j}) / \Delta y^{j+\frac{1}{2}}$
    /// in V/m (`0 <= i <= N_x`, `0 <= j < N_y`).
    ///
    /// Implements @equation(6.1.2).
    #[inline]
    pub fn ey(&self, i: usize, j: usize) -> f64 {
        -(self.voltage(i, j + 1) - self.voltage(i, j)) / self.grid().dy()[j]
    }

    /// Free charge per unit length $Q'_{i,j} = \oint_{\partial \Omega_{i,j}} \vec{D}\cdot\vec{n}\,dl$
    /// (in $\mathrm{C/m}$) enclosed by the dual cell around node `(i, j)`.
    ///
    /// From @equation(6.1.7), $Q'_{i,j} = \sum_{\text{nbr}} w_{m,n}(V_m - V_n)$.
    /// At charge-free interior nodes this is ~0; summed over all nodes of a conductor it yields
    /// the total charge per unit length on that conductor (for capacitance $C' = Q' / \Delta V$).
    pub fn node_charge_per_meter(&self, i: usize, j: usize) -> f64 {
        let grid = self.grid();
        let nx = grid.nx();
        let ny = grid.ny();
        let v_center = self.voltage(i, j);
        let mut flux_over_eps0 = 0.0;

        if i < nx {
            flux_over_eps0 += self.problem.flux_weight_x(i, j) * (v_center - self.voltage(i + 1, j));
        } else if self.problem.outer_boundary() == OuterBoundary::GhostZero {
            flux_over_eps0 += self.problem.flux_weight_x(nx - 1, j) * v_center;
        }
        if i > 0 {
            flux_over_eps0 += self.problem.flux_weight_x(i - 1, j) * (v_center - self.voltage(i - 1, j));
        } else if self.problem.outer_boundary() == OuterBoundary::GhostZero {
            flux_over_eps0 += self.problem.flux_weight_x(0, j) * v_center;
        }
        if j < ny {
            flux_over_eps0 += self.problem.flux_weight_y(i, j) * (v_center - self.voltage(i, j + 1));
        } else if self.problem.outer_boundary() == OuterBoundary::GhostZero {
            flux_over_eps0 += self.problem.flux_weight_y(i, ny - 1) * v_center;
        }
        if j > 0 {
            flux_over_eps0 += self.problem.flux_weight_y(i, j - 1) * (v_center - self.voltage(i, j - 1));
        } else if self.problem.outer_boundary() == OuterBoundary::GhostZero {
            flux_over_eps0 += self.problem.flux_weight_y(i, 0) * v_center;
        }

        EPSILON_0 * flux_over_eps0
    }

    /// Total free charge per unit length ($\mathrm{C/m}$) summed over an iterator of `(i, j)` nodes.
    pub fn conductor_charge_per_meter(&self, nodes: impl IntoIterator<Item = (usize, usize)>) -> f64 {
        nodes
            .into_iter()
            .map(|(i, j)| self.node_charge_per_meter(i, j))
            .sum()
    }

    /// Infinity-norm residual $\|A\mathbf{v} - \mathbf{b}\|_\infty$ across all nodes (dimensionless
    /// flux units on free nodes, volts on Dirichlet nodes).
    pub fn max_residual(&self) -> f64 {
        let grid = self.grid();
        let nx = grid.nx();
        let ny = grid.ny();
        let mut max_res = 0.0_f64;

        for j in 0..grid.my() {
            for i in 0..grid.mx() {
                let res = if let Some(v_in) = self.problem.effective_forcing(i, j) {
                    (self.voltage(i, j) - v_in).abs()
                } else {
                    (self.node_charge_per_meter(i, j) / EPSILON_0).abs()
                };
                max_res = max_res.max(res);
            }
        }
        let _ = (nx, ny);
        max_res
    }
}
