use serde::{Deserialize, Serialize};

use crate::{DiscreteScene2d, EPSILON_0, Grid2d, OuterBoundary, Problem2d};

/// Solved 2D electrostatic scalar potential field and derived field/charge/energy queries.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
    /// Implements @equation(6.1.1). Where the edge runs into metal, this is the field between the
    /// free node and the surface.
    #[inline]
    pub fn ex(&self, i: usize, j: usize) -> f64 {
        let length = self.problem.open_fraction_x(i, j) * self.grid().dx()[i];
        -(self.voltage(i + 1, j) - self.voltage(i, j)) / length
    }

    /// Edge electric field $E_y^{i, j+\frac{1}{2}} = -(V^{i,j+1} - V^{i,j}) / \Delta y^{j+\frac{1}{2}}$
    /// in V/m (`0 <= i <= N_x`, `0 <= j < N_y`).
    ///
    /// Implements @equation(6.1.2). Where the edge runs into metal, this is the field between the
    /// free node and the surface.
    #[inline]
    pub fn ey(&self, i: usize, j: usize) -> f64 {
        let length = self.problem.open_fraction_y(i, j) * self.grid().dy()[j];
        -(self.voltage(i, j + 1) - self.voltage(i, j)) / length
    }

    /// Free charge enclosed by the dual cell around node `(i, j)`:
    /// - Cartesian: charge per unit length $Q'_{i,j}$ in $\mathrm{C/m}$.
    /// - Cylindrical: total 3D charge $Q_{i,j}$ in $\mathrm{C}$.
    ///
    /// From @equation(6.1.7), $Q_m = \sum_{\text{nbr}} w_{m,n}(V_m - V_n)$.
    pub fn node_charge(&self, i: usize, j: usize) -> f64 {
        node_charge_from(&self.problem, &self.voltage, i, j)
    }

    /// Total free charge summed over an iterator of `(i, j)` nodes ($\mathrm{C/m}$ for Cartesian,
    /// $\mathrm{C}$ for Cylindrical).
    pub fn conductor_charge(&self, nodes: impl IntoIterator<Item = (usize, usize)>) -> f64 {
        nodes.into_iter().map(|(i, j)| self.node_charge(i, j)).sum()
    }

    /// Alias for [`conductor_charge`](Self::conductor_charge).
    #[inline]
    pub fn conductor_charge_per_meter(&self, nodes: impl IntoIterator<Item = (usize, usize)>) -> f64 {
        self.conductor_charge(nodes)
    }

    /// Total discrete electrostatic field energy $W = \frac{1}{2} \int \varepsilon |\vec{E}|^2 d\Omega$:
    /// - Cartesian: energy per unit length in $\mathrm{J/m}$.
    /// - Cylindrical: total 3D energy in $\mathrm{J}$.
    ///
    /// Computed directly from the edge flux weights as
    /// $W = \frac{1}{2} \sum_{\text{edges } e} w_e (\Delta V_e)^2$, which matches
    /// $\frac{1}{2} \sum_m Q_m V_m$ to machine precision by the discrete divergence theorem.
    pub fn field_energy(&self) -> f64 {
        self.field_energy_in(&self.problem)
    }

    /// The loss tangent that the capacitances of this field have as a whole: that of each material, by its share of
    /// the energy. `scene` is what was solved.
    ///
    /// Exact for little loss. A bit more permittivity in one place moves the field too, but to first order that doesn't
    /// change the energy, as the solved field is the one with the least.
    pub fn loss_tangent(&self, scene: &DiscreteScene2d) -> f64 {
        let energy = self.field_energy();
        if !scene.has_loss() || energy <= 0.0 {
            return 0.0;
        }
        self.field_energy_in(&self.problem.with_eps_r(&scene.eps_loss)) / energy
    }

    /// The energy that this field would have with the permittivities of `problem`.
    fn field_energy_in(&self, problem: &Problem2d) -> f64 {
        let grid = self.grid();
        let nx = grid.nx();
        let ny = grid.ny();
        let mut energy_over_eps0 = 0.0;

        for j in 0..=ny {
            for i in 0..nx {
                let dv = self.voltage(i + 1, j) - self.voltage(i, j);
                energy_over_eps0 += problem.flux_weight_x(i, j) * dv * dv;
            }
        }
        for j in 0..ny {
            for i in 0..=nx {
                let dv = self.voltage(i, j + 1) - self.voltage(i, j);
                energy_over_eps0 += problem.flux_weight_y(i, j) * dv * dv;
            }
        }

        0.5 * EPSILON_0 * energy_over_eps0
    }

    /// Infinity-norm residual $\|A\mathbf{v} - \mathbf{b}\|_\infty$ across all nodes (dimensionless
    /// flux units on free nodes, volts on Dirichlet nodes).
    pub fn max_residual(&self) -> f64 {
        let grid = self.grid();
        let mut max_res = 0.0_f64;

        for j in 0..grid.my() {
            for i in 0..grid.mx() {
                let res = if let Some(v_in) = self.problem.effective_forcing(i, j) {
                    (self.voltage(i, j) - v_in).abs()
                } else {
                    (self.node_charge(i, j) / EPSILON_0).abs()
                };
                max_res = max_res.max(res);
            }
        }
        max_res
    }
}

/// Computes @equation(6.1.7) free charge around node `(i, j)` directly from a [`Problem2d`] and a
/// voltage slice without constructing a [`Solution2d`].
pub(crate) fn node_charge_from(problem: &Problem2d, voltages: &[f64], i: usize, j: usize) -> f64 {
    let grid = problem.grid();
    let nx = grid.nx();
    let ny = grid.ny();
    let bounds = problem.outer_boundaries();
    let v_at = |x: usize, y: usize| voltages[grid.node_index(x, y)];
    let v_center = v_at(i, j);
    let mut flux_over_eps0 = 0.0;

    if i < nx {
        flux_over_eps0 += problem.flux_weight_x(i, j) * (v_center - v_at(i + 1, j));
    } else if bounds.pos_x == OuterBoundary::GhostZero {
        flux_over_eps0 += problem.ghost_weight_x(nx - 1, j) * v_center;
    }
    if i > 0 {
        flux_over_eps0 += problem.flux_weight_x(i - 1, j) * (v_center - v_at(i - 1, j));
    } else if bounds.neg_x == OuterBoundary::GhostZero {
        flux_over_eps0 += problem.ghost_weight_x(0, j) * v_center;
    }
    if j < ny {
        flux_over_eps0 += problem.flux_weight_y(i, j) * (v_center - v_at(i, j + 1));
    } else if bounds.pos_y == OuterBoundary::GhostZero {
        flux_over_eps0 += problem.ghost_weight_y(i, ny - 1) * v_center;
    }
    if j > 0 {
        flux_over_eps0 += problem.flux_weight_y(i, j - 1) * (v_center - v_at(i, j - 1));
    } else if bounds.neg_y == OuterBoundary::GhostZero {
        flux_over_eps0 += problem.ghost_weight_y(i, 0) * v_center;
    }

    EPSILON_0 * flux_over_eps0
}
