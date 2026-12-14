use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::Lu;
use faer::sparse::{SparseColMat, Triplet};

use crate::{ElectrostaticError, OuterBoundary, Problem2d, Solution2d};

/// Pre-factorised 2D electrostatic sparse LU solver.
///
/// Factorises the sparse system $A$ once using `faer`'s sparse LU solver so multiple forcing
/// voltage vectors on the same grid, dielectric layout, and conductor mask can be solved
/// cheaply (e.g. for multi-conductor capacitance matrix extraction).
pub struct FactorizedSolver {
    problem: Problem2d,
    lu: Lu<usize, f64>,
}

impl FactorizedSolver {
    /// Validates `problem`, assembles the sparse system matrix $A$, and computes its LU
    /// factorisation.
    pub fn new(problem: Problem2d) -> Result<Self, ElectrostaticError> {
        problem.validate()?;
        let a = assemble_matrix(&problem)?;
        let lu = a
            .sp_lu()
            .map_err(|e| ElectrostaticError::Factorisation(format!("{e:?}")))?;
        Ok(Self { problem, lu })
    }

    /// Reference to the problem this solver was factorised for.
    #[inline]
    pub fn problem(&self) -> &Problem2d {
        &self.problem
    }

    /// Solves $A\mathbf{v} = \mathbf{b}$ using the forcing potentials stored in the factorised
    /// [`Problem2d`].
    pub fn solve(&self) -> Solution2d {
        let rhs = assemble_rhs(&self.problem);
        let x = self.lu.solve(&rhs);
        let m = self.problem.grid().num_nodes();
        let voltage = (0..m).map(|row| x[(row, 0)]).collect();
        Solution2d::new(self.problem.clone(), voltage)
    }

    /// Re-solves $A\mathbf{v} = \mathbf{b}$ with updated forcing potentials on the **same**
    /// conductor mask without re-factorising $A$.
    pub fn solve_with_forcing(
        &self,
        forcing: &[Option<f64>],
    ) -> Result<Solution2d, ElectrostaticError> {
        let grid = self.problem.grid();
        let m = grid.num_nodes();
        if forcing.len() != m {
            return Err(ElectrostaticError::ForcingLengthMismatch {
                expected: m,
                actual: forcing.len(),
            });
        }

        let mut updated = self.problem.clone();
        for j in 0..grid.my() {
            for i in 0..grid.mx() {
                let idx = grid.node_index(i, j);
                let orig = self.problem.forcing_at(i, j);
                let next = forcing[idx];
                if orig.is_some() != next.is_some() {
                    return Err(ElectrostaticError::ForcingMaskMismatch { i, j });
                }
                if let Some(v) = next {
                    if !v.is_finite() {
                        return Err(ElectrostaticError::InvalidForcingPotential { i, j, value: v });
                    }
                    updated.set_forcing(i, j, v);
                }
            }
        }

        let rhs = assemble_rhs(&updated);
        let x = self.lu.solve(&rhs);
        let voltage = (0..m).map(|row| x[(row, 0)]).collect();
        Ok(Solution2d::new(updated, voltage))
    }
}

/// Assembles and solves a 2D electrostatic problem in a single call.
pub fn solve(problem: &Problem2d) -> Result<Solution2d, ElectrostaticError> {
    let solver = FactorizedSolver::new(problem.clone())?;
    Ok(solver.solve())
}

/// Assembles the $M \times M$ sparse system matrix $A$ in CSC format.
///
/// Free-node rows use the integrated flux 5-point stencil (@equation(6.2.4), scaled by
/// $1 / \varepsilon_0$ so entries are $O(1)$ alongside Dirichlet rows). Forcing-potential
/// nodes use a single `1.0` on the diagonal (@equation(6.2.6)).
fn assemble_matrix(problem: &Problem2d) -> Result<SparseColMat<usize, f64>, ElectrostaticError> {
    let grid = problem.grid();
    let nx = grid.nx();
    let ny = grid.ny();
    let mx = grid.mx();
    let my = grid.my();
    let m = grid.num_nodes();

    let mut triplets = Vec::with_capacity(5 * m);

    for j in 0..my {
        for i in 0..mx {
            let row = grid.node_index(i, j);

            // Forcing voltage (Dirichlet) row: a_{m,m} = 1, a_{m,n} = 0 for n != m
            // @equation(6.2.6)
            if problem.effective_forcing(i, j).is_some() {
                triplets.push(Triplet::new(row, row, 1.0));
                continue;
            }

            // Free node row in integrated flux form: @equation(6.2.4)
            let bounds = problem.outer_boundaries();
            let mut diag = 0.0;

            if i < nx {
                let w = problem.flux_weight_x(i, j); // @equation(6.2.2), @equation(6.2.8)
                triplets.push(Triplet::new(row, grid.node_index(i + 1, j), w));
                diag -= w;
            } else if bounds.pos_x == OuterBoundary::GhostZero {
                diag -= problem.flux_weight_x(nx - 1, j);
            }

            if i > 0 {
                let w = problem.flux_weight_x(i - 1, j); // @equation(6.2.2), @equation(6.2.8)
                triplets.push(Triplet::new(row, grid.node_index(i - 1, j), w));
                diag -= w;
            } else if bounds.neg_x == OuterBoundary::GhostZero {
                diag -= problem.flux_weight_x(0, j);
            }

            if j < ny {
                let w = problem.flux_weight_y(i, j); // @equation(6.2.3), @equation(6.2.9)
                triplets.push(Triplet::new(row, grid.node_index(i, j + 1), w));
                diag -= w;
            } else if bounds.pos_y == OuterBoundary::GhostZero {
                diag -= problem.flux_weight_y(i, ny - 1);
            }

            if j > 0 {
                let w = problem.flux_weight_y(i, j - 1); // @equation(6.2.3), @equation(6.2.9)
                triplets.push(Triplet::new(row, grid.node_index(i, j - 1), w));
                diag -= w;
            } else if bounds.neg_y == OuterBoundary::GhostZero {
                diag -= problem.flux_weight_y(i, 0);
            }

            triplets.push(Triplet::new(row, row, diag));
        }
    }

    SparseColMat::try_new_from_triplets(m, m, &triplets)
        .map_err(|e| ElectrostaticError::SparseAssembly(format!("{e:?}")))
}

/// Assembles the right-hand side vector $\mathbf{b}$: `V_in` on forcing nodes (@equation(6.2.7))
/// and `0.0` on charge-free nodes (@equation(6.2.5)).
fn assemble_rhs(problem: &Problem2d) -> Mat<f64> {
    let grid = problem.grid();
    let m = grid.num_nodes();
    let mut b = Mat::<f64>::zeros(m, 1);

    for j in 0..grid.my() {
        for i in 0..grid.mx() {
            if let Some(v_in) = problem.effective_forcing(i, j) {
                // @equation(6.2.7)
                b[(grid.node_index(i, j), 0)] = v_in;
            }
            // Charge-free nodes remain 0.0 (@equation(6.2.5)).
        }
    }
    b
}
