use faer::{Mat, Side};
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};

use crate::{ElectrostaticError, OuterBoundary, Problem2d, Solution2d};

/// Pre-factorised 2D electrostatic solver.
///
/// Factorises the sparse system $A$ once using `faer`'s sparse Cholesky so multiple forcing
/// voltage vectors on the same grid, dielectric layout, and conductor mask can be solved
/// cheaply (e.g. for multi-conductor capacitance matrix extraction).
pub struct FactorizedSolver {
    problem: Problem2d,
    symbolic: SymbolicLlt<usize>,
    cholesky: Llt<usize, f64>,
}

impl FactorizedSolver {
    /// Validates `problem`, assembles the sparse system matrix $A$, and computes its Cholesky
    /// factorisation.
    pub fn new(problem: Problem2d) -> Result<Self, ElectrostaticError> {
        scope::scope!("FactorizedSolver::new");
        problem.validate()?;
        let a = {
            scope::scope!("assemble_matrix");
            assemble_matrix(&problem)?
        };
        let symbolic = {
            scope::scope!("sp_cholesky_symbolic");
            SymbolicLlt::try_new(a.symbolic(), Side::Lower)
                .map_err(|e| ElectrostaticError::Factorisation(format!("{e:?}")))?
        };
        let cholesky = {
            scope::scope!("sp_cholesky_numeric");
            Llt::try_new_with_symbolic(symbolic.clone(), a.as_ref(), Side::Lower)
                .map_err(|e| ElectrostaticError::Factorisation(format!("{e:?}")))?
        };
        Ok(Self {
            problem,
            symbolic,
            cholesky,
        })
    }

    /// Factorises `problem` reusing a precomputed [`SymbolicLlt`] from another problem with the
    /// exact same grid, conductor mask, and outer boundary conditions (e.g. vacuum vs dielectric).
    pub(crate) fn new_with_symbolic(
        problem: Problem2d,
        symbolic: SymbolicLlt<usize>,
    ) -> Result<Self, ElectrostaticError> {
        scope::scope!("FactorizedSolver::new_with_symbolic");
        problem.validate()?;
        let a = {
            scope::scope!("assemble_matrix");
            assemble_matrix(&problem)?
        };
        let cholesky = {
            scope::scope!("sp_cholesky_numeric");
            Llt::try_new_with_symbolic(symbolic.clone(), a.as_ref(), Side::Lower)
                .map_err(|e| ElectrostaticError::Factorisation(format!("{e:?}")))?
        };
        Ok(Self {
            problem,
            symbolic,
            cholesky,
        })
    }

    /// Clones the symbolic Cholesky factorisation (fill-reducing ordering + elimination tree) so
    /// another problem with the same sparsity pattern can skip symbolic analysis.
    pub(crate) fn symbolic_llt(&self) -> SymbolicLlt<usize> {
        self.symbolic.clone()
    }

    /// Reference to the problem this solver was factorised for.
    #[inline]
    pub fn problem(&self) -> &Problem2d {
        &self.problem
    }

    /// Solves $A\mathbf{v} = \mathbf{b}$ using the forcing potentials stored in the factorised
    /// [`Problem2d`].
    pub fn solve(&self) -> Solution2d {
        scope::scope!("FactorizedSolver::solve");
        let rhs = assemble_rhs(&self.problem);
        let x = {
            scope::scope!("cholesky_solve");
            self.cholesky.solve(&rhs)
        };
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
        scope::scope!("FactorizedSolver::solve_with_forcing");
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
        let x = {
            scope::scope!("cholesky_solve");
            self.cholesky.solve(&rhs)
        };
        let voltage = (0..m).map(|row| x[(row, 0)]).collect();
        Ok(Solution2d::new(updated, voltage))
    }

    /// Solves $A\mathbf{V} = \mathbf{B}$ simultaneously for multiple forcing vectors on the same
    /// conductor mask without cloning [`Problem2d`]. Returns the raw solution matrix `(M × K)`.
    pub(crate) fn solve_multi_rhs(&self, rhs: &Mat<f64>) -> Mat<f64> {
        scope::scope!("cholesky_solve_multi");
        self.cholesky.solve(rhs)
    }
}

/// Assembles and solves a 2D electrostatic problem in a single call.
pub fn solve(problem: &Problem2d) -> Result<Solution2d, ElectrostaticError> {
    let solver = FactorizedSolver::new(problem.clone())?;
    Ok(solver.solve())
}

/// The neighbours of node `(i, j)` as `(node, weight)`, where the weight is that of the edge between
/// them. A grounded ghost node outside the domain is `(None, weight)`.
fn neighbours(
    problem: &Problem2d,
    i: usize,
    j: usize,
) -> impl Iterator<Item = (Option<(usize, usize)>, f64)> {
    let grid = problem.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let bounds = problem.outer_boundaries();
    let ghost = |edge, weight: f64| (edge == OuterBoundary::GhostZero).then_some((None, weight));

    // @equation(6.2.2), @equation(6.2.8)
    let pos_x = if i < nx {
        Some((Some((i + 1, j)), problem.flux_weight_x(i, j)))
    } else {
        ghost(bounds.pos_x, problem.ghost_weight_x(nx - 1, j))
    };
    let neg_x = if i > 0 {
        Some((Some((i - 1, j)), problem.flux_weight_x(i - 1, j)))
    } else {
        ghost(bounds.neg_x, problem.ghost_weight_x(0, j))
    };
    // @equation(6.2.3), @equation(6.2.9)
    let pos_y = if j < ny {
        Some((Some((i, j + 1)), problem.flux_weight_y(i, j)))
    } else {
        ghost(bounds.pos_y, problem.ghost_weight_y(i, ny - 1))
    };
    let neg_y = if j > 0 {
        Some((Some((i, j - 1)), problem.flux_weight_y(i, j - 1)))
    } else {
        ghost(bounds.neg_y, problem.ghost_weight_y(i, 0))
    };
    [pos_x, neg_x, pos_y, neg_y].into_iter().flatten()
}

/// Assembles the lower triangle of the $M \times M$ system matrix in CSC format.
///
/// The rows of free nodes are the integrated flux 5-point stencil (@equation(6.2.4)) divided by
/// $-\varepsilon_0$, which makes the diagonal positive and the entries $O(1)$. The rows of forcing
/// nodes are a single `1.0` on the diagonal (@equation(6.2.6)).
///
/// [`assemble_rhs`] accounts for the edges between free and forcing nodes, so no column couples to a
/// forcing node. That makes the matrix symmetric. It is positive definite because every weight is
/// positive and [`Problem2d::validate`] requires a fixed voltage somewhere.
fn assemble_matrix(problem: &Problem2d) -> Result<SparseColMat<usize, f64>, ElectrostaticError> {
    let grid = problem.grid();
    let (mx, my) = (grid.mx(), grid.my());
    let (nx, ny) = (grid.nx(), grid.ny());
    let m = grid.num_nodes();

    // Build the lower-triangle CSC arrays directly in a single pass: for each column `col = i + j*mx`,
    // the only lower-triangle rows are `col`, `col + 1` (+X), and `col + mx` (+Y), which are already
    // in strictly ascending row order.
    let mut col_ptr = Vec::with_capacity(m + 1);
    let mut row_idx = Vec::with_capacity(3 * m);
    let mut values = Vec::with_capacity(3 * m);
    col_ptr.push(0);

    for j in 0..my {
        for i in 0..mx {
            let col = grid.node_index(i, j);
            if problem.effective_forcing(i, j).is_some() {
                row_idx.push(col);
                values.push(1.0); // @equation(6.2.6)
                col_ptr.push(row_idx.len());
                continue;
            }
            let mut diag = 0.0;
            let mut w_pos_x = None;
            let mut w_pos_y = None;
            for (node, weight) in neighbours(problem, i, j) {
                diag += weight;
                if let Some((ni, nj)) = node
                    && problem.effective_forcing(ni, nj).is_none()
                {
                    if i < nx && ni == i + 1 && nj == j {
                        w_pos_x = Some(weight);
                    } else if j < ny && ni == i && nj == j + 1 {
                        w_pos_y = Some(weight);
                    }
                }
            }
            // Strictly ascending row order: col < col + 1 < col + mx.
            row_idx.push(col);
            values.push(diag);
            if let Some(w) = w_pos_x {
                row_idx.push(col + 1);
                values.push(-w); // @equation(6.2.4)
            }
            if let Some(w) = w_pos_y {
                row_idx.push(col + mx);
                values.push(-w); // @equation(6.2.4)
            }
            col_ptr.push(row_idx.len());
        }
    }

    let symbolic = SymbolicSparseColMat::new_checked(m, m, col_ptr, None, row_idx);
    Ok(SparseColMat::new(symbolic, values))
}

/// Assembles the right-hand side $\mathbf{b}$: the voltage of forcing nodes (@equation(6.2.7)), and
/// for free nodes the flux from the forcing nodes next to them. Other free nodes are `0.0`
/// (@equation(6.2.5)).
fn assemble_rhs(problem: &Problem2d) -> Mat<f64> {
    let grid = problem.grid();
    let mut b = Mat::<f64>::zeros(grid.num_nodes(), 1);

    for j in 0..grid.my() {
        for i in 0..grid.mx() {
            b[(grid.node_index(i, j), 0)] = match problem.effective_forcing(i, j) {
                Some(voltage) => voltage,
                None => neighbours(problem, i, j)
                    .filter_map(|(node, weight)| {
                        let (ni, nj) = node?;
                        Some(weight * problem.effective_forcing(ni, nj)?)
                    })
                    .sum(),
            };
        }
    }
    b
}
