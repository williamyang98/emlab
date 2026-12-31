use faer::Mat;
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use sparse_cholesky::Cholesky;

use crate::{
    EPSILON_0, ElectrostaticError, OuterBoundary, Problem2d, Solution2d,
    grid_order::grid_order,
    solution::node_charge_from,
};

/// Pre-factorised 2D electrostatic solver.
///
/// Eliminates Dirichlet (forcing) nodes from the linear system so only free unknowns enter the
/// sparse matrix $A_{ff}$, then factorises $A_{ff}$ once using `faer`'s sparse Cholesky so
/// multiple forcing voltage vectors on the same grid, dielectric layout, and conductor mask can be
/// solved cheaply (e.g. for multi-conductor capacitance matrix extraction).
pub struct FactorizedSolver {
    problem: Problem2d,
    /// Maps each grid node index `0..M` to its compact free-DOF index `0..F`, or `None` if forced.
    node_to_free: Vec<Option<usize>>,
    /// Maps each free-DOF index `0..F` back to its grid node index `0..M`.
    free_to_node: Vec<usize>,
    /// `None` if no node is free.
    cholesky: Option<Cholesky>,
}

impl FactorizedSolver {
    /// Validates `problem`, assembles the reduced free-DOF sparse system matrix $A_{ff}$, and
    /// computes its Cholesky factorisation.
    pub fn new(problem: Problem2d) -> Result<Self, ElectrostaticError> {
        scope::scope!("FactorizedSolver::new");
        problem.validate()?;
        let (node_to_free, free_to_node) = build_free_map(&problem);
        let mut cholesky = None;
        if !free_to_node.is_empty() {
            let matrix = assemble_matrix(&problem, &node_to_free, free_to_node.len())?;
            let order = grid_order(problem.grid().mx(), problem.grid().my(), &node_to_free);
            cholesky = Some(Cholesky::new(&matrix, Some(&order)).map_err(ElectrostaticError::Factorisation)?);
        }
        Ok(Self { problem, node_to_free, free_to_node, cholesky })
    }

    /// Factorises `problem` reusing where the factor of another problem has entries. That one has the
    /// exact same grid, conductor mask, and outer boundary conditions (e.g. vacuum vs dielectric).
    pub(crate) fn new_with_symbolic(
        problem: Problem2d,
        template: &Self,
    ) -> Result<Self, ElectrostaticError> {
        scope::scope!("FactorizedSolver::new_with_symbolic");
        problem.validate()?;
        let node_to_free = template.node_to_free.clone();
        let free_to_node = template.free_to_node.clone();
        let mut cholesky = None;
        if let Some(template) = &template.cholesky {
            let matrix = assemble_matrix(&problem, &node_to_free, free_to_node.len())?;
            cholesky = Some(template.of_same_pattern(&matrix).map_err(ElectrostaticError::Factorisation)?);
        }
        Ok(Self { problem, node_to_free, free_to_node, cholesky })
    }

    /// Reference to the problem this solver was factorised for.
    #[inline]
    pub fn problem(&self) -> &Problem2d {
        &self.problem
    }

    #[inline]
    pub(crate) fn node_to_free(&self) -> &[Option<usize>] {
        &self.node_to_free
    }

    #[inline]
    pub(crate) fn free_to_node(&self) -> &[usize] {
        &self.free_to_node
    }

    /// Solves $A\mathbf{v} = \mathbf{b}$ using the forcing potentials stored in the factorised
    /// [`Problem2d`].
    pub fn solve(&self) -> Solution2d {
        scope::scope!("FactorizedSolver::solve");
        let grid = self.problem.grid();
        let m = grid.num_nodes();
        let mut voltage = vec![0.0; m];
        for j in 0..grid.my() {
            for i in 0..grid.mx() {
                if let Some(v) = self.problem.effective_forcing(i, j) {
                    voltage[grid.node_index(i, j)] = v;
                }
            }
        }
        if let Some(cholesky) = &self.cholesky {
            let rhs = assemble_rhs(&self.problem, &self.node_to_free, self.free_to_node.len());
            let x = {
                scope::scope!("cholesky_solve");
                cholesky.solve(&rhs)
            };
            for (f_idx, &node_idx) in self.free_to_node.iter().enumerate() {
                voltage[node_idx] = x[(f_idx, 0)];
            }
        }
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
        let mut voltage = vec![0.0; m];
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
                    voltage[idx] = v;
                } else if let Some(v) = updated.effective_forcing(i, j) {
                    voltage[idx] = v;
                }
            }
        }

        if let Some(cholesky) = &self.cholesky {
            let rhs = assemble_rhs(&updated, &self.node_to_free, self.free_to_node.len());
            let x = {
                scope::scope!("cholesky_solve");
                cholesky.solve(&rhs)
            };
            for (f_idx, &node_idx) in self.free_to_node.iter().enumerate() {
                voltage[node_idx] = x[(f_idx, 0)];
            }
        }
        Ok(Solution2d::new(updated, voltage))
    }

    /// How the charge of each node changes when the permittivity of each cell grows by a little of `eps_change`, per that
    /// little. `field` is of this solver, and the voltages of the conductors stay. In row-major node order.
    ///
    /// The slope of $Q = A V$ is $A' V + A V'$, where the free nodes keep no charge. That gives $V'$ from the
    /// factorisation that there is.
    pub(crate) fn charge_change(&self, field: &Solution2d, eps_change: &[f64]) -> Vec<f64> {
        scope::scope!("FactorizedSolver::charge_change");
        let grid = self.problem.grid();
        let change = field.problem().with_eps_r(eps_change);
        let charges = |problem: &Problem2d, voltages: &[f64]| -> Vec<f64> {
            let nodes = (0..grid.my()).flat_map(|j| (0..grid.mx()).map(move |i| (i, j)));
            nodes.map(|(i, j)| node_charge_from(problem, voltages, i, j)).collect()
        };
        let mut charge = charges(&change, field.voltages());
        let Some(cholesky) = &self.cholesky else { return charge };
        let mut rhs = Mat::<f64>::zeros(self.free_to_node.len(), 1);
        for (f_idx, &node) in self.free_to_node.iter().enumerate() {
            rhs[(f_idx, 0)] = -charge[node] / EPSILON_0;
        }
        let x = cholesky.solve(&rhs);
        let mut voltage_change = vec![0.0; grid.num_nodes()];
        for (f_idx, &node) in self.free_to_node.iter().enumerate() {
            voltage_change[node] = x[(f_idx, 0)];
        }
        let from_voltages = charges(&self.problem, &voltage_change);
        charge.iter_mut().zip(from_voltages).for_each(|(sum, more)| *sum += more);
        charge
    }

    /// Solves $A_{ff}\mathbf{V}_f = \mathbf{B}_f$ simultaneously for multiple free-DOF RHS columns
    /// without cloning [`Problem2d`]. Returns the reduced solution matrix `(F × K)`.
    pub(crate) fn solve_multi_rhs(&self, rhs: &Mat<f64>) -> Mat<f64> {
        scope::scope!("cholesky_solve_multi");
        match &self.cholesky {
            Some(cholesky) => cholesky.solve(rhs),
            None => Mat::zeros(0, rhs.ncols()),
        }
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

fn build_free_map(problem: &Problem2d) -> (Vec<Option<usize>>, Vec<usize>) {
    let grid = problem.grid();
    let m = grid.num_nodes();
    let mut node_to_free = vec![None; m];
    let mut free_to_node = Vec::with_capacity(m);
    for j in 0..grid.my() {
        for i in 0..grid.mx() {
            if problem.effective_forcing(i, j).is_none() {
                let idx = grid.node_index(i, j);
                node_to_free[idx] = Some(free_to_node.len());
                free_to_node.push(idx);
            }
        }
    }
    (node_to_free, free_to_node)
}

/// Assembles the lower triangle of the reduced $F \times F$ free-DOF system matrix in CSC format.
///
/// The rows of free nodes are the integrated flux 5-point stencil (@equation(6.2.4)) divided by
/// $-\varepsilon_0$, which makes the diagonal positive and the entries $O(1)$. Forcing nodes
/// (@equation(6.2.6)) are eliminated from the matrix and folded into [`assemble_rhs`].
///
/// The matrix is symmetric positive definite because every weight is positive and
/// [`Problem2d::validate`] requires a fixed voltage somewhere.
fn assemble_matrix(
    problem: &Problem2d,
    node_to_free: &[Option<usize>],
    num_free: usize,
) -> Result<SparseColMat<usize, f64>, ElectrostaticError> {
    scope::scope!("assemble_matrix");
    let grid = problem.grid();
    let (mx, my) = (grid.mx(), grid.my());
    let (nx, ny) = (grid.nx(), grid.ny());

    // Build the lower-triangle CSC arrays directly in a single pass: since we visit nodes in
    // strictly increasing `node_index` order, `f_col` is strictly increasing `0..num_free`, and
    // any free `+X` / `+Y` neighbour has `f_col < f_row_x < f_row_y`.
    let mut col_ptr = Vec::with_capacity(num_free + 1);
    let mut row_idx = Vec::with_capacity(3 * num_free);
    let mut values = Vec::with_capacity(3 * num_free);
    col_ptr.push(0);

    for j in 0..my {
        for i in 0..mx {
            let col = grid.node_index(i, j);
            let Some(f_col) = node_to_free[col] else {
                continue;
            };
            let mut diag = 0.0;
            let mut pos_x: Option<(usize, f64)> = None;
            let mut pos_y: Option<(usize, f64)> = None;
            for (node, weight) in neighbours(problem, i, j) {
                diag += weight;
                if let Some((ni, nj)) = node
                    && let Some(f_row) = node_to_free[grid.node_index(ni, nj)]
                {
                    if i < nx && ni == i + 1 && nj == j {
                        pos_x = Some((f_row, weight));
                    } else if j < ny && ni == i && nj == j + 1 {
                        pos_y = Some((f_row, weight));
                    }
                }
            }
            // Strictly ascending row order: f_col < f_row_x < f_row_y.
            row_idx.push(f_col);
            values.push(diag);
            if let Some((f_row, w)) = pos_x {
                row_idx.push(f_row);
                values.push(-w); // @equation(6.2.4)
            }
            if let Some((f_row, w)) = pos_y {
                row_idx.push(f_row);
                values.push(-w); // @equation(6.2.4)
            }
            col_ptr.push(row_idx.len());
        }
    }

    let symbolic = SymbolicSparseColMat::new_checked(num_free, num_free, col_ptr, None, row_idx);
    Ok(SparseColMat::new(symbolic, values))
}

/// Assembles the reduced free-DOF right-hand side $\mathbf{b}_f$: for each free node, the flux
/// from any adjacent forcing nodes (@equation(6.2.5), @equation(6.2.7)).
fn assemble_rhs(problem: &Problem2d, node_to_free: &[Option<usize>], num_free: usize) -> Mat<f64> {
    let grid = problem.grid();
    let mut b = Mat::<f64>::zeros(num_free, 1);

    for j in 0..grid.my() {
        for i in 0..grid.mx() {
            let Some(f_idx) = node_to_free[grid.node_index(i, j)] else {
                continue;
            };
            b[(f_idx, 0)] = neighbours(problem, i, j)
                .filter_map(|(node, weight)| {
                    let (ni, nj) = node?;
                    Some(weight * problem.effective_forcing(ni, nj)?)
                })
                .sum();
        }
    }
    b
}
