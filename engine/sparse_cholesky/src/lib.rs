//! The sparse Cholesky factorisation of a matrix, for solvers that solve with the same one many times, or with others
//! that have their entries at the same places.
//!
//! @design(solver/electrothermal_25d#direct)

mod grid_order;

pub use grid_order::grid_order;

use std::sync::Arc;

use faer::{
    Conj, Mat, Par, Side,
    dyn_stack::{MemBuffer, MemStack},
    perm::PermRef,
    sparse::{
        SparseColMat,
        linalg::cholesky::{LltRef, SymbolicCholesky, SymmetricOrdering, factorize_symbolic_cholesky},
    },
};

/// A factorised matrix. On one thread, as jobs already run at the same time.
pub struct Cholesky {
    /// Where the factor has entries. It only depends on where the matrix has some.
    symbolic: Arc<SymbolicCholesky<usize>>,
    values: Vec<f64>,
}

fn failed(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}

impl Cholesky {
    /// `matrix` has the lower triangle. `order` has the unknown of each step, which decides how many entries the factor
    /// has. Without one, it is the usual approximate minimum degree order.
    pub fn new(matrix: &SparseColMat<usize, f64>, order: Option<&[usize]>) -> Result<Self, String> {
        let symbolic = {
            scope::scope!("sp_cholesky_symbolic");
            let mut step_of = vec![0; order.map_or(0, <[usize]>::len)];
            let order = match order {
                Some(order) => {
                    order.iter().enumerate().for_each(|(step, &unknown)| step_of[unknown] = step);
                    SymmetricOrdering::Custom(PermRef::new_checked(order, &step_of, order.len()))
                }
                None => SymmetricOrdering::Amd,
            };
            factorize_symbolic_cholesky(matrix.symbolic(), Side::Lower, order, Default::default()).map_err(failed)?
        };
        Self::numeric(Arc::new(symbolic), matrix)
    }

    /// Of a matrix with other values at the same places.
    pub fn of_same_pattern(&self, matrix: &SparseColMat<usize, f64>) -> Result<Self, String> {
        Self::numeric(self.symbolic.clone(), matrix)
    }

    /// The same in place of this one, in its memory. If it fails, this one can't be used any more.
    pub fn set_matrix(&mut self, matrix: &SparseColMat<usize, f64>) -> Result<(), String> {
        let values = std::mem::take(&mut self.values);
        *self = Self::numeric_in(self.symbolic.clone(), matrix, values)?;
        Ok(())
    }

    /// How many entries the factor has.
    pub fn entries(&self) -> usize {
        self.values.len()
    }

    fn numeric(symbolic: Arc<SymbolicCholesky<usize>>, matrix: &SparseColMat<usize, f64>) -> Result<Self, String> {
        Self::numeric_in(symbolic, matrix, Vec::new())
    }

    /// `values` is the memory to use.
    fn numeric_in(
        symbolic: Arc<SymbolicCholesky<usize>>,
        matrix: &SparseColMat<usize, f64>,
        mut values: Vec<f64>,
    ) -> Result<Self, String> {
        scope::scope!("sp_cholesky_numeric");
        values.clear();
        values.resize(symbolic.len_val(), 0.0);
        let mut memory = MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()));
        symbolic
            .factorize_numeric_llt(
                &mut values,
                matrix.as_ref(),
                Side::Lower,
                Default::default(),
                Par::Seq,
                MemStack::new(&mut memory),
                Default::default(),
            )
            .map_err(failed)?;
        Ok(Self { symbolic, values })
    }

    /// Solves for each column of `right`.
    pub fn solve(&self, right: &Mat<f64>) -> Mat<f64> {
        let mut out = right.clone();
        let mut memory = MemBuffer::new(self.symbolic.solve_in_place_scratch::<f64>(right.ncols(), Par::Seq));
        LltRef::<'_, usize, f64>::new(&self.symbolic, &self.values).solve_in_place_with_conj(
            Conj::No,
            out.as_mut(),
            Par::Seq,
            MemStack::new(&mut memory),
        );
        out
    }
}
