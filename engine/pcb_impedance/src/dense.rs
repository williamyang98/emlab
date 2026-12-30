//! Solving small matrices where every entry counts, on one thread: jobs already run at the same time.

use faer::{
    Mat, Par,
    dyn_stack::{MemBuffer, MemStack},
    linalg::{
        cholesky::llt::factor::{LltRegularization, cholesky_in_place, cholesky_in_place_scratch},
        triangular_solve::solve_lower_triangular_in_place,
    },
};

/// The lower triangle whose product with its transpose is a symmetric positive matrix.
///
/// The triangle of its first `k` rows and columns is that of the first `k` rows and columns of the matrix.
pub(crate) struct Cholesky(Mat<f64>);

impl Cholesky {
    /// Asks `entry` for row and column, only where the column is no higher than the row.
    pub fn new(n: usize, entry: impl Fn(usize, usize) -> f64) -> Self {
        let mut memory = MemBuffer::new(cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default()));
        let largest = (0..n).map(|i| entry(i, i).abs()).fold(0.0, f64::max);
        // Rounding can make a matrix a little negative. A larger diagonal makes up for it, and the library's own
        // way (`LltRegularization`) leaves zeros to divide by.
        for raise in [0.0, 1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3, 1.0] {
            let raised = |i: usize, j: usize| entry(i, j) + if i == j { raise * largest } else { 0.0 };
            let mut lower = Mat::from_fn(n, n, |i, j| if j <= i { raised(i, j) } else { 0.0 });
            let stack = MemStack::new(&mut memory);
            let none = LltRegularization::default();
            if cholesky_in_place(lower.as_mut(), none, Par::Seq, stack, Default::default()).is_ok() {
                return Self(lower);
            }
        }
        // Not a matrix of this kind at all. NaN shows that, and doesn't crash a job.
        Self(Mat::from_fn(n, n, |_, _| f64::NAN))
    }

    /// Solves `lower x = right`. The square of `x` is `right . matrix^-1 . right`.
    pub fn solve_lower(&self, right: &[f64]) -> Vec<f64> {
        let mut out = Mat::from_fn(right.len(), 1, |i, _| right[i]);
        solve_lower_triangular_in_place(self.0.as_ref(), out.as_mut(), Par::Seq);
        out.col(0).iter().copied().collect()
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_and_its_first_rows_are_solved() {
        let entry = |i: usize, j: usize| if i == j { 4.0 } else { 1.0 / (1.0 + i.abs_diff(j) as f64) };
        for n in [1, 3, 200] {
            let right: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
            let half = Cholesky::new(n, entry).solve_lower(&right);
            for k in [1, n.div_ceil(2), n] {
                // The energy of the first k alone, from a solve of its own
                let alone = Cholesky::new(k, entry).solve_lower(&right[..k]);
                let (a, b) = (dot(&half[..k], &half[..k]), dot(&alone, &alone));
                assert!((a / b - 1.0).abs() < 1e-12, "{a} {b}");
            }
        }
        // [4 1/2; 1/2 4] with [1, 2]
        let half = Cholesky::new(2, entry).solve_lower(&[1.0, 2.0]);
        assert!((dot(&half, &half) - (4.0 + 16.0 - 2.0) / 15.75).abs() < 1e-12);
    }

    #[test]
    fn a_matrix_that_is_not_quite_positive_still_gives_numbers() {
        for (n, beside) in [(0, 1.0), (3, 1.0), (300, 1.0), (300, 1.0 + 1e-14)] {
            let half = Cholesky::new(n, |i, j| if i == j { 1.0 } else { beside }).solve_lower(&vec![1.0; n]);
            // The energy of 1 V on a single conductor
            let expected = if n == 0 { 0.0 } else { 1.0 };
            assert!((dot(&half, &half) - expected).abs() < 1e-3, "{n} {beside} {}", dot(&half, &half));
        }
        let wrong = Cholesky::new(3, |i, j| if i == j { 1.0 } else { 9.0 }).solve_lower(&[1.0; 3]);
        assert!(wrong[2].is_nan());
    }
}
