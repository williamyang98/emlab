//! 2D inhomogeneous electrostatic finite-volume solver backed by `faer` sparse LU.
//!
//! Solves the $z$-invariant electrostatic Gauss's law $\nabla \cdot (\varepsilon \nabla V) = 0$
//! on a rectilinear (uniform or graded) 2D grid of $N_x \times N_y$ cells with per-cell
//! relative permittivity $\varepsilon_r$ and node-centred scalar potential $V$ on the
//! $(N_x + 1) \times (N_y + 1)$ cell corners.
//!
//! See `web_app/docs/derivations/3d_electrostatic.md` and `proofs/electrostatic.py`
//! (Section 6 of `proofs/equations.tex`) for the full derivation.

mod error;
mod grid;
mod problem;
mod solution;
mod solver;

pub use error::ElectrostaticError;
pub use grid::Grid2d;
pub use problem::{OuterBoundary, Problem2d};
pub use solution::Solution2d;
pub use solver::{FactorizedSolver, solve};

/// Vacuum permittivity $\varepsilon_0$ in $\mathrm{F/m}$ (CODATA 2018 / SI exact).
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;
