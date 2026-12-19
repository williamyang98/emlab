//! 2D inhomogeneous electrostatic finite-volume solver backed by `faer` sparse Cholesky.
//!
//! Provides a common four-stage pipeline mirroring `ec_fdtd_3d`:
//!
//! ```text
//! ContinuousScene2d ──► Mesher2d ──► (DiscreteScene2d, MeshReport2d) ──► SceneSolver ──► Solution2d / CapacitanceMatrix / TemParameters
//! ```
//!
//! Supports both **Cartesian $(x, y)$** (infinite extrusion in $z$, e.g. microstrip / stripline /
//! tapered traces / differential via top cross-sections) and **Cylindrical axisymmetric $(r, z)$**
//! (revolved $2\pi$ around $r = 0$, e.g. single-ended via side cross-sections).
//!
//! See `web_app/docs/derivations/3d_electrostatic.md` and `proofs/electrostatic.py`
//! (Section 6 of `proofs/equations.tex`) for the full derivation.

mod error;
mod grid;
pub mod mesher;
mod problem;
mod results;
pub mod scene;
mod solution;
mod solve2d;
mod solver;
pub mod worker;

pub use error::ElectrostaticError;
pub use grid::{Axis2d, CoordSystem2d, EdgeSpec, Grid2d};
pub use mesher::{
    DiscreteScene2d, Limit2d, MeshReport2d, Meshed2d, Mesher2d, Refinement2d, Region2d,
};
pub use problem::{OuterBoundary, Problem2d};
pub use results::{CapacitanceMatrix, SceneSolver, TemParameters, solve_tem};
pub use scene::{
    Aabb2d, ContinuousScene2d, CsgOp2d, Material2d, MaterialId, MaterialVisual, NetId,
    RemoveTarget, SceneId, Shape2d, ShapeId,
};
pub use solution::Solution2d;
pub use solve2d::{RunningSolve2d, Solve2d, TemResults2d};
pub use solver::{FactorizedSolver, solve};
pub use worker::{
    BackgroundSolve, ProfiledSolveOutput, SolveJob, SolveOutput, SolveProfile, WorkerMemory,
    WorkerScopeMemory, WorkerSpan, WorkerSpanKind,
};

/// Vacuum permittivity $\varepsilon_0$ in $\mathrm{F/m}$ (CODATA 2018 / SI exact).
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;

/// Speed of light in vacuum $c_0$ in $\mathrm{m/s}$ (SI exact).
pub const C_0: f64 = 299_792_458.0;

/// Vacuum permeability $\mu_0 = 1 / (\varepsilon_0 c_0^2)$ in $\mathrm{H/m}$.
pub const MU_0: f64 = 1.0 / (EPSILON_0 * C_0 * C_0);
