//! Composable 2D PCB transmission-line solver built on [`electrostatic_2d`], [`pcb_stackup`],
//! and [`rf_math`].
//!
//! Pipeline:
//! ```text
//! TransmissionLine2dConfig ──► ContinuousScene2d ──► Mesher2d ──► DiscreteScene2d ──► BackgroundSolve ──► TransmissionLine2dResults
//! ```

pub mod config;
#[cfg(feature = "ui")]
pub mod page;
pub mod results;
pub mod runner;
pub mod search;

pub use config::{
    CoplanarGuard2d, LineAnalytics2d, SignalTopology2d, StackYLevels, TraceEtch,
    TransmissionLine2dConfig,
};
#[cfg(feature = "ui")]
pub use page::TransmissionLine2dPage;
pub use results::TransmissionLine2dResults;
pub use runner::{TransmissionLine2dRunner, run_meshed_sync, run_sync};
pub use search::{
    AnalyticalSolveResult2d, DomainSpace, Monotonicity, ParametricSearchSpec2d, SearchParam2d,
    SearchPoint2d, SearchStatus, SearchTarget2d, WeightedBinarySearch, build_2d_search,
    parametric_search_sync, solve_analytical_2d,
};
