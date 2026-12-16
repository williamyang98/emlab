//! Axisymmetric 2D cylindrical side cross-section solver for a free-standing single-ended PCB via.
//!
//! Pipeline:
//! ```text
//! SingleEndedVia2dConfig ──► ContinuousScene2d (Cylindrical) ──► Mesher2d ──► DiscreteScene2d ──► BackgroundSolve ──► SingleEndedVia2dResults
//! ```

pub mod config;
#[cfg(feature = "ui")]
pub mod page;
pub mod results;
pub mod runner;
pub mod search;

pub use config::{InductanceModel, SingleEndedVia2dConfig, ViaCopperSpec};
#[cfg(feature = "ui")]
pub use page::SingleEndedVia2dPage;
pub use results::SingleEndedVia2dResults;
pub use runner::{SingleEndedVia2dRunner, run_meshed_sync, run_sync};
pub use search::{
    DomainSpace, Monotonicity, SearchStatus, ViaParametricSearchSpec, ViaSearchParam,
    ViaSearchPoint, ViaSearchTarget, WeightedBinarySearch, build_via_search,
    parametric_search_sync,
};
