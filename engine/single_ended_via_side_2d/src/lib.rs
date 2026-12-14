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

pub use config::{InductanceModel, SingleEndedVia2dConfig, ViaLayerKind, ViaStackLayer};
#[cfg(feature = "ui")]
pub use page::SingleEndedVia2dPage;
pub use results::SingleEndedVia2dResults;
pub use runner::{SingleEndedVia2dRunner, run_sync};
