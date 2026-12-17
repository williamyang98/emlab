//! Composable 2D PCB transmission-line solver built on [`electrostatic_2d`], [`pcb_stackup`],
//! and [`rf_math`].
//!
//! Pipeline:
//! ```text
//! TransmissionLine2dConfig ──► ContinuousScene2d ──► Mesher2d ──► DiscreteScene2d ──► Solve2d ──► TemResults2d
//! ```

pub mod config;
#[cfg(feature = "ui")]
pub mod page;
mod preset;
pub mod runner;
mod search;

pub use config::{
    Broadside2d, CoplanarGuard2d, SignalTopology2d, StackYLevels, TraceEtch, TransmissionLine2dConfig,
};
#[cfg(feature = "ui")]
pub use page::TransmissionLine2dPage;
pub use electrostatic_2d::TemResults2d;
pub use preset::LinePreset;
pub use runner::run_sync;
