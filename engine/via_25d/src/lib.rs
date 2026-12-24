//! Fast 2.5D hybrid electrostatic + cascaded ABCD solver for PCB vias.
//!
//! Shares [`via_design::ViaConfig`], [`via_design::ViaPreset`], and [`via_design::TdrResult`] /
//! [`via_design::SParamResult`] with `via_3d`, combining:
//! - 2D feed line cross-sections (`via_design::feed2d`),
//! - Cartesian `(x, y)` Top Core & Antipad electrostatic slices,
//! - Cylindrical `(r, z)` axisymmetric Side electrostatic slice with per-layer excess capacitance
//!   de-embedding,
//! - 2-port ABCD microwave cascade (including open-ended stubs and parallel-plate $Z_{\text{pp}}$)
//!   + synthetic Gaussian-pulse TDR.
//!
//! Design overview: @design(via_25d_solver).

pub mod cascade;
pub mod config;
pub mod optimiser;
pub mod parallel_plate;
pub mod results;
pub mod runner;
pub mod search;
pub mod slices;

#[cfg(feature = "ui")]
pub mod page;

pub use cascade::{Abcd, CascadeElement, FeedSegment, PulseResponse, StubCascade, ViaNetworkModel};
pub use config::Via25dConfig;
pub use optimiser::{
    Via25dOptimiseMetrics, Via25dOptimisePoint, Via25dOptimiseSpec, Via25dOptimiseStage,
    Via25dOptimiser, optimise_via_25d, warm_start_via_3d,
};
pub use parallel_plate::ParallelPlateCavity;
pub use results::{SolvedSlice2d, SolvedVia25d, Via25dResults};
pub use runner::{RunningVia25d, run_sync, solve_sync};

/// Lets Web Workers run this crate's jobs, and those of `via_design`.
pub fn register_jobs() {
    via_design::register_jobs();
    job_pool::register::<runner::SolveCut>();
}

pub use via_design::{
    PortVoltages, SParamResult, TdrResult, ViaConfig, ViaImpedanceResult, ViaOptimiseStatus,
    ViaOptimiseVar, ViaPreset, ViaSearchParam, ViaSearchTarget, s11_limit_ghz,
};

#[cfg(feature = "ui")]
pub use page::Via25dPage;
