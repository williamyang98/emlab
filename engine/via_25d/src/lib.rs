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
pub mod circuit;
pub mod config;
pub mod effects;
pub mod optimiser;
pub mod parallel_plate;
pub mod results;
pub mod runner;
pub mod slices;
pub mod working;

pub use cascade::{
    Abcd, CascadeElement, FeedSegment, LayerCapacitance, PulseResponse, StubCascade, TraceCopper, ViaNetworkModel,
};
pub use circuit::{ViaField, ViaPart, ViaPartKind};
pub use config::Via25dConfig;
pub use effects::{
    GUIDE_STEP, PartEffect, PartGuide, RunningPartGuide, SizeEffect, TdrChange, TdrPlace, ViaEffects, measure_effects,
    sizes_with_effects,
};
pub use optimiser::{StartingOptimiser, optimise_via_25d, start_optimiser};
pub use parallel_plate::ParallelPlateCavity;
pub use results::{SolvedSlice2d, SolvedVia25d, Via25dResults};
pub use runner::{RunningVia25d, run_sync, solve_sync};
pub use working::{PartWorking, RunningTraceField, trace_field};

/// Lets Web Workers run this crate's jobs, and those of `via_design`.
pub fn register_jobs() {
    via_design::register_jobs();
    job_pool::register::<runner::SolveCut>();
    job_pool::register::<effects::MeasureParts>();
    job_pool::register::<optimiser::StartOptimiser>();
}

pub use via_design::{
    FeedEnd, PortVoltages, SParamResult, TdrResult, ViaConfig, ViaImpedanceResult, ViaOptimiseSpec,
    ViaOptimiseStatus, ViaOptimiser, ViaPreset, ViaSearchParam, ViaSolver, s11_limit_ghz,
};
