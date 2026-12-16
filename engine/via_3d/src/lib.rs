//! 3D PCB via design descriptor, FDTD simulation pipeline, parametric search, joint TDR optimiser,
//! and (with the `ui` feature) the interactive [`Via3dPage`] workbench page.
//!
//! The pipeline operates directly on `ec_fdtd_3d`'s stable types:
//!
//! ```text
//! ViaConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► ViaResults
//! ```

pub mod config;
pub mod optimiser;
pub mod results;
pub mod runner;
pub mod search;

#[cfg(feature = "ui")]
pub mod diagram;
#[cfg(feature = "ui")]
pub mod page;

pub use config::{
    LINE_CELLS_PER_WAVELENGTH, StitchingCage, TraceWidth, TransitionMarker, VOLTAGE_PATHS,
    ViaConfig, ViaTopology,
};
pub use optimiser::{
    ViaOptimiseMetrics, ViaOptimiseOutcome, ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStage,
    ViaOptimiseStatus, ViaOptimiseVar, ViaOptimiser, optimise_via_fdtd, s11_limit_ghz,
};
pub use results::{
    PortVoltages, SParamResult, TdrRegionStats, TdrResult, ViaImpedanceResult, ViaMeshSummary,
    ViaResults,
};
pub use runner::{BakedCoaxProbes, BakedViaPorts, ViaProbeSet, ViaSimulation, simulate_via};
pub use search::{
    DomainSpace, FrequencyEval, Monotonicity, SearchStatus, ViaAnalyticalSolve, ViaSearchParam,
    ViaSearchPoint, ViaSearchSpec, ViaSearchTarget, WeightedBinarySearch, build_via_fdtd_search,
    parametric_search_via_fdtd, solve_via_analytical,
};

#[cfg(feature = "ui")]
pub use page::{
    CALCULATOR_TAB, LIVE_SUMMARY_TAB, OPTIMISER_TAB, PLOTS_TAB, SEARCH_TAB, VIA_DESIGN_VIEW,
    Via3dDriver, Via3dPage,
};
