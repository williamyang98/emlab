//! 2D planar microstrip patch phased array descriptor, FDTD simulation pipeline, and (with the
//! `ui` feature) the interactive [`PhasedArray3dPage`] workbench page.
//!
//! Pipeline:
//! ```text
//! PhasedArrayConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► PhasedArrayResults
//! ```

pub mod config;
pub mod results;
pub mod runner;

#[cfg(feature = "ui")]
pub mod page;

pub use config::{DEFAULT_RAMP_CYCLES, DEFAULT_TOTAL_CYCLES, PhasedArrayConfig};
pub use results::{
    MAX_RMS_ERROR_DB, PATTERN_FLOOR_DB, PhasedArrayResults, analytical_cut_dbi, analytical_cuts,
    analytical_planar_pattern_linear,
};
pub use rf_math::ArrayTaper;
pub use runner::{
    CUT_SAMPLES, FeedDrive, PhasedArrayProbeSet, PhasedArraySimulation, SPHERE_N_PHI,
    SPHERE_N_THETA, simulate_phased_array,
};

#[cfg(feature = "ui")]
pub use page::{
    CONTROLS_TAB, LIVE_STEERING_TAB, METRICS_TAB, PATTERN_TAB, PHASED_ARRAY_VIEW,
    PhasedArray3dDriver, PhasedArray3dPage,
};
