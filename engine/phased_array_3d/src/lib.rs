//! Arrays of patches on a board whose beam is steered by the phase of each: the config, its simulation in 3D, and the
//! results. Its page is in `page_antenna`.
//!
//! Pipeline:
//! ```text
//! PhasedArrayConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► PhasedArrayResults
//! ```

pub mod config;
pub mod results;
pub mod runner;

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
