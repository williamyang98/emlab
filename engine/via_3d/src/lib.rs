//! 3D PCB via design descriptor, FDTD simulation pipeline, and (with the `ui` feature) the
//! interactive [`Via3dPage`] workbench page.
//!
//! The pipeline operates directly on `ec_fdtd_3d`'s stable types:
//!
//! ```text
//! ViaConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► ViaResults
//! ```
//!
//! - [`ViaConfig`] owns validation, analytical reference models, `ContinuousScene` construction,
//!   and `Mesher` configuration.
//! - [`ViaSimulation`] bakes a [`DiscreteScene`](ec_fdtd_3d::DiscreteScene) into a
//!   [`Simulation`](ec_fdtd_3d::simulation::Simulation), drives port 1 with a broadband Gaussian
//!   pulse, and supports both headless [`run_to_completion`](ViaSimulation::run_to_completion)
//!   (for tests) and non-blocking frame-by-frame stepping (for the `egui` / WebGPU page).
//! - [`ViaResults`] holds port voltages, port-1 TDR along the full path, two-plane core
//!   impedance `Z0(f)` (when core probes are present), and 2-port S-parameters.

pub mod config;
pub mod results;
pub mod runner;

#[cfg(feature = "ui")]
pub mod page;

pub use config::{
    LINE_CELLS_PER_WAVELENGTH, StitchingCage, TraceWidth, TransitionMarker, VOLTAGE_PATHS,
    ViaConfig,
};
pub use results::{
    PortVoltages, SParamResult, TdrResult, ViaImpedanceResult, ViaMeshSummary, ViaResults,
};
pub use runner::{ViaProbeSet, ViaSimulation, simulate_via};

#[cfg(feature = "ui")]
pub use page::{
    CONTROLS_TAB, LIVE_SUMMARY_TAB, METRICS_TAB, PLOTS_TAB, VIA_DESIGN_VIEW, Via3dDriver,
    Via3dPage,
};
