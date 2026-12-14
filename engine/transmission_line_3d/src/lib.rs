//! Composable 3D PCB transmission-line descriptor, FDTD simulation pipeline, and (with the `ui`
//! feature) the interactive [`TransmissionLine3dPage`] workbench page.
//!
//! Supports microstrip, embedded microstrip, symmetric & offset stripline, single-ended and
//! edge-coupled differential pairs, and optional coplanar ground/guard traces with periodic
//! stitching vias — all sharing one pipeline on `ec_fdtd_3d`'s stable types:
//!
//! ```text
//! TransmissionLineConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► TransmissionLineResults
//! ```

pub mod config;
pub mod results;
pub mod runner;

#[cfg(feature = "ui")]
pub mod page;

pub use config::{
    CoplanarGuard, CoupledExcitationMode, DielectricLayer, GuardStitchingVias,
    LINE_CELLS_PER_WAVELENGTH, LineAnalytics, SignalTopology, StackupKind, TransmissionLineConfig,
};
pub use results::{
    CoupledLineResult, LineMeshSummary, LineResultKind, SingleEndedLineResult,
    TransmissionLineResults,
};
pub use runner::{
    TransmissionLineProbeSet, TransmissionLineSimulation, simulate_transmission_line,
};

#[cfg(feature = "ui")]
pub use page::{
    CONTROLS_TAB, LIVE_SUMMARY_TAB, METRICS_TAB, PLOTS_TAB, TRANSMISSION_LINE_VIEW,
    TransmissionLine3dDriver, TransmissionLine3dPage,
};
