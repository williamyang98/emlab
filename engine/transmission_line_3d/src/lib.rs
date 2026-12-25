//! Composable 3D PCB transmission-line descriptor, FDTD simulation pipeline, parametric search,
//! and (with the `ui` feature) the interactive [`TransmissionLine3dPage`] workbench page.
//!
//! Supports arbitrary ordered multi-layer PCB stackups (microstrip, embedded microstrip,
//! symmetric & offset stripline, 4/6-layer boards), single-ended and edge-coupled differential
//! pairs, and optional coplanar ground/guard traces with periodic stitching vias — all sharing
//! one pipeline on `ec_fdtd_3d`'s stable types:
//!
//! ```text
//! TransmissionLineConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► TransmissionLineResults
//! ```

pub mod config;
pub mod results;
pub mod runner;
mod search;

#[cfg(feature = "ui")]
pub mod page;

pub use config::{
    CoplanarGuard, CoupledExcitationMode, GuardStitchingVias, LAUNCH_HEIGHTS, LINE_CELLS_PER_WAVELENGTH,
    SignalTopology, StackZLevels, TransmissionLineConfig, line_f_max_hz,
};
pub use pcb_stackup::{
    CopperContent, CopperUnit, CopperWeight, DielectricKind, DielectricPreset, DielectricSummary,
    LengthUnit, PcbStackup, StackupLayer, StackupLayerKind,
};
pub use results::{
    CoupledLineResult, LineResultKind, SingleEndedLineResult,
    TransmissionLineResults,
};
pub use runner::{
    TransmissionLineProbeSet, TransmissionLineSimulation, simulate_transmission_line,
};

#[cfg(feature = "ui")]
pub use page::{
    CALCULATOR_TAB, LIVE_SUMMARY_TAB, PLOTS_TAB, SEARCH_TAB, TRANSMISSION_LINE_VIEW,
    TransmissionLine3dDriver, TransmissionLine3dPage,
};
