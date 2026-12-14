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
pub mod search;

#[cfg(feature = "ui")]
pub mod page;

pub use config::{
    CoplanarGuard, CoupledExcitationMode, GuardStitchingVias, LINE_CELLS_PER_WAVELENGTH,
    LineAnalytics, SignalTopology, StackZLevels, TransmissionLineConfig,
};
pub use pcb_stackup::{
    CopperRole, CopperWeight, DielectricKind, DielectricPreset, DielectricSummary, LengthUnit,
    PcbStackup, StackupLayer, StackupLayerKind,
};
pub use results::{
    CoupledLineResult, LineMeshSummary, LineResultKind, SingleEndedLineResult,
    TransmissionLineResults,
};
pub use runner::{
    TransmissionLineProbeSet, TransmissionLineSimulation, simulate_transmission_line,
};
pub use search::{
    AnalyticalSolveResult, DomainSpace, FrequencyEval, Monotonicity, ParametricSearchSpec,
    SearchParam, SearchPoint, SearchStatus, SearchTarget, WeightedBinarySearch, build_fdtd_search,
    parametric_search_fdtd, solve_analytical,
};

#[cfg(feature = "ui")]
pub use page::{
    CONTROLS_TAB, LIVE_SUMMARY_TAB, METRICS_TAB, PLOTS_TAB, SEARCH_TAB, STACKUP_DIAGRAM_TAB,
    TRANSMISSION_LINE_VIEW, TransmissionLine3dDriver, TransmissionLine3dPage,
};
