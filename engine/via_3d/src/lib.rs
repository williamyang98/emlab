//! 3D PCB via design descriptor, FDTD simulation pipeline, parametric search, joint TDR optimiser,
//! and (with the `ui` feature) the interactive [`Via3dPage`] workbench page.
//!
//! The pipeline operates directly on `ec_fdtd_3d`'s stable types:
//!
//! ```text
//! ViaConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► ViaResults
//! ```

pub mod config;
pub mod feed2d;
pub mod preset;
pub mod preview;
pub mod optimiser;
pub mod results;
pub mod runner;
pub mod search;

#[cfg(feature = "ui")]
mod ring_drag;
#[cfg(feature = "ui")]
pub mod page;
#[cfg(feature = "ui")]
pub mod preview3d;

pub use config::{
    Backdrill, BoardSide, CoplanarPour, Feed, FeedEnd, FeedLine, GroundViaSpec,
    LINE_CELLS_PER_WAVELENGTH, MIN_COPPER_CLEARANCE_M, ReturnViaRing, RingAngles,
    CoreVoltageLeg, SQUARE_VIA_EQUIVALENT_RADIUS, TraceWidth, TransitionMarker, VOLTAGE_PATHS, ViaConfig, ViaKind,
    FenceLayout, FenceMeshing, FencePitch, StitchingFence, ViaShape, ViaSpan, ViaStub, ViaTopology,
};
pub use preview::{
    Annotation, Axis, Dimension, Features, Measure, Part, PreviewDimension, PreviewLabel, PreviewSolid, Step, ViaPreview, ZMap,
    ZStretch,
};
pub use preset::ViaPreset;
pub use feed2d::{FEED_WIDTH_TOLERANCE_OHMS, FeedSizing, FeedSolution};
pub use optimiser::{
    ViaOptimiseMetrics, ViaOptimiseOutcome, ViaOptimisePhase, ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStage,
    ViaOptimiseStatus, ViaOptimiseVar, ViaOptimiser, optimise_via_fdtd, s11_limit_ghz,
};
pub use results::{
    PortVoltages, SParamResult, TdrResult, ViaImpedanceResult,
    ViaResults,
};
pub use runner::{BakedCoaxProbes, BakedViaPorts, ViaProbeSet, ViaSimulation, simulate_via};
pub use search::{ViaSearchParam, ViaSearchTarget};

#[cfg(feature = "ui")]
pub use page::{
    CALCULATOR_TAB, LIVE_SUMMARY_TAB, OPTIMISER_TAB, PLOTS_TAB, SEARCH_TAB, VIA_DESIGN_VIEW,
    Via3dDriver, Via3dPage,
};
