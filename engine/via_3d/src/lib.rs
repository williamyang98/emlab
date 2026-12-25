//! 3D PCB via design descriptor, FDTD simulation pipeline, parametric search, and joint TDR optimiser.
//! Its page in the workbench is in `page_via`.
//!
//! The pipeline operates directly on `ec_fdtd_3d`'s stable types:
//!
//! ```text
//! ViaConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► ViaResults
//! ```

pub mod optimiser;
pub mod results;
pub mod runner;

pub use via_design::{
    Annotation, Axis, Backdrill, BoardSide, CoplanarPour, CoreVoltageLeg, Dimension,
    FEED_WIDTH_TOLERANCE_OHMS, Features, Feed, FeedEnd, FeedLine, FeedSizing, FeedSolution,
    FenceLayout, FenceMeshing, FencePitch, GroundViaObstacles, GroundViaSpec,
    LINE_CELLS_PER_WAVELENGTH, MIN_COPPER_CLEARANCE_M, Measure, Part, PortVoltages,
    PreviewDimension, PreviewLabel, PreviewSolid, ReturnViaRing, RingAngles,
    SQUARE_VIA_EQUIVALENT_RADIUS, SParamResult, Step, StitchingFence, TdrResult, TraceWidth,
    TransitionMarker, VOLTAGE_PATHS, ViaConfig, ViaImpedanceResult, ViaKind, ViaPreset, ViaPreview,
    ViaResults, ViaSearchParam, ViaSearchTarget, ViaShape, ViaSpan, ViaStub, ViaTopology, ZMap,
    ZStretch, config, feed2d, preset, preview, s11_limit_ghz, search,
};

pub use optimiser::{
    PreparingOptimiser, ViaOptimiseMetrics, ViaOptimiseOutcome, ViaOptimisePhase, ViaOptimisePoint,
    ViaOptimiseSpec, ViaOptimiseStage, ViaOptimiseStatus, ViaOptimiseVar, ViaOptimiser, optimise_via_fdtd,
};
pub use runner::{BakedCoaxProbes, BakedViaPorts, ViaProbeSet, ViaSimulation, simulate_via};

/// Lets Web Workers run this crate's jobs, and those of `via_25d` and `via_design`.
pub fn register_jobs() {
    via_25d::register_jobs();
    job_pool::register::<optimiser::PrepareOptimiser>();
}
