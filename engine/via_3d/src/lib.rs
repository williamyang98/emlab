//! 3D PCB via design descriptor, FDTD simulation pipeline, and the joint TDR optimiser on it.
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
    LINE_CELLS_PER_WAVELENGTH, MIN_COPPER_CLEARANCE_M, Measure, POUR_PAD_GAP_M, Part, PortVoltages,
    PreviewDimension, PreviewLabel, PreviewSolid, ReturnViaRing, RingAngles,
    SQUARE_VIA_EQUIVALENT_RADIUS, SParamResult, Step, StitchingFence, TdrResult, TraceWidth,
    TransitionMarker, VOLTAGE_PATHS, ViaConfig, ViaImpedanceResult, ViaKind, ViaLayer, ViaOptimiseMetrics,
    ViaOptimiseOutcome, ViaOptimisePhase, ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStage, ViaOptimiseStatus,
    ViaOptimiseVar, ViaOptimiser, ViaPreset, ViaPreview,
    ViaResults, ViaSearchParam, ViaSearchTarget, ViaShape, ViaSolver, ViaSpan, ViaStub, ViaTopology, ZMap,
    ZStretch, config, feed2d, preset, preview, s11_limit_ghz, search,
};

pub use optimiser::optimise_via_fdtd;
pub use runner::{BakedCoaxProbes, BakedViaPorts, ViaProbeSet, ViaSimulation, simulate_via};

/// Lets Web Workers run the jobs of `via_25d` and `via_design`. This crate has none of its own.
pub fn register_jobs() {
    via_25d::register_jobs();
}
