//! Shared PCB via geometry, presets, 2D feed solver, optimiser, 3D preview widget, and reusable calculator UI.

mod changes;
pub mod config;
pub mod feed2d;
mod kept;
pub mod measurements;
pub mod optimiser;
pub mod preset;
pub mod preview;
pub mod results;
pub mod search;

#[cfg(feature = "ui")]
mod ring_drag;
#[cfg(feature = "ui")]
pub mod preview3d;
#[cfg(feature = "ui")]
pub mod ui;

pub use config::{
    AntipadShape, Backdrill, BoardSide, CoplanarPour, CoreVoltageLeg, Feed, FeedEnd, FeedLine, FenceLayout,
    FenceMeshing, FencePitch, GroundViaObstacles, GroundViaSpec, LINE_CELLS_PER_WAVELENGTH,
    MIN_COPPER_CLEARANCE_M, POUR_PAD_GAP_M, ReturnViaRing, RingAngles, SQUARE_VIA_EQUIVALENT_RADIUS,
    StitchingFence, TraceWidth, TransitionMarker, VOLTAGE_PATHS, ViaConfig, ViaKind, ViaLayer, ViaShape,
    ViaSpan, ViaStub, ViaTopology,
};
pub use feed2d::{FEED_WIDTH_TOLERANCE_OHMS, FeedSizing, FeedSolution, KnownFeeds, feed_key, forget_solutions};
pub use measurements::{ComparedRun, ViaMeasurements, ViaPlot, ViaReading, ViaSolver};
pub use optimiser::{
    FirstRuns, OptimisedResults, ViaOptimiseMetrics, ViaOptimiseOutcome, ViaOptimisePhase, ViaOptimisePoint,
    ViaOptimiseSpec, ViaOptimiseStage, ViaOptimiseStatus, ViaOptimiseVar, ViaOptimiser,
};
pub use preset::ViaPreset;
pub use design_preview::{Axis, Features, Measure, Part as PreviewPart, Size as PreviewSize, Step, ZMap, ZStretch};
pub use preview::{Annotation, Dimension, Part, PreviewDimension, PreviewLabel, PreviewSolid, ViaPreview};
pub use results::{
    PortVoltages, SParamResult, TdrResult, ViaImpedanceResult, ViaResults, s11_limit_ghz,
};
pub use search::ViaSearchParam;

/// Lets Web Workers run this crate's jobs.
pub fn register_jobs() {
    job_pool::register::<feed2d::SolveFeed>();
}
