//! The impedance along a trace of a board, from its [`TraceFeatures`](pcb_features::TraceFeatures).
//!
//! 1. [`TracePlan`] splits them into places to solve: 2D cuts along the lines, a 2.5D model for each via, and what loads
//!    the trace beside them.
//! 2. [`TracePlan::solve_segment`] and [`TracePlan::solve_lumped`] solve one place each. [`TraceAnalysis`] solves them all,
//!    on this thread or in the background.
//!    With a [tolerance](pcb_features::TraceConfig::tolerance), it first gives everything beside the trace a score, and ignores what
//!    hardly matters. See [`score`].
//! 3. [`TracePlan::cascade`] joins them into [`TraceProfileResults`], with the S-parameters and the TDR.
//!
//! `pcb_3d` simulates the same trace in one go instead.

pub mod analysis;
mod barrel;
mod cascade;
pub mod config;
pub mod cross_section;
mod dense;
pub mod error;
mod jobs;
mod patches;
pub mod plan;
pub mod plane_gaps;
pub mod results;
pub mod score;
pub mod solved;
pub mod stubs;
pub mod via_plan;

pub use analysis::{TraceAnalysis, analyze_trace_differential, analyze_trace_single_ended};
pub use config::{CrossSectionConfig, ProfileConfig};
pub use cross_section::{
    CachedSliceImpedance, CrossSectionPlan, CutScene, SliceCache, SliceResult, SolvedSliceInspector, solve_cross_section,
};
pub use error::ImpedanceError;
pub use jobs::{PlanTrace, register_jobs};
pub use plan::{LumpedKind, LumpedPlan, TracePlan, TraceSegment};
pub use plane_gaps::PlaneGapResult;
pub use results::{BorrowedGround, SectionPart, TraceProfileResults, TraceSection, ViaJumpResult};
pub use score::{CutScore, PlanScores};
pub use solved::{SolvedLumped, SolvedSegment, SolvedVia};
pub use stubs::StubResult;
pub use via_25d::{ViaField, ViaPart, ViaPartKind};
pub use via_plan::{ViaJumpPlan, ViaLayerPlan};
