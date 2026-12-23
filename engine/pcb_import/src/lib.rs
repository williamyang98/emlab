//! Canonical 2D-vector PCB board IR, JSON manifest I/O, trace-path extraction, and fast CPU
//! 2D cross-section + 2.5D via-jump impedance profiling.
//!
//! All board importers (Gerber/Excellon/`.gbrjob`, JSON manifests, and Python/KiCad builders)
//! lower into [`PcbBoard`]. Downstream solvers consume [`PcbBoard`] without knowing where the
//! geometry came from.

mod background;
pub mod board;
pub mod connectivity;
pub mod error;
pub mod excellon;
pub mod fdtd3d;
pub mod gbrjob;
pub mod geometry;
pub mod gerber;
pub mod highlight;
mod net_graph;
mod patches;
pub mod path;
pub mod plane_gaps;
pub mod profile;
pub mod reference;
pub mod slicer;
pub mod stubs;
pub mod trace_3d;
pub mod trace_setup;
pub mod triangulate;
mod via_parts;

#[cfg(feature = "ui")]
pub mod page;
#[cfg(feature = "ui")]
pub mod preview3d;

pub use board::{CopperLayer, DrillHole, ImportProblem, MissingPart, PcbBoard, PortSpec, SourceFileInfo};
pub use connectivity::infer_missing_nets;
pub use error::PcbImportError;
pub use excellon::{DrillHit, ParsedDrillFile, parse_excellon};
pub use fdtd3d::{BoardCrop3d, BoardFdtdPort, BoardFdtdScene, build_fdtd_scene};
pub use gbrjob::{BadFiles, ParsedGbrJob, PickedFile, load_board_files, load_gerber_bundle, load_gerber_dir, parse_gbrjob};
pub use geometry::{CopperFeature, CopperShape, CutInterval, FeatureRole, Polarity};
pub use gerber::{GerberFileFunction, ParsedGerber, parse_gerber};
pub use highlight::Highlight;
pub use path::{
    Branch, BranchPiece, PathCoverage, PathPad, TracePath, TracePathItem, TraceSpan, ViaJump, extract_path_between, extract_trace_path,
    net_pins,
};
pub use plane_gaps::PlaneGapResult;
pub use profile::{
    SectionPart, BesideKind, PlannedBeside, PlannedPart, PlannedStop, TraceAnalysis, TraceProfileResults, TraceSection, ViaJumpResult,
    analyze_trace_differential, analyze_trace_single_ended,
};
pub use reference::ReferenceNets;
pub use slicer::{
    CachedSliceImpedance, CrossSectionConfig, SignalNets, SliceCache, SliceLayout, SliceResult,
    SolvedSliceInspector, build_cross_section_scene, solve_cross_section,
    prepare_slice_for_inspector, solve_slice_for_inspector,
};

pub use stubs::StubResult;
pub use trace_3d::{Trace3dConfig, Trace3dResults, Trace3dScene, Trace3dSimulation, TdrDifference};
pub use via_parts::{ViaField, ViaPart, ViaPartKind};
pub use trace_setup::{PortLead, TracePort, TraceSetup};

#[cfg(feature = "ui")]
pub use page::PcbImportPage;
