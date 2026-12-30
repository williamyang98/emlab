//! Finds what a signal meets on its way across a [`PcbBoard`](pcb_import::PcbBoard): the board goes in, and
//! [`TraceFeatures`] come out.
//!
//! 1. [`TraceConfig`] says which trace, over which ground, and what is asked of it.
//! 2. [`TraceSetup`] is the path of the trace or of the two of a pair, with its ports.
//! 3. [`TraceFeatures::find`] measures the lines, vias, pads, branches and gaps in the planes along it.
//!
//! Everything is public and can be saved as JSON, so a script can change what was found, or make it without a board file.
//! No solver is known here. `pcb_impedance` and `pcb_3d` solve the features, each in its own way.

pub mod cut;
pub mod error;
pub mod features;
mod net_graph;
pub mod path;
pub mod plane_gaps;
pub mod reference;
pub mod setup;
pub mod stubs;
pub mod via;

pub use cut::{CopperPart, CutCopper, CutLayout, CutLine, SignalNets, SliceSignature, measure_cut};
pub use error::FeatureError;
pub use features::{LineFeature, TraceFeatures, WayFeature};
pub use path::{
    Branch, BranchPiece, PathCoverage, PathPad, TracePath, TracePathItem, TraceSpan, ViaJump, extract_path_between,
    extract_trace_path, net_pins,
};
pub use plane_gaps::PlaneGap;
pub use reference::{ReferenceNets, plane_nets, reference_nets};
pub use setup::{PortLead, TraceConfig, TracePort, TraceSetup};
pub use stubs::{StubFeature, StubKind};
pub use via::{ViaFeature, ViaLayer};
