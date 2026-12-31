//! Finds what a signal meets on its way across a [`PcbBoard`](pcb_import::PcbBoard): the board goes in, and
//! [`TraceFeatures`] come out.
//!
//! 1. [`Elements`] are the pieces of the board: trace segments, pads, vias, planes and the openings in them. They don't
//!    depend on the trace.
//! 2. [`Patterns`] are elements that belong together by their shape, such as the two traces of a pair. They don't depend
//!    on the trace either.
//! 3. [`TraceConfig`] says which trace, over which ground, and what is asked of it.
//! 4. [`TraceSetup`] is the path of the trace or of the two of a pair, with its ports.
//! 5. [`Route`] is that way with all that the signal meets, in its order: bends, changes of width and layer, pads, branches
//!    and the openings that it crosses.
//! 6. [`TraceFeatures`] are made from it: the lines, vias, stubs and gaps in the planes, ready to be solved.
//! 7. [`Structures`] say which elements each of those was made from, and which copper of the signal none of them has.
//! 8. [`Ignored`] is what a solver found to have too little effect. It stays in the features, with how much it would change.
//!
//! Everything is public and can be saved as JSON, so a script can change what was found, or make it without a board file.
//! No solver is known here. `pcb_impedance` and `pcb_3d` solve the features, each in its own way.

pub mod cut;
pub mod element_id;
pub mod elements;
pub mod error;
pub mod features;
pub mod ignored;
mod net_graph;
pub mod openings;
pub mod path;
pub mod patterns;
pub mod plane_gaps;
pub mod ports;
pub mod reference;
pub mod route;
pub mod setup;
pub mod structures;
pub mod stubs;
pub mod via;

pub use cut::{CopperPart, CutCopper, CutLayout, CutLine, CutPlace, SignalNets, SliceSignature, measure_cut};
pub use element_id::{ElementId, Source};
pub use elements::{AreaKind, CopperArea, ElementKind, Elements, NearMiss, PlaneAt, TraceSegment, Via, ViaPad};
pub use error::FeatureError;
pub use features::{LineFeature, TraceFeatures, WayFeature};
pub use ignored::{Ignored, IgnoredPart};
pub use openings::{Opening, OpeningName, Plane, PlaneName, Region};
pub use path::{
    Branch, BranchLoad, BranchPiece, PathCoverage, PathPad, TracePath, TracePathItem, TraceSpan, ViaJump, extract_path_between,
    extract_trace_path, net_pins,
};
pub use patterns::{ChosenBy, Pair, PairMiss, PairPart, PairStretch, Patterns};
pub use plane_gaps::{OpeningRole, OverOpening, PlaneGap};
pub use ports::{PortFit, PortLead, PortPlaces, PortStretch, TracePort};
pub use reference::{ReferenceNets, plane_nets, reference_nets};
pub use route::{Bend, Crossing, Met, Route, RouteEnd, RouteLeg, Stop, WidthChange};
pub use setup::{TraceConfig, TraceSetup};
pub use structures::{
    ElementUse, Part, PartRole, Rest, RestReason, Structure, StructureId, StructureKind, Structures,
};
pub use stubs::{StubFeature, StubKind};
pub use via::{ViaFeature, ViaLayer};
