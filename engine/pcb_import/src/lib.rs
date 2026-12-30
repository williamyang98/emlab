//! Reads the files of a circuit board into a [`PcbBoard`]: its stackup, the copper on each layer as exact 2D shapes, its
//! drills and its nets.
//!
//! KiCad boards, Gerber and drill files, JSON manifests and scripts all make the same [`PcbBoard`], so what uses one
//! doesn't know where it came from. Another format needs a function that returns one, and a place in [`files`].
//!
//! Nothing here knows what a trace is good for. `pcb_features` finds what a signal meets on its way, and the solvers are
//! in the crates above it.

mod aperture_macro;
pub mod board;
pub mod connectivity;
pub mod error;
pub mod excellon;
pub mod files;
pub mod gbrjob;
pub mod geometry;
pub mod gerber;
pub mod kicad;
pub mod triangulate;

pub use board::{CopperLayer, DrillHole, ImportProblem, MissingPart, PcbBoard, PortSpec, SourceFileInfo};
pub use connectivity::infer_missing_nets;
pub use error::PcbImportError;
pub use excellon::{DrillHit, ParsedDrillFile, parse_excellon};
pub use files::{BadFiles, PickedFile, load_board_dir, load_board_files, load_gerber_dir};
pub use gbrjob::{ParsedGbrJob, load_gerber_bundle, parse_gbrjob};
pub use geometry::{CopperFeature, CopperShape, CutInterval, FeatureRole, Polarity};
pub use gerber::{GerberFileFunction, Outline, ParsedGerber, parse_gerber};
pub use kicad::load_kicad_pcb;
