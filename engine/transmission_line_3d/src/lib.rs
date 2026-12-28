//! The 3D solver for PCB lines, built on [`ec_fdtd_3d`].
//!
//! Lines are microstrips, buried ones and striplines, single or in pairs, with coplanar guards and stitching vias.
//! Their planes can be hatched.
//!
//! ```text
//! LineConfig ──► Line3d ──► ContinuousScene ──► Mesher ──► DiscreteScene ──► Simulation ──► TransmissionLineResults
//! ```

mod hatch;
mod line;
mod preview;
pub mod results;
pub mod runner;

pub use line::{LAUNCH_HEIGHTS, LINE_CELLS_PER_WAVELENGTH, Line3d, RunSettings, line_f_max_hz};
pub use line_design::*;
pub use preview::{LineKind, LineNote, LinePart, LinePreview, LineSize};
pub use results::{
    CoupledLineResult, LineResultKind, ModeCurves, SingleEndedLineResult,
    TransmissionLineResults,
};
pub use runner::{
    TransmissionLineProbeSet, TransmissionLineSimulation, simulate_transmission_line,
};
