//! The 3D solver for PCB lines, built on [`ec_fdtd_3d`], and (with the `ui` feature) its page.
//!
//! Lines are microstrips, buried ones and striplines, single or in pairs, with coplanar guards and stitching vias.
//!
//! ```text
//! LineConfig ──► Line3d ──► ContinuousScene ──► Mesher ──► DiscreteScene ──► Simulation ──► TransmissionLineResults
//! ```

mod line;
pub mod results;
pub mod runner;
mod search;

#[cfg(feature = "ui")]
pub mod page;

pub use line::{LAUNCH_HEIGHTS, LINE_CELLS_PER_WAVELENGTH, Line3d, RunSettings, line_f_max_hz};
pub use line_design::*;
pub use results::{
    CoupledLineResult, LineResultKind, SingleEndedLineResult,
    TransmissionLineResults,
};
pub use runner::{
    TransmissionLineProbeSet, TransmissionLineSimulation, simulate_transmission_line,
};

#[cfg(feature = "ui")]
pub use page::{
    CALCULATOR_TAB, LIVE_SUMMARY_TAB, PLOTS_TAB, SEARCH_TAB, TRANSMISSION_LINE_VIEW,
    TransmissionLine3dDriver, TransmissionLine3dPage,
};
