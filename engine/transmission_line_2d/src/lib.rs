//! The 2D solver for PCB lines, built on [`electrostatic_2d`].
//!
//! ```text
//! LineConfig ──► Line2d ──► ContinuousScene2d ──► Mesher2d ──► DiscreteScene2d ──► Solve2d ──► TemResults2d
//! ```

mod line;
#[cfg(feature = "ui")]
pub mod page;
mod search;

pub use electrostatic_2d::TemResults2d;
pub use line::Line2d;
pub use line_design::*;
#[cfg(feature = "ui")]
pub use page::TransmissionLine2dPage;
