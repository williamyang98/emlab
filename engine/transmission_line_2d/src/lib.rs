//! The 2D solver for PCB lines, built on [`electrostatic_2d`].
//!
//! ```text
//! LineConfig ──► Line2d ──► ContinuousScene2d ──► Mesher2d ──► DiscreteScene2d ──► Solve2d ──► LineResults2d
//!                      └──► PlanarLine ──► HatchEffect ──────────────────────────────────────────┘
//! ```
//!
//! The second row is only for hatched planes, which a cut through the line can't show. The cut is solved with solid
//! planes, and [`planar_mom`] says what the hatches change.
//!
//! @design(solver/transmission_line#what-each-solver-gives)

mod hatched;
mod line;
mod numbers;
mod search;

pub use electrostatic_2d::TemResults2d;
pub use hatched::{LineResults2d, tem_with_hatches, with_hatches};
pub use line::Line2d;
pub use numbers::LineNumbers;
pub use line_design::*;
pub use planar_mom::{
    HatchEffect, HatchPictures, ModeFactors, ModePictures, PlanarHatch, PlanarLayer, PlanarLine, PlanarMode,
    PlanarSolve, SheetPicture, SheetPlace,
};
