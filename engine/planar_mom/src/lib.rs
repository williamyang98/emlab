//! What hatched planes do to a line, with a planar method of moments (MoM): all copper is flat sheets between flat
//! layers, and only the copper has unknowns. Conjugate gradients solve for them, with FFTs in each round.
//!
//! ```text
//! PlanarLine ──► one period of the hatch, as cells ──► charge ──► capacitance ──┐
//!                                                  └──► current ─► inductance ──┼──► HatchEffect
//!                                       both, at the surface ─► thickness and loss ─┘
//! ```
//!
//! A hatch repeats along the line, so one period of it is enough. It is much finer than the wave, so the charge and the
//! current can be solved on their own, without a frequency. Only the copper has unknowns: what is between the sheets is
//! known for each wavelength of the pattern, and an FFT gets there and back.
//!
//! The thickness of the copper is a correction on top, from the fields at its surface, and so is its loss. The sides of
//! traces have no slope. That matters little for how the line *changes* with a hatch, which is what this gives:
//! `transmission_line_2d` applies it to its result for solid planes.
//!
//! The effect also keeps the charge and the current that it comes from, as [`HatchPictures`].
//!
//! @design(solver/planar_mom)

mod current;
mod fft;
mod grid;
mod layers;
mod line;
mod parts;
mod pictures;
mod solve;
mod surface;

pub use line::{HatchEffect, ModeFactors, PlanarHatch, PlanarLayer, PlanarLine, PlanarMatrices, Strip};
pub use parts::{HatchPart, HatchPartOutput};
pub use pictures::{HatchPictures, ModePictures, PlanarMode, PlanarSolve, SheetPicture, SheetPlace};
