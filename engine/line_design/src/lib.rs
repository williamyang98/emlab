//! [`LineConfig`]: the design of a straight PCB line, for the 2D and the 3D solver.
//!
//! It knows its shape, what is valid, the textbook formulas and what a search can change. It builds and solves nothing:
//! `transmission_line_2d` and `transmission_line_3d` do that, and say what they can't do.

mod changes;
mod config;
mod etch;
mod hatch;
mod loss;
mod preset;
mod search;
mod settings;

pub use config::{Broadside, CoplanarGuard, GuardStitchingVias, LineConfig, LineLevels, LineTopology};
pub use etch::TraceEtch;
pub use hatch::{HatchAngle, PlaneHatch};
pub use loss::validate_losses;
pub use preset::LinePreset;
pub use settings::{CoupledExcitationMode, Settings2d, Settings3d};

/// Relative permittivity of the FR-4 in the presets.
pub const FR4_EPSILON_R: f32 = 4.4;
