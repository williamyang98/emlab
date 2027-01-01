//! What happens to a board when current flows through it: the voltage drop, how the current spreads over planes and vias,
//! the power that is lost, how hot that makes the board, and which limits that breaks.
//!
//! ```text
//! PcbBoard + PowerConfig ──► BoardScene ──► mesh, solve ──► PowerResults
//!                                           electrothermal_25d
//! ```
//!
//! Current or voltage is put on [`Terminal`]s: pins such as `U4.29`, or places on the copper. All copper that they
//! connect to is solved, on every layer. This knows boards, pins and limits, and [`electrothermal_25d`] knows how current
//! and heat flow. [`analyze`] does all steps at once.
//!
//! @design(board_power)

mod config;
mod jobs;
mod results;
mod run;
mod scene;

pub use config::{HeatConfig, HeatSource, Limits, Place, PowerConfig, SeriesPart, Terminal};
pub use electrothermal_25d::{Drive, JoinedBy, Resistor, Resistors, SheetMap};
pub use jobs::{AnalyzePower, register_jobs};
pub use results::{
    HeatResults, Hottest, LayerMap, PartResult, PowerResults, Problem, TemperatureMap, TerminalResult, ViaResult,
    ViaStretch,
};
pub use run::analyze;
pub use scene::BoardScene;

use electrothermal_25d::ElectrothermalError;

/// Why a board can't be analysed.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum PowerError {
    #[error("invalid settings: {0}")]
    InvalidConfig(String),

    #[error("'{0}' isn't on any copper of the board")]
    NotOnCopper(String),

    #[error(
        "the current into '{terminal}' can't get back out: {excess_a:.3} A is left over. Hold a terminal that it is \
         connected to at a voltage, or take out as much as goes in"
    )]
    NoWayBack { terminal: String, excess_a: f64 },

    #[error("the solver failed: {0}")]
    Solver(ElectrothermalError),
}

impl From<ElectrothermalError> for PowerError {
    fn from(error: ElectrothermalError) -> Self {
        match error {
            ElectrothermalError::InvalidPoint(reason) => Self::InvalidConfig(reason),
            ElectrothermalError::NotOnCopper(place) => Self::NotOnCopper(place),
            ElectrothermalError::Unbalanced { terminal, excess_a } => Self::NoWayBack { terminal, excess_a },
            other => Self::Solver(other),
        }
    }
}
