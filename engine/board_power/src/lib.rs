//! What happens to a board when current flows through it: the voltage drop, how the current spreads over planes and vias,
//! the power that is lost, how hot that makes the board, and which limits that breaks.
//!
//! ```text
//! PcbBoard + PowerConfig ──► electrical sheets ──► voltage, current ──► heat ──► temperature ──┐
//!                                    ▲                                                         │
//!                                    └────────── resistance of the warmer copper ◄─────────────┘
//! ```
//!
//! Current or voltage is put on [`Terminal`]s: pins such as `U4.29`, or places on the copper. All copper that they
//! connect to is solved, on every layer, with [`sheet_25d`].
//!
//! @design(board_power)

mod config;
mod copper;
mod electrical;
mod heat;
mod jobs;
mod network;
mod results;
mod run;

pub use config::{Drive, HeatConfig, HeatSource, Limits, Place, PowerConfig, SeriesPart, Terminal};
pub use jobs::{AnalyzePower, register_jobs};
pub use network::{JoinedBy, Resistor, Resistors};
pub use results::{
    HeatResults, Hottest, LayerMap, PartResult, PowerResults, Problem, TemperatureMap, TerminalResult, ViaResult,
    ViaStretch,
};
pub use run::analyze;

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
    Solver(#[from] sheet_25d::SheetError),
}
