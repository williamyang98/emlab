//! What happens to a board when current flows through it: the voltage drop, how the current spreads over planes and vias,
//! the power that is lost, how hot that makes the board, and which limits that breaks.
//!
//! ```text
//! PcbBoard + PowerConfig ──► BoardScene ──► mesh, solve ──► PowerResults
//!                                           electrothermal_25d
//! ```
//!
//! A [`Port`] is what is connected to the board: a supply, a load, or a probe between two places. It has two sides, each with
//! pins such as `U4.29` or places on the copper. All copper that they connect to is solved, on every layer. This knows
//! boards, pins and limits, and [`electrothermal_25d`] knows how current and heat flow. [`analyze`] does all steps at once.
//!
//! @design(analysis/board_power)

mod config;
mod jobs;
mod mesh;
mod port;
mod results;
mod run;
mod scene;
mod summary;

pub use config::{HeatConfig, HeatSource, Limits, Place, PowerConfig, SeriesPart};
pub use electrothermal_25d::{Drive, Grid, HeatSheet, JoinedBy, Method, MethodChoice, Resistor, Resistors, SheetMap, Side, SolvedBy, Unknowns, Way};
pub use jobs::{AnalyzePower, MeshPower, register_jobs};
pub use mesh::{Gap, HeatLayer, HeatNetwork, PowerMesh, mesh};
pub use port::Port;
pub use results::{
    Feed, HeatResults, Hottest, LayerMap, PartResult, PinResult, PortResult, PowerResults, Problem, SideResult, TemperatureMap,
    ViaResult, ViaStretch,
};
pub use run::analyze;
pub use scene::{BoardScene, rows_reached};
pub use summary::{CopperUse, PowerBalance};

use electrothermal_25d::ElectrothermalError;

/// Why a board can't be analysed.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum PowerError {
    #[error("invalid settings: {0}")]
    InvalidConfig(String),

    #[error("'{0}' isn't on any copper of the board")]
    NotOnCopper(String),

    #[error(
        "the current of '{port}' has no way back: {excess_a:.3} A is left over. Its two sides have to be on copper that is \
         connected, or both on that of its supply"
    )]
    NoWayBack { port: String, excess_a: f64 },

    #[error("the solver failed: {0}")]
    Solver(ElectrothermalError),
}

impl From<ElectrothermalError> for PowerError {
    fn from(error: ElectrothermalError) -> Self {
        match error {
            ElectrothermalError::InvalidPoint(reason) => Self::InvalidConfig(reason),
            ElectrothermalError::NotOnCopper(place) => Self::NotOnCopper(place),
            ElectrothermalError::Unbalanced { port, excess_a } => Self::NoWayBack { port, excess_a },
            other => Self::Solver(other),
        }
    }
}
