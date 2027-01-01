//! Direct current and heat in stacked thin layers of copper that vias join: where the current flows, what voltage and power
//! it loses, and how hot that makes the copper, which then resists more. In 2.5D: each sheet is solved as a flat one, with
//! the same voltage and temperature through its thickness, and the sheets are joined.
//!
//! ```text
//! ContinuousScene25d ──► DiscreteScene25d ──► SceneSolver25d ──► Solution25d
//!   shapes in metres      two networks         + OperatingPoint    voltages, currents, temperatures
//! ```
//!
//! ```
//! use electrothermal_25d::*;
//!
//! let mut scene = ContinuousScene25d::new();
//! let copper = scene.add_material(Material25d::copper());
//! let fr4 = scene.add_material(Material25d::fr4());
//! let top = scene.add_sheet("top", copper, fr4, 35e-6);
//! scene.add_dielectric("core", fr4, 1.5e-3);
//! scene.outline = Some(PlanarShape::rect([0.0, 0.0], [40e-3, 20e-3]));
//!
//! let net = scene.add_net("supply");
//! scene.add_shape(top, net, PlanarShape::rect([2e-3, 9e-3], [38e-3, 11e-3]));
//! let mut pad = |name: &str, x: f64| {
//!     let pads = vec![(top, PlanarShape::rect([x, 9e-3], [x + 1e-3, 11e-3]))];
//!     scene.add_terminal(name, Contact { net, pads })
//! };
//! let (from, to) = (pad("in", 2e-3), pad("out", 37e-3));
//!
//! let mut solver = SceneSolver25d::new(Mesher25d::default().mesh(&scene)?);
//! let solution = solver.solve(&OperatingPoint {
//!     drives: vec![(from, Drive::Current(3.0)), (to, Drive::Voltage(0.0))],
//!     cooling: Some(Cooling::still_air(25.0)),
//!     ..OperatingPoint::default()
//! })?;
//! // 34 mm of copper that is 2 mm wide, which is 17 squares
//! assert!((solution.resistance_ohm(from, to) - 17.0 * 0.49e-3).abs() < 1e-3);
//! assert!(solution.temperatures.unwrap().hottest.celsius > 30.0);
//! # Ok::<(), ElectrothermalError>(())
//! ```
//!
//! It knows no boards, pins or limits. Lengths are in metres.
//!
//! @design(board_power)

mod mesher;
mod network;
mod operating_point;
mod results;
mod scene;
mod solver;

pub use mesher::{BridgedGap, DiscreteScene25d, ElectricalMesh, Mesher25d, SheetMesh, ThermalMesh};
pub use network::Grid;
pub use operating_point::{Cooling, Drive, OperatingPoint};
pub use planar_shapes::PlanarShape;
pub use results::{
    BarrelState, Hottest, JoinedBy, Resistor, Resistors, SheetMap, Solution25d, Stretch, Temperatures, TerminalState,
};
pub use scene::{
    Barrel, BarrelId, Contact, ContinuousScene25d, HeatSource, HeatSourceId, Layer, LayerId, Material25d, MaterialId, NetId,
    Pads, ResistorId, SeriesResistor, SheetOp, Terminal, TerminalId,
};
pub use solver::SceneSolver25d;

/// Why something can't be solved.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum ElectrothermalError {
    #[error("invalid scene: {0}")]
    InvalidScene(String),

    #[error("invalid operating point: {0}")]
    InvalidPoint(String),

    /// By the name of the terminal or the resistor.
    #[error("'{0}' isn't on any copper of its net")]
    NotOnCopper(String),

    #[error(
        "the current into '{terminal}' can't get back out: {excess_a:.3} A is left over. Hold a terminal that it is \
         connected to at a voltage, or take out as much as goes in"
    )]
    Unbalanced { terminal: String, excess_a: f64 },

    #[error("the matrix can't be factorised: {0}")]
    Factorisation(String),
}

impl From<network::SolveError> for ElectrothermalError {
    fn from(error: network::SolveError) -> Self {
        match error {
            network::SolveError::Unbalanced { excess, .. } => Self::Unbalanced { terminal: String::new(), excess_a: excess },
            network::SolveError::Factorisation(reason) => Self::Factorisation(reason),
        }
    }
}
