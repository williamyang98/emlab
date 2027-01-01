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
//! let pad = |x: f64| vec![Contact { net, pads: vec![(top, PlanarShape::rect([x, 9e-3], [x + 1e-3, 11e-3]))] }];
//! let port = scene.add_port("along", pad(2e-3), pad(37e-3));
//!
//! let mut solver = SceneSolver25d::new(Mesher25d::default().mesh(&scene)?);
//! let solution = solver.solve(&OperatingPoint {
//!     drives: vec![(port, Drive::Current(3.0))],
//!     cooling: Some(Cooling::still_air(25.0)),
//!     ..OperatingPoint::default()
//! })?;
//! // 34 mm of copper that is 2 mm wide, which is 17 squares
//! assert!((solution.resistance_ohm(port) - 17.0 * 0.49e-3).abs() < 1e-3);
//! assert!(solution.temperatures.unwrap().hottest.celsius > 30.0);
//! # Ok::<(), ElectrothermalError>(())
//! ```
//!
//! The networks can be solved by any [`Method`], with the same results. A [`MethodChoice`] is
//! automatic by default, and goes by how large they are:
//!
//! ```
//! # use electrothermal_25d::*;
//! # let mut scene = ContinuousScene25d::new();
//! # let copper = scene.add_material(Material25d::copper());
//! # let top = scene.add_sheet("top", copper, MaterialId::AIR, 35e-6);
//! # let net = scene.add_net("supply");
//! # scene.add_shape(top, net, PlanarShape::rect([0.0, 0.0], [20e-3, 5e-3]));
//! # let pad = |x: f64| vec![Contact { net, pads: vec![(top, PlanarShape::circle([x, 2e-3], 1e-3))] }];
//! # let port = scene.add_port("across", pad(3e-3), pad(17e-3));
//! # let point = OperatingPoint { drives: vec![(port, Drive::Current(1.0))], ..OperatingPoint::default() };
//! let mesh = Mesher25d::default().mesh(&scene)?;
//! let direct = SceneSolver25d::new(mesh.clone()).with_method(Method::Direct).solve(&point)?;
//! let multigrid = SceneSolver25d::new(mesh).with_method(Method::Multigrid).solve(&point)?;
//! assert!(direct.differences(&multigrid).unwrap().voltage_v < 1e-9);
//! # Ok::<(), ElectrothermalError>(())
//! ```
//!
//! It knows no boards, pins or limits. Lengths are in metres.
//!
//! @design(solver/electrothermal_25d)

mod mesher;
mod method;
mod network;
mod operating_point;
mod ports;
mod results;
mod scene;
mod solver;

pub use mesher::{BridgedGap, DiscreteScene25d, ElectricalMesh, Mesher25d, SheetMesh, ThermalMesh};
pub use method::{Method, MethodChoice, SolvedBy, Unknowns};
pub use network::Grid;
pub use operating_point::{Cooling, Drive, OperatingPoint};
pub use planar_shapes::PlanarShape;
pub use results::{
    BarrelState, Differences, HeatSheet, Hottest, JoinedBy, PortState, Resistor, Resistors, SheetMap, SideState, Solution25d, Stretch, Temperatures,
    Way,
};
pub use scene::{
    Barrel, BarrelId, Contact, ContinuousScene25d, Fill, HeatSource, HeatSourceId, Layer, LayerId, Material25d, MaterialId, NetId,
    Pads, Port, PortId, ResistorId, SeriesResistor, SheetOp, Side,
};
pub use solver::SceneSolver25d;

/// Why something can't be solved.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum ElectrothermalError {
    #[error("invalid scene: {0}")]
    InvalidScene(String),

    #[error("invalid operating point: {0}")]
    InvalidPoint(String),

    /// By the name of the port or the resistor.
    #[error("'{0}' isn't on any copper of its net")]
    NotOnCopper(String),

    #[error(
        "the current of '{port}' has no way back: {excess_a:.3} A is left over in the copper. A port with a voltage has to \
         connect where it goes in and where it comes out"
    )]
    Unbalanced { port: String, excess_a: f64 },

    #[error("the matrix can't be solved: {0}")]
    Unsolved(String),
}

impl From<network::SolveError> for ElectrothermalError {
    fn from(error: network::SolveError) -> Self {
        Self::Unsolved(error.0)
    }
}
