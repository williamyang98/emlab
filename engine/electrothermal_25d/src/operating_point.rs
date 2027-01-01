//! What is done to a scene.

use serde::{Deserialize, Serialize};

use crate::{HeatSourceId, PortId};

/// What is known about a port. The other quantity is a result.
///
/// For a single port that is the same question twice: twice the current has twice the voltage. With several, or if the
/// copper warms up, it isn't. A supply holds its voltage whatever flows, and a load takes its current whatever is left.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Drive {
    /// From its minus side to its plus side (V), such as the output of a regulator.
    Voltage(f64),
    /// Into the copper at the plus side, and out of it at the minus side (A). What a load takes is negative.
    Current(f64),
}

/// The currents and voltages on a scene, the heat of its parts, and how it is cooled. Many can be solved with one mesh.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OperatingPoint {
    /// No current flows through a port that isn't here.
    pub drives: Vec<(PortId, Drive)>,
    /// What parts give off by themselves (W).
    pub heat_w: Vec<(HeatSourceId, f64)>,
    /// `None` leaves out the temperature. Everything is then at 20 °C.
    pub cooling: Option<Cooling>,
}

/// How heat gets from the two faces to the air, by convection and radiation, for each square metre and degree.
///
/// A face is the whole outline if the scene has a dielectric, and otherwise only the copper. Sheets with air between them
/// are not cooled on the sides that face each other.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cooling {
    pub ambient_c: f64,
    /// Of the top and the bottom. In still air it is about 5 to 15, and it is what the temperature depends on most.
    pub to_air_w_m2k: [f64; 2],
}

impl Cooling {
    pub fn still_air(ambient_c: f64) -> Self {
        Self { ambient_c, to_air_w_m2k: [10.0; 2] }
    }
}
