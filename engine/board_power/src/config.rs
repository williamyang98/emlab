//! What is put on the board, how it is cooled, and what it may reach.

use electrothermal_25d::{DiscreteScene25d, Drive, Material25d, Mesher25d, MethodChoice, SceneSolver25d};
use serde::{Deserialize, Serialize};

use crate::{Port, PowerError};

/// A place where current enters or leaves the copper.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    /// All pads of a pin, such as `U4.29`. The whole pad has one voltage, as solder and the lead of a part carry the
    /// current across it. Where a pin goes through the board, that is the pad on the side of its part, and the current gets to
    /// the other layers through the hole.
    Pin(String),
    /// All pads of a part, such as `U4`, for its heat. They are of several nets, so no current can go in there.
    Part(String),
    /// A round spot on the copper of a stackup row, such as the tip of a probe.
    Spot { position_m: [f64; 2], row: usize, diameter_m: f64 },
}

impl Place {
    pub fn pin(name: impl Into<String>) -> Self {
        Self::Pin(name.into())
    }

    /// As text, such as `U4.29`.
    pub fn label(&self) -> String {
        match self {
            Self::Pin(name) | Self::Part(name) => name.clone(),
            Self::Spot { position_m: [x, y], row, .. } => {
                format!("({:.2}, {:.2}) mm on row {row}", x * 1e3, y * 1e3)
            }
        }
    }
}

/// A part that the current goes through, such as an inductor, a ferrite, a fuse or a shunt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeriesPart {
    pub ends: [Place; 2],
    pub resistance_ohm: f64,
}

/// A part that gives off heat of its own, such as a regulator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatSource {
    pub place: Place,
    pub power_w: f64,
}

/// How the board gets rid of its heat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeatConfig {
    pub ambient_c: f64,
    /// How much heat goes from the top and the bottom of the board to the air, by convection and radiation, for each square
    /// metre and degree. In still air it is about 5 to 15, and it is what the temperature depends on most.
    pub to_air_w_m2k: [f64; 2],
    /// Of the copper (W/mK).
    pub copper_w_mk: f64,
    /// Of the dielectrics (W/mK): through them, and along them, where the glass fibres help. Without it, it is that of
    /// [`Material25d::fr4`].
    pub dielectric_w_mk: [f64; 2],
    /// The cells for the temperature (metres). They can be larger than those for the current, but a trace that is narrower
    /// than one seems less warm than it is.
    pub cell_m: f64,
    pub sources: Vec<HeatSource>,
}

impl Default for HeatConfig {
    fn default() -> Self {
        Self {
            ambient_c: 25.0,
            to_air_w_m2k: [10.0; 2],
            copper_w_mk: 385.0,
            dielectric_w_mk: Material25d::fr4().heat_w_mk,
            cell_m: 0.2e-3,
            sources: Vec::new(),
        }
    }
}

/// What the board may reach before it is a [`crate::Problem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    pub temperature_c: f64,
    /// For each via (A). `None` is the current that would warm its copper by [`Self::via_rise_k`] according to IPC-2221,
    /// with its constant for inner copper. That doesn't know the planes around the via, which cool it. In the hole of a pin
    /// it is for the copper alone, so together with solder and the lead it carries more.
    pub via_current_a: Option<f64>,
    pub via_rise_k: f64,
    /// On the way to each load and back, and between the sides of a port that are on the same net (V).
    pub drop_v: Option<f64>,
}

impl Default for Limits {
    fn default() -> Self {
        Self { temperature_c: 105.0, via_current_a: None, via_rise_k: 10.0, drop_v: None }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PowerConfig {
    /// The supplies and the loads, in any order.
    pub ports: Vec<Port>,
    /// They also lead the current of a supply on to other nets.
    pub parts: Vec<SeriesPart>,
    /// The cells for the current (metres). A gap in the copper of a net that is narrower than 1.42 of them may be bridged.
    pub cell_m: f64,
    /// Thickness of the copper in the vias and the holes of pins (metres). It is around the hole that the board file has, which
    /// is the finished one.
    pub plating_m: f64,
    /// Whether the holes of pins are filled with solder and a lead, which then carry most of the current. Without it they are
    /// as empty as a via.
    pub has_soldered_pins: bool,
    /// `None` leaves out the temperature. All copper is then at 20 °C.
    pub heat: Option<HeatConfig>,
    pub limits: Limits,
    /// How the equations are solved, with the same results.
    pub method: MethodChoice,
}

impl Default for PowerConfig {
    fn default() -> Self {
        Self {
            ports: Vec::new(),
            parts: Vec::new(),
            cell_m: 0.1e-3,
            plating_m: 20e-6,
            has_soldered_pins: true,
            heat: Some(HeatConfig::default()),
            limits: Limits::default(),
            method: MethodChoice::default(),
        }
    }
}

impl PowerConfig {
    /// `amps` that go into the board at one place and out at another, which is at 0 V.
    pub fn inject(amps: f64, from: Place, to: Place) -> Self {
        let port = Port { plus: vec![from], minus: vec![to], drive: Drive::Current(amps), heats_board: false };
        Self { ports: vec![port], ..Self::default() }
    }

    /// Makes the cells that this asks for.
    pub fn mesher(&self) -> Mesher25d {
        Mesher25d { current_cell_m: self.cell_m, heat_cell_m: self.heat.as_ref().map(|heat| heat.cell_m) }
    }

    /// Solves a mesh with the method that this asks for.
    pub fn solver(&self, mesh: DiscreteScene25d) -> SceneSolver25d {
        SceneSolver25d::new(mesh).with_method(self.method)
    }

    pub fn validate(&self) -> Result<(), PowerError> {
        let check = |is_valid: bool, reason: &str| {
            if is_valid { Ok(()) } else { Err(PowerError::InvalidConfig(reason.to_owned())) }
        };
        let is_positive = |value: f64| value.is_finite() && value > 0.0;
        check(!self.ports.is_empty(), "nothing is connected to the board")?;
        check(self.ports.iter().all(|port| !port.plus.is_empty()), "a port needs a pin at its plus side")?;
        let is_finite = |port: &Port| match port.drive {
            Drive::Voltage(value) | Drive::Current(value) => value.is_finite(),
        };
        check(self.ports.iter().all(is_finite), "voltages and currents have to be numbers")?;
        check(self.parts.iter().all(|part| is_positive(part.resistance_ohm)), "the resistance of a part has to be positive")?;
        check(is_positive(self.cell_m) && is_positive(self.plating_m), "the cells and the plating need a size")?;
        let sources = self.heat.iter().flat_map(|heat| heat.sources.iter().map(|source| &source.place));
        let with_current = self.ports.iter().flat_map(Port::places).chain(self.parts.iter().flat_map(|part| &part.ends));
        let is_part = |place: &&Place| matches!(place, Place::Part(_));
        check(!with_current.clone().any(|place| is_part(&place)), "current goes in at a pin, not at a whole part")?;
        let places = with_current.chain(sources);
        for place in places {
            if let Place::Spot { position_m, diameter_m, .. } = place {
                check(is_positive(*diameter_m) && position_m.iter().all(|x| x.is_finite()), "a spot needs a size and a position")?;
            }
        }
        let limits = &self.limits;
        check(limits.temperature_c.is_finite() && is_positive(limits.via_rise_k), "the limits have to be numbers")?;
        check([limits.via_current_a, limits.drop_v].into_iter().flatten().all(is_positive), "the limits have to be positive")?;
        let Some(heat) = &self.heat else { return Ok(()) };
        check(heat.ambient_c.is_finite(), "the temperature of the air has to be a number")?;
        let conductivities = [heat.copper_w_mk, heat.dielectric_w_mk[0], heat.dielectric_w_mk[1], heat.cell_m];
        check(conductivities.into_iter().all(is_positive), "heat needs a conductivity and a cell size")?;
        let [top, bottom] = heat.to_air_w_m2k;
        check(top >= 0.0 && bottom >= 0.0 && is_positive(top + bottom), "the board has to give off heat to the air")?;
        check(heat.sources.iter().all(|source| source.power_w.is_finite()), "the power of a part has to be a number")
    }
}
