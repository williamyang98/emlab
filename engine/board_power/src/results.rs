//! What an analysis gives.

use std::fmt;

use electrothermal_25d::{BarrelId, SheetMap, SolvedBy};
use serde::{Deserialize, Serialize};

/// A pin of a port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinResult {
    /// Of its [`crate::Place`].
    pub label: String,
    /// Into the board (A).
    pub current_a: f64,
}

/// One side of a port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SideResult {
    pub net: String,
    /// Against 0 V, which is at the minus side of the first supply on the same copper.
    pub voltage_v: f64,
    pub pins: Vec<PinResult>,
}

/// What is lost between a supply and a load.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Feed {
    /// Index into [`PowerResults::ports`].
    pub supply: usize,
    /// What the supply has between its sides (V).
    pub supply_v: f64,
    /// On the way from the supply, with the parts on it (V).
    pub lost_out_v: f64,
    /// On the way back to the supply (V). 0 without a return.
    pub lost_back_v: f64,
}

impl Feed {
    /// There and back (V).
    pub fn lost_v(&self) -> f64 {
        self.lost_out_v + self.lost_back_v
    }
}

/// One of [`crate::PowerConfig::ports`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortResult {
    /// As [`crate::Port::label`] gives it.
    pub label: String,
    /// From its minus side to its plus side.
    pub voltage_v: f64,
    /// Into the board at its plus side, and out of it at its minus side (A). Negative for a load.
    pub current_a: f64,
    pub plus: SideResult,
    /// `None` if it returns outside of the board.
    pub minus: Option<SideResult>,
    /// `None` for a supply, and for a port that only measures.
    pub feed: Option<Feed>,
    /// What it heats the board with by itself (W).
    pub heat_w: f64,
}

impl PortResult {
    /// Those of both sides, the plus side first.
    pub fn pins(&self) -> impl Iterator<Item = &PinResult> {
        self.plus.pins.iter().chain(self.minus.iter().flat_map(|side| &side.pins))
    }

    /// The one that carries the most.
    pub fn busiest_pin(&self) -> Option<&PinResult> {
        self.pins().max_by(|a, b| a.current_a.abs().total_cmp(&b.current_a.abs()))
    }
}

/// The part of a via between two copper layers, which is one resistor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaStretch {
    /// The two layers in the stackup, from the top.
    pub rows: [usize; 2],
    pub resistance_ohm: f64,
    /// Downwards (A).
    pub current_a: f64,
}

/// A plated hole of a net that was solved, or a barrel that was added to the scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaResult {
    /// Index into [`pcb_import::PcbBoard::drills`]. `None` if it was added to the scene.
    pub drill: Option<usize>,
    /// What it is in the scene.
    pub barrel: BarrelId,
    pub net: String,
    pub position_m: [f64; 2],
    /// Of the finished hole, within the plating.
    pub drill_diameter_m: f64,
    /// The part of the current that its copper carries. The rest is in the solder and the lead of a pin. 1 for a via.
    pub wall_share: f64,
    /// Between the two layers where it carries the most (A). 0 if [`Self::is_joined`].
    pub current_a: f64,
    /// Of the whole hole. The copper alone may carry [`Self::wall_share`] of it.
    pub limit_a: f64,
    pub power_w: f64,
    /// From the top. Those between layers that contacts join into one node are left out.
    pub stretches: Vec<ViaStretch>,
    /// `None` without [`crate::PowerConfig::heat`].
    pub temperature_c: Option<f64>,
}

impl ViaResult {
    /// Whether contacts join it on all layers, as two spots on the same pin can. Nothing tells then how much goes through it.
    pub fn is_joined(&self) -> bool {
        self.stretches.is_empty()
    }
}

/// One of [`crate::PowerConfig::parts`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartResult {
    /// From its first end to its second (A).
    pub current_a: f64,
    pub drop_v: f64,
    pub power_w: f64,
}

/// One layer of one net.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerMap {
    /// In the stackup.
    pub row: usize,
    pub net: String,
    /// Its ids of ports and resistors are the places in the lists of the config. Those of barrels are
    /// [`ViaResult::barrel`].
    pub sheet: SheetMap,
}

/// One copper layer of the whole board, with the dielectric right next to it, row by row from the lowest y. NaN beside
/// the board.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemperatureMap {
    /// In the stackup.
    pub row: usize,
    pub origin_m: [f64; 2],
    pub cell_m: f64,
    pub nx: usize,
    pub celsius: Vec<f32>,
    /// Where [`HeatSheet::heat_w`](electrothermal_25d::HeatSheet::heat_w) goes down to: on the next layer, or within a
    /// thick dielectric. `None` if nothing is below.
    pub below: Option<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hottest {
    pub celsius: f64,
    pub position_m: [f64; 2],
    /// In the stackup.
    pub row: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatResults {
    pub hottest: Hottest,
    /// From the top and from the bottom of the board (W). Together, all that the board and its parts lose.
    pub to_air_w: [f64; 2],
    /// One for each copper layer from the top.
    pub layers: Vec<TemperatureMap>,
    /// How many times the current was solved with warmer copper.
    pub rounds: usize,
}

/// A limit that is broken.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Problem {
    /// Warmer copper loses more power, which makes it warmer still, and this never settles or only far beyond what a board
    /// survives. The other results are of when this was given up.
    Runaway,
    TooHot { hottest: Hottest, limit_c: f64 },
    ViaCurrent { via: ViaResult },
    Drop { net: String, drop_v: f64, limit_v: f64 },
    LoadDrop { load: PortResult, feed: Feed, limit_v: f64 },
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mm = |[x, y]: [f64; 2]| format!("({:.2}, {:.2}) mm", x * 1e3, y * 1e3);
        match self {
            Self::Runaway => write!(f, "The board heats up without end"),
            Self::TooHot { hottest, limit_c } => {
                let at = mm(hottest.position_m);
                write!(f, "{:.0} °C at {at} on row {}, above {limit_c:.0} °C", hottest.celsius, hottest.row)
            }
            Self::ViaCurrent { via } => {
                let at = mm(via.position_m);
                write!(f, "{:.2} A in the via of {} at {at}, above {:.2} A", via.current_a, via.net, via.limit_a)
            }
            Self::Drop { net, drop_v, limit_v } => {
                write!(f, "{:.1} mV lost along {net}, above {:.1} mV", drop_v * 1e3, limit_v * 1e3)
            }
            Self::LoadDrop { load, feed, limit_v } => {
                let lost_mv = feed.lost_v() * 1e3;
                write!(f, "{lost_mv:.1} mV lost on the way to {} and back, above {:.1} mV", load.label, limit_v * 1e3)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerResults {
    /// By [`crate::PowerConfig::ports`].
    pub ports: Vec<PortResult>,
    /// Those that carry the largest part of their limit first.
    pub vias: Vec<ViaResult>,
    pub parts: Vec<PartResult>,
    /// Lost in the copper of the layers (W).
    pub copper_w: f64,
    /// Lost in the vias (W).
    pub vias_w: f64,
    pub layers: Vec<LayerMap>,
    pub heat: Option<HeatResults>,
    pub problems: Vec<Problem>,
    /// How many times larger all currents could be before the first limit of a via or of the temperature is reached. An
    /// estimate, as all copper is taken to be as warm as the hottest. The temperature only counts if neither a
    /// load nor another part heats the board by itself.
    pub headroom: Option<f64>,
    /// `None` if no current was solved.
    pub current_solved_by: Option<SolvedBy>,
    /// `None` without [`Self::heat`].
    pub heat_solved_by: Option<SolvedBy>,
}

impl PowerResults {
    /// Between the two sides of a port (Ω), if it is the only one.
    pub fn resistance_ohm(&self, port: usize) -> f64 {
        self.ports[port].voltage_v / self.ports[port].current_a
    }

    /// The ports that a supply feeds, with what is lost on the way.
    pub fn loads(&self) -> impl Iterator<Item = (&PortResult, &Feed)> + Clone {
        self.ports.iter().filter_map(|port| Some((port, port.feed.as_ref()?)))
    }

    /// The part of the power in the copper that is lost where it is narrower than this many cells, from 0 to 1. There the
    /// current has little room to bend in, so with a large part, smaller cells give a better result.
    pub fn narrow_share(&self, cells: f64) -> f64 {
        let narrow_w: f64 = self.layers.iter().map(|layer| layer.sheet.narrow_w(cells, 1e-9 * self.copper_w)).sum();
        if self.copper_w > 0.0 { narrow_w / self.copper_w } else { 0.0 }
    }

    /// How many nodes there are, and how many resistors between them on the layers.
    pub fn network_size(&self) -> [usize; 2] {
        network_size(&self.layers)
    }

    /// Lost in the board and in its series parts (W).
    pub fn total_w(&self) -> f64 {
        self.copper_w + self.vias_w + self.parts.iter().map(|part| part.power_w).sum::<f64>()
    }
}

pub(crate) fn network_size(layers: &[LayerMap]) -> [usize; 2] {
    let sizes = layers.iter().map(|layer| layer.sheet.size());
    sizes.fold([0; 2], |sum, size| [sum[0] + size[0], sum[1] + size[1]])
}
