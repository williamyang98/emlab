//! What a solve gives.

use serde::{Deserialize, Serialize};

use crate::{BarrelId, LayerId, NetId, PortId, ResistorId, Side, SolvedBy, network::Grid};

/// What the nodes of a pad or a barrel are joined by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinedBy {
    Port(PortId, Side),
    /// At one of its ends.
    Resistor(ResistorId),
    Barrel(BarrelId),
}

/// The resistors from each node of a sheet to the next one in x, or in y.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resistors {
    /// At its temperature. NaN where there is none.
    pub resistance_ohm: Vec<f32>,
    /// Towards the next node (A). 0 where there is none.
    pub current_a: Vec<f32>,
    /// How much of the side between the two cells is copper, from 0 to 255.
    pub covered: Vec<u8>,
}

impl Resistors {
    pub(crate) fn none(nodes: usize) -> Self {
        Self { resistance_ohm: vec![f32::NAN; nodes], current_a: vec![0.0; nodes], covered: vec![0; nodes] }
    }
}

/// One of the resistors of a sheet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resistor {
    /// Its two nodes.
    pub nodes: [usize; 2],
    pub resistance_ohm: f64,
    /// From the first node to the second (A).
    pub current_a: f64,
    /// How much of the side between the two cells is copper, from 0 to 1.
    pub covered: f64,
    /// Of the copper across the current, over all cells beside each other (metres).
    pub width_m: f64,
}

impl Resistor {
    /// From the first node to the second.
    pub fn drop_v(&self) -> f64 {
        self.current_a * self.resistance_ohm
    }

    pub fn power_w(&self) -> f64 {
        self.current_a.powi(2) * self.resistance_ohm
    }
}

/// One net on one sheet, by [`Grid::index`]. NaN where the net has no copper that is connected to a port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SheetMap {
    pub layer: LayerId,
    pub net: NetId,
    pub grid: Grid,
    /// Against 0 V, which is the minus side of the first supply that it is connected to, or of the first port without one.
    pub voltage_v: Vec<f32>,
    /// In A/m². Also NaN on pads with a port and in barrels, where it isn't known. At a sharp inner corner it has no
    /// limit, so the peak there grows as the cells get smaller.
    pub current_density_a_m2: Vec<f32>,
    /// To the next cell in x, and in y.
    pub resistors: [Resistors; 2],
    /// The cells that are one node with others, in order.
    pub joined: Vec<(u32, JoinedBy)>,
}

impl SheetMap {
    pub fn nodes(&self) -> usize {
        self.voltage_v.len()
    }

    /// From a node to the next in x, or in y. `None` if there is no copper between them that is connected to a port, or
    /// if they are one node.
    pub fn resistor(&self, node: usize, is_y: bool) -> Option<Resistor> {
        let resistors = &self.resistors[usize::from(is_y)];
        let resistance = resistors.resistance_ohm.get(node).copied().filter(|r| r.is_finite())?;
        let nx = self.grid.nx;
        let across = if is_y { 1 } else { nx };
        let covered = |node: usize| f64::from(resistors.covered[node]) / 255.0;
        // Up to the first gap on each side
        let is_beside = |node: &usize| resistors.covered[*node] > 0;
        let row = node / nx;
        let on_line = |other: &usize| !is_y || other / nx == row;
        let up = (node + across..self.nodes()).step_by(across).take_while(|n| on_line(n) && is_beside(n));
        let down = (1..=node / across).map(|step| node - step * across).take_while(|n| on_line(n) && is_beside(n));
        let width: f64 = covered(node) + up.chain(down).map(covered).sum::<f64>();
        Some(Resistor {
            nodes: [node, node + if is_y { nx } else { 1 }],
            resistance_ohm: resistance.into(),
            current_a: resistors.current_a[node].into(),
            covered: covered(node),
            width_m: width * self.grid.cell_m,
        })
    }

    /// What the nodes of a pad or a barrel are joined by, if this is one of them.
    pub fn joined_by(&self, node: usize) -> Option<JoinedBy> {
        let at = self.joined.binary_search_by_key(&(node as u32), |(node, _)| *node).ok()?;
        Some(self.joined[at].1)
    }

    /// How much of each cell is copper, as the mean of its sides, from 0 to 1. NaN where the voltage is.
    pub fn copper_share(&self) -> Vec<f32> {
        let [x, y] = &self.resistors;
        let nx = self.grid.nx;
        let share = |node: usize| {
            if self.voltage_v[node].is_nan() {
                return f32::NAN;
            }
            if self.joined_by(node).is_some() {
                return 1.0;
            }
            let before = |of: &Resistors, step: usize, is_first: bool| if is_first { 0 } else { of.covered[node - step] };
            let sides =
                [x.covered[node], before(x, 1, node.is_multiple_of(nx)), y.covered[node], before(y, nx, node < nx)];
            sides.iter().map(|&side| f32::from(side)).sum::<f32>() / (4.0 * 255.0)
        };
        (0..self.nodes()).map(share).collect()
    }

    /// How many nodes there are, and how many resistors between them.
    pub fn size(&self) -> [usize; 2] {
        let resistors = self.resistors.iter().map(|of| of.resistance_ohm.iter().filter(|r| r.is_finite()).count()).sum();
        [self.voltage_v.iter().filter(|v| v.is_finite()).count(), resistors]
    }

    /// The power that is lost where the copper is narrower than this many cells (W). Resistors that lose less than `least_w`
    /// are left out, as most of a plane carries next to nothing and looking across it takes time.
    pub fn narrow_w(&self, cells: f64, least_w: f64) -> f64 {
        let all = [false, true].into_iter().flat_map(|is_y| (0..self.nodes()).map(move |node| (node, is_y)));
        let power = |(node, is_y): (usize, bool)| {
            let of_axis = &self.resistors[usize::from(is_y)];
            let power = f64::from(of_axis.current_a[node]).powi(2) * f64::from(of_axis.resistance_ohm[node]);
            if power > least_w && self.is_narrower(node, is_y, cells) { power } else { 0.0 }
        };
        all.map(power).sum()
    }

    /// Looks no further across than that many cells.
    fn is_narrower(&self, node: usize, is_y: bool, cells: f64) -> bool {
        let covered = &self.resistors[usize::from(is_y)].covered;
        let nx = self.grid.nx;
        let across = if is_y { 1 } else { nx };
        let reach = cells.ceil() as usize + 1;
        let row = node / nx;
        let on_line = |other: &usize| (!is_y || other / nx == row) && covered[*other] > 0;
        let up = (1..=reach).map(|step| node + step * across).take_while(|n| *n < covered.len() && on_line(n));
        let down = (1..=reach.min(node / across)).map(|step| node - step * across).take_while(on_line);
        let sum: f64 = std::iter::once(node).chain(up).chain(down).map(|n| f64::from(covered[n]) / 255.0).sum();
        // The shares are rounded
        sum < cells - 0.01
    }
}

/// From a node of a sheet to one of those after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Way {
    /// To the next one in x.
    X,
    /// To the next one in y.
    Y,
    /// Through the board, to the same node of the next sheet.
    Down,
}

impl Way {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Down];

    pub fn along(is_y: bool) -> Self {
        if is_y { Self::Y } else { Self::X }
    }
}

/// The network that heat flows in, on one sheet with the dielectric next to it, by [`Grid::index`]. There it is as warm as
/// [`Temperatures::celsius`] says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatSheet {
    pub layer: LayerId,
    pub grid: Grid,
    /// Where there is a node.
    pub is_there: Vec<bool>,
    /// From each node to the next in x, to the next in y, and to the one below it (K/W). That is on the next sheet, or
    /// within the dielectric if that is thick. NaN where there is none.
    pub resistance_k_w: [Vec<f32>; 3],
    /// The nodes that are one with others, as they are in a barrel, in order.
    pub joined: Vec<(u32, BarrelId)>,
}

impl HeatSheet {
    /// Of the resistor from a node (K/W). `None` if there is none.
    pub fn resistance(&self, node: usize, way: Way) -> Option<f64> {
        self.resistance_k_w[way as usize].get(node).copied().filter(|r| r.is_finite()).map(f64::from)
    }

    /// What flows through the resistor from a node (W), and is positive away from it. `celsius` is [`Temperatures::celsius`]
    /// of this sheet, and `below` is [`Temperatures::below`], which only [`Way::Down`] needs. `None` if there is no resistor.
    pub fn heat_w(&self, node: usize, way: Way, celsius: &[f32], below: Option<&[f32]>) -> Option<f64> {
        let resistance = self.resistance(node, way)?;
        let there = match way {
            Way::X => celsius[node + 1],
            Way::Y => celsius[node + self.grid.nx],
            Way::Down => below?[node],
        };
        Some((f64::from(celsius[node]) - f64::from(there)) / resistance)
    }

    /// [`Self::heat_w`] of all nodes, for each of [`Way::ALL`]. NaN where there is no resistor.
    pub fn all_heat_w(&self, celsius: &[f32], below: Option<&[f32]>) -> [Vec<f32>; 3] {
        let of = |way: Way| (0..self.is_there.len()).map(move |node| self.heat_w(node, way, celsius, below).map_or(f32::NAN, |w| w as f32));
        Way::ALL.map(|way| of(way).collect())
    }

    /// The barrel that a node is in.
    pub fn joined_by(&self, node: usize) -> Option<BarrelId> {
        let at = self.joined.binary_search_by_key(&(node as u32), |(node, _)| *node).ok()?;
        Some(self.joined[at].1)
    }
}

/// One side of a port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SideState {
    /// Against 0 V, as in [`SheetMap::voltage_v`]. NaN if nothing that it is connected to is driven.
    pub voltage_v: f64,
    /// Through each contact into the copper (A). If two touch each other, they share it evenly.
    pub contacts_a: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortState {
    /// From its minus side to its plus side.
    pub voltage_v: f64,
    /// Into the copper at its plus side, and out of it at its minus side (A).
    pub current_a: f64,
    pub plus: SideState,
    /// Without contacts, it is at 0 V.
    pub minus: SideState,
}

impl PortState {
    pub fn side(&self, side: Side) -> &SideState {
        match side {
            Side::Plus => &self.plus,
            Side::Minus => &self.minus,
        }
    }

    /// Into the scene (W). What a load takes is negative.
    pub fn power_w(&self) -> f64 {
        self.voltage_v * self.current_a
    }
}

/// The part of a barrel between two sheets, which is one resistor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stretch {
    pub layers: [LayerId; 2],
    pub resistance_ohm: f64,
    /// Downwards (A).
    pub current_a: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BarrelState {
    /// From the top. Those between sheets that a contact joins into one node are left out.
    pub stretches: Vec<Stretch>,
    /// Where it is hottest. `None` without cooling.
    pub celsius: Option<f64>,
}

impl BarrelState {
    /// Where it carries the most (A), in either direction.
    pub fn current_a(&self) -> f64 {
        self.stretches.iter().map(|stretch| stretch.current_a.abs()).fold(0.0, f64::max)
    }

    pub fn power_w(&self) -> f64 {
        self.stretches.iter().map(|stretch| stretch.current_a.powi(2) * stretch.resistance_ohm).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hottest {
    pub celsius: f64,
    pub position_m: [f64; 2],
    pub layer: LayerId,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Temperatures {
    pub hottest: Hottest,
    /// From the top and the bottom (W). Together, all that the copper and the parts lose.
    pub to_air_w: [f64; 2],
    pub grid: Grid,
    /// Of each sheet with the dielectric next to it, by [`Grid::index`]. NaN where there is nothing.
    pub celsius: Vec<(LayerId, Vec<f32>)>,
    /// For each of them, one level of nodes further down: on the next sheet, or within a thick dielectric. `None` if
    /// nothing is below.
    pub below: Vec<Option<Vec<f32>>>,
    /// How many times the current was solved with warmer copper.
    pub rounds: usize,
    /// `false` if warmer copper loses more power, which makes it warmer still, and this never settles or only far beyond
    /// what anything survives. The results are then of when this was given up.
    pub is_settled: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Solution25d {
    /// By [`PortId`].
    pub ports: Vec<PortState>,
    /// By [`BarrelId`]. `None` if its net wasn't solved.
    pub barrels: Vec<Option<BarrelState>>,
    /// By [`ResistorId`], from the first end to the second (A).
    pub resistor_current_a: Vec<f64>,
    /// From the top, and by [`NetId`] on each layer.
    pub sheets: Vec<SheetMap>,
    /// Lost in the copper of the sheets (W).
    pub sheets_w: f64,
    /// `None` without [`OperatingPoint::cooling`](crate::OperatingPoint::cooling).
    pub temperatures: Option<Temperatures>,
    /// `None` if no current was solved.
    pub current_solved_by: Option<SolvedBy>,
    /// `None` without [`Self::temperatures`].
    pub heat_solved_by: Option<SolvedBy>,
}

/// The largest differences between two solutions of the same mesh, in any place.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Differences {
    pub voltage_v: f64,
    /// In a port, a barrel, or between two cells of a sheet.
    pub current_a: f64,
    /// `None` without temperatures.
    pub celsius: Option<f64>,
}

/// The largest difference between two lists, and infinite if only one has a value somewhere. `None` if they aren't as long.
fn apart<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> Option<f64> {
    let apart = |(&a, &b): (&T, &T)| match [a.into(), b.into()] {
        [a, b] if a.is_nan() && b.is_nan() => 0.0,
        [a, b] if a.is_nan() || b.is_nan() => f64::INFINITY,
        [a, b] => (a - b).abs(),
    };
    (a.len() == b.len()).then(|| a.iter().zip(b).map(apart).fold(0.0, f64::max))
}

/// `None` if any is.
fn largest(mut all: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    all.try_fold(0.0, |largest: f64, one| Some(largest.max(one?)))
}

impl Solution25d {
    /// How far this is from another solution of the same scene and mesh, such as one by another [`Method`](crate::Method).
    /// `None` if they have other cells, ports or sheets.
    pub fn differences(&self, other: &Self) -> Option<Differences> {
        let of_ports = |value: fn(&PortState) -> f64| {
            let [a, b] = [self, other].map(|of| of.ports.iter().map(value).collect::<Vec<_>>());
            apart(&a, &b)
        };
        let [in_barrels, in_others] = [self, other].map(|of| {
            let barrels = of.barrels.iter().map(|barrel| barrel.as_ref().map_or(f64::NAN, BarrelState::current_a));
            barrels.collect::<Vec<_>>()
        });
        if self.sheets.len() != other.sheets.len() {
            return None;
        }
        let sheets = || self.sheets.iter().zip(&other.sheets);
        let in_sheets = sheets().flat_map(|(a, b)| a.resistors.iter().zip(&b.resistors).map(|(a, b)| apart(&a.current_a, &b.current_a)));
        let celsius = match (&self.temperatures, &other.temperatures) {
            (None, None) => None,
            (Some(a), Some(b)) if a.celsius.len() == b.celsius.len() => {
                Some(largest(a.celsius.iter().zip(&b.celsius).map(|((_, a), (_, b))| apart(a, b)))?)
            }
            _ => return None,
        };
        Some(Differences {
            voltage_v: largest(sheets().map(|(a, b)| apart(&a.voltage_v, &b.voltage_v)).chain([of_ports(|port| port.voltage_v)]))?,
            current_a: largest(in_sheets.chain([of_ports(|port| port.current_a), apart(&in_barrels, &in_others)]))?,
            celsius,
        })
    }

    pub fn port(&self, id: PortId) -> &PortState {
        &self.ports[id.index()]
    }

    /// `None` if its net wasn't solved.
    pub fn barrel(&self, id: BarrelId) -> Option<&BarrelState> {
        self.barrels[id.index()].as_ref()
    }

    /// Between the two sides of a port (Ω), if it is the only one.
    pub fn resistance_ohm(&self, id: PortId) -> f64 {
        let port = self.port(id);
        port.voltage_v / port.current_a
    }

    /// The part of the power in the sheets that is lost where the copper is narrower than this many cells, from 0 to 1.
    /// There the current has little room to bend in, so with a large part, smaller cells give a better result.
    pub fn narrow_share(&self, cells: f64) -> f64 {
        let narrow_w: f64 = self.sheets.iter().map(|sheet| sheet.narrow_w(cells, 1e-9 * self.sheets_w)).sum();
        if self.sheets_w > 0.0 { narrow_w / self.sheets_w } else { 0.0 }
    }
}
