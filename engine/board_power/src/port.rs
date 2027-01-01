//! Supplies, loads and probes: what is connected to the board at two sides.
//!
//! @design(analysis/board_power#ports)

use electrothermal_25d::Drive;
use pcb_import::{PcbBoard, path::part_of};
use serde::{Deserialize, Serialize};

use crate::{HeatSource, Place, PowerConfig, PowerError, scene::net_of_place};

/// Something that current flows through outside of the board: out of it into the board at its plus side, and back into it at
/// its minus side.
///
/// Each side has the pins that are joined inside of the part, such as all ground pins of a chip. They have one voltage, and
/// share the current by how well each is connected. They have to be on one net.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Port {
    pub plus: Vec<Place>,
    /// Without any, what is lost on the way back is left out.
    pub minus: Vec<Place>,
    /// A supply has a voltage. A load has a current that is negative, as it flows out of the board at the plus side.
    pub drive: Drive,
    /// Whether it turns what it draws into heat on this board, as a chip does. What is plugged into a connector doesn't.
    /// The heat goes into all pads of its part.
    pub heats_board: bool,
}

impl Port {
    fn new(drive: Drive, plus: impl IntoIterator<Item = Place>, minus: impl IntoIterator<Item = Place>) -> Self {
        Self { plus: plus.into_iter().collect(), minus: minus.into_iter().collect(), drive, heats_board: false }
    }

    /// Holds `volts` between its sides, such as the output of a regulator and its ground.
    pub fn supply(volts: f64, plus: impl IntoIterator<Item = Place>, minus: impl IntoIterator<Item = Place>) -> Self {
        Self::new(Drive::Voltage(volts), plus, minus)
    }

    /// Takes `amps` out of the board at its plus side, and gives them back at the other.
    pub fn load(amps: f64, plus: impl IntoIterator<Item = Place>, minus: impl IntoIterator<Item = Place>) -> Self {
        Self::new(Drive::Current(-amps), plus, minus)
    }

    /// The first pin of its plus side, and how many more there are, such as `U4.1 +3`.
    pub fn label(&self) -> String {
        let first = self.plus.first().map_or_else(String::new, Place::label);
        if self.plus.len() > 1 { format!("{first} +{}", self.plus.len() - 1) } else { first }
    }

    pub fn places(&self) -> impl Iterator<Item = &Place> + Clone {
        self.plus.iter().chain(&self.minus)
    }

    fn is_load(&self) -> bool {
        matches!(self.drive, Drive::Current(amps) if amps <= 0.0)
    }

    /// What it turns into heat at a voltage (W).
    pub(crate) fn heat_w(&self, volts: f64) -> f64 {
        match self.drive {
            Drive::Current(amps) if self.heats_board => -amps * volts,
            _ => 0.0,
        }
    }

    /// Its voltage, if it has one.
    pub(crate) fn volts(&self) -> Option<f64> {
        if let Drive::Voltage(volts) = self.drive { Some(volts) } else { None }
    }
}

/// Nets that are joined by series parts.
struct Rails {
    joined: Vec<[String; 2]>,
}

impl Rails {
    /// All nets that one reaches, itself first.
    fn of(&self, net: &str) -> Vec<String> {
        let mut nets = vec![net.to_owned()];
        let mut next = 0;
        while let Some(net) = nets.get(next).cloned() {
            next += 1;
            for [a, b] in &self.joined {
                let other = if *a == net { b } else if *b == net { a } else { continue };
                if !nets.contains(other) {
                    nets.push(other.clone());
                }
            }
        }
        nets
    }
}

/// The supply that feeds each port, as its index. `None` for the supplies, and for a port that measures between two places
/// on connected copper. Refuses what makes no sense, which the solver couldn't say as well.
pub(crate) fn fed_by(board: &PcbBoard, config: &PowerConfig) -> Result<Vec<Option<usize>>, PowerError> {
    let invalid = |reason: String| Err(PowerError::InvalidConfig(reason));
    let net = |place: &Place| net_of_place(board, place).ok_or_else(|| PowerError::NotOnCopper(place.label()));
    let joined = config.parts.iter().map(|part| Ok([net(&part.ends[0])?, net(&part.ends[1])?]));
    let rails = Rails { joined: joined.collect::<Result<_, PowerError>>()? };
    let one_net = |side: &[Place]| {
        let mut first: Option<(&Place, String)> = None;
        for place in side {
            let on = net(place)?;
            match &first {
                Some((other, of_other)) if *of_other != on => {
                    let [a, b] = [other, place].map(Place::label);
                    return Err(PowerError::InvalidConfig(format!("{a} is on {of_other} and {b} on {on}, but one side of a port has one net")));
                }
                Some(_) => {}
                None => first = Some((place, on)),
            }
        }
        Ok(first.map(|(_, net)| net))
    };

    // The nets that each port reaches at its plus side, and the one at its minus side
    let mut sides: Vec<(Vec<String>, Option<String>)> = Vec::new();
    for port in &config.ports {
        if let Some(twice) = port.plus.iter().find(|place| port.minus.contains(place)) {
            return invalid(format!("{} is on both sides of a port", twice.label()));
        }
        let plus = one_net(&port.plus)?.map_or_else(Vec::new, |net| rails.of(&net));
        sides.push((plus, one_net(&port.minus)?));
    }
    let measures = |(plus, minus): &(Vec<String>, Option<String>)| minus.as_ref().is_some_and(|net| plus.contains(net));
    let supplies: Vec<usize> = (0..sides.len()).filter(|&k| config.ports[k].volts().is_some() && !measures(&sides[k])).collect();
    for (at, &supply) in supplies.iter().enumerate() {
        let on = &sides[supply].0[0];
        if let Some(&other) = supplies[..at].iter().find(|&&other| sides[other].0.contains(on)) {
            let [a, b] = [other, supply].map(|k| config.ports[k].label());
            return invalid(format!("{a} and {b} both feed {on}. How they share the current can't be known"));
        }
    }

    let feeds = |(index, port): (usize, &Port)| {
        let (plus, minus) = &sides[index];
        if !port.is_load() || measures(&sides[index]) {
            return Ok(None);
        }
        let name = port.label();
        let Some(&supply) = supplies.iter().find(|&&supply| sides[supply].0.contains(&plus[0])) else {
            return Err(PowerError::InvalidConfig(format!("{name} is on {}, which no supply feeds", plus[0])));
        };
        let of = config.ports[supply].label();
        let why_not = match (minus, &sides[supply].1) {
            (None, Some(_)) => format!("{name} has no return, but its supply {of} has one"),
            (Some(on), back) if !back.as_ref().is_some_and(|back| rails.of(back).contains(on)) => {
                format!("the return of {name} is on {on}, which doesn't lead back to {of}")
            }
            _ => return Ok(Some(supply)),
        };
        Err(PowerError::InvalidConfig(why_not))
    };
    config.ports.iter().enumerate().map(feeds).collect()
}

/// What the loads give off on the board, at the voltage of their supply.
pub(crate) fn heat_of_loads(config: &PowerConfig, fed_by: &[Option<usize>]) -> Vec<HeatSource> {
    let heat = |(port, supply): (&Port, &Option<usize>)| {
        let power_w = port.heat_w(config.ports[(*supply)?].volts()?);
        let place = match port.plus.first()? {
            Place::Pin(pin) => Place::Part(part_of(pin).to_owned()),
            other => other.clone(),
        };
        port.heats_board.then_some(HeatSource { place, power_w })
    };
    config.ports.iter().zip(fed_by).filter_map(heat).collect()
}
