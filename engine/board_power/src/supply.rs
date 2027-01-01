//! Supplies and their loads, as the terminals that a solver takes.

use pcb_import::{PcbBoard, path::part_of};
use serde::{Deserialize, Serialize};

use crate::{HeatSource, Place, PowerConfig, PowerError, Terminal, scene::net_of_place};

/// What holds a net at a voltage, such as the output of a regulator or a connector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Supply {
    pub place: Place,
    /// Against its return.
    pub volts: f64,
    /// Where the current comes back to it, such as its ground pin. `None` leaves out what is lost on the way back.
    pub back: Option<Place>,
}

/// What draws a current from the net that it is on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Load {
    pub place: Place,
    pub amps: f64,
    /// Where the current leaves it, such as its ground pin. Only with a supply that has one too.
    pub back: Option<Place>,
    /// Whether it turns what it draws into heat on this board, as a chip does. What is plugged into a connector doesn't.
    /// The heat goes into all pads of its part.
    pub heats_board: bool,
}

impl Load {
    /// What it turns into heat at a voltage (W).
    pub(crate) fn heat_w(&self, volts: f64) -> f64 {
        if self.heats_board { self.amps * volts } else { 0.0 }
    }
}

/// The places of a supply or a load in the list of terminals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndsOf {
    pub place: usize,
    pub back: Option<usize>,
}

/// Which terminals the supplies and the loads are, and what feeds what.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    /// By [`PowerConfig::supplies`].
    pub supplies: Vec<EndsOf>,
    /// By [`PowerConfig::loads`].
    pub loads: Vec<EndsOf>,
    /// The supply of each load.
    pub fed_by: Vec<usize>,
}

/// Nets that are joined by series parts.
struct Rails<'a> {
    board: &'a PcbBoard,
    joined: Vec<[String; 2]>,
}

impl Rails<'_> {
    /// All nets that the one of a place reaches, itself first.
    fn of(&self, place: &Place) -> Result<Vec<String>, PowerError> {
        let net = net_of_place(self.board, place).ok_or_else(|| PowerError::NotOnCopper(place.label()))?;
        let mut nets = vec![net];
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
        Ok(nets)
    }
}

/// All terminals: those of the config, and then the place and the return of each supply and of each load. With them, what the
/// loads give off.
pub(crate) fn terminals(board: &PcbBoard, config: &PowerConfig) -> Result<(Vec<Terminal>, Vec<HeatSource>, Circuit), PowerError> {
    let mut terminals = config.terminals.clone();
    let mut circuit = Circuit::default();
    let mut heat = Vec::new();
    if config.supplies.is_empty() && config.loads.is_empty() {
        return Ok((terminals, heat, circuit));
    }
    let invalid = |reason: String| Err(PowerError::InvalidConfig(reason));
    let net = |place: &Place| net_of_place(board, place).ok_or_else(|| PowerError::NotOnCopper(place.label()));
    let joined = config.parts.iter().map(|part| Ok([net(&part.ends[0])?, net(&part.ends[1])?]));
    let rails = Rails { board, joined: joined.collect::<Result<_, PowerError>>()? };

    // The nets that each supply feeds, and those that it gets its current back from
    let mut fed: Vec<Vec<String>> = Vec::new();
    let mut backs: Vec<Option<Vec<String>>> = Vec::new();
    for supply in &config.supplies {
        let nets = rails.of(&supply.place)?;
        if let Some(other) = fed.iter().position(|other| other.contains(&nets[0])) {
            let [a, b] = [&config.supplies[other].place, &supply.place].map(Place::label);
            return invalid(format!("{a} and {b} both feed {}. How they share the current can't be known", nets[0]));
        }
        let back = supply.back.as_ref().map(|back| rails.of(back)).transpose()?;
        if let Some(back) = back.as_ref().filter(|back| nets.contains(&back[0])) {
            return invalid(format!("the return of {} is on {}, which it feeds itself", supply.place.label(), back[0]));
        }
        fed.push(nets);
        backs.push(back);
    }
    // What comes back to each supply (A)
    let mut returned = vec![0.0; config.supplies.len()];
    for load in &config.loads {
        let (on, name) = (net(&load.place)?, load.place.label());
        let Some(supply) = fed.iter().position(|nets| nets.contains(&on)) else {
            return invalid(format!("{name} is on {on}, which no supply feeds"));
        };
        if let Some(back) = &load.back {
            let on = net(back)?;
            if !backs[supply].as_ref().is_some_and(|nets| nets.contains(&on)) {
                let of = config.supplies[supply].place.label();
                return invalid(format!("the return of {name} is on {on}, which doesn't lead back to {of}"));
            }
            returned[supply] += load.amps;
        }
        circuit.fed_by.push(supply);
    }

    let mut add = |terminal: Terminal| {
        terminals.push(terminal);
        terminals.len() - 1
    };
    for (index, supply) in config.supplies.iter().enumerate() {
        let place = add(Terminal::voltage(supply.place.clone(), supply.volts));
        // Voltages are against the first return on each ground. The others only take their current, as holding them at 0 V
        // too would be a wire between them
        let is_first = |nets: &Vec<String>| !backs[..index].iter().flatten().any(|other| other.contains(&nets[0]));
        let back = supply.back.clone().zip(backs[index].as_ref()).map(|(back, nets)| {
            add(if is_first(nets) { Terminal::voltage(back, 0.0) } else { Terminal::current(back, -returned[index]) })
        });
        circuit.supplies.push(EndsOf { place, back });
    }
    for (load, &supply) in config.loads.iter().zip(&circuit.fed_by) {
        let place = add(Terminal::current(load.place.clone(), -load.amps));
        let back = load.back.clone().map(|back| add(Terminal::current(back, load.amps)));
        circuit.loads.push(EndsOf { place, back });
        if load.heats_board {
            let place = match &load.place {
                Place::Pin(pin) => Place::Part(part_of(pin).to_owned()),
                other => other.clone(),
            };
            heat.push(HeatSource { place, power_w: load.heat_w(config.supplies[supply].volts) });
        }
    }
    Ok((terminals, heat, circuit))
}
