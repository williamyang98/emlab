//! What flows through each port, so that each that is held at a voltage has it between its own two sides.
//!
//! The network alone only knows voltages within a piece of connected copper. So it is solved once with the currents that are
//! given, and once with 1 A through each port with a voltage. How much of each of those there is, and how far each piece is
//! above 0 V, are then the few unknowns of a small dense system.
//!
//! @design(solver/electrothermal_25d#ports-with-a-voltage)

use std::collections::BTreeMap;

use crate::{
    Drive, ElectrothermalError, PortId,
    network::{Mesh, Sets, Solver},
};

/// What flows into copper that no voltage holds may differ from what flows out by this part of it.
const BALANCE: f64 = 1e-9;
/// Two ports are in parallel if what is between them is less than this part of the largest resistance.
const SINGULAR: f64 = 1e-9;

/// A port with what it is driven by, and the unknown of each side. Without a minus side it returns at 0 V, outside of all
/// copper.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DrivenPort {
    pub id: PortId,
    pub plus: u32,
    pub minus: Option<u32>,
    pub drive: Drive,
}

impl DrivenPort {
    /// What 1 A through it puts into the copper.
    fn ends(&self) -> impl Iterator<Item = (u32, f64)> + use<> {
        [(self.plus, 1.0)].into_iter().chain(self.minus.map(|minus| (minus, -1.0)))
    }

    fn voltage(&self) -> Option<f64> {
        if let Drive::Voltage(volts) = self.drive { Some(volts) } else { None }
    }

    fn amps(&self) -> Option<f64> {
        if let Drive::Current(amps) = self.drive { Some(amps) } else { None }
    }
}

/// The voltage of each unknown of the mesh, NaN where nothing is driven, and the current of each port.
pub(crate) fn solve(
    mesh: &Mesh,
    solver: &mut Solver,
    ports: &[DrivenPort],
    name: impl Fn(PortId) -> String,
) -> Result<(Vec<f64>, Vec<f64>), ElectrothermalError> {
    let held: Vec<(&DrivenPort, f64)> = ports.iter().filter_map(|port| Some((port, port.voltage()?))).collect();
    for (port, _) in &held {
        if port.minus == Some(port.plus) {
            let reason = format!("the two sides of '{}' touch each other, so there can't be a voltage between them", name(port.id));
            return Err(ElectrothermalError::InvalidPoint(reason));
        }
    }

    // The pieces that a port touches, and what the given currents put into each, also without the signs
    let mut pieces: BTreeMap<u32, usize> = BTreeMap::new();
    for (unknown, _) in ports.iter().flat_map(DrivenPort::ends) {
        let next = pieces.len();
        pieces.entry(solver.piece_of(unknown)).or_insert(next);
    }
    let piece = |unknown: u32| pieces[&solver.piece_of(unknown)];
    let mut given = vec![[0.0f64; 2]; pieces.len()];
    let mut sources = vec![vec![0.0; mesh.unknowns()]; 1 + held.len()];
    for port in ports {
        let Some(amps) = port.amps() else { continue };
        for (unknown, sign) in port.ends() {
            sources[0][unknown as usize] += sign * amps;
            let [sum, total] = &mut given[piece(unknown)];
            (*sum, *total) = (*sum + sign * amps, *total + amps.abs());
        }
    }
    for ((port, _), sources) in held.iter().zip(&mut sources[1..]) {
        port.ends().for_each(|(unknown, sign)| sources[unknown as usize] += sign);
    }
    let solved = solver.solve(&sources)?;
    let piece = |unknown: u32| pieces[&solver.piece_of(unknown)];

    // Pieces that a voltage ties together, where the last one is 0 V outside of all copper
    let outside = pieces.len();
    let mut tied = Sets::new(outside + 1);
    for (port, _) in &held {
        tied.join(piece(port.plus) as u32, port.minus.map_or(outside, piece) as u32);
    }
    let group: Vec<u32> = (0..=outside as u32).map(|piece| tied.first(piece)).collect();

    // The currents of `held`, and then the voltage that is added to each piece
    let unknowns = held.len() + pieces.len();
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(unknowns);
    let mut largest = 0.0f64;
    for (port, volts) in &held {
        let mut row = vec![0.0; unknowns + 1];
        row[unknowns] = *volts;
        for (unknown, sign) in port.ends() {
            row[unknowns] -= sign * solved[0][unknown as usize];
            for (k, of_one) in solved[1..].iter().enumerate() {
                row[k] += sign * of_one[unknown as usize];
            }
            row[held.len() + piece(unknown)] += sign;
        }
        largest = row[..held.len()].iter().fold(largest, |largest, ohm| largest.max(ohm.abs()));
        rows.push(row);
    }
    let mut has_zero = vec![false; outside + 1];
    has_zero[group[outside] as usize] = true;
    for (at, [sum, _]) in given.iter().enumerate() {
        let mut row = vec![0.0; unknowns + 1];
        let of = group[at] as usize;
        if std::mem::replace(&mut has_zero[of], true) {
            // As much flows in as out
            row[unknowns] = -sum;
            for (k, (port, _)) in held.iter().enumerate() {
                row[k] = port.ends().filter(|(unknown, _)| piece(*unknown) == at).map(|(_, sign)| sign).sum();
            }
        } else {
            // That would say nothing new for the last piece of a group, if the given currents add up
            let members = || (0..outside).filter(|&other| group[other] as usize == of);
            let [sum, total] = members().fold([0.0; 2], |[a, b], piece| [a + given[piece][0], b + given[piece][1]]);
            if sum.abs() > BALANCE * total {
                let is_here = |port: &&DrivenPort| port.ends().any(|(unknown, _)| group[piece(unknown)] as usize == of);
                let first = ports.iter().filter(|port| port.amps().is_some()).find(is_here);
                return Err(ElectrothermalError::Unbalanced { port: first.map_or_else(String::new, |port| name(port.id)), excess_a: sum });
            }
            // So there is a place for what is 0 V
            let zero = zero_of(ports, |unknown| group[piece(unknown)] as usize == of);
            row[unknowns] = -solved[0][zero as usize];
            for (k, of_one) in solved[1..].iter().enumerate() {
                row[k] = of_one[zero as usize];
            }
            row[held.len() + piece(zero)] = 1.0;
        }
        rows.push(row);
    }
    let found = eliminate(rows, SINGULAR * largest).ok_or_else(|| {
        let names: Vec<String> = held.iter().map(|(port, _)| name(port.id)).collect();
        let reason = format!("{} hold the same copper, so how much flows through each can't be known", names.join(" and "));
        ElectrothermalError::InvalidPoint(reason)
    })?;

    let (amps, offsets) = found.split_at(held.len());
    let mut voltages = solved[0].clone();
    for (of_one, amps) in solved[1..].iter().zip(amps) {
        voltages.iter_mut().zip(of_one).for_each(|(voltage, one)| *voltage += amps * one);
    }
    for (unknown, voltage) in voltages.iter_mut().enumerate().filter(|(_, voltage)| voltage.is_finite()) {
        *voltage += offsets[piece(unknown as u32)];
    }
    let mut amps = amps.iter();
    let currents = ports.iter().map(|port| port.amps().or_else(|| amps.next().copied()).unwrap_or_default());
    Ok((voltages, currents.collect()))
}

/// Where the voltage is 0 in copper that isn't tied to the outside: at the minus side of its first port with a voltage, or
/// else of its first port.
fn zero_of(ports: &[DrivenPort], is_here: impl Fn(u32) -> bool) -> u32 {
    let minus = |is_held: bool| {
        let of_kind = ports.iter().filter(move |port| port.voltage().is_some() == is_held);
        of_kind.filter_map(|port| port.minus).find(|&unknown| is_here(unknown))
    };
    let any = || ports.iter().map(|port| port.plus).find(|&unknown| is_here(unknown));
    minus(true).or_else(|| minus(false)).or_else(any).unwrap_or_default()
}

/// Solves a dense system, whose rows end with the right side. `None` if a pivot isn't larger than `least`.
fn eliminate(mut rows: Vec<Vec<f64>>, least: f64) -> Option<Vec<f64>> {
    let n = rows.len();
    for k in 0..n {
        let best = (k..n).max_by(|&a, &b| rows[a][k].abs().total_cmp(&rows[b][k].abs()))?;
        rows.swap(k, best);
        let pivot = rows[k].clone();
        if pivot[k].is_nan() || pivot[k].abs() <= least {
            return None;
        }
        for (_, row) in rows.iter_mut().enumerate().filter(|(other, row)| *other != k && row[k] != 0.0) {
            let factor = row[k] / pivot[k];
            row[k..].iter_mut().zip(&pivot[k..]).for_each(|(value, pivot)| *value -= factor * pivot);
        }
    }
    Some(rows.iter().enumerate().map(|(k, row)| row[n] / row[k]).collect())
}

/// One contact of a driven port, to share what flows out of a pad between all that are on it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PinOfPort {
    /// Of the driven ports.
    pub port: usize,
    pub side: usize,
    pub contact: usize,
    /// Pins with the same one are one piece of copper, as their pads touch.
    pub pad: u32,
}

/// The current of each pin into the copper (A), in the order of `pins`. `of_side` has what each side of each driven port puts
/// in, and `out_of_pad` what flows from a pad into the copper around it.
pub(crate) fn pin_currents(pins: &[PinOfPort], of_side: impl Fn(usize, usize) -> f64, out_of_pad: impl Fn(u32) -> f64) -> Vec<f64> {
    let same_side = |pin: &PinOfPort| pins.iter().filter(|other| (other.port, other.side) == (pin.port, pin.side)).collect::<Vec<_>>();
    // One with a single pad needs no sharing
    let is_alone = |pin: &PinOfPort| same_side(pin).iter().all(|other| other.pad == pin.pad);
    let alone: Vec<bool> = pins.iter().map(is_alone).collect();
    let on_pad = |pin: &PinOfPort| same_side(pin).iter().filter(|other| other.pad == pin.pad).count() as f64;
    let rest = |pad: u32| {
        let taken = pins.iter().zip(&alone).filter(|(pin, is_alone)| **is_alone && pin.pad == pad);
        out_of_pad(pad) - taken.map(|(pin, _)| of_side(pin.port, pin.side) / on_pad(pin)).sum::<f64>()
    };
    let share = |(pin, &is_alone): (&PinOfPort, &bool)| {
        let own = of_side(pin.port, pin.side);
        if is_alone {
            return own / on_pad(pin);
        }
        // Which of several ports a pad belongs to can't be known, so they share it by their currents
        let mut others: Vec<(usize, usize)> = Vec::new();
        for (other, _) in pins.iter().zip(&alone).filter(|(other, is_alone)| !**is_alone && other.pad == pin.pad) {
            if !others.contains(&(other.port, other.side)) {
                others.push((other.port, other.side));
            }
        }
        let total: f64 = others.iter().map(|&(port, side)| of_side(port, side).abs()).sum();
        let part = if others.len() == 1 || total == 0.0 { 1.0 / others.len() as f64 } else { own.abs() / total };
        part * rest(pin.pad) / on_pad(pin)
    };
    pins.iter().zip(&alone).map(share).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dense_system_is_solved_or_refused() {
        let found = eliminate(vec![vec![0.0, 2.0, 4.0], vec![3.0, 1.0, 5.0]], 1e-12).unwrap();
        assert!((found[0] - 1.0).abs() < 1e-12 && (found[1] - 2.0).abs() < 1e-12);
        assert_eq!(eliminate(vec![vec![1.0, 1.0, 1.0], vec![1.0, 1.0, 2.0]], 1e-12), None);
    }

    /// A chip on two pads, one of which another port with a single pin also returns to.
    #[test]
    fn a_pad_of_two_ports_is_shared() {
        let pin = |port, contact, pad| PinOfPort { port, side: 1, contact, pad };
        let pins = [pin(0, 0, 7), pin(0, 1, 8), pin(1, 0, 8)];
        let currents = pin_currents(&pins, |port, _| [1.0, 0.25][port], |pad| if pad == 7 { 0.4 } else { 0.85 });
        for (found, expected) in currents.iter().zip([0.4, 0.6, 0.25]) {
            assert!((found - expected).abs() < 1e-12, "{currents:?}");
        }
    }
}
