//! The resistors that the copper is solved as.
//!
//! Each layer of a net is a grid of nodes, with a resistor from each to the next in x and in y where there is copper
//! between them. Vias are resistors from layer to layer. All nodes at a via or on the pad of a terminal are one.

use serde::{Deserialize, Serialize};

use crate::{LayerMap, PowerResults};

/// What the nodes of a pad or a hole are joined by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinedBy {
    /// Index into [`crate::PowerConfig::terminals`].
    Terminal(usize),
    /// Index into [`crate::PowerConfig::parts`].
    Part(usize),
    /// Index into [`pcb_import::PcbBoard::drills`].
    Via(usize),
}

/// The resistors from each node of a layer to the next one in x, or in y.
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

/// One of the resistors of a layer.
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

impl LayerMap {
    pub fn nodes(&self) -> usize {
        self.voltage_v.len()
    }

    /// The middle of a cell (metres).
    pub fn position_m(&self, node: usize) -> [f64; 2] {
        [0, 1].map(|k| self.origin_m[k] + self.cell_m * [node % self.nx, node / self.nx][k] as f64)
    }

    /// From a node to the next in x, or in y. `None` if there is no copper between them that is connected to a terminal, or
    /// if they are one node.
    pub fn resistor(&self, node: usize, is_y: bool) -> Option<Resistor> {
        let resistors = &self.resistors[usize::from(is_y)];
        let resistance = resistors.resistance_ohm.get(node).copied().filter(|r| r.is_finite())?;
        let across = if is_y { 1 } else { self.nx };
        let covered = |node: usize| f64::from(resistors.covered[node]) / 255.0;
        // Up to the first gap on each side
        let is_beside = |node: &usize| resistors.covered[*node] > 0;
        let row = node / self.nx;
        let on_line = |other: &usize| !is_y || other / self.nx == row;
        let up = (node + across..self.nodes()).step_by(across).take_while(|n| on_line(n) && is_beside(n));
        let down = (1..=node / across).map(|step| node - step * across).take_while(|n| on_line(n) && is_beside(n));
        let width: f64 = covered(node) + up.chain(down).map(covered).sum::<f64>();
        Some(Resistor {
            nodes: [node, node + if is_y { self.nx } else { 1 }],
            resistance_ohm: resistance.into(),
            current_a: resistors.current_a[node].into(),
            covered: covered(node),
            width_m: width * self.cell_m,
        })
    }

    /// What the nodes of a pad or a hole are joined by, if this is one of them.
    pub fn joined_by(&self, node: usize) -> Option<JoinedBy> {
        let at = self.joined.binary_search_by_key(&(node as u32), |(node, _)| *node).ok()?;
        Some(self.joined[at].1)
    }

    /// How much of each cell is copper, as the mean of its sides, from 0 to 1. NaN where the voltage is.
    pub fn copper_share(&self) -> Vec<f32> {
        let [x, y] = &self.resistors;
        let share = |node: usize| {
            if self.voltage_v[node].is_nan() {
                return f32::NAN;
            }
            if self.joined_by(node).is_some() {
                return 1.0;
            }
            let before = |of: &Resistors, step: usize, is_first: bool| if is_first { 0 } else { of.covered[node - step] };
            let sides = [
                x.covered[node],
                before(x, 1, node.is_multiple_of(self.nx)),
                y.covered[node],
                before(y, self.nx, node < self.nx),
            ];
            sides.iter().map(|&side| f32::from(side)).sum::<f32>() / (4.0 * 255.0)
        };
        (0..self.nodes()).map(share).collect()
    }
}

impl PowerResults {
    /// The part of the power in the copper that is lost where it is narrower than this many cells, from 0 to 1. There the
    /// current has little room to bend in, so with a large part, smaller cells give a better result.
    pub fn narrow_share(&self, cells: f64) -> f64 {
        let mut narrow_w = 0.0;
        for layer in &self.layers {
            for (is_y, node) in [false, true].into_iter().flat_map(|is_y| (0..layer.nodes()).map(move |node| (is_y, node))) {
                let of_axis = &layer.resistors[usize::from(is_y)];
                // Looking across is slow, and most of a plane carries next to nothing
                let power = f64::from(of_axis.current_a[node]).powi(2) * f64::from(of_axis.resistance_ohm[node]);
                if power > 1e-9 * self.copper_w
                    && layer.is_narrower(node, is_y, cells)
                {
                    narrow_w += power;
                }
            }
        }
        if self.copper_w > 0.0 { narrow_w / self.copper_w } else { 0.0 }
    }

    /// How many nodes there are, and how many resistors between them on the layers.
    pub fn network_size(&self) -> [usize; 2] {
        let nodes = |layer: &LayerMap| layer.voltage_v.iter().filter(|v| v.is_finite()).count();
        let resistors = |layer: &LayerMap| -> usize {
            layer.resistors.iter().map(|of| of.resistance_ohm.iter().filter(|r| r.is_finite()).count()).sum()
        };
        [self.layers.iter().map(nodes).sum(), self.layers.iter().map(resistors).sum()]
    }
}

impl LayerMap {
    /// Looks no further across than that many cells.
    fn is_narrower(&self, node: usize, is_y: bool, cells: f64) -> bool {
        let covered = &self.resistors[usize::from(is_y)].covered;
        let across = if is_y { 1 } else { self.nx };
        let reach = cells.ceil() as usize + 1;
        let row = node / self.nx;
        let on_line = |other: &usize| (!is_y || other / self.nx == row) && covered[*other] > 0;
        let up = (1..=reach).map(|step| node + step * across).take_while(|n| *n < covered.len() && on_line(n));
        let down = (1..=reach.min(node / across)).map(|step| node - step * across).take_while(on_line);
        let sum: f64 = std::iter::once(node).chain(up).chain(down).map(|n| f64::from(covered[n]) / 255.0).sum();
        // The shares are rounded
        sum < cells - 0.01
    }
}
