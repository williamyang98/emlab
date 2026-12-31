//! The copper of a board as the solver needs it: how much of each line between two cells it covers, and where the pads
//! and barrels are.

use std::f64::consts::PI;

use pcb_import::{CopperLayer, CopperShape, DrillHole, PcbBoard, Polarity, geometry::{intersect_layer_cut, sample_layer_point}};
use sheet_25d::Grid;

use crate::{Place, PowerError};

/// How many cuts share the features that they may cross.
const CUTS_IN_BAND: usize = 32;

/// How much of the line between each node and the next copper covers, 0 to 1: in x, and in y. The line is `at` of the way
/// from one node to the other. There are `kinds` of copper, and `kind_of` a net says which it is, or `None` to leave it out.
pub(crate) fn covered(
    layer: &CopperLayer,
    grid: &Grid,
    at: f64,
    kinds: usize,
    kind_of: impl Fn(Option<&str>) -> Option<usize>,
) -> Vec<[Vec<f64>; 2]> {
    scope::scope!("covered");
    let cell = grid.cell_m;
    let mut shares = vec![[vec![0.0; grid.nodes()], vec![0.0; grid.nodes()]]; kinds];
    let boxes: Vec<_> = layer.features.iter().map(|feature| feature.shape.aabb()).collect();
    for is_y in [false, true] {
        // A cut goes along all lines between two columns, or two rows
        let (cuts, along) = if is_y { (grid.ny - 1, grid.nx) } else { (grid.nx - 1, grid.ny) };
        let half = 0.5 * along as f64 * cell;
        let across = |cut: usize| (cut as f64 + at) * cell;
        let axis = usize::from(is_y);
        let mut band = Vec::new();
        for cut in 0..cuts {
            if cut % CUTS_IN_BAND == 0 {
                let [first, last] = [cut, cut + CUTS_IN_BAND].map(|cut| grid.origin[axis] + across(cut));
                let is_near = |((min, max), _): &(&([f64; 2], [f64; 2]), _)| min[axis] <= last && max[axis] >= first;
                band = boxes.iter().zip(&layer.features).filter(is_near).map(|(_, feature)| feature.clone()).collect();
            }
            let across = across(cut);
            let middle = half - 0.5 * cell;
            let (origin, direction) = if is_y {
                ([grid.origin[0] + middle, grid.origin[1] + across], [1.0, 0.0])
            } else {
                ([grid.origin[0] + across, grid.origin[1] + middle], [0.0, 1.0])
            };
            for interval in intersect_layer_cut(&band, origin, direction, half) {
                let Some(kind) = kind_of(interval.net.as_deref()) else { continue };
                // In cells from the start of the cut
                let [start, end] = [interval.u0, interval.u1].map(|u| ((u + half) / cell).clamp(0.0, along as f64));
                for k in start as usize..(end.ceil() as usize).min(along) {
                    let share = end.min(k as f64 + 1.0) - start.max(k as f64);
                    let node = if is_y { grid.index(k, cut) } else { grid.index(cut, k) };
                    let sum = &mut shares[kind][axis][node];
                    *sum = f64::min(*sum + share.max(0.0), 1.0);
                }
            }
        }
    }
    shares
}

/// Whether a point is in a shape, as [`sheet_25d::Footprint::Area`] asks for it.
pub(crate) type IsInside<'a> = Box<dyn Fn([f64; 2]) -> bool + 'a>;

pub(crate) fn is_inside(shape: &CopperShape) -> IsInside<'_> {
    Box::new(|p| shape.contains_point(p))
}

/// The pads of a [`Place`].
pub(crate) struct Pads {
    /// Index into [`PcbBoard::layers`], and the shape.
    pub shapes: Vec<(usize, CopperShape)>,
    /// Those of a pin may name none.
    pub net: Option<String>,
}

impl Pads {
    pub fn new(board: &PcbBoard, place: &Place) -> Result<Self, PowerError> {
        let missing = || PowerError::NotOnCopper(place.label());
        let pads = match place {
            Place::Pin(name) => {
                let is_pin = |refdes: &Option<String>, pin: &Option<String>| {
                    let (Some(refdes), Some(pin)) = (refdes, pin) else { return false };
                    name.strip_prefix(refdes.as_str()).and_then(|rest| rest.strip_prefix('.')) == Some(pin.as_str())
                };
                let mut pads = Self { shapes: Vec::new(), net: None };
                for (index, layer) in board.layers.iter().enumerate() {
                    for feature in layer.features.iter().filter(|feature| feature.polarity == Polarity::Dark) {
                        if is_pin(&feature.refdes, &feature.pin) {
                            pads.shapes.push((index, feature.shape.clone()));
                            pads.net = pads.net.or_else(|| feature.net.clone());
                        }
                    }
                }
                pads
            }
            Place::Spot { position_m, row, diameter_m } => {
                let index = board.layers.iter().position(|layer| layer.stackup_row == *row).ok_or_else(missing)?;
                let features = &board.layers[index].features;
                let (net, _) = sample_layer_point(features, *position_m).ok_or_else(missing)?;
                let shape = CopperShape::Circle { center: *position_m, radius_m: 0.5 * diameter_m };
                Self { shapes: vec![(index, shape)], net: net.map(str::to_owned) }
            }
        };
        if pads.shapes.is_empty() || pads.net.is_none() { Err(missing()) } else { Ok(pads) }
    }
}

/// The plated barrel of a hole, where it crosses copper layers.
pub(crate) struct Barrel {
    /// Index into [`PcbBoard::drills`].
    pub drill: usize,
    /// The first and the last of [`PcbBoard::layers`] that it reaches, from the top.
    pub layers: [usize; 2],
    /// Of its copper, square to its axis (m²).
    pub section_m2: f64,
}

impl Barrel {
    /// All plated holes that join two layers or more. `order` has the layers of the board from the top.
    pub fn all(board: &PcbBoard, order: &[usize], plating_m: f64) -> Vec<Self> {
        let barrel = |(drill, hole): (usize, &DrillHole)| {
            let [mut top, mut bottom] = [hole.start_layer.min(hole.end_layer), hole.start_layer.max(hole.end_layer)];
            if let Some(stop) = hole.backdrill_to_layer {
                // The end that is drilled out is the one that is closer
                if stop.abs_diff(bottom) <= stop.abs_diff(top) { bottom = bottom.min(stop) } else { top = top.max(stop) }
            }
            let reached = |&at: &usize| (top..=bottom).contains(&board.layers[order[at]].stackup_row);
            let layers = [(0..order.len()).find(reached)?, (0..order.len()).rfind(reached)?];
            // The diameter is that of the outside of the barrel
            let wall = plating_m.min(0.5 * hole.drill_diameter_m);
            let [a, b] = hole.ends();
            let straight = 2.0 * (a[0] - b[0]).hypot(a[1] - b[1]);
            let section_m2 = (PI * (hole.drill_diameter_m - wall) + straight) * wall;
            (hole.plated && layers[0] < layers[1] && section_m2 > 0.0).then_some(Self { drill, layers, section_m2 })
        };
        board.drills.iter().enumerate().filter_map(barrel).collect()
    }
}

/// The layers of the board from the top.
pub(crate) fn from_top(board: &PcbBoard) -> Vec<usize> {
    let mut order: Vec<usize> = (0..board.layers.len()).collect();
    order.sort_by_key(|&layer| board.layers[layer].stackup_row);
    order
}

/// From the middle of one stackup row to that of another below it (metres).
pub(crate) fn distance_m(board: &PcbBoard, upper: usize, lower: usize) -> f64 {
    let rows = &board.stackup.layers;
    let between: f64 = rows[upper + 1..lower].iter().map(|row| row.thickness_m).sum();
    between + 0.5 * (rows[upper].thickness_m + rows[lower].thickness_m)
}
