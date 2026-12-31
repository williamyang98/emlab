//! [`ViaFeature`]: a via on the way of a signal, or the two of a pair, and the ground around it on each layer.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use pcb_import::{
    DrillHole, FeatureRole, PcbBoard, Polarity,
    geometry::{hypot2, intersect_layer_cut},
};

use crate::{
    elements::{Elements, Via},
    openings::{OpeningName, PlaneName, apart_m, is_cut_away},
    path::ViaJump,
    reference::ReferenceNets,
};

/// The antipad of a via is its own discontinuity up to this radius (metres). A larger opening is one
/// in the plane, which the cuts have to see.
const MAX_VIA_ZONE_M: f64 = 1.0e-3;
/// Ground vias further from a via's barrel than this don't count as its return vias (metres).
pub const MAX_RETURN_VIA_DISTANCE_M: f64 = 4.0e-3;
/// Ground that starts further from a via than this isn't a plane that it goes through (metres).
pub const MAX_ANTIPAD_RADIUS_M: f64 = 2.0e-3;
/// How much wider than its drill a pad is at least (metres).
const MIN_PAD_RING_M: f64 = 0.10e-3;

/// A via on the way, or the two of a pair, as measured on the board.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaFeature {
    pub jump: ViaJump,
    /// The other one of a pair.
    pub partner: Option<ViaJump>,
    /// Distance from port 1 (metres).
    pub distance_m: f64,
    /// Height between the two trace layers (metres).
    pub length_m: f64,
    /// Of the trace that leads to it, and of the one that leaves it (metres).
    pub entry_width_m: Option<f64>,
    pub exit_width_m: Option<f64>,
    /// Of its pad on the entry layer (metres), as drilled, drawn or guessed.
    pub pad_diameter_m: f64,
    /// Each copper layer of the board, from the top down.
    pub layers: Vec<ViaLayer>,
    /// The ground vias within [`MAX_RETURN_VIA_DISTANCE_M`] of a barrel that join the planes of `return_layers`, closest
    /// first. A ground pour beside the trace stands for the planes next to it. The return current changes layers in them.
    pub ground_vias: Vec<DrillHole>,
    /// Those that are as close, but don't join these planes, closest first. They make no difference.
    #[serde(default)]
    pub other_ground_vias: Vec<DrillHole>,
    /// Stackup rows of the closest ground above and below the trace that leads to it, and of that of the trace that
    /// leaves it. The return current moves from the first to the second.
    #[serde(default)]
    pub return_layers: [Vec<usize>; 2],
    /// The traces this close to a barrel belong to the via (metres). They are inside its antipad, and too short to be a
    /// line.
    pub zone_radius_m: f64,
    /// The ground around it, which the return current goes between.
    #[serde(default)]
    pub planes: Vec<PlaneName>,
}

/// A copper layer where a via goes through it or past it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaLayer {
    /// Stackup row.
    pub layer: usize,
    /// The path enters or leaves the via here.
    pub has_traces: bool,
    /// The hole goes through it.
    pub is_drilled: bool,
    /// Of the via's pad on this layer (metres), if it has one.
    pub pad_diameter_m: Option<f64>,
    /// How far the ground stays from the via's centre (metres). `None` without ground around it.
    pub ground_radius_m: Option<f64>,
    /// The two vias of a pair share one opening in the ground, which is as wide between them as beside them.
    pub is_slot: bool,
    /// The opening of the planes that the via is in, and that of the other one of a pair.
    #[serde(default)]
    pub openings: [Option<OpeningName>; 2],
}

/// A place where one or two traces of a path change layers.
pub(crate) struct ViaPlace<'a> {
    pub elements: &'a Elements,
    pub jump: &'a ViaJump,
    pub partner: Option<&'a ViaJump>,
    pub distance_m: f64,
    pub length_m: f64,
    pub entry_width_m: Option<f64>,
    pub exit_width_m: Option<f64>,
}

/// Height between the two trace layers of `jump` (metres).
pub(crate) fn height_m(board: &PcbBoard, jump: &ViaJump) -> f64 {
    let z_spans = board.stackup.z_spans_from_bottom();
    let z_mid = |row: usize| 0.5 * (z_spans[row].0 + z_spans[row].1);
    (z_mid(jump.entry_layer) - z_mid(jump.exit_layer)).abs().max(0.1e-3)
}

impl ViaFeature {
    /// `nets` are those of the trace or the pair.
    pub(crate) fn measure(board: &PcbBoard, references: &ReferenceNets, nets: &[&str], place: &ViaPlace<'_>) -> Self {
        let jump = place.jump;
        let layers = ground_around_both(board, references, nets, place);
        let element = element_of(board, place.elements, jump);
        let pad_diameter_m = pad_diameter(&element, jump);
        let around = |row: usize, jump: Option<&ViaJump>| {
            Some(place.elements.opening_at(row, jump?.center)?.name())
        };
        let layers = layers.into_iter().map(|layer| ViaLayer {
            pad_diameter_m: pad_diameter_on(&element, jump, &layer, pad_diameter_m),
            openings: [Some(jump), place.partner].map(|jump| around(layer.layer, jump)),
            ..layer
        });
        let mut via = Self {
            jump: jump.clone(),
            partner: place.partner.cloned(),
            distance_m: place.distance_m,
            length_m: place.length_m,
            entry_width_m: place.entry_width_m,
            exit_width_m: place.exit_width_m,
            pad_diameter_m,
            layers: layers.collect(),
            ground_vias: Vec::new(),
            other_ground_vias: Vec::new(),
            return_layers: [Vec::new(), Vec::new()],
            zone_radius_m: zone_radius(board, place.elements, references, nets, jump),
            planes: Vec::new(),
        };
        via.planes = planes_around(place.elements, references, &via);
        via.return_layers = [jump.entry_layer, jump.exit_layer].map(|row| via.grounds_beside(row));
        let is_ground = |hole: &DrillHole| hole.net.as_deref().is_some_and(|net| references.holds(net));
        let grounds = place.elements.vias.iter().filter(|other| is_ground(&other.hole));
        let near = grounds.map(|other| (via.distance_to_barrel(other.hole.center), other));
        let mut near: Vec<(f64, &Via)> = near.filter(|(away_m, _)| *away_m <= MAX_RETURN_VIA_DISTANCE_M).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let joined = near.iter().map(|(_, other)| via.with_planes_beside_pours(via.grounds_joined_by(board, other)));
        let joined: Vec<Vec<usize>> = joined.collect();
        for ((_, other), is_return) in near.iter().zip(return_vias(&via.return_layers, &joined)) {
            let list = if is_return { &mut via.ground_vias } else { &mut via.other_ground_vias };
            list.push(other.hole.clone());
        }
        via
    }

    /// Stackup rows of the closest ground above and below a trace on stackup row `row`. Without any, that beside it.
    fn grounds_beside(&self, row: usize) -> Vec<usize> {
        let grounds = || self.layers.iter().filter(|layer| layer.ground_radius_m.is_some()).map(|layer| layer.layer);
        let above = grounds().filter(|&other| other < row).max();
        let below = grounds().filter(|&other| other > row).min();
        let closest: Vec<usize> = above.into_iter().chain(below).collect();
        if closest.is_empty() { grounds().filter(|&other| other == row).collect() } else { closest }
    }

    /// Stackup rows of the ground around this via that `other` touches. Its own pad isn't enough: in 3D, a via that
    /// goes through a plane without touching it makes no difference, even if it is only 0.1 mm away.
    fn grounds_joined_by(&self, board: &PcbBoard, other: &Via) -> Vec<usize> {
        /// Between a pad and the copper that it is on, from rounding (metres).
        const TOUCHES_M: f64 = 0.01e-3;
        let hole = &other.hole;
        let rows = hole.start_layer.min(hole.end_layer)..=hole.start_layer.max(hole.end_layer);
        let grounds = self.layers.iter().filter(|layer| layer.ground_radius_m.is_some() && rows.contains(&layer.layer));
        let is_joined = |row: usize| {
            let Some(layer) = board.layer_by_row(row) else { return false };
            // The spokes of a thermal relief end at the pad
            let pad_radius_m = other.pad_diameter_m(row).map_or(0.0, |pad_m| 0.5 * pad_m);
            let reach_m = other.reach_m().max(pad_radius_m + TOUCHES_M);
            // Only one of two planes on a layer is around this via
            let on_layer = self.planes.iter().filter(|plane| plane.layer == row);
            let nets: Vec<&Option<String>> = on_layer.map(|plane| &plane.net).collect();
            layer.features.iter().enumerate().any(|(i, feat)| {
                feat.role == FeatureRole::Pour
                    && feat.polarity == Polarity::Dark
                    && (feat.net.is_none() || feat.net == hole.net)
                    && (nets.is_empty() || nets.contains(&&feat.net))
                    && feat.shape.distance_to_point(hole.center) <= reach_m
                    && !is_cut_away(&layer.features, i, hole.center, reach_m)
            })
        };
        grounds.map(|layer| layer.layer).filter(|&row| is_joined(row)).collect()
    }

    /// Adds the planes that the return current gets to through a pour beside the trace, to the stackup rows that a via
    /// `joined`. In 3D, a via that joins such a pour is as good as one that joins the plane next to it, which can be a
    /// supply. If there is no plane, the pour of the one trace is that of the other.
    fn with_planes_beside_pours(&self, mut joined: Vec<usize>) -> Vec<usize> {
        for (row, planes) in [self.jump.entry_layer, self.jump.exit_layer].into_iter().zip(&self.return_layers) {
            if joined.contains(&row) && !self.return_layers.iter().flatten().any(|&plane| plane == row) {
                joined.extend(planes.iter().filter(|plane| !joined.contains(plane)).copied().collect::<Vec<_>>());
            }
        }
        joined
    }

    /// Those that it or the other one of a pair is in, on all layers.
    pub fn openings(&self) -> impl Iterator<Item = &OpeningName> {
        self.layers.iter().flat_map(|layer| layer.openings.iter().flatten())
    }

    /// Its centre, or the middle of a pair (metres).
    pub fn center(&self) -> [f64; 2] {
        let p = self.jump.center;
        let n = self.partner.as_ref().map_or(p, |n| n.center);
        [0.5 * (p[0] + n[0]), 0.5 * (p[1] + n[1])]
    }

    /// Between the barrels of a pair (metres).
    pub fn pitch_m(&self) -> Option<f64> {
        let (p, n) = (self.jump.center, self.partner.as_ref()?.center);
        Some(hypot2(p[0] - n[0], p[1] - n[1]))
    }

    /// The centre of each barrel (metres).
    pub fn barrels(&self) -> Vec<[f64; 2]> {
        [Some(&self.jump), self.partner.as_ref()].into_iter().flatten().map(|b| b.center).collect()
    }

    /// From `at` to the centre of the closer barrel (metres).
    pub fn distance_to_barrel(&self, at: [f64; 2]) -> f64 {
        let distances = self.barrels().into_iter().map(|b| hypot2(at[0] - b[0], at[1] - b[1]));
        distances.fold(f64::INFINITY, f64::min)
    }

    /// How far ground probably stays from its centre if there is none around it (metres).
    pub fn guessed_antipad_radius_m(&self) -> f64 {
        guessed_antipad_radius(self.jump.drill.drill_diameter_m, self.pad_diameter_m)
    }
}

/// Which vias the return current takes from one of the layers `from` to one of `to`, given the layers that each via
/// `joined`. Several can do it together, if they meet at a plane in between. If it stays in the same planes, all of them.
fn return_vias([from, to]: &[Vec<usize>; 2], joined: &[Vec<usize>]) -> Vec<bool> {
    let ways = from.iter().flat_map(|&a| to.iter().map(move |&b| (a.min(b), a.max(b))));
    let ways: Vec<(usize, usize)> = ways.filter(|(a, b)| a != b && from != to).collect();
    let mut is_return = vec![ways.is_empty(); joined.len()];
    for (top, bottom) in ways {
        let between = |rows: &Vec<usize>| rows.iter().copied().filter(|row| (top..=bottom).contains(row)).collect();
        let links: Vec<Vec<usize>> = joined.iter().map(between).collect();
        let mut reached = vec![top];
        while let Some(link) = links.iter().find(|link| {
            link.iter().any(|row| reached.contains(row)) && link.iter().any(|row| !reached.contains(row))
        }) {
            reached.extend(link);
        }
        if reached.contains(&bottom) {
            for (is_return, link) in is_return.iter_mut().zip(&links) {
                *is_return |= link.len() > 1 && link.iter().any(|row| reached.contains(row));
            }
        }
    }
    is_return
}

fn guessed_antipad_radius(drill_diameter_m: f64, pad_diameter_m: f64) -> f64 {
    (0.5 * pad_diameter_m + 0.20e-3).max(0.5 * drill_diameter_m + 0.25e-3)
}

/// See [`ViaFeature::planes`].
fn planes_around(elements: &Elements, references: &ReferenceNets, via: &ViaFeature) -> Vec<PlaneName> {
    /// Just past the edge of the ground (metres).
    const PAST_M: f64 = 20.0e-6;
    let mut found: Vec<PlaneName> = Vec::new();
    for layer in &via.layers {
        let Some(radius_m) = layer.ground_radius_m else { continue };
        let around: Vec<[f64; 2]> = (0..16)
            .map(|k| {
                let (sin, cos) = (TAU * f64::from(k) / 16.0).sin_cos();
                [via.jump.center[0] + (radius_m + PAST_M) * cos, via.jump.center[1] + (radius_m + PAST_M) * sin]
            })
            .collect();
        let on_layer = elements.planes.iter().filter(|plane| plane.layer == layer.layer);
        let is_ground = |net: Option<&str>| net.is_none_or(|net| references.holds(net));
        let grounds = on_layer.filter(|plane| is_ground(plane.net.as_deref()));
        found.extend(grounds.filter(|plane| around.iter().any(|&p| plane.contains(p))).map(|plane| plane.name()));
    }
    found
}

/// See [`ViaFeature::zone_radius_m`].
pub(crate) fn zone_radius(
    board: &PcbBoard,
    elements: &Elements,
    references: &ReferenceNets,
    nets: &[&str],
    jump: &ViaJump,
) -> f64 {
    let layers = ground_around(board, references, nets, jump).into_iter();
    let radii = layers.filter(|layer| layer.is_drilled).filter_map(|layer| layer.ground_radius_m);
    let guessed = || guessed_antipad_radius(jump.drill.drill_diameter_m, pad_diameter(&element_of(board, elements, jump), jump));
    radii.reduce(f64::max).unwrap_or_else(guessed).min(MAX_VIA_ZONE_M)
}

/// The ground around `jump` on each copper layer. The pads aren't measured yet.
fn ground_around(board: &PcbBoard, references: &ReferenceNets, nets: &[&str], jump: &ViaJump) -> Vec<ViaLayer> {
    let layers = board.stackup.layers.iter().enumerate();
    layers
        .filter(|(_, layer)| layer.is_copper())
        .map(|(row, _)| ViaLayer {
            layer: row,
            has_traces: row == jump.entry_layer || row == jump.exit_layer,
            is_drilled: (jump.drill.start_layer..=jump.drill.end_layer).contains(&row),
            pad_diameter_m: None,
            ground_radius_m: measure_ground_radius_m(board, jump.center, row, nets, references)
                .filter(|&radius_m| radius_m <= MAX_ANTIPAD_RADIUS_M),
            is_slot: false,
            openings: [None; 2],
        })
        .collect()
}

/// The two vias of a pair have the same model, so this is the mean of both. One without ground around it counts as one
/// with the largest opening.
fn ground_around_both(
    board: &PcbBoard,
    references: &ReferenceNets,
    nets: &[&str],
    place: &ViaPlace<'_>,
) -> Vec<ViaLayer> {
    let mut layers = ground_around(board, references, nets, place.jump);
    let Some(partner) = place.partner else { return layers };
    let barrels = [place.jump.center, partner.center];
    for (layer, other) in layers.iter_mut().zip(ground_around(board, references, nets, partner)) {
        let radii = [layer.ground_radius_m, other.ground_radius_m];
        layer.ground_radius_m = (radii != [None, None])
            .then(|| 0.5 * radii.map(|radius_m| radius_m.unwrap_or(MAX_ANTIPAD_RADIUS_M)).iter().sum::<f64>());
        layer.is_slot = layer.is_drilled
            && layer.ground_radius_m.is_some_and(|radius_m| {
                is_slot(board, references, nets, barrels, layer.layer, radius_m)
            });
    }
    layers
}

/// Whether the ground on stackup row `row` has one slot round both vias of a pair rather than a circle of
/// `radius_m` round each: which of the two its opening halfway between them is closer to.
fn is_slot(
    board: &PcbBoard,
    references: &ReferenceNets,
    nets: &[&str],
    [p, n]: [[f64; 2]; 2],
    row: usize,
    radius_m: f64,
) -> bool {
    let half_pitch_m = 0.5 * hypot2(p[0] - n[0], p[1] - n[1]);
    // Circles that don't meet have copper between them
    let of_circles_m = (radius_m.powi(2) - half_pitch_m.powi(2)).max(0.0).sqrt();
    let opening_m = measure_opening_between_m(board, [p, n], row, nets, references);
    opening_m.is_none_or(|opening_m| opening_m > 0.5 * (of_circles_m + radius_m))
}

/// The via that the path goes through at `jump`. One that a script made up isn't on the board, and has no pads there.
fn element_of(board: &PcbBoard, elements: &Elements, jump: &ViaJump) -> Via {
    let is_it = |via: &&Via| apart_m(via.hole.center, jump.center) < 1.0e-9 && via.hole.net == jump.drill.net;
    elements.vias.iter().find(is_it).cloned().unwrap_or_else(|| Via::measure(board, &jump.drill, None))
}

/// The pad of a via on its entry layer, as drilled, drawn or guessed (metres).
fn pad_diameter(via: &Via, jump: &ViaJump) -> f64 {
    let drill = &jump.drill;
    let measured = || via.pad_diameter_m(jump.entry_layer);
    drill
        .pad_diameter_m
        .or_else(measured)
        .unwrap_or(drill.drill_diameter_m + 0.25e-3)
        .max(drill.drill_diameter_m + MIN_PAD_RING_M)
}

/// The pad of the via of `jump` on `layer` (metres), as drawn. Without a drawn one, the layer that the trace leaves
/// on has that of the entry layer, and the others have none.
fn pad_diameter_on(via: &Via, jump: &ViaJump, layer: &ViaLayer, of_entry_m: f64) -> Option<f64> {
    let drill_m = jump.drill.drill_diameter_m;
    if layer.layer == jump.entry_layer {
        return Some(of_entry_m);
    }
    let drawn = via.pad_diameter_m(layer.layer);
    let drawn = drawn.filter(|&pad_m| layer.is_drilled && pad_m > drill_m);
    drawn.map(|pad_m| pad_m.max(drill_m + MIN_PAD_RING_M)).or(layer.has_traces.then_some(of_entry_m))
}

/// Measures how far the ground on `stackup_row`, a plane or a pour, stays from `center` (metres),
/// past the pads and traces of `signals`. `None` if there is none around it.
///
/// This is the median of 16 directions, so that a trace that leaves the pad, or the clearance of the
/// other via of a pair, doesn't count.
pub fn measure_ground_radius_m(
    board: &PcbBoard,
    center: [f64; 2],
    stackup_row: usize,
    signals: &[&str],
    references: &ReferenceNets,
) -> Option<f64> {
    const DIRECTIONS: usize = 16;
    const MAX_RADIUS_M: f64 = 4.0e-3;
    let layer = board.layer_by_row(stackup_row)?;
    let mut radii: Vec<f64> = (0..DIRECTIONS)
        .filter_map(|k| {
            let (sin, cos) = (TAU * k as f64 / DIRECTIONS as f64).sin_cos();
            let cut = intersect_layer_cut(&layer.features, center, [cos, sin], MAX_RADIUS_M);
            let mut ground = cut.iter().filter(|iv| {
                let is_signal = iv.net.as_deref().is_some_and(|net| signals.contains(&net));
                !is_signal && references.holds_copper(iv.net.as_deref(), iv.role)
            });
            ground.find(|iv| iv.u1 > 1e-6).map(|iv| iv.u0.max(0.0))
        })
        .collect();
    radii.sort_by(f64::total_cmp);
    // Ground on one side only isn't around it
    (radii.len() > DIRECTIONS / 2).then(|| radii[radii.len() / 2])
}

/// How far the ground on `stackup_row` stays from the line between the vias of a pair at `barrels` (metres), square
/// to that line and halfway along it: 0 if there is ground on it, and `None` if there is none beside it. Two round
/// antipads are narrower there than beside the vias, and a slot isn't.
pub fn measure_opening_between_m(
    board: &PcbBoard,
    [p, n]: [[f64; 2]; 2],
    stackup_row: usize,
    signals: &[&str],
    references: &ReferenceNets,
) -> Option<f64> {
    const MAX_WIDTH_M: f64 = 4.0e-3;
    let layer = board.layer_by_row(stackup_row)?;
    let along = [n[0] - p[0], n[1] - p[1]];
    let pitch_m = along[0].hypot(along[1]);
    if pitch_m <= 0.0 {
        return None;
    }
    let across = [-along[1] / pitch_m, along[0] / pitch_m];
    // A bridge of copper between the vias need not be exactly halfway
    let openings = [0.4, 0.5, 0.6].into_iter().flat_map(|share| {
        let at = [p[0] + share * along[0], p[1] + share * along[1]];
        let cut = intersect_layer_cut(&layer.features, at, across, MAX_WIDTH_M);
        let ground = cut.into_iter().filter(|iv| {
            let is_signal = iv.net.as_deref().is_some_and(|net| signals.contains(&net));
            !is_signal && references.holds_copper(iv.net.as_deref(), iv.role)
        });
        ground.map(|iv| iv.u0.max(-iv.u1).max(0.0)).collect::<Vec<_>>()
    });
    openings.min_by(f64::total_cmp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pcb_import::{CopperFeature, Polarity};

    #[test]
    fn the_antipad_is_as_large_as_it_is_drawn() {
        let board = PcbBoard::demo_4layer_single_ended();
        let references = ReferenceNets::new(&board, None);
        let radius_m = measure_ground_radius_m(&board, [12.0e-3, 2.0e-3], 2, &["SIG1"], &references).unwrap();
        assert!((radius_m - 0.55e-3).abs() < 1e-6, "{radius_m}");
    }

    /// Halfway between the vias, round antipads are 0.6 mm wide, and a slot as wide as beside them.
    #[test]
    fn a_slot_is_wider_between_the_vias_than_two_circles() {
        let (p, n) = ([10.0e-3, 0.4e-3], [10.0e-3, -0.4e-3]);
        let mut board = PcbBoard::demo_4layer_differential();
        let mut slot = CopperFeature::trace_segment(p, n, 1.0e-3, "");
        (slot.polarity, slot.net) = (Polarity::Clear, None);
        board.layers.iter_mut().find(|layer| layer.stackup_row == 2).unwrap().features.push(slot);
        let references = ReferenceNets::new(&board, None);
        for (row, expected) in [(2, 0.5e-3), (4, 0.3e-3)] {
            let opening_m = measure_opening_between_m(&board, [p, n], row, &["USB_DP", "USB_DN"], &references).unwrap();
            assert!((opening_m - expected).abs() < 1e-6, "L{row}: {opening_m}");
        }
    }
}
