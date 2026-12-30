//! The gaps in the planes that a trace goes over.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

use pcb_import::{
    CopperFeature, FeatureRole, PcbBoard,
    geometry::{hypot2, sample_layer_point},
};

use crate::{elements::Elements, openings::{Opening, OpeningName}, path::TracePath, reference::ReferenceNets};

/// Gaps shorter than this along the trace hardly matter, and are too fine to solve (metres).
const MIN_GAP_M: f64 = 0.1e-3;
/// A gap that goes further than this from the trace has no end that matters here (metres).
pub const MAX_REACH_M: f64 = 6.0e-3;
const CELL_M: f64 = 0.1e-3;
const MAX_CELLS: usize = 1200;

/// A gap in the plane above or below a trace, which the trace goes over.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaneGap {
    /// Stackup row of the plane.
    pub layer: usize,
    pub trace_layer: usize,
    /// Metres from the start of the path.
    pub range_m: [f64; 2],
    /// Middle of the trace over it, on the board (metres).
    pub at: [f64; 2],
    /// Straight across the trace there.
    pub across: [f64; 2],
    /// Of the trace there.
    pub width_m: f64,
    /// Its area as squares: their middles on the board, and their size (metres).
    pub cells: Vec<[f64; 2]>,
    pub side_m: f64,
    /// The opening of the planes that it is in. `None` if it is beside the planes of the layer.
    #[serde(default)]
    pub opening: Option<OpeningName>,
}

/// Points along a path: distance from its start, position, direction of a cut, and width of the trace.
pub(crate) type PathPoint = (f64, [f64; 2], [f64; 2], f64);

/// The gaps under a stretch of trace on `trace_layer`. Also returns the ranges of those without an end near the
/// trace, which can't be solved.
pub(crate) fn find_gaps(
    board: &PcbBoard,
    elements: &Elements,
    references: &ReferenceNets,
    paths: &[TracePath],
    trace_layer: usize,
    points: &[PathPoint],
) -> (Vec<PlaneGap>, Vec<[f64; 2]>) {
    scope::scope!("find_gaps");
    let (mut found, mut endless) = (Vec::new(), Vec::new());
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for (_, p, ..) in points {
        for i in 0..2 {
            min[i] = min[i].min(p[i] - 1.5 * MAX_REACH_M);
            max[i] = max[i].max(p[i] + 1.5 * MAX_REACH_M);
        }
    }
    let near = |features: &[CopperFeature]| -> Vec<CopperFeature> {
        let is_near = |feat: &&CopperFeature| {
            let (a, b) = feat.shape.aabb();
            (0..2).all(|i| a[i] <= max[i] && b[i] >= min[i])
        };
        features.iter().filter(is_near).cloned().collect()
    };
    let mut rows: Vec<usize> = board.layers.iter().map(|layer| layer.stackup_row).collect();
    rows.sort_unstable();
    let above: Vec<usize> = rows.iter().rev().copied().filter(|&row| row < trace_layer).collect();
    let below: Vec<usize> = rows.iter().copied().filter(|&row| row > trace_layer).collect();
    for side in [above, below] {
        let layers: Vec<(usize, Vec<CopperFeature>)> =
            side.iter().filter_map(|&row| Some((row, near(&board.layer_by_row(row)?.features)))).collect();
        let is_ground = |features: &[CopperFeature], p: [f64; 2]| {
            sample_layer_point(features, p)
                .is_some_and(|(net, role)| role == FeatureRole::Pour && references.holds_copper(net, role))
        };
        // The closest plane at each point
        let closest: Vec<Option<usize>> =
            points.iter().map(|(_, p, ..)| layers.iter().position(|(_, features)| is_ground(features, *p))).collect();
        let mut k = 1;
        while k < points.len() {
            let Some(plane) = closest[k - 1].filter(|&plane| closest[k].is_none_or(|here| here > plane)) else {
                k += 1;
                continue;
            };
            // It has to come back
            let Some(end) = (k..points.len()).find(|&i| closest[i].is_some_and(|here| here <= plane)) else {
                k += 1;
                continue;
            };
            let start = std::mem::replace(&mut k, end + 1);
            let range_m = [start, end].map(|i| 0.5 * (points[i - 1].0 + points[i].0));
            let (row, features) = &layers[plane];
            if range_m[1] - range_m[0] < MIN_GAP_M {
                continue;
            }
            let over: Vec<[f64; 2]> = points[start..end].iter().map(|point| point.1).collect();
            let (_, at, across, width_m) = points[(start + end) / 2];
            let Some((cells, side_m)) = opening(features, &over, at, range_m[1] - range_m[0]) else {
                endless.push(range_m);
                continue;
            };
            // The antipad of a via or a pin of the trace itself is in the model of the via
            let of_path = |net: &str| paths.iter().any(|path| path.net == net);
            let is_antipad = board.drills.iter().filter(|drill| drill.net.as_deref().is_some_and(of_path)).any(|drill| {
                // It may have a pad on the plane, which the antipad is around
                let pads = features.iter().filter(|f| f.role == FeatureRole::Pad && f.shape.contains_point(drill.center));
                let pad_m = pads.map(|feat| {
                    let (a, b) = feat.shape.aabb();
                    hypot2(b[0] - a[0], b[1] - a[1])
                });
                let hole_m = drill.pad_diameter_m.unwrap_or(drill.drill_diameter_m);
                let reach_m = 0.5 * pad_m.fold(hole_m, f64::max) + 2.0 * side_m;
                cells.iter().any(|c| hypot2(c[0] - drill.center[0], c[1] - drill.center[1]) < reach_m)
            });
            if !is_antipad && !cells.is_empty() {
                let layer = *row;
                let opening = over.iter().find_map(|&p| elements.opening_at(layer, p)).map(Opening::name);
                found.push(PlaneGap { layer, trace_layer, range_m, at, across, width_m, cells, side_m, opening });
            }
        }
    }
    (found, endless)
}

/// The cells without copper around `over`, and their size. `None` if they go on too far from `at`.
fn opening(
    features: &[CopperFeature],
    over: &[[f64; 2]],
    at: [f64; 2],
    length_m: f64,
) -> Option<(Vec<[f64; 2]>, f64)> {
    let mut side_m = CELL_M.min(0.25 * length_m);
    loop {
        let position = |c: [i32; 2]| [0, 1].map(|i| at[i] + (f64::from(c[i]) + 0.5) * side_m);
        let cell = |p: [f64; 2]| [0, 1].map(|i| ((p[i] - at[i]) / side_m).floor() as i32);
        let is_open = |c: [i32; 2]| sample_layer_point(features, position(c)).is_none();
        let mut seen: HashSet<[i32; 2]> = HashSet::new();
        let mut next: VecDeque<[i32; 2]> = VecDeque::new();
        let mut cells = Vec::new();
        for c in over.iter().map(|&p| cell(p)) {
            if seen.insert(c) && is_open(c) {
                next.push_back(c);
            }
        }
        while let Some(c) = next.pop_front() {
            let p = position(c);
            if hypot2(p[0] - at[0], p[1] - at[1]) > MAX_REACH_M {
                return None;
            }
            cells.push(p);
            for step in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                let c = [c[0] + step[0], c[1] + step[1]];
                if seen.insert(c) && is_open(c) {
                    next.push_back(c);
                }
            }
        }
        if cells.len() <= MAX_CELLS {
            return Some((cells, side_m));
        }
        side_m *= 1.05 * (cells.len() as f64 / MAX_CELLS as f64).sqrt();
    }
}

impl PlaneGap {
    /// The points furthest out on each side of the gap: lowest and highest x, then y.
    pub fn outermost(&self, board: &PcbBoard) -> [[f64; 2]; 4] {
        let features = board.layer_by_row(self.layer).map_or(&[][..], |layer| &layer.features);
        [(0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0)].map(|(axis, sign)| {
            let further = |a: &&[f64; 2], b: &&[f64; 2]| (sign * a[axis]).total_cmp(&(sign * b[axis]));
            let mut inside = self.cells.iter().copied().max_by(|a, b| further(&a, &b)).unwrap_or(self.at);
            let mut outside = inside;
            outside[axis] += sign * self.side_m;
            for _ in 0..12 {
                let half = [0, 1].map(|i| 0.5 * (inside[i] + outside[i]));
                if sample_layer_point(features, half).is_none() { inside = half } else { outside = half }
            }
            outside
        })
    }
}
