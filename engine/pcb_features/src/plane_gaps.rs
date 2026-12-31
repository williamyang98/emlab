//! The gaps in the planes that a trace goes over.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

use pcb_import::{
    CopperFeature, FeatureRole, PcbBoard,
    geometry::{hypot2, sample_layer_point},
};

use crate::{openings::OpeningName, route::{Crossing, Route}};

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

/// The gaps of `route`: the openings that it crosses, without the antipads of its own vias. Also gives the ranges of those
/// without an end near the trace, which can't be solved.
pub(crate) fn gaps_of(board: &PcbBoard, route: &Route) -> (Vec<PlaneGap>, Vec<[f64; 2]>) {
    scope::scope!("gaps_of");
    let (mut found, mut endless) = (Vec::new(), Vec::new());
    for crossing in route.crossings.iter().filter(|crossing| crossing.has_plane == [true; 2]) {
        let range_m = crossing.range_m;
        if range_m[1] - range_m[0] < MIN_GAP_M {
            continue;
        }
        let &Crossing { layer, trace_layer, at, across, width_m, opening, .. } = crossing;
        let near = |feat: &&CopperFeature| {
            let (min, max) = feat.shape.aabb();
            (0..2).all(|i| min[i] <= at[i] + 1.5 * MAX_REACH_M && max[i] >= at[i] - 1.5 * MAX_REACH_M)
        };
        let features = board.layer_by_row(layer).map_or(&[][..], |on| &on.features);
        let features: Vec<&CopperFeature> = features.iter().filter(near).collect();
        let Some((cells, side_m)) = open_cells(&features, &crossing.over, at, range_m[1] - range_m[0]) else {
            endless.push(range_m);
            continue;
        };
        // The antipad of a via or a pin of the trace itself is in the model of the via
        let of_route = |net: &str| route.setup.paths.iter().any(|path| path.net == net);
        let is_antipad = board.drills.iter().filter(|drill| drill.net.as_deref().is_some_and(of_route)).any(|drill| {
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
            found.push(PlaneGap { layer, trace_layer, range_m, at, across, width_m, cells, side_m, opening });
        }
    }
    (found, endless)
}

/// The cells without copper around `over`, and their size. `None` if they go on too far from `at`.
fn open_cells(
    features: &[&CopperFeature],
    over: &[[f64; 2]],
    at: [f64; 2],
    length_m: f64,
) -> Option<(Vec<[f64; 2]>, f64)> {
    let mut side_m = CELL_M.min(0.25 * length_m);
    loop {
        let position = |c: [i32; 2]| [0, 1].map(|i| at[i] + (f64::from(c[i]) + 0.5) * side_m);
        let cell = |p: [f64; 2]| [0, 1].map(|i| ((p[i] - at[i]) / side_m).floor() as i32);
        let is_open = |c: [i32; 2]| sample_layer_point(features.iter().copied(), position(c)).is_none();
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
