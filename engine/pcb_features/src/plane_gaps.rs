//! The gaps in the planes that a trace goes over.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

use pcb_import::{
    CopperFeature, PcbBoard,
    geometry::{hypot2, sample_layer_point},
};

use crate::{
    elements::Elements,
    features::WayFeature,
    openings::OpeningName,
    route::{Crossing, Route},
};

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

/// What an opening is for the trace that goes over it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpeningRole {
    /// One of [`TraceFeatures::plane_gaps`](crate::TraceFeatures::plane_gaps).
    Gap(usize),
    /// That of a via on the way, which is this one of [`TraceFeatures::way`](crate::TraceFeatures::way).
    Antipad(usize),
    /// Around a hole of the signal that it doesn't change layers at, such as that of a pin.
    OtherHole,
    /// It goes on for more than [`MAX_REACH_M`] beside the trace, so it can't be solved.
    NoEnd,
    /// Too short to matter.
    TooShort,
    /// The plane is only there before it or after it, so no current has to go around it.
    OneSided,
}

/// A stretch of the trace without the plane that is the closest one next to it: one of [`Route::crossings`], and what it is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverOpening {
    pub role: OpeningRole,
    /// Metres from the start of the path.
    pub range_m: [f64; 2],
    /// Stackup row of the plane.
    pub layer: usize,
    pub trace_layer: usize,
    /// Middle of the trace over it, on the board (metres).
    pub at: [f64; 2],
    /// `None` if it is beside the planes of the layer.
    pub opening: Option<OpeningName>,
}

/// Says what each opening is that `route` crosses, and gives its gaps. `way` is that of the route.
///
/// An opening that a hole of the signal goes through is there for that hole, and its model has it.
pub(crate) fn gaps_of(
    board: &PcbBoard,
    elements: &Elements,
    route: &Route,
    way: &[WayFeature],
) -> (Vec<PlaneGap>, Vec<OverOpening>) {
    scope::scope!("gaps_of");
    let (mut gaps, mut openings) = (Vec::new(), Vec::new());
    for crossing in &route.crossings {
        let of_hole = role_of_hole(board, elements, route, way, crossing);
        let role = if crossing.has_plane != [true; 2] {
            of_hole.unwrap_or(OpeningRole::OneSided)
        } else if crossing.range_m[1] - crossing.range_m[0] < MIN_GAP_M {
            of_hole.unwrap_or(OpeningRole::TooShort)
        } else {
            match (cells_of(board, crossing), of_hole) {
                // Also with a hole in it, as that is far away from most of it
                (None, _) => OpeningRole::NoEnd,
                (Some(_), Some(role)) => role,
                (Some((cells, _)), None) if cells.is_empty() => OpeningRole::TooShort,
                (Some((cells, side_m)), None) => {
                    let &Crossing { range_m, layer, trace_layer, at, across, width_m, opening, .. } = crossing;
                    gaps.push(PlaneGap { layer, trace_layer, range_m, at, across, width_m, cells, side_m, opening });
                    OpeningRole::Gap(gaps.len() - 1)
                }
            }
        };
        let &Crossing { range_m, layer, trace_layer, at, opening, .. } = crossing;
        openings.push(OverOpening { role, range_m, layer, trace_layer, at, opening });
    }
    (gaps, openings)
}

/// What the opening of `crossing` is if a hole of the signal goes through it.
fn role_of_hole(
    board: &PcbBoard,
    elements: &Elements,
    route: &Route,
    way: &[WayFeature],
    crossing: &Crossing,
) -> Option<OpeningRole> {
    let name = crossing.opening.as_ref()?;
    // The closest one, if several are in it
    let vias = way.iter().enumerate().filter_map(|(i, feature)| match feature {
        WayFeature::Via(via) if via.openings().any(|other| other.is_same(name)) => {
            Some((i, via.distance_to_barrel(crossing.at)))
        }
        _ => None,
    });
    if let Some((via, _)) = vias.min_by(|a, b| a.1.total_cmp(&b.1)) {
        return Some(OpeningRole::Antipad(via));
    }
    let of_route = |net: &str| route.setup.paths.iter().any(|path| path.net == net);
    let is_own = |&drill: &usize| board.drills.get(drill).and_then(|hole| hole.net.as_deref()).is_some_and(of_route);
    elements.opening(name)?.drills.iter().any(is_own).then_some(OpeningRole::OtherHole)
}

/// The cells of the opening around `crossing`, and their size. `None` if it goes on too far.
fn cells_of(board: &PcbBoard, crossing: &Crossing) -> Option<(Vec<[f64; 2]>, f64)> {
    let &Crossing { range_m, layer, at, .. } = crossing;
    let near = |feat: &&CopperFeature| {
        let (min, max) = feat.shape.aabb();
        (0..2).all(|i| min[i] <= at[i] + 1.5 * MAX_REACH_M && max[i] >= at[i] - 1.5 * MAX_REACH_M)
    };
    let features = board.layer_by_row(layer).map_or(&[][..], |on| &on.features);
    let features: Vec<&CopperFeature> = features.iter().filter(near).collect();
    open_cells(&features, &crossing.over, at, range_m[1] - range_m[0])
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
