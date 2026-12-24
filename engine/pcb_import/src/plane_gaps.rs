//! The way of the return current round a gap in the plane under a trace.
//!
//! A cut across the trace can't have it: it takes the gap to go on forever, and the planes below to be connected.
//! What the detour adds is the magnetic flux through the gap. As the plane is a perfect conductor, that is the
//! field of magnetic charges in the gap, over copper and under it, that makes up for the current that the plane
//! would have had there. It is the counterpart of `patches.rs`.
//!
//! The current also takes time to get to the ends of the gap and back, so the gap is a line that is shorted there.
//!
//! Only for single traces. The two of a pair return each other's current, and simulated in 3D, what is left of the
//! detour is made up for by the capacitance to the edges of the gap. The cuts alone are closer.
//!
//! What was tried and dropped, each over the same six gaps in 3D:
//! - A plain inductor. Without a delay, the bump peaked up to 10 ps too early, and was up to 22 % too high.
//! - A shorted line without a loss. The bump comes at the right time, but was still up to 18 % too high.
//! - The detour for pairs too. That was 6.5 to 11.8 % off, against 2.5 to 5.0 % with the cuts alone.
//!
//! Part of the first two errors was that of the 3D simulation, which read up to 4 ohms too low then: its grid had no
//! lines at the far ends of a gap.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::{
    collections::{HashSet, VecDeque},
    f64::consts::TAU,
};

use rf_math::{C0_SI, Complex64, ETA_0_SI, MU_0_SI};

use crate::{
    board::PcbBoard,
    geometry::{CopperFeature, FeatureRole, hypot2, sample_layer_point},
    path::{TracePath, TraceSpan},
    reference::ReferenceNets,
};

/// Gaps shorter than this along the trace hardly matter, and are too fine to solve (metres).
const MIN_GAP_M: f64 = 0.1e-3;
/// A gap that goes further than this from the trace has no end that matters here (metres).
const MAX_REACH_M: f64 = 6.0e-3;
const CELL_M: f64 = 0.1e-3;
const MAX_CELLS: usize = 1200;
/// Ground vias further than this from the gap don't help the current past it (metres).
const VIA_REACH_M: f64 = 6.0e-3;
const MAX_VIAS: usize = 24;

/// A gap in the plane that a trace goes over.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneGapResult {
    /// Copper stackup row of the plane.
    pub layer: usize,
    /// From where to where along the path (metres).
    pub range_m: [f64; 2],
    /// Middle of the trace over it, on the board (metres).
    pub at: [f64; 2],
    /// Impedance of a line as long as the gap with the same inductance and capacitance (ohms). A pulse sees less of
    /// it, the shorter the gap is.
    pub z0_ohms: f64,
    /// What the detour of the return current adds, compared with a plane without the gap (henries).
    pub inductance_h: f64,
    /// Ground vias near it that take part of the current past it on the next plane.
    /// Their middles (metres).
    pub ground_vias: Vec<[f64; 2]>,
    /// Its area as squares: their middles on the board, and their size (metres).
    pub cells: Vec<[f64; 2]>,
    pub cell_m: f64,
}

/// Where a gap is, before it is solved.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PlaneGap {
    pub layer: usize,
    pub trace_layer: usize,
    /// Metres from the start of the path.
    pub range_m: [f64; 2],
    pub at: [f64; 2],
    pub across: [f64; 2],
    pub width_m: f64,
    pub cells: Vec<[f64; 2]>,
    pub side_m: f64,
}

/// A solved gap: how the trace over it differs from a plain line.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Detour {
    pub inductance_h: f64,
    /// For the current to get to an end of the gap (seconds).
    pub delay_s: f64,
    /// What is lost into the board between the planes, as a resistance beside the gap. The only value of a profile
    /// that was chosen, and not worked out from the board: the wave impedance in the dielectric, 180 ohms for FR-4.
    /// It is closer to 3D than none for all six gaps that were simulated, and 100 to 400 ohms give much the same.
    pub loss_ohms: f64,
}

impl Detour {
    /// In series with the trace.
    pub fn impedance(&self, freq_hz: f64) -> Complex64 {
        let line_ohms = self.inductance_h / self.delay_s;
        let shorted = Complex64::new(0.0, line_ohms * (TAU * freq_hz * self.delay_s).tan());
        shorted * self.loss_ohms / (shorted + self.loss_ohms)
    }
}

/// Points along a path: distance from its start, position, direction of a cut, and width of the trace.
pub(crate) type PathPoint = (f64, [f64; 2], [f64; 2], f64);

/// The gaps under a stretch of trace on `trace_layer`. Also returns the ranges of those without an end near the
/// trace, which can't be solved.
pub(crate) fn find_gaps(
    board: &PcbBoard,
    references: &ReferenceNets,
    paths: &[TracePath],
    trace_layer: usize,
    points: &[PathPoint],
) -> (Vec<PlaneGap>, Vec<[f64; 2]>) {
    gpu_common::profile_scope!("find_gaps");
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
                found.push(PlaneGap { layer, trace_layer, range_m, at, across, width_m, cells, side_m });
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

/// Distances from the plane to what is around it (metres).
#[derive(Clone, Copy, Debug)]
struct Heights {
    trace_m: f64,
    /// To the plane on the other side of the trace, if there is one.
    over_trace_m: Option<f64>,
    /// To the next plane, on the side away from the trace.
    next_plane_m: Option<f64>,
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

    pub fn solve(&self, board: &PcbBoard, references: &ReferenceNets, path: &TracePath) -> (Detour, Vec<[f64; 2]>) {
        let spans = board.stackup.z_spans_from_bottom();
        let apart = |a: usize, b: usize| (spans[a].0 - spans[b].1).max(spans[b].0 - spans[a].1).max(1.0e-6);
        let has_plane = |row: usize| {
            let found = board.layer_by_row(row).and_then(|layer| sample_layer_point(&layer.features, self.at));
            found.is_some_and(|(net, role)| role == FeatureRole::Pour && references.holds_copper(net, role))
        };
        let is_below = self.layer > self.trace_layer;
        let mut rows: Vec<usize> = board.layers.iter().map(|layer| layer.stackup_row).collect();
        rows.sort_unstable_by_key(|row| row.abs_diff(self.layer));
        let beyond_trace = |row: &usize| if is_below { *row < self.trace_layer } else { *row > self.trace_layer };
        let next = |row: &usize| if is_below { *row > self.layer } else { *row < self.layer };
        let next_row = rows.iter().copied().filter(next).find(|&row| has_plane(row));
        let heights = Heights {
            trace_m: apart(self.layer, self.trace_layer),
            over_trace_m: rows.iter().copied().filter(beyond_trace).find(|&r| has_plane(r)).map(|r| apart(self.layer, r)),
            next_plane_m: next_row.map(|row| apart(self.layer, row)),
        };
        // Ground vias between this plane and the next one
        let mut vias: Vec<([f64; 2], f64)> = Vec::new();
        if let Some(next_row) = next_row {
            let joins = |row: usize, first: usize, last: usize| (first.min(last)..=first.max(last)).contains(&row);
            let of_ground = board.drills.iter().filter(|drill| {
                let [first, last] = [drill.start_layer, drill.end_layer];
                let is_through = joins(self.layer, first, last) && joins(next_row, first, last);
                drill.plated && is_through && drill.net.as_deref().is_some_and(|net| references.holds(net))
            });
            vias.extend(of_ground.map(|drill| (drill.center, 0.5 * drill.drill_diameter_m)));
            let to_gap = |c: [f64; 2]| {
                self.cells.iter().map(|p| hypot2(p[0] - c[0], p[1] - c[1])).fold(f64::INFINITY, f64::min)
            };
            let mut near: Vec<(f64, ([f64; 2], f64))> = vias.iter().map(|&via| (to_gap(via.0), via)).collect();
            near.retain(|(distance, _)| (self.side_m..VIA_REACH_M).contains(distance));
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            vias = near.into_iter().take(MAX_VIAS).map(|(_, via)| via).collect();
        }
        let current = self.plane_current(path, heights);
        let [alone_h, inductance_h] = self.inductance_h(&current, heights, &vias);

        // As far as the two ends of the gap are from the trace: they are in parallel
        let to_side = |sign: f64| {
            let along = |p: &[f64; 2]| {
                sign * ((p[0] - self.at[0]) * self.across[0] + (p[1] - self.at[1]) * self.across[1])
            };
            self.cells.iter().map(along).fold(0.0, f64::max) + 0.5 * self.side_m
        };
        let [left_m, right_m] = [to_side(1.0), to_side(-1.0)];
        let epsilon_r = f64::from(board.stackup.max_epsilon_r());
        let to_ends_s = 2.0 * left_m * right_m / (left_m + right_m) * epsilon_r.sqrt() / C0_SI;
        // Vias beside it end the gap earlier. Without this, a gap with vias was 22.7 % off
        let delay_s = to_ends_s * (inductance_h / alone_h).clamp(0.01, 1.0);
        let detour = Detour { inductance_h, delay_s, loss_ohms: ETA_0_SI / epsilon_r.sqrt() };
        (detour, vias.into_iter().map(|(center, _)| center).collect())
    }

    /// The current in the plane if it had no gap, as a stream function in each cell, for 1 A in the trace.
    fn plane_current(&self, path: &TracePath, heights: Heights) -> Vec<f64> {
        gpu_common::profile_scope!("PlaneGap::plane_current");
        const STRANDS: i32 = 5;
        /// As good as endless (metres).
        const FAR_M: f64 = 1.0;
        let spans = path.spans().filter(|span| span.layer == self.trace_layer);
        let distance = |span: &TraceSpan| span.closest_point(self.at).1;
        let span = spans.min_by(|a, b| distance(a).total_cmp(&distance(b)));
        let mut line = span.map_or(Vec::new(), |span| span.points.clone());
        line.dedup_by(|a, b| hypot2(a[0] - b[0], a[1] - b[1]) < 1.0e-9);
        if let [first, second, ..] = line[..]
            && let [.., before, last] = line[..]
        {
            let beyond = |a: [f64; 2], b: [f64; 2]| {
                let scale = FAR_M / hypot2(b[0] - a[0], b[1] - a[1]);
                [b[0] + scale * (b[0] - a[0]), b[1] + scale * (b[1] - a[1])]
            };
            line.insert(0, beyond(second, first));
            line.push(beyond(before, last));
        }
        // Images in the planes on both sides
        let mut images = vec![(1.0, heights.trace_m)];
        if let Some(over_m) = heights.over_trace_m {
            let period = 2.0 * over_m;
            images.extend((1..=20).map(f64::from).flat_map(|n| {
                [(1.0, n * period + heights.trace_m), (-1.0, n * period - heights.trace_m)]
            }));
        }
        let of_line = |p: [f64; 2]| -> f64 {
            let mut out = 0.0;
            for s in line.windows(2) {
                let [a, b] = [s[0], s[1]].map(|q| [q[0] - p[0], q[1] - p[1]]);
                let way = [b[0] - a[0], b[1] - a[1]];
                let length = hypot2(way[0], way[1]);
                // How far the line passes on the right of p, and where it starts and ends along itself
                let side = (a[0] * b[1] - a[1] * b[0]) / length;
                let [from, to] = [a, b].map(|q| (q[0] * way[0] + q[1] * way[1]) / length);
                out += (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]) / TAU;
                if side.abs() < 1.0e-12 {
                    continue;
                }
                for (sign, height) in &images {
                    let term = |t: f64| (height * t / (side * (t * t + side * side + height * height).sqrt())).atan();
                    out -= sign * (term(to) - term(from)) / TAU;
                }
            }
            out
        };
        let at = |p: &[f64; 2]| {
            let mut out = 0.0;
            for k in 0..STRANDS {
                let shift = (f64::from(k) - 0.5 * f64::from(STRANDS - 1)) / f64::from(STRANDS) * self.width_m;
                out += of_line([p[0] + shift * self.across[0], p[1] + shift * self.across[1]]);
            }
            out / f64::from(STRANDS)
        };
        self.cells.iter().map(at).collect()
    }

    /// What the gap adds to the inductance (henries), without and with the ground vias around it (position and
    /// radius), given the current that it interrupts.
    ///
    /// The charges `q` have the potential `G q = current + c`, with a `c` for which they add up to 0, as no flux
    /// is left over. The currents in the vias are those with the lowest energy.
    fn inductance_h(&self, current: &[f64], heights: Heights, vias: &[([f64; 2], f64)]) -> [f64; 2] {
        gpu_common::profile_scope!("PlaneGap::inductance_h");
        let n = self.cells.len();
        let own_m = self.side_m / (4.0 * 1f64.asinh());
        let reach_m = 2.1 * MAX_REACH_M;
        // What the images add at each distance. It depends on nothing else, so it is worked out in advance.
        const STEPS: usize = 2000;
        let of_images: Vec<f64> = (0..=STEPS)
            .map(|i| {
                let r = reach_m * i as f64 / STEPS as f64;
                let side = |to_plane: Option<f64>| {
                    let Some(height) = to_plane else { return 0.0 };
                    let count = ((6.0 * reach_m / height) as usize).clamp(20, 4000);
                    (1..=count).map(|k| 2.0 * k as f64 * height).map(|z| 2.0 / r.hypot(z) - 2.0 / z).sum::<f64>()
                };
                side(heights.over_trace_m) + side(heights.next_plane_m)
            })
            .collect();
        // Any constant can be added, as the charges add up to 0. It keeps the matrix positive.
        let constant = 1.0 / self.side_m - of_images[STEPS];
        let potential = |a: [f64; 2], b: [f64; 2]| {
            let r = hypot2(a[0] - b[0], a[1] - b[1]);
            let i = (r / reach_m * STEPS as f64).min(STEPS as f64 - 1e-6);
            let (low, part) = (i as usize, i.fract());
            let images = of_images[low] + part * (of_images[low + 1] - of_images[low]);
            (2.0 / r.max(own_m) + images + constant) / (TAU * MU_0_SI)
        };
        let lower = cholesky(n, |i, j| potential(self.cells[i], self.cells[j]));
        // Without what a constant does
        let ones = forward(&lower, n, &vec![1.0; n]);
        let ones_2 = dot(&ones, &ones);
        let response = |drive: &[f64]| {
            let mut out = forward(&lower, n, drive);
            let part = dot(&out, &ones) / ones_2;
            out.iter_mut().zip(&ones).for_each(|(v, one)| *v -= part * one);
            out
        };
        let of_trace = response(current);
        let alone_h = dot(&of_trace, &of_trace);
        let (Some(next_plane_m), true) = (heights.next_plane_m, vias.len() >= 2) else { return [alone_h; 2] };

        // Current that comes up a via spreads evenly in the plane. Its stream function is the angle around the via,
        // with the jump on the side away from the gap.
        let middle = [0, 1].map(|i| self.cells.iter().map(|c| c[i]).sum::<f64>() / n as f64);
        let of_vias: Vec<Vec<f64>> = vias
            .iter()
            .map(|(at, _)| {
                let to = [middle[0] - at[0], middle[1] - at[1]];
                let angle = |c: &[f64; 2]| {
                    let d = [c[0] - at[0], c[1] - at[1]];
                    (to[0] * d[1] - to[1] * d[0]).atan2(to[0] * d[0] + to[1] * d[1]) / TAU
                };
                response(&self.cells.iter().map(angle).collect::<Vec<f64>>())
            })
            .collect();
        let between = |i: usize, j: usize| {
            let ([a, r], [b, _]) = ([vias[i].0, [vias[i].1; 2]], [vias[j].0, [0.0; 2]]);
            let distance = if i == j { r[0] } else { hypot2(a[0] - b[0], a[1] - b[1]).max(r[0]) };
            dot(&of_vias[i], &of_vias[j]) - MU_0_SI * next_plane_m / TAU * (distance / MAX_REACH_M).ln()
        };
        // What goes down one via comes up the last one
        let m = vias.len() - 1;
        let loops = cholesky(m, |i, j| between(i, j) - between(i, m) - between(m, j) + between(m, m));
        let drive: Vec<f64> = (0..m).map(|i| dot(&of_vias[i], &of_trace) - dot(&of_vias[m], &of_trace)).collect();
        let saved = forward(&loops, m, &drive);
        [alone_h, (alone_h - dot(&saved, &saved)).max(0.0)]
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The lower triangle whose product with its transpose is the symmetric matrix of `entry`.
fn cholesky(n: usize, entry: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut lower = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let left = entry(i, j) - dot(&lower[i * n..i * n + j], &lower[j * n..j * n + j]);
            lower[i * n + j] = if i == j { left.max(f64::MIN_POSITIVE).sqrt() } else { left / lower[j * n + j] };
        }
    }
    lower
}

/// Solves `lower x = right`.
fn forward(lower: &[f64], n: usize, right: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        let known = dot(&lower[i * n..i * n + i], &out);
        out.push((right[i] - known) / lower[i * n + i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn gap(is_open: impl Fn([f64; 2]) -> bool, half_m: [f64; 2], side_m: f64) -> PlaneGap {
        let count = half_m.map(|h| (2.0 * h / side_m).round() as usize);
        let mut cells = Vec::new();
        for i in 0..count[0] {
            for j in 0..count[1] {
                let p = [(i as f64 + 0.5) * side_m - half_m[0], (j as f64 + 0.5) * side_m - half_m[1]];
                if is_open(p) {
                    cells.push(p);
                }
            }
        }
        let range_m = [0.0, 2.0 * half_m[0]];
        let (at, across) = ([0.0; 2], [0.0, 1.0]);
        PlaneGap { layer: 2, trace_layer: 0, range_m, at, across, width_m: 0.34e-3, cells, side_m }
    }

    const FREE: Heights = Heights { trace_m: 0.2e-3, over_trace_m: None, next_plane_m: None };

    /// Bethe: a round hole with an even field over it takes 4/3 a^3 mu H^2.
    #[test]
    fn a_round_hole_has_the_known_inductance() {
        let a = 1.0e-3;
        let hole = gap(|p| hypot2(p[0], p[1]) < a, [a; 2], a / 15.0);
        let current: Vec<f64> = hole.cells.iter().map(|c| c[1]).collect();
        let expected = 4.0 / 3.0 * a.powi(3) * MU_0_SI;
        let found = hole.inductance_h(&current, FREE, &[])[0];
        assert!((found / expected - 1.0).abs() < 0.03, "{found:e} {expected:e}");
    }

    /// Ground vias on both sides of the gap, close to it, let the current past it on the next plane.
    #[test]
    fn ground_vias_beside_the_gap_shorten_the_way() {
        let hole = gap(|_| true, [1.0e-3, 2.0e-3], 0.1e-3);
        let current: Vec<f64> = hole.cells.iter().map(|c| (c[1] / 0.2e-3).atan() / PI).collect();
        let heights = Heights { next_plane_m: Some(0.3e-3), ..FREE };
        let alone = hole.inductance_h(&current, heights, &[])[1];
        let r = 0.15e-3;
        let beside = hole.inductance_h(&current, heights, &[([-1.4e-3, 0.0], r), ([1.4e-3, 0.0], r)])[1];
        // Both on one side: nothing to gain
        let same_side = hole.inductance_h(&current, heights, &[([-1.4e-3, 0.5e-3], r), ([-1.4e-3, -0.5e-3], r)])[1];
        assert!(beside < 0.75 * alone && same_side > 0.95 * alone, "{alone:e} {beside:e} {same_side:e}");
        assert!(hole.inductance_h(&current, FREE, &[])[1] > alone);
    }

    /// The return current runs under the trace, wherever it bends far away.
    #[test]
    fn the_current_in_the_plane_is_that_under_a_line() {
        let hole = gap(|_| true, [0.2e-3, 1.0e-3], 0.1e-3);
        let points = vec![[-9.0e-3, -5.0e-3], [-5.0e-3, 0.0], [5.0e-3, 0.0]];
        let widths_m = vec![0.34e-3; 2];
        let span = TraceSpan { layer: 0, points, widths_m, length_m: 0.0 };
        let path = TracePath {
            net: "A".into(),
            items: vec![crate::TracePathItem::Span(span)],
            total_planar_length_m: 0.0,
            coverage: Default::default(),
            branches: Vec::new(),
            pads: Vec::new(),
        };
        let found = hole.plane_current(&path, FREE);
        let mean = found.iter().sum::<f64>() / found.len() as f64;
        for (c, found) in hole.cells.iter().zip(&found) {
            let strands = [-0.4, -0.2, 0.0, 0.2, 0.4].map(|s| ((c[1] + s * 0.34e-3) / 0.2e-3).atan() / PI);
            let expected = strands.iter().sum::<f64>() / 5.0;
            assert!((found - mean - expected).abs() < 0.02, "{c:?} {found} {expected}");
        }
    }
}
