//! What hangs off a trace, as open stubs: branches, and pads that the trace goes over.
//!
//! A branch is a tree of lines with the capacitance of its pads and vias. A pad or teardrop on the way is the
//! capacitance that it adds to the trace, and to the other pads there. Of a pair, each hangs on one trace only, and
//! loads the differential mode with a quarter of its admittance: it sees half of the voltage, and half of its
//! current is differential. Two alike, one on each trace, then make up a half, as between two traces in series.
//!
//! The cuts leave out the pads on the path, as they are here. Letting the cuts see them was tried: it depends on
//! where a cut happens to be, and takes a pad to go on forever.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use rf_math::{Complex64, EPSILON_0_SI};
use via_25d::Abcd;

use pcb_features::{
    Branch, BranchLoad, BranchPiece, CutLine, PathPad, ReferenceNets, SignalNets, StubFeature, StubKind, TraceFeatures,
    TracePath, TracePathItem, ViaJump,
    stubs::{center_of, is_around_a_hole},
    via::measure_ground_radius_m,
};
use pcb_import::{
    CopperFeature, CopperShape, DrillHole, FeatureRole, PcbBoard,
    geometry::{hypot2, point_to_segment_dist, sample_layer_point},
};

use crate::{
    config::CrossSectionConfig,
    cross_section::{SliceCache, solve_cross_section},
    error::ImpedanceError,
    patches::{Copper, Patches, Surroundings},
};

/// A trace shorter than this is no line of its own (metres).
const MIN_LINE_M: f64 = 0.02e-3;

/// A branch or a pad that loads the trace, see [`crate::TraceProfileResults::stubs`].
#[derive(Clone, Debug, PartialEq)]
pub struct StubResult {
    pub net: String,
    /// Where it is on the trace (metres).
    pub at: [f64; 2],
    pub layer: usize,
    /// Distance from port 1 (metres).
    pub distance_m: f64,
    /// Length of its traces (metres). 0 for a pad on the way.
    pub length_m: f64,
    /// Its capacitance at low frequency (farads), beyond that of the trace below a pad.
    pub capacitance_f: f64,
}

/// One of the pieces of a [`Stub`], from the end that is closer to the path.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Piece {
    from: Option<usize>,
    /// Impedance (ohms), velocity (m/s) and length (metres).
    line: Option<[f64; 3]>,
    /// At its far end (farads).
    capacitance_f: f64,
}

/// A solved branch or pad.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Stub {
    pieces: Vec<Piece>,
    /// How much lower the inductance of the trace is there (henries).
    pub less_inductance_h: f64,
}

impl Stub {
    fn of_pad(capacitance_f: f64, less_inductance_h: f64) -> Self {
        Self { pieces: vec![Piece { from: None, line: None, capacitance_f }], less_inductance_h }
    }

    /// What it draws from the trace that it is on (siemens).
    pub fn admittance(&self, freq_hz: f64) -> Complex64 {
        let mut at_end: Vec<Complex64> =
            self.pieces.iter().map(|p| Complex64::new(0.0, TAU * freq_hz * p.capacitance_f)).collect();
        let mut total = Complex64::new(0.0, 0.0);
        // Those further out come later
        for (i, piece) in self.pieces.iter().enumerate().rev() {
            let mut y = at_end[i];
            if let Some([z_ohms, vp_m_s, length_m]) = piece.line {
                let line = Abcd::tline(z_ohms, vp_m_s, length_m, freq_hz);
                let voltage = line.a + line.b * y;
                // Without losses, a stub of a quarter wave is a short
                let voltage = if voltage.norm() < 1e-9 { Complex64::new(1e-9, 0.0) } else { voltage };
                y = (line.c + line.d * y) / voltage;
            }
            match piece.from {
                Some(from) => at_end[from] += y,
                None => total += y,
            }
        }
        total
    }

    pub fn length_m(&self) -> f64 {
        self.pieces.iter().filter_map(|p| p.line).map(|[_, _, length_m]| length_m).sum::<f64>().max(0.0)
    }

    pub fn capacitance_f(&self) -> f64 {
        self.pieces.iter().map(|p| p.capacitance_f + p.line.map_or(0.0, |[z, vp, length_m]| length_m / (z * vp))).sum()
    }
}

/// A pad that is counted already: the path whose net it has, its layer and shape.
type Before<'a> = (usize, usize, &'a CopperShape);

/// The closest ground on one side of a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ground {
    distance_m: f64,
    /// Of what is in between.
    epsilon_r: f64,
}

/// `branch` with a piece that ends at each of [`BranchPiece::loads`], which is then at the end of it like other pads.
/// Also which of the new pieces end at a teardrop.
fn split_at_loads(branch: &Branch) -> (Branch, Vec<usize>) {
    let mut pieces: Vec<BranchPiece> = Vec::new();
    let mut teardrops = Vec::new();
    // Where the last part of each piece is now
    let mut ends: Vec<usize> = Vec::new();
    for piece in &branch.pieces {
        let mut rest = BranchPiece { from: piece.from.map(|from| ends[from]), loads: Vec::new(), ..piece.clone() };
        let mut loads: Vec<&BranchLoad> = piece.loads.iter().collect();
        loads.sort_by(|a, b| a.along.total_cmp(&b.along));
        for load in loads {
            let at = [0, 1].map(|k| piece.start[k] + load.along * (piece.end[k] - piece.start[k]));
            teardrops.extend(load.is_teardrop.then_some(pieces.len()));
            pieces.push(BranchPiece { end: at, pads: vec![load.shape.clone()], ..rest.clone() });
            (rest.from, rest.start) = (Some(pieces.len() - 1), at);
        }
        ends.push(pieces.len());
        pieces.push(rest);
    }
    (Branch { pieces, ..branch.clone() }, teardrops)
}

/// What the stubs of a net are solved with.
pub(crate) struct StubSolver<'a> {
    pub board: &'a PcbBoard,
    pub path: &'a TracePath,
    /// All paths, one or two.
    pub paths: &'a [TracePath],
    pub config: &'a CrossSectionConfig,
    pub references: &'a ReferenceNets,
    /// Those that were asked for, for a board with other copper.
    pub chosen_references: Option<&'a [String]>,
}

impl<'a> StubSolver<'a> {
    /// For the one of the paths at `path`.
    pub fn new(board: &'a PcbBoard, features: &'a TraceFeatures, path: usize, config: &'a CrossSectionConfig) -> Self {
        Self {
            board,
            path: &features.setup.paths[path],
            paths: &features.setup.paths,
            config,
            references: &features.references,
            chosen_references: features.setup.config.reference_nets.as_deref(),
        }
    }
}

impl StubSolver<'_> {
    pub fn solve(&self, step: &StubFeature, cache: &mut SliceCache) -> Result<Stub, ImpedanceError> {
        let own_path = self.paths.iter().position(|path| path.net == self.path.net).unwrap_or(0);
        let branch = match &step.kind {
            StubKind::Pad(index) => {
                let earlier = self.pads_of_paths().filter(|&(path, i, _)| (path, i) < (own_path, *index));
                let before: Vec<Before> = earlier.map(|(path, _, pad)| (path, pad.layer, &pad.shape)).collect();
                let capacitance_f = self.pad_capacitance_f(step.layer, &self.path.pads[*index].shape, &before);
                return Ok(Stub::of_pad(capacitance_f, self.less_inductance_h(step.layer, *index)?));
            }
            StubKind::Branch(branch) => branch,
        };
        let mut pieces = Vec::with_capacity(branch.pieces.len());
        let mut before: Vec<Before> =
            self.pads_of_paths().map(|(path, _, pad)| (path, pad.layer, &pad.shape)).collect();
        let (branch, teardrops) = split_at_loads(branch);
        let branch = &branch;
        // Pads first, so that a teardrop only has what is beyond its pad. Both have the trace in them, which is no line
        // there. Counting it as one, and only what a teardrop adds to it, was further from 3D
        let mut loads: Vec<(bool, usize, &CopperShape)> = Vec::new();
        for (i, piece) in branch.pieces.iter().enumerate() {
            let pads = piece.pads.iter().filter(|pad| !self.is_around_a_hole(pad));
            loads.extend(pads.map(|pad| (teardrops.contains(&i), i, pad)));
        }
        loads.sort_by_key(|(is_teardrop, ..)| *is_teardrop);
        let mut of_pads_f = vec![0.0; branch.pieces.len()];
        for (_, i, pad) in loads {
            let layer = branch.pieces[i].layer;
            of_pads_f[i] += self.pad_capacitance_f(layer, pad, &before);
            before.push((own_path, layer, pad));
        }
        for (i, piece) in branch.pieces.iter().enumerate() {
            let mut capacitance_f = of_pads_f[i];
            // The rest of its barrel is further on the way through the same hole
            let is_new = |hole: [f64; 2]| {
                let before = branch.pieces[..i].iter().filter_map(|p| p.via.as_ref()).any(|v| v.center == hole);
                !before && !self.jumps().any(|jump| jump.center == hole)
            };
            if let Some(via) = piece.via.as_ref().filter(|via| is_new(via.center)) {
                capacitance_f += self.via_capacitance_f(via);
            }
            pieces.push(Piece { from: piece.from, line: self.line(branch, piece, cache)?, capacitance_f });
        }
        Ok(Stub { pieces, less_inductance_h: 0.0 })
    }

    /// The pads on all paths, each with the number of its path and its own.
    fn pads_of_paths(&self) -> impl Iterator<Item = (usize, usize, &PathPad)> {
        let paths = self.paths.iter().enumerate();
        paths.flat_map(|(path, one)| one.pads.iter().enumerate().map(move |(i, pad)| (path, i, pad)))
    }

    fn jumps(&self) -> impl Iterator<Item = &ViaJump> {
        self.path.items.iter().filter_map(|item| match item {
            TracePathItem::ViaJump(jump) => Some(jump),
            TracePathItem::Span(_) => None,
        })
    }

    /// Whether `pad` belongs to a via or a pin through a hole, which has a capacitance of its own.
    fn is_around_a_hole(&self, pad: &CopperShape) -> bool {
        is_around_a_hole(self.board, &self.path.net, pad)
    }

    /// The part of `piece` that is neither on the path nor in a pad or teardrop, as a line.
    fn line(
        &self,
        branch: &Branch,
        piece: &BranchPiece,
        cache: &mut SliceCache,
    ) -> Result<Option<[f64; 3]>, ImpedanceError> {
        const STEPS: usize = 100;
        if piece.width_m.is_none() {
            return Ok(None);
        }
        let way = [piece.end[0] - piece.start[0], piece.end[1] - piece.start[1]];
        let length_m = hypot2(way[0], way[1]);
        let at = |k: usize| {
            let t = (k as f64 + 0.5) / STEPS as f64;
            [piece.start[0] + t * way[0], piece.start[1] + t * way[1]]
        };
        let on_path = |p: [f64; 2]| {
            self.path.spans().filter(|span| span.layer == piece.layer).any(|span| {
                let strokes = span.points.windows(2).zip(&span.widths_m);
                strokes.into_iter().any(|(s, width_m)| point_to_segment_dist(p, s[0], s[1]) < 0.5 * width_m)
            })
        };
        let in_pad = |p: [f64; 2]| {
            let of_path = self.path.pads.iter().filter(|pad| pad.layer == piece.layer).map(|pad| &pad.shape);
            let of_branch = branch.pieces.iter().filter(|other| other.layer == piece.layer).flat_map(|o| &o.pads);
            of_path.chain(of_branch).any(|pad| pad.contains_point(p))
        };
        let clear: Vec<usize> = (0..STEPS).filter(|&k| !on_path(at(k)) && !in_pad(at(k))).collect();
        let clear_m = clear.len() as f64 / STEPS as f64 * length_m;
        if clear_m < MIN_LINE_M {
            return Ok(None);
        }
        let across = CutLine {
            center: at(clear[clear.len() / 2]),
            direction: [-way[1] / length_m, way[0] / length_m],
            layer: piece.layer,
            nets: SignalNets::Single(&self.path.net),
        };
        let slice = solve_cross_section(self.board, self.references, across, self.config, Some(cache))?;
        Ok(Some([slice.primary_z_ohms(), slice.vp_m_s, clear_m]))
    }

    /// The capacitance between the two sides of a pair at a via on `layer`, beyond that between their traces
    /// (farads): from each pad to the other, and to the other trace that passes by. 0 for a single trace.
    ///
    /// The model of a via only has the capacitance of each pad with the ground.
    pub fn via_coupling_f(&self, layer: usize, barrels: &[[f64; 2]]) -> f64 {
        scope::scope!("StubSolver::via_coupling_f");
        /// Copper around the barrels that is taken into account (metres).
        const MARGIN_M: f64 = 1.2e-3;
        const PATCH_M: f64 = 0.05e-3;
        let ([path_p, path_n], [p, n]) = (self.paths, barrels) else { return 0.0 };
        let min = [0, 1].map(|i| p[i].min(n[i]) - MARGIN_M);
        let max = [0, 1].map(|i| p[i].max(n[i]) + MARGIN_M);
        let on_trace = |path: &TracePath, at: [f64; 2]| {
            path.spans().filter(|span| span.layer == layer).any(|span| {
                let mut strokes = span.points.windows(2).zip(&span.widths_m);
                strokes.any(|(s, width_m)| point_to_segment_dist(at, s[0], s[1]) <= 0.5 * width_m)
            })
        };
        let features = self.board.layer_by_row(layer).into_iter().flat_map(|row| &row.features);
        let pads: Vec<&CopperFeature> = features.filter(|feat| feat.role == FeatureRole::Pad).collect();
        let on_pad = |path: &TracePath, barrel: [f64; 2], at: [f64; 2]| {
            let mut own = pads.iter().filter(|feat| feat.net.as_deref() == Some(&path.net));
            own.any(|feat| feat.shape.contains_point(barrel) && feat.shape.contains_point(at))
        };
        let middle = [0, 1].map(|i| 0.5 * (p[i] + n[i]));
        // Between two conductors: the energy with opposite voltages, less that with equal ones
        const VOLTS: [[f64; 2]; 2] = [[0.5, 0.5], [-0.5, 0.5]];
        let copper_at = |at: [f64; 2]| {
            let side = if on_trace(path_p, at) { Some(0) } else { on_trace(path_n, at).then_some(1) };
            let pad = || if on_pad(path_p, *p, at) { Some(0) } else { on_pad(path_n, *n, at).then_some(1) };
            Some(Copper { volts: VOLTS[side.or_else(pad)?], is_added: side.is_none() })
        };
        let patches = Patches::new(min, max, PATCH_M, copper_at);
        let coupling_f = |around: Surroundings| {
            let [opposite, equal] = patches.added_energy(around);
            (opposite - equal).max(0.0)
        };
        let pitch_m = hypot2(p[0] - n[0], p[1] - n[1]);
        let [above, below] = self.grounds_between(middle, pitch_m, layer);
        let pairs = above.iter().flat_map(|a| below.iter().map(move |b| (a.0 * b.0, a.1, b.1)));
        pairs.map(|(share, above, below)| share * coupling_f(self.surroundings_of(above, below))).sum()
    }

    /// The capacitance that `pad` adds to that of the paths and of the pads `before` it (farads). Of a pair, it is
    /// what a trace alone would need for the same effect, see the top of this file.
    fn pad_capacitance_f(&self, layer: usize, pad: &CopperShape, before: &[Before]) -> f64 {
        scope::scope!("StubSolver::pad_capacitance_f");
        /// Copper around the pad that can shield it or couple to it (metres).
        const MARGIN_M: f64 = 1.0e-3;
        const PATCH_M: f64 = 0.05e-3;
        let volts: &[f64] = if self.paths.len() == 2 { &[0.5, -0.5] } else { &[1.0] };
        let (min, max) = pad.aabb();
        let (min, max) = (min.map(|v| v - MARGIN_M), max.map(|v| v + MARGIN_M));
        // The traces, the pads around holes, and what was added before
        let mut strokes: Vec<([[f64; 2]; 2], f64, f64)> = Vec::new();
        let mut shapes: Vec<(&CopperShape, f64)> = Vec::new();
        let mut own_volts = 1.0;
        for (index, (path, &volts)) in self.paths.iter().zip(volts).enumerate() {
            for span in path.spans().filter(|span| span.layer == layer) {
                strokes.extend(span.points.windows(2).zip(&span.widths_m).map(|(s, w)| ([s[0], s[1]], 0.5 * w, volts)));
            }
            let features = self.board.layer_by_row(layer).into_iter().flat_map(|row| &row.features);
            let of_net = features.filter(|f| f.role == FeatureRole::Pad && f.net.as_deref() == Some(&path.net));
            let around_holes = of_net.filter(|feat| is_around_a_hole(self.board, &path.net, &feat.shape));
            shapes.extend(around_holes.map(|feat| (&feat.shape, volts)));
            let earlier = before.iter().filter(|(of_path, on_layer, _)| (*of_path, *on_layer) == (index, layer));
            shapes.extend(earlier.map(|&(_, _, shape)| (shape, volts)));
            if path.net == self.path.net {
                own_volts = volts;
            }
        }
        let volts_at = |p: [f64; 2]| {
            let stroke = strokes.iter().find(|(s, r, _)| point_to_segment_dist(p, s[0], s[1]) <= *r).map(|s| s.2);
            stroke.or_else(|| shapes.iter().find(|(shape, _)| shape.contains_point(p)).map(|s| s.1))
        };
        let copper_at = |p: [f64; 2]| {
            let copper = |volts: f64, is_added: bool| Copper { volts: [volts], is_added };
            let before = volts_at(p).map(|volts| copper(volts, false));
            before.or_else(|| pad.contains_point(p).then_some(copper(own_volts, true)))
        };
        let around = self.surroundings(center_of(pad), layer);
        let [energy] = Patches::new(min, max, PATCH_M, copper_at).added_energy(around);
        energy / (own_volts * own_volts)
    }

    /// How much the inductance of the trace falls where it goes along pad `index` of the path (henries). The
    /// current spreads out in the pad, but no further to each side than half of the way that it has there.
    fn less_inductance_h(&self, layer: usize, index: usize) -> Result<f64, ImpedanceError> {
        scope::scope!("StubSolver::less_inductance_h");
        const STEP_M: f64 = 0.02e-3;
        let pad = &self.path.pads[index].shape;
        let before = &self.path.pads[..index];
        let mut on: Vec<([f64; 2], [f64; 2], f64)> = Vec::new();
        for span in self.path.spans().filter(|span| span.layer == layer) {
            let steps = (span.length_m / STEP_M) as usize;
            on.extend((0..steps).map(|k| span.sample_at((k as f64 + 0.5) * STEP_M)).filter(|(p, ..)| {
                let is_new = !before.iter().any(|other| other.layer == layer && other.shape.contains_point(*p));
                is_new && pad.contains_point(*p)
            }));
        }
        let along_m = on.len() as f64 * STEP_M;
        let Some(&(at, tangent, width_m)) = on.get(on.len() / 2) else { return Ok(0.0) };
        // The mean width that the current has
        let mut spread_m = 0.0;
        for (p, tangent, width_m) in &on {
            let hits = pad.intersect_cut_line(*p, [-tangent[1], tangent[0]], 0.5 * along_m);
            let (from, to) = hits.iter().fold((-0.5 * width_m, 0.5 * width_m), |(a, b), hit| (a.min(hit.0), b.max(hit.1)));
            spread_m += (to - from) / on.len() as f64;
        }
        let inductance_h_per_m = |width_m: f64| -> Result<f64, ImpedanceError> {
            let net = self.path.net.as_str();
            let mut board = self.board.clone();
            for row in &mut board.layers {
                row.features.retain(|feat| feat.net.as_deref() != Some(net));
                if row.stackup_row == layer {
                    let end = |s: f64| [at[0] + s * tangent[0], at[1] + s * tangent[1]];
                    row.features.push(CopperFeature::trace_segment(end(-1.0e-3), end(1.0e-3), width_m, net));
                }
            }
            let across = CutLine { center: at, direction: [-tangent[1], tangent[0]], layer, nets: SignalNets::Single(net) };
            let references = ReferenceNets::new(&board, self.chosen_references);
            let slice = solve_cross_section(&board, &references, across, self.config, None)?;
            Ok(slice.primary_z_ohms() / slice.vp_m_s)
        };
        Ok((along_m * (inductance_h_per_m(width_m)? - inductance_h_per_m(spread_m)?)).max(0.0))
    }

    /// The ground above and below two pads on `layer` that are `pitch_m` apart, with `middle` between them. The planes
    /// there have openings for the vias, so each side has the planes one behind the other, with the share of the
    /// coupling that is like over that plane alone. `None` is what gets past all of them.
    ///
    /// The share that gets through a plane is the square of how much of it is open, within a pitch of the middle: the
    /// field goes through and back again. This is close to solving the pads together with the outline of the plane,
    /// for round openings and slots.
    fn grounds_between(&self, middle: [f64; 2], pitch_m: f64, layer: usize) -> [Vec<(f64, Option<Ground>)>; 2] {
        /// Of the points along the pitch.
        const STEPS: i32 = 8;
        /// A share that is too small to solve for.
        const LEAST: f64 = 0.01;
        let steps = || -STEPS..=STEPS;
        let points: Vec<[f64; 2]> = steps()
            .flat_map(|i| steps().map(move |j| [i, j]))
            .filter(|[i, j]| i * i + j * j <= STEPS * STEPS)
            .map(|at| [0, 1].map(|k| middle[k] + f64::from(at[k]) / f64::from(STEPS) * pitch_m))
            .collect();
        [true, false].map(|is_above| {
            let mut found: Vec<Option<Ground>> = points.iter().map(|&at| self.ground(at, layer, is_above)).collect();
            let distance = |ground: &Option<Ground>| ground.map_or(f64::INFINITY, |ground| ground.distance_m);
            found.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
            let through = |n_open: usize| (n_open as f64 / found.len() as f64).powi(2);
            let mut n_open = found.len();
            let mut shares = Vec::new();
            for plane in found.chunk_by(|a, b| a == b) {
                let before = through(n_open);
                n_open -= plane.len();
                shares.push((before - through(n_open), plane[0]));
            }
            shares.retain(|(share, _)| *share >= LEAST);
            let sum: f64 = shares.iter().map(|(share, _)| share).sum();
            shares.into_iter().map(|(share, ground)| (share / sum, ground)).collect()
        })
    }

    /// The closest ground straight above or below `at` on `layer`.
    fn ground(&self, at: [f64; 2], layer: usize, is_above: bool) -> Option<Ground> {
        let stackup = &self.board.stackup;
        let is_ground = |row: usize| {
            let found = self.board.layer_by_row(row).and_then(|copper| sample_layer_point(&copper.features, at));
            found.is_some_and(|(net, role)| self.references.holds_copper(net, role))
        };
        let [mut distance_m, mut over_er] = [0.0; 2];
        for i in 1..=if is_above { layer } else { stackup.layers.len() - 1 - layer } {
            let row = if is_above { layer - i } else { layer + i };
            if is_ground(row) {
                return Some(Ground { distance_m, epsilon_r: distance_m / over_er });
            }
            let thickness_m = stackup.layers[row].thickness_m;
            distance_m += thickness_m;
            over_er += thickness_m / stackup.layer_epsilon_r(row).unwrap_or(f64::from(stackup.max_epsilon_r()));
        }
        None
    }

    /// The closest ground straight above and below `at` on `layer`.
    fn surroundings(&self, at: [f64; 2], layer: usize) -> Surroundings {
        let [above, below] = [true, false].map(|is_above| self.ground(at, layer, is_above));
        self.surroundings_of(above, below)
    }

    fn surroundings_of(&self, above: Option<Ground>, below: Option<Ground>) -> Surroundings {
        /// Without a plane, the ground is somewhere (metres).
        const NO_PLANE_M: f64 = 3.0e-3;
        match (above, below) {
            (Some(above), Some(below)) => Surroundings::Between {
                heights_m: [below.distance_m, above.distance_m],
                epsilon_r: above.epsilon_r,
            },
            (Some(ground), None) | (None, Some(ground)) => {
                Surroundings::Surface { height_m: ground.distance_m, epsilon_r: ground.epsilon_r }
            }
            (None, None) => Surroundings::Surface {
                height_m: NO_PLANE_M,
                epsilon_r: f64::from(self.board.stackup.max_epsilon_r()),
            },
        }
    }

    /// The capacitance of the barrel and pads of a via with the planes that it goes through (farads), after
    /// Johnson and Graham, High-Speed Digital Design, section 7.
    fn via_capacitance_f(&self, drill: &DrillHole) -> f64 {
        scope::scope!("StubSolver::via_capacitance_f");
        let stackup = &self.board.stackup;
        let nets = [self.path.net.as_str()];
        let rows = drill.start_layer.min(drill.end_layer)..=drill.start_layer.max(drill.end_layer);
        let mut on_rows = rows.clone().filter(|&row| stackup.layers.get(row).is_some_and(|l| l.is_copper()));
        let first = on_rows.next();
        let clearances: Vec<f64> = rows
            .clone()
            .filter_map(|row| measure_ground_radius_m(self.board, drill.center, row, &nets, self.references))
            .collect();
        let pad_m = first
            .and_then(|row| self.board.measure_pad_diameter_m(drill.center, row, Some(&self.path.net)))
            .or(drill.pad_diameter_m)
            .unwrap_or(drill.drill_diameter_m);
        if clearances.is_empty() {
            return 0.0;
        }
        let antipad_m = 2.0 * clearances.iter().sum::<f64>() / clearances.len() as f64;
        let z = stackup.z_spans_from_bottom();
        let height_m = z[*rows.start()].1 - z[*rows.end()].0;
        TAU * EPSILON_0_SI * f64::from(stackup.max_epsilon_r()) * height_m * pad_m / (antipad_m - pad_m).max(0.1e-3)
    }
}
