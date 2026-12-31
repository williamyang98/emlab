//! What hangs off a trace, as open stubs: branches, and pads that the trace goes over.
//!
//! A branch is a tree of lines with the capacitance of its pads. The barrel of a via is a line too. A pad or teardrop is
//! the capacitance that it adds to the traces, and to the other pads there. Of a pair, each hangs on one trace only, and
//! loads the differential mode with a quarter of its admittance: it sees half of the voltage, and half of its
//! current is differential. Two alike, one on each trace, then make up a half, as between two traces in series.
//!
//! The cuts leave out the pads on the path, as they are here. Letting the cuts see them was tried: it depends on
//! where a cut happens to be, and takes a pad to go on forever.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use rf_math::{C0_SI, Complex64};
use via_25d::Abcd;

use pcb_features::{
    Branch, BranchLoad, BranchPiece, CutLine, PathPad, ReferenceNets, SignalNets, StubFeature, StubKind, TraceFeatures,
    TracePath, TracePathItem, ViaJump,
    stubs::{center_of, hole_of, is_around_a_hole},
};
use pcb_import::{
    CopperFeature, CopperShape, DrillHole, FeatureRole, PcbBoard,
    geometry::{hypot2, point_to_segment_dist, sample_layer_point},
};

use crate::{
    barrel::Barrel,
    config::CrossSectionConfig,
    cross_section::{SliceCache, solve_cross_section},
    error::ImpedanceError,
    patches::{Copper, Patches, Surroundings},
};

/// A trace shorter than this is no line of its own (metres).
const MIN_LINE_M: f64 = 0.02e-3;
/// Without a plane, the ground is somewhere (metres).
const NO_PLANE_M: f64 = 3.0e-3;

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
    /// Whether the line is the barrel of a via, and not a trace.
    is_barrel: bool,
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
        Self { pieces: vec![Piece { from: None, line: None, is_barrel: false, capacitance_f }], less_inductance_h }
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
        self.pieces.iter().filter(|p| !p.is_barrel).filter_map(|p| p.line).map(|[_, _, length_m]| length_m).sum::<f64>().max(0.0)
    }

    pub fn capacitance_f(&self) -> f64 {
        self.pieces.iter().map(|p| p.capacitance_f + p.line.map_or(0.0, |[z, vp, length_m]| length_m / (z * vp))).sum()
    }
}

/// Copper that is counted already: the path whose net it has, its layer and shape.
type Before<'a> = (usize, usize, &'a CopperShape);

/// The closest ground on one side of a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ground {
    distance_m: f64,
    /// Of what is in between.
    epsilon_r: f64,
}

/// A row of the stackup, seen from another one.
struct Row {
    index: usize,
    /// Of what is in between (metres).
    distance_m: f64,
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

/// The trace of a [`BranchPiece`] outside of the path and of all pads.
struct ClearPart {
    layer: usize,
    /// Where its cross-section is (metres).
    middle: [f64; 2],
    length_m: f64,
    width_m: f64,
    /// Its first clear place and its last.
    ends: [[f64; 2]; 2],
    /// How closely those are known (metres).
    step_m: f64,
    /// Between the two.
    shape: CopperShape,
}

/// The capacitance at the open end of a trace, beyond that of its length (farads).
fn open_end_f(width_m: f64, around: Surroundings) -> f64 {
    scope::scope!("open_end_f");
    const LENGTH_M: f64 = 1.0e-3;
    // Both have two ends, and one is twice as long
    let of_length_f = |length_m: f64| {
        let copper = |_| Some(Copper { volts: [1.0], is_added: true });
        let [energy] = Patches::new([0.0; 2], [length_m, width_m], 0.25 * width_m, copper).added_energy(around);
        energy
    };
    (of_length_f(LENGTH_M) - 0.5 * of_length_f(2.0 * LENGTH_M)).max(0.0)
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
        let clear: Vec<Option<ClearPart>> =
            branch.pieces.iter().map(|piece| self.clear_part(branch, &teardrops, piece)).collect();
        // The lines have what their cross-sections say, and shield the rest
        let lines = clear.iter().zip(&branch.pieces);
        before.extend(lines.filter_map(|(part, piece)| Some((own_path, piece.layer, &part.as_ref()?.shape))));
        // Pads next, so that a teardrop only has what is beyond its pad and the trace in it
        let mut loads: Vec<(bool, usize, &CopperShape)> = Vec::new();
        for (i, piece) in branch.pieces.iter().enumerate() {
            let pads = piece.pads.iter().filter(|pad| !self.is_around_a_hole(pad));
            loads.extend(pads.map(|pad| (teardrops.contains(&i), i, pad)));
        }
        loads.sort_by_key(|(is_teardrop, ..)| *is_teardrop);
        let mut of_pads_f = vec![0.0; branch.pieces.len()];
        let mut has_pad = vec![[false; 2]; branch.pieces.len()];
        for (is_teardrop, i, pad) in loads {
            let layer = branch.pieces[i].layer;
            of_pads_f[i] += self.pad_capacitance_f(layer, pad, &before);
            before.push((own_path, layer, pad));
            // The lines that end at the pad were taken off with the field round their ends, which no cross-section has.
            // Each end counts once, also with several pads there
            if is_teardrop {
                continue;
            }
            for (part, has_pad) in clear.iter().zip(&mut has_pad) {
                let Some(part) = part.as_ref().filter(|part| part.layer == layer) else { continue };
                for (&end, has_pad) in part.ends.iter().zip(has_pad) {
                    if !*has_pad && pad.distance_to_point(end) <= part.step_m {
                        *has_pad = true;
                        of_pads_f[i] += open_end_f(part.width_m, self.surroundings_below(pad, layer, |_| true));
                    }
                }
            }
        }
        // Of a barrel, what goes on to the other side of where the branch comes in
        let mut open_ends: Vec<Piece> = Vec::new();
        for (i, piece) in branch.pieces.iter().enumerate() {
            let mut line = clear[i].as_ref().map(|part| self.line(piece, part, cache)).transpose()?;
            let mut capacitance_f = of_pads_f[i];
            // A barrel on the path has a model of its own, and one that the branch has been through is counted
            let is_new = |hole: [f64; 2]| {
                let before = branch.pieces[..i].iter().filter_map(|p| p.via.as_ref()).any(|v| v.center == hole);
                !before && !self.jumps().any(|jump| jump.center == hole)
            };
            if let Some(via) = piece.via.as_ref().filter(|via| is_new(via.center)) {
                let from = piece.from.map_or(branch.layer, |from| branch.pieces[from].layer);
                let [near_f, between_f, far_f] = self.barrel(via).capacitances_f(from, piece.layer)?;
                open_ends.push(Piece { from: piece.from, line: None, is_barrel: true, capacitance_f: near_f });
                line = self.barrel_line(between_f, from, piece.layer);
                capacitance_f += far_f;
            }
            // A hole that nothing goes on through
            let holes = piece.pads.iter().filter_map(|pad| hole_of(self.board, &self.path.net, pad));
            let goes_on = |hole: &DrillHole| branch.pieces.iter().any(|p| p.via.as_ref().is_some_and(|v| v.center == hole.center));
            for hole in holes.filter(|hole| is_new(hole.center) && !goes_on(hole)) {
                capacitance_f += self.barrel(hole).capacitances_f(piece.layer, piece.layer)?.iter().sum::<f64>();
            }
            pieces.push(Piece { from: piece.from, line, is_barrel: piece.via.is_some(), capacitance_f });
        }
        pieces.extend(open_ends);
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

    /// The part of `piece` that is neither on the path nor in a pad. A teardrop only adds to the trace in it.
    fn clear_part(&self, branch: &Branch, teardrops: &[usize], piece: &BranchPiece) -> Option<ClearPart> {
        const STEPS: usize = 100;
        let width_m = piece.width_m?;
        let way = [piece.end[0] - piece.start[0], piece.end[1] - piece.start[1]];
        let length_m = hypot2(way[0], way[1]);
        let at = |t: f64| [piece.start[0] + t * way[0], piece.start[1] + t * way[1]];
        let middle = |k: usize| at((k as f64 + 0.5) / STEPS as f64);
        let on_path = |p: [f64; 2]| {
            self.path.spans().filter(|span| span.layer == piece.layer).any(|span| {
                let strokes = span.points.windows(2).zip(&span.widths_m);
                strokes.into_iter().any(|(s, width_m)| point_to_segment_dist(p, s[0], s[1]) < 0.5 * width_m)
            })
        };
        let of_path = self.path.pads.iter().filter(|pad| pad.layer == piece.layer).map(|pad| &pad.shape);
        let others = branch.pieces.iter().enumerate().filter(|(i, _)| !teardrops.contains(i));
        let of_branch = others.filter(|(_, other)| other.layer == piece.layer).flat_map(|(_, other)| &other.pads);
        // Those around holes count with their via or pin
        let features = self.board.layer_by_row(piece.layer).into_iter().flat_map(|row| &row.features);
        let of_net = features.filter(|f| f.role == FeatureRole::Pad && f.net.as_deref() == Some(&self.path.net));
        let of_holes = of_net.map(|feat| &feat.shape).filter(|shape| self.is_around_a_hole(shape));
        let pads: Vec<&CopperShape> = of_path.chain(of_branch).chain(of_holes).collect();
        let is_clear = |p: [f64; 2]| !on_path(p) && !pads.iter().any(|pad| pad.contains_point(p));
        let clear: Vec<usize> = (0..STEPS).filter(|&k| is_clear(middle(k))).collect();
        let clear_m = clear.len() as f64 / STEPS as f64 * length_m;
        if clear_m < MIN_LINE_M {
            return None;
        }
        let ends = [clear[0], clear[clear.len() - 1] + 1].map(|k| at(k as f64 / STEPS as f64));
        let shape = CopperShape::Segment { a: ends[0], b: ends[1], width_m };
        let step_m = length_m / STEPS as f64;
        Some(ClearPart { layer: piece.layer, middle: middle(clear[clear.len() / 2]), length_m: clear_m, width_m, ends, step_m, shape })
    }

    /// `part` of `piece` as a line: impedance (ohms), velocity (m/s) and length (metres).
    fn line(&self, piece: &BranchPiece, part: &ClearPart, cache: &mut SliceCache) -> Result<[f64; 3], ImpedanceError> {
        let way = [piece.end[0] - piece.start[0], piece.end[1] - piece.start[1]];
        let length_m = hypot2(way[0], way[1]);
        let across = CutLine {
            center: part.middle,
            direction: [-way[1] / length_m, way[0] / length_m],
            layer: piece.layer,
            nets: SignalNets::Single(&self.path.net),
        };
        let slice = solve_cross_section(self.board, self.references, across, self.config, Some(cache))?;
        Ok([slice.primary_z_ohms(), slice.vp_m_s, part.length_m])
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
        /// How close other nets have to be (metres).
        const BESIDE_M: f64 = 0.4e-3;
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
        let others = self.others_near(layer, pad.aabb(), BESIDE_M);
        let is_beside = |p: [f64; 2]| pad.distance_to_point(p) <= BESIDE_M && self.is_at_zero(&others, p);
        let copper_at = |p: [f64; 2]| {
            let copper = |volts: f64, is_added: bool| Copper { volts: [volts], is_added };
            let before = volts_at(p).map(|volts| copper(volts, false));
            let added = || pad.contains_point(p).then_some(copper(own_volts, true));
            before.or_else(added).or_else(|| is_beside(p).then_some(copper(0.0, false)))
        };
        let around = self.surroundings_below(pad, layer, |p| volts_at(p).is_none());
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

    /// The copper on `layer` that is no further than `reach_m` from the box from `min` to `max`.
    fn others_near(&self, layer: usize, (min, max): ([f64; 2], [f64; 2]), reach_m: f64) -> Vec<&CopperFeature> {
        let features = self.board.layer_by_row(layer).into_iter().flat_map(|row| &row.features);
        let is_near = |feat: &&CopperFeature| {
            let (a, b) = feat.shape.aabb();
            (0..2).all(|k| a[k] <= max[k] + reach_m && b[k] >= min[k] - reach_m)
        };
        features.filter(is_near).collect()
    }

    /// Whether the copper at `p`, of those in `near`, counts as 0 V: that of all other nets, as in a cross-section, but
    /// for planes that don't count as ground.
    fn is_at_zero(&self, near: &[&CopperFeature], p: [f64; 2]) -> bool {
        sample_layer_point(near.iter().copied(), p).is_some_and(|(net, role)| match net {
            Some(net) => {
                let is_tested = self.paths.iter().any(|path| path.net == net);
                self.references.holds(net) || (!is_tested && !self.references.floats(net))
            }
            None => role == FeatureRole::Pour,
        })
    }

    /// The rows of the stackup above or below `layer`, the closest first.
    fn rows_from(&self, layer: usize, is_above: bool) -> impl Iterator<Item = Row> {
        let stackup = &self.board.stackup;
        let [mut distance_m, mut over_er] = [0.0; 2];
        (1..=if is_above { layer } else { stackup.layers.len() - 1 - layer }).map(move |i| {
            let index = if is_above { layer - i } else { layer + i };
            let row = Row { index, distance_m, epsilon_r: distance_m / over_er };
            let thickness_m = stackup.layers[index].thickness_m;
            distance_m += thickness_m;
            over_er += thickness_m / stackup.layer_epsilon_r(index).unwrap_or(f64::from(stackup.max_epsilon_r()));
            row
        })
    }

    /// The closest ground straight above or below `at` on `layer`.
    fn ground(&self, at: [f64; 2], layer: usize, is_above: bool) -> Option<Ground> {
        let is_ground = |row: &Row| {
            let found = self.board.layer_by_row(row.index).and_then(|copper| sample_layer_point(&copper.features, at));
            found.is_some_and(|(net, role)| self.references.holds_copper(net, role))
        };
        let row = self.rows_from(layer, is_above).find(is_ground)?;
        Some(Ground { distance_m: row.distance_m, epsilon_r: row.epsilon_r })
    }

    /// The ground above and below the part of `shape` that `is_new`, as planes at the distance that gives the same
    /// capacitance. Where a plane has an opening, the closest ground is aside, at the rim, or on the next plane.
    fn surroundings_below(&self, shape: &CopperShape, layer: usize, is_new: impl Fn([f64; 2]) -> bool) -> Surroundings {
        /// How far aside ground is looked for (metres).
        const REACH_M: f64 = 1.0e-3;
        const STEP_M: f64 = 0.1e-3;
        let (min, max) = shape.aabb();
        let count = [0, 1].map(|k| ((max[k] - min[k] + 2.0 * REACH_M) / STEP_M).ceil() as usize);
        let places: Vec<[f64; 2]> = (0..count[0])
            .flat_map(|i| (0..count[1]).map(move |j| [i, j]))
            .map(|at| [0, 1].map(|k| min[k] - REACH_M + (at[k] as f64 + 0.5) * STEP_M))
            .collect();
        let on: Vec<[f64; 2]> = places.iter().copied().filter(|&p| shape.contains_point(p) && is_new(p)).collect();
        let on = if on.is_empty() { vec![center_of(shape)] } else { on };
        let [above, below] = [true, false].map(|is_above| {
            let mut closest: Vec<Option<Ground>> = vec![None; on.len()];
            for row in self.rows_from(layer, is_above) {
                let near = self.others_near(row.index, (min, max), REACH_M);
                let ground: Vec<[f64; 2]> = places.iter().copied().filter(|&p| self.is_at_zero(&near, p)).collect();
                for (p, closest) in on.iter().zip(&mut closest) {
                    let aside = ground.iter().map(|g| hypot2(g[0] - p[0], g[1] - p[1]));
                    let aside_m = aside.fold(f64::INFINITY, f64::min);
                    let distance_m = aside_m.hypot(row.distance_m);
                    if distance_m < closest.map_or(NO_PLANE_M, |ground| ground.distance_m) {
                        *closest = Some(Ground { distance_m, epsilon_r: row.epsilon_r });
                    }
                }
            }
            let found: Vec<Ground> = closest.iter().filter_map(|ground| *ground).collect();
            let epsilon_r = found.iter().map(|ground| ground.epsilon_r).sum::<f64>() / found.len() as f64;
            let per_m = closest.iter().map(|ground| 1.0 / ground.map_or(NO_PLANE_M, |ground| ground.distance_m));
            (!found.is_empty()).then(|| Ground { distance_m: on.len() as f64 / per_m.sum::<f64>(), epsilon_r })
        });
        self.surroundings_of(above, below)
    }

    fn surroundings_of(&self, above: Option<Ground>, below: Option<Ground>) -> Surroundings {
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

    fn barrel(&self, hole: &DrillHole) -> Barrel {
        Barrel::measure(self.board, self.references, &self.path.net, hole)
    }

    /// The part of a barrel between two rows of the stackup that has `capacitance_f`, as a line. The pulse goes up it at the
    /// speed in the board.
    fn barrel_line(&self, capacitance_f: f64, from: usize, to: usize) -> Option<[f64; 3]> {
        let z = self.board.stackup.z_spans_from_bottom();
        let height_m = z[from.min(to)].1 - z[from.max(to)].0;
        let vp_m_s = C0_SI / f64::from(self.board.stackup.max_epsilon_r()).sqrt();
        (from != to && capacitance_f > 0.0).then(|| [height_m / (vp_m_s * capacitance_f), vp_m_s, height_m])
    }
}
