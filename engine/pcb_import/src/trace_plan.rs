//! [`TracePlan`]: a trace split into the places to solve, measured on the board. No field is solved for it, so it
//! can be read and tested on its own: which layers, positions and directions the cuts have, where the ground is, which
//! ground vias count for a via, and what else loads the trace.
//!
//! @design(analysis/trace_impedance#running-it)

use job_pool::Shared;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use crate::{
    board::PcbBoard,
    error::PcbImportError,
    geometry::hypot2,
    path::{PairPoint, PathCoverage, TracePath, TracePathItem, TraceSpan, ViaJump},
    plane_gaps::{PathPoint, PlaneGap, find_gaps},
    reference::{ReferenceNets, is_ground_name},
    slicer::{CrossSectionConfig, CutCopper, SignalNets, SliceLayout, SliceSignature, cut_layout},
    stubs::{StubKind, StubStep, stub_steps},
    trace_setup::TraceSetup,
    via_plan::{ViaJumpPlan, ViaStep, ViaZone},
};

/// A path that goes further across pads and pours than this isn't just a trace (metres).
const MAX_ACROSS_COPPER_M: f64 = 2.0e-3;
/// Branches shorter than this in total are the ends of traces inside pads (metres).
const MIN_BRANCH_M: f64 = 0.2e-3;
/// Halvings of a sample step to find where the cross-section changes: to 1/16 of the step.
const EDGE_HALVINGS: usize = 4;

/// What is solved to get the impedance of a trace or a pair, from port 1 to port 2. [`crate::TraceAnalysis`] solves it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TracePlan {
    /// One net, or the two of a pair.
    pub net_names: Vec<String>,
    /// How the path of each net was chosen, and what it leaves out.
    pub coverage: Vec<PathCoverage>,
    /// Impedance of the ports (ohms), of a pair the differential one.
    pub port_ohms: f64,
    pub total_length_m: f64,
    /// The way of the signal, in its order. Each starts where the one before ends.
    pub segments: Vec<TraceSegment>,
    /// What loads the trace beside that way.
    pub lumped: Vec<LumpedPlan>,
    /// What was assumed or left out.
    pub caveats: Vec<String>,
    pub(crate) board: Shared<PcbBoard>,
    pub(crate) config: CrossSectionConfig,
    pub(crate) references: ReferenceNets,
    pub(crate) paths: Vec<TracePath>,
}

/// A piece of a [`TracePlan`] that has a length along the trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TraceSegment {
    CrossSection(Box<CrossSectionPlan>),
    ViaJump(Box<ViaJumpPlan>),
}

/// A cut across the trace, and the stretch of it that the cut stands for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossSectionPlan {
    /// Distance of the cut from port 1 (metres).
    pub distance_m: f64,
    /// Where the stretch starts and ends, in distance from port 1 (metres).
    pub range_m: [f64; 2],
    /// Middle of the trace, or between the two of a pair (metres).
    pub pos: [f64; 2],
    /// Direction of the cut, as a unit vector: straight across the trace, for a pair from the negative to the
    /// positive one.
    pub cut_dir: [f64; 2],
    /// Stackup row of the trace.
    pub layer: usize,
    pub trace_width_m: f64,
    /// Between the two traces of a pair.
    pub pair_gap_m: Option<f64>,
    /// How far the cut reaches to each side (metres), see [`CrossSectionConfig::half_width_m`].
    pub half_width_m: f64,
    /// All the copper in the cut.
    pub copper: Vec<CutCopper>,
    /// Stackup row of the closest ground straight above the trace. `None` without any.
    pub ground_above: Option<usize>,
    pub ground_below: Option<usize>,
    /// See [`SliceResult::borrowed_ground`](crate::SliceResult::borrowed_ground).
    pub borrowed_ground: Option<String>,
    /// Cuts with the same one have the same impedance.
    pub(crate) signature: SliceSignature,
}

/// Something that loads the trace, but is no stretch of it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LumpedPlan {
    pub kind: LumpedKind,
    /// The net that it is on. For a gap, that of the trace.
    pub net: String,
    /// Where it is on the trace (metres).
    pub at: [f64; 2],
    /// Stackup row: of the pad, of the start of the branch, or of the plane with the gap.
    pub layer: usize,
    /// Stackup row of the trace there.
    pub trace_layer: usize,
    /// Distance from port 1 (metres). Only a gap has a length along the trace.
    pub range_m: [f64; 2],
    /// Length of the traces of a branch (metres).
    pub branch_length_m: f64,
    pub(crate) work: LumpedWork,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LumpedKind {
    /// A pad on the way.
    Pad,
    /// Copper that leads away from the path.
    Branch,
    /// A gap in a plane under the trace. It changes the cross-sections over it.
    PlaneGap,
}

/// What is needed to solve a [`LumpedPlan`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum LumpedWork {
    Stub {
        /// One of [`TracePlan::paths`].
        path: usize,
        stub: StubStep,
    },
    Gap(PlaneGap),
}

impl TraceSegment {
    /// Where it starts and ends, in distance from port 1 (metres).
    pub fn range_m(&self) -> [f64; 2] {
        match self {
            Self::CrossSection(cut) => cut.range_m,
            Self::ViaJump(via) => [via.distance_m, via.distance_m + via.length_m],
        }
    }
}

impl CrossSectionPlan {
    /// Length of the trace that it stands for (metres).
    pub fn length_m(&self) -> f64 {
        self.range_m[1] - self.range_m[0]
    }
}

impl TracePlan {
    pub fn single_ended(
        board: impl Into<Shared<PcbBoard>>,
        net: &str,
        config: &CrossSectionConfig,
    ) -> Result<Self, PcbImportError> {
        let board = board.into();
        let setup = TraceSetup::single_ended(&board, net, config)?;
        Self::new(board, &setup)
    }

    /// Of the pair `(net_p, net_n)`.
    pub fn differential(
        board: impl Into<Shared<PcbBoard>>,
        net_p: &str,
        net_n: &str,
        config: &CrossSectionConfig,
    ) -> Result<Self, PcbImportError> {
        let board = board.into();
        let setup = TraceSetup::differential(&board, net_p, net_n, config)?;
        Self::new(board, &setup)
    }

    pub fn new(board: impl Into<Shared<PcbBoard>>, setup: &TraceSetup) -> Result<Self, PcbImportError> {
        gpu_common::profile_scope!("TracePlan::new");
        let board = board.into();
        let mut tracer = Tracer::new(&board, setup)?;
        let mut caveats = Vec::new();
        for path in &setup.paths {
            caveats.extend(branch_caveats(path, setup.config.branches));
        }
        if let Some([from, to]) = setup.config.range_m {
            caveats.push(format!("Only {:.1} to {:.1} mm of the trace is profiled.", from * 1e3, to * 1e3));
        }
        // The two of a pair return each other's current, see `plane_gaps.rs`
        let (gaps, endless) = if setup.is_differential() { Default::default() } else { tracer.plane_gaps() };
        for gap in &gaps {
            tracer.cut_over(gap.range_m);
        }
        caveats.extend(endless.iter().map(|[from, to]| {
            format!(
                "The plane has a gap from {:.1} to {:.1} mm that goes on for more than 6 mm beside the trace. The \
                 way of the return current round it isn't counted, so the impedance there is higher than shown.",
                from * 1e3,
                to * 1e3
            )
        }));
        let segments = tracer.segments(&mut caveats)?;
        let mut lumped: Vec<LumpedPlan> = gaps.into_iter().map(|gap| LumpedPlan::of_gap(gap, &setup.paths[0])).collect();
        if setup.config.branches {
            lumped.extend(tracer.stubs());
        }
        Ok(Self {
            net_names: setup.nets(),
            coverage: setup.paths.iter().map(|path| path.coverage.clone()).collect(),
            port_ohms: setup.port_ohms,
            total_length_m: tracer.total_length_m,
            segments,
            lumped,
            caveats,
            references: tracer.references,
            config: setup.config.clone(),
            paths: setup.paths.clone(),
            board,
        })
    }

    pub fn is_differential(&self) -> bool {
        self.net_names.len() == 2
    }

    /// Around the whole path, or both of a pair (metres).
    pub fn bounds_m(&self) -> Option<([f64; 2], [f64; 2])> {
        self.paths.iter().filter_map(TracePath::bounds_m).reduce(|a, b| {
            ([0, 1].map(|k| a.0[k].min(b.0[k])), [0, 1].map(|k| a.1[k].max(b.1[k])))
        })
    }

    pub fn cross_sections(&self) -> impl Iterator<Item = &CrossSectionPlan> {
        self.segments.iter().filter_map(|segment| match segment {
            TraceSegment::CrossSection(cut) => Some(&**cut),
            TraceSegment::ViaJump(_) => None,
        })
    }

    pub fn via_jumps(&self) -> impl Iterator<Item = &ViaJumpPlan> {
        self.segments.iter().filter_map(|segment| match segment {
            TraceSegment::ViaJump(via) => Some(&**via),
            TraceSegment::CrossSection(_) => None,
        })
    }

    pub(crate) fn signal_nets(&self) -> SignalNets<'_> {
        signal_nets(&self.net_names)
    }
}

impl LumpedPlan {
    fn of_gap(gap: PlaneGap, path: &TracePath) -> Self {
        Self {
            kind: LumpedKind::PlaneGap,
            net: path.net.clone(),
            at: gap.at,
            layer: gap.layer,
            trace_layer: gap.trace_layer,
            range_m: gap.range_m,
            branch_length_m: 0.0,
            work: LumpedWork::Gap(gap),
        }
    }
}

/// `names` has one or two.
fn signal_nets(names: &[String]) -> SignalNets<'_> {
    match names {
        [pos, neg] => SignalNets::Differential { pos, neg },
        names => SignalNets::Single(names.first().map_or("", String::as_str)),
    }
}

/// What the path leaves out, or takes for a trace.
fn branch_caveats(path: &TracePath, with_branches: bool) -> Vec<String> {
    let mut caveats = Vec::new();
    let PathCoverage { ends, other_pins, unconnected_pins, branch_length_m, across_copper_m } = &path.coverage;
    let way = match ends {
        [Some(start), Some(end)] => format!("from {start} to {end}"),
        _ => "between two of its ends".into(),
    };
    if *branch_length_m > MIN_BRANCH_M {
        let beside: Vec<&str> =
            other_pins.iter().filter(|pin| !unconnected_pins.contains(pin)).map(String::as_str).collect();
        let to = if beside.is_empty() { String::new() } else { format!(" to {}", beside.join(", ")) };
        let (net, length_mm) = (&path.net, branch_length_m * 1e3);
        caveats.push(if with_branches {
            format!(
                "'{net}' is profiled {way}. Its {length_mm:.1} mm of branches{to} count as open, without \
                 the parts at their ends."
            )
        } else {
            format!("'{net}' is profiled {way}, without {length_mm:.1} mm of branches{to}.")
        });
    }
    if *across_copper_m > MAX_ACROSS_COPPER_M {
        caveats.push(format!(
            "'{}' goes {:.1} mm across pads and pours, which are profiled as if they were a trace.",
            path.net,
            across_copper_m * 1e3
        ));
    }
    if !unconnected_pins.is_empty() {
        caveats.push(format!(
            "'{}' is profiled {way}, but no copper was found from there to {}.",
            path.net,
            unconnected_pins.join(", ")
        ));
    }
    caveats
}

/// Traces on one layer, or the two of a pair.
#[derive(Clone, Debug)]
struct Run {
    span: TraceSpan,
    partner: Option<TraceSpan>,
    /// Distance from port 1 (metres).
    start_m: f64,
}

impl Run {
    /// The mean length of the pair.
    fn length_m(&self) -> f64 {
        let partner = self.partner.as_ref().unwrap_or(&self.span);
        0.5 * (self.span.length_m + partner.length_m)
    }

    /// Centre and direction of the cut at `along` the run, from 0 to 1.
    fn cut_at(&self, along: f64) -> ([f64; 2], [f64; 2]) {
        let s = along * self.span.length_m;
        let (pos, tangent, _) = self.span.sample_at(s);
        let across = [-tangent[1], tangent[0]];
        let Some(partner) = &self.partner else {
            return (pos, across);
        };
        let PairPoint { on_span: p, on_partner: n } = self.span.pair_at(partner, s);
        let center = [0.5 * (p[0] + n[0]), 0.5 * (p[1] + n[1])];
        let distance = hypot2(p[0] - n[0], p[1] - n[1]);
        if distance <= 1e-6 {
            return (center, across);
        }
        (center, [(p[0] - n[0]) / distance, (p[1] - n[1]) / distance])
    }

    /// The part of the run, from 0 to 1, that is outside the circles around the vias at its ends.
    /// In the middle of a run that is all inside, the start is the end.
    fn clear_of_vias(&self, before: Option<ViaZone>, after: Option<ViaZone>) -> [f64; 2] {
        const STEPS: usize = 400;
        let is_clear = |i: &usize, via: &ViaZone| {
            let (pos, ..) = self.span.sample_at(*i as f64 / STEPS as f64 * self.span.length_m);
            hypot2(pos[0] - via.center[0], pos[1] - via.center[1]) >= via.radius_m
        };
        let start = before.map_or(Some(0), |via| (0..=STEPS).find(|i| is_clear(i, &via)));
        let end = after.map_or(Some(STEPS), |via| (0..=STEPS).rfind(|i| is_clear(i, &via)));
        match (start, end) {
            (Some(start), Some(end)) if start < end => {
                [start as f64 / STEPS as f64, end as f64 / STEPS as f64]
            }
            _ => [0.5, 0.5],
        }
    }
}

/// One place on the way, before it is measured.
#[derive(Clone, Debug)]
enum Stop {
    Cut {
        /// One of [`Tracer::runs`].
        run: usize,
        /// Where on the run it is, from 0 to 1.
        along: f64,
        /// Length that the cut stands for if nothing changes (metres).
        length_m: f64,
    },
    Via(Box<ViaStep>),
}

/// The last cut, to find out where the next one starts to differ.
struct LastCut {
    run: usize,
    along: f64,
    signature: SliceSignature,
}

/// Finds the parts of a [`TracePlan`].
pub(crate) struct Tracer<'a> {
    pub board: &'a PcbBoard,
    pub references: ReferenceNets,
    pub config: &'a CrossSectionConfig,
    pub net_names: Vec<String>,
    pub port_ohms: f64,
    paths: &'a [TracePath],
    runs: Vec<Run>,
    stops: Vec<Stop>,
    total_length_m: f64,
}

impl<'a> Tracer<'a> {
    pub fn new(board: &'a PcbBoard, setup: &'a TraceSetup) -> Result<Self, PcbImportError> {
        let mut this = Self {
            board,
            references: ReferenceNets::checked(board, &setup.config)?,
            config: &setup.config,
            net_names: setup.nets(),
            port_ohms: setup.port_ohms,
            paths: &setup.paths,
            runs: Vec::new(),
            stops: Vec::new(),
            total_length_m: 0.0,
        };
        for (i, item, partner) in setup.items() {
            match (item, partner) {
                (TracePathItem::Span(span), Some(TracePathItem::Span(partner))) => this.add_cuts(i, span, Some(partner)),
                (TracePathItem::Span(span), _) => this.add_cuts(i, span, None),
                (TracePathItem::ViaJump(jump), Some(TracePathItem::ViaJump(partner))) => {
                    this.add_via(i, jump, Some(partner));
                }
                (TracePathItem::ViaJump(jump), _) => this.add_via(i, jump, None),
            }
        }
        Ok(this)
    }

    /// The item of the path at `index`. The two of a pair have the same kind.
    fn item(&self, index: Option<usize>) -> Option<&'a TracePathItem> {
        self.paths[0].items.get(index?)
    }

    /// Cuts along `span`, the item at `index`, across it or across the pair that it forms with `partner`.
    fn add_cuts(&mut self, index: usize, span: &TraceSpan, partner: Option<&TraceSpan>) {
        let zone = |i: Option<usize>| match self.item(i)? {
            TracePathItem::ViaJump(jump) => Some(self.via_zone(jump)),
            TracePathItem::Span(_) => None,
        };
        let run = Run { span: span.clone(), partner: partner.cloned(), start_m: self.total_length_m };
        // Next to a via, a cut would go through its pad and antipad. They are in the via's own model,
        // and the traces there are too short to be a line. The nearest cut outside stands for them.
        let [from, to] = run.clear_of_vias(zone(index.checked_sub(1)), zone(Some(index + 1)));
        let run_length_m = run.length_m();
        let step_m = self.config.sample_step_m.max(0.1e-3);
        let n_cuts = (((to - from) * run_length_m / step_m).ceil() as usize).max(1);
        let cut_length = (to - from) / n_cuts as f64;
        for k in 0..n_cuts {
            let mut length = cut_length;
            if k == 0 {
                length += from;
            }
            if k + 1 == n_cuts {
                length += 1.0 - to;
            }
            self.stops.push(Stop::Cut {
                run: self.runs.len(),
                along: from + (k as f64 + 0.5) * cut_length,
                length_m: length * run_length_m,
            });
        }
        self.runs.push(run);
        self.total_length_m += run_length_m;
    }

    /// The via that is the item at `index`.
    fn add_via(&mut self, index: usize, jump: &ViaJump, partner: Option<&ViaJump>) {
        let span = |i: Option<usize>| match self.item(i)? {
            TracePathItem::Span(span) => Some(span),
            TracePathItem::ViaJump(_) => None,
        };
        let z_spans = self.board.stackup.z_spans_from_bottom();
        let z_mid = |row: usize| 0.5 * (z_spans[row].0 + z_spans[row].1);
        let length_m = (z_mid(jump.entry_layer) - z_mid(jump.exit_layer)).abs().max(0.1e-3);
        self.stops.push(Stop::Via(Box::new(ViaStep {
            jump: jump.clone(),
            partner: partner.cloned(),
            distance_m: self.total_length_m,
            length_m,
            entry_width_m: span(index.checked_sub(1)).and_then(|s| s.widths_m.last().copied()),
            exit_width_m: span(Some(index + 1)).and_then(|s| s.widths_m.first().copied()),
        })));
        self.total_length_m += length_m;
    }

    /// The gaps in the planes under each run, and where they are too large to be solved.
    pub fn plane_gaps(&self) -> (Vec<PlaneGap>, Vec<[f64; 2]>) {
        const STEP_M: f64 = 0.05e-3;
        let mut found = (Vec::new(), Vec::new());
        for run in &self.runs {
            let length_m = run.length_m();
            let steps = (length_m / STEP_M).ceil().max(1.0) as usize;
            let point = |i: usize| -> PathPoint {
                let along = i as f64 / steps as f64;
                let (at, across) = run.cut_at(along);
                (run.start_m + along * length_m, at, across, run.span.sample_at(along * run.span.length_m).2)
            };
            let points: Vec<PathPoint> = (0..=steps).map(point).collect();
            let (gaps, endless) = find_gaps(self.board, &self.references, self.paths, run.span.layer, &points);
            found.0.extend(gaps);
            found.1.extend(endless);
        }
        found
    }

    /// Moves the closest cut to the middle of `range_m`, if it has none. It then stands for the gap there, as
    /// where the cross-section changes is searched for.
    fn cut_over(&mut self, range_m: [f64; 2]) {
        let middle_m = 0.5 * (range_m[0] + range_m[1]);
        let mut closest: Option<(f64, &mut f64, f64)> = None;
        for stop in &mut self.stops {
            let Stop::Cut { run, along, length_m } = stop else { continue };
            let run = &self.runs[*run];
            let run_length_m = run.length_m();
            let at_m = run.start_m + *along * run_length_m;
            if (range_m[0]..range_m[1]).contains(&at_m) {
                return;
            }
            let apart_m = (at_m - middle_m).abs();
            if apart_m <= 0.5 * *length_m && closest.as_ref().is_none_or(|(least_m, ..)| apart_m < *least_m) {
                closest = Some((apart_m, along, (middle_m - run.start_m) / run_length_m));
            }
        }
        if let Some((_, along, middle)) = closest {
            *along = middle;
        }
    }

    /// The pads and branches of all paths.
    fn stubs(&self) -> Vec<LumpedPlan> {
        let mut out = Vec::new();
        for (path, trace) in self.paths.iter().enumerate() {
            out.extend(stub_steps(trace).into_iter().map(|stub| {
                let run = &self.runs[stub.span];
                let (kind, branch_length_m) = match &stub.kind {
                    StubKind::Pad(_) => (LumpedKind::Pad, 0.0),
                    StubKind::Branch(branch) => (LumpedKind::Branch, branch.length_m()),
                };
                LumpedPlan {
                    kind,
                    net: stub.net.clone(),
                    at: stub.at,
                    layer: stub.layer,
                    trace_layer: stub.layer,
                    range_m: [run.start_m + stub.along * run.length_m(); 2],
                    branch_length_m,
                    work: LumpedWork::Stub { path, stub },
                }
            }));
        }
        out
    }

    fn layout(&self, run: &Run, along: f64) -> Result<SliceLayout, PcbImportError> {
        let (center, cut_dir) = run.cut_at(along);
        cut_layout(self.board, center, cut_dir, run.span.layer, signal_nets(&self.net_names), self.config)
    }

    /// Measures all stops. A cut that goes through no trace is left out, and the one next to it stands for its length.
    ///
    /// @design(analysis/trace_impedance#cut-across-the-trace)
    fn segments(&self, caveats: &mut Vec<String>) -> Result<Vec<TraceSegment>, PcbImportError> {
        let mut out: Vec<TraceSegment> = Vec::new();
        let mut last_cut: Option<LastCut> = None;
        // Cuts that were left out, why the first was, and the length that the next one has to stand for
        let (mut missed, mut first_miss, mut missed_length_m) = (0, None, 0.0);
        let (mut references_seen, mut floating_seen) = (BTreeSet::new(), BTreeSet::new());
        // The end of a cut can still move
        let lengthen = |out: &mut Vec<TraceSegment>, by_m: f64| {
            if let Some(TraceSegment::CrossSection(cut)) = out.last_mut() {
                cut.range_m[1] += by_m;
            }
        };
        for stop in &self.stops {
            let (run_index, along, length_m) = match stop {
                Stop::Cut { run, along, length_m } => (*run, *along, *length_m),
                Stop::Via(step) => {
                    let before = out.iter().rev().find_map(|segment| match segment {
                        TraceSegment::CrossSection(cut) => Some(&**cut),
                        TraceSegment::ViaJump(_) => None,
                    });
                    let (via, new) = self.via_plan(step, before);
                    for caveat in new {
                        if !caveats.contains(&caveat) {
                            caveats.push(caveat);
                        }
                    }
                    out.push(TraceSegment::ViaJump(Box::new(via)));
                    continue;
                }
            };
            let run = &self.runs[run_index];
            let layout = match self.layout(run, along) {
                Ok(layout) => layout,
                Err(why) => {
                    missed += 1;
                    first_miss.get_or_insert(why);
                    match out.last() {
                        Some(TraceSegment::CrossSection(_)) => lengthen(&mut out, length_m),
                        _ => missed_length_m += length_m,
                    }
                    continue;
                }
            };
            references_seen.extend(layout.references_seen);
            floating_seen.extend(layout.floating.into_iter().map(|(net, _)| net));

            // The cross-section often changes in one place, such as the edge of a gap in the plane
            let mut shift_m = 0.0;
            if let Some(last) = last_cut.take()
                && last.run == run_index
                && last.signature != layout.signature
            {
                let middle = 0.5 * (last.along + along);
                shift_m = (self.change_between(run, &last, along, &layout.signature) - middle) * run.length_m();
                lengthen(&mut out, shift_m);
            }
            let start_m = out.last().map_or(0.0, |segment| segment.range_m()[1]);
            let end_m = start_m + length_m + std::mem::take(&mut missed_length_m) - shift_m;
            let (pos, cut_dir) = run.cut_at(along);
            let norm = hypot2(cut_dir[0], cut_dir[1]);
            out.push(TraceSegment::CrossSection(Box::new(CrossSectionPlan {
                distance_m: run.start_m + along * run.length_m(),
                range_m: [start_m, end_m],
                pos,
                cut_dir: [cut_dir[0] / norm, cut_dir[1] / norm],
                layer: run.span.layer,
                trace_width_m: layout.trace_width_m,
                pair_gap_m: layout.pair_gap_m,
                half_width_m: layout.half_width_m,
                copper: layout.copper,
                ground_above: layout.ground_above,
                ground_below: layout.ground_below,
                borrowed_ground: layout.borrowed_ground,
                signature: layout.signature.clone(),
            })));
            last_cut = Some(LastCut { run: run_index, along, signature: layout.signature });
        }
        if let Some(why) = first_miss {
            let cuts = out.iter().filter(|segment| matches!(segment, TraceSegment::CrossSection(_))).count();
            if cuts == 0 {
                return Err(why);
            }
            caveats.push(missed_caveat(missed, cuts, &why));
            let last = out.iter_mut().rev().find_map(|segment| match segment {
                TraceSegment::CrossSection(cut) => Some(cut),
                TraceSegment::ViaJump(_) => None,
            });
            if let Some(cut) = last {
                cut.range_m[1] += missed_length_m;
            }
        }
        // The traces after a via are only known now
        for i in 0..out.len() {
            let (done, rest) = out.split_at_mut(i + 1);
            if let (Some(TraceSegment::ViaJump(via)), Some(TraceSegment::CrossSection(after))) =
                (done.last_mut(), rest.first())
            {
                self.set_gaps_after(via, after);
            }
        }
        caveats.extend(ground_caveats(&references_seen, &floating_seen));
        Ok(out)
    }

    /// Where on `run` the cross-section changes from that of `last` to `signature`, the one at `along`. Half-way if it
    /// changes gradually.
    fn change_between(&self, run: &Run, last: &LastCut, along: f64, signature: &SliceSignature) -> f64 {
        let [mut same, mut changed] = [last.along, along];
        for _ in 0..EDGE_HALVINGS {
            let half = 0.5 * (same + changed);
            match self.layout(run, half).map(|layout| layout.signature) {
                Ok(s) if s == last.signature => same = half,
                Ok(s) if s == *signature => changed = half,
                _ => return 0.5 * (last.along + along),
            }
        }
        0.5 * (same + changed)
    }
}

pub(crate) fn missed_caveat(missed: usize, solved: usize, why: &PcbImportError) -> String {
    format!(
        "{missed} of {} cross-sections couldn't be solved, and count as the ones next to them. The first: {why}",
        missed + solved
    )
}

/// `references` and `floating` are the nets with a plane in the cuts that count as ground, and those that don't.
fn ground_caveats(references: &BTreeSet<String>, floating: &BTreeSet<String>) -> Vec<String> {
    let mut caveats = Vec::new();
    let power: Vec<&str> = references.iter().map(String::as_str).filter(|net| !is_ground_name(net)).collect();
    if !power.is_empty() {
        caveats.push(format!(
            "{} counts as ground here. That takes capacitors from there to ground near the trace.",
            power.join(", ")
        ));
    }
    if !floating.is_empty() {
        let floating: Vec<&str> = floating.iter().map(String::as_str).collect();
        caveats.push(format!(
            "The copper of {} doesn't count as ground, and carries no return current.",
            floating.join(", ")
        ));
    }
    caveats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CopperPart;

    fn is_near(value: f64, expected: f64, tolerance: f64) -> bool {
        (value - expected).abs() <= tolerance
    }

    /// The demo trace goes along the top at y = 0, over a gap in the first plane from 3 to 5 mm, through a via at
    /// (12, 2) mm with two ground vias, and on along the bottom.
    #[test]
    fn the_plan_of_the_demo_trace_is_what_is_drawn() {
        let board = Shared::new(PcbBoard::demo_4layer_single_ended());
        let plan = TracePlan::single_ended(board.clone(), "SIG1", &CrossSectionConfig::default()).unwrap();
        assert!(!plan.is_differential() && plan.port_ohms == 50.0);
        assert_eq!((plan.cross_sections().count(), plan.via_jumps().count()), (40, 1));

        let via = plan.via_jumps().next().unwrap();
        assert_eq!((via.center, via.entry_layer, via.exit_layer), ([12.0e-3, 2.0e-3], 0, 6));
        assert_eq!((via.barrels.as_slice(), via.via_pitch_m), (&[via.center][..], None));
        let planes = via.layers.iter().map(|l| (l.layer, l.is_plane, l.pad_diameter_m.is_some()));
        let planes: Vec<(usize, bool, bool)> = planes.collect();
        assert_eq!(planes, [(0, false, true), (2, true, false), (4, true, false), (6, false, true)]);
        assert!(via.layers.iter().filter(|l| l.is_plane).all(|l| is_near(l.ground_radius_m.unwrap(), 0.55e-3, 1e-5)));
        let ground: Vec<[f64; 2]> =
            board.drills.iter().filter(|d| d.net.as_deref() == Some("GND")).map(|d| d.center).collect();
        assert!(via.return_vias.len() == 2 && via.return_vias.iter().all(|at| ground.contains(at)), "{via:?}");

        for cut in plan.cross_sections() {
            let is_over_gap = (3.0e-3..5.0e-3).contains(&cut.distance_m);
            let is_before = cut.distance_m < via.distance_m;
            // The closest ground is the next plane, or the one after it over the gap
            let grounds = if !is_before { (Some(4), None) } else { (None, Some(if is_over_gap { 4 } else { 2 })) };
            assert_eq!((cut.ground_above, cut.ground_below), grounds, "{cut:?}");
            assert_eq!(cut.layer, if is_before { 0 } else { 6 });
            assert!(is_near(cut.trace_width_m, 0.34e-3, 1e-6), "{cut:?}");
            if cut.distance_m < 5.5e-3 {
                assert!(is_near(cut.pos[0], cut.distance_m, 1e-9) && cut.pos[1].abs() < 1e-9 && cut.cut_dir[1].abs() > 0.999);
            }
        }
        let [gap] = &plan.lumped[..] else { panic!("{:?}", plan.lumped) };
        assert_eq!((gap.kind, gap.layer, gap.trace_layer), (LumpedKind::PlaneGap, 2, 0));
        assert!(is_near(gap.range_m[0], 3.0e-3, 0.05e-3) && is_near(gap.range_m[1], 5.0e-3, 0.05e-3), "{gap:?}");
    }

    /// A cut goes through both traces of a pair, with its middle between them.
    #[test]
    fn the_cuts_of_a_pair_have_it_in_their_middle() {
        let board = Shared::new(PcbBoard::demo_4layer_differential());
        let plan = TracePlan::differential(board, "USB_DP", "USB_DN", &CrossSectionConfig::default()).unwrap();
        assert!(plan.is_differential());
        for cut in plan.cross_sections() {
            let middle = |part: CopperPart| {
                let [copper] = cut.copper.iter().filter(|c| c.part == part).collect::<Vec<_>>()[..] else {
                    panic!("{:?} of {cut:?}", part);
                };
                0.5 * (copper.across_m[0] + copper.across_m[1])
            };
            let (positive, negative) = (middle(CopperPart::Signal), middle(CopperPart::Partner));
            assert!(positive > 0.0 && is_near(positive, -negative, 5e-6), "{positive} {negative} {cut:?}");
        }
        let via = plan.via_jumps().next().unwrap();
        assert!(via.barrels.len() == 2 && via.return_vias.len() == 4 && is_near(via.via_pitch_m.unwrap(), 0.8e-3, 1e-6));
    }
}
