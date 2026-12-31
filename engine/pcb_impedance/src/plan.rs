//! [`TracePlan`]: a trace split into the places to solve. No field is solved for it, so it can be read and tested on its
//! own: which layers, positions and directions the cuts have, where the ground is, which ground vias count for a via, and
//! what else loads the trace.
//!
//! @design(trace_impedance)

use job_pool::{Shared, SharedData};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use pcb_features::{
    CutLayout, CutLine, FeatureError, IgnoredPart, LineFeature, PathCoverage, PlaneGap, SignalNets, SliceSignature, StubFeature,
    StructureId, StubKind, TraceFeatures, TracePath, TraceSetup, ViaFeature, WayFeature, reference::is_ground_name,
};
use pcb_import::{PcbBoard, geometry::hypot2};

use crate::{
    config::{CrossSectionConfig, ProfileConfig},
    cross_section::CrossSectionPlan,
    error::ImpedanceError,
    via_plan::{ViaJumpPlan, ViaPlanner},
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
    /// What it was made from.
    pub board: Shared<PcbBoard>,
    pub features: TraceFeatures,
    pub cuts: CrossSectionConfig,
}

/// Web Workers get each plan once.
impl SharedData for TracePlan {
    const NAME: &'static str = "trace plan";
}

/// A piece of a [`TracePlan`] that has a length along the trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TraceSegment {
    CrossSection(Box<CrossSectionPlan>),
    ViaJump(Box<ViaJumpPlan>),
}

/// Something that loads the trace, but is no stretch of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LumpedPlan {
    pub kind: LumpedKind,
    /// Which of [`TraceFeatures::plane_gaps`] it is, or of [`TraceFeatures::stubs`] if it is a pad or a branch.
    pub index: usize,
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

impl TraceSegment {
    /// Where it starts and ends, in distance from port 1 (metres).
    pub fn range_m(&self) -> [f64; 2] {
        match self {
            Self::CrossSection(cut) => cut.range_m,
            Self::ViaJump(via) => [via.distance_m, via.distance_m + via.length_m],
        }
    }
}

impl TracePlan {
    pub fn single_ended(
        board: impl Into<Shared<PcbBoard>>,
        net: &str,
        config: &ProfileConfig,
    ) -> Result<Self, ImpedanceError> {
        let board = board.into();
        let setup = TraceSetup::single_ended(&board, net, &config.trace)?;
        Self::new(board, &setup, &config.cuts)
    }

    /// Of the pair `(net_p, net_n)`.
    pub fn differential(
        board: impl Into<Shared<PcbBoard>>,
        net_p: &str,
        net_n: &str,
        config: &ProfileConfig,
    ) -> Result<Self, ImpedanceError> {
        let board = board.into();
        let setup = TraceSetup::differential(&board, net_p, net_n, &config.trace)?;
        Self::new(board, &setup, &config.cuts)
    }

    /// Finds the features of `setup`, and plans them.
    pub fn new(
        board: impl Into<Shared<PcbBoard>>,
        setup: &TraceSetup,
        cuts: &CrossSectionConfig,
    ) -> Result<Self, ImpedanceError> {
        let board = board.into();
        let features = TraceFeatures::find(&board, setup)?;
        Self::of_features(board, features, cuts)
    }

    /// `features` are those of a trace on `board`, as found or changed.
    pub fn of_features(
        board: impl Into<Shared<PcbBoard>>,
        features: TraceFeatures,
        cuts: &CrossSectionConfig,
    ) -> Result<Self, ImpedanceError> {
        scope::scope!("TracePlan::of_features");
        let board = board.into();
        let setup = &features.setup;
        let n_lines = features.lines().count();
        if setup.paths.is_empty() || features.stubs.iter().any(|s| s.line >= n_lines || s.path >= setup.paths.len()) {
            let why = "a pad or branch is on a trace that isn't there".to_owned();
            return Err(FeatureError::PathNotFound(why).into());
        }
        let mut planner = Planner::new(&board, &features, cuts);
        let mut caveats = Vec::new();
        for path in &setup.paths {
            caveats.extend(branch_caveats(path, setup.config.branches));
        }
        if let Some([from, to]) = setup.config.range_m {
            caveats.push(format!("Only {:.1} to {:.1} mm of the trace is profiled.", from * 1e3, to * 1e3));
        }
        // The two of a pair return each other's current, see `plane_gaps.rs`
        let (gaps, endless) = if setup.is_differential() {
            (&[][..], Vec::new())
        } else {
            (&features.plane_gaps[..], features.endless_gaps_m())
        };
        for gap in gaps {
            planner.cut_over(gap.range_m);
        }
        caveats.extend(endless.iter().map(|[from, to]| {
            format!(
                "The plane has a gap from {:.1} to {:.1} mm that goes on for more than 6 mm beside the trace. The \
                 way of the return current round it isn't counted, so the impedance there is higher than shown.",
                from * 1e3,
                to * 1e3
            )
        }));
        let segments = planner.segments(&mut caveats)?;
        caveats.extend(ignored_caveat(&features));
        let gaps = gaps.iter().enumerate().filter(|(i, _)| !features.ignores(StructureId::Gap(*i)));
        let gaps = gaps.map(|(i, gap)| LumpedPlan::of_gap(i, gap, &setup.paths[0]));
        let stubs = features.stubs.iter().enumerate().filter(|(i, _)| !features.ignores(StructureId::Stub(*i)));
        let lumped = gaps.chain(stubs.map(|(i, stub)| LumpedPlan::of_stub(i, stub, planner.lines[stub.line]))).collect();
        Ok(Self {
            net_names: setup.nets(),
            coverage: setup.paths.iter().map(|path| path.coverage.clone()).collect(),
            port_ohms: setup.port_ohms,
            total_length_m: features.total_length_m,
            segments,
            lumped,
            caveats,
            cuts: cuts.clone(),
            features,
            board,
        })
    }

    pub fn is_differential(&self) -> bool {
        self.net_names.len() == 2
    }

    /// Around the whole path, or both of a pair (metres).
    pub fn bounds_m(&self) -> Option<([f64; 2], [f64; 2])> {
        self.features.setup.paths.iter().filter_map(TracePath::bounds_m).reduce(|a, b| {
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
        SignalNets::of(&self.net_names)
    }
}

impl LumpedPlan {
    fn of_gap(index: usize, gap: &PlaneGap, path: &TracePath) -> Self {
        Self {
            kind: LumpedKind::PlaneGap,
            index,
            net: path.net.clone(),
            at: gap.at,
            layer: gap.layer,
            trace_layer: gap.trace_layer,
            range_m: gap.range_m,
            branch_length_m: 0.0,
        }
    }

    fn of_stub(index: usize, stub: &StubFeature, line: &LineFeature) -> Self {
        let (kind, branch_length_m) = match &stub.kind {
            StubKind::Pad(_) => (LumpedKind::Pad, 0.0),
            StubKind::Branch(branch) => (LumpedKind::Branch, branch.length_m()),
        };
        Self {
            kind,
            index,
            net: stub.net.clone(),
            at: stub.at,
            layer: stub.layer,
            trace_layer: stub.layer,
            range_m: [line.start_m + stub.along * line.length_m(); 2],
            branch_length_m,
        }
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

/// One place on the way, before it is measured.
#[derive(Clone, Debug)]
enum Stop<'a> {
    Cut {
        /// One of [`Planner::lines`].
        line: usize,
        /// Where on the line it is, from 0 to 1.
        along: f64,
        /// Length that the cut stands for if nothing changes (metres).
        length_m: f64,
    },
    Via(&'a ViaFeature),
}

/// The last cut, to find out where the next one starts to differ.
struct LastCut {
    line: usize,
    along: f64,
    signature: SliceSignature,
}

/// Finds the segments of a [`TracePlan`].
struct Planner<'a> {
    board: &'a PcbBoard,
    features: &'a TraceFeatures,
    cuts: &'a CrossSectionConfig,
    nets: Vec<String>,
    lines: Vec<&'a LineFeature>,
    stops: Vec<Stop<'a>>,
}

impl<'a> Planner<'a> {
    fn new(board: &'a PcbBoard, features: &'a TraceFeatures, cuts: &'a CrossSectionConfig) -> Self {
        let nets = features.setup.nets();
        let mut this = Self { board, features, cuts, nets, lines: Vec::new(), stops: Vec::new() };
        for feature in &features.way {
            match feature {
                WayFeature::Line(line) => this.add_cuts(line),
                WayFeature::Via(via) => this.stops.push(Stop::Via(via)),
            }
        }
        this
    }

    fn add_cuts(&mut self, line: &'a LineFeature) {
        // Next to a via, a cut would go through its pad and antipad. They are in the via's own model,
        // and the traces there are too short to be a line. The nearest cut outside stands for them.
        let [from, to] = line.clear_of_vias;
        let line_length_m = line.length_m();
        let step_m = self.cuts.sample_step_m.max(0.1e-3);
        let n_cuts = (((to - from) * line_length_m / step_m).ceil() as usize).max(1);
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
                line: self.lines.len(),
                along: from + (k as f64 + 0.5) * cut_length,
                length_m: length * line_length_m,
            });
        }
        self.lines.push(line);
    }

    /// Moves the closest cut to the middle of `range_m`, if it has none. It then stands for the gap there, as
    /// where the cross-section changes is searched for.
    fn cut_over(&mut self, range_m: [f64; 2]) {
        let middle_m = 0.5 * (range_m[0] + range_m[1]);
        let mut closest: Option<(f64, &mut f64, f64)> = None;
        for stop in &mut self.stops {
            let Stop::Cut { line, along, length_m } = stop else { continue };
            let line = self.lines[*line];
            let line_length_m = line.length_m();
            let at_m = line.start_m + *along * line_length_m;
            if (range_m[0]..range_m[1]).contains(&at_m) {
                return;
            }
            let apart_m = (at_m - middle_m).abs();
            if apart_m <= 0.5 * *length_m && closest.as_ref().is_none_or(|(least_m, ..)| apart_m < *least_m) {
                closest = Some((apart_m, along, (middle_m - line.start_m) / line_length_m));
            }
        }
        if let Some((_, along, middle)) = closest {
            *along = middle;
        }
    }

    fn layout(&self, line: &LineFeature, along: f64) -> Result<CutLayout, FeatureError> {
        let (center, direction) = line.cut_at(along);
        let cut = CutLine { center, direction, layer: line.span.layer, nets: SignalNets::of(&self.nets) };
        let distance_m = line.start_m + along * line.length_m();
        self.features.measure_cut(self.board, cut, distance_m, self.cuts.half_width_m)
    }

    /// Measures all stops. A cut that goes through no trace is left out, and the one next to it stands for its length.
    fn segments(&self, caveats: &mut Vec<String>) -> Result<Vec<TraceSegment>, ImpedanceError> {
        let vias = ViaPlanner { board: self.board, features: self.features, cuts: self.cuts };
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
            let (line_index, along, length_m) = match stop {
                Stop::Cut { line, along, length_m } => (*line, *along, *length_m),
                Stop::Via(via) => {
                    let before = out.iter().rev().find_map(|segment| match segment {
                        TraceSegment::CrossSection(cut) => Some(&**cut),
                        TraceSegment::ViaJump(_) => None,
                    });
                    let (via, new) = vias.plan(via, before);
                    for caveat in new {
                        if !caveats.contains(&caveat) {
                            caveats.push(caveat);
                        }
                    }
                    out.push(TraceSegment::ViaJump(Box::new(via)));
                    continue;
                }
            };
            let line = self.lines[line_index];
            let layout = match self.layout(line, along) {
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
            floating_seen.extend(layout.floating);

            // The cross-section often changes in one place, such as the edge of a gap in the plane
            let mut shift_m = 0.0;
            if let Some(last) = last_cut.take()
                && last.line == line_index
                && last.signature != layout.signature
            {
                let middle = 0.5 * (last.along + along);
                shift_m = (self.change_between(line, &last, along, &layout.signature) - middle) * line.length_m();
                lengthen(&mut out, shift_m);
            }
            let start_m = out.last().map_or(0.0, |segment| segment.range_m()[1]);
            let end_m = start_m + length_m + std::mem::take(&mut missed_length_m) - shift_m;
            let (pos, cut_dir) = line.cut_at(along);
            let norm = hypot2(cut_dir[0], cut_dir[1]);
            out.push(TraceSegment::CrossSection(Box::new(CrossSectionPlan {
                distance_m: line.start_m + along * line.length_m(),
                range_m: [start_m, end_m],
                pos,
                cut_dir: [cut_dir[0] / norm, cut_dir[1] / norm],
                layer: line.span.layer,
                trace_width_m: layout.trace_width_m,
                pair_gap_m: layout.pair_gap_m,
                half_width_m: layout.half_width_m,
                copper: layout.copper,
                ground_above: layout.ground_above,
                ground_below: layout.ground_below,
                borrowed_ground: layout.borrowed_ground,
                signature: layout.signature.clone(),
            })));
            last_cut = Some(LastCut { line: line_index, along, signature: layout.signature });
        }
        if let Some(why) = first_miss {
            let cuts = out.iter().filter(|segment| matches!(segment, TraceSegment::CrossSection(_))).count();
            if cuts == 0 {
                return Err(why.into());
            }
            caveats.push(missed_caveat(missed, cuts, &why.into()));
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
                vias.set_gaps_after(via, after);
            }
        }
        caveats.extend(ground_caveats(&references_seen, &floating_seen));
        Ok(out)
    }

    /// Where on `line` the cross-section changes from that of `last` to `signature`, the one at `along`. Half-way if it
    /// changes gradually.
    fn change_between(&self, line: &LineFeature, last: &LastCut, along: f64, signature: &SliceSignature) -> f64 {
        let [mut same, mut changed] = [last.along, along];
        for _ in 0..EDGE_HALVINGS {
            let half = 0.5 * (same + changed);
            match self.layout(line, half).map(|layout| layout.signature) {
                Ok(s) if s == last.signature => same = half,
                Ok(s) if s == *signature => changed = half,
                _ => return 0.5 * (last.along + along),
            }
        }
        0.5 * (same + changed)
    }
}

pub(crate) fn missed_caveat(missed: usize, solved: usize, why: &ImpedanceError) -> String {
    format!(
        "{missed} of {} cross-sections couldn't be solved, and count as the ones next to them. The first: {why}",
        missed + solved
    )
}

fn ignored_caveat(features: &TraceFeatures) -> Option<String> {
    let ignored = features.ignored.as_deref().filter(|ignored| !ignored.is_empty())?;
    let loads = ignored.iter().filter(|one| matches!(one.what, IgnoredPart::Load(_))).count();
    let what = match (loads, loads < ignored.len()) {
        (0, _) => "Copper beside the trace is".to_owned(),
        (_, false) => format!("{loads} pads, branches or gaps are"),
        (_, true) => format!("Copper beside the trace and {loads} pads, branches or gaps are"),
    };
    let percent = features.setup.config.tolerance * 100.0;
    Some(format!("{what} ignored, as that changes the impedance by less than {percent} %."))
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
    use pcb_features::CopperPart;

    fn is_near(value: f64, expected: f64, tolerance: f64) -> bool {
        (value - expected).abs() <= tolerance
    }

    /// The demo trace goes along the top at y = 0, over a gap in the first plane from 3 to 5 mm, through a via at
    /// (12, 2) mm with two ground vias, and on along the bottom.
    #[test]
    fn the_plan_of_the_demo_trace_is_what_is_drawn() {
        let board = Shared::new(PcbBoard::demo_4layer_single_ended());
        let plan = TracePlan::single_ended(board.clone(), "SIG1", &ProfileConfig::default()).unwrap();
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
        let plan = TracePlan::differential(board, "USB_DP", "USB_DN", &ProfileConfig::default()).unwrap();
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
