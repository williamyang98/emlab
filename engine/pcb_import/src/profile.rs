//! Full-path trace impedance profiling (2D cross-sections + 2.5D via-jump ABCD cascade + TDR).
//!
//! @design(trace_impedance)

use std::{collections::BTreeSet, ops::Range, sync::Arc};

use electrostatic_2d::{RunningSolve2d, Solve2d};
use pcb_stackup::{CopperContent, PcbStackup, StackupLayerKind};
use rf_math::{C0_SI, Complex64, TdrProfile, TdrSection, tdr_distance_m};
use via_25d::{Abcd, PulseResponse, SolvedSlice2d, Via25dConfig, Via25dResults, ViaNetworkModel};
use via_design::{
    Backdrill, GroundViaSpec, ReturnViaRing, RingAngles, TraceWidth, ViaConfig, ViaShape, ViaSpan, ViaTopology,
};

use crate::{
    background::Background,
    via_parts::{ViaPart, via_parts},
    board::{DrillHole, PcbBoard},
    error::PcbImportError,
    geometry::{CopperFeature, CutInterval, FeatureRole, hypot2, intersect_trace_cut},
    path::{PairPoint, PathCoverage, TracePath, TracePathItem, TraceSpan, ViaJump},
    reference::{ReferenceNets, is_ground_name},
    slicer::{
        CachedSliceImpedance, CrossSectionConfig, SignalNets, SliceCache, SliceResult, SliceSignature,
        build_cross_section_scene, cut_layout, prepare_impedance, solve_cross_section,
    },
    plane_gaps::{Detour, PathPoint, PlaneGap, PlaneGapResult, find_gaps},
    stubs::{Stub, StubKind, StubResult, StubSolver, StubStep, stub_steps},
    trace_setup::TraceSetup,
};

/// Summary of one via jump detected and solved along a traced path.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaJumpResult {
    /// Distance along the path where this via jump occurs (metres).
    pub distance_m: f64,
    /// Height between the two trace layers (metres).
    pub length_m: f64,
    /// Via centre `(x, y)` (or midpoint of differential pair) in board coordinates (metres).
    pub center: [f64; 2],
    pub entry_layer: usize,
    pub exit_layer: usize,
    pub drill_diameter_m: f64,
    pub pad_diameter_m: f64,
    pub antipad_radius_m: f64,
    pub return_via_count: usize,
    /// Centre of the via, or of the two of a pair, in board coordinates (metres).
    pub barrels: Vec<[f64; 2]>,
    /// Centres of the ground vias that the model takes into account (metres).
    pub return_vias: Vec<[f64; 2]>,
    /// The via's model stands for everything within this radius of its barrels (metres). There are no
    /// cross-sections there.
    pub zone_radius_m: f64,
    /// Core impedance (`Z0` or `Z_diff`) predicted by `via_25d` (ohms).
    pub core_z_ohms: f64,
    /// Impedance of the whole via (ohms), from the inductance and capacitance of all of [`Self::parts`]. A pulse
    /// sees less of it, the shorter the via is.
    pub z0_ohms: f64,
    /// Differential via pitch (metres), if differential.
    pub via_pitch_m: Option<f64>,
    /// Capacitance between the two sides of a pair on the entry and on the exit layer (farads): from each pad to
    /// the other pad and trace. The core doesn't have it. 0 if single-ended.
    pub pair_coupling_f: [f64; 2],
    /// What its model is a cascade of, from the entry to the exit.
    pub parts: Vec<ViaPart>,
}

/// Complete output of profiling a single-ended or differential trace (with any via jumps) on a
/// [`PcbBoard`].
#[derive(Clone, Debug)]
pub struct TraceProfileResults {
    pub net_names: Vec<String>,
    /// What the path of each of the nets covers, and what it leaves out.
    pub coverage: Vec<PathCoverage>,
    pub is_differential: bool,
    pub target_z0_ohms: f64,
    pub total_length_m: f64,
    /// Spatial 2D cross-section impedance samples along every trace span.
    pub samples: Vec<SliceResult>,
    /// Solved 2.5D via jumps along the path.
    pub via_jumps: Vec<ViaJumpResult>,
    /// The solved fields of each of the vias, in the order of [`ViaField`], and then that of an antipad if it has one.
    pub via_fields: Vec<Arc<[SolvedSlice2d]>>,
    /// The branches and pads that load the trace, along the path. Empty without
    /// [`CrossSectionConfig::branches`].
    pub stubs: Vec<StubResult>,
    /// Gaps in the planes under a single trace, which the return current goes round. The cuts over them don't have
    /// that detour, but [`Self::tdr`] and the S-parameters do.
    pub plane_gaps: Vec<PlaneGapResult>,
    /// Bandwidth of the TDR pulse (Hz), see [`CrossSectionConfig::f_max_hz`].
    pub f_max_hz: f64,
    /// Broadband frequency grid (Hz) for `s11` and `s21`.
    pub freqs_hz: Vec<f64>,
    pub s11: Vec<Complex64>,
    pub s21: Vec<Complex64>,
    /// Synthesized Gaussian-pulse TDR profile along the full cascaded path.
    pub tdr: TdrProfile,
    /// `(round_trip_time_ps, Z_ohms)` cropped to the active trace window.
    pub tdr_by_time_ps: Vec<[f64; 2]>,
    /// `(distance_mm, Z_ohms)` mapped along the path from Port 1.
    pub tdr_by_distance_mm: Vec<[f64; 2]>,
    /// Honest modelling caveats collected from the path/via solvers.
    pub caveats: Vec<String>,
}

/// One element in the full-board trace + via ABCD cascade.
enum PathElement {
    /// Some length (metres) of one of the samples.
    Cut { sample: usize, length_m: f64 },
    /// Some length of a sample over a gap in the plane.
    OverGap {
        length_m: f64,
        /// Inductance over a plane without the gap, and capacitance over the gap (henries and farads per metre).
        line: [f64; 2],
        detour: Detour,
        /// How much of the detour is in this length.
        share: f64,
    },
    /// Capacitance between the traces of a pair.
    Coupling { farads: f64 },
    Stub {
        stub: Stub,
        /// How much of its admittance the line sees.
        share: f64,
    },
    Via {
        network: Box<ViaNetworkModel>,
        length_m: f64,
        /// The trace enters at the end of `network`, which goes from the top down.
        is_upwards: bool,
    },
}

impl PathElement {
    fn abcd(&self, samples: &[SliceResult], freq_hz: f64) -> Abcd {
        match self {
            Self::Cut { sample, length_m } => {
                let s = &samples[*sample];
                Abcd::tline(s.primary_z_ohms(), s.vp_m_s, *length_m, freq_hz)
            }
            Self::OverGap { length_m, line: [l, c], detour, share } => {
                const STEP_M: f64 = 0.2e-3;
                let count = (length_m / STEP_M).ceil().max(1.0);
                let half = Abcd::tline((l / c).sqrt(), 1.0 / (l * c).sqrt(), 0.5 * length_m / count, freq_hz);
                let series = Abcd::series_z(detour.impedance(freq_hz) * (share / count));
                let step = half * series * half;
                (1..count as usize).fold(step, |all, _| all * step)
            }
            Self::Coupling { farads } => Abcd::shunt_c(*farads, freq_hz),
            Self::Stub { stub, share } => {
                Abcd::series_l(-stub.less_inductance_h, freq_hz) * Abcd::shunt_y(stub.admittance(freq_hz) * *share)
            }
            Self::Via { network, is_upwards, .. } => {
                let down = network.via_only_abcd(freq_hz);
                if *is_upwards { Abcd { a: down.d, d: down.a, ..down } } else { down }
            }
        }
    }

    /// `None` for what has no length along the path.
    fn tdr_section(&self, samples: &[SliceResult]) -> Option<TdrSection> {
        match self {
            Self::Cut { sample, length_m } => Some(TdrSection::new("trace", *length_m, samples[*sample].vp_m_s)),
            Self::OverGap { length_m, line: [l, c], detour, share } => {
                let l_all = l + detour.inductance_h * share / length_m;
                Some(TdrSection::new("trace", *length_m, 1.0 / (l_all * c).sqrt()))
            }
            Self::Stub { .. } | Self::Coupling { .. } => None,
            Self::Via { network, length_m, .. } => {
                Some(TdrSection::new("via", *length_m, C0_SI / network.core_er.sqrt()))
            }
        }
    }
}

/// The antipad of a via is its own discontinuity up to this radius (metres). A larger opening is one
/// in the plane, which the cuts have to see.
const MAX_VIA_ZONE_M: f64 = 1.0e-3;
/// Ground vias further from a via's barrel than this don't count as its return vias (metres).
pub(crate) const MAX_RETURN_VIA_DISTANCE_M: f64 = 2.5e-3;
/// More return vias than this hardly change the result.
const MAX_RETURN_VIAS_PER_BARREL: usize = 8;
/// Size of a return via that is assumed (metres).
const DEFAULT_RETURN_VIA_RADIUS_M: f64 = 0.15e-3;
/// Ground that starts further from a via than this isn't a plane that it goes through (metres).
const MAX_ANTIPAD_RADIUS_M: f64 = 2.0e-3;
/// A path that goes further across pads and pours than this isn't just a trace (metres).
const MAX_ACROSS_COPPER_M: f64 = 2.0e-3;
/// Branches shorter than this in total are the ends of traces inside pads (metres).
const MIN_BRANCH_M: f64 = 0.2e-3;
/// Closest that the via model lets the ground pour come (metres).
const MIN_POUR_GAP_M: f64 = 0.05e-3;
/// Pour further from the traces than this makes no difference, and has to fit on the board of the via model.
const MAX_POUR_GAP_M: f64 = 3.0e-3;
/// Halvings of a sample step to find where the cross-section changes: to 1/16 of the step.
const EDGE_HALVINGS: usize = 4;
/// Pads, branches and gaps that [`TraceAnalysis::poll`] solves at the same time.
const MAX_BESIDE_AT_ONCE: usize = 4;
/// Cuts that look like an earlier one, and so need no solve, in one [`TraceAnalysis::poll`].
const MAX_CACHED_CUTS_PER_POLL: usize = 8;

/// Impedance changes smaller than this, relative, belong to the same [`TraceSection`].
const SECTION_TOLERANCE: f64 = 0.02;

/// A stretch of the path with the same impedance, or one via.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceSection {
    /// Distance from port 1 to its start (metres).
    pub start_m: f64,
    pub length_m: f64,
    /// Lowest and highest impedance in it (ohms).
    pub z_min_ohms: f64,
    pub z_max_ohms: f64,
    pub part: SectionPart,
    /// The one of [`TraceProfileResults::plane_gaps`] that it is over. Its impedance is that of the gap.
    pub gap: Option<usize>,
}

/// What a [`TraceSection`] is made of.
#[derive(Clone, Debug, PartialEq)]
pub enum SectionPart {
    /// These of [`TraceProfileResults::samples`], all on one layer.
    Trace(Range<usize>),
    /// One of [`TraceProfileResults::via_jumps`].
    Via(usize),
}

impl TraceSection {
    /// Distance from port 1 to its end (metres).
    pub fn end_m(&self) -> f64 {
        self.start_m + self.length_m
    }

    /// The impedance in it that is furthest from `target`.
    pub fn worst_ohms(&self, target: f64) -> f64 {
        if (self.z_min_ohms - target).abs() > (self.z_max_ohms - target).abs() {
            self.z_min_ohms
        } else {
            self.z_max_ohms
        }
    }
}

impl TraceProfileResults {
    /// Where the stretch that each of the samples stands for starts and ends, in distance from port 1
    /// (metres).
    pub fn sample_ranges_m(&self) -> Vec<[f64; 2]> {
        let mut vias = self.via_jumps.iter().peekable();
        let mut start = 0.0;
        self.samples
            .iter()
            .map(|s| {
                while let Some(via) = vias.next_if(|via| via.distance_m <= s.distance_m) {
                    start += via.length_m;
                }
                let end = start + s.length_m;
                [std::mem::replace(&mut start, end), end]
            })
            .collect()
    }

    /// The gap in the plane that one of the samples is over.
    pub fn gap_at(&self, sample: usize) -> Option<usize> {
        let at_m = self.samples.get(sample)?.distance_m;
        self.plane_gaps.iter().position(|gap| (gap.range_m[0]..gap.range_m[1]).contains(&at_m))
    }

    /// The impedance of the trace where one of the samples is (ohms). Over a gap in the plane it is higher than
    /// that of the cross-section, see [`PlaneGapResult::z0_ohms`].
    pub fn impedance_at(&self, sample: usize) -> f64 {
        self.gap_at(sample).map_or_else(|| self.samples[sample].primary_z_ohms(), |gap| self.plane_gaps[gap].z0_ohms)
    }

    /// The path from port 1 to port 2 in as few parts as describe it.
    pub fn sections(&self) -> Vec<TraceSection> {
        let mut out: Vec<TraceSection> = Vec::new();
        let mut vias = self.via_jumps.iter().enumerate().peekable();
        for (i, (s, [start_m, _])) in self.samples.iter().zip(self.sample_ranges_m()).enumerate() {
            while let Some((v, via)) = vias.next_if(|(_, via)| via.distance_m <= s.distance_m) {
                out.push(TraceSection::of_via(v, via));
            }
            let (z, gap) = (self.impedance_at(i), self.gap_at(i));
            if let Some(last) = out.last_mut()
                && last.gap == gap
                && let SectionPart::Trace(samples) = &mut last.part
                && self.samples[samples.start].layer == s.layer
                && last.z_max_ohms.max(z) <= last.z_min_ohms.min(z) * (1.0 + SECTION_TOLERANCE)
            {
                samples.end = i + 1;
                last.length_m += s.length_m;
                last.z_min_ohms = last.z_min_ohms.min(z);
                last.z_max_ohms = last.z_max_ohms.max(z);
            } else {
                out.push(TraceSection {
                    start_m,
                    length_m: s.length_m,
                    z_min_ohms: z,
                    z_max_ohms: z,
                    part: SectionPart::Trace(i..i + 1),
                    gap,
                });
            }
        }
        out.extend(vias.map(|(v, via)| TraceSection::of_via(v, via)));
        out
    }

    /// The share of the trace's length, without its vias, that is within `tolerance` of the target.
    /// Both are fractions.
    pub fn share_within(&self, tolerance: f64) -> f64 {
        let target = self.target_z0_ohms;
        let is_within = |i: &usize| (self.impedance_at(*i) / target - 1.0).abs() <= tolerance;
        let within: f64 = (0..self.samples.len()).filter(is_within).map(|i| self.samples[i].length_m).sum();
        let total: f64 = self.samples.iter().map(|s| s.length_m).sum();
        within / total.max(f64::MIN_POSITIVE)
    }
}

impl TraceSection {
    fn of_via(index: usize, via: &ViaJumpResult) -> Self {
        Self {
            start_m: via.distance_m,
            length_m: via.length_m,
            z_min_ohms: via.z0_ohms,
            z_max_ohms: via.z0_ohms,
            part: SectionPart::Via(index),
            gap: None,
        }
    }
}

/// Profiles a single-ended net across all its trace spans and via jumps.
pub fn analyze_trace_single_ended(
    board: &PcbBoard,
    net: &str,
    config: &CrossSectionConfig,
) -> Result<TraceProfileResults, PcbImportError> {
    TraceAnalysis::single_ended(Arc::new(board.clone()), net, config)?.run()
}

/// Profiles a coupled differential pair `(net_p, net_n)` across its trace spans and via jumps.
pub fn analyze_trace_differential(
    board: &PcbBoard,
    net_p: &str,
    net_n: &str,
    config: &CrossSectionConfig,
) -> Result<TraceProfileResults, PcbImportError> {
    TraceAnalysis::differential(Arc::new(board.clone()), net_p, net_n, config)?.run()
}

/// Traces on one layer, or the two of a pair.
#[derive(Clone, Debug)]
struct Run {
    span: TraceSpan,
    partner: Option<TraceSpan>,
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

/// Where the 2.5D model of a via stands for the traces too.
#[derive(Clone, Copy, Debug)]
struct ViaZone {
    center: [f64; 2],
    radius_m: f64,
}

/// One thing to solve on the way from port 1 to port 2.
#[derive(Clone, Debug)]
enum Step {
    Cut {
        /// One of [`TraceAnalysis::runs`].
        run: usize,
        /// Where on the run it is, from 0 to 1.
        along: f64,
        /// Distance from port 1 to the start of the run (metres).
        run_start_m: f64,
        /// Length that the cut stands for if nothing changes (metres).
        length_m: f64,
    },
    Via(Box<ViaStep>),
    /// Comes after the cuts and vias.
    Stub {
        /// One of [`TraceAnalysis::paths`].
        path: usize,
        distance_m: f64,
        stub: Box<StubStep>,
    },
    /// A gap in a plane under the path.
    Gap(Box<PlaneGap>),
}

/// The last cut that was solved, to find out where the next one starts to differ.
struct LastCut {
    run: usize,
    along: f64,
    signature: Option<SliceSignature>,
}

/// A copper layer where a via goes through it or past it.
struct LayerAtVia {
    row: usize,
    /// The path leaves the via here.
    has_traces: bool,
    is_drilled: bool,
    /// How far the ground stays from the via's centre (metres). `None` without ground around it.
    ground_radius_m: Option<f64>,
}

/// A via, or the two of a pair, and the traces that lead to it.
#[derive(Clone, Debug)]
struct ViaStep {
    jump: ViaJump,
    partner: Option<ViaJump>,
    distance_m: f64,
    length_m: f64,
    entry_width_m: Option<f64>,
    exit_width_m: Option<f64>,
}

/// A cut or via on the path that [`TraceAnalysis`] solves, before it has a result.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedStop {
    /// Where the stretch that it stands for starts and ends, in distance from port 1 (metres). Where the
    /// cross-section changes, a cut's can still move by half its length.
    pub range_m: [f64; 2],
    pub part: PlannedPart,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PlannedPart {
    Cut {
        pos: [f64; 2],
        /// Stackup row of the trace.
        layer: usize,
    },
    /// As in [`ViaJumpResult`].
    Via { center: [f64; 2], barrels: Vec<[f64; 2]>, entry_layer: usize, exit_layer: usize, zone_radius_m: f64 },
}

/// Something beside the path that the TDR and the S-parameters wait for, see [`TraceAnalysis::beside`].
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedBeside {
    pub kind: BesideKind,
    pub at: [f64; 2],
    /// Stackup row.
    pub layer: usize,
    pub is_solved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BesideKind {
    /// A pad on the way.
    Pad,
    Branch,
    /// A gap in a plane under the trace.
    Gap,
}

struct SolvedGap {
    result: PlaneGapResult,
    detour: Detour,
    /// Inductance of the line over a plane without the gap (henries per metre).
    plain_h_per_m: f64,
}

/// The result of a [`Step::Stub`] or [`Step::Gap`], before it has its place in the profile.
enum Beside {
    Stub(Result<Stub, PcbImportError>),
    /// The cut there with the gap filled, the detour, and the ground vias that it takes.
    Gap(Result<(SliceResult, Detour, Vec<[f64; 2]>), PcbImportError>),
}

/// How far a [`Step::Stub`] or [`Step::Gap`] is.
enum BesideSolve {
    Waiting,
    Running(Background<Beside>),
    Solved(Beside),
    /// Its result has its place in the profile.
    Recorded,
}

impl BesideSolve {
    fn is_solved(&self) -> bool {
        matches!(self, Self::Solved(_) | Self::Recorded)
    }
}

/// The profile of a trace or pair while it is being solved. [`Self::run`] solves it all, and
/// [`Self::poll`] a little at a time, for a user interface.
pub struct TraceAnalysis {
    board: Arc<PcbBoard>,
    net_names: Vec<String>,
    coverage: Vec<PathCoverage>,
    config: CrossSectionConfig,
    references: ReferenceNets,
    /// Nets with a plane near the trace: those that count as ground, and those that float.
    references_seen: BTreeSet<String>,
    floating_seen: BTreeSet<String>,
    target_z0_ohms: f64,
    total_length_m: f64,
    runs: Vec<Run>,
    /// Distance from port 1 to the start of each run (metres).
    run_starts_m: Vec<f64>,
    paths: Vec<TracePath>,
    steps: Vec<Step>,
    /// What the first of them are, up to those that come after the cuts and vias.
    planned: Vec<PlannedStop>,
    /// Steps done.
    done: usize,
    /// What [`Self::poll`] solves in the background for the current step.
    via_solve: Option<RunningSolve2d<Via25dResults>>,
    /// The via, once it is solved, and what the traces and pads of a pair add to it.
    via_coupling: Option<(Via25dResults, Background<[f64; 2]>)>,
    cut_solve: Option<(SliceSignature, RunningSolve2d<CachedSliceImpedance>)>,
    /// For each step after [`Self::planned`]. They don't need each other's results, so several are solved at the
    /// same time.
    beside: Vec<BesideSolve>,
    cache: SliceCache,
    samples: Vec<SliceResult>,
    via_jumps: Vec<ViaJumpResult>,
    via_fields: Vec<Arc<[SolvedSlice2d]>>,
    elements: Vec<PathElement>,
    stubs: Vec<(StubResult, Stub)>,
    gaps: Vec<SolvedGap>,
    last_cut: Option<LastCut>,
    /// Cuts that couldn't be solved, and why the first couldn't.
    missed: usize,
    first_miss: Option<PcbImportError>,
    /// Length of missed cuts that the next one has to stand for (metres).
    missed_length_m: f64,
    caveats: Vec<String>,
}

impl TraceAnalysis {
    /// Finds the path of `net`, without solving anything yet.
    pub fn single_ended(
        board: Arc<PcbBoard>,
        net: &str,
        config: &CrossSectionConfig,
    ) -> Result<Self, PcbImportError> {
        let setup = TraceSetup::single_ended(&board, net, config)?;
        Self::new(board, &setup)
    }

    /// Finds the path of the pair `(net_p, net_n)`, without solving anything yet.
    pub fn differential(
        board: Arc<PcbBoard>,
        net_p: &str,
        net_n: &str,
        config: &CrossSectionConfig,
    ) -> Result<Self, PcbImportError> {
        let setup = TraceSetup::differential(&board, net_p, net_n, config)?;
        Self::new(board, &setup)
    }

    /// The profile of `setup`, without solving anything yet.
    pub fn new(board: Arc<PcbBoard>, setup: &TraceSetup) -> Result<Self, PcbImportError> {
        let mut this = Self {
            references: ReferenceNets::checked(&board, &setup.config)?,
            references_seen: BTreeSet::new(),
            floating_seen: BTreeSet::new(),
            board,
            net_names: setup.nets(),
            coverage: Vec::new(),
            target_z0_ohms: setup.port_ohms,
            config: setup.config.clone(),
            total_length_m: 0.0,
            runs: Vec::new(),
            run_starts_m: Vec::new(),
            paths: setup.paths.clone(),
            steps: Vec::new(),
            planned: Vec::new(),
            done: 0,
            via_solve: None,
            via_coupling: None,
            cut_solve: None,
            beside: Vec::new(),
            cache: SliceCache::new(),
            samples: Vec::new(),
            via_jumps: Vec::new(),
            via_fields: Vec::new(),
            elements: Vec::new(),
            stubs: Vec::new(),
            gaps: Vec::new(),
            last_cut: None,
            missed: 0,
            first_miss: None,
            missed_length_m: 0.0,
            caveats: Vec::new(),
        };
        for path in &setup.paths {
            this.note_branches(path);
        }
        if let Some([from, to]) = setup.config.range_m {
            this.caveats.push(format!("Only {:.1} to {:.1} mm of the trace is profiled.", from * 1e3, to * 1e3));
        }
        for (i, item, partner) in setup.items() {
            match (item, partner) {
                (TracePathItem::Span(span), Some(TracePathItem::Span(partner))) => {
                    this.add_cuts(&setup.paths[0], i, span, Some(partner));
                }
                (TracePathItem::Span(span), _) => this.add_cuts(&setup.paths[0], i, span, None),
                (TracePathItem::ViaJump(jump), Some(TracePathItem::ViaJump(partner))) => {
                    this.add_via(&setup.paths[0], i, jump, Some(partner));
                }
                (TracePathItem::ViaJump(jump), _) => this.add_via(&setup.paths[0], i, jump, None),
            }
        }
        this.add_gaps();
        this.planned = this.plan();
        if setup.config.branches {
            this.add_stubs();
        }
        this.beside = this.steps[this.planned.len()..].iter().map(|_| BesideSolve::Waiting).collect();
        Ok(this)
    }

    fn plan(&self) -> Vec<PlannedStop> {
        let mut start_m = 0.0;
        let mut stop = |length_m: f64, part: PlannedPart| {
            let end_m = start_m + length_m;
            Some(PlannedStop { range_m: [std::mem::replace(&mut start_m, end_m), end_m], part })
        };
        let planned = self.steps.iter().map_while(|step| match step {
            Step::Cut { run, along, length_m, .. } => {
                let run = &self.runs[*run];
                stop(*length_m, PlannedPart::Cut { pos: run.cut_at(*along).0, layer: run.span.layer })
            }
            Step::Via(via) => stop(
                via.length_m,
                PlannedPart::Via {
                    center: via.center(),
                    barrels: via.barrels(),
                    entry_layer: via.jump.entry_layer,
                    exit_layer: via.jump.exit_layer,
                    zone_radius_m: self.via_zone(&via.jump).radius_m,
                },
            ),
            Step::Stub { .. } | Step::Gap(_) => None,
        });
        planned.collect()
    }

    /// The cuts and vias that have no result yet, in the order of the path, which is that of solving them.
    pub fn waiting(&self) -> &[PlannedStop] {
        &self.planned[self.done.min(self.planned.len())..]
    }

    /// The pads, branches and gaps, in the order of solving them. They come last, or for pads at the same time as
    /// the cuts and vias.
    pub fn beside(&self) -> Vec<PlannedBeside> {
        let steps = self.steps[self.planned.len()..].iter().zip(&self.beside);
        let beside = steps.filter_map(|(step, solve)| {
            let (kind, at, layer) = match step {
                Step::Stub { stub, .. } => {
                    let is_pad = matches!(stub.kind, StubKind::Pad(_));
                    (if is_pad { BesideKind::Pad } else { BesideKind::Branch }, stub.at, stub.layer)
                }
                Step::Gap(gap) => (BesideKind::Gap, gap.at, gap.layer),
                Step::Cut { .. } | Step::Via(_) => return None,
            };
            Some(PlannedBeside { kind, at, layer, is_solved: solve.is_solved() })
        });
        beside.collect()
    }

    /// The results so far. The cuts and vias are those from port 1 up to [`Self::waiting`]. A cut over a gap in the
    /// plane has the impedance without the detour until the gap is solved. The TDR and the S-parameters need the
    /// whole path, so they are empty, and so are the caveats and stubs.
    pub fn partial(&self) -> TraceProfileResults {
        let mut plane_gaps: Vec<PlaneGapResult> = self.gaps.iter().map(|gap| gap.result.clone()).collect();
        plane_gaps.sort_by(|a, b| a.range_m[0].total_cmp(&b.range_m[0]));
        TraceProfileResults {
            net_names: self.net_names.clone(),
            coverage: self.coverage.clone(),
            is_differential: self.net_names.len() == 2,
            target_z0_ohms: self.target_z0_ohms,
            total_length_m: self.total_length_m,
            samples: self.samples.clone(),
            via_jumps: self.via_jumps.clone(),
            via_fields: self.via_fields.clone(),
            stubs: Vec::new(),
            plane_gaps,
            f_max_hz: self.config.f_max_hz,
            freqs_hz: Vec::new(),
            s11: Vec::new(),
            s21: Vec::new(),
            tdr: TdrProfile::default(),
            tdr_by_time_ps: Vec::new(),
            tdr_by_distance_mm: Vec::new(),
            caveats: Vec::new(),
        }
    }

    /// The gaps in the planes under each run, and where they are too large to be solved.
    pub(crate) fn plane_gaps(&self) -> (Vec<PlaneGap>, Vec<[f64; 2]>) {
        const STEP_M: f64 = 0.05e-3;
        let mut found = (Vec::new(), Vec::new());
        for (run, &start_m) in self.runs.iter().zip(&self.run_starts_m) {
            let length_m = run.length_m();
            let steps = (length_m / STEP_M).ceil().max(1.0) as usize;
            let point = |i: usize| -> PathPoint {
                let along = i as f64 / steps as f64;
                let (at, across) = run.cut_at(along);
                (start_m + along * length_m, at, across, run.span.sample_at(along * run.span.length_m).2)
            };
            let points: Vec<PathPoint> = (0..=steps).map(point).collect();
            let (gaps, endless) = find_gaps(&self.board, &self.references, &self.paths, run.span.layer, &points);
            found.0.extend(gaps);
            found.1.extend(endless);
        }
        found
    }

    fn add_gaps(&mut self) {
        // The two of a pair return each other's current, see `plane_gaps.rs`
        if self.paths.len() != 1 {
            return;
        }
        let (gaps, endless) = self.plane_gaps();
        for gap in &gaps {
            self.cut_over(gap.range_m);
        }
        self.steps.extend(gaps.into_iter().map(|gap| Step::Gap(Box::new(gap))));
        self.caveats.extend(endless.iter().map(|[from, to]| {
            format!(
                "The plane has a gap from {:.1} to {:.1} mm that goes on for more than 6 mm beside the trace. The \
                 way of the return current round it isn't counted, so the impedance there is higher than shown.",
                from * 1e3,
                to * 1e3
            )
        }));
    }

    /// Moves the closest cut to the middle of `range_m`, if it has none. It then stands for the gap there, as
    /// where the cross-section changes is searched for.
    fn cut_over(&mut self, range_m: [f64; 2]) {
        let middle_m = 0.5 * (range_m[0] + range_m[1]);
        let mut closest: Option<(f64, &mut f64, f64)> = None;
        for step in &mut self.steps {
            let Step::Cut { run, along, run_start_m, length_m } = step else { continue };
            let run_length_m = self.runs[*run].length_m();
            let at_m = *run_start_m + *along * run_length_m;
            if (range_m[0]..range_m[1]).contains(&at_m) {
                return;
            }
            let apart_m = (at_m - middle_m).abs();
            if apart_m <= 0.5 * *length_m && closest.as_ref().is_none_or(|(least_m, ..)| apart_m < *least_m) {
                closest = Some((apart_m, along, (middle_m - *run_start_m) / run_length_m));
            }
        }
        if let Some((_, along, middle)) = closest {
            *along = middle;
        }
    }

    fn add_stubs(&mut self) {
        for (path, trace) in self.paths.iter().enumerate() {
            for stub in stub_steps(trace) {
                let distance_m = self.run_starts_m[stub.span] + stub.along * self.runs[stub.span].length_m();
                self.steps.push(Step::Stub { path, distance_m, stub: Box::new(stub) });
            }
        }
    }

    fn note_branches(&mut self, path: &TracePath) {
        self.coverage.push(path.coverage.clone());
        let PathCoverage { ends, other_pins, unconnected_pins, branch_length_m, across_copper_m } = &path.coverage;
        let way = match ends {
            [Some(start), Some(end)] => format!("from {start} to {end}"),
            _ => "between two of its ends".into(),
        };
        if *branch_length_m > MIN_BRANCH_M {
            let beside: Vec<&str> = other_pins
                .iter()
                .filter(|pin| !unconnected_pins.contains(pin))
                .map(String::as_str)
                .collect();
            let to = if beside.is_empty() { String::new() } else { format!(" to {}", beside.join(", ")) };
            let (net, length_mm) = (&path.net, branch_length_m * 1e3);
            self.caveats.push(if self.config.branches {
                format!(
                    "'{net}' is profiled {way}. Its {length_mm:.1} mm of branches{to} count as open, without \
                     the parts at their ends."
                )
            } else {
                format!("'{net}' is profiled {way}, without {length_mm:.1} mm of branches{to}.")
            });
        }
        if *across_copper_m > MAX_ACROSS_COPPER_M {
            self.caveats.push(format!(
                "'{}' goes {:.1} mm across pads and pours, which are profiled as if they were a trace.",
                path.net,
                across_copper_m * 1e3
            ));
        }
        if !unconnected_pins.is_empty() {
            self.caveats.push(format!(
                "'{}' is profiled {way}, but no copper was found from there to {}.",
                path.net,
                unconnected_pins.join(", ")
            ));
        }
    }

    /// Cuts along `span`, item `index` of `path`, across it or across the pair that it forms with
    /// `partner`.
    fn add_cuts(
        &mut self,
        path: &TracePath,
        index: usize,
        span: &TraceSpan,
        partner: Option<&TraceSpan>,
    ) {
        let zone = |i: Option<usize>| match path.items.get(i?)? {
            TracePathItem::ViaJump(jump) => Some(self.via_zone(jump)),
            TracePathItem::Span(_) => None,
        };
        let run = Run { span: span.clone(), partner: partner.cloned() };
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
            self.steps.push(Step::Cut {
                run: self.runs.len(),
                along: from + (k as f64 + 0.5) * cut_length,
                run_start_m: self.total_length_m,
                length_m: length * run_length_m,
            });
        }
        self.runs.push(run);
        self.run_starts_m.push(self.total_length_m);
        self.total_length_m += run_length_m;
    }

    fn via_zone(&self, jump: &ViaJump) -> ViaZone {
        let antipads = self.antipad_radii(jump);
        let radius_m = antipads.into_iter().chain(self.pour_radius(jump)).fold(0.0, f64::max);
        ViaZone { center: jump.center, radius_m: radius_m.min(MAX_VIA_ZONE_M) }
    }

    /// The ground around `jump` on each copper layer.
    fn ground_around(&self, jump: &ViaJump) -> Vec<LayerAtVia> {
        let nets: Vec<&str> = self.net_names.iter().map(String::as_str).collect();
        let layers = self.board.stackup.layers.iter().enumerate();
        layers
            .filter(|(_, layer)| layer.is_copper())
            .map(|(row, _)| LayerAtVia {
                row,
                has_traces: row == jump.entry_layer || row == jump.exit_layer,
                is_drilled: (jump.drill.start_layer..=jump.drill.end_layer).contains(&row),
                ground_radius_m: self
                    .board
                    .measure_ground_radius_m(jump.center, row, &nets, &self.references)
                    .filter(|&radius_m| radius_m <= MAX_ANTIPAD_RADIUS_M),
            })
            .collect()
    }

    /// How far the ground beside the traces of a via stays from its centre (metres). `None` without
    /// ground there. The via model has one clearance for all layers, so this is their mean.
    fn pour_radius(&self, jump: &ViaJump) -> Option<f64> {
        let layers = self.ground_around(jump).into_iter().filter(|l| l.has_traces);
        let radii: Vec<f64> = layers.filter_map(|l| l.ground_radius_m).collect();
        (!radii.is_empty()).then(|| radii.iter().sum::<f64>() / radii.len() as f64)
    }

    /// The antipad radii of a via on the planes it is drilled through, from the top down (metres).
    /// Without planes, it is the clearance of the pour, or a guess.
    fn antipad_radii(&self, jump: &ViaJump) -> Vec<f64> {
        let layers = self.ground_around(jump).into_iter().filter(|l| l.is_drilled && !l.has_traces);
        let radii: Vec<f64> = layers.filter_map(|l| l.ground_radius_m).collect();
        if radii.is_empty() {
            let guess = || {
                let barrel_r = 0.5 * jump.drill.drill_diameter_m;
                (0.5 * pad_diameter(&self.board, jump) + 0.20e-3).max(barrel_r + 0.25e-3)
            };
            return vec![self.pour_radius(jump).unwrap_or_else(guess)];
        }
        radii
    }

    /// The stackup as it is around `jump`. A layer that is ground there is a plane to the via, whatever
    /// traces it has elsewhere. With `is_ground_far_off`, so is one with ground anywhere on the board.
    fn stackup_at(&self, jump: &ViaJump, is_ground_far_off: bool) -> PcbStackup {
        let has_ground = |row: usize| {
            self.board.layer_by_row(row).is_some_and(|layer| {
                let mut pours = layer.features.iter().filter(|f| f.role == FeatureRole::Pour);
                pours.any(|f| self.references.holds_copper(f.net.as_deref(), f.role))
            })
        };
        let mut stackup = self.board.stackup.clone();
        for layer in self.ground_around(jump) {
            let is_ground = layer.ground_radius_m.is_some() || (is_ground_far_off && has_ground(layer.row));
            if let StackupLayerKind::Copper { content, .. } = &mut stackup.layers[layer.row].kind {
                *content = match (layer.has_traces, is_ground) {
                    (true, true) => CopperContent::SIGNAL_AND_GROUND,
                    (false, true) => CopperContent::GROUND,
                    (_, false) => CopperContent::SIGNAL,
                };
            }
        }
        stackup
    }

    /// Clearance from the outer edges of the traces to the ground pour beside them in the last cut
    /// before the via (metres), on the closer side. `None` without pour.
    fn trace_pour_gap(&self) -> Option<f64> {
        let cut = self.samples.last()?;
        let layer = self.board.layer_by_row(cut.layer)?;
        let reach = self.config.half_width_m;
        let nets: Vec<&str> = self.net_names.iter().map(String::as_str).collect();
        let intervals =
            intersect_trace_cut(&layer.features, cut.pos, cut.cut_dir, reach, &nets);
        // The traces of the cut, from the outer edge of one to that of the other
        let half = 0.5 * cut.pair_gap_m.map_or(cut.trace_width_m, |gap| gap + 2.0 * cut.trace_width_m);
        let is_signal = |iv: &CutInterval| {
            iv.net.as_ref().is_some_and(|net| self.net_names.contains(net))
        };
        let gaps = intervals
            .iter()
            .filter(|iv| !is_signal(iv) && self.references.holds_copper(iv.net.as_deref(), iv.role))
            .map(|iv| iv.u0.max(-iv.u1) - half);
        gaps.filter(|&gap| gap > 0.0).min_by(f64::total_cmp)
    }

    /// The via that is item `index` of `path`.
    fn add_via(
        &mut self,
        path: &TracePath,
        index: usize,
        jump: &ViaJump,
        partner: Option<&ViaJump>,
    ) {
        let span = |i: Option<usize>| match path.items.get(i?)? {
            TracePathItem::Span(span) => Some(span),
            TracePathItem::ViaJump(_) => None,
        };
        let z_spans = self.board.stackup.z_spans_from_bottom();
        let z_mid = |row: usize| 0.5 * (z_spans[row].0 + z_spans[row].1);
        let length_m = (z_mid(jump.entry_layer) - z_mid(jump.exit_layer)).abs().max(0.1e-3);
        self.steps.push(Step::Via(Box::new(ViaStep {
            jump: jump.clone(),
            partner: partner.cloned(),
            distance_m: self.total_length_m,
            length_m,
            entry_width_m: span(index.checked_sub(1)).and_then(|s| s.widths_m.last().copied()),
            exit_width_m: span(Some(index + 1)).and_then(|s| s.widths_m.first().copied()),
        })));
        self.total_length_m += length_m;
    }

    /// The part that is done, from 0 to 1.
    pub fn progress(&self) -> f32 {
        // Those beside the path can be solved long before it is their turn
        let ahead = self.beside.iter().filter(|solve| matches!(solve, BesideSolve::Solved(_))).count();
        (self.done + ahead) as f32 / self.steps.len().max(1) as f32
    }

    /// Solves everything that is left.
    pub fn run(mut self) -> Result<TraceProfileResults, PcbImportError> {
        while let Some(step) = self.steps.get(self.done).cloned() {
            match step {
                Step::Cut { run, along, run_start_m, length_m } => {
                    self.solve_cut(run, along, run_start_m, length_m);
                }
                Step::Via(via) => {
                    let solve = self.via_config(&via).prepare().map_err(PcbImportError::Via25d)?;
                    let results = solve.run().map_err(PcbImportError::Via25d)?;
                    self.record_via(&via, results, self.prepare_coupling(&via)());
                }
                Step::Stub { .. } | Step::Gap(_) => {
                    let solved = self.prepare_beside(&step)();
                    self.record_beside(&step, solved);
                }
            }
        }
        self.finish()
    }

    /// Starts to solve the next place in the background, or takes its result if it is there. That takes a few
    /// milliseconds. Only the browser has no thread for stubs and gaps, and solves each of them at once. Returns
    /// whether everything is done, for [`Self::finish`]. `on_progress` is called when it is worth polling again.
    ///
    /// Cuts and vias are solved one after the other. Pads need nothing from them, so they are solved at the same
    /// time. Branches and gaps use the cuts of the whole path, so they come after it, several at once. A gap changes
    /// the impedance of the cuts over it, which is that without the detour until then.
    pub fn poll(
        &mut self,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) -> Result<bool, PcbImportError> {
        if self.done < self.planned.len() {
            self.poll_beside(&on_progress);
        }
        let mut n_cuts = 0;
        while let Some(step) = self.steps.get(self.done).cloned() {
            match step {
                Step::Cut { run, along, run_start_m, length_m } => {
                    n_cuts += 1;
                    let mut is_new = false;
                    if let Some((signature, running)) = &mut self.cut_solve {
                        let Some(solved) = running.poll() else {
                            return Ok(false);
                        };
                        // If it failed, `solve_cut` finds out why
                        if let Ok(solved) = solved {
                            self.cache.insert(signature.clone(), solved);
                        }
                        self.cut_solve = None;
                        is_new = true;
                    } else if let Some((signature, solve)) = self.prepare_cut(run, along) {
                        self.cut_solve = Some((signature, solve.start(on_progress)));
                        return Ok(false);
                    }
                    self.solve_cut(run, along, run_start_m, length_m);
                    if is_new || n_cuts >= MAX_CACHED_CUTS_PER_POLL {
                        on_progress();
                        return Ok(self.done == self.steps.len());
                    }
                }
                Step::Via(via) => {
                    if let Some((_, running)) = &mut self.via_coupling {
                        let Some(pair_coupling_f) = running.poll() else {
                            return Ok(false);
                        };
                        if let Some((results, _)) = self.via_coupling.take() {
                            self.record_via(&via, results, pair_coupling_f);
                        }
                        on_progress();
                        return Ok(self.done == self.steps.len());
                    } else if let Some(running) = &mut self.via_solve {
                        let Some(results) = running.poll() else {
                            return Ok(false);
                        };
                        self.via_solve = None;
                        let results = results.map_err(PcbImportError::Via25d)?;
                        let coupling = Background::start(self.prepare_coupling(&via), on_progress.clone());
                        self.via_coupling = Some((results, coupling));
                        on_progress();
                        return Ok(false);
                    } else {
                        let solve = self.via_config(&via).prepare().map_err(PcbImportError::Via25d)?;
                        self.via_solve = Some(solve.start(on_progress));
                        return Ok(false);
                    }
                }
                Step::Stub { .. } | Step::Gap(_) => {
                    self.poll_beside(&on_progress);
                    let solve = &mut self.beside[self.done - self.planned.len()];
                    match std::mem::replace(solve, BesideSolve::Recorded) {
                        BesideSolve::Solved(solved) => self.record_beside(&step, solved),
                        other => {
                            *solve = other;
                            return Ok(false);
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// Takes what is solved beside the path, and starts more of it.
    fn poll_beside(&mut self, on_progress: &(impl Fn() + Clone + Send + 'static)) {
        // The rest is for the cuts, the vias and the page
        let max_running = if cfg!(target_arch = "wasm32") {
            1
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, MAX_BESIDE_AT_ONCE)
        };
        let first = self.planned.len();
        let is_path_solved = self.done >= first;
        for solve in &mut self.beside {
            if let BesideSolve::Running(running) = solve
                && let Some(solved) = running.poll()
            {
                *solve = BesideSolve::Solved(solved);
            }
        }
        let mut n_running = self.beside.iter().filter(|solve| matches!(solve, BesideSolve::Running(_))).count();
        for i in 0..self.beside.len() {
            if n_running >= max_running {
                return;
            }
            let step = &self.steps[first + i];
            // Pads don't use the cache. The others get that of the whole path, so that their results don't depend on
            // when they start. In the browser it would hold up the path
            let is_pad = matches!(step, Step::Stub { stub, .. } if matches!(stub.kind, StubKind::Pad(_)));
            let can_start = is_path_solved || (is_pad && !cfg!(target_arch = "wasm32"));
            if can_start && matches!(self.beside[i], BesideSolve::Waiting) {
                self.beside[i] =
                    BesideSolve::Running(Background::start(self.prepare_beside(step), on_progress.clone()));
                n_running += 1;
            }
        }
    }

    /// A [`Step::Cut`] to solve in the background. `None` if it looks like an earlier one, or if
    /// [`Self::solve_cut`] will find that there is nothing to solve.
    fn prepare_cut(&self, run: usize, along: f64) -> Option<(SliceSignature, Solve2d<CachedSliceImpedance>)> {
        let run = &self.runs[run];
        let (center, cut_dir) = run.cut_at(along);
        let nets = signal_nets(&self.net_names)?;
        let (scene, mesher, layout) =
            build_cross_section_scene(&self.board, center, cut_dir, run.span.layer, nets, &self.config).ok()?;
        if self.cache.contains_key(&layout.signature) {
            return None;
        }
        let solve = prepare_impedance(&scene, &mesher, &layout).ok()?;
        Some((layout.signature, solve))
    }

    /// Solves a [`Step::Cut`].
    fn solve_cut(&mut self, run_index: usize, along: f64, run_start_m: f64, length_m: f64) {
        self.done += 1;
        let run = &self.runs[run_index];
        let layer = run.span.layer;
        let Some(nets) = signal_nets(&self.net_names) else { return };
        let layout_at = |along: f64| {
            let (center, cut_dir) = run.cut_at(along);
            cut_layout(&self.board, center, cut_dir, layer, nets, &self.config)
        };
        let (center, cut_dir) = run.cut_at(along);
        let run_length_m = run.length_m();
        let solved = solve_cross_section(
            &self.board,
            run_start_m + along * run_length_m,
            center,
            cut_dir,
            layer,
            nets,
            &self.config,
            Some(&mut self.cache),
        );
        let mut slice = match solved {
            Ok(slice) => slice,
            Err(e) => {
                self.missed += 1;
                self.first_miss.get_or_insert(e);
                match self.elements.last() {
                    Some(PathElement::Cut { sample, .. }) => self.samples[*sample].length_m += length_m,
                    _ => self.missed_length_m += length_m,
                }
                return;
            }
        };
        slice.length_m = length_m + std::mem::take(&mut self.missed_length_m);

        // The cross-section often changes in one place, such as the edge of a gap in the plane
        let layout = layout_at(along);
        if let Some(layout) = &layout {
            self.references_seen.extend(layout.references_seen.iter().cloned());
            self.floating_seen.extend(layout.floating.iter().map(|(net, _)| net.clone()));
        }
        let signature = layout.map(|layout| layout.signature);
        if let Some(last) = self.last_cut.take()
            && last.run == run_index
            && last.signature != signature
            && let Some(before) = self.samples.last_mut()
        {
            let middle = 0.5 * (last.along + along);
            let [mut same, mut changed] = [last.along, along];
            for _ in 0..EDGE_HALVINGS {
                let half = 0.5 * (same + changed);
                match layout_at(half).map(|layout| layout.signature) {
                    s if s == last.signature => same = half,
                    s if s == signature => changed = half,
                    // It changes gradually
                    _ => {
                        [same, changed] = [middle; 2];
                        break;
                    }
                }
            }
            let shift_m = (0.5 * (same + changed) - middle) * run_length_m;
            before.length_m += shift_m;
            slice.length_m -= shift_m;
        }
        self.last_cut = Some(LastCut { run: run_index, along, signature });
        // Its length can still change
        self.elements.push(PathElement::Cut { sample: self.samples.len(), length_m: 0.0 });
        self.samples.push(slice);
    }

    /// The solve of a [`Step::Stub`] or [`Step::Gap`], for any thread.
    fn prepare_beside(&self, step: &Step) -> impl FnOnce() -> Beside + Send + 'static + use<> {
        let (board, config, step) = (self.board.clone(), self.config.clone(), step.clone());
        let (paths, references, mut cache) = (self.paths.clone(), self.references.clone(), self.cache.clone());
        move || {
            match &step {
                Step::Stub { path, stub, .. } => {
                    let solver = StubSolver {
                        board: &board,
                        path: &paths[*path],
                        paths: &paths,
                        config: &config,
                        references: &references,
                    };
                    Beside::Stub(solver.solve(stub, &mut cache))
                }
                Step::Gap(gap) => {
                    // The same cut with the gap filled
                    const FILL_M: f64 = 20.0e-3;
                    let mut filled = (*board).clone();
                    for layer in filled.layers.iter_mut().filter(|layer| layer.stackup_row == gap.layer) {
                        let [min, max] = [-FILL_M, FILL_M].map(|d| gap.at.map(|v| v + d));
                        let fill = CopperFeature::rect_pour(min, max, "");
                        layer.features = vec![CopperFeature { net: None, ..fill }];
                    }
                    let nets = SignalNets::Single(&paths[0].net);
                    let middle_m = 0.5 * (gap.range_m[0] + gap.range_m[1]);
                    let plain = solve_cross_section(
                        &filled,
                        middle_m,
                        gap.at,
                        gap.across,
                        gap.trace_layer,
                        nets,
                        &config,
                        Some(&mut cache),
                    );
                    Beside::Gap(plain.map(|plain| {
                        let (detour, ground_vias) = gap.solve(&board, &references, &paths[0]);
                        (plain, detour, ground_vias)
                    }))
                }
                Step::Cut { .. } | Step::Via(_) => unreachable!("cuts and vias are on the path"),
            }
        }
    }

    /// Takes the result of [`Self::prepare_beside`].
    fn record_beside(&mut self, step: &Step, solved: Beside) {
        self.done += 1;
        match (step, solved) {
            // Such as the end of a trace inside a pad
            (Step::Stub { .. }, Beside::Stub(Ok(stub))) if stub.capacitance_f() <= 0.0 => {}
            (Step::Stub { distance_m, stub: step, .. }, Beside::Stub(Ok(stub))) => {
                let result = StubResult {
                    net: step.net.clone(),
                    at: step.at,
                    layer: step.layer,
                    distance_m: *distance_m,
                    length_m: stub.length_m(),
                    capacitance_f: stub.capacitance_f(),
                };
                self.stubs.push((result, stub));
            }
            (Step::Stub { distance_m, stub, .. }, Beside::Stub(Err(why))) => self.caveats.push(format!(
                "What hangs off '{}' at {:.1} mm couldn't be solved, and is left out: {why}",
                stub.net,
                distance_m * 1e3
            )),
            (Step::Gap(gap), Beside::Gap(Ok((plain, detour, ground_vias)))) => {
                let plain_h_per_m = plain.primary_z_ohms() / plain.vp_m_s;
                let length_m = gap.range_m[1] - gap.range_m[0];
                // The cut over it. There is none if it is inside the antipad of a via
                let over = self.samples.iter().find(|s| (gap.range_m[0]..gap.range_m[1]).contains(&s.distance_m));
                let cut = over.unwrap_or(&plain);
                let c_f_per_m = 1.0 / (cut.primary_z_ohms() * cut.vp_m_s);
                let result = PlaneGapResult {
                    layer: gap.layer,
                    range_m: gap.range_m,
                    at: gap.at,
                    z0_ohms: ((plain_h_per_m + detour.inductance_h / length_m) / c_f_per_m).sqrt(),
                    inductance_h: detour.inductance_h,
                    ground_vias,
                    cells: gap.cells.clone(),
                    cell_m: gap.side_m,
                };
                self.gaps.push(SolvedGap { result, detour, plain_h_per_m });
            }
            (Step::Gap(gap), Beside::Gap(Err(why))) => self.caveats.push(format!(
                "The way of the return current round the gap in the plane at {:.1} mm couldn't be solved, and is left \
                 out: {why}",
                0.5 * (gap.range_m[0] + gap.range_m[1]) * 1e3
            )),
            _ => unreachable!("the result is of another step"),
        }
    }

    /// Puts the detours round the gaps into the lengths of trace over them.
    fn place_gaps(&self, elements: Vec<PathElement>) -> Vec<PathElement> {
        let mut out = Vec::with_capacity(elements.len());
        let mut start_m = 0.0;
        for element in elements {
            let PathElement::Cut { sample, length_m } = element else {
                if let PathElement::Via { length_m, .. } = &element {
                    start_m += length_m;
                }
                out.push(element);
                continue;
            };
            let end_m = start_m + length_m;
            let mut at_m = start_m;
            let cut = &self.samples[sample];
            for gap in &self.gaps {
                let [from, to] = gap.result.range_m.map(|m| m.clamp(at_m, end_m));
                if to - from <= 1.0e-9 {
                    continue;
                }
                out.push(PathElement::Cut { sample, length_m: from - at_m });
                out.push(PathElement::OverGap {
                    length_m: to - from,
                    line: [gap.plain_h_per_m, 1.0 / (cut.primary_z_ohms() * cut.vp_m_s)],
                    detour: gap.detour,
                    share: (to - from) / (gap.result.range_m[1] - gap.result.range_m[0]),
                });
                at_m = to;
            }
            out.push(PathElement::Cut { sample, length_m: end_m - at_m });
            start_m = end_m;
        }
        out
    }

    /// The elements in the order of the path, with each stub in its place.
    fn place_stubs(&mut self) -> (Vec<PathElement>, Vec<StubResult>) {
        let share = if self.net_names.len() == 2 { 0.25 } else { 1.0 };
        self.stubs.sort_by(|a, b| a.0.distance_m.total_cmp(&b.0.distance_m));
        let mut stubs = std::mem::take(&mut self.stubs).into_iter().peekable();
        let (mut out, mut results, mut start_m) = (Vec::new(), Vec::new(), 0.0);
        for element in std::mem::take(&mut self.elements) {
            let mut place = |out: &mut Vec<PathElement>, (result, stub): (StubResult, Stub)| {
                results.push(result);
                out.push(PathElement::Stub { stub, share });
            };
            match element {
                PathElement::Cut { sample, .. } => {
                    let end_m = start_m + self.samples[sample].length_m;
                    while let Some(next) = stubs.next_if(|(stub, _)| stub.distance_m <= end_m) {
                        let at_m = next.0.distance_m.max(start_m);
                        out.push(PathElement::Cut { sample, length_m: at_m - start_m });
                        place(&mut out, next);
                        start_m = at_m;
                    }
                    out.push(PathElement::Cut { sample, length_m: end_m - start_m });
                    start_m = end_m;
                }
                via => {
                    if let PathElement::Via { length_m, .. } = &via {
                        start_m += length_m;
                    }
                    out.push(via);
                }
            }
        }
        // Rounding can put one just past the end
        for (result, stub) in stubs {
            results.push(result);
            out.push(PathElement::Stub { stub, share });
        }
        (out, results)
    }

    /// [`ViaJumpResult::pair_coupling_f`] of a via, for any thread.
    fn prepare_coupling(&self, step: &ViaStep) -> impl FnOnce() -> [f64; 2] + Send + 'static + use<> {
        let (board, config, references) = (self.board.clone(), self.config.clone(), self.references.clone());
        let (paths, barrels) = (self.paths.clone(), step.barrels());
        let layers = [step.jump.entry_layer, step.jump.exit_layer];
        move || {
            let solver = StubSolver {
                board: &board,
                path: &paths[0],
                paths: &paths,
                config: &config,
                references: &references,
            };
            layers.map(|layer| solver.via_coupling_f(layer, &barrels))
        }
    }

    fn record_via(&mut self, step: &ViaStep, results: Via25dResults, pair_coupling_f: [f64; 2]) {
        let via = &results.config.via;
        let jump = &step.jump;
        let return_vias = step.return_vias(&self.board, &self.references, via.antipad_radius_m);
        let return_vias: Vec<[f64; 2]> = return_vias.into_iter().map(|via| via.center).collect();
        let barrels = step.barrels();
        let [inductance_h, capacitance_f] = results.network.inductance_and_capacitance();
        self.via_jumps.push(ViaJumpResult {
            distance_m: step.distance_m,
            length_m: step.length_m,
            center: step.center(),
            entry_layer: jump.entry_layer,
            exit_layer: jump.exit_layer,
            drill_diameter_m: jump.drill.drill_diameter_m,
            pad_diameter_m: via.pad_diameter_m,
            antipad_radius_m: via.antipad_radius_m,
            return_via_count: return_vias.len(),
            barrels,
            return_vias,
            zone_radius_m: self.via_zone(jump).radius_m,
            parts: via_parts(via, &results.network, pair_coupling_f, [jump.entry_layer, jump.exit_layer]),
            core_z_ohms: results.network.core_z_ohms,
            z0_ohms: (inductance_h / (capacitance_f + pair_coupling_f.iter().sum::<f64>())).sqrt(),
            via_pitch_m: step.pitch_m(),
            pair_coupling_f,
        });
        self.via_fields.push(results.slices.into());
        let [before, after] = pair_coupling_f.map(|farads| PathElement::Coupling { farads });
        self.elements.push(before);
        self.elements.push(PathElement::Via {
            is_upwards: jump.entry_layer > jump.exit_layer,
            network: Box::new(results.network),
            length_m: step.length_m,
        });
        self.elements.push(after);
        let assumed = self.via_jumps.last().is_some_and(|via| via.return_vias.is_empty()).then(|| {
            format!(
                "A via has no ground via within {:.1} mm of it. One was assumed at that distance, so \
                 its impedance is higher than shown.",
                MAX_RETURN_VIA_DISTANCE_M * 1e3
            )
        });
        let far_off = (results.config.via.stackup != self.stackup_at(jump, false)).then(|| {
            format!(
                "A via has ground within {:.1} mm of it on fewer layers than its model needs. The ground \
                 that is further off is taken to reach it, so its impedance is higher than shown.",
                MAX_ANTIPAD_RADIUS_M * 1e3
            )
        });
        for caveat in results.caveats.into_iter().chain(assumed).chain(far_off) {
            if !self.caveats.contains(&caveat) {
                self.caveats.push(caveat);
            }
        }
        self.done += 1;
    }

    /// The results, once [`Self::poll`] says that everything is done.
    pub fn finish(mut self) -> Result<TraceProfileResults, PcbImportError> {
        if let Some(why) = self.first_miss.take() {
            let Some(last) = self.samples.last_mut() else {
                return Err(why);
            };
            last.length_m += self.missed_length_m;
            self.caveats.push(format!(
                "{} of {} cross-sections couldn't be solved, and count as the ones next to them. The \
                 first: {why}",
                self.missed,
                self.missed + self.samples.len()
            ));
        }
        let power: Vec<&str> =
            self.references_seen.iter().map(String::as_str).filter(|net| !is_ground_name(net)).collect();
        if !power.is_empty() {
            self.caveats.push(format!(
                "{} counts as ground here. That takes capacitors from there to ground near the trace.",
                power.join(", ")
            ));
        }
        if !self.floating_seen.is_empty() {
            let floating: Vec<&str> = self.floating_seen.iter().map(String::as_str).collect();
            self.caveats.push(format!(
                "The copper of {} doesn't count as ground, and carries no return current.",
                floating.join(", ")
            ));
        }
        let is_differential = self.net_names.len() == 2;
        let (elements, stubs) = self.place_stubs();
        self.gaps.sort_by(|a, b| a.result.range_m[0].total_cmp(&b.result.range_m[0]));
        let elements = self.place_gaps(elements);
        let plane_gaps = self.gaps.into_iter().map(|gap| gap.result).collect();
        let mut results = synthesize_profile(
            self.net_names,
            self.coverage,
            is_differential,
            self.target_z0_ohms,
            self.total_length_m,
            self.samples,
            self.via_jumps,
            stubs,
            plane_gaps,
            &elements,
            self.config.f_max_hz,
            self.caveats,
        )?;
        results.via_fields = self.via_fields;
        Ok(results)
    }
}

fn signal_nets(names: &[String]) -> Option<SignalNets<'_>> {
    match names {
        [pos, neg] => Some(SignalNets::Differential { pos, neg }),
        [net, ..] => Some(SignalNets::Single(net)),
        [] => None,
    }
}

/// The pad of a via as drilled, drawn or guessed (metres).
fn pad_diameter(board: &PcbBoard, jump: &ViaJump) -> f64 {
    let drill = &jump.drill;
    let measured =
        || board.measure_pad_diameter_m(jump.center, jump.entry_layer, drill.net.as_deref());
    drill
        .pad_diameter_m
        .or_else(measured)
        .unwrap_or(drill.drill_diameter_m + 0.25e-3)
        .max(drill.drill_diameter_m + 0.10e-3)
}

impl ViaStep {
    /// The via's centre, or the middle of a pair.
    fn center(&self) -> [f64; 2] {
        let p = self.jump.center;
        let n = self.partner.as_ref().map_or(p, |n| n.center);
        [0.5 * (p[0] + n[0]), 0.5 * (p[1] + n[1])]
    }

    fn pitch_m(&self) -> Option<f64> {
        let (p, n) = (self.jump.center, self.partner.as_ref()?.center);
        Some(hypot2(p[0] - n[0], p[1] - n[1]))
    }

    fn barrels(&self) -> Vec<[f64; 2]> {
        [Some(&self.jump), self.partner.as_ref()].into_iter().flatten().map(|b| b.center).collect()
    }

    /// The ground vias around it that the model takes into account, closest first.
    fn return_vias<'a>(
        &self,
        board: &'a PcbBoard,
        references: &ReferenceNets,
        antipad_radius_m: f64,
    ) -> Vec<&'a DrillHole> {
        let barrels = self.barrels();
        let to_barrel = |via: &DrillHole| {
            let distances = barrels.iter().map(|b| hypot2(via.center[0] - b[0], via.center[1] - b[1]));
            distances.fold(f64::INFINITY, f64::min)
        };
        let near = antipad_radius_m + 0.05e-3..=MAX_RETURN_VIA_DISTANCE_M;
        let is_ground = |via: &DrillHole| via.net.as_deref().is_some_and(|net| references.holds(net));
        let mut vias: Vec<&DrillHole> = board
            .drills
            .iter()
            .filter(|via| via.plated && is_ground(via) && near.contains(&to_barrel(via)))
            .collect();
        vias.sort_by(|a, b| to_barrel(a).total_cmp(&to_barrel(b)));
        vias.truncate(MAX_RETURN_VIAS_PER_BARREL * barrels.len());
        vias
    }

    /// The return vias of the model: `vias` where they are, relative to the via's centre and turned so
    /// that a pair is along `y`. All have the mean of their sizes. Without any, one for each barrel is
    /// assumed as far away as one still counts. An even ring would have no room for them if a trace is in the way.
    fn return_via_ring(&self, vias: &[&DrillHole], barrel_radius_m: f64) -> ReturnViaRing {
        let (center, barrels) = (self.center(), self.barrels());
        let half_pitch_m = 0.5 * self.pitch_m().unwrap_or(0.0);
        let up = match barrels.as_slice() {
            [p, _] if half_pitch_m > 0.0 => {
                [(p[0] - center[0]) / half_pitch_m, (p[1] - center[1]) / half_pitch_m]
            }
            _ => [0.0, 1.0],
        };
        let mut placed: Vec<(f64, f64)> = vias
            .iter()
            .map(|via| {
                let d = [via.center[0] - center[0], via.center[1] - center[1]];
                (d[0] * up[1] - d[1] * up[0], d[0] * up[0] + d[1] * up[1])
            })
            .collect();
        let mut via_radius_m = DEFAULT_RETURN_VIA_RADIUS_M;
        if placed.is_empty() {
            let y = half_pitch_m + MAX_RETURN_VIA_DISTANCE_M;
            placed.push((0.0, y));
            if barrels.len() > 1 {
                placed.push((0.0, -y));
            }
        } else {
            via_radius_m = vias.iter().map(|via| 0.5 * via.drill_diameter_m).sum::<f64>() / vias.len() as f64;
        }
        let to_barrel = |&(x, y): &(f64, f64)| hypot2(x, y.abs() - half_pitch_m);
        let nearest_m = placed.iter().map(to_barrel).fold(f64::INFINITY, f64::min);
        let furthest_m = placed.iter().map(to_barrel).fold(0.0, f64::max);
        // A large hole beside small ones, or close to the signal
        via_radius_m = via_radius_m.min(0.8 * (nearest_m - barrel_radius_m)).max(0.05e-3);
        let mut apart: Vec<(f64, f64)> = Vec::new();
        for at in placed {
            if apart.iter().all(|q| hypot2(at.0 - q.0, at.1 - q.1) > 2.1 * via_radius_m) {
                apart.push(at);
            }
        }
        ReturnViaRing {
            radius_m: furthest_m,
            via: GroundViaSpec { radius_m: via_radius_m, shape: ViaShape::Round, span: ViaSpan::Through },
            angles: RingAngles::Placed(apart),
            mirror: false,
        }
    }
}

impl TraceAnalysis {
    /// The via of `step` as measured on the board.
    fn via_config(&self, step: &ViaStep) -> Via25dConfig {
        let (board, jump_p) = (&self.board, &step.jump);
        let via_pitch_m = step.pitch_m();
        let drill_d = jump_p.drill.drill_diameter_m;
        let barrel_r = 0.5 * drill_d;
        let pad_d = pad_diameter(board, jump_p);

        let trace_gap_m = self.samples.last().and_then(|s| s.pair_gap_m);
        let antipads = self.antipad_radii(jump_p);
        let antipad_r = antipads[0];
        let exit_antipad_r =
            antipads.last().copied().filter(|exit_r| (exit_r - antipad_r).abs() > 0.03e-3);

        let return_vias = step.return_vias(board, &self.references, antipad_r);
        let copper_rows: Vec<usize> = board
            .stackup
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.is_copper().then_some(i))
            .collect();
        let entry_cu = copper_rows
            .iter()
            .position(|&r| r == jump_p.entry_layer)
            .unwrap_or(0);
        let exit_cu = copper_rows
            .iter()
            .position(|&r| r == jump_p.exit_layer)
            .unwrap_or(copper_rows.len().saturating_sub(1));
        let (top_cu, bot_cu) = if entry_cu <= exit_cu {
            (entry_cu, exit_cu)
        } else {
            (exit_cu, entry_cu)
        };

        let ring = step.return_via_ring(&return_vias, barrel_r);
        let pitch = via_pitch_m.unwrap_or(0.0);
        let board_width_m = (pitch + 2.0 * ring.radius_m + 4.0e-3).max(8.0e-3);
        let mut via_cfg = ViaConfig {
            stackup: self.stackup_at(jump_p, false),
            entry_layer: top_cu,
            exit_layer: bot_cu,
            barrel_radius_m: barrel_r,
            pad_diameter_m: pad_d,
            antipad_radius_m: antipad_r.max(barrel_r + 0.10e-3),
            exit_antipad_radius_m: exit_antipad_r,
            port_ohms: self.target_z0_ohms,
            f_max_hz: self.config.f_max_hz,
            board_width_m,
            return_vias: ring,
            topology: match via_pitch_m {
                Some(pitch) => ViaTopology::Differential {
                    via_pitch_m: pitch.max(pad_d + 0.10e-3),
                    trace_gap_m: trace_gap_m.unwrap_or(0.18e-3).max(0.05e-3),
                },
                None => ViaTopology::SingleEnded,
            },
            ..Default::default()
        };
        // The model goes from the top down
        let mut widths = [step.entry_width_m, step.exit_width_m];
        if entry_cu > exit_cu {
            widths.reverse();
        }
        if let Some(width_m) = widths[0].or(widths[1]) {
            via_cfg.trace_width = TraceWidth::FixedM(width_m);
            via_cfg.exit_trace_width = Some(TraceWidth::FixedM(widths[1].unwrap_or(width_m)));
        }
        if let Some(radius_m) = self.pour_radius(jump_p) {
            via_cfg.pour.pad_gap_m = (radius_m - 0.5 * pad_d).max(MIN_POUR_GAP_M);
        }
        if let Some(gap_m) = self.trace_pour_gap() {
            via_cfg.pour.trace_gap_m = gap_m.clamp(MIN_POUR_GAP_M, MAX_POUR_GAP_M);
        }
        let has_unused_pad = |&row: &usize| {
            let drill = &jump_p.drill;
            (drill.start_layer..=drill.end_layer).contains(&row)
                && ![jump_p.entry_layer, jump_p.exit_layer].contains(&row)
                && board
                    .measure_pad_diameter_m(jump_p.center, row, drill.net.as_deref())
                    .is_some_and(|pad_d| pad_d > drill_d)
        };
        let is_plane = |row: &usize| via_cfg.stackup.layers[*row].is_plane();
        let (on_planes, on_signals): (Vec<usize>, Vec<usize>) =
            copper_rows.iter().copied().filter(has_unused_pad).partition(is_plane);
        via_cfg.plane_pads = !on_planes.is_empty();
        via_cfg.non_functional_pads = !on_signals.is_empty();
        set_drill(&mut via_cfg, &jump_p.drill, &copper_rows);
        // The model needs two layers of ground
        if via_cfg.validate().is_err() {
            via_cfg.stackup = self.stackup_at(jump_p, true);
        }
        Via25dConfig::from_via(via_cfg)
    }
}

/// Sets which layers `via` is drilled between, and what is drilled out of it again. `copper_rows` are the
/// stackup rows of the copper layers.
fn set_drill(via: &mut ViaConfig, drill: &DrillHole, copper_rows: &[usize]) {
    let ordinal = |row: usize| copper_rows.iter().position(|&r| r == row);
    let rows = [drill.start_layer, drill.end_layer];
    let (Some(a), Some(b)) = (ordinal(rows[0]), ordinal(rows[1])) else {
        return;
    };
    let (top, bottom) = (a.min(b), a.max(b));
    if top > 0 || bottom + 1 < copper_rows.len() {
        via.drill = ViaSpan::Layers { top, bottom };
    }

    let (Some(stop_row), Some(z)) = (drill.backdrill_to_layer, via.layer_z_spans()) else {
        return;
    };
    let Some(stop) = ordinal(stop_row) else {
        return;
    };
    // The barrel stays down to the layer where the backdrill stops, and a little past it
    let mut backdrill = Backdrill::default();
    let (entry, exit) = (copper_rows[via.entry_layer], copper_rows[via.exit_layer]);
    if stop >= via.exit_layer {
        backdrill.residual_stub_m += z[exit].0 - z[stop_row].0;
        if backdrill.residual_stub_m < z[exit].0 - z[copper_rows[bottom]].0 {
            via.backdrill_bottom = Some(backdrill);
        }
    } else if stop <= via.entry_layer {
        backdrill.residual_stub_m += z[stop_row].1 - z[entry].1;
        if backdrill.residual_stub_m < z[copper_rows[top]].1 - z[entry].1 {
            via.backdrill_top = Some(backdrill);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_profile(
    net_names: Vec<String>,
    coverage: Vec<PathCoverage>,
    is_differential: bool,
    target_z0_ohms: f64,
    total_length_m: f64,
    samples: Vec<SliceResult>,
    via_jumps: Vec<ViaJumpResult>,
    stubs: Vec<StubResult>,
    plane_gaps: Vec<PlaneGapResult>,
    elements: &[PathElement],
    f_max_hz: f64,
    caveats: Vec<String>,
) -> Result<TraceProfileResults, PcbImportError> {
    let tdr_sections: Vec<TdrSection> = elements.iter().filter_map(|el| el.tdr_section(&samples)).collect();
    let round_trip_s: f64 = tdr_sections
        .iter()
        .map(|s| 2.0 * s.length_m / s.velocity_m_s)
        .sum();
    let sparams_at = |f: f64| {
        let abcds = elements.iter().map(|el| el.abcd(&samples, f));
        abcds.fold(Abcd::IDENTITY, |all, abcd| all * abcd).to_sparams(target_z0_ohms)
    };
    let min_duration_s = (round_trip_s + 0.6e-9).max(1.2e-9);
    let response = PulseResponse::new(sparams_at, is_differential, f_max_hz, min_duration_s);
    let tdr = TdrProfile::new(
        &response.incident,
        &response.reflected,
        response.dt_s,
        response.pulse_delay_s,
        target_z0_ohms,
        &tdr_sections,
    );

    let t_end_ps = round_trip_s * 1e12 + 80.0;
    let tdr_by_time_ps: Vec<[f64; 2]> = tdr
        .samples()
        .map(|(t, z)| [t * 1e12, z])
        .filter(|p| (-40.0..=t_end_ps).contains(&p[0]))
        .collect();
    let tdr_by_distance_mm: Vec<[f64; 2]> = tdr_by_time_ps
        .iter()
        .filter(|p| p[0] >= 0.0)
        .map(|&[tp, z]| [tdr_distance_m(&tdr_sections, tp * 1e-12) * 1e3, z])
        .collect();

    Ok(TraceProfileResults {
        net_names,
        coverage,
        is_differential,
        target_z0_ohms,
        total_length_m,
        samples,
        via_jumps,
        via_fields: Vec::new(),
        stubs,
        plane_gaps,
        f_max_hz,
        freqs_hz: response.freqs_hz,
        s11: response.s11,
        s21: response.s21,
        tdr,
        tdr_by_time_ps,
        tdr_by_distance_mm,
        caveats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::CopperFeature;

    /// The gap of the demo is found, and the antipad of its via isn't one. If the gap goes right across the board,
    /// it says so.
    #[test]
    fn a_gap_is_solved_if_it_has_an_end() {
        let profile = |board: &PcbBoard| {
            analyze_trace_single_ended(board, "SIG1", &CrossSectionConfig::default()).unwrap()
        };
        let mut board = PcbBoard::demo_4layer_single_ended();
        let results = profile(&board);
        let [gap] = &results.plane_gaps[..] else { panic!("{:?}", results.plane_gaps) };
        assert_eq!(gap.layer, 2);
        assert!(is_near(gap.range_m[0], 3.0e-3, 0.05e-3) && is_near(gap.range_m[1], 5.0e-3, 0.05e-3), "{gap:?}");
        assert!(!results.caveats.iter().any(|caveat| caveat.contains("return current round")));

        for layer in board.layers.iter_mut().filter(|layer| layer.stackup_row == 2) {
            layer.features.push(CopperFeature::clear_rect([3.0e-3, -9.0e-3], [5.0e-3, 9.0e-3]));
        }
        let results = profile(&board);
        assert!(results.plane_gaps.is_empty());
        assert!(results.caveats.iter().any(|caveat| caveat.contains("from 3.0 to 5.0 mm")), "{:?}", results.caveats);
    }

    /// A gap of 0.3 mm behind the via, shorter than the step between cuts, is found where it is, and is a section
    /// of its own.
    #[test]
    fn a_short_gap_behind_a_via_is_in_its_place() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        for layer in board.layers.iter_mut().filter(|layer| layer.stackup_row == 4) {
            layer.features.push(CopperFeature::clear_rect([15.1e-3, 0.0], [15.4e-3, 4.0e-3]));
        }
        let mut analysis =
            TraceAnalysis::single_ended(Arc::new(board), "SIG1", &CrossSectionConfig::default()).unwrap();
        while !analysis.poll(|| ()).unwrap() {
            std::thread::yield_now();
        }
        let gap = analysis.gaps.iter().find(|gap| gap.result.layer == 4).unwrap().result.clone();
        let (elements, _) = analysis.place_stubs();
        let mut start_m = 0.0;
        let mut found = Vec::new();
        for element in analysis.place_gaps(elements) {
            let length_m = match element {
                PathElement::Cut { length_m, .. } | PathElement::Via { length_m, .. } => length_m,
                PathElement::OverGap { length_m, .. } => {
                    found.push(start_m);
                    length_m
                }
                PathElement::Stub { .. } | PathElement::Coupling { .. } => 0.0,
            };
            start_m += length_m;
        }
        assert!(found.iter().any(|&m| is_near(m, gap.range_m[0], 1e-6)), "{found:?} {gap:?}");

        analysis.elements = Vec::new();
        let results = analysis.finish().unwrap();
        let over: Vec<TraceSection> = results.sections().into_iter().filter(|part| part.gap.is_some()).collect();
        let [_, short] = &over[..] else { panic!("{over:?}") };
        assert!(is_near(short.start_m, gap.range_m[0], 0.05e-3) && is_near(short.length_m, 0.3e-3, 0.1e-3), "{short:?}");
        let SectionPart::Trace(samples) = &short.part else { panic!("{short:?}") };
        // The detour comes on top of the cut
        assert_eq!(short.z_max_ohms, gap.z0_ohms);
        assert!(gap.z0_ohms > 1.1 * results.samples[samples.start].primary_z_ohms(), "{gap:?}");
    }

    /// A line of 20 mm with an open branch of 5 mm in its middle, and a pad on it, on the demo board.
    fn board_with_a_branch() -> PcbBoard {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let y = -5.0e-3;
        let strokes = [[[0.0, y], [20e-3, y]], [[10e-3, y], [10e-3, y + 5e-3]]];
        for layer in &mut board.layers {
            layer.features = match layer.stackup_row {
                0 => strokes.iter().map(|s| CopperFeature::trace_segment(s[0], s[1], 0.2e-3, "SIG1")).collect(),
                2 | 4 => vec![CopperFeature::rect_pour([-9e-3; 2], [29e-3; 2], "GND")],
                _ => Vec::new(),
            };
        }
        board.drills.clear();
        board.ports = [[0.0, y], [20e-3, y]]
            .map(|pos| crate::PortSpec::SingleEnded {
                name: String::new(),
                pos,
                layer: 0,
                z0_ohms: 50.0,
                net: Some("SIG1".into()),
            })
            .into();
        board
    }

    /// The model of a via has no capacitance between the two pads of a pair. It falls as they move apart.
    #[test]
    fn the_pads_of_a_pair_couple_at_its_via() {
        let coupling_f = |board: PcbBoard, nets: [&str; 2]| {
            let config = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
            let results = analyze_trace_differential(&board, nets[0], nets[1], &config).unwrap();
            results.via_jumps[0].pair_coupling_f
        };
        let board = PcbBoard::demo_4layer_differential();
        let nets = ["USB_DP", "USB_DN"];
        let drawn = coupling_f(board.clone(), nets);
        let mut smaller = board;
        for feat in smaller.layers.iter_mut().flat_map(|layer| &mut layer.features) {
            let is_of_pair = feat.net.as_deref().is_some_and(|net| nets.contains(&net));
            if let crate::CopperShape::Circle { radius_m, .. } = &mut feat.shape
                && is_of_pair
            {
                *radius_m *= 0.8;
            }
        }
        let apart = coupling_f(smaller, nets);
        for (drawn, apart) in drawn.into_iter().zip(apart) {
            assert!((1e-15..50e-15).contains(&drawn) && apart < 0.9 * drawn, "{drawn:e} {apart:e}");
        }
        let single = PcbBoard::demo_4layer_single_ended();
        let single = analyze_trace_single_ended(&single, "SIG1", &CrossSectionConfig::default()).unwrap();
        assert_eq!(single.via_jumps[0].pair_coupling_f, [0.0; 2]);
    }

    /// An open branch is a short where it is a quarter of a wave long.
    #[test]
    fn a_branch_is_an_open_stub() {
        let board = board_with_a_branch();
        let with = analyze_trace_single_ended(&board, "SIG1", &CrossSectionConfig::default()).unwrap();
        let [stub] = with.stubs.as_slice() else { panic!("{:?}", with.stubs) };
        assert!((stub.distance_m - 10e-3).abs() < 0.02e-3 && (stub.length_m - 4.9e-3).abs() < 0.1e-3, "{stub:?}");
        let line = &with.samples[0];
        let expected_f = stub.length_m / (line.primary_z_ohms() * line.vp_m_s);
        assert!((stub.capacitance_f / expected_f - 1.0).abs() < 0.03, "{stub:?} {expected_f:e}");

        let quarter_wave_hz = line.vp_m_s / (4.0 * stub.length_m);
        let through = with.freqs_hz.iter().zip(&with.s21).filter(|(f, _)| **f < 1.5 * quarter_wave_hz);
        let (notch_hz, lowest) = through.min_by(|a, b| a.1.norm().total_cmp(&b.1.norm())).unwrap();
        assert!((notch_hz / quarter_wave_hz - 1.0).abs() < 0.05 && lowest.norm() < 0.1, "{notch_hz:e} {lowest}");

        let config = CrossSectionConfig { branches: false, ..Default::default() };
        let without = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        assert!(without.stubs.is_empty() && without.s21.iter().all(|s| s.norm() > 0.5));
        let says = |results: &TraceProfileResults, what: &str| results.caveats.iter().any(|c| c.contains(what));
        assert!(says(&with, "count as open") && says(&without, "without 5.0 mm of branches"), "{:?}", with.caveats);
    }

    #[test]
    fn a_stub_stays_where_it_is_and_changes_no_length() {
        let board = board_with_a_branch();
        let analysis = TraceAnalysis::single_ended(Arc::new(board), "SIG1", &CrossSectionConfig::default()).unwrap();
        let total_m = analysis.total_length_m;
        let results = analysis.run().unwrap();
        let end = results.tdr.overall.as_ref().unwrap().end_s;
        let trace_s: f64 = results.samples.iter().map(|s| 2.0 * s.length_m / s.vp_m_s).sum();
        assert!((total_m - 20e-3).abs() < 1e-9 && (end / trace_s - 1.0).abs() < 1e-6, "{end:e} {trace_s:e}");
    }

    #[test]
    fn profiles_demo_single_ended_trace_with_cutout_and_via_jump() {
        let board = PcbBoard::demo_4layer_single_ended();
        let cfg = CrossSectionConfig::default();
        let res = analyze_trace_single_ended(&board, "SIG1", &cfg).expect("analyze SIG1");
        assert!(!res.samples.is_empty());
        assert_eq!(res.via_jumps.len(), 1);
        assert!((res.via_jumps[0].antipad_radius_m - 0.55e-3).abs() < 1e-5);
        assert_eq!(res.via_jumps[0].return_via_count, 2);

        let z_min = res
            .samples
            .iter()
            .map(SliceResult::primary_z_ohms)
            .fold(f64::INFINITY, f64::min);
        let z_max = res
            .samples
            .iter()
            .map(SliceResult::primary_z_ohms)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(z_min < 56.0, "expected ~50 ohm baseline, got {z_min:.2}");
        assert!(z_max > 80.0, "expected cutout spike > 80 ohm, got {z_max:.2}");
        assert!(!res.tdr_by_distance_mm.is_empty());
        assert!(!res.s11.is_empty());
    }

    fn is_near(value: f64, expected: f64, tolerance: f64) -> bool {
        (value - expected).abs() <= tolerance
    }

    /// The demo has a gap in the plane from 3 to 5 mm, and a via at 12 mm. Around the via, cuts would go
    /// through its antipad and read far too high.
    #[test]
    fn a_plane_gap_and_a_via_are_the_only_changes_along_the_demo_trace() {
        let board = PcbBoard::demo_4layer_single_ended();
        let cfg = CrossSectionConfig::default();
        let res = analyze_trace_single_ended(&board, "SIG1", &cfg).unwrap();
        let sections = res.sections();
        let kinds: Vec<bool> =
            sections.iter().map(|s| matches!(s.part, SectionPart::Trace(_))).collect();
        assert_eq!(kinds, [true, true, true, false, true], "{sections:#?}");
        assert!(is_near(sections[1].start_m, 3.0e-3, 0.05e-3), "{:?}", sections[1]);
        assert!(is_near(sections[1].end_m(), 5.0e-3, 0.05e-3), "{:?}", sections[1]);
        assert!(is_near(sections[0].z_max_ohms, 51.6, 1.0), "{:?}", sections[0]);
        // The cuts over the gap converge to 114.5 in a wide window, and the way round it comes on top
        assert_eq!(sections.iter().map(|s| s.gap).collect::<Vec<_>>(), [None, Some(0), None, None, None]);
        let SectionPart::Trace(over) = &sections[1].part else { panic!("{:?}", sections[1]) };
        assert!(is_near(res.samples[over.start].primary_z_ohms(), 115.0, 1.5), "{:?}", res.samples[over.start]);
        assert!(is_near(sections[1].z_max_ohms, 138.0, 2.0), "{:?}", sections[1]);
        for pair in sections.windows(2) {
            assert!(is_near(pair[0].end_m(), pair[1].start_m, 1e-9), "{pair:?}");
        }
        assert!(is_near(sections[4].end_m(), res.total_length_m, 1e-9));
        assert!(is_near(res.share_within(0.1), 1.0 - 2.0 / 20.8, 0.01), "{}", res.share_within(0.1));
    }

    #[test]
    fn polling_gives_the_same_profile_as_running() {
        let board = Arc::new(PcbBoard::demo_4layer_differential());
        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let new = || TraceAnalysis::differential(board.clone(), "USB_DP", "USB_DN", &cfg).unwrap();
        let expected = new().run().unwrap();
        let mut polled = new();
        while !polled.poll(|| ()).unwrap() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(polled.progress(), 1.0);
        let res = polled.finish().unwrap();
        assert_eq!(res.samples, expected.samples);
        assert_eq!(res.via_jumps, expected.via_jumps);
    }

    /// CAD tools draw a pad on every layer, also inside the antipads. That lowered the dip at the vias of a real
    /// board by 5 to 7 ohms.
    #[test]
    fn pads_inside_the_antipads_load_the_via() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let (bare, without) = via_and_profile(board.clone());
        assert!(!bare.via.plane_pads && !bare.via.non_functional_pads);
        let center = without.via_jumps[0].center;
        for layer in board.layers.iter_mut().filter(|layer| [2, 4].contains(&layer.stackup_row)) {
            layer.features.push(CopperFeature::round_pad(center, without.via_jumps[0].pad_diameter_m, Some("SIG1".into())));
        }
        let (padded, with) = via_and_profile(board);
        assert!(padded.via.plane_pads && !padded.via.non_functional_pads);
        let lowest = |res: &TraceProfileResults| res.tdr.z_ohms.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(lowest(&with) < lowest(&without) - 1.0, "{} {}", lowest(&with), lowest(&without));
    }

    /// The demo board with its two lowest copper layers swapped: the trace leaves its via 1 mm above the
    /// bottom, which is a plane.
    fn board_with_a_stub() -> PcbBoard {
        let mut board = PcbBoard::demo_4layer_single_ended();
        for (row, new) in [(4, CopperContent::SIGNAL), (6, CopperContent::GROUND)] {
            if let StackupLayerKind::Copper { content, .. } = &mut board.stackup.layers[row].kind {
                *content = new;
            }
        }
        board.stackup.layers[5].thickness_m = 1.0e-3;
        let [.., inner, bottom] = board.layers.as_mut_slice() else {
            unreachable!("the demo has four copper layers");
        };
        std::mem::swap(&mut inner.features, &mut bottom.features);
        board
    }

    fn via_and_profile(board: PcbBoard) -> (Via25dConfig, TraceProfileResults) {
        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let analysis = TraceAnalysis::single_ended(Arc::new(board), "SIG1", &cfg).unwrap();
        let via = analysis.steps.iter().find_map(|step| match step {
            Step::Via(via) => Some(analysis.via_config(via)),
            Step::Cut { .. } | Step::Stub { .. } | Step::Gap(_) => None,
        });
        (via.unwrap(), analysis.run().unwrap())
    }

    /// In1 also has a trace somewhere else, and In2 is a supply.
    #[test]
    fn a_layer_is_a_plane_to_the_vias_that_have_ground_around_them() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        for layer in &mut board.layers {
            let (is_in1, is_in2) = (layer.stackup_row == 2, layer.stackup_row == 4);
            if is_in1 {
                layer.features.push(CopperFeature::trace_segment([0.0, 7.0e-3], [2.0e-3, 7.0e-3], 0.2e-3, "OTHER"));
            }
            if let StackupLayerKind::Copper { content, .. } = &mut board.stackup.layers[layer.stackup_row].kind {
                *content = CopperContent::SIGNAL_AND_GROUND;
            }
            for feat in layer.features.iter_mut().filter(|f| is_in2 && f.net.is_some()) {
                feat.net = Some("+3V3".into());
            }
        }
        assert_eq!(board.reference_nets(), ["+3V3", "GND"]);
        let contents = |board: &PcbBoard, reference_nets: Option<Vec<String>>| {
            let config = CrossSectionConfig { reference_nets, ..Default::default() };
            let analysis = TraceAnalysis::single_ended(Arc::new(board.clone()), "SIG1", &config).unwrap();
            let via = analysis.steps.iter().find_map(|step| match step {
                Step::Via(via) => Some(via.jump.clone()),
                Step::Cut { .. } | Step::Stub { .. } | Step::Gap(_) => None,
            });
            let stackup = analysis.stackup_at(&via.unwrap(), false);
            [0, 2, 4, 6].map(|row| stackup.layers[row].copper_content().unwrap())
        };
        let (signal, plane) = (CopperContent::SIGNAL, CopperContent::GROUND);
        assert_eq!(contents(&board, None), [signal, plane, plane, signal]);
        assert_eq!(contents(&board, Some(vec!["GND".into()])), [signal, plane, signal, signal]);

        let hole = CopperFeature::clear_circle([12.0e-3, 2.0e-3], 3.0e-3);
        board.layers[1].features.push(hole);
        assert_eq!(contents(&board, None), [signal, signal, plane, signal]);
    }

    /// Ground poured on the top layer, 0.7 mm from the via's centre and 0.2 mm from the 0.34 mm trace.
    #[test]
    fn the_via_model_gets_the_clearances_of_the_pour() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        if let StackupLayerKind::Copper { content, .. } = &mut board.stackup.layers[0].kind {
            *content = CopperContent::SIGNAL_AND_GROUND;
        }
        let mm = |x: f64, y: f64| [x * 1e-3, y * 1e-3];
        let mut top = vec![
            CopperFeature::rect_pour(mm(-4.0, -6.0), mm(24.0, 8.0), "GND"),
            CopperFeature::clear_rect(mm(-1.0, -0.37), mm(7.0, 0.37)),
            CopperFeature::clear_rect(mm(5.5, -0.37), mm(8.5, 2.37)),
            CopperFeature::clear_rect(mm(8.0, 1.63), mm(12.0, 2.37)),
            CopperFeature::clear_circle(mm(12.0, 2.0), 0.7e-3),
        ];
        top.append(&mut board.layers[0].features);
        board.layers[0].features = top;
        let references = ReferenceNets::new(&board, &CrossSectionConfig::default());
        assert!(board.measure_ground_radius_m(mm(12.0, 2.0), 0, &["SIG1"], &references).is_some());

        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let mut analysis = TraceAnalysis::single_ended(Arc::new(board), "SIG1", &cfg).unwrap();
        while let Some(&Step::Cut { run, along, run_start_m, length_m }) =
            analysis.steps.get(analysis.done)
        {
            analysis.solve_cut(run, along, run_start_m, length_m);
        }
        let Some(Step::Via(via)) = analysis.steps.get(analysis.done) else {
            panic!("the via comes after the first traces");
        };
        let pour = analysis.via_config(via).via.pour;
        assert!(is_near(pour.pad_gap_m, 0.4e-3, 1e-6), "{pour:?}");
        assert!(is_near(pour.trace_gap_m, 0.2e-3, 1e-6), "{pour:?}");
        assert!(is_near(analysis.via_zone(&via.jump).radius_m, 0.7e-3, 1e-6));
    }

    /// A blind via has no stub, and a backdrilled one a short one. Neither is like a through via.
    #[test]
    fn return_vias_are_modelled_where_they_are() {
        let hole = |x: f64, y: f64, drill_diameter_m: f64| DrillHole {
            center: [x * 1e-3, y * 1e-3],
            drill_diameter_m,
            ..PcbBoard::demo_4layer_single_ended().drills[0].clone()
        };
        let jump = |x: f64, y: f64| {
            let drill = hole(x, y, 0.3e-3);
            ViaJump { center: drill.center, drill, entry_layer: 0, exit_layer: 6 }
        };
        let step = |jump, partner| {
            ViaStep { jump, partner, distance_m: 0.0, length_m: 0.0, entry_width_m: None, exit_width_m: None }
        };
        let placed = |ring: &ReturnViaRing| match &ring.angles {
            RingAngles::Placed(at) => at.iter().map(|(x, y)| [x * 1e3, y * 1e3]).collect::<Vec<_>>(),
            other => panic!("{other:?}"),
        };
        let near = |a: [f64; 2], b: [f64; 2]| hypot2(a[0] - b[0], a[1] - b[1]) < 1e-6;

        // A pair along x on the board is along y in the model, with distances and sides kept
        let pair = step(jump(1.0, 0.0), Some(jump(-1.0, 0.0)));
        let (beside_p, off_axis) = (hole(2.0, 0.0, 0.3e-3), hole(-1.0, 1.5, 0.5e-3));
        let ring = pair.return_via_ring(&[&beside_p, &off_axis], 0.15e-3);
        let at = placed(&ring);
        assert!(near(at[0], [0.0, 2.0]) && near(at[1], [-1.5, -1.0]), "{at:?}");
        assert!((ring.via.radius_m - 0.2e-3).abs() < 1e-9, "the mean size");

        let single = step(jump(1.0, 0.0), None);
        assert!(near(placed(&single.return_via_ring(&[&beside_p], 0.15e-3))[0], [1.0, 0.0]));
        let assumed = placed(&single.return_via_ring(&[], 0.15e-3));
        assert!(near(assumed[0], [0.0, MAX_RETURN_VIA_DISTANCE_M * 1e3]) && assumed.len() == 1);
    }

    #[test]
    fn vias_are_as_long_as_they_are_drilled() {
        let (through, through_res) = via_and_profile(board_with_a_stub());
        assert_eq!(through.via.drill, ViaSpan::Through);
        assert_eq!(through.via.backdrill_bottom, None);

        let mut board = board_with_a_stub();
        board.drills[0].end_layer = 4;
        let (blind, blind_res) = via_and_profile(board);
        assert_eq!(blind.via.drill, ViaSpan::Layers { top: 0, bottom: 2 });

        let mut board = board_with_a_stub();
        board.drills[0].backdrill_to_layer = Some(4);
        let (backdrilled, backdrilled_res) = via_and_profile(board);
        assert_eq!(backdrilled.via.drill, ViaSpan::Through);
        assert_eq!(backdrilled.via.backdrill_bottom, Some(Backdrill::default()));

        let s21 = |res: &TraceProfileResults| res.s21.last().unwrap().norm();
        let [stub, none, short] = [&through_res, &blind_res, &backdrilled_res].map(s21);
        assert!(1.2 * stub < none.min(short), "{stub:.3} {none:.3} {short:.3}");
    }

    #[test]
    fn a_pair_needs_two_nets() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = CrossSectionConfig::default();
        assert!(analyze_trace_differential(&board, "USB_DP", "USB_DP", &cfg).is_err());
    }

    #[test]
    fn profiles_demo_differential_pair_with_via_jump() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = CrossSectionConfig::default();
        let res = analyze_trace_differential(&board, "USB_DP", "USB_DN", &cfg)
            .expect("analyze diff pair");
        assert!(res.is_differential);
        assert_eq!(res.via_jumps.len(), 1);
        assert!((res.via_jumps[0].via_pitch_m.unwrap() - 0.80e-3).abs() < 1e-6);
        assert_eq!(res.via_jumps[0].return_via_count, 4);
        assert!(!res.tdr_by_distance_mm.is_empty());
    }

    /// The page shows the path before anything is solved, and each result as it comes.
    #[test]
    fn partial_results_are_the_start_of_the_final_ones() {
        let board = Arc::new(PcbBoard::demo_4layer_single_ended());
        let config = CrossSectionConfig { sample_step_m: 1.0e-3, ..Default::default() };
        let mut analysis = TraceAnalysis::single_ended(board, "SIG1", &config).unwrap();
        let planned = analysis.waiting().to_vec();
        assert_eq!(planned[0].range_m[0], 0.0);
        assert!(planned.windows(2).all(|pair| pair[0].range_m[1] == pair[1].range_m[0]));
        assert!((planned.last().unwrap().range_m[1] - analysis.partial().total_length_m).abs() < 1e-9);

        let (mut partials, mut beside) = (Vec::new(), vec![analysis.beside()]);
        assert!(beside[0].iter().any(|b| b.kind == BesideKind::Gap) && beside[0].iter().all(|b| !b.is_solved));
        while !analysis.poll(|| ()).unwrap() {
            let partial = analysis.partial();
            let solved = partial.samples.len() + partial.via_jumps.len();
            assert_eq!(planned[solved..], *analysis.waiting());
            assert!(partial.tdr_by_distance_mm.is_empty());
            beside.push(analysis.beside());
            partials.push(partial);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(analysis.beside().iter().all(|b| b.is_solved));
        assert_eq!(analysis.progress(), 1.0);
        let n_solved: Vec<usize> = beside.iter().map(|all| all.iter().filter(|b| b.is_solved).count()).collect();
        assert!(n_solved.is_sorted());
        let results = analysis.finish().unwrap();
        // Solved one after the other, in one go
        let board = PcbBoard::demo_4layer_single_ended();
        let in_one_go = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        assert_eq!((&in_one_go.stubs, &in_one_go.plane_gaps), (&results.stubs, &results.plane_gaps));
        assert_eq!(in_one_go.tdr, results.tdr);
        assert!(partials.iter().any(|p| p.via_jumps.is_empty() && !p.samples.is_empty()));
        assert!(!results.tdr_by_distance_mm.is_empty());
        for partial in partials {
            assert_eq!(partial.via_jumps[..], results.via_jumps[..partial.via_jumps.len()]);
            let zs = |samples: &[SliceResult]| samples.iter().map(SliceResult::primary_z_ohms).collect::<Vec<_>>();
            assert_eq!(zs(&partial.samples), zs(&results.samples[..partial.samples.len()]));
        }
    }
}
