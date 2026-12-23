//! [`TraceAnalysis`] solves a [`TracePlan`] at once or bit by bit, and [`TraceProfileResults`] is what comes out: the
//! impedance along the path, its vias, and what a pulse sees of it.
//!
//! @design(trace_impedance)

use std::{ops::Range, sync::Arc};

use electrostatic_2d::RunningSolve2d;
use rf_math::{Complex64, TdrProfile};
use via_25d::{SolvedSlice2d, Via25dResults};

use crate::{
    background::Background,
    board::PcbBoard,
    cascade::Joined,
    error::PcbImportError,
    path::PathCoverage,
    plane_gaps::PlaneGapResult,
    slicer::{CachedSliceImpedance, CrossSectionConfig, SliceCache, SliceResult},
    solved::{SolvedLumped, SolvedSegment, SolvedVia},
    stubs::StubResult,
    trace_plan::{CrossSectionPlan, LumpedKind, LumpedPlan, TracePlan, TraceSegment},
    via_parts::ViaPart,
    via_plan::ViaJumpPlan,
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

/// How far a [`LumpedPlan`] is.
enum BesideSolve {
    Waiting,
    Running(Background<Result<SolvedLumped, PcbImportError>>),
    Solved(Result<SolvedLumped, PcbImportError>),
    /// Its result is in [`TraceAnalysis::lumped`].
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
    plan: Arc<TracePlan>,
    /// What [`Self::poll`] solves in the background for the current segment.
    via_solve: Option<RunningSolve2d<Via25dResults>>,
    /// The via, once it is solved, and what the traces and pads of a pair add to it.
    via_coupling: Option<(Via25dResults, Background<[f64; 2]>)>,
    cut_solve: Option<RunningSolve2d<CachedSliceImpedance>>,
    /// For each of [`TracePlan::lumped`]. They don't need each other's results, so several are solved at the same time.
    beside: Vec<BesideSolve>,
    cache: SliceCache,
    /// The results, in the order of the plan.
    segments: Vec<Result<SolvedSegment, PcbImportError>>,
    lumped: Vec<Result<SolvedLumped, PcbImportError>>,
}

/// One thing to solve.
#[derive(Clone, Copy)]
enum Step<'a> {
    Cut(&'a CrossSectionPlan),
    Via(&'a ViaJumpPlan),
    /// One of [`TracePlan::lumped`].
    Lumped(usize),
}

impl TraceAnalysis {
    /// Finds the path of `net`, without solving anything yet.
    pub fn single_ended(
        board: Arc<PcbBoard>,
        net: &str,
        config: &CrossSectionConfig,
    ) -> Result<Self, PcbImportError> {
        Ok(Self::new(TracePlan::single_ended(board, net, config)?))
    }

    /// Finds the path of the pair `(net_p, net_n)`, without solving anything yet.
    pub fn differential(
        board: Arc<PcbBoard>,
        net_p: &str,
        net_n: &str,
        config: &CrossSectionConfig,
    ) -> Result<Self, PcbImportError> {
        Ok(Self::new(TracePlan::differential(board, net_p, net_n, config)?))
    }

    /// The profile of `plan`, without solving anything yet.
    pub fn new(plan: TracePlan) -> Self {
        Self {
            via_solve: None,
            via_coupling: None,
            cut_solve: None,
            beside: plan.lumped.iter().map(|_| BesideSolve::Waiting).collect(),
            cache: SliceCache::new(),
            segments: Vec::new(),
            lumped: Vec::new(),
            plan: Arc::new(plan),
        }
    }

    pub fn plan(&self) -> &TracePlan {
        &self.plan
    }

    /// The cuts and vias that have no result yet, in the order of the path, which is that of solving them.
    pub fn waiting(&self) -> &[TraceSegment] {
        &self.plan.segments[self.segments.len()..]
    }

    /// The pads, branches and gaps, and whether they are solved. They come last, or for pads at the same time as the
    /// cuts and vias.
    pub fn beside(&self) -> impl Iterator<Item = (&LumpedPlan, bool)> {
        self.plan.lumped.iter().zip(self.beside.iter().map(BesideSolve::is_solved))
    }

    /// The results so far. The cuts and vias are those from port 1 up to [`Self::waiting`]. A cut over a gap in the
    /// plane has the impedance without the detour until the gap is solved. The TDR and the S-parameters need the
    /// whole path, so they are empty, and so are the caveats and stubs.
    pub fn partial(&self) -> TraceProfileResults {
        let joined = Joined::new(&self.plan, &self.segments, &self.lumped);
        joined.expect("the pieces are solved in the order of the plan").partial()
    }

    /// How many things there are to solve.
    fn n_steps(&self) -> usize {
        self.plan.segments.len() + self.plan.lumped.len()
    }

    /// How many of them have their result.
    fn done(&self) -> usize {
        self.segments.len() + self.lumped.len()
    }

    /// The part that is done, from 0 to 1.
    pub fn progress(&self) -> f32 {
        // Those beside the path can be solved long before it is their turn
        let ahead = self.beside.iter().filter(|solve| matches!(solve, BesideSolve::Solved(_))).count();
        (self.done() + ahead) as f32 / self.n_steps().max(1) as f32
    }

    /// Solves everything that is left.
    pub fn run(mut self) -> Result<TraceProfileResults, PcbImportError> {
        let plan = self.plan.clone();
        for segment in &plan.segments[self.segments.len()..] {
            match plan.solve_segment(segment, &mut self.cache) {
                // Nothing can stand for a via
                Err(why) if matches!(segment, TraceSegment::ViaJump(_)) => return Err(why),
                solved => self.segments.push(solved),
            }
        }
        for lumped in &plan.lumped[self.lumped.len()..] {
            // Each gets the cuts of the path alone, so that its result doesn't depend on the others
            self.lumped.push(plan.solve_lumped(lumped, &mut self.cache.clone()));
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
        if self.segments.len() < self.plan.segments.len() {
            self.poll_beside(&on_progress);
        }
        let (mut n_cuts, plan) = (0, self.plan.clone());
        while let Some(step) = plan.step(self.done()) {
            match step {
                Step::Cut(cut) => {
                    n_cuts += 1;
                    let is_new = self.cut_solve.is_some();
                    let solved = if let Some(running) = &mut self.cut_solve {
                        let Some(solved) = running.poll() else {
                            return Ok(false);
                        };
                        self.cut_solve = None;
                        if let Ok(solved) = solved {
                            self.cache.insert(cut.signature.clone(), solved);
                        }
                        solved.map_err(PcbImportError::Electrostatic)
                    } else if let Some(solved) = self.cache.get(&cut.signature) {
                        Ok(*solved)
                    } else {
                        match plan.prepare_cut(cut) {
                            Ok(solve) => {
                                self.cut_solve = Some(solve.start(on_progress));
                                return Ok(false);
                            }
                            Err(why) => Err(why),
                        }
                    };
                    self.segments.push(solved.map(SolvedSegment::CrossSection));
                    if is_new || n_cuts >= MAX_CACHED_CUTS_PER_POLL {
                        on_progress();
                        return Ok(self.done() == self.n_steps());
                    }
                }
                Step::Via(via) => {
                    if let Some((_, running)) = &mut self.via_coupling {
                        let Some(pair_coupling_f) = running.poll() else {
                            return Ok(false);
                        };
                        if let Some((results, _)) = self.via_coupling.take() {
                            let solved = SolvedVia::new(results, pair_coupling_f);
                            self.segments.push(Ok(SolvedSegment::ViaJump(Box::new(solved))));
                        }
                        on_progress();
                        return Ok(self.done() == self.n_steps());
                    } else if let Some(running) = &mut self.via_solve {
                        let Some(results) = running.poll() else {
                            return Ok(false);
                        };
                        self.via_solve = None;
                        let results = results.map_err(PcbImportError::Via25d)?;
                        let (plan, via) = (self.plan.clone(), via.clone());
                        let coupling = Background::start(move || plan.via_coupling_f(&via), on_progress.clone());
                        self.via_coupling = Some((results, coupling));
                        on_progress();
                        return Ok(false);
                    } else {
                        let solve = via.model.prepare().map_err(PcbImportError::Via25d)?;
                        self.via_solve = Some(solve.start(on_progress));
                        return Ok(false);
                    }
                }
                Step::Lumped(index) => {
                    self.poll_beside(&on_progress);
                    let solve = &mut self.beside[index];
                    match std::mem::replace(solve, BesideSolve::Recorded) {
                        BesideSolve::Solved(solved) => self.lumped.push(solved),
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
        let is_path_solved = self.segments.len() >= self.plan.segments.len();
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
            // Pads don't use the cache. The others get that of the whole path, so that their results don't depend on
            // when they start. In the browser it would hold up the path
            let is_pad = self.plan.lumped[i].kind == LumpedKind::Pad;
            let can_start = is_path_solved || (is_pad && !cfg!(target_arch = "wasm32"));
            if can_start && matches!(self.beside[i], BesideSolve::Waiting) {
                let (plan, mut cache) = (self.plan.clone(), self.cache.clone());
                let solve = move || plan.solve_lumped(&plan.lumped[i], &mut cache);
                self.beside[i] = BesideSolve::Running(Background::start(solve, on_progress.clone()));
                n_running += 1;
            }
        }
    }

    /// The results, once [`Self::poll`] says that everything is done.
    pub fn finish(self) -> Result<TraceProfileResults, PcbImportError> {
        self.plan.cascade(&self.segments, &self.lumped)
    }
}

impl TracePlan {
    fn step(&self, index: usize) -> Option<Step<'_>> {
        match self.segments.get(index) {
            Some(TraceSegment::CrossSection(cut)) => Some(Step::Cut(cut)),
            Some(TraceSegment::ViaJump(via)) => Some(Step::Via(via)),
            None => {
                let index = index - self.segments.len();
                (index < self.lumped.len()).then_some(Step::Lumped(index))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use pcb_stackup::{CopperContent, StackupLayerKind};
    use via_25d::Via25dConfig;
    use via_design::{Backdrill, ViaSpan};

    use super::*;
    use crate::CopperFeature;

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
        let total_m = analysis.plan().total_length_m;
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
        let model = analysis.plan().via_jumps().next().unwrap().model.clone();
        (model, analysis.run().unwrap())
    }

    /// A blind via has no stub, and a backdrilled one a short one. Neither is like a through via.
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
        assert_eq!(planned[0].range_m()[0], 0.0);
        assert!(planned.windows(2).all(|pair| is_near(pair[0].range_m()[1], pair[1].range_m()[0], 1e-12)));
        assert!((planned.last().unwrap().range_m()[1] - analysis.partial().total_length_m).abs() < 1e-9);

        let count = |analysis: &TraceAnalysis| analysis.beside().filter(|(_, is_solved)| *is_solved).count();
        let (mut partials, mut n_solved) = (Vec::new(), vec![count(&analysis)]);
        assert!(analysis.beside().any(|(lumped, _)| lumped.kind == LumpedKind::PlaneGap) && n_solved == [0]);
        while !analysis.poll(|| ()).unwrap() {
            let partial = analysis.partial();
            let solved = partial.samples.len() + partial.via_jumps.len();
            assert_eq!(planned[solved..], *analysis.waiting());
            assert!(partial.tdr_by_distance_mm.is_empty());
            n_solved.push(count(&analysis));
            partials.push(partial);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(count(&analysis), analysis.beside().count());
        assert_eq!(analysis.progress(), 1.0);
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
