//! [`TraceAnalysis`] solves a [`TracePlan`] at once or bit by bit.
//!
//! @design(trace_impedance)

use std::collections::HashMap;

use job_pool::{Job, JobHandle, Shared, submit};
use pcb_import::PcbBoard;
use via_25d::{RunningVia25d, SolvedVia25d};

use crate::{
    cascade::Joined,
    config::ProfileConfig,
    cross_section::SliceCache,
    error::ImpedanceError,
    jobs::{ScoreCut, SolveCut, SolveLumped, SolveViaCoupling},
    plan::{LumpedKind, LumpedPlan, TracePlan, TraceSegment},
    results::TraceProfileResults,
    score::{CutScore, PlanScores},
    solved::{SolvedLumped, SolvedSegment, SolvedVia},
    via_plan::ViaJumpPlan,
};

/// Profiles a single-ended net across all its trace spans and via jumps.
pub fn analyze_trace_single_ended(
    board: &PcbBoard,
    net: &str,
    config: &ProfileConfig,
) -> Result<TraceProfileResults, ImpedanceError> {
    TraceAnalysis::single_ended(board.clone(), net, config)?.run()
}

/// Profiles a coupled differential pair `(net_p, net_n)` across its trace spans and via jumps.
pub fn analyze_trace_differential(
    board: &PcbBoard,
    net_p: &str,
    net_n: &str,
    config: &ProfileConfig,
) -> Result<TraceProfileResults, ImpedanceError> {
    TraceAnalysis::differential(board.clone(), net_p, net_n, config)?.run()
}

/// A job for a piece of the trace.
enum Piece<J: Job> {
    /// It needs the cuts of the whole path.
    Waiting,
    Running(JobHandle<J>),
    /// Nothing is left of it once [`TraceAnalysis`] has the result in its list.
    Solved(Option<Result<J::Output, ImpedanceError>>),
}

impl<J: Job<Error = ImpedanceError>> Piece<J> {
    fn start(job: J, on_done: impl FnOnce() + Send + 'static) -> Self {
        Self::Running(submit(job).on_done(on_done))
    }

    fn update(&mut self) {
        if let Self::Running(job) = self
            && let Some(result) = job.try_take()
        {
            *self = Self::Solved(Some(result.map_err(ImpedanceError::from)));
        }
    }

    fn is_solved(&self) -> bool {
        matches!(self, Self::Solved(_))
    }

    fn take(&mut self) -> Option<Result<J::Output, ImpedanceError>> {
        if let Self::Solved(result) = self { result.take() } else { None }
    }
}

/// The jobs for a via of the trace.
struct ViaPiece {
    /// `None` once it is solved.
    running: Option<RunningVia25d>,
    solved: Option<Result<SolvedVia25d, ImpedanceError>>,
    coupling: Piece<SolveViaCoupling>,
}

impl ViaPiece {
    fn start(
        plan: &Shared<TracePlan>,
        segment: usize,
        via: &ViaJumpPlan,
        on_progress: &(impl Fn() + Clone + Send + 'static),
    ) -> Self {
        let (running, solved) = match via.model.start(on_progress.clone()) {
            Ok(running) => (Some(running), None),
            Err(why) => (None, Some(Err(ImpedanceError::Via25d(why)))),
        };
        // A single trace has none
        let coupling = if plan.is_differential() {
            Piece::start(SolveViaCoupling { plan: plan.clone(), segment }, on_progress.clone())
        } else {
            Piece::Solved(Some(Ok([0.0; 2])))
        };
        Self { running, solved, coupling }
    }

    fn update(&mut self) {
        if let Some(solved) = self.running.as_mut().and_then(RunningVia25d::poll_solved) {
            self.running = None;
            self.solved = Some(solved.map_err(ImpedanceError::Via25d));
        }
        self.coupling.update();
    }

    fn is_solved(&self) -> bool {
        self.running.is_none() && self.coupling.is_solved()
    }

    /// Nothing is left of it after that.
    fn take(&mut self) -> Option<Result<SolvedVia, ImpedanceError>> {
        if !self.is_solved() {
            return None;
        }
        let (solved, coupling_f) = (self.solved.take()?, self.coupling.take()?);
        Some(solved.and_then(|solved| Ok(SolvedVia::new(solved, coupling_f?))))
    }
}

/// Where the result of one of [`TracePlan::segments`] comes from.
enum PathPiece {
    Cut(Piece<SolveCut>),
    /// It looks the same as this earlier one.
    SameAs(usize),
    Via(Box<ViaPiece>),
}

/// Gives everything beside the trace a score, to find what can be ignored.
struct Scoring {
    /// For each of [`TracePlan::segments`], which of [`Self::cuts`] looks like it.
    cut_of: Vec<Option<usize>>,
    cuts: Vec<Piece<ScoreCut>>,
    /// For each of [`TracePlan::lumped`].
    loads: Vec<Piece<SolveLumped>>,
}

impl Scoring {
    /// Whether `plan` needs it.
    fn is_due(plan: &TracePlan) -> bool {
        plan.features.setup.config.tolerance > 0.0 && plan.features.ignored.is_none()
    }

    fn start(plan: &Shared<TracePlan>, on_progress: &(impl Fn() + Clone + Send + 'static)) -> Self {
        let (mut first_of, mut cuts) = (HashMap::new(), Vec::new());
        let mut cut_of = |(segment, piece): (usize, &TraceSegment)| {
            let TraceSegment::CrossSection(cut) = piece else { return None };
            Some(*first_of.entry(cut.signature.clone()).or_insert_with(|| {
                cuts.push(Piece::start(ScoreCut { plan: plan.clone(), segment }, on_progress.clone()));
                cuts.len() - 1
            }))
        };
        let cut_of = plan.segments.iter().enumerate().map(&mut cut_of).collect();
        let load = |lumped| {
            Piece::start(SolveLumped { plan: plan.clone(), lumped, cuts: SliceCache::new() }, on_progress.clone())
        };
        Self { cut_of, cuts, loads: (0..plan.lumped.len()).map(load).collect() }
    }

    fn n_steps(&self) -> usize {
        self.cuts.len() + self.loads.len()
    }

    fn n_done(&self) -> usize {
        let cuts = self.cuts.iter().filter(|piece| piece.is_solved()).count();
        cuts + self.loads.iter().filter(|piece| piece.is_solved()).count()
    }

    /// The scores, once they are all there. Nothing is left of it after that.
    fn poll(&mut self, plan: &TracePlan) -> Option<PlanScores> {
        self.cuts.iter_mut().for_each(Piece::update);
        self.loads.iter_mut().for_each(Piece::update);
        if self.n_done() < self.n_steps() {
            return None;
        }
        // A cut that can't be solved keeps all of its copper
        let scores: Vec<Option<CutScore>> = self.cuts.iter_mut().map(|piece| piece.take()?.ok()).collect();
        let cuts = self.cut_of.iter().map(|cut| scores[(*cut)?].clone()).collect();
        let loads: Vec<_> = self.loads.iter_mut().filter_map(Piece::take).collect();
        Some(plan.scores_of(cuts, &loads))
    }
}

/// The profile of a trace or pair while it is being solved. [`Self::run`] solves it all, and [`Self::poll`] gives the
/// results as they come, for a user interface. Dropping it stops what is left.
///
/// Every piece has its own jobs on the [`job_pool`], and they can finish in any order. The results are the same as
/// one after the other. Cuts, vias and pads need nothing from each other. Branches and gaps use the cuts of the whole
/// path, so they come after it.
///
/// With a [tolerance](pcb_features::TraceConfig::tolerance), what can be ignored is found before all that. [`Self::plan`] is
/// then another one, without it.
pub struct TraceAnalysis {
    plan: Shared<TracePlan>,
    /// While it looks for what can be ignored.
    scoring: Option<Scoring>,
    /// How many scores there are, once they are done.
    n_scored: usize,
    /// Cuts that are solved already, as the scores needed them.
    known: SliceCache,
    /// For each of [`TracePlan::segments`]. Empty before the first [`Self::poll`].
    path: Vec<PathPiece>,
    /// For each of [`TracePlan::lumped`].
    beside: Vec<Piece<SolveLumped>>,
    /// The results, in the order of the plan and without a gap.
    segments: Vec<Result<SolvedSegment, ImpedanceError>>,
    lumped: Vec<Result<SolvedLumped, ImpedanceError>>,
}

impl TraceAnalysis {
    /// Finds the path of `net`, without solving anything yet.
    pub fn single_ended(
        board: impl Into<Shared<PcbBoard>>,
        net: &str,
        config: &ProfileConfig,
    ) -> Result<Self, ImpedanceError> {
        Ok(Self::new(TracePlan::single_ended(board, net, config)?))
    }

    /// Finds the path of the pair `(net_p, net_n)`, without solving anything yet.
    pub fn differential(
        board: impl Into<Shared<PcbBoard>>,
        net_p: &str,
        net_n: &str,
        config: &ProfileConfig,
    ) -> Result<Self, ImpedanceError> {
        Ok(Self::new(TracePlan::differential(board, net_p, net_n, config)?))
    }

    /// The profile of `plan`, without solving anything yet.
    pub fn new(plan: TracePlan) -> Self {
        Self {
            path: Vec::new(),
            beside: plan.lumped.iter().map(|_| Piece::Waiting).collect(),
            segments: Vec::new(),
            lumped: Vec::new(),
            scoring: None,
            n_scored: 0,
            known: SliceCache::new(),
            plan: Shared::new(plan),
        }
    }

    pub fn plan(&self) -> &TracePlan {
        &self.plan
    }

    /// The cuts and vias from the first one that has no result yet, in the order of the path.
    pub fn waiting(&self) -> &[TraceSegment] {
        &self.plan.segments[self.segments.len()..]
    }

    /// The pads, branches and gaps, and whether they are solved. Pads are solved at the
    /// same time as the cuts and vias, and the others after them.
    pub fn beside(&self) -> impl Iterator<Item = (&LumpedPlan, bool)> {
        self.plan.lumped.iter().zip(self.beside.iter().map(Piece::is_solved))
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
        let n_scores = self.scoring.as_ref().map_or(self.n_scored, Scoring::n_steps);
        n_scores + self.plan.segments.len() + self.plan.lumped.len()
    }

    /// Goes on with the plan without what `scores` found to be small.
    fn ignore_small(&mut self, scores: &PlanScores) -> Result<(), ImpedanceError> {
        let simple = self.plan.ignoring(self.plan.small_ones(scores))?;
        self.known = self.plan.cuts_solved_by(scores, &simple);
        self.beside = simple.lumped.iter().map(|_| Piece::Waiting).collect();
        self.plan = Shared::new(simple);
        Ok(())
    }

    /// The part that is done, from 0 to 1.
    pub fn progress(&self) -> f32 {
        let solved_ahead = self.path.iter().skip(self.segments.len()).filter(|piece| match piece {
            PathPiece::Cut(cut) => cut.is_solved(),
            PathPiece::Via(via) => via.is_solved(),
            PathPiece::SameAs(_) => false,
        });
        let beside = self.beside.iter().filter(|piece| piece.is_solved());
        let scored = self.scoring.as_ref().map_or(self.n_scored, Scoring::n_done);
        let done = scored + self.segments.len() + solved_ahead.count() + beside.count();
        done as f32 / self.n_steps().max(1) as f32
    }

    /// Solves everything that is left on the [`job_pool`], and waits for it. A job must not wait for others, so it
    /// calls [`Self::run_here`]. So does the browser, where nothing can wait.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(mut self) -> Result<TraceProfileResults, ImpedanceError> {
        let (sender, receiver) = std::sync::mpsc::channel();
        let on_progress = move || {
            // Nobody listens any more after an error
            let _ = sender.send(());
        };
        while !self.poll(on_progress.clone())? {
            let _ = receiver.recv();
        }
        self.finish()
    }

    #[cfg(target_arch = "wasm32")]
    pub fn run(self) -> Result<TraceProfileResults, ImpedanceError> {
        self.run_here()
    }

    /// Solves everything on this thread, one after the other.
    pub fn run_here(mut self) -> Result<TraceProfileResults, ImpedanceError> {
        if Scoring::is_due(&self.plan) {
            let scores = self.plan.score();
            self.ignore_small(&scores)?;
        }
        let (plan, mut cuts) = (self.plan.clone(), self.known.clone());
        self.segments.clear();
        self.lumped.clear();
        for segment in &plan.segments {
            let solved = plan.solve_segment(segment, &mut cuts);
            self.push_segment(solved)?;
        }
        for lumped in &plan.lumped {
            // Each gets the cuts of the path alone, so that its result doesn't depend on the others
            self.lumped.push(plan.solve_lumped(lumped, &mut cuts.clone()));
        }
        self.finish()
    }

    /// Takes the results that are there, and hands out what can be solved now. Never blocks. Returns whether
    /// everything is done, for [`Self::finish`]. `on_progress` is called when it is worth polling again.
    ///
    /// A gap changes the impedance of the cuts over it, which is that without the detour until then.
    pub fn poll(&mut self, on_progress: impl Fn() + Clone + Send + 'static) -> Result<bool, ImpedanceError> {
        if Scoring::is_due(&self.plan) {
            let scoring = self.scoring.get_or_insert_with(|| Scoring::start(&self.plan, &on_progress));
            let Some(scores) = scoring.poll(&self.plan) else { return Ok(false) };
            self.n_scored = scoring.n_steps();
            self.scoring = None;
            self.ignore_small(&scores)?;
        }
        if self.path.is_empty() {
            self.start_path(&on_progress);
        }
        for piece in &mut self.path {
            match piece {
                PathPiece::Cut(cut) => cut.update(),
                PathPiece::Via(via) => via.update(),
                PathPiece::SameAs(_) => {}
            }
        }
        while let Some(piece) = self.path.get_mut(self.segments.len()) {
            let solved = match piece {
                PathPiece::Cut(cut) => cut.take().map(|solved| solved.map(SolvedSegment::CrossSection)),
                PathPiece::Via(via) => via.take().map(|solved| solved.map(|via| SolvedSegment::ViaJump(Box::new(via)))),
                PathPiece::SameAs(earlier) => Some(self.segments[*earlier].clone()),
            };
            let Some(solved) = solved else { break };
            self.push_segment(solved)?;
        }
        if self.segments.len() == self.plan.segments.len() {
            self.start_beside(&on_progress);
        }
        for piece in &mut self.beside {
            piece.update();
        }
        while let Some(solved) = self.beside.get_mut(self.lumped.len()).and_then(Piece::take) {
            self.lumped.push(solved);
        }
        Ok(self.segments.len() == self.plan.segments.len() && self.lumped.len() == self.plan.lumped.len())
    }

    fn push_segment(&mut self, solved: Result<SolvedSegment, ImpedanceError>) -> Result<(), ImpedanceError> {
        // A cut without a result has its neighbour's, but nothing can stand for a via
        if let (Err(why), TraceSegment::ViaJump(_)) = (&solved, &self.plan.segments[self.segments.len()]) {
            return Err(why.clone());
        }
        self.segments.push(solved);
        Ok(())
    }

    /// Hands out everything that doesn't need the cuts of the path.
    fn start_path(&mut self, on_progress: &(impl Fn() + Clone + Send + 'static)) {
        let mut first_of = HashMap::new();
        for (i, segment) in self.plan.segments.iter().enumerate() {
            let plan = self.plan.clone();
            self.path.push(match segment {
                TraceSegment::ViaJump(via) => {
                    PathPiece::Via(Box::new(ViaPiece::start(&plan, i, via, on_progress)))
                }
                TraceSegment::CrossSection(cut) => match first_of.get(&cut.signature) {
                    Some(&earlier) => PathPiece::SameAs(earlier),
                    None => {
                        first_of.insert(&cut.signature, i);
                        PathPiece::Cut(match self.known.get(&cut.signature) {
                            Some(solved) => Piece::Solved(Some(Ok(*solved))),
                            None => Piece::start(SolveCut { plan, segment: i }, on_progress.clone()),
                        })
                    }
                },
            });
        }
        for (i, piece) in self.beside.iter_mut().enumerate() {
            if self.plan.lumped[i].kind == LumpedKind::Pad {
                let job = SolveLumped { plan: self.plan.clone(), lumped: i, cuts: SliceCache::new() };
                *piece = Piece::start(job, on_progress.clone());
            }
        }
    }

    /// Hands out the branches and gaps, once the path is solved.
    fn start_beside(&mut self, on_progress: &(impl Fn() + Clone + Send + 'static)) {
        if !self.beside.iter().any(|piece| matches!(piece, Piece::Waiting)) {
            return;
        }
        let solved = self.plan.segments.iter().zip(&self.segments);
        let cuts: SliceCache = solved
            .filter_map(|pair| match pair {
                (TraceSegment::CrossSection(cut), Ok(SolvedSegment::CrossSection(solved))) => {
                    Some((cut.signature.clone(), *solved))
                }
                _ => None,
            })
            .collect();
        for (i, piece) in self.beside.iter_mut().enumerate() {
            if matches!(piece, Piece::Waiting) {
                let job = SolveLumped { plan: self.plan.clone(), lumped: i, cuts: cuts.clone() };
                *piece = Piece::start(job, on_progress.clone());
            }
        }
    }

    /// The results, once [`Self::poll`] says that everything is done.
    pub fn finish(self) -> Result<TraceProfileResults, ImpedanceError> {
        self.results()
    }

    /// See [`Self::finish`].
    pub fn results(&self) -> Result<TraceProfileResults, ImpedanceError> {
        self.plan.cascade(&self.segments, &self.lumped)
    }
}

#[cfg(test)]
mod tests {
    use pcb_stackup::{CopperContent, StackupLayerKind};
    use via_25d::Via25dConfig;
    use via_design::{Backdrill, ViaSpan};

    use super::*;
    use std::sync::Arc;

    use crate::{SectionPart, SliceResult};
    use pcb_features::{FeatureError, TraceConfig};
    use pcb_import::{CopperFeature, CopperShape, Polarity, PortSpec};

    /// The gap of the demo is found, and the antipad of its via isn't one. If the gap goes right across the board,
    /// it says so.
    #[test]
    fn a_gap_is_solved_if_it_has_an_end() {
        let profile = |board: &PcbBoard| {
            analyze_trace_single_ended(board, "SIG1", &ProfileConfig::default()).unwrap()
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
            .map(|pos| PortSpec::SingleEnded {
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
            let config = ProfileConfig::with_step(2.0e-3);
            let results = analyze_trace_differential(&board, nets[0], nets[1], &config).unwrap();
            results.via_jumps[0].pair_coupling_f
        };
        let board = PcbBoard::demo_4layer_differential();
        let nets = ["USB_DP", "USB_DN"];
        let drawn = coupling_f(board.clone(), nets);
        let mut smaller = board;
        for feat in smaller.layers.iter_mut().flat_map(|layer| &mut layer.features) {
            let is_of_pair = feat.net.as_deref().is_some_and(|net| nets.contains(&net));
            if let CopperShape::Circle { radius_m, .. } = &mut feat.shape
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
        let single = analyze_trace_single_ended(&single, "SIG1", &ProfileConfig::default()).unwrap();
        assert_eq!(single.via_jumps[0].pair_coupling_f, [0.0; 2]);
    }

    /// The planes keep the two pads of a pair apart, less so the more they are open there. The vias are 0.8 mm apart.
    #[test]
    fn a_pair_couples_more_the_more_its_planes_are_open() {
        let coupling_f = |antipad_radius_m: f64, is_slot: bool| {
            let mut board = PcbBoard::demo_4layer_differential();
            for layer in board.layers.iter_mut().filter(|layer| [2, 4].contains(&layer.stackup_row)) {
                for feat in &mut layer.features {
                    if let CopperShape::Circle { radius_m, .. } = &mut feat.shape {
                        *radius_m = antipad_radius_m;
                    }
                }
                if is_slot {
                    let (p, n) = ([10.0e-3, 0.4e-3], [10.0e-3, -0.4e-3]);
                    let mut slot = CopperFeature::trace_segment(p, n, 2.0 * antipad_radius_m, "");
                    (slot.polarity, slot.net) = (Polarity::Clear, None);
                    layer.features.push(slot);
                }
            }
            let config = ProfileConfig::with_step(2.0e-3);
            let plan = TracePlan::differential(Arc::new(board), "USB_DP", "USB_DN", &config).unwrap();
            let [entry, _] = plan.via_coupling_f(plan.via_jumps().next().unwrap());
            entry
        };
        let all = [(0.0, false), (0.3e-3, false), (0.38e-3, false), (0.42e-3, false), (0.38e-3, true), (3.0e-3, true)]
            .map(|(radius_m, is_slot)| coupling_f(radius_m, is_slot));
        let [closed, wide_strip, thin_strip, merged, slot, open] = all;
        assert!([closed, wide_strip, thin_strip, merged, open].is_sorted() && thin_strip < slot && slot < open, "{all:?}");
        let share = |c: f64| (c - closed) / (open - closed);
        // Solving the pads together with the outline of the plane gives these
        for (c, expected) in [(wide_strip, 0.04), (thin_strip, 0.13), (merged, 0.24), (slot, 0.35)] {
            assert!((share(c) - expected).abs() < 0.12, "{} instead of {expected}: {all:?}", share(c));
        }
    }

    /// An open branch is a short where it is a quarter of a wave long.
    #[test]
    fn a_branch_is_an_open_stub() {
        let board = board_with_a_branch();
        let with = analyze_trace_single_ended(&board, "SIG1", &ProfileConfig::default()).unwrap();
        let [stub] = with.stubs.as_slice() else { panic!("{:?}", with.stubs) };
        assert!((stub.distance_m - 10e-3).abs() < 0.02e-3 && (stub.length_m - 4.9e-3).abs() < 0.1e-3, "{stub:?}");
        let line = &with.samples[0];
        let expected_f = stub.length_m / (line.primary_z_ohms() * line.vp_m_s);
        assert!((stub.capacitance_f / expected_f - 1.0).abs() < 0.03, "{stub:?} {expected_f:e}");

        let quarter_wave_hz = line.vp_m_s / (4.0 * stub.length_m);
        let through = with.freqs_hz.iter().zip(&with.s21).filter(|(f, _)| **f < 1.5 * quarter_wave_hz);
        let (notch_hz, lowest) = through.min_by(|a, b| a.1.norm().total_cmp(&b.1.norm())).unwrap();
        assert!((notch_hz / quarter_wave_hz - 1.0).abs() < 0.05 && lowest.norm() < 0.1, "{notch_hz:e} {lowest}");

        let config = ProfileConfig {
            trace: TraceConfig { branches: false, ..Default::default() },
            ..Default::default()
        };
        let without = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        assert!(without.stubs.is_empty() && without.s21.iter().all(|s| s.norm() > 0.5));
        let says = |results: &TraceProfileResults, what: &str| results.caveats.iter().any(|c| c.contains(what));
        assert!(says(&with, "count as open") && says(&without, "without 5.0 mm of branches"), "{:?}", with.caveats);
    }

    #[test]
    fn a_stub_stays_where_it_is_and_changes_no_length() {
        let board = board_with_a_branch();
        let analysis = TraceAnalysis::single_ended(Arc::new(board), "SIG1", &ProfileConfig::default()).unwrap();
        let total_m = analysis.plan().total_length_m;
        let results = analysis.run().unwrap();
        let end = results.tdr.overall.as_ref().unwrap().end_s;
        let trace_s: f64 = results.samples.iter().map(|s| 2.0 * s.length_m / s.vp_m_s).sum();
        assert!((total_m - 20e-3).abs() < 1e-9 && (end / trace_s - 1.0).abs() < 1e-6, "{end:e} {trace_s:e}");
    }

    #[test]
    fn profiles_demo_single_ended_trace_with_cutout_and_via_jump() {
        let board = PcbBoard::demo_4layer_single_ended();
        let cfg = ProfileConfig::default();
        let res = analyze_trace_single_ended(&board, "SIG1", &cfg).expect("analyze SIG1");
        assert!(!res.samples.is_empty());
        assert_eq!(res.via_jumps.len(), 1);
        assert!((res.via_jumps[0].antipad_diameter_m - 1.1e-3).abs() < 2e-5);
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
        let cfg = ProfileConfig::default();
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
        // 2 of 20.8 mm are at 138 ohms, and the rest at about 51.6
        let mean = res.mean_ohms();
        assert!(is_near(mean, 51.6 + (138.0 - 51.6) * 2.0 / 20.8, 1.5), "{mean}");
        assert_eq!((res.share_near(mean, 0.0), res.share_near(mean, 2.0)), (0.0, 1.0));
    }

    #[test]
    fn polling_gives_the_same_profile_as_running() {
        let board = Arc::new(PcbBoard::demo_4layer_differential());
        let cfg = ProfileConfig::with_step(2.0e-3);
        let new = || TraceAnalysis::differential(board.clone(), "USB_DP", "USB_DN", &cfg).unwrap();
        let expected = new().run_here().unwrap();
        let mut polled = new();
        while !polled.poll(|| ()).unwrap() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(polled.progress(), 1.0);
        let res = polled.finish().unwrap();
        assert_eq!(res.samples, expected.samples);
        assert_eq!(res.via_jumps, expected.via_jumps);
        assert_eq!(res.tdr, expected.tdr);
        assert_eq!(new().run().unwrap().tdr, expected.tdr);
    }

    /// A Web Worker gets the board, the plan and the pieces as bytes, and gives its results back like that.
    #[test]
    fn what_goes_to_a_web_worker_and_back_stays_the_same() {
        use job_pool::copy_through_bytes;

        for (board, pair) in [
            (PcbBoard::demo_4layer_single_ended(), false),
            (PcbBoard::demo_4layer_differential(), true),
            (board_with_a_branch(), false),
        ] {
            assert_eq!(copy_through_bytes(&board).unwrap(), board);
            let config = ProfileConfig::with_step(2.0e-3);
            let plan = if pair {
                TracePlan::differential(board, "USB_DP", "USB_DN", &config)
            } else {
                TracePlan::single_ended(board, "SIG1", &config)
            };
            let plan = plan.unwrap();
            let sent = copy_through_bytes(&plan).unwrap();
            assert_eq!(format!("{sent:?}"), format!("{plan:?}"));

            let mut cuts = SliceCache::new();
            let segments: Vec<_> = sent
                .segments
                .iter()
                .map(|segment| match sent.solve_segment(segment, &mut cuts).unwrap() {
                    SolvedSegment::CrossSection(cut) => SolvedSegment::CrossSection(copy_through_bytes(&cut).unwrap()),
                    SolvedSegment::ViaJump(via) => SolvedSegment::ViaJump(copy_through_bytes(&via).unwrap()),
                })
                .map(Ok)
                .collect();
            let cuts = copy_through_bytes(&cuts).unwrap();
            let lumped: Vec<_> = sent
                .lumped
                .iter()
                .map(|lumped| Ok(copy_through_bytes(&sent.solve_lumped(lumped, &mut cuts.clone()).unwrap()).unwrap()))
                .collect();
            let results = plan.cascade(&segments, &lumped).unwrap();
            let expected = TraceAnalysis::new(plan).run_here().unwrap();
            assert_eq!((results.tdr, results.s21), (expected.tdr, expected.s21));
        }
        let error = ImpedanceError::Electrostatic("it has no nets".into());
        assert_eq!(copy_through_bytes(&error), Ok(error));
    }

    /// A pair without a partner beside it has no cross-section, and a crash is an error like any other.
    #[test]
    fn a_job_that_fails_says_why() {
        let board = Shared::new(PcbBoard::demo_4layer_single_ended());
        let plan = |net: &str| {
            let config = ProfileConfig::default();
            submit(crate::PlanTrace { board: board.clone(), nets: vec![net.to_owned()], config }).wait()
        };
        let why = ImpedanceError::from(plan("NOTHING").unwrap_err());
        assert!(matches!(why, ImpedanceError::Features(FeatureError::PathNotFound(_))), "{why}");
        let plan = Shared::new(plan("SIG1").unwrap());
        let crashed = submit(SolveCut { plan, segment: usize::MAX }).wait().unwrap_err();
        assert!(matches!(ImpedanceError::from(crashed), ImpedanceError::Job(_)));
    }

    /// CAD tools draw a pad on every layer, also inside the antipads. That lowered the dip at the vias of a real
    /// board by 5 to 7 ohms.
    #[test]
    fn pads_inside_the_antipads_load_the_via() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let (bare, without) = via_and_profile(board.clone());
        assert!(!bare.via.has_pad(2) && !bare.via.has_pad(4));
        let center = without.via_jumps[0].center;
        for layer in board.layers.iter_mut().filter(|layer| [2, 4].contains(&layer.stackup_row)) {
            layer.features.push(CopperFeature::round_pad(center, without.via_jumps[0].pad_diameter_m, Some("SIG1".into())));
        }
        let (padded, with) = via_and_profile(board);
        assert!(padded.via.has_pad(2) && padded.via.has_pad(4));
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
        let cfg = ProfileConfig::with_step(2.0e-3);
        let analysis = TraceAnalysis::single_ended(Arc::new(board), "SIG1", &cfg).unwrap();
        let model = analysis.plan().via_jumps().next().unwrap().model.clone();
        (model, analysis.run().unwrap())
    }

    /// Traces have no loss yet, and only the few millimetres of the vias would have any.
    #[test]
    fn vias_have_no_loss_whatever_the_board_says() {
        let mut lossy = board_with_a_stub();
        lossy.stackup.layers =
            lossy.stackup.layers.into_iter().map(|layer| layer.with_loss_tangent(Some(0.02))).collect();
        let (plain, lossy) = (via_and_profile(board_with_a_stub()), via_and_profile(lossy));
        assert_eq!(plain.0, lossy.0);
        assert_eq!(plain.1.s21, lossy.1.s21);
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
        assert_eq!(blind.via.drill, ViaSpan::Layers { top: 0, bottom: 4 });

        let mut board = board_with_a_stub();
        board.drills[0].backdrill_to_layer = Some(4);
        let (backdrilled, backdrilled_res) = via_and_profile(board);
        assert_eq!(backdrilled.via.drill, ViaSpan::Through);
        assert_eq!(backdrilled.via.backdrill_bottom, Some(Backdrill::for_drill(backdrilled.via.drill_diameter_m)));

        let s21 = |res: &TraceProfileResults| res.s21.last().unwrap().norm();
        let [stub, none, short] = [&through_res, &blind_res, &backdrilled_res].map(s21);
        assert!(1.2 * stub < none.min(short), "{stub:.3} {none:.3} {short:.3}");
    }

    #[test]
    fn a_pair_needs_two_nets() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = ProfileConfig::default();
        assert!(analyze_trace_differential(&board, "USB_DP", "USB_DP", &cfg).is_err());
    }

    #[test]
    fn profiles_demo_differential_pair_with_via_jump() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = ProfileConfig::default();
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
        let config = ProfileConfig::with_step(1.0e-3);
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
