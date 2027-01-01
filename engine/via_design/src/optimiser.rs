//! Joint TDR optimiser for vias, for the results of any solver: tunes both traces and the whole via body together.
//!
//! Each run returns a full TDR curve, so the traces and the via are fitted at once instead of
//! one after another or through a single scalar. How it works, how it differs between solvers and kinds of via,
//! and how to extend it: @design(analysis/via_tuning). Keep that page in step with this file.
//! The fit of the via body is in `fit.rs`. `via_25d` and `via_3d` run it on their solvers.

mod fit;

use serde::{Deserialize, Serialize};

use crate::{
    config::{FeedEnd, TraceWidth, ViaConfig},
    measurements::{ViaMeasurements, ViaSolver},
    results::{ViaResults, s11_limit_ghz},
    search::ViaSearchParam,
};
use fit::{ANTIPAD_TO_ROD_M, FitPoint, Jacobian, MAX_STALLS, MAX_STEP, TdrFit, dot};
pub use fit::{ViaOptimiseStatus, ViaOptimiseVar};

/// Relative error of the line impedance below which the trace is left alone.
const FEED_DEADBAND: f64 = 0.0075;

/// What a run of a solver is worth. The sizes depend on how much its results change by chance, when a design moves by a
/// fraction of a cell.
///
/// @design(analysis/via_tuning#in-2-5d-and-in-3d)
struct RunRules {
    /// Relative parameter change of a probe run, large enough to stand clear of that noise.
    probe: f64,
    /// Steps below this relative size are within that noise and end the optimisation.
    min_step: f64,
    /// Relative score improvement below which a refinement counts as stalled.
    min_gain: f64,
    /// A run takes seconds to minutes, so none may be wasted: the core's 2D model sizes the probes, and after a step
    /// that didn't help all others stay shorter than it. Otherwise steps grow again after one that helped.
    is_slow: bool,
}

impl RunRules {
    fn of(solver: ViaSolver) -> Self {
        match solver {
            ViaSolver::Cuts25d => Self { probe: 0.08, min_step: 0.01, min_gain: 0.03, is_slow: false },
            ViaSolver::Fdtd3d => Self { probe: 0.1, min_step: 0.015, min_gain: 0.05, is_slow: true },
        }
    }
}

/// Results of a solver that [`ViaOptimiser`] can work with.
pub trait OptimisedResults {
    /// `config` is the via that was solved.
    fn measurements<'a>(&'a self, config: &'a ViaConfig) -> ViaMeasurements<'a>;
}

impl OptimisedResults for ViaResults {
    fn measurements<'a>(&'a self, config: &'a ViaConfig) -> ViaMeasurements<'a> {
        self.measurements(config)
    }
}

/// What [`ViaOptimiser`] tunes and when it stops.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaOptimiseSpec {
    /// What the designs are solved with. Only 3D has a warm start and a confirmation run.
    pub solver: ViaSolver,
    /// Impedance wanted along the whole path (`Z0` or `Z_diff`); also becomes `port_ohms`.
    pub target_ohms: f64,
    /// Trace parameters to tune: of [`Self::feed_params`], at most one for each trace. The others keep their value.
    pub feed: Vec<ViaOptimiseVar>,
    /// Via body parameters to fit.
    pub body: Vec<ViaOptimiseVar>,
    /// Budget of tuning runs, not counting the original design and the confirmation run.
    pub max_runs: usize,
    /// Re-runs the best design once at this cell size (metres).
    pub confirm_resolution_m: Option<f64>,
}

impl ViaOptimiseSpec {
    /// The width at each port, tuned on its own.
    pub const TRACE_WIDTHS: [ViaSearchParam; 2] = [
        ViaSearchParam::TraceWidth(FeedEnd::Entry),
        ViaSearchParam::TraceWidth(FeedEnd::Exit),
    ];

    /// The gap between a pair's traces at each port, tuned on its own.
    pub const TRACE_GAPS: [ViaSearchParam; 2] = [
        ViaSearchParam::TraceGap(FeedEnd::Entry),
        ViaSearchParam::TraceGap(FeedEnd::Exit),
    ];

    /// Trace parameters of `config` that can be tuned, with whether each is by default. Width and gap
    /// of a trace both set its impedance, so only one of them can be tuned.
    pub fn feed_params(config: &ViaConfig) -> Vec<(ViaSearchParam, bool)> {
        let gaps = Self::TRACE_GAPS.into_iter().filter(|_| config.is_differential());
        Self::TRACE_WIDTHS.into_iter().map(|p| (p, true)).chain(gaps.map(|p| (p, false))).collect()
    }

    /// Via body parameters of `config` that can be fitted, with whether each is tuned by default.
    pub fn body_params(config: &ViaConfig) -> Vec<(ViaSearchParam, bool)> {
        fit::body_params(config)
    }

    /// Builds a spec tuning `feed` and `body`, with bounds derived from `config`'s clearances.
    pub fn new(
        solver: ViaSolver,
        config: &ViaConfig,
        target_ohms: f64,
        feed: &[ViaSearchParam],
        body: &[ViaSearchParam],
    ) -> Self {
        Self {
            solver,
            target_ohms,
            feed: feed
                .iter()
                .map(|&param| ViaOptimiseVar {
                    param,
                    bounds: config.param_bounds(param),
                })
                .collect(),
            body: fit::body_vars(config, body),
            max_runs: 10,
            confirm_resolution_m: (solver == ViaSolver::Fdtd3d && config.resolution_m >= 0.1e-3 - 1e-9)
                .then_some(0.5 * config.resolution_m),
        }
    }

    /// The recommended parameters for `config`, targeting its `port_ohms`.
    pub fn default_for(solver: ViaSolver, config: &ViaConfig) -> Self {
        let body = fit::default_body(config);
        Self::new(solver, config, config.port_ohms, &Self::TRACE_WIDTHS, &body)
    }

    /// Whether `config` has the size `param`, and it can be tuned.
    pub fn can_tune(config: &ViaConfig, param: ViaSearchParam) -> bool {
        let mut params = Self::feed_params(config).into_iter().chain(Self::body_params(config));
        params.any(|(known, _)| known == param)
    }

    /// Tunes one size of `config` and leaves the others, for its `port_ohms`. `None` if that size can't be tuned.
    /// The gap at the entry is tuned with that at the exit while it is the same for both, and so stays one size.
    ///
    /// @design(analysis/via_tuning#tuning-one-size)
    pub fn for_one(solver: ViaSolver, config: &ViaConfig, param: ViaSearchParam) -> Option<Self> {
        if !Self::can_tune(config, param) {
            return None;
        }
        let is_shared = param == Self::TRACE_GAPS[0] && config.exit_trace_gap_m.is_none();
        let (feed, body) = match param {
            _ if is_shared => (Self::TRACE_GAPS.to_vec(), vec![]),
            _ if param.trace_end().is_some() => (vec![param], vec![]),
            _ => (vec![], vec![param]),
        };
        let spec = Self::new(solver, config, config.port_ohms, &feed, &body);
        Some(Self { confirm_resolution_m: None, ..spec })
    }

    /// Whether designs differ in the heights of their dielectrics, which set the impedance of the traces too.
    pub fn moves_traces(&self) -> bool {
        self.body.iter().any(|v| matches!(v.param, ViaSearchParam::LayerThickness(_)))
    }

    /// Whether the trace at `end` is tuned.
    fn tunes_trace(&self, end: FeedEnd) -> bool {
        self.feed.iter().any(|v| v.param.trace_end() == Some(end))
    }

    /// Whether the original is followed by a guess from a faster model. 2.5D is that model.
    pub fn has_warm_start(&self) -> bool {
        self.solver == ViaSolver::Fdtd3d
    }

    /// Every stage in order, as far as it is known before anything has run.
    pub fn phases(&self) -> Vec<(ViaOptimiseStage, ViaOptimisePhase)> {
        let mut budget = self.max_runs.max(1);
        let mut out = vec![(ViaOptimiseStage::Original, ViaOptimisePhase::Waiting(1))];
        let probes = self.body.iter().map(|v| ViaOptimiseStage::Probe(v.param));
        let warm = self.has_warm_start().then_some(ViaOptimiseStage::WarmStart);
        for stage in warm.into_iter().chain(probes) {
            out.push((stage, ViaOptimisePhase::one_of(&mut budget)));
        }
        out.push((ViaOptimiseStage::Refine, ViaOptimisePhase::rest_of(budget)));
        if self.confirm_resolution_m.is_some() {
            out.push((ViaOptimiseStage::Confirm, ViaOptimisePhase::Waiting(1)));
        }
        out
    }
}

/// Why a run was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaOptimiseStage {
    /// The design the optimiser was started from, unchanged.
    Original,
    /// The original with its traces and via body matched by a faster model.
    WarmStart,
    Probe(ViaSearchParam),
    Refine,
    /// The best design again on a finer mesh. Never replaces the best design.
    Confirm,
}

impl ViaOptimiseStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::WarmStart => "Warm start",
            Self::Probe(param) => fit::probe_label(param),
            Self::Refine => "Refine",
            Self::Confirm => "Finer-mesh check",
        }
    }
}

/// Where a stage of a [`ViaOptimiser`] stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaOptimisePhase {
    /// Done, as this run of [`ViaOptimiser::points`].
    Run(usize),
    /// Being solved: it is [`ViaOptimiser::next_candidate`].
    Current,
    /// Still to come, in at most this many runs.
    Waiting(usize),
    /// Left out, for this reason.
    Skipped(&'static str),
}

impl ViaOptimisePhase {
    const RUN_LIMIT: Self = Self::Skipped("Run limit");

    /// One waiting run out of `budget`.
    fn one_of(budget: &mut usize) -> Self {
        if *budget == 0 {
            return Self::RUN_LIMIT;
        }
        *budget -= 1;
        Self::Waiting(1)
    }

    /// All that is left of `budget`.
    fn rest_of(budget: usize) -> Self {
        if budget == 0 { Self::RUN_LIMIT } else { Self::Waiting(budget) }
    }
}

/// Impedance errors of one run against the target.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaOptimiseMetrics {
    /// Median TDR level mid-way along the entry trace.
    pub entry_ohms: f64,
    /// Median TDR level mid-way along the exit trace.
    pub exit_ohms: f64,
    /// Core level: two-plane median where available, otherwise the TDR core section.
    pub core_ohms: Option<f64>,
    /// RMS of `Z - Z_target` across the via, including one TDR edge either side of it.
    pub via_rms_ohms: f64,
    /// Largest `|Z - Z_target|` over the same window.
    pub via_peak_ohms: f64,
    /// Highest `|S11|` (dB) below [`s11_limit_ghz`].
    pub worst_s11_db: Option<f64>,
    /// Lowest `|S21|` (dB) below [`s11_limit_ghz`].
    pub worst_s21_db: Option<f64>,
    /// What the optimiser minimises: RMS error of the via and the two traces combined.
    pub score_ohms: f64,
}

impl ViaOptimiseMetrics {
    /// Measured impedance of the trace at `end`.
    pub fn trace_ohms(&self, end: FeedEnd) -> f64 {
        match end {
            FeedEnd::Entry => self.entry_ohms,
            FeedEnd::Exit => self.exit_ohms,
        }
    }
}

/// One completed run, with its configuration and full results for inspection.
#[derive(Clone, Debug)]
pub struct ViaOptimisePoint<R = ViaResults> {
    pub stage: ViaOptimiseStage,
    pub config: ViaConfig,
    pub metrics: ViaOptimiseMetrics,
    pub results: R,
}

impl<R> ViaOptimisePoint<R> {
    /// Impedance of the trace at `end`. The exit trace is read through the via, and a via
    /// that loses energy between the planes shifts that reading by 10% or more. So where both
    /// traces are the same kind of line, the entry trace, read before the via, stands for both.
    fn line_ohms(&self, end: FeedEnd) -> f64 {
        if end == FeedEnd::Exit && self.config.feeds_are_alike() {
            let [entry, exit] = FeedEnd::ALL.map(|end| model_ohms(&self.config, end));
            if let (Ok(entry), Ok(exit)) = (entry, exit) {
                return self.metrics.entry_ohms * exit / entry;
            }
        }
        self.metrics.trace_ohms(end)
    }
}

/// What a run meant for the search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaOptimiseOutcome {
    /// The original design, which the other runs are compared with.
    Reference,
    /// Scored better than every design before it.
    NewBest,
    /// Scored no better than the best design before it.
    NoGain,
    /// Repeated the best design on a finer mesh; its score does not compete.
    MeshCheck,
}

/// Smallest `|S11|` advantage (dB) worth pointing out: less is within remeshing noise.
const S11_MARGIN_DB: f64 = 0.5;

/// Reduces a run to its metrics and the trace-corrected residual across the via.
fn measure(
    results: &ViaMeasurements<'_>,
    spec: &ViaOptimiseSpec,
) -> Result<(ViaOptimiseMetrics, Vec<f64>), String> {
    let (config, target) = (results.config, spec.target_ohms);
    let tdr = results
        .tdr
        .filter(|t| t.by_time_ps.len() >= 2)
        .ok_or("the run produced no TDR curve")?;
    let entry_ohms = (tdr.entry_trace_ohms)
        .filter(|z| z.is_finite())
        .ok_or("the TDR curve does not resolve the entry trace")?;
    let exit_ohms = (tdr.exit_trace_ohms)
        .filter(|z| z.is_finite())
        .ok_or("the TDR curve does not resolve the exit trace")?;
    let line_errors = [entry_ohms - target, exit_ohms - target];
    // A trace that keeps its width while its height is tuned is right only at the right height
    let is_fitted = |end| {
        let is_automatic = matches!(config.trace_width_setting(end), TraceWidth::AutoTargetOhms(_));
        spec.moves_traces() && !spec.tunes_trace(end) && !is_automatic
    };
    let own_errors = [
        if is_fitted(FeedEnd::Entry) { 0.0 } else { line_errors[0] },
        if is_fitted(FeedEnd::Exit) { 0.0 } else { line_errors[1] },
    ];
    let fit = TdrFit::new(config, &tdr.by_time_ps, own_errors, target)?;
    let core_ohms = results
        .via_impedance
        .and_then(|v| v.median_z0_ohms)
        .or(tdr.via_core_ohms)
        .filter(|z| z.is_finite());
    Ok((
        ViaOptimiseMetrics {
            entry_ohms,
            exit_ohms,
            core_ohms,
            via_rms_ohms: fit.via_rms_ohms,
            via_peak_ohms: fit.via_peak_ohms,
            worst_s11_db: results
                .sparams
                .and_then(|s| s.worst_s11_db_below(s11_limit_ghz(config))),
            worst_s21_db: results
                .sparams
                .and_then(|s| s.worst_s21_db_below(s11_limit_ghz(config))),
            score_ohms: (fit.via_rms_ohms)
                .hypot((0.5 * dot(&line_errors, &line_errors)).sqrt()),
        },
        fit.residual,
    ))
}

/// Textbook impedance of the trace at `end`. Always the formula, so its ratio to a measurement means
/// the same in every run.
fn model_ohms(config: &ViaConfig, end: FeedEnd) -> Result<f64, String> {
    Ok(config.formula_feed_line_analytics(end)?.0)
}

/// The trace that a parameter of [`ViaOptimiseSpec::feed`] sets.
fn end_of(param: ViaSearchParam) -> Result<FeedEnd, String> {
    param.trace_end().ok_or_else(|| "a saved run tunes a trace by something else".to_owned())
}

/// Where between `lo` and `hi` a condition that holds from some value on starts to hold. `None` if it can't be told.
fn bisect((mut lo, mut hi): (f64, f64), steps: usize, mut holds: impl FnMut(f64) -> Option<bool>) -> Option<f64> {
    for _ in 0..steps {
        let mid = (lo * hi).sqrt();
        if holds(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some((lo * hi).sqrt())
}

/// Finds the value of `param` in `bounds` giving a [`model_ohms`] of `z_ohms`. The impedance falls
/// with trace width and rises with trace gap.
fn solve_feed(
    config: &ViaConfig,
    param: ViaSearchParam,
    z_ohms: f64,
    bounds: (f64, f64),
) -> Result<f64, String> {
    let rising = matches!(param, ViaSearchParam::TraceGap(_));
    let end = end_of(param)?;
    let mut probe = config.clone();
    let (mut lo, mut hi) = bounds;
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        probe.set_param(param, mid);
        if (model_ohms(&probe, end)? < z_ohms) == rising {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// The first two runs of a [`ViaOptimiser`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FirstRuns {
    reference: ViaConfig,
    warm: Option<ViaConfig>,
}

/// Step-by-step optimiser: solve [`Self::next_candidate`], pass the results to
/// [`Self::record`], and repeat until [`Self::status`] is no longer running.
pub struct ViaOptimiser<R = ViaResults> {
    spec: ViaOptimiseSpec,
    points: Vec<ViaOptimisePoint<R>>,
    fits: Vec<FitPoint>,
    pending: Option<(ViaOptimiseStage, ViaConfig)>,
    /// The starting design as given, before the sizes of its traces were pinned.
    original: ViaConfig,
    /// Warm start still to be run; `None` when the original already is that design.
    warm: Option<ViaConfig>,
    has_warm_start: bool,
    /// Index of the run the pending candidate steps away from.
    origin: usize,
    best: Option<usize>,
    /// `best` as it stood after each run.
    best_history: Vec<Option<usize>>,
    jacobian: Jacobian,
    trust: f64,
    /// Refinements that gained less than [`RunRules::min_gain`]: all, or if a run is quick, since the last good one.
    stalls: usize,
    status: ViaOptimiseStatus,
    /// How the tuning ended, once it has: the status to report after the confirmation run.
    tuning_end: Option<ViaOptimiseStatus>,
}

impl<R: OptimisedResults> ViaOptimiser<R> {
    /// Validates `spec` and prepares the runs of `base` and its warm start (from the 2D models, if it has one),
    /// without solving anything. The first candidate is `base` itself, so results already at hand can be
    /// [recorded](Self::record) straight away.
    pub fn new(base: &ViaConfig, spec: ViaOptimiseSpec) -> Result<Self, String> {
        let mut this = Self::without_warm_start(base, spec)?;
        if this.spec.has_warm_start() {
            let warm = this.warm_start_2d(base)?;
            this.take_warm_start(warm);
        }
        Ok(this)
    }

    /// Checks `spec`, and has `base` as the only run so far. Solves nothing.
    pub fn without_warm_start(base: &ViaConfig, spec: ViaOptimiseSpec) -> Result<Self, String> {
        if !spec.target_ohms.is_finite() || spec.target_ohms <= 0.0 {
            return Err("target impedance must be finite and positive".to_owned());
        }
        if spec.feed.is_empty() && spec.body.is_empty() {
            return Err("choose at least one parameter to optimise".to_owned());
        }
        for (i, var) in spec.body.iter().enumerate() {
            let known = ViaOptimiseSpec::body_params(base)
                .iter()
                .any(|&(p, _)| p == var.param);
            if !known || spec.body[..i].iter().any(|v| v.param == var.param) {
                return Err(format!("{} cannot be tuned here", var.param.label(base)));
            }
        }
        for (i, var) in spec.feed.iter().enumerate() {
            let known = ViaOptimiseSpec::feed_params(base).iter().any(|&(p, _)| p == var.param);
            if !known || spec.feed[..i].iter().any(|v| v.param == var.param) {
                return Err(format!("{} cannot be tuned here", var.param.label(base)));
            }
            if let Some(other) = spec.feed[..i].iter().find(|v| v.param.trace_end() == var.param.trace_end()) {
                let [a, b] = [other.param, var.param].map(|p| p.symbol(base));
                return Err(format!("{a} and {b} set the same trace: tune one of them"));
            }
        }
        for var in spec.feed.iter().chain(&spec.body) {
            let (lo, hi) = var.bounds;
            if !(lo.is_finite() && hi.is_finite() && 0.0 < lo && lo < hi) {
                return Err(format!(
                    "{} bounds must satisfy 0 < min < max",
                    var.param.label(base)
                ));
            }
        }
        base.validate()?;

        // Pin the widths first, or automatic ones would be re-solved as the gap moves. They have to be as the height
        // of the trace moves, unless they are tuned.
        let mut original = base.clone();
        original.port_ohms = spec.target_ohms;
        let mut reference = original.clone();
        let pinned = |end, setting| {
            if spec.moves_traces() && !spec.tunes_trace(end) {
                Ok(setting)
            } else {
                base.trace_width_at(end).map(TraceWidth::FixedM)
            }
        };
        reference.trace_width = pinned(FeedEnd::Entry, base.trace_width)?;
        let exit = base.exit_trace_width.unwrap_or(base.trace_width);
        reference.exit_trace_width = Some(pinned(FeedEnd::Exit, exit)?);
        if spec.feed.iter().any(|v| matches!(v.param, ViaSearchParam::TraceGap(_))) {
            // Or the exit's gap would follow the entry's
            reference.exit_trace_gap_m = base.trace_gap_at(FeedEnd::Exit);
        }

        Ok(Self {
            spec,
            points: Vec::new(),
            fits: Vec::new(),
            pending: Some((ViaOptimiseStage::Original, reference)),
            original,
            warm: None,
            has_warm_start: false,
            origin: 0,
            best: None,
            best_history: Vec::new(),
            jacobian: Jacobian::default(),
            trust: MAX_STEP,
            stalls: 0,
            status: ViaOptimiseStatus::Running,
            tuning_end: None,
        })
    }

    /// The traces and the core at the target, from the 2D models.
    fn warm_start_2d(&self, base: &ViaConfig) -> Result<ViaConfig, String> {
        let mut start = self.reference().clone();
        for feed in &self.spec.feed {
            // Where the 2D solver has been over the original's trace, the formula is taken relative
            // to it, so a width already solved for the target stays.
            let end = end_of(feed.param)?;
            let solved = base.feed_line_analytics(end)?.0;
            let model = model_ohms(&start, end)? * self.spec.target_ohms / solved;
            let value = solve_feed(&start, feed.param, model, feed.bounds)?;
            start.set_param(feed.param, value);
        }
        let mut x = fit::body_values(&self.spec.body, &start);
        if let Some(scale) = self.solve_core_scale(&start, self.spec.target_ohms) {
            for i in self.core_params() {
                x[i] *= scale;
            }
        }
        let warm = fit::with_body(&self.spec.body, &start, &x);
        // A fixed neighbour can rule the 2D solution out; the starting geometry is then the best
        // valid guess.
        let warm = if warm.validate().is_ok() { warm } else { start };
        warm.validate()?;
        Ok(warm)
    }

    /// The original with the sizes of its traces pinned, until its results are recorded.
    fn reference(&self) -> &ViaConfig {
        self.pending.as_ref().map_or(&self.original, |(_, config)| config)
    }

    /// The design that a warm start is best worked out from: the one of the 2D models, or else the original.
    pub fn seed(&self) -> &ViaConfig {
        self.warm.as_ref().unwrap_or(&self.original)
    }

    /// Makes `warm` the run after the original. Left out if it is the same design.
    /// Where heights are tuned, its traces are fitted to have the impedance of those in [`Self::seed`].
    pub fn set_warm_start(&mut self, warm: ViaConfig) {
        let warm = self.with_traces_of(self.seed(), warm.clone()).unwrap_or(warm);
        self.take_warm_start(warm);
    }

    fn take_warm_start(&mut self, warm: ViaConfig) {
        let reference = self.reference();
        self.has_warm_start = self.spec.feed.iter().chain(&self.spec.body).any(|v| {
            match (reference.param_value(v.param), warm.param_value(v.param)) {
                (Some(from), Some(to)) => (to / from - 1.0).abs() >= self.rules().min_step,
                _ => true,
            }
        });
        self.warm = self.has_warm_start.then_some(warm);
    }

    /// What [`Self::from_first_runs`] needs, before anything is recorded.
    pub fn first_runs(&self) -> FirstRuns {
        FirstRuns { reference: self.reference().clone(), warm: self.warm.clone() }
    }

    /// The optimiser of `base` that gave `first` elsewhere, such as in a job.
    pub fn from_first_runs(base: &ViaConfig, spec: ViaOptimiseSpec, first: FirstRuns) -> Result<Self, String> {
        Ok(Self {
            pending: Some((ViaOptimiseStage::Original, first.reference)),
            has_warm_start: first.warm.is_some(),
            warm: first.warm,
            ..Self::without_warm_start(base, spec)?
        })
    }

    fn rules(&self) -> RunRules {
        RunRules::of(self.spec.solver)
    }

    pub fn spec(&self) -> &ViaOptimiseSpec {
        &self.spec
    }

    pub fn status(&self) -> &ViaOptimiseStatus {
        &self.status
    }

    pub fn is_running(&self) -> bool {
        self.status == ViaOptimiseStatus::Running
    }

    /// Completed runs, oldest first.
    pub fn points(&self) -> &[ViaOptimisePoint<R>] {
        &self.points
    }

    /// Index into [`Self::points`] of the best design so far.
    pub fn best_index(&self) -> Option<usize> {
        self.best
    }

    pub fn best(&self) -> Option<&ViaOptimisePoint<R>> {
        self.points.get(self.best?)
    }

    /// The best design known once run `index` was done.
    pub fn best_after(&self, index: usize) -> Option<usize> {
        *self.best_history.get(index)?
    }

    /// The best design run `index` had to beat.
    pub fn best_before(&self, index: usize) -> Option<usize> {
        self.best_after(index.checked_sub(1)?)
    }

    /// The run that run `index` (or the next candidate, for the number of runs so far) stepped away
    /// from. None for the original.
    pub fn origin_of(&self, index: usize) -> Option<usize> {
        (index > 0).then(|| self.best_before(index).unwrap_or(0))
    }

    /// Every stage in order: the runs made, the one being solved, what is still to come, and
    /// what was left out.
    pub fn phases(&self) -> Vec<(ViaOptimiseStage, ViaOptimisePhase)> {
        use {ViaOptimisePhase as Phase, ViaOptimiseStage as Stage};

        let unreached = |status: &ViaOptimiseStatus| match status {
            ViaOptimiseStatus::Running => None,
            ViaOptimiseStatus::Converged => Some(Phase::Skipped("Not needed")),
            ViaOptimiseStatus::RunLimit => Some(Phase::RUN_LIMIT),
            ViaOptimiseStatus::Stopped => Some(Phase::Skipped("Cancelled before it")),
            ViaOptimiseStatus::Failed(_) => Some(Phase::Skipped("Not reached")),
        };
        let tuning_over = unreached(self.tuning_end.as_ref().unwrap_or(&self.status));
        let pending = self.pending.as_ref().map(|(stage, _)| *stage);
        let current = |stage: Stage| (pending == Some(stage)).then_some(Phase::Current);
        let made = |stage: Stage| {
            let run = self.points.iter().position(|p| p.stage == stage);
            run.map(Phase::Run).or_else(|| current(stage))
        };

        // The original is not counted, the run going on is.
        let used = self.points.len() - usize::from(!self.points.is_empty())
            + usize::from(pending.is_some_and(|s| s != Stage::Original));
        let mut budget = self.spec.max_runs.max(1).saturating_sub(used);
        let mut out = vec![(Stage::Original, made(Stage::Original).unwrap_or(Phase::Waiting(1)))];

        if self.spec.has_warm_start() {
            let warm = made(Stage::WarmStart).unwrap_or_else(|| {
                if !self.has_warm_start {
                    return Phase::Skipped("Same as the original");
                }
                tuning_over.unwrap_or_else(|| Phase::one_of(&mut budget))
            });
            out.push((Stage::WarmStart, warm));
        }
        for (i, var) in self.spec.body.iter().enumerate() {
            let stage = Stage::Probe(var.param);
            let probe = made(stage).unwrap_or_else(|| {
                if i < self.jacobian.probed() {
                    return Phase::Skipped("No room to move");
                }
                tuning_over.unwrap_or_else(|| Phase::one_of(&mut budget))
            });
            out.push((stage, probe));
        }

        let refined = (0..self.points.len()).filter(|&i| self.points[i].stage == Stage::Refine);
        let mut refine: Vec<Phase> = refined.map(Phase::Run).collect();
        refine.extend(current(Stage::Refine));
        if refine.is_empty() || (tuning_over.is_none() && budget > 0) {
            refine.push(tuning_over.unwrap_or_else(|| Phase::rest_of(budget)));
        }
        out.extend(refine.into_iter().map(|phase| (Stage::Refine, phase)));

        if self.spec.confirm_resolution_m.is_some() {
            let confirm = made(Stage::Confirm).or_else(|| unreached(&self.status));
            out.push((Stage::Confirm, confirm.unwrap_or(Phase::Waiting(1))));
        }
        out
    }

    pub fn outcome(&self, index: usize) -> Option<ViaOptimiseOutcome> {
        Some(match self.points.get(index)?.stage {
            ViaOptimiseStage::Original => ViaOptimiseOutcome::Reference,
            ViaOptimiseStage::Confirm => ViaOptimiseOutcome::MeshCheck,
            _ if self.best_after(index) == Some(index) => ViaOptimiseOutcome::NewBest,
            _ => ViaOptimiseOutcome::NoGain,
        })
    }

    /// The tuned run whose worst `|S11|` clearly beats the best design's, if any: the optimiser
    /// only minimises the TDR error, so the two can disagree.
    pub fn better_s11_run(&self) -> Option<usize> {
        let limit = self.best()?.metrics.worst_s11_db? - S11_MARGIN_DB;
        let tuned = |i: &usize| {
            let outcome = self.outcome(*i);
            matches!(
                outcome,
                Some(ViaOptimiseOutcome::NewBest | ViaOptimiseOutcome::NoGain)
            )
        };
        (0..self.points.len())
            .filter(tuned)
            .filter_map(|i| Some((i, self.points[i].metrics.worst_s11_db?)))
            .filter(|&(_, s11)| s11 < limit)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    /// The design the optimiser was started from, with the target as its port impedance.
    pub fn original(&self) -> &ViaConfig {
        &self.original
    }

    /// The design of run `index` as the user would adopt it: the original exactly as it was
    /// drawn, and a confirmation run on the mesh of the design it confirms.
    pub fn design(&self, index: usize) -> Option<&ViaConfig> {
        let point = self.points.get(index)?;
        match point.stage {
            ViaOptimiseStage::Original => Some(&self.original),
            ViaOptimiseStage::Confirm => self.best().map(|best| &best.config),
            _ => Some(&point.config),
        }
    }

    /// The original with the tuned sizes of the best run. What wasn't tuned stays as it was drawn, such as a width that
    /// is worked out from the stackup.
    pub fn tuned_design(&self) -> Option<ViaConfig> {
        if self.best? == 0 {
            return Some(self.original.clone());
        }
        let best = &self.best()?.config;
        let mut design = self.original.clone();
        for var in self.spec.feed.iter().chain(&self.spec.body) {
            // The width that goes with a tuned gap is what the run had
            if let ViaSearchParam::TraceGap(end) = var.param {
                design.set_param(ViaSearchParam::TraceWidth(end), best.param_value(ViaSearchParam::TraceWidth(end))?);
                // It would follow the entry's otherwise
                design.exit_trace_gap_m = best.exit_trace_gap_m;
            }
            design.set_param(var.param, best.param_value(var.param)?);
        }
        // Two gaps that came out the same stay one
        let is_shared = self.original.exit_trace_gap_m.is_none();
        let gaps = FeedEnd::ALL.map(|end| design.trace_gap_at(end));
        if let ([Some(entry), Some(exit)], true) = (gaps, is_shared)
            && (exit / entry - 1.0).abs() < 1e-3
        {
            design.exit_trace_gap_m = None;
        }
        Some(design)
    }

    /// How far run `index` is off the target at the worst place that the tuned sizes set: the tuned traces, and the
    /// via if any size of it is tuned.
    pub fn miss_ohms(&self, index: usize) -> Option<f64> {
        let point = self.points.get(index)?;
        let ends = self.spec.feed.iter().filter_map(|v| v.param.trace_end());
        let traces = ends.map(|end| (point.metrics.trace_ohms(end) - self.spec.target_ohms).abs());
        let via = (!self.spec.body.is_empty()).then_some(point.metrics.via_peak_ohms);
        traces.chain(via).reduce(f64::max)
    }

    /// The tuned sizes that ended on a limit of their range in the best design.
    pub fn at_limit(&self) -> Vec<ViaSearchParam> {
        let Some(best) = self.best().map(|best| &best.config) else {
            return Vec::new();
        };
        let is_at_limit = |var: &&ViaOptimiseVar| {
            best.param_value(var.param).is_some_and(|x| {
                let at_rods = var.param.is_antipad()
                    && 0.5 * x >= best.return_vias.inner_radius_m() - ANTIPAD_TO_ROD_M - 1e-9;
                at_rods || x <= 1.005 * var.bounds.0 || x >= 0.995 * var.bounds.1
            })
        };
        self.spec.feed.iter().chain(&self.spec.body).filter(is_at_limit).map(|var| var.param).collect()
    }

    /// What the user should know before adopting the best design: parameters that ended on a
    /// limit, a via that still misses the target, or a TDR match that cost return loss.
    pub fn caveats(&self) -> Vec<String> {
        let (Some(best), Some(first)) = (self.best(), self.points.first()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let at_limit: Vec<_> = self.at_limit().into_iter().map(|param| param.label(&best.config)).collect();
        if !at_limit.is_empty() {
            out.push(format!("At its limit: {}", at_limit.join(", ")));
        }
        let target = self.spec.target_ohms;
        for (end, name) in [(FeedEnd::Entry, "port 1"), (FeedEnd::Exit, "port 2")] {
            let misses = |ohms: f64| (ohms - target).abs() > 0.02 * target;
            let read = best.metrics.trace_ohms(end);
            let line_error = (read - target).abs();
            if misses(read) && !misses(best.line_ohms(end)) {
                out.push(format!(
                    "The {name} trace reads {read:.1} Ω although it is the same line as the port 1 \
                     trace: the via loses energy into the board, which more return vias close to it \
                     reduce"
                ));
            } else if misses(read) {
                out.push(format!(
                    "The {name} trace still misses the target by {line_error:.1} Ω; a finer mesh may \
                     be needed"
                ));
            }
        }
        if best.metrics.via_peak_ohms > 0.15 * target {
            let advice = if self.status == ViaOptimiseStatus::Converged {
                "these parameters cannot match it"
            } else {
                "more runs may help"
            };
            out.push(format!(
                "The via still misses the target by up to {:.1} Ω; {advice}",
                best.metrics.via_peak_ohms
            ));
        }
        if let (Some(now), Some(before)) = (best.metrics.worst_s11_db, first.metrics.worst_s11_db)
            && now > before + 1.0
        {
            out.push(format!(
                "Worst S11 is {now:.1} dB, up from {before:.1} dB in the original design, although \
                 the TDR match improved"
            ));
        }
        out
    }

    /// The configuration to solve next, and why.
    pub fn next_candidate(&self) -> Option<(ViaOptimiseStage, &ViaConfig)> {
        self.pending.as_ref().map(|(stage, c)| (*stage, c))
    }

    /// Ends the optimisation, keeping the runs made so far.
    pub fn stop(&mut self) {
        if self.is_running() {
            self.finish(ViaOptimiseStatus::Stopped);
        }
    }

    /// Ends the optimisation because a candidate could not be solved.
    pub fn fail(&mut self, message: String) {
        self.finish(ViaOptimiseStatus::Failed(message));
    }

    fn finish(&mut self, status: ViaOptimiseStatus) {
        self.pending = None;
        self.status = status;
    }

    /// Records the results of [`Self::next_candidate`] and plans the next run.
    pub fn record(&mut self, results: R) -> &ViaOptimiseStatus {
        let Some((stage, config)) = self.pending.take() else {
            return &self.status;
        };
        let (metrics, residual) = match measure(&results.measurements(&config), &self.spec) {
            Ok(m) => m,
            Err(message) => {
                self.fail(message);
                return &self.status;
            }
        };
        let index = self.points.len();
        let score = metrics.score_ohms;
        self.points.push(ViaOptimisePoint {
            stage,
            config,
            metrics,
            results,
        });
        if stage == ViaOptimiseStage::Confirm {
            self.best_history.push(self.best);
            self.finish(self.tuning_end.clone().unwrap_or(ViaOptimiseStatus::Converged));
            return &self.status;
        }
        self.fits.push(FitPoint {
            residual,
            x: fit::body_values(&self.spec.body, &self.points[index].config),
        });
        // An original outside the allowed ranges is a reference only, not a design to return.
        let eligible = stage != ViaOptimiseStage::Original || self.within_bounds(&self.points[index].config);
        let improved = eligible
            && self
                .best
                .is_none_or(|b| score < self.points[b].metrics.score_ohms);

        match stage {
            ViaOptimiseStage::Probe(_) => {
                self.jacobian.push_probe(&self.fits[self.origin], &self.fits[index]);
            }
            ViaOptimiseStage::Refine => {
                self.jacobian.update(&self.fits[self.origin], &self.fits[index]);
                let before = self.points[self.origin].metrics.score_ohms;
                let rules = self.rules();
                let is_stalled = score > (1.0 - rules.min_gain) * before;
                if is_stalled {
                    self.stalls += 1;
                }
                if !rules.is_slow {
                    if !improved {
                        self.trust *= 0.5;
                    } else if !is_stalled {
                        self.stalls = 0;
                        self.trust = (1.25 * self.trust).min(MAX_STEP);
                    }
                } else if !improved {
                    let step = self.fits[self.origin].relative_step(&self.fits[index]);
                    self.trust = 0.5 * step.iter().fold(0.0f64, |m, u| m.max(u.abs()));
                }
            }
            ViaOptimiseStage::Original
            | ViaOptimiseStage::WarmStart
            | ViaOptimiseStage::Confirm => {}
        }
        if improved {
            self.best = Some(index);
        }
        self.best_history.push(self.best);

        if let Some(warm) = self.warm.take() {
            self.pending = Some((ViaOptimiseStage::WarmStart, warm));
        } else {
            let was_last = index >= self.spec.max_runs.max(1);
            match self.plan_next() {
                Ok(None) => self.conclude(ViaOptimiseStatus::Converged),
                _ if was_last => self.conclude(ViaOptimiseStatus::RunLimit),
                Ok(Some(next)) => self.pending = Some(next),
                Err(message) => self.fail(message),
            }
        }
        &self.status
    }

    /// Queues the fine-mesh confirmation, or finishes with `status` when none was asked for.
    fn conclude(&mut self, status: ViaOptimiseStatus) {
        self.tuning_end = Some(status.clone());
        let confirm = self.spec.confirm_resolution_m.zip(self.best());
        match confirm {
            Some((resolution_m, best)) => {
                let mut config = best.config.clone();
                config.resolution_m = resolution_m;
                self.pending = Some((ViaOptimiseStage::Confirm, config));
            }
            None => self.finish(status),
        }
    }

    fn plan_next(&mut self) -> Result<Option<(ViaOptimiseStage, ViaConfig)>, String> {
        let origin = self.best.unwrap_or(0);
        self.origin = origin;
        let base = self.retuned_feed(origin)?;

        while self.jacobian.probed() < self.spec.body.len() {
            let i = self.jacobian.probed();
            if let Some(config) = self.plan_probe(&base, origin, i) {
                let param = self.spec.body[i].param;
                return Ok(Some((ViaOptimiseStage::Probe(param), config)));
            }
            // No room to move either way: a zero column holds the parameter where it is.
            self.jacobian.push_fixed(&self.fits[origin]);
        }

        let feed_moved = base != self.points[origin].config;
        let refine = |c: ViaConfig| Ok(Some((ViaOptimiseStage::Refine, c)));
        if self.stalls >= MAX_STALLS {
            return Ok(None);
        }
        if self.spec.body.is_empty() {
            return if feed_moved && self.points.iter().all(|p| p.config != base) {
                refine(base)
            } else {
                Ok(None)
            };
        }
        let (body, fit) = (&self.spec.body, &self.fits[origin]);
        let u = self.jacobian.best_step(body, fit, self.trust);
        match self.valid_step(&base, &fit.x, &u) {
            Some(config) if self.largest_change(&fit.x, &config) >= self.rules().min_step => refine(config),
            // Retuning the trace again after it did not help would repeat the same run.
            _ if feed_moved && self.points.iter().all(|p| p.config != base) => refine(base),
            _ => Ok(None),
        }
    }

    /// [`fit::valid_step`], with the traces fitted to the heights that it moves.
    fn valid_step(&self, base: &ViaConfig, x: &[f64], u: &[f64]) -> Option<ViaConfig> {
        let config = fit::valid_step(&self.spec.body, base, x, u)?;
        self.with_traces_of(base, config).ok().filter(|config| config.validate().is_ok())
    }

    /// `config` with its tuned traces at the impedance that they have in `base`, according to the formula. The same
    /// traces unless heights are tuned.
    fn with_traces_of(&self, base: &ViaConfig, mut config: ViaConfig) -> Result<ViaConfig, String> {
        if self.spec.moves_traces() {
            for feed in &self.spec.feed {
                let ohms = model_ohms(base, end_of(feed.param)?)?;
                config.set_param(feed.param, solve_feed(&config, feed.param, ohms, feed.bounds)?);
            }
        }
        Ok(config)
    }

    /// Candidate that moves only body parameter `i`, in the direction that should help.
    fn plan_probe(&self, base: &ViaConfig, origin: usize, i: usize) -> Option<ViaConfig> {
        let (body, x) = (&self.spec.body, &self.fits[origin].x);
        let var = body[i];
        // The core's 2D model says how far to go once its bias against 3D is known.
        let measured = self.points[origin].metrics.core_ohms.filter(|_| self.rules().is_slow);
        let modelled = measured.and_then(|measured| {
            let predicted = base.coax_z0_2d()?.ok()?;
            let value = self.solve_core(base, i, self.spec.target_ohms * predicted / measured)?;
            Some(value / x[i] - 1.0)
        });
        let direction = fit::probe_direction(body, i, &self.fits[origin].residual);
        let first = match modelled {
            Some(u) if u.abs() >= 0.5 * self.rules().probe => u.clamp(-MAX_STEP, MAX_STEP),
            _ => direction * self.rules().probe,
        };
        [first, -first.signum() * self.rules().probe]
            .into_iter()
            .find_map(|u| {
                let mut step = vec![0.0; x.len()];
                step[i] = u.clamp(var.bounds.0 / x[i] - 1.0, var.bounds.1 / x[i] - 1.0);
                let config = self.valid_step(base, x, &step)?;
                let moved = fit::body_values(body, &config)[i] / x[i] - 1.0;
                (moved.abs() >= 0.3 * self.rules().probe).then_some(config)
            })
    }

    fn within_bounds(&self, config: &ViaConfig) -> bool {
        self.spec.feed.iter().chain(&self.spec.body).all(|v| {
            config.param_value(v.param).is_some_and(|x| {
                (v.bounds.0 * (1.0 - 1e-6)..=v.bounds.1 * (1.0 + 1e-6)).contains(&x)
            })
        })
    }

    fn largest_change(&self, x: &[f64], config: &ViaConfig) -> f64 {
        fit::body_values(&self.spec.body, config)
            .iter()
            .zip(x)
            .map(|(new, old)| (new / old - 1.0).abs())
            .fold(0.0, f64::max)
    }

    /// Run `index`'s design with the best traces known, each found on its own.
    fn retuned_feed(&self, index: usize) -> Result<ViaConfig, String> {
        let mut config = self.points[index].config.clone();
        for feed in &self.spec.feed {
            let value = self.best_trace(feed, &config)?;
            // Solving for the same trace gives the same but for rounding, which isn't worth a run
            if config.param_value(feed.param).is_none_or(|old| (value / old - 1.0).abs() > 1e-6) {
                config.set_param(feed.param, value);
            }
        }
        Ok(config)
    }

    /// The best value known for a trace parameter in `config`: that of the run whose line came closest to the
    /// target, corrected by its measured impedance if that has not been tried yet. On a coarse
    /// mesh a correction can land on the same cells and do nothing, or tip the trace onto other
    /// cells, so once one fails to halve the line's error the trace is left where it read best.
    ///
    /// @design(analysis/via_tuning#traces)
    fn best_trace(&self, feed: &ViaOptimiseVar, config: &ViaConfig) -> Result<f64, String> {
        let (target, end) = (self.spec.target_ohms, end_of(feed.param)?);
        let line_error = |p: &ViaOptimisePoint<R>| (p.line_ohms(end) - target).abs();
        let (closest, point) = (self.points.iter().enumerate())
            .min_by(|(_, a), (_, b)| line_error(a).total_cmp(&line_error(b)))
            .ok_or("no run to take the traces from")?;
        let value = point
            .config
            .param_value(feed.param)
            .ok_or("the trace parameter is missing from a saved run")?;
        // At other heights, the same trace has another width
        let moves_traces = self.spec.moves_traces();
        let own_ohms = model_ohms(&point.config, end)?;
        let is_same = |p: &ViaOptimisePoint<R>| {
            if moves_traces {
                model_ohms(&p.config, end).is_ok_and(|ohms| (ohms / own_ohms - 1.0).abs() < 1e-6)
            } else {
                p.config.param_value(feed.param) == Some(value)
            }
        };
        // The warm start comes from the 2D model, not from correcting the original.
        let untried = (self.points[closest + 1..].iter())
            .all(|p| p.stage == ViaOptimiseStage::WarmStart || is_same(p));
        let from_model =
            matches!(point.stage, ViaOptimiseStage::Original | ViaOptimiseStage::WarmStart);
        let responds = from_model
            || (self.points.iter())
                .filter(|p| !is_same(p))
                .all(|p| line_error(point) <= 0.5 * line_error(p));
        if untried && responds && line_error(point) > FEED_DEADBAND * target {
            let model = own_ohms * target / point.line_ohms(end);
            return solve_feed(config, feed.param, model, feed.bounds);
        }
        if moves_traces {
            return solve_feed(config, feed.param, own_ohms, feed.bounds);
        }
        // The original's own value may lie outside the range allowed for new designs.
        Ok(value.clamp(feed.bounds.0, feed.bounds.1))
    }

    /// Indices of the tuned parameters that open the core up in 2D as they grow. None when the via
    /// crosses fewer than two planes: it then has no core, so the 2D model doesn't describe it.
    ///
    /// @design(analysis/via_tuning#kinds-of-via)
    fn core_params(&self) -> Vec<usize> {
        if self.original.core_planes().is_none() {
            return Vec::new();
        }
        (0..self.spec.body.len())
            .filter(|&i| {
                matches!(
                    self.spec.body[i].param,
                    ViaSearchParam::RingDistance | ViaSearchParam::ViaPitch
                )
            })
            .collect()
    }

    /// Value of body parameter `i` for which the 2D core model gives `z_ohms` (or comes closest).
    /// `None` when the parameter or geometry has no 2D core model.
    fn solve_core(&self, config: &ViaConfig, i: usize, z_ohms: f64) -> Option<f64> {
        let var = self.spec.body[i];
        let falls = match var.param {
            ViaSearchParam::RingDistance | ViaSearchParam::ViaPitch => false,
            ViaSearchParam::DrillDiameter | ViaSearchParam::ReturnViaDiameter => true,
            _ => return None,
        };
        self.original.core_planes()?;
        let mut probe = config.clone();
        bisect(var.bounds, 16, |x| {
            probe.set_param(var.param, x);
            // Too tight to solve is below the target
            Some(probe.coax_z0_2d()?.is_ok_and(|z| z >= z_ohms) != falls)
        })
    }

    /// Common factor on all tuned core parameters for which the 2D core model gives `z_ohms`.
    /// Scaling pitch and ring together keeps the return via layout and, unlike either alone, keeps
    /// raising the impedance.
    fn solve_core_scale(&self, config: &ViaConfig, z_ohms: f64) -> Option<f64> {
        let core = self.core_params();
        let values: Vec<f64> = core
            .iter()
            .map(|&i| config.param_value(self.spec.body[i].param))
            .collect::<Option<_>>()?;
        let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
        for (&i, x) in core.iter().zip(&values) {
            lo = lo.max(self.spec.body[i].bounds.0 / x);
            hi = hi.min(self.spec.body[i].bounds.1 / x);
        }
        if core.is_empty() || lo > hi {
            return None;
        }
        let mut probe = config.clone();
        bisect((lo, hi), 20, |scale| {
            for (&i, x) in core.iter().zip(&values) {
                probe.set_param(self.spec.body[i].param, x * scale);
            }
            // Below the target, or too tight to solve: open up.
            Some(probe.coax_z0_2d()?.is_ok_and(|z| z >= z_ohms))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ViaPreset, ViaTopology, results::{PortVoltages, TdrResult, ViaImpedanceResult}};
    use ec_fdtd_3d::MeshSummary;

    fn spec_for(config: &ViaConfig) -> ViaOptimiseSpec {
        ViaOptimiseSpec {
            confirm_resolution_m: None,
            ..ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, config)
        }
    }

    /// Stand-in solver with the behaviour measured in 3D FDTD: lines and core read a few percent
    /// off their analytical values, each kind of line by its own amount, and each pad adds a dip that a larger antipad (or smaller pad)
    /// removes, smeared by the TDR edge.
    fn fake_run(config: &ViaConfig) -> ViaResults {
        let w = fit::TdrWindow::of(config).unwrap();
        let line = 0.982 * config.feed_impedance_ohms().unwrap();
        let exit_bias = if config.feeds_are_alike() { 0.982 } else { 0.95 };
        let exit = exit_bias * config.exit_feed_impedance_ohms().unwrap();
        let core = 0.95 * config.coax_z0_2d().map_or(1.1 * line, Result::unwrap);
        let z0 = config.port_ohms;
        let dip = z0
            * (0.6 * (config.antipad_radius_m() * 1e3 - 0.95)
                - 0.12 * (config.pad_diameter_m * 1e3 - 0.8));
        let by_time_ps = (-60..340)
            .map(|k| {
                let t = f64::from(k);
                let [s1, s2] = w.line_shares(t);
                let bump = |at: f64| (-0.5 * ((t - at) / (1.2 * w.sigma)).powi(2)).exp();
                let z = line * s1
                    + exit * s2
                    + core * (1.0 - s1 - s2)
                    + dip * (bump(w.via_start + 6.0) + 0.8 * bump(w.via_end - 2.0));
                [t, z]
            })
            .collect();
        ViaResults {
            dt_s: 1e-13,
            steps_completed: 1,
            total_steps: 1,
            complete: true,
            mesh: MeshSummary {
                grid_size: [1; 3],
                cells: 1,
                min_cell_m: 1e-4,
                max_cell_m: 1e-4,
                dt_s: 1e-13,
                warnings: Vec::new(),
            },
            port_voltages: PortVoltages::default(),
            tdr: Some(TdrResult {
                by_time_ps,
                entry_trace_ohms: Some(line),
                via_core_ohms: Some(core),
                exit_trace_ohms: Some(exit),
                ..TdrResult::default()
            }),
            via_impedance: Some(ViaImpedanceResult {
                curve_ghz_ohms: Vec::new(),
                median_z0_ohms: None, // the core level must fall back to the TDR section
                theory_2d_ohms: None,
                theory_closed_form_ohms: None,
                core_cutoff_hz: config.core_cutoff_hz(),
            }),
            sparams: None,
            tail_pct_of_peak: None,
            microstrip_z0_ohms: None,
            core_cutoff_hz: config.core_cutoff_hz(),
        }
    }

    fn run_fake(config: &ViaConfig, spec: ViaOptimiseSpec) -> ViaOptimiser {
        let mut opt = ViaOptimiser::new(config, spec).unwrap();
        while let Some((_, candidate)) = opt.next_candidate() {
            candidate.validate().expect("every candidate is buildable");
            let results = fake_run(candidate);
            opt.record(results);
        }
        opt
    }

    #[test]
    fn single_ended_converges_on_every_section_within_six_runs() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let opt = run_fake(&config, spec_for(&config));
        assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
        assert!(opt.points().len() <= 6, "{} runs", opt.points().len());
        let m = &opt.best().unwrap().metrics;
        assert!((m.entry_ohms - 50.0).abs() < 0.4, "{m:?}");
        assert!((m.exit_ohms - 50.0).abs() < 0.4, "{m:?}");
        assert!((m.core_ohms.unwrap() - 50.0).abs() < 0.8, "{m:?}");
        assert!(m.via_rms_ohms < 0.5, "{m:?}");
        assert!(m.score_ohms < 0.25 * opt.points()[0].metrics.score_ohms);
    }

    #[test]
    fn differential_preset_opens_pitch_and_ring_together() {
        let config = ViaConfig::diff_coax_4layer(0.1e-3);
        let opt = run_fake(&config, spec_for(&config));
        let [original, warm] = [0, 1].map(|i| &opt.points()[i]);
        assert_eq!(original.stage, ViaOptimiseStage::Original);
        assert_eq!(warm.stage, ViaOptimiseStage::WarmStart);
        let warm = &warm.config;
        let ratio = |c: &ViaConfig| c.via_pitch_m().unwrap() / c.return_vias.distance_m;
        assert!(warm.via_pitch_m() > config.via_pitch_m());
        assert!((ratio(warm) / ratio(&config) - 1.0).abs() < 1e-6);
        assert!((warm.coax_z0_2d().unwrap().unwrap() - 100.0).abs() < 0.5);
        let m = &opt.best().unwrap().metrics;
        assert!((m.entry_ohms - 100.0).abs() < 0.8, "{m:?}");
        assert!((m.exit_ohms - 100.0).abs() < 0.8, "{m:?}");
        assert!(m.via_rms_ohms < 2.0, "{m:?}");
    }

    #[test]
    fn differential_converges_with_width_or_gap() {
        let mut config = ViaConfig::diff_coax_4layer(0.1e-3);
        if let ViaTopology::Differential { via_pitch_m, .. } = &mut config.topology {
            *via_pitch_m = 1.5e-3;
        }
        let body = [ViaSearchParam::RingDistance, ViaSearchParam::AntipadDiameter];
        let ([w1, w2], [s1, s2]) = (ViaOptimiseSpec::TRACE_WIDTHS, ViaOptimiseSpec::TRACE_GAPS);
        assert!(ViaOptimiseSpec::feed_params(&config).iter().map(|(p, _)| *p).eq([w1, w2, s1, s2]));
        for feed in [[w1, w2], [s1, s2], [w1, s2], [s1, w2]] {
            let mut spec = ViaOptimiseSpec::new(ViaSolver::Fdtd3d, &config, 100.0, &feed, &body);
            spec.confirm_resolution_m = None;
            let opt = run_fake(&config, spec);
            for (i, p) in opt.points().iter().enumerate() {
                assert!(opt.points()[..i].iter().all(|q| q.config != p.config));
            }
            let m = &opt.best().unwrap().metrics;
            assert!((m.entry_ohms - 100.0).abs() < 0.8, "{feed:?} {m:?}");
            assert!((m.exit_ohms - 100.0).abs() < 0.8, "{feed:?} {m:?}");
            assert!(m.via_rms_ohms < 2.5, "{feed:?} {m:?}");
            let best = &opt.best().unwrap().config;
            for param in [w1, w2, s1, s2] {
                let is_same = best.param_value(param) == config.param_value(param);
                assert_eq!(is_same, !feed.contains(&param), "{feed:?} {param:?}");
            }
        }
    }

    /// A microstrip and a stripline start at widths of their own and are corrected by their own
    /// readings, in the runs that fit the via.
    #[test]
    fn traces_on_different_layers_are_tuned_separately() {
        let preset = |p| ViaConfig { resolution_m: 0.1e-3, ..ViaConfig::from_preset(p) };
        let mut config = preset(ViaPreset::FourLayerToInner);
        // Set, as another test may solve those of the preset meanwhile
        let formula = FeedEnd::ALL.map(|end| TraceWidth::FixedM(config.formula_trace_width_at(end).unwrap()));
        (config.trace_width, config.exit_trace_width) = (formula[0], Some(formula[1]));
        let width = |c: &ViaConfig, end| c.trace_width_at(end).unwrap();
        let opt = run_fake(&config, spec_for(&config));
        let [first, best] = [&opt.points()[0], opt.best().unwrap()];
        for end in FeedEnd::ALL {
            assert_eq!(width(&first.config, end), width(&config, end), "simulated as drawn");
            assert!((best.metrics.trace_ohms(end) - 50.0).abs() < 0.4, "{:?}", best.metrics);
        }
        // The exit line reads further below its model, so its trace is narrowed by more.
        let narrowed = |end| width(&best.config, end) / width(&config, end);
        assert!(narrowed(FeedEnd::Exit) < narrowed(FeedEnd::Entry) - 0.02);
        assert!(narrowed(FeedEnd::Entry) < 1.0);

        // With one trace left out, only the other moves.
        let mut spec = spec_for(&config);
        spec.feed.remove(0);
        let opt = run_fake(&config, spec);
        let best = opt.best().unwrap();
        assert_eq!(width(&best.config, FeedEnd::Entry), width(&config, FeedEnd::Entry));
        assert!((best.metrics.exit_ohms - 50.0).abs() < 0.4, "{:?}", best.metrics);

        // So do the gaps of a pair, and one that isn't tuned stays
        let mut pair = preset(ViaPreset::FourLayerToInnerDifferential);
        // No other test solves these in 2D, so the stand-in solver has the formula for every gap
        pair.trace_width = TraceWidth::FixedM(0.2219e-3);
        pair.exit_trace_width = Some(TraceWidth::FixedM(0.1013e-3));
        let gap = |c: &ViaConfig, end| c.trace_gap_at(end).unwrap();
        for tuned in [&FeedEnd::ALL[..], &[FeedEnd::Entry], &[FeedEnd::Exit]] {
            let feed: Vec<_> = tuned.iter().map(|&end| ViaSearchParam::TraceGap(end)).collect();
            let spec = ViaOptimiseSpec::new(ViaSolver::Fdtd3d, &pair, 100.0, &feed, &[]);
            let opt = run_fake(&pair, ViaOptimiseSpec { confirm_resolution_m: None, ..spec });
            // With the via as drawn, its dip decides which run scores best
            let last = opt.points().last().unwrap();
            for end in FeedEnd::ALL {
                assert_eq!(width(&last.config, end), width(&pair, end));
                if tuned.contains(&end) {
                    assert!((last.metrics.trace_ohms(end) - 100.0).abs() < 0.8, "{end:?} {:?}", last.metrics);
                    assert_ne!(gap(&last.config, end), gap(&pair, end));
                } else {
                    assert_eq!(gap(&last.config, end), gap(&pair, end));
                }
            }
        }
    }

    /// Two traces that are the same line share one reading, but each can still be tuned alone.
    #[test]
    fn one_of_two_equal_traces_is_tuned_alone() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        assert!(config.feeds_match());
        let width = |c: &ViaConfig, end| c.trace_width_at(end).unwrap();
        for (tuned, kept) in [(FeedEnd::Entry, FeedEnd::Exit), (FeedEnd::Exit, FeedEnd::Entry)] {
            let mut spec = spec_for(&config);
            spec.feed.retain(|v| v.param == ViaSearchParam::TraceWidth(tuned));
            let opt = run_fake(&config, spec);
            assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
            for point in opt.points() {
                assert_eq!(width(&point.config, kept), width(&config, kept));
            }
            let best = opt.best().unwrap();
            assert!((best.metrics.trace_ohms(tuned) - 50.0).abs() < 0.4, "{:?}", best.metrics);
            assert!(best.metrics.score_ohms < opt.points()[0].metrics.score_ohms);
        }
    }

    /// Every stage is listed from the start, and only its state changes.
    #[test]
    fn phases_cover_every_stage_before_during_and_after() {
        use {ViaOptimisePhase as Phase, ViaOptimiseStage as Stage};
        let config = ViaConfig::coax_4layer(0.1e-3);
        let spec = ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, &config);
        let [ring, antipad] =
            [ViaSearchParam::RingDistance, ViaSearchParam::AntipadDiameter].map(Stage::Probe);
        let plan = [
            (Stage::Original, Phase::Waiting(1)),
            (Stage::WarmStart, Phase::Waiting(1)),
            (ring, Phase::Waiting(1)),
            (antipad, Phase::Waiting(1)),
            (Stage::Refine, Phase::Waiting(7)),
            (Stage::Confirm, Phase::Waiting(1)),
        ];
        assert_eq!(spec.phases(), plan);

        let mut opt = ViaOptimiser::new(&config, spec.clone()).unwrap();
        while let Some((stage, candidate)) = opt.next_candidate() {
            let candidate = candidate.clone();
            let phases = opt.phases();
            let current: Vec<_> = phases.iter().filter(|p| p.1 == Phase::Current).collect();
            assert_eq!(current, [&(stage, Phase::Current)]);
            let runs = phases.iter().filter_map(|p| match p.1 {
                Phase::Run(i) => Some(i),
                _ => None,
            });
            assert!(runs.eq(0..opt.points().len()), "{phases:?}");
            // What is still to come never exceeds the limit.
            let to_come: usize = (phases.iter())
                .filter(|p| p.0 != Stage::Confirm)
                .map(|p| if let Phase::Waiting(n) = p.1 { n } else { 0 })
                .sum();
            if !matches!(stage, Stage::Original | Stage::Confirm) {
                assert_eq!(opt.points().len() + to_come, spec.max_runs, "{phases:?}");
            }
            opt.record(fake_run(&candidate));
        }
        assert!(opt.phases().iter().all(|p| matches!(p.1, Phase::Run(_))), "{:?}", opt.phases());
        assert_eq!((opt.origin_of(0), opt.origin_of(1)), (None, Some(0)));

        // Stages past the limit, or past a cancellation, say why they were left out.
        let short = ViaOptimiseSpec { max_runs: 2, ..spec.clone() };
        assert_eq!(short.phases()[3..5].iter().map(|p| p.1).collect::<Vec<_>>(), [Phase::RUN_LIMIT; 2]);
        let opt = run_fake(&config, short);
        assert_eq!((opt.phases()[3].1, opt.phases()[5].1), (Phase::RUN_LIMIT, Phase::Run(3)));
        let pair = ViaConfig::diff_coax_4layer(0.1e-3);
        let spec = ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, &pair);
        let mut opt = ViaOptimiser::new(&pair, spec).unwrap();
        opt.record(fake_run(&pair));
        assert_eq!(opt.phases()[1], (Stage::WarmStart, Phase::Current));
        opt.stop();
        let phases = opt.phases();
        assert_eq!(phases[0].1, Phase::Run(0));
        assert!(phases[1..].iter().all(|p| p.1 == Phase::Skipped("Cancelled before it")), "{phases:?}");
    }

    /// 2.5D is the model that 3D gets its first guess from, and has no cells of 3D to refine.
    #[test]
    fn stages_of_25d_have_no_first_guess_and_no_finer_mesh() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let spec = ViaOptimiseSpec::default_for(ViaSolver::Cuts25d, &config);
        let only_3d = [ViaOptimiseStage::WarmStart, ViaOptimiseStage::Confirm];
        assert!(spec.phases().iter().all(|(stage, _)| !only_3d.contains(stage)), "{:?}", spec.phases());
        let opt = run_fake(&config, spec);
        assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
        assert!(opt.phases().iter().all(|(stage, _)| !only_3d.contains(stage)), "{:?}", opt.phases());
        let [first, best] = [&opt.points()[0].metrics, &opt.best().unwrap().metrics];
        assert!(best.score_ohms < 0.25 * first.score_ohms, "{best:?}");
        assert!((best.entry_ohms - 50.0).abs() < 0.4, "it corrects the traces too: {best:?}");
    }

    #[test]
    fn interchangeable_pad_and_antipad_stay_stable() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let body = [ViaSearchParam::RingDistance, ViaSearchParam::AntipadDiameter, ViaSearchParam::PadDiameter];
        let mut spec =
            ViaOptimiseSpec::new(ViaSolver::Fdtd3d, &config, 50.0, &ViaOptimiseSpec::TRACE_WIDTHS, &body);
        spec.confirm_resolution_m = None;
        let opt = run_fake(&config, spec);
        assert!(opt.best().unwrap().metrics.via_rms_ohms < 0.6);
    }

    /// A size alone goes towards the target, and nothing else of the design changes.
    #[test]
    fn one_size_is_tuned_and_the_rest_stays_as_drawn() {
        let single = ViaConfig::coax_4layer(0.1e-3);
        let pair = ViaConfig::diff_coax_4layer(0.1e-3);
        let sizes = [
            (&single, ViaSearchParam::DrillDiameter),
            (&single, ViaSearchParam::ReturnViaDiameter),
            (&single, ViaSearchParam::PadDiameter),
            (&pair, ViaSearchParam::ViaPitch),
            (&pair, ViaSearchParam::DrillDiameter),
        ];
        for (config, param) in sizes {
            assert!(matches!(config.trace_width, TraceWidth::AutoTargetOhms(_)));
            let opt = run_fake(config, ViaOptimiseSpec::for_one(ViaSolver::Cuts25d, config, param).unwrap());
            assert_eq!(*opt.status(), ViaOptimiseStatus::Converged, "{param:?}");
            let best = opt.best_index().unwrap();
            assert!(opt.miss_ohms(best) < opt.miss_ohms(0), "{param:?}: {:?}", [0, best].map(|i| opt.miss_ohms(i)));
            let value = opt.best().unwrap().config.param_value(param).unwrap();
            let mut expected = config.clone();
            expected.set_param(param, value);
            assert_eq!(opt.tuned_design(), Some(expected), "{param:?}");
        }
        let is_known = ViaOptimiseSpec::can_tune;
        assert!(!is_known(&single, ViaSearchParam::ViaPitch) && !is_known(&single, ViaSearchParam::LayerEpsilonR(1)));
    }

    /// One gap for both traces stays one, and an exit with a gap of its own is tuned alone.
    #[test]
    fn a_gap_that_both_traces_share_is_one_size() {
        let mut pair = ViaConfig::diff_coax_4layer(0.1e-3);
        // Too narrow, so that the gap has to make up for it
        pair.trace_width = TraceWidth::FixedM(0.8 * pair.trace_width_at(FeedEnd::Entry).unwrap());
        let [entry, exit] = ViaOptimiseSpec::TRACE_GAPS;
        let tuned = |config: &ViaConfig, param| {
            let opt = run_fake(config, ViaOptimiseSpec::for_one(ViaSolver::Cuts25d, config, param).unwrap());
            assert!(opt.miss_ohms(opt.best_index().unwrap()).unwrap() < 1.0, "{param:?}");
            opt.tuned_design().unwrap()
        };
        let design = tuned(&pair, entry);
        assert_eq!(design.exit_trace_gap_m, None);
        assert_ne!(design.trace_gap_at(FeedEnd::Entry), pair.trace_gap_at(FeedEnd::Entry));
        let design = tuned(&pair, exit);
        assert_eq!(design.trace_gap_at(FeedEnd::Entry), pair.trace_gap_at(FeedEnd::Entry));
        assert!(design.exit_trace_gap_m.is_some());
    }

    /// The impedance of a trace depends on its height, so tuned and automatic widths go along with it.
    #[test]
    fn traces_follow_the_heights_that_are_tuned() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let heights: Vec<_> = (ViaOptimiseSpec::body_params(&config).into_iter().map(|(param, _)| param))
            .filter(|param| matches!(param, ViaSearchParam::LayerThickness(_)))
            .collect();
        assert_eq!(heights.len(), 3, "{heights:?}");
        let body = [heights[0], ViaSearchParam::RingDistance, ViaSearchParam::AntipadDiameter];
        for feed in [&ViaOptimiseSpec::TRACE_WIDTHS[..], &[]] {
            let opt = run_fake(&config, ViaOptimiseSpec::new(ViaSolver::Cuts25d, &config, 50.0, feed, &body));
            let is_automatic = |c: &ViaConfig| matches!(c.trace_width, TraceWidth::AutoTargetOhms(_));
            assert!(opt.points().iter().all(|p| is_automatic(&p.config) == feed.is_empty()));
            let height = |p: &ViaOptimisePoint| p.config.param_value(heights[0]).unwrap();
            let [first, probe] = [&opt.points()[0], &opt.points()[1]];
            assert!((height(probe) / height(first) - 1.0).abs() > 0.05);
            // One correction, which later heights keep
            for point in &opt.points()[1..] {
                let wanted = if feed.is_empty() { first.metrics.entry_ohms } else { 50.0 };
                let off = (point.metrics.entry_ohms - wanted).abs();
                assert!(off < 0.4, "{feed:?} {:?}", point.metrics);
            }
            let [first, best] = [first, opt.best().unwrap()].map(|p| p.metrics.score_ohms);
            assert!(best < 0.5 * first, "{feed:?} {first} {best}");
        }

        // A width that was set stays, so the height is what brings the trace to the target
        let fixed = TraceWidth::FixedM(0.9 * config.trace_width_at(FeedEnd::Entry).unwrap());
        let config = ViaConfig { trace_width: fixed, ..config };
        let opt = run_fake(&config, ViaOptimiseSpec::for_one(ViaSolver::Cuts25d, &config, heights[0]).unwrap());
        let [first, best] = [opt.points().first(), opt.best()].map(Option::unwrap);
        assert_eq!(best.config.trace_width, fixed);
        let off = |p: &ViaOptimisePoint| (p.metrics.entry_ohms - 50.0).abs();
        assert!(off(best) < off(first), "{:?} {:?}", first.metrics, best.metrics);
    }

    #[test]
    fn the_2d_core_solve_reaches_the_target() {
        let single = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
        let pair = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[1]);
        for (config, param, ohms) in [
            (&single, ViaSearchParam::RingDistance, 50.0),
            (&single, ViaSearchParam::DrillDiameter, 50.0),
            (&pair, ViaSearchParam::ViaPitch, 100.0),
        ] {
            let spec = ViaOptimiseSpec::for_one(ViaSolver::Fdtd3d, config, param).unwrap();
            let opt = <ViaOptimiser>::without_warm_start(config, spec).unwrap();
            let mut solved = config.clone();
            solved.set_param(param, opt.solve_core(config, 0, ohms).unwrap());
            let z = solved.coax_z0_2d().unwrap().unwrap();
            assert!((z - ohms).abs() < 0.2, "{param:?}: {z}");
        }
        // It knows the core's cross-section and nothing else
        let spec = ViaOptimiseSpec::for_one(ViaSolver::Fdtd3d, &single, ViaSearchParam::AntipadDiameter).unwrap();
        let opt = <ViaOptimiser>::without_warm_start(&single, spec).unwrap();
        assert_eq!(opt.solve_core(&single, 0, 50.0), None);
    }

    /// The 2D core model describes a via between two planes, and antipads are holes in planes:
    /// without them neither may cost a run.
    #[test]
    fn a_board_without_planes_has_no_antipad_and_no_core_to_warm_start_from() {
        let preset = ViaConfig::from_preset(ViaPreset::TwoLayerDifferential);
        let config = ViaConfig { resolution_m: 0.1e-3, ..preset };
        assert!(config.coax_z0_2d().is_some(), "the pair alone still has a 2D impedance");
        let spec = spec_for(&config);
        let body: Vec<_> = spec.body.iter().map(|v| v.param).collect();
        assert_eq!(body, [ViaSearchParam::RingDistance, ViaSearchParam::ViaPitch]);
        let mut opt = ViaOptimiser::new(&config, spec).unwrap();
        opt.record(fake_run(&config));
        let (stage, next) = opt.next_candidate().unwrap();
        assert_eq!(stage, ViaOptimiseStage::Probe(ViaSearchParam::RingDistance));
        assert_eq!(next.via_pitch_m(), config.via_pitch_m());

        let antipad = ViaOptimiseSpec::new(ViaSolver::Fdtd3d, &config, 100.0, &[], &[ViaSearchParam::AntipadDiameter]);
        assert!(<ViaOptimiser>::new(&config, antipad).is_err());
    }

    #[test]
    fn the_run_limit_only_counts_when_another_run_was_wanted() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let limited = |max_runs| run_fake(&config, ViaOptimiseSpec { max_runs, ..spec_for(&config) });
        let runs = limited(10).points().len() - 1;
        assert!(runs < 10);
        for (max_runs, status) in [(runs, ViaOptimiseStatus::Converged), (runs - 1, ViaOptimiseStatus::RunLimit)] {
            let opt = limited(max_runs);
            assert_eq!(opt.points().len() - 1, max_runs);
            assert_eq!(*opt.status(), status);
        }
    }

    #[test]
    fn budget_stop_still_confirms_the_best_design_on_a_finer_mesh() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let spec = ViaOptimiseSpec {
            max_runs: 2,
            ..ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, &config)
        };
        let opt = run_fake(&config, spec);
        assert_eq!(*opt.status(), ViaOptimiseStatus::RunLimit);
        assert_eq!(
            opt.points().len(),
            4,
            "original, two tuning runs, confirmation"
        );
        assert_eq!(opt.design(3), opt.best().map(|b| &b.config));
        let confirm = opt.points().last().unwrap();
        assert_eq!(confirm.stage, ViaOptimiseStage::Confirm);
        assert_eq!(confirm.config.resolution_m, 0.05e-3);
        let best = opt.best().unwrap();
        assert_ne!(best.stage, ViaOptimiseStage::Confirm);
        assert_eq!(best.config.resolution_m, config.resolution_m);
    }

    #[test]
    fn rejects_empty_or_unsupported_specs_and_reports_bad_runs() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let new = |feed: &[ViaSearchParam], body: &[ViaSearchParam]| {
            ViaOptimiser::new(&config, ViaOptimiseSpec::new(ViaSolver::Fdtd3d, &config, 50.0, feed, body))
        };
        assert!(new(&[], &[]).is_err());
        let [gap, _] = ViaOptimiseSpec::TRACE_GAPS;
        assert_eq!(new(&[gap], &[]).err().unwrap(), "Trace gap S0 cannot be tuned here", "it has one trace");
        let pair = ViaConfig::diff_coax_4layer(0.1e-3);
        let both = ViaOptimiseSpec::new(ViaSolver::Fdtd3d, &pair, 100.0, &[ViaOptimiseSpec::TRACE_WIDTHS[0], gap], &[]);
        let error = <ViaOptimiser>::new(&pair, both).err().unwrap();
        assert_eq!(error, "W0 and S0 set the same trace: tune one of them");
        let w1 = ViaOptimiseSpec::TRACE_WIDTHS[0];
        assert!(new(&[w1, w1], &[]).is_err());
        assert!(new(&[], &[ViaSearchParam::ViaPitch]).is_err());

        let mut opt = new(&[], &[ViaSearchParam::AntipadDiameter]).unwrap();
        let mut broken = fake_run(&config);
        broken.tdr = None;
        assert!(matches!(
            opt.record(broken),
            ViaOptimiseStatus::Failed(_)
        ));
        assert!(opt.next_candidate().is_none());
    }

    #[test]
    fn parameter_without_room_is_held_while_the_rest_are_tuned() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let mut spec = spec_for(&config);
        let cage = config.return_vias.distance_m;
        spec.body[0].bounds = (cage, cage + 1e-6);
        let opt = run_fake(&config, spec);
        assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
        let best = opt.best().unwrap();
        assert!((best.config.return_vias.distance_m - cage).abs() < 2e-6);
        assert!(opt.caveats()[0].contains("Return via distance"), "{:?}", opt.caveats());
        assert!(best.metrics.score_ohms < opt.points()[0].metrics.score_ohms);
    }

    #[test]
    fn trace_correction_stops_when_the_mesh_does_not_respond() {
        // A coarse mesh where the line always reads 91% of target, whatever its width.
        let config = ViaConfig::coax_4layer(0.1e-3);
        let mut opt = ViaOptimiser::new(&config, spec_for(&config)).unwrap();
        let mut widths = Vec::new();
        while let Some((_, candidate)) = opt.next_candidate() {
            widths.push(candidate.resolved_trace_width_m().unwrap());
            let mut results = fake_run(candidate);
            results.tdr.as_mut().unwrap().entry_trace_ohms = Some(45.5);
            opt.record(results);
        }
        assert!(
            (widths[1] - widths[0]).abs() < 1e-9,
            "the warm start keeps the width"
        );
        assert!(widths[2] < widths[0], "one correction is tried");
        for w in &widths[3..] {
            assert!((w - widths[0]).abs() < 1e-9, "then it goes back: {widths:?}");
        }
        assert!(opt.caveats().iter().any(|c| c.contains("finer mesh")));
    }

    #[test]
    fn a_trace_that_barely_responds_is_not_chased() {
        // Seen at 0.2 mm cells: port 2 closes in on the target by less and less, until the next
        // step tips its trace onto other cells and the line falls far below it.
        let config = ViaConfig {
            resolution_m: 0.1e-3,
            ..ViaConfig::from_preset(ViaPreset::FourLayerToInner)
        };
        let mut opt = ViaOptimiser::new(&config, spec_for(&config)).unwrap();
        let start = config.trace_width_at(FeedEnd::Exit).unwrap();
        let mut tried: Vec<f64> = Vec::new();
        while let Some((_, candidate)) = opt.next_candidate() {
            let w = candidate.trace_width_at(FeedEnd::Exit).unwrap();
            if tried.iter().all(|t| (t - w).abs() > 1e-9) {
                tried.push(w);
            }
            let mut results = fake_run(candidate);
            let read = if (w / start - 1.0).abs() < 1e-6 { 48.1 } else { [50.7, 50.6, 43.7][tried.len().min(4) - 2] };
            results.tdr.as_mut().unwrap().exit_trace_ohms = Some(read);
            opt.record(results);
        }
        assert_eq!(tried.len(), 3, "the start and two corrections: {tried:?}");
        assert_eq!(opt.best().unwrap().metrics.exit_ohms, 50.6);
    }

    /// Seen on a via that loses energy into the board: the same line reads 49.6 ohm before it and
    /// 55.3 after it, on any mesh.
    #[test]
    fn an_exit_trace_misread_through_a_lossy_via_is_left_alone() {
        let config = ViaConfig {
            resolution_m: 0.1e-3,
            ..ViaConfig::from_preset(ViaPreset::TwoLayer)
        };
        let width = |c: &ViaConfig, end| c.trace_width_at(end).unwrap();
        // Also from different widths, which are still the same line otherwise.
        let uneven = ViaConfig { exit_trace_width: Some(TraceWidth::FixedM(0.25e-3)), ..config.clone() };
        assert!(!uneven.feeds_match() && uneven.feeds_are_alike());
        let run = |config: &ViaConfig| {
            let mut opt = ViaOptimiser::new(config, spec_for(config)).unwrap();
            while let Some((_, candidate)) = opt.next_candidate() {
                let mut results = fake_run(candidate);
                results.tdr.as_mut().unwrap().exit_trace_ohms = Some(55.3);
                opt.record(results);
            }
            opt
        };
        let best = run(&uneven).best().unwrap().config.clone();
        assert!((width(&best, FeedEnd::Exit) / width(&best, FeedEnd::Entry) - 1.0).abs() < 0.02);
        let opt = run(&config);
        for p in opt.points() {
            let [entry, exit] = FeedEnd::ALL.map(|end| width(&p.config, end));
            assert!((exit / entry - 1.0).abs() < 1e-6, "{:?}: {entry} {exit}", p.stage);
        }
        let caveats = opt.caveats();
        assert!(caveats.iter().any(|c| c.contains("loses energy")), "{caveats:?}");
        assert!(!caveats.iter().any(|c| c.contains("finer mesh")), "{caveats:?}");
    }

    /// The warm start the optimiser derives from `config`, without running the rest.
    fn warm_start_of(config: &ViaConfig) -> ViaConfig {
        let mut opt = ViaOptimiser::new(config, spec_for(config)).unwrap();
        opt.record(fake_run(config));
        let (stage, warm) = opt.next_candidate().unwrap();
        assert_eq!(stage, ViaOptimiseStage::WarmStart);
        warm.clone()
    }

    #[test]
    fn original_design_is_recorded_first_and_returned_as_drawn() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        assert!(matches!(config.trace_width, TraceWidth::AutoTargetOhms(_)));
        let mut opt = ViaOptimiser::new(&config, spec_for(&config)).unwrap();
        assert_eq!(opt.next_candidate().unwrap().0, ViaOptimiseStage::Original);
        opt.record(fake_run(&config));
        assert_eq!(
            opt.best_index(),
            Some(0),
            "the best so far when stopped here"
        );
        assert_eq!(opt.design(0), Some(&config), "the automatic width survives");
        assert_eq!(opt.next_candidate().unwrap().0, ViaOptimiseStage::WarmStart);
    }

    #[test]
    fn original_already_matched_by_the_2d_model_is_not_run_twice() {
        let warm = warm_start_of(&ViaConfig::coax_4layer(0.1e-3));
        let mut opt = ViaOptimiser::new(&warm, spec_for(&warm)).unwrap();
        opt.record(fake_run(&warm));
        let (stage, _) = opt.next_candidate().unwrap();
        assert!(matches!(stage, ViaOptimiseStage::Probe(_)), "{stage:?}");
    }

    #[test]
    fn original_outside_the_allowed_ranges_is_never_the_result() {
        let drawn = ViaConfig::coax_4layer(0.1e-3);
        let good = run_fake(&drawn, spec_for(&drawn)).best().unwrap().config.clone();
        let mut spec = spec_for(&good);
        // Nothing in these ranges can match the original, traces included.
        let width = good.resolved_trace_width_m().unwrap();
        for feed in &mut spec.feed {
            feed.bounds = (0.5 * width, 0.8 * width);
        }
        let antipad = spec
            .body
            .iter_mut()
            .find(|v| v.param == ViaSearchParam::AntipadDiameter)
            .unwrap();
        antipad.bounds = (0.6 * good.antipad_diameter_m, 0.8 * good.antipad_diameter_m);
        let opt = run_fake(&good, spec);
        assert!(opt.best_index().unwrap() > 0);
        assert!(opt.best().unwrap().metrics.score_ohms > opt.points()[0].metrics.score_ohms);
        for p in &opt.points()[1..] {
            assert!(opt.within_bounds(&p.config), "{:?}", p.stage);
        }

        // Without a warm start the first probe steps into the ranges
        let spec = ViaOptimiseSpec { solver: ViaSolver::Cuts25d, ..opt.spec().clone() };
        let opt = run_fake(&good, spec);
        assert!(opt.best_index().unwrap() > 0);
        assert!(opt.within_bounds(&opt.best().unwrap().config));
    }

    #[test]
    fn outcomes_follow_the_score_and_point_out_a_better_s11() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let mut opt = run_fake(&config, ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, &config));
        let last = opt.points().len() - 1;
        assert_eq!(opt.outcome(0), Some(ViaOptimiseOutcome::Reference));
        assert_eq!(opt.outcome(last), Some(ViaOptimiseOutcome::MeshCheck));
        assert_eq!(opt.outcome(last + 1), None);
        assert_eq!(opt.best_after(last), opt.best_index());
        assert_eq!(opt.best_before(0), None);
        let score = |i: usize| opt.points()[i].metrics.score_ohms;
        for i in 1..last {
            let beaten = score(i) < score(opt.best_before(i).unwrap());
            let expected = if beaten {
                ViaOptimiseOutcome::NewBest
            } else {
                ViaOptimiseOutcome::NoGain
            };
            assert_eq!(opt.outcome(i), Some(expected), "run {i}");
        }

        assert_eq!(opt.better_s11_run(), None, "no S-parameters recorded");
        let best = opt.best_index().unwrap();
        let other = (1..last).find(|&i| i != best).unwrap();
        for p in &mut opt.points {
            p.metrics.worst_s11_db = Some(-20.0);
        }
        opt.points[0].metrics.worst_s11_db = Some(-40.0);
        opt.points[last].metrics.worst_s11_db = Some(-40.0);
        opt.points[other].metrics.worst_s11_db = Some(-20.3);
        assert_eq!(opt.better_s11_run(), None, "within noise");
        opt.points[other].metrics.worst_s11_db = Some(-24.0);
        assert_eq!(opt.better_s11_run(), Some(other));
    }
}
