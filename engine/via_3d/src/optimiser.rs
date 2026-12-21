//! Joint TDR optimiser for `via_3d`: tunes both traces and the whole via body together.
//!
//! Each FDTD run returns a full TDR curve, so the traces and the via are fitted at once instead of
//! one after another or through a single scalar. How it works, how it differs between kinds of via
//! and how to extend it: @design(via_3d_optimiser). Keep that page in step with this file.

use gpu_common::GpuContext;
use rf_math::{SearchDesign as _, SearchEstimate, SearchSpec};

use crate::{
    config::{FeedEnd, TraceWidth, ViaConfig},
    results::ViaResults,
    runner::simulate_via,
    search::{ViaSearchParam, ViaSearchTarget},
};

/// Clearance kept between the antipad edge and the return vias when both can move (metres).
const ANTIPAD_TO_ROD_M: f64 = 0.05e-3;
/// Spacing of the resampled TDR residual (picoseconds).
const SAMPLE_PS: f64 = 1.0;
/// Relative parameter change of a probe run, large enough to stand clear of remeshing noise.
const PROBE_STEP: f64 = 0.1;
/// Largest relative parameter change of one Gauss–Newton step.
const MAX_STEP: f64 = 0.25;
/// Steps below this relative size are within remeshing noise and end the optimisation.
const MIN_STEP: f64 = 0.015;
/// Levenberg damping relative to the most sensitive parameter: holds back trades between
/// parameters that do nearly the same thing (pitch and ring, pad and antipad).
const DAMPING: f64 = 0.03;
/// Relative score improvement below which a refinement counts as stalled.
const MIN_GAIN: f64 = 0.05;
/// Stalled refinements that end the optimisation: what is left is remeshing noise.
const MAX_STALLS: usize = 2;
/// Relative error of the line impedance below which the trace is left alone.
const FEED_DEADBAND: f64 = 0.0075;

/// One tuned parameter and the range it may move in (metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViaOptimiseVar {
    pub param: ViaSearchParam,
    pub bounds: (f64, f64),
}

/// What [`ViaOptimiser`] tunes and when it stops.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaOptimiseSpec {
    /// Impedance wanted along the whole path (`Z0` or `Z_diff`); also becomes `port_ohms`.
    pub target_ohms: f64,
    /// Trace parameters to tune: any of one of [`Self::feed_choices`]. The others keep their value.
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

    /// The sets of trace parameters that can match the traces of `config`: both widths, or a
    /// pair's gap. The gap is one value for both ends, so it is only offered when they are the same
    /// line.
    pub fn feed_choices(config: &ViaConfig) -> Vec<Vec<ViaSearchParam>> {
        let mut out = vec![Self::TRACE_WIDTHS.to_vec()];
        if config.is_differential() && config.feeds_match() {
            out.push(vec![ViaSearchParam::TraceGap]);
        }
        out
    }

    /// Via body parameters of `config` that can be fitted, with whether each is tuned by default.
    ///
    /// The pad defaults to fixed because it trades off one-for-one against the antipad. A pair
    /// tunes both pitch and ring: either one alone stops raising the core once it outgrows the
    /// other. A board without planes has no antipad to tune.
    pub fn body_params(config: &ViaConfig) -> Vec<(ViaSearchParam, bool)> {
        let mut out = vec![(ViaSearchParam::RingRadius, true)];
        if config.is_differential() {
            out.push((ViaSearchParam::ViaPitch, true));
        }
        if config.has_antipad() {
            out.push((ViaSearchParam::AntipadRadius, true));
        }
        if config.has_exit_antipad() {
            let asymmetric = !config.feeds_match() || config.exit_antipad_radius_m.is_some();
            out.push((ViaSearchParam::ExitAntipadRadius, asymmetric));
        }
        out.push((ViaSearchParam::PadDiameter, false));
        out
    }

    /// Builds a spec tuning `feed` and `body`, with bounds derived from `config`'s clearances.
    pub fn new(
        config: &ViaConfig,
        target_ohms: f64,
        feed: &[ViaSearchParam],
        body: &[ViaSearchParam],
    ) -> Self {
        Self {
            target_ohms,
            feed: feed
                .iter()
                .map(|&param| ViaOptimiseVar {
                    param,
                    bounds: config.param_bounds(param),
                })
                .collect(),
            body: body
                .iter()
                .map(|&param| ViaOptimiseVar {
                    param,
                    bounds: joint_bounds(param, config, body),
                })
                .collect(),
            max_runs: 10,
            confirm_resolution_m: (config.resolution_m >= 0.1e-3 - 1e-9)
                .then_some(0.5 * config.resolution_m),
        }
    }

    /// The recommended parameters for `config`, targeting its `port_ohms`.
    pub fn default_for(config: &ViaConfig) -> Self {
        let body: Vec<_> = Self::body_params(config)
            .into_iter()
            .filter_map(|(p, on)| on.then_some(p))
            .collect();
        Self::new(config, config.port_ohms, &Self::TRACE_WIDTHS, &body)
    }

    /// Every stage in order, as far as it is known before anything has run.
    pub fn phases(&self) -> Vec<(ViaOptimiseStage, ViaOptimisePhase)> {
        let mut budget = self.max_runs.max(1);
        let mut out = vec![(ViaOptimiseStage::Original, ViaOptimisePhase::Waiting(1))];
        let probes = self.body.iter().map(|v| ViaOptimiseStage::Probe(v.param));
        for stage in std::iter::once(ViaOptimiseStage::WarmStart).chain(probes) {
            out.push((stage, ViaOptimisePhase::one_of(&mut budget)));
        }
        out.push((ViaOptimiseStage::Refine, ViaOptimisePhase::rest_of(budget)));
        if self.confirm_resolution_m.is_some() {
            out.push((ViaOptimiseStage::Confirm, ViaOptimisePhase::Waiting(1)));
        }
        out
    }
}

/// [`SearchDesign::param_bounds`](rf_math::SearchDesign::param_bounds), except that a clearance to
/// another *tuned* parameter is taken at that parameter's far end: the two move together and are
/// re-checked on every candidate.
fn joint_bounds(param: ViaSearchParam, config: &ViaConfig, body: &[ViaSearchParam]) -> (f64, f64) {
    let mut c = config.clone();
    let tuned = |p| body.contains(&p);
    match param {
        ViaSearchParam::RingRadius
            if tuned(ViaSearchParam::AntipadRadius) || tuned(ViaSearchParam::ExitAntipadRadius) =>
        {
            let lo = config.param_bounds(ViaSearchParam::AntipadRadius).0;
            if tuned(ViaSearchParam::AntipadRadius) {
                c.antipad_radius_m = lo;
            }
            if tuned(ViaSearchParam::ExitAntipadRadius) {
                c.exit_antipad_radius_m = Some(lo);
            }
        }
        ViaSearchParam::AntipadRadius | ViaSearchParam::ExitAntipadRadius
            if tuned(ViaSearchParam::RingRadius) =>
        {
            let hi = config.param_bounds(ViaSearchParam::RingRadius).1;
            c.set_param(ViaSearchParam::RingRadius, hi);
        }
        ViaSearchParam::PadDiameter if tuned(ViaSearchParam::AntipadRadius) => {
            c.antipad_radius_m = joint_bounds(ViaSearchParam::AntipadRadius, config, body).1;
        }
        _ => {}
    }
    c.param_bounds(param)
}

/// Why a run was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaOptimiseStage {
    /// The design the optimiser was started from, unchanged.
    Original,
    /// The original with its traces and core matched by the 2D models.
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
            Self::Probe(ViaSearchParam::RingRadius) => "Probe ring",
            Self::Probe(ViaSearchParam::ViaPitch) => "Probe pitch",
            Self::Probe(ViaSearchParam::AntipadRadius) => "Probe antipad",
            Self::Probe(ViaSearchParam::ExitAntipadRadius) => "Probe exit antipad",
            Self::Probe(ViaSearchParam::PadDiameter) => "Probe pad",
            Self::Probe(_) => "Probe",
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
    /// Being simulated: it is [`ViaOptimiser::next_candidate`].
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
pub struct ViaOptimisePoint {
    pub stage: ViaOptimiseStage,
    pub config: ViaConfig,
    pub metrics: ViaOptimiseMetrics,
    pub results: ViaResults,
}

impl ViaOptimisePoint {
    /// Impedance of the trace that `param` sets. The exit trace is read through the via, and a via
    /// that loses energy between the planes shifts that reading by 10% or more. So where both
    /// traces are the same line, the entry trace, read before the via, stands for both.
    fn line_ohms(&self, param: ViaSearchParam) -> f64 {
        let end = end_of(param);
        if end == FeedEnd::Exit && self.config.feeds_match_but_for_width() {
            let model = |end| model_ohms(&self.config, ViaSearchParam::TraceWidth(end));
            if let (Ok(entry), Ok(exit)) = (model(FeedEnd::Entry), model(FeedEnd::Exit)) {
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

/// Progress of a [`ViaOptimiser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViaOptimiseStatus {
    Running,
    /// No step is predicted to improve the best design beyond remeshing noise.
    Converged,
    /// `max_runs` was reached.
    RunLimit,
    /// [`ViaOptimiser::stop`] was called.
    Stopped,
    Failed(String),
}

pub use via_design::s11_limit_ghz;

/// One run reduced to what the fit needs.
struct Fit {
    /// `Z - Z_target` across the via, with the traces' own errors removed.
    residual: Vec<f64>,
    /// Body parameter values, in [`ViaOptimiseSpec::body`] order.
    x: Vec<f64>,
}

/// Where the fit's window sits on the TDR time axis (picoseconds).
struct Window {
    via_start: f64,
    via_end: f64,
    margin: f64,
    sigma: f64,
}

impl Window {
    fn of(config: &ViaConfig) -> Result<Self, String> {
        let transitions = config.transitions()?;
        Ok(Self {
            via_start: transitions[1].round_trip_s * 1e12,
            via_end: transitions[4].round_trip_s * 1e12,
            margin: config.tdr_margin_s(&transitions) * 1e12,
            sigma: config.tdr_edge_sigma_s() * 1e12,
        })
    }

    fn samples(&self) -> impl Iterator<Item = f64> + '_ {
        let n = ((self.via_end - self.via_start + 2.0 * self.margin) / SAMPLE_PS).round() as usize;
        (0..=n).map(|k| self.via_start - self.margin + k as f64 * SAMPLE_PS)
    }

    /// Shares of the reading at `t` that still see the entry trace and already see the exit trace,
    /// instead of the via: 1 on that trace, falling to 0 inside the via over one TDR edge (logistic
    /// stand-in for the Gaussian CDF).
    fn line_shares(&self, t: f64) -> [f64; 2] {
        let cdf = |u: f64| 1.0 / (1.0 + (-1.702 * u).exp());
        [1.0 - cdf((t - self.via_start) / self.sigma), cdf((t - self.via_end) / self.sigma)]
    }
}

fn sample_trace(trace: &[[f64; 2]], t: f64) -> f64 {
    let i = trace.partition_point(|p| p[0] < t).clamp(1, trace.len() - 1);
    let (a, b) = (trace[i - 1], trace[i]);
    let frac = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + frac * (b[1] - a[1])
}

/// Reduces a run to its metrics and the trace-corrected residual across the via.
fn measure(
    config: &ViaConfig,
    results: &ViaResults,
    target: f64,
) -> Result<(ViaOptimiseMetrics, Vec<f64>), String> {
    let tdr = results
        .tdr
        .as_ref()
        .filter(|t| t.by_time_ps.len() >= 2)
        .ok_or("the FDTD run produced no TDR curve")?;
    let entry_ohms = (tdr.entry_trace_ohms)
        .filter(|z| z.is_finite())
        .ok_or("the TDR curve does not resolve the entry trace")?;
    let exit_ohms = (tdr.exit_trace_ohms)
        .filter(|z| z.is_finite())
        .ok_or("the TDR curve does not resolve the exit trace")?;
    let window = Window::of(config)?;
    let line_errors = [entry_ohms - target, exit_ohms - target];
    let (mut sum_sq, mut peak, mut residual) = (0.0, 0.0f64, Vec::new());
    for t in window.samples() {
        let error = sample_trace(&tdr.by_time_ps, t) - target;
        if !error.is_finite() {
            return Err("the TDR curve has non-finite samples".to_owned());
        }
        sum_sq += error * error;
        peak = peak.max(error.abs());
        residual.push(error - dot(&line_errors, &window.line_shares(t)));
    }
    let via_rms_ohms = (sum_sq / residual.len() as f64).sqrt();
    let core_ohms = results
        .via_impedance
        .as_ref()
        .and_then(|v| v.median_z0_ohms)
        .or(tdr.via_core_ohms)
        .filter(|z| z.is_finite());
    Ok((
        ViaOptimiseMetrics {
            entry_ohms,
            exit_ohms,
            core_ohms,
            via_rms_ohms,
            via_peak_ohms: peak,
            worst_s11_db: results
                .sparams
                .as_ref()
                .and_then(|s| s.worst_s11_db_below(s11_limit_ghz(config))),
            worst_s21_db: results
                .sparams
                .as_ref()
                .and_then(|s| s.worst_s21_db_below(s11_limit_ghz(config))),
            score_ohms: via_rms_ohms.hypot((0.5 * dot(&line_errors, &line_errors)).sqrt()),
        },
        residual,
    ))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Minimises `|r + J u|² + λ|u|²` inside the box `lo..hi` by coordinate descent. `λ` ([`DAMPING`])
/// settles parameters whose columns are nearly parallel.
fn bounded_least_squares(
    jacobian: &[Vec<f64>],
    residual: &[f64],
    lo: &[f64],
    hi: &[f64],
) -> Vec<f64> {
    let n = jacobian.len();
    let h: Vec<Vec<f64>> = jacobian
        .iter()
        .map(|a| jacobian.iter().map(|b| dot(a, b)).collect())
        .collect();
    let g: Vec<f64> = jacobian.iter().map(|a| dot(a, residual)).collect();
    let damping = DAMPING * (0..n).map(|i| h[i][i]).fold(0.0, f64::max);
    let mut u = vec![0.0; n];
    for _ in 0..500 {
        for i in 0..n {
            let curvature = h[i][i] + damping;
            if curvature > 0.0 {
                let slope = g[i] + dot(&h[i], &u) - h[i][i] * u[i];
                u[i] = (-slope / curvature).clamp(lo[i], hi[i]);
            }
        }
    }
    u
}

/// Textbook impedance of the trace that `param` sets (either one for the gap, which only tunes
/// matching traces). Always the formula, so its ratio to a measurement means the same in every run.
fn model_ohms(config: &ViaConfig, param: ViaSearchParam) -> Result<f64, String> {
    Ok(config.formula_feed_line_analytics(end_of(param))?.0)
}

fn end_of(param: ViaSearchParam) -> FeedEnd {
    match param {
        ViaSearchParam::TraceWidth(end) => end,
        _ => FeedEnd::Entry,
    }
}

/// Finds the value of `param` in `bounds` giving a [`model_ohms`] of `z_ohms`. The impedance falls
/// with trace width and rises with trace gap.
fn solve_feed(
    config: &ViaConfig,
    param: ViaSearchParam,
    z_ohms: f64,
    bounds: (f64, f64),
) -> Result<f64, String> {
    let rising = param == ViaSearchParam::TraceGap;
    let mut probe = config.clone();
    let (mut lo, mut hi) = bounds;
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        probe.set_param(param, mid);
        if (model_ohms(&probe, param)? < z_ohms) == rising {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Frame-by-frame optimiser: simulate [`Self::next_candidate`], pass the results to
/// [`Self::record`], and repeat until [`Self::status`] is no longer running.
pub struct ViaOptimiser {
    spec: ViaOptimiseSpec,
    points: Vec<ViaOptimisePoint>,
    fits: Vec<Fit>,
    pending: Option<(ViaOptimiseStage, ViaConfig)>,
    /// The starting design as given, before its trace widths were pinned.
    original: ViaConfig,
    /// Warm start still to be run; `None` when the original already is that design.
    warm: Option<ViaConfig>,
    has_warm_start: bool,
    /// Index of the run the pending candidate steps away from.
    origin: usize,
    best: Option<usize>,
    /// `best` as it stood after each run.
    best_history: Vec<Option<usize>>,
    /// `d(residual) / d(relative change)` per body parameter; filled in by the probes.
    jacobian: Vec<Vec<f64>>,
    trust: f64,
    /// Refinements so far that gained less than [`MIN_GAIN`].
    stalls: usize,
    status: ViaOptimiseStatus,
    /// How the tuning ended, once it has: the status to report after the confirmation run.
    tuning_end: Option<ViaOptimiseStatus>,
}

impl ViaOptimiser {
    /// Validates `spec` and prepares the runs of `base` and its warm start, without simulating
    /// anything. The first candidate is `base` itself, so results already at hand can be
    /// [recorded](Self::record) straight away.
    pub fn new(base: &ViaConfig, spec: ViaOptimiseSpec) -> Result<Self, String> {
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
        let feed: Vec<_> = spec.feed.iter().map(|v| v.param).collect();
        let known = ViaOptimiseSpec::feed_choices(base)
            .iter()
            .any(|choice| feed.iter().all(|p| choice.contains(p)));
        if !known || (1..feed.len()).any(|i| feed[..i].contains(&feed[i])) {
            let names: Vec<_> = feed.iter().map(|p| p.label(base)).collect();
            return Err(format!("{} cannot match these traces", names.join(" and ")));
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

        // Pin the widths first, or automatic ones would be re-solved as the gap moves.
        let mut original = base.clone();
        original.port_ohms = spec.target_ohms;
        let mut start = original.clone();
        start.trace_width = TraceWidth::FixedM(base.trace_width_at(FeedEnd::Entry)?);
        start.exit_trace_width = Some(TraceWidth::FixedM(base.trace_width_at(FeedEnd::Exit)?));
        let reference = start.clone();

        let mut this = Self {
            spec,
            points: Vec::new(),
            fits: Vec::new(),
            pending: None,
            original,
            warm: None,
            has_warm_start: false,
            origin: 0,
            best: None,
            best_history: Vec::new(),
            jacobian: Vec::new(),
            trust: MAX_STEP,
            stalls: 0,
            status: ViaOptimiseStatus::Running,
            tuning_end: None,
        };
        for feed in &this.spec.feed {
            // Where the 2D solver has been over the original's trace, the formula is taken relative
            // to it, so a width already solved for the target stays.
            let solved = base.feed_line_analytics(end_of(feed.param))?.0;
            let model = model_ohms(&start, feed.param)? * this.spec.target_ohms / solved;
            let value = solve_feed(&start, feed.param, model, feed.bounds)?;
            start.set_param(feed.param, value);
        }
        let mut x: Vec<f64> = this
            .spec
            .body
            .iter()
            .map(|v| start.param_value(v.param).unwrap_or(v.bounds.0))
            .collect();
        if let Some(scale) = this.solve_core_scale(&start, this.spec.target_ohms) {
            for i in this.core_params() {
                x[i] *= scale;
            }
        }
        let warm = this.with_body(&start, &x);
        // A fixed neighbour can rule the 2D solution out; the starting geometry is then the best
        // valid guess.
        let warm = if warm.validate().is_ok() { warm } else { start };
        warm.validate()?;
        let moved = this.spec.feed.iter().chain(&this.spec.body).any(|v| {
            match (reference.param_value(v.param), warm.param_value(v.param)) {
                (Some(from), Some(to)) => (to / from - 1.0).abs() >= MIN_STEP,
                _ => true,
            }
        });
        this.has_warm_start = moved;
        this.warm = moved.then_some(warm);
        this.pending = Some((ViaOptimiseStage::Original, reference));
        Ok(this)
    }

    /// Like [`Self::new`], but refines the `WarmStart` candidate using the fast `via_25d` solver
    /// across all tuned body parameters (return ring, pitch, antipad, pad) before spending 3D FDTD
    /// runs. Falls back cleanly to [`Self::new`]'s 2D core warm start if 2.5D cannot improve it.
    pub fn with_25d_warm_start(base: &ViaConfig, spec: ViaOptimiseSpec) -> Result<Self, String> {
        let mut this = Self::new(base, spec)?;
        let body_params: Vec<_> = this.spec.body.iter().map(|v| v.param).collect();
        let seed = this.warm.as_ref().unwrap_or(&this.original);
        if let Ok(fitted) = via_25d::warm_start_via_3d(seed, this.spec.target_ohms, &body_params, 6)
            && fitted.validate().is_ok()
        {
            let reference = this.pending.as_ref().map(|(_, c)| c).unwrap_or(&this.original);
            let moved = this.spec.feed.iter().chain(&this.spec.body).any(|v| {
                match (reference.param_value(v.param), fitted.param_value(v.param)) {
                    (Some(from), Some(to)) => (to / from - 1.0).abs() >= MIN_STEP,
                    _ => true,
                }
            });
            this.has_warm_start = moved;
            this.warm = moved.then_some(fitted);
        }
        Ok(this)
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
    pub fn points(&self) -> &[ViaOptimisePoint] {
        &self.points
    }

    /// Index into [`Self::points`] of the best design so far.
    pub fn best_index(&self) -> Option<usize> {
        self.best
    }

    pub fn best(&self) -> Option<&ViaOptimisePoint> {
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

    /// Every stage in order: the runs made, the one being simulated, what is still to come, and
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

        let warm = made(Stage::WarmStart).unwrap_or_else(|| {
            if !self.has_warm_start {
                return Phase::Skipped("Same as the original");
            }
            tuning_over.unwrap_or_else(|| Phase::one_of(&mut budget))
        });
        out.push((Stage::WarmStart, warm));
        for (i, var) in self.spec.body.iter().enumerate() {
            let stage = Stage::Probe(var.param);
            let probe = made(stage).unwrap_or_else(|| {
                if i < self.jacobian.len() {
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

    /// What the user should know before adopting the best design: parameters that ended on a
    /// limit, a via that still misses the target, or a TDR match that cost return loss.
    pub fn caveats(&self) -> Vec<String> {
        let (Some(best), Some(first)) = (self.best(), self.points.first()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut at_limit: Vec<String> = Vec::new();
        for var in self.spec.feed.iter().chain(&self.spec.body) {
            let Some(x) = best.config.param_value(var.param) else {
                continue;
            };
            let at_rods = matches!(
                var.param,
                ViaSearchParam::AntipadRadius | ViaSearchParam::ExitAntipadRadius
            ) && x >= best.config.return_vias.inner_radius_m() - ANTIPAD_TO_ROD_M - 1e-9;
            if at_rods || x <= 1.005 * var.bounds.0 || x >= 0.995 * var.bounds.1 {
                at_limit.push(var.param.label(&best.config));
            }
        }
        if !at_limit.is_empty() {
            out.push(format!("At its limit: {}", at_limit.join(", ")));
        }
        let target = self.spec.target_ohms;
        for (end, name) in [(FeedEnd::Entry, "port 1"), (FeedEnd::Exit, "port 2")] {
            let misses = |ohms: f64| (ohms - target).abs() > 0.02 * target;
            let read = best.metrics.trace_ohms(end);
            let line_error = (read - target).abs();
            if misses(read) && !misses(best.line_ohms(ViaSearchParam::TraceWidth(end))) {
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

    /// The configuration to simulate next, and why.
    pub fn next_candidate(&self) -> Option<(ViaOptimiseStage, &ViaConfig)> {
        self.pending.as_ref().map(|(stage, c)| (*stage, c))
    }

    /// Ends the optimisation, keeping the runs made so far.
    pub fn stop(&mut self) {
        if self.is_running() {
            self.finish(ViaOptimiseStatus::Stopped);
        }
    }

    /// Ends the optimisation because a candidate could not be simulated.
    pub fn fail(&mut self, message: String) {
        self.finish(ViaOptimiseStatus::Failed(message));
    }

    fn finish(&mut self, status: ViaOptimiseStatus) {
        self.pending = None;
        self.status = status;
    }

    /// Records the results of [`Self::next_candidate`] and plans the next run.
    pub fn record(&mut self, results: ViaResults) -> &ViaOptimiseStatus {
        let Some((stage, config)) = self.pending.take() else {
            return &self.status;
        };
        let (metrics, residual) = match measure(&config, &results, self.spec.target_ohms) {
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
        self.fits.push(Fit {
            residual,
            x: self.body_values(&self.points[index].config),
        });
        // An original outside the allowed ranges is a reference only, not a design to return.
        let eligible = stage != ViaOptimiseStage::Original
            || self.warm.is_none()
            || self.within_bounds(&self.points[index].config);
        let improved = eligible
            && self
                .best
                .is_none_or(|b| score < self.points[b].metrics.score_ohms);

        match stage {
            ViaOptimiseStage::Probe(_) => {
                let i = self.jacobian.len();
                let u = self.relative_step(self.origin, index)[i];
                let column = self.fits[index]
                    .residual
                    .iter()
                    .zip(&self.fits[self.origin].residual)
                    .map(|(new, old)| (new - old) / u)
                    .collect();
                self.jacobian.push(column);
            }
            ViaOptimiseStage::Refine => {
                self.broyden_update(self.origin, index);
                let before = self.points[self.origin].metrics.score_ohms;
                if score > (1.0 - MIN_GAIN) * before {
                    self.stalls += 1;
                }
                if !improved {
                    let step = self.relative_step(self.origin, index);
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
        } else if index >= self.spec.max_runs.max(1) {
            self.conclude(ViaOptimiseStatus::RunLimit);
        } else {
            match self.plan_next() {
                Ok(Some(next)) => self.pending = Some(next),
                Ok(None) => self.conclude(ViaOptimiseStatus::Converged),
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
        let origin = self.best.ok_or("no run to continue from")?;
        self.origin = origin;
        let base = self.retuned_feed(origin)?;

        while self.jacobian.len() < self.spec.body.len() {
            let i = self.jacobian.len();
            if let Some(config) = self.plan_probe(&base, origin, i) {
                let param = self.spec.body[i].param;
                return Ok(Some((ViaOptimiseStage::Probe(param), config)));
            }
            // No room to move either way: a zero column holds the parameter where it is.
            self.jacobian
                .push(vec![0.0; self.fits[origin].residual.len()]);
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
        let x = &self.fits[origin].x;
        let (lo, hi): (Vec<f64>, Vec<f64>) = self
            .spec
            .body
            .iter()
            .zip(x)
            .map(|(v, &x)| {
                (
                    (v.bounds.0 / x - 1.0).clamp(-self.trust, 0.0),
                    (v.bounds.1 / x - 1.0).clamp(0.0, self.trust),
                )
            })
            .unzip();
        let u = bounded_least_squares(&self.jacobian, &self.fits[origin].residual, &lo, &hi);
        match self.valid_step(&base, x, &u) {
            Some(config) if self.largest_change(x, &config) >= MIN_STEP => refine(config),
            // Retuning the trace again after it did not help would repeat the same run.
            _ if feed_moved && self.points.iter().all(|p| p.config != base) => refine(base),
            _ => Ok(None),
        }
    }

    /// Candidate that moves only body parameter `i`, in the direction that should help.
    fn plan_probe(&self, base: &ViaConfig, origin: usize, i: usize) -> Option<ViaConfig> {
        let x = &self.fits[origin].x;
        let var = self.spec.body[i];
        // The core's 2D model says how far to go once its bias against 3D is known.
        let modelled = self.points[origin].metrics.core_ohms.and_then(|measured| {
            let predicted = base.coax_z0_2d()?.ok()?;
            let value = self.solve_core(base, i, self.spec.target_ohms * predicted / measured)?;
            Some(value / x[i] - 1.0)
        });
        let res = &self.fits[origin].residual;
        let split_antipad = self
            .spec
            .body
            .iter()
            .any(|v| v.param == ViaSearchParam::ExitAntipadRadius);
        let half = (res.len() / 2).max(1);
        // For split entry/exit antipads, steer each probe by its own half of the via window.
        let slice = match var.param {
            ViaSearchParam::AntipadRadius if split_antipad => &res[..half.min(res.len())],
            ViaSearchParam::ExitAntipadRadius => &res[res.len().saturating_sub(half)..],
            _ => res,
        };
        let mean_error: f64 = slice.iter().sum();
        // A larger pad adds capacitance; everything else here opens the via up.
        let raises_z = if var.param == ViaSearchParam::PadDiameter {
            -1.0
        } else {
            1.0
        };
        let direction = if mean_error < 0.0 { raises_z } else { -raises_z };
        let first = match modelled {
            Some(u) if u.abs() >= 0.5 * PROBE_STEP => u.clamp(-MAX_STEP, MAX_STEP),
            _ => direction * PROBE_STEP,
        };
        [first, -first.signum() * PROBE_STEP]
            .into_iter()
            .find_map(|u| {
                let mut step = vec![0.0; x.len()];
                step[i] = u.clamp(var.bounds.0 / x[i] - 1.0, var.bounds.1 / x[i] - 1.0);
                let config = self.valid_step(base, x, &step)?;
                let moved = self.body_values(&config)[i] / x[i] - 1.0;
                (moved.abs() >= 0.3 * PROBE_STEP).then_some(config)
            })
    }

    /// `base` with the body at `x * (1 + u)`, backing off towards `x` until the geometry is valid.
    fn valid_step(&self, base: &ViaConfig, x: &[f64], u: &[f64]) -> Option<ViaConfig> {
        (0..5).find_map(|halvings| {
            let scale = 0.5f64.powi(halvings);
            let moved: Vec<f64> = x
                .iter()
                .zip(u)
                .map(|(x, u)| x * (1.0 + scale * u))
                .collect();
            let config = self.with_body(base, &moved);
            config.validate().is_ok().then_some(config)
        })
    }

    /// Sets the body parameters on a copy of `base`, keeping a tuned antipad clear of the rods.
    fn with_body(&self, base: &ViaConfig, x: &[f64]) -> ViaConfig {
        let mut config = base.clone();
        for (var, &value) in self.spec.body.iter().zip(x) {
            config.set_param(var.param, value.clamp(var.bounds.0, var.bounds.1));
        }
        let limit = config.return_vias.inner_radius_m() - ANTIPAD_TO_ROD_M;
        if self
            .spec
            .body
            .iter()
            .any(|v| v.param == ViaSearchParam::AntipadRadius)
        {
            config.antipad_radius_m = config.antipad_radius_m.min(limit);
        }
        if self
            .spec
            .body
            .iter()
            .any(|v| v.param == ViaSearchParam::ExitAntipadRadius)
            && let Some(r_exit) = &mut config.exit_antipad_radius_m
        {
            *r_exit = (*r_exit).min(limit);
        }
        config
    }

    fn within_bounds(&self, config: &ViaConfig) -> bool {
        self.spec.feed.iter().chain(&self.spec.body).all(|v| {
            config.param_value(v.param).is_some_and(|x| {
                (v.bounds.0 * (1.0 - 1e-6)..=v.bounds.1 * (1.0 + 1e-6)).contains(&x)
            })
        })
    }

    fn body_values(&self, config: &ViaConfig) -> Vec<f64> {
        self.spec
            .body
            .iter()
            .map(|v| config.param_value(v.param).unwrap_or(f64::NAN))
            .collect()
    }

    fn largest_change(&self, x: &[f64], config: &ViaConfig) -> f64 {
        self.body_values(config)
            .iter()
            .zip(x)
            .map(|(new, old)| (new / old - 1.0).abs())
            .fold(0.0, f64::max)
    }

    fn relative_step(&self, from: usize, to: usize) -> Vec<f64> {
        self.fits[to]
            .x
            .iter()
            .zip(&self.fits[from].x)
            .map(|(new, old)| new / old - 1.0)
            .collect()
    }

    /// Corrects the Jacobian so it reproduces the step `from -> to` exactly.
    fn broyden_update(&mut self, from: usize, to: usize) {
        let u = self.relative_step(from, to);
        let norm_sq = dot(&u, &u);
        if norm_sq < 1e-8 {
            return;
        }
        // Short lines can clip the window by a sample between runs, so stop at the shortest.
        let samples = (self.jacobian.iter().map(Vec::len))
            .chain([from, to].map(|i| self.fits[i].residual.len()))
            .min()
            .unwrap_or(0);
        for k in 0..samples {
            let actual = self.fits[to].residual[k] - self.fits[from].residual[k];
            let predicted: f64 = self.jacobian.iter().zip(&u).map(|(c, u)| c[k] * u).sum();
            let miss = (actual - predicted) / norm_sq;
            for (column, u) in self.jacobian.iter_mut().zip(&u) {
                column[k] += miss * u;
            }
        }
    }

    /// Run `index`'s design with the best traces known, each found on its own.
    fn retuned_feed(&self, index: usize) -> Result<ViaConfig, String> {
        let mut config = self.points[index].config.clone();
        for feed in &self.spec.feed {
            config.set_param(feed.param, self.best_trace(feed)?);
        }
        Ok(config)
    }

    /// The best value known for a trace parameter: that of the run whose line came closest to the
    /// target, corrected by its measured impedance if that has not been tried yet. On a coarse
    /// mesh a correction can land on the same cells and do nothing, or tip the trace onto other
    /// cells, so once one fails to halve the line's error the trace is left where it read best.
    fn best_trace(&self, feed: &ViaOptimiseVar) -> Result<f64, String> {
        let target = self.spec.target_ohms;
        let line_error = |p: &ViaOptimisePoint| (p.line_ohms(feed.param) - target).abs();
        let (closest, point) = (self.points.iter().enumerate())
            .min_by(|(_, a), (_, b)| line_error(a).total_cmp(&line_error(b)))
            .ok_or("no run to take the traces from")?;
        let value = point
            .config
            .param_value(feed.param)
            .ok_or("the trace parameter is missing from a saved run")?;
        // The warm start comes from the 2D model, not from correcting the original.
        let untried = self.points[closest + 1..].iter().all(|p| {
            p.stage == ViaOptimiseStage::WarmStart
                || p.config.param_value(feed.param) == Some(value)
        });
        let from_model =
            matches!(point.stage, ViaOptimiseStage::Original | ViaOptimiseStage::WarmStart);
        let responds = from_model
            || (self.points.iter())
                .filter(|p| p.config.param_value(feed.param) != Some(value))
                .all(|p| line_error(point) <= 0.5 * line_error(p));
        if untried && responds && line_error(point) > FEED_DEADBAND * target {
            let scale = target / point.line_ohms(feed.param);
            let model = model_ohms(&point.config, feed.param)? * scale;
            return solve_feed(&point.config, feed.param, model, feed.bounds);
        }
        // The original's own value may lie outside the range allowed for new designs.
        Ok(value.clamp(feed.bounds.0, feed.bounds.1))
    }

    /// Indices of the tuned parameters that set the core's 2D cross-section. None when the via
    /// crosses fewer than two planes: it then has no core, so the 2D model doesn't describe it.
    fn core_params(&self) -> Vec<usize> {
        if self.original.core_planes().is_none() {
            return Vec::new();
        }
        (0..self.spec.body.len())
            .filter(|&i| {
                matches!(
                    self.spec.body[i].param,
                    ViaSearchParam::RingRadius | ViaSearchParam::ViaPitch
                )
            })
            .collect()
    }

    /// Value of body parameter `i` for which the 2D core model gives `z_ohms` (or comes closest).
    /// `None` when the parameter or geometry has no 2D core model.
    fn solve_core(&self, config: &ViaConfig, i: usize, z_ohms: f64) -> Option<f64> {
        if !self.core_params().contains(&i) {
            return None;
        }
        let var = self.spec.body[i];
        let target = ViaSearchTarget::CoaxViaZ0;
        let spec = SearchSpec {
            bounds: var.bounds,
            ..SearchSpec::new(config, var.param, target, z_ohms, 0.5)
        };
        Some(SearchEstimate::solve(config, &spec)?.param_value)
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
        for _ in 0..20 {
            let mid = (lo * hi).sqrt();
            for (&i, x) in core.iter().zip(&values) {
                probe.set_param(self.spec.body[i].param, x * mid);
            }
            // Below the target, or too tight to solve: open up.
            match probe.coax_z0_2d()? {
                Ok(z) if z >= z_ohms => hi = mid,
                _ => lo = mid,
            }
        }
        Some((lo * hi).sqrt())
    }
}

/// Headless entry point: runs a [`ViaOptimiser`] on 3D FDTD until it finishes.
pub async fn optimise_via_fdtd(
    ctx: &GpuContext,
    base: &ViaConfig,
    spec: ViaOptimiseSpec,
) -> Result<ViaOptimiser, String> {
    // The optimiser starts from the widths the original simulates with.
    base.solve_auto_widths_2d()?;
    let mut optimiser = ViaOptimiser::with_25d_warm_start(base, spec)?;
    while let Some((_, config)) = optimiser.next_candidate() {
        let results = simulate_via(ctx, config).await?;
        optimiser.record(results);
    }
    match optimiser.status() {
        ViaOptimiseStatus::Failed(message) => Err(message.clone()),
        _ => Ok(optimiser),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::results::{PortVoltages, TdrResult, ViaImpedanceResult};
    use ec_fdtd_3d::MeshSummary;

    fn spec_for(config: &ViaConfig) -> ViaOptimiseSpec {
        ViaOptimiseSpec {
            confirm_resolution_m: None,
            ..ViaOptimiseSpec::default_for(config)
        }
    }

    /// Stand-in solver with the behaviour measured in 3D FDTD: lines and core read a few percent
    /// off their analytical values, each kind of line by its own amount, and each pad adds a dip that a larger antipad (or smaller pad)
    /// removes, smeared by the TDR edge.
    fn fake_run(config: &ViaConfig) -> ViaResults {
        let w = Window::of(config).unwrap();
        let line = 0.982 * config.feed_impedance_ohms().unwrap();
        let exit_bias = if config.feeds_match_but_for_width() { 0.982 } else { 0.95 };
        let exit = exit_bias * config.exit_feed_impedance_ohms().unwrap();
        let core = 0.95 * config.coax_z0_2d().map_or(1.1 * line, Result::unwrap);
        let z0 = config.port_ohms;
        let dip = z0
            * (0.6 * (config.antipad_radius_m * 1e3 - 0.95)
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
        let ratio = |c: &ViaConfig| c.via_pitch_m().unwrap() / c.return_vias.radius_m;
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
        if let crate::ViaTopology::Differential { via_pitch_m, .. } = &mut config.topology {
            *via_pitch_m = 1.5e-3;
        }
        let body = [ViaSearchParam::RingRadius, ViaSearchParam::AntipadRadius];
        let choices = ViaOptimiseSpec::feed_choices(&config);
        assert_eq!(choices.len(), 2);
        for feed in choices {
            let mut spec = ViaOptimiseSpec::new(&config, 100.0, &feed, &body);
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
            if feed == [ViaSearchParam::TraceGap] {
                assert_eq!(
                    best.resolved_trace_width_m(),
                    config.resolved_trace_width_m(),
                    "tuning the gap must leave the width alone"
                );
            } else {
                assert_eq!(best.trace_gap_m(), config.trace_gap_m());
            }
        }
    }

    /// A microstrip and a stripline start at widths of their own and are corrected by their own
    /// readings, in the runs that fit the via.
    #[test]
    fn traces_on_different_layers_are_tuned_separately() {
        use crate::ViaPreset;
        let preset = |p| ViaConfig { resolution_m: 0.1e-3, ..ViaConfig::from_preset(p) };
        let config = preset(ViaPreset::FourLayerToInner);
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

        // One gap can't match two different lines.
        let pair = preset(ViaPreset::FourLayerToInnerDifferential);
        assert_eq!(ViaOptimiseSpec::feed_choices(&pair), [ViaOptimiseSpec::TRACE_WIDTHS.to_vec()]);
        let gap = ViaOptimiseSpec::new(&pair, 100.0, &[ViaSearchParam::TraceGap], &[]);
        assert!(ViaOptimiser::new(&pair, gap).is_err());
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
        let spec = ViaOptimiseSpec::default_for(&config);
        let [ring, antipad] =
            [ViaSearchParam::RingRadius, ViaSearchParam::AntipadRadius].map(Stage::Probe);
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
        let spec = ViaOptimiseSpec::default_for(&pair);
        let mut opt = ViaOptimiser::new(&pair, spec).unwrap();
        opt.record(fake_run(&pair));
        assert_eq!(opt.phases()[1], (Stage::WarmStart, Phase::Current));
        opt.stop();
        let phases = opt.phases();
        assert_eq!(phases[0].1, Phase::Run(0));
        assert!(phases[1..].iter().all(|p| p.1 == Phase::Skipped("Cancelled before it")), "{phases:?}");
    }

    #[test]
    fn interchangeable_pad_and_antipad_stay_stable() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let body: Vec<_> = ViaOptimiseSpec::body_params(&config)
            .into_iter()
            .map(|(p, _)| p)
            .collect();
        assert!(body.contains(&ViaSearchParam::PadDiameter));
        let mut spec =
            ViaOptimiseSpec::new(&config, 50.0, &ViaOptimiseSpec::TRACE_WIDTHS, &body);
        spec.confirm_resolution_m = None;
        let opt = run_fake(&config, spec);
        assert!(opt.best().unwrap().metrics.via_rms_ohms < 0.6);
    }

    /// The 2D core model describes a via between two planes, and antipads are holes in planes:
    /// without them neither may cost a run.
    #[test]
    fn a_board_without_planes_has_no_antipad_and_no_core_to_warm_start_from() {
        let preset = ViaConfig::from_preset(crate::ViaPreset::TwoLayerDifferential);
        let config = ViaConfig { resolution_m: 0.1e-3, ..preset };
        assert!(config.coax_z0_2d().is_some(), "the pair alone still has a 2D impedance");
        let spec = spec_for(&config);
        let body: Vec<_> = spec.body.iter().map(|v| v.param).collect();
        assert_eq!(body, [ViaSearchParam::RingRadius, ViaSearchParam::ViaPitch]);
        let mut opt = ViaOptimiser::new(&config, spec).unwrap();
        opt.record(fake_run(&config));
        let (stage, next) = opt.next_candidate().unwrap();
        assert_eq!(stage, ViaOptimiseStage::Probe(ViaSearchParam::RingRadius));
        assert_eq!(next.via_pitch_m(), config.via_pitch_m());

        let antipad = ViaOptimiseSpec::new(&config, 100.0, &[], &[ViaSearchParam::AntipadRadius]);
        assert!(ViaOptimiser::new(&config, antipad).is_err());
    }

    #[test]
    fn budget_stop_still_confirms_the_best_design_on_a_finer_mesh() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let spec = ViaOptimiseSpec {
            max_runs: 2,
            ..ViaOptimiseSpec::default_for(&config)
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
            ViaOptimiser::new(&config, ViaOptimiseSpec::new(&config, 50.0, feed, body))
        };
        assert!(new(&[], &[]).is_err());
        assert!(new(&[ViaSearchParam::TraceGap], &[]).is_err());
        let w1 = ViaOptimiseSpec::TRACE_WIDTHS[0];
        assert!(new(&[w1, w1], &[]).is_err());
        assert!(new(&[], &[ViaSearchParam::ViaPitch]).is_err());

        let mut opt = new(&[], &[ViaSearchParam::AntipadRadius]).unwrap();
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
        let cage = config.return_vias.radius_m;
        spec.body[0].bounds = (cage, cage + 1e-6);
        let opt = run_fake(&config, spec);
        assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
        let best = opt.best().unwrap();
        assert!((best.config.return_vias.radius_m - cage).abs() < 2e-6);
        assert!(opt.caveats()[0].contains("Return ring radius"), "{:?}", opt.caveats());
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
            ..ViaConfig::from_preset(crate::ViaPreset::FourLayerToInner)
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
            ..ViaConfig::from_preset(crate::ViaPreset::TwoLayer)
        };
        let width = |c: &ViaConfig, end| c.trace_width_at(end).unwrap();
        // Also from different widths, which are still the same line otherwise.
        let uneven = ViaConfig { exit_trace_width: Some(TraceWidth::FixedM(0.25e-3)), ..config.clone() };
        assert!(!uneven.feeds_match() && uneven.feeds_match_but_for_width());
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
            .find(|v| v.param == ViaSearchParam::AntipadRadius)
            .unwrap();
        antipad.bounds = (0.6 * good.antipad_radius_m, 0.8 * good.antipad_radius_m);
        let opt = run_fake(&good, spec);
        assert!(opt.best_index().unwrap() > 0);
        assert!(opt.best().unwrap().metrics.score_ohms > opt.points()[0].metrics.score_ohms);
        for p in &opt.points()[1..] {
            assert!(opt.within_bounds(&p.config), "{:?}", p.stage);
        }
    }

    #[test]
    fn outcomes_follow_the_score_and_point_out_a_better_s11() {
        let config = ViaConfig::coax_4layer(0.1e-3);
        let mut opt = run_fake(&config, ViaOptimiseSpec::default_for(&config));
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

    #[test]
    fn bounded_least_squares_respects_the_box() {
        let j = vec![vec![1.0, 0.0], vec![0.0, 2.0]];
        let u = bounded_least_squares(&j, &[-1.0, -1.0], &[-0.2, -1.0], &[0.2, 1.0]);
        assert!((u[0] - 0.2).abs() < 1e-12);
        // Undamped minimum 0.5, pulled in by the damping on the stronger column.
        assert!((u[1] - 0.5 / (1.0 + DAMPING)).abs() < 1e-12);
    }
}
