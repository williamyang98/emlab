//! Fast Joint TDR Optimiser for `via_25d`: fits the via body (return ring, pitch, antipad, pad)
//! and traces together using damped Gauss–Newton with Broyden Jacobian updates over the synthetic
//! TDR via window. Runs in ~1–2 seconds and also powers `via_3d`'s `ViaOptimiser` warm start.
//!
//! Design overview: @design(via_25d_solver).

use rf_math::SearchDesign as _;
use via_design::{FeedEnd, TraceWidth, ViaConfig, ViaSearchParam, s11_limit_ghz};

use crate::{Via25dConfig, Via25dResults, run_sync};

const ANTIPAD_TO_ROD_M: f64 = 0.05e-3;
const SAMPLE_PS: f64 = 1.0;
const PROBE_STEP: f64 = 0.08;
const MAX_STEP: f64 = 0.25;
const MIN_STEP: f64 = 0.01;
const DAMPING: f64 = 0.03;
const MIN_GAIN: f64 = 0.03;
const MAX_STALLS: usize = 2;

/// One tuned parameter and its allowed range (metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Via25dOptimiseVar {
    pub param: ViaSearchParam,
    pub bounds: (f64, f64),
}

/// What [`Via25dOptimiser`] tunes and when it stops.
#[derive(Clone, Debug, PartialEq)]
pub struct Via25dOptimiseSpec {
    pub target_ohms: f64,
    pub body: Vec<Via25dOptimiseVar>,
    pub max_runs: usize,
}

impl Via25dOptimiseSpec {
    /// Body parameters available on `via`, with whether each is enabled by default.
    pub fn body_params(via: &ViaConfig) -> Vec<(ViaSearchParam, bool)> {
        let mut out = vec![(ViaSearchParam::RingRadius, true)];
        if via.is_differential() {
            out.push((ViaSearchParam::ViaPitch, true));
        }
        if via.has_antipad() {
            out.push((ViaSearchParam::AntipadRadius, true));
        }
        if via.has_exit_antipad() {
            let asymmetric = !via.feeds_match() || via.exit_antipad_radius_m.is_some();
            out.push((ViaSearchParam::ExitAntipadRadius, asymmetric));
        }
        out.push((ViaSearchParam::PadDiameter, false));
        out
    }

    pub fn new(via: &ViaConfig, target_ohms: f64, body: &[ViaSearchParam]) -> Self {
        Self {
            target_ohms,
            body: body
                .iter()
                .map(|&param| Via25dOptimiseVar {
                    param,
                    bounds: joint_bounds(param, via, body),
                })
                .collect(),
            max_runs: 10,
        }
    }

    pub fn default_for(via: &ViaConfig) -> Self {
        let body: Vec<_> = Self::body_params(via)
            .into_iter()
            .filter_map(|(p, on)| on.then_some(p))
            .collect();
        Self::new(via, via.port_ohms, &body)
    }
}

fn joint_bounds(param: ViaSearchParam, via: &ViaConfig, body: &[ViaSearchParam]) -> (f64, f64) {
    let mut c = via.clone();
    let tuned = |p| body.contains(&p);
    match param {
        ViaSearchParam::RingRadius
            if tuned(ViaSearchParam::AntipadRadius) || tuned(ViaSearchParam::ExitAntipadRadius) =>
        {
            let lo = via.param_bounds(ViaSearchParam::AntipadRadius).0;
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
            let hi = via.param_bounds(ViaSearchParam::RingRadius).1;
            c.set_param(ViaSearchParam::RingRadius, hi);
        }
        ViaSearchParam::PadDiameter if tuned(ViaSearchParam::AntipadRadius) => {
            c.antipad_radius_m = joint_bounds(ViaSearchParam::AntipadRadius, via, body).1;
        }
        _ => {}
    }
    c.param_bounds(param)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Via25dOptimiseStage {
    Original,
    Probe(ViaSearchParam),
    Refine,
}

impl Via25dOptimiseStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::Probe(ViaSearchParam::RingRadius) => "Probe ring",
            Self::Probe(ViaSearchParam::ViaPitch) => "Probe pitch",
            Self::Probe(ViaSearchParam::AntipadRadius) => "Probe antipad",
            Self::Probe(ViaSearchParam::ExitAntipadRadius) => "Probe exit antipad",
            Self::Probe(ViaSearchParam::PadDiameter) => "Probe pad",
            Self::Probe(_) => "Probe",
            Self::Refine => "Refine",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Via25dOptimiseStatus {
    Running,
    Converged,
    RunLimit,
    Stopped,
    Failed(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Via25dOptimiseMetrics {
    pub entry_ohms: f64,
    pub exit_ohms: f64,
    pub core_ohms: f64,
    pub via_rms_ohms: f64,
    pub via_peak_ohms: f64,
    pub worst_s11_db: Option<f64>,
    pub worst_s21_db: Option<f64>,
    pub score_ohms: f64,
}

#[derive(Clone, Debug)]
pub struct Via25dOptimisePoint {
    pub stage: Via25dOptimiseStage,
    pub config: Via25dConfig,
    pub metrics: Via25dOptimiseMetrics,
    pub results: Via25dResults,
}

struct Fit {
    residual: Vec<f64>,
    x: Vec<f64>,
}

struct Window {
    via_start: f64,
    via_end: f64,
    margin: f64,
    sigma: f64,
}

impl Window {
    fn of(via: &ViaConfig) -> Result<Self, String> {
        let transitions = via.transitions()?;
        Ok(Self {
            via_start: transitions[1].round_trip_s * 1e12,
            via_end: transitions[4].round_trip_s * 1e12,
            margin: via.tdr_margin_s(&transitions) * 1e12,
            sigma: via.tdr_edge_sigma_s() * 1e12,
        })
    }

    fn samples(&self) -> impl Iterator<Item = f64> + '_ {
        let n = ((self.via_end - self.via_start + 2.0 * self.margin) / SAMPLE_PS).round() as usize;
        (0..=n).map(|k| self.via_start - self.margin + k as f64 * SAMPLE_PS)
    }

    fn line_shares(&self, t: f64) -> [f64; 2] {
        let cdf = |u: f64| 1.0 / (1.0 + (-1.702 * u).exp());
        [
            1.0 - cdf((t - self.via_start) / self.sigma),
            cdf((t - self.via_end) / self.sigma),
        ]
    }
}

fn sample_trace(trace: &[[f64; 2]], t: f64) -> f64 {
    let i = trace.partition_point(|p| p[0] < t).clamp(1, trace.len() - 1);
    let (a, b) = (trace[i - 1], trace[i]);
    let frac = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + frac * (b[1] - a[1])
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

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

fn measure(
    config: &Via25dConfig,
    results: &Via25dResults,
    target: f64,
) -> Result<(Via25dOptimiseMetrics, Vec<f64>), String> {
    let tdr = &results.tdr;
    if tdr.by_time_ps.len() < 2 {
        return Err("the 2.5D solve produced no TDR curve".to_owned());
    }
    let entry_ohms = tdr.entry_trace_ohms.unwrap_or(results.entry_feed.z_ohms);
    let exit_ohms = tdr.exit_trace_ohms.unwrap_or(results.exit_feed.z_ohms);
    let window = Window::of(&config.via)?;
    let line_errors = [entry_ohms - target, exit_ohms - target];
    let (mut sum_sq, mut peak, mut residual) = (0.0, 0.0_f64, Vec::new());
    for t in window.samples() {
        let error = sample_trace(&tdr.by_time_ps, t) - target;
        if !error.is_finite() {
            return Err("the TDR curve has non-finite samples".to_owned());
        }
        sum_sq += error * error;
        peak = peak.max(error.abs());
        residual.push(error - dot(&line_errors, &window.line_shares(t)));
    }
    let via_rms_ohms = (sum_sq / residual.len().max(1) as f64).sqrt();
    let lim = s11_limit_ghz(&config.via);
    Ok((
        Via25dOptimiseMetrics {
            entry_ohms,
            exit_ohms,
            core_ohms: results.network.core_z_ohms,
            via_rms_ohms,
            via_peak_ohms: peak,
            worst_s11_db: results.sparams.worst_s11_db_below(lim),
            worst_s21_db: results.sparams.worst_s21_db_below(lim),
            score_ohms: via_rms_ohms,
        },
        residual,
    ))
}

/// Step-by-step fast Joint TDR optimiser for [`Via25dConfig`].
pub struct Via25dOptimiser {
    spec: Via25dOptimiseSpec,
    points: Vec<Via25dOptimisePoint>,
    fits: Vec<Fit>,
    pending: Option<(Via25dOptimiseStage, Via25dConfig)>,
    origin: usize,
    best: Option<usize>,
    jacobian: Vec<Vec<f64>>,
    trust: f64,
    stalls: usize,
    status: Via25dOptimiseStatus,
}

impl Via25dOptimiser {
    pub fn new(base: &Via25dConfig, spec: Via25dOptimiseSpec) -> Result<Self, String> {
        if !spec.target_ohms.is_finite() || spec.target_ohms <= 0.0 {
            return Err("target impedance must be finite and positive".to_owned());
        }
        if spec.body.is_empty() {
            return Err("choose at least one via parameter to optimise".to_owned());
        }
        base.validate()?;

        let mut start = base.clone();
        start.via.port_ohms = spec.target_ohms;
        // Auto-size feeds for the target if they were already auto-sized
        for width in [
            Some(&mut start.via.trace_width),
            start.via.exit_trace_width.as_mut(),
        ] {
            if let Some(TraceWidth::AutoTargetOhms(z)) = width {
                *z = spec.target_ohms;
            }
        }
        // Pin solved feed widths so they don't re-search every step
        let w_in = start.via.solve_feed_2d(FeedEnd::Entry)?.width_m;
        let w_out = start.via.solve_feed_2d(FeedEnd::Exit)?.width_m;
        start.via.trace_width = TraceWidth::FixedM(w_in);
        start.via.exit_trace_width = Some(TraceWidth::FixedM(w_out));

        Ok(Self {
            spec,
            points: Vec::new(),
            fits: Vec::new(),
            pending: Some((Via25dOptimiseStage::Original, start)),
            origin: 0,
            best: None,
            jacobian: Vec::new(),
            trust: MAX_STEP,
            stalls: 0,
            status: Via25dOptimiseStatus::Running,
        })
    }

    pub fn spec(&self) -> &Via25dOptimiseSpec {
        &self.spec
    }

    pub fn status(&self) -> &Via25dOptimiseStatus {
        &self.status
    }

    pub fn is_running(&self) -> bool {
        self.status == Via25dOptimiseStatus::Running
    }

    pub fn points(&self) -> &[Via25dOptimisePoint] {
        &self.points
    }

    pub fn best_index(&self) -> Option<usize> {
        self.best
    }

    pub fn best(&self) -> Option<&Via25dOptimisePoint> {
        self.points.get(self.best?)
    }

    pub fn next_candidate(&self) -> Option<&Via25dConfig> {
        self.pending.as_ref().map(|(_, c)| c)
    }

    pub fn stop(&mut self) {
        if self.is_running() {
            self.status = Via25dOptimiseStatus::Stopped;
            self.pending = None;
        }
    }

    pub fn fail(&mut self, msg: impl Into<String>) {
        self.status = Via25dOptimiseStatus::Failed(msg.into());
        self.pending = None;
    }

    fn body_vec(&self, cfg: &Via25dConfig) -> Vec<f64> {
        self.spec
            .body
            .iter()
            .map(|v| cfg.via.param_value(v.param).unwrap_or(v.bounds.0))
            .collect()
    }

    fn with_body(&self, base: &Via25dConfig, x: &[f64]) -> Via25dConfig {
        let mut c = base.clone();
        for (var, &val) in self.spec.body.iter().zip(x) {
            c.via.set_param(var.param, val.clamp(var.bounds.0, var.bounds.1));
        }
        // Keep antipad(s) clear of return vias when moving together
        let max_anti = c.via.return_vias.inner_radius_m() - ANTIPAD_TO_ROD_M;
        if max_anti > c.via.barrel_radius_m + 0.05e-3 {
            if c.via.antipad_radius_m > max_anti {
                c.via.antipad_radius_m = max_anti;
            }
            if let Some(r_exit) = &mut c.via.exit_antipad_radius_m
                && *r_exit > max_anti
            {
                *r_exit = max_anti;
            }
        }
        c
    }

    fn valid_step(&self, base: &Via25dConfig, x0: &[f64], u: &[f64]) -> Option<Via25dConfig> {
        let mut scale = 1.0;
        for _ in 0..8 {
            let x: Vec<f64> = x0
                .iter()
                .zip(u)
                .enumerate()
                .map(|(i, (&xi, &ui))| {
                    let (lo, hi) = self.spec.body[i].bounds;
                    (xi * (1.0 + scale * ui)).clamp(lo, hi)
                })
                .collect();
            let cand = self.with_body(base, &x);
            if cand.validate().is_ok() {
                return Some(cand);
            }
            scale *= 0.5;
        }
        None
    }

    /// Records the results of [`Self::next_candidate`] and plans the next run.
    pub fn record(&mut self, results: Via25dResults) -> Result<(), String> {
        let Some((stage, config)) = self.pending.take() else {
            return Ok(());
        };
        let (metrics, residual) = measure(&config, &results, self.spec.target_ohms)?;
        let x = self.body_vec(&config);
        let idx = self.points.len();
        let prev_best_score = self.best().map(|p| p.metrics.score_ohms);
        let improved = prev_best_score.is_none_or(|s| metrics.score_ohms < s);
        if improved {
            self.best = Some(idx);
        }

        // Update Jacobian from probe or Broyden update on refine
        match stage {
            Via25dOptimiseStage::Original => {}
            Via25dOptimiseStage::Probe(param) => {
                if let Some(p_idx) = self.spec.body.iter().position(|v| v.param == param) {
                    let origin = &self.fits[self.origin];
                    let rel = (x[p_idx] - origin.x[p_idx]) / origin.x[p_idx].max(1e-12);
                    // Zip safely handles 1-sample window length shifts (e.g. when probing
                    // `PadDiameter` or `ViaPitch` shifts `ViaConfig::transitions()` by ~1 ps).
                    let col: Vec<f64> = if rel.abs() > 1e-6 {
                        residual
                            .iter()
                            .zip(&origin.residual)
                            .map(|(&r, &r0)| (r - r0) / rel)
                            .collect()
                    } else {
                        vec![0.0; origin.residual.len()]
                    };
                    if self.jacobian.len() <= p_idx {
                        self.jacobian.resize(p_idx + 1, Vec::new());
                    }
                    self.jacobian[p_idx] = col;
                }
            }
            Via25dOptimiseStage::Refine => {
                let origin = &self.fits[self.origin];
                if self.jacobian.len() == self.spec.body.len() {
                    let u: Vec<f64> = x
                        .iter()
                        .zip(&origin.x)
                        .map(|(&xi, &x0)| (xi - x0) / x0.max(1e-12))
                        .collect();
                    let u2 = dot(&u, &u);
                    // Bound by the shortest vector across all Jacobian columns and both residuals
                    // so a 1-sample window length change never indexes out of bounds.
                    let n_res = self
                        .jacobian
                        .iter()
                        .map(Vec::len)
                        .chain([residual.len(), origin.residual.len()])
                        .min()
                        .unwrap_or(0);
                    if u2 > 1e-10 && n_res > 0 {
                        let mut pred = vec![0.0; n_res];
                        for (col, &ui) in self.jacobian.iter().zip(&u) {
                            for (p, &j) in pred.iter_mut().zip(&col[..n_res]) {
                                *p += j * ui;
                            }
                        }
                        for (col, &ui) in self.jacobian.iter_mut().zip(&u) {
                            let factor = ui / u2;
                            for k in 0..n_res {
                                let dr = (residual[k] - origin.residual[k]) - pred[k];
                                col[k] += dr * factor;
                            }
                        }
                    }
                }
                let gain = prev_best_score
                    .map_or(1.0, |s| (s - metrics.score_ohms) / s.max(1e-9));
                if !improved {
                    self.trust *= 0.5;
                    self.stalls += 1;
                } else if gain < MIN_GAIN {
                    self.stalls += 1;
                } else {
                    self.stalls = 0;
                    self.trust = (self.trust * 1.25).min(MAX_STEP);
                }
            }
        }

        self.fits.push(Fit { residual, x });
        self.points.push(Via25dOptimisePoint {
            stage,
            config,
            metrics,
            results,
        });

        self.plan_next();
        Ok(())
    }

    fn plan_next(&mut self) {
        let tuning_runs = self.points.len().saturating_sub(1);
        if tuning_runs >= self.spec.max_runs {
            self.status = Via25dOptimiseStatus::RunLimit;
            return;
        }
        if self.stalls >= MAX_STALLS {
            self.status = Via25dOptimiseStatus::Converged;
            return;
        }

        let best_idx = self.best.unwrap_or(0);
        let best_cfg = self.points[best_idx].config.clone();
        let x0 = self.fits[best_idx].x.clone();
        let n = self.spec.body.len();

        let split_antipad = self
            .spec
            .body
            .iter()
            .any(|v| v.param == ViaSearchParam::ExitAntipadRadius);
        // 1. Finish probing any unprobed body parameter
        while self.jacobian.len() < n {
            let p_idx = self.jacobian.len();
            let var = self.spec.body[p_idx];
            let res = &self.fits[best_idx].residual;
            let half = (res.len() / 2).max(1);
            // For split entry/exit antipads, steer each probe by its own half of the via window.
            let slice = match var.param {
                ViaSearchParam::AntipadRadius if split_antipad => &res[..half.min(res.len())],
                ViaSearchParam::ExitAntipadRadius => &res[res.len().saturating_sub(half)..],
                _ => res,
            };
            let mean_err: f64 = slice.iter().sum::<f64>() / slice.len().max(1) as f64;
            // Step in the direction that should reduce the mean error
            let raises_z = !matches!(var.param, ViaSearchParam::PadDiameter);
            let dir = if (mean_err > 0.0) == raises_z { -1.0 } else { 1.0 };

            let mut u = vec![0.0; n];
            u[p_idx] = dir * PROBE_STEP;
            let cand = self.valid_step(&best_cfg, &x0, &u).or_else(|| {
                u[p_idx] = -dir * PROBE_STEP;
                self.valid_step(&best_cfg, &x0, &u)
            });
            if let Some(cand) = cand {
                self.origin = best_idx;
                self.pending = Some((Via25dOptimiseStage::Probe(var.param), cand));
                return;
            }
            // No room to probe this parameter -> zero column
            self.jacobian.push(vec![0.0; self.fits[best_idx].residual.len()]);
        }

        // 2. Gauss-Newton refinement step within bounds and trust region
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        for (i, var) in self.spec.body.iter().enumerate() {
            let rel_lo = (var.bounds.0 / x0[i] - 1.0).max(-self.trust);
            let rel_hi = (var.bounds.1 / x0[i] - 1.0).min(self.trust);
            lo.push(rel_lo.min(0.0));
            hi.push(rel_hi.max(0.0));
        }
        let u = bounded_least_squares(&self.jacobian, &self.fits[best_idx].residual, &lo, &hi);
        let max_u = u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_u < MIN_STEP {
            self.status = Via25dOptimiseStatus::Converged;
            return;
        }
        if let Some(cand) = self.valid_step(&best_cfg, &x0, &u) {
            self.origin = best_idx;
            self.pending = Some((Via25dOptimiseStage::Refine, cand));
        } else {
            self.status = Via25dOptimiseStatus::Converged;
        }
    }
}

/// Runs [`Via25dOptimiser`] to completion synchronously on the current thread.
pub fn optimise_via_25d(
    base: &Via25dConfig,
    spec: Via25dOptimiseSpec,
) -> Result<Via25dOptimiser, String> {
    let mut opt = Via25dOptimiser::new(base, spec)?;
    while let Some(cand) = opt.next_candidate().cloned() {
        let res = run_sync(&cand)?;
        opt.record(res)?;
    }
    Ok(opt)
}

/// Fast 2.5D warm-start helper for `via_3d`'s `ViaOptimiser`: fits `body_params` (e.g. return
/// ring, pitch, antipad, pad) in 2.5D over `max_runs` iterations and returns the best [`ViaConfig`].
pub fn warm_start_via_3d(
    base: &ViaConfig,
    target_ohms: f64,
    body_params: &[ViaSearchParam],
    max_runs: usize,
) -> Result<ViaConfig, String> {
    if body_params.is_empty() || max_runs == 0 {
        return Ok(base.clone());
    }
    let mut cfg = Via25dConfig::from_via(base.clone());
    // Slightly coarser 2D mesh for ultra-fast warm-start (< 0.5 s total)
    cfg.resolution_2d_m = 0.04e-3;
    cfg.max_cell_2d_m = 0.35e-3;
    let mut spec = Via25dOptimiseSpec::new(base, target_ohms, body_params);
    spec.max_runs = max_runs;
    let opt = optimise_via_25d(&cfg, spec)?;
    Ok(opt
        .best()
        .map_or_else(|| base.clone(), |p| p.config.via.clone()))
}
