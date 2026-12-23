//! Fast Joint TDR Optimiser for `via_25d`: fits the via body (return ring, pitch, antipad, pad)
//! and traces together using damped Gauss–Newton with Broyden Jacobian updates over the synthetic
//! TDR via window. Runs in ~1–2 seconds and also powers `via_3d`'s `ViaOptimiser` warm start.
//! The fit itself is `via_design::optimise`, shared with `via_3d`.
//!
//! Design overview: @design(via_25d_solver).

use via_design::{
    FeedEnd, TraceWidth, ViaConfig, ViaOptimiseStatus, ViaOptimiseVar, ViaSearchParam,
    optimise::{self, FitPoint, Jacobian, MAX_STALLS, MAX_STEP, TdrFit},
    s11_limit_ghz,
};

use crate::{Via25dConfig, Via25dResults, run_sync};

const PROBE_STEP: f64 = 0.08;
const MIN_STEP: f64 = 0.01;
const MIN_GAIN: f64 = 0.03;

/// What [`Via25dOptimiser`] tunes and when it stops.
#[derive(Clone, Debug, PartialEq)]
pub struct Via25dOptimiseSpec {
    pub target_ohms: f64,
    pub body: Vec<ViaOptimiseVar>,
    pub max_runs: usize,
}

impl Via25dOptimiseSpec {
    /// Body parameters available on `via`, with whether each is enabled by default.
    pub fn body_params(via: &ViaConfig) -> Vec<(ViaSearchParam, bool)> {
        optimise::body_params(via)
    }

    pub fn new(via: &ViaConfig, target_ohms: f64, body: &[ViaSearchParam]) -> Self {
        Self {
            target_ohms,
            body: optimise::body_vars(via, body),
            max_runs: 10,
        }
    }

    pub fn default_for(via: &ViaConfig) -> Self {
        Self::new(via, via.port_ohms, &optimise::default_body(via))
    }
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
            Self::Probe(param) => optimise::probe_label(param),
            Self::Refine => "Refine",
        }
    }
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

fn measure(
    config: &Via25dConfig,
    results: &Via25dResults,
    target: f64,
) -> Result<(Via25dOptimiseMetrics, Vec<f64>), String> {
    let tdr = &results.tdr;
    let entry_ohms = tdr.entry_trace_ohms.unwrap_or(results.entry_feed.z_ohms);
    let exit_ohms = tdr.exit_trace_ohms.unwrap_or(results.exit_feed.z_ohms);
    let line_errors = [entry_ohms - target, exit_ohms - target];
    let fit = TdrFit::new(&config.via, &tdr.by_time_ps, line_errors, target)?;
    let lim = s11_limit_ghz(&config.via);
    Ok((
        Via25dOptimiseMetrics {
            entry_ohms,
            exit_ohms,
            core_ohms: results.network.core_z_ohms,
            via_rms_ohms: fit.via_rms_ohms,
            via_peak_ohms: fit.via_peak_ohms,
            worst_s11_db: results.sparams.worst_s11_db_below(lim),
            worst_s21_db: results.sparams.worst_s21_db_below(lim),
            score_ohms: fit.via_rms_ohms,
        },
        fit.residual,
    ))
}

/// Step-by-step fast Joint TDR optimiser for [`Via25dConfig`].
pub struct Via25dOptimiser {
    spec: Via25dOptimiseSpec,
    points: Vec<Via25dOptimisePoint>,
    fits: Vec<FitPoint>,
    pending: Option<(Via25dOptimiseStage, Via25dConfig)>,
    origin: usize,
    best: Option<usize>,
    jacobian: Jacobian,
    trust: f64,
    stalls: usize,
    status: ViaOptimiseStatus,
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
        start.via.set_target_ohms(spec.target_ohms);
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
            jacobian: Jacobian::default(),
            trust: MAX_STEP,
            stalls: 0,
            status: ViaOptimiseStatus::Running,
        })
    }

    pub fn spec(&self) -> &Via25dOptimiseSpec {
        &self.spec
    }

    pub fn status(&self) -> &ViaOptimiseStatus {
        &self.status
    }

    pub fn is_running(&self) -> bool {
        self.status == ViaOptimiseStatus::Running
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
            self.status = ViaOptimiseStatus::Stopped;
            self.pending = None;
        }
    }

    pub fn fail(&mut self, msg: impl Into<String>) {
        self.status = ViaOptimiseStatus::Failed(msg.into());
        self.pending = None;
    }

    /// Records the results of [`Self::next_candidate`] and plans the next run.
    pub fn record(&mut self, results: Via25dResults) -> Result<(), String> {
        let Some((stage, config)) = self.pending.take() else {
            return Ok(());
        };
        let (metrics, residual) = measure(&config, &results, self.spec.target_ohms)?;
        let x = optimise::body_values(&self.spec.body, &config.via);
        let fit = FitPoint { residual, x };
        let idx = self.points.len();
        let prev_best_score = self.best().map(|p| p.metrics.score_ohms);
        let improved = prev_best_score.is_none_or(|s| metrics.score_ohms < s);
        if improved {
            self.best = Some(idx);
        }

        // Update Jacobian from probe or Broyden update on refine
        match stage {
            Via25dOptimiseStage::Original => {}
            Via25dOptimiseStage::Probe(_) => {
                self.jacobian.push_probe(&self.fits[self.origin], &fit);
            }
            Via25dOptimiseStage::Refine => {
                self.jacobian.update(&self.fits[self.origin], &fit);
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

        self.fits.push(fit);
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
            self.status = ViaOptimiseStatus::RunLimit;
            return;
        }
        if self.stalls >= MAX_STALLS {
            self.status = ViaOptimiseStatus::Converged;
            return;
        }

        let best_idx = self.best.unwrap_or(0);
        let base = &self.points[best_idx].config;
        let fit = &self.fits[best_idx];
        let body = &self.spec.body;
        let step = |u: &[f64]| {
            let via = optimise::valid_step(body, &base.via, &fit.x, u)?;
            Some(Via25dConfig { via, ..base.clone() })
        };

        // 1. Finish probing any unprobed body parameter
        while self.jacobian.probed() < body.len() {
            let i = self.jacobian.probed();
            let dir = optimise::probe_direction(body, i, &fit.residual);
            let probe = [dir, -dir].into_iter().find_map(|dir| {
                let mut u = vec![0.0; body.len()];
                u[i] = dir * PROBE_STEP;
                step(&u)
            });
            if let Some(config) = probe {
                self.origin = best_idx;
                self.pending = Some((Via25dOptimiseStage::Probe(body[i].param), config));
                return;
            }
            self.jacobian.push_fixed(fit);
        }

        // 2. Gauss-Newton refinement step within bounds and trust region
        let u = self.jacobian.best_step(body, fit, self.trust);
        let largest = u.iter().fold(0.0f64, |m, u| m.max(u.abs()));
        match step(&u) {
            Some(config) if largest >= MIN_STEP => {
                self.origin = best_idx;
                self.pending = Some((Via25dOptimiseStage::Refine, config));
            }
            _ => self.status = ViaOptimiseStatus::Converged,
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
