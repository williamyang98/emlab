//! Monotonic safeguarded log-geometry weighted binary search for `transmission_line_3d`.
//!
//! Supports both instant analytical goal-seek (when a closed-form model applies) and iterative
//! full-wave 3D FDTD search (for arbitrary multi-layer stackups, GCPW, coverlays, and exact
//! FDTD impedance matching).

use gpu_common::GpuContext;
use pcb_stackup::StackupLayerKind;
pub use rf_math::{
    DomainSpace, FrequencyEval, Monotonicity, SearchStatus, WeightedBinarySearch,
};

use crate::{
    config::{LineAnalytics, SignalTopology, TransmissionLineConfig},
    results::{LineResultKind, TransmissionLineResults},
    runner::simulate_transmission_line,
};

/// Target electrical metric to goal-seek.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchTarget {
    Z0,
    ZDiff,
    ZComm,
    Z0Even,
    Z0Odd,
    CouplingK,
    EpsEff,
}

impl SearchTarget {
    pub fn available_for(config: &TransmissionLineConfig) -> Vec<Self> {
        if config.is_coupled() {
            vec![
                Self::ZDiff,
                Self::ZComm,
                Self::Z0Even,
                Self::Z0Odd,
                Self::CouplingK,
                Self::EpsEff,
            ]
        } else {
            vec![Self::Z0, Self::EpsEff]
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Z0 => "Characteristic Z0",
            Self::ZDiff => "Differential Z_diff",
            Self::ZComm => "Common Z_comm",
            Self::Z0Even => "Even Mode Z0e",
            Self::Z0Odd => "Odd Mode Z0o",
            Self::CouplingK => "Coupling k",
            Self::EpsEff => "Effective ε_eff",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::Z0 | Self::ZDiff | Self::ZComm | Self::Z0Even | Self::Z0Odd => "Ω",
            Self::CouplingK | Self::EpsEff => "",
        }
    }

    pub fn default_target(self) -> f64 {
        match self {
            Self::Z0 => 50.0,
            Self::ZDiff => 100.0,
            Self::ZComm => 25.0,
            Self::Z0Even => 60.0,
            Self::Z0Odd => 50.0,
            Self::CouplingK => 0.15,
            Self::EpsEff => 3.2,
        }
    }

    pub fn default_tolerance(self) -> f64 {
        match self {
            Self::Z0 | Self::ZDiff | Self::ZComm | Self::Z0Even | Self::Z0Odd => 0.5,
            Self::CouplingK => 0.005,
            Self::EpsEff => 0.02,
        }
    }

    pub fn extract_analytical(self, analytics: &LineAnalytics) -> Option<f64> {
        match (self, analytics) {
            (Self::Z0, LineAnalytics::Microstrip(m)) => Some(m.z0_ohms),
            (Self::Z0, LineAnalytics::Stripline(s)) => Some(s.z0_ohms),
            (Self::EpsEff, LineAnalytics::Microstrip(m)) => Some(m.eps_eff),
            (Self::EpsEff, LineAnalytics::Stripline(s)) => Some(s.eps_eff),
            (Self::ZDiff, LineAnalytics::CoupledMicrostrip(m)) => Some(m.z_diff_ohms),
            (Self::ZDiff, LineAnalytics::CoupledStripline(s)) => Some(s.z_diff_ohms),
            (Self::ZComm, LineAnalytics::CoupledMicrostrip(m)) => Some(m.z_common_ohms),
            (Self::ZComm, LineAnalytics::CoupledStripline(s)) => Some(s.z_common_ohms),
            (Self::Z0Even, LineAnalytics::CoupledMicrostrip(m)) => Some(m.z0_even_ohms),
            (Self::Z0Even, LineAnalytics::CoupledStripline(s)) => Some(s.z0_even_ohms),
            (Self::Z0Odd, LineAnalytics::CoupledMicrostrip(m)) => Some(m.z0_odd_ohms),
            (Self::Z0Odd, LineAnalytics::CoupledStripline(s)) => Some(s.z0_odd_ohms),
            (Self::CouplingK, LineAnalytics::CoupledMicrostrip(m)) => Some(m.coupling_k),
            (Self::CouplingK, LineAnalytics::CoupledStripline(s)) => Some(s.coupling_k),
            (Self::EpsEff, LineAnalytics::CoupledMicrostrip(m)) => Some(m.eps_eff_odd),
            (Self::EpsEff, LineAnalytics::CoupledStripline(s)) => Some(s.eps_eff),
            _ => None,
        }
    }

    pub fn extract_from_results(
        self,
        results: &TransmissionLineResults,
        freq_eval: FrequencyEval,
    ) -> Option<f64> {
        match &results.kind {
            LineResultKind::SingleEnded(se) => match self {
                Self::Z0 => freq_eval.eval_curve(&se.z0_curve),
                Self::EpsEff => freq_eval.eval_curve(&se.eps_eff_curve),
                _ => None,
            },
            LineResultKind::Coupled(c) => match self {
                Self::ZDiff => freq_eval.eval_curve(&c.z_diff_curve),
                Self::ZComm => freq_eval.eval_curve(&c.z_comm_curve),
                Self::Z0Even => freq_eval.eval_curve(&c.z0e_curve),
                Self::Z0Odd => freq_eval.eval_curve(&c.z0o_curve),
                Self::CouplingK => {
                    let ze = freq_eval.eval_curve(&c.z0e_curve)?;
                    let zo = freq_eval.eval_curve(&c.z0o_curve)?;
                    ((ze + zo).abs() > 1e-12).then(|| (ze - zo) / (ze + zo))
                }
                Self::EpsEff => {
                    if !c.eps_eff_o_curve.is_empty() {
                        freq_eval.eval_curve(&c.eps_eff_o_curve)
                    } else {
                        freq_eval.eval_curve(&c.eps_eff_e_curve)
                    }
                }
                Self::Z0 => None,
            },
        }
    }
}

/// Design parameter on [`TransmissionLineConfig`] that can be varied during parametric search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchParam {
    TraceWidth,
    PairGap,
    GuardGap,
    LayerThickness(usize),
    LayerEpsilonR(usize),
}

impl SearchParam {
    pub fn available_for(config: &TransmissionLineConfig) -> Vec<Self> {
        let mut params = vec![Self::TraceWidth];
        if config.is_coupled() {
            params.push(Self::PairGap);
        }
        if config.coplanar_guard.is_some() {
            params.push(Self::GuardGap);
        }
        for (idx, layer) in config.stackup.layers.iter().enumerate() {
            if layer.is_dielectric() {
                params.push(Self::LayerThickness(idx));
                params.push(Self::LayerEpsilonR(idx));
            }
        }
        params
    }

    pub fn label(self, config: &TransmissionLineConfig) -> String {
        match self {
            Self::TraceWidth => "Trace width W".to_owned(),
            Self::PairGap => "Pair gap S".to_owned(),
            Self::GuardGap => "Coplanar guard gap G".to_owned(),
            Self::LayerThickness(i) => {
                let name = config
                    .stackup
                    .layers
                    .get(i)
                    .map_or("Layer", |l| l.name.as_str());
                format!("{name} thickness")
            }
            Self::LayerEpsilonR(i) => {
                let name = config
                    .stackup
                    .layers
                    .get(i)
                    .map_or("Layer", |l| l.name.as_str());
                format!("{name} εr")
            }
        }
    }

    pub fn is_length(self) -> bool {
        !matches!(self, Self::LayerEpsilonR(_))
    }

    pub fn domain_space(self) -> DomainSpace {
        match self {
            Self::LayerEpsilonR(_) => DomainSpace::Linear,
            _ => DomainSpace::Log,
        }
    }

    pub fn get(self, config: &TransmissionLineConfig) -> Option<f64> {
        match self {
            Self::TraceWidth => Some(match config.topology {
                SignalTopology::SingleEnded { width_m } => width_m,
                SignalTopology::DifferentialPair { width_m, .. } => width_m,
            }),
            Self::PairGap => match config.topology {
                SignalTopology::DifferentialPair { gap_m, .. } => Some(gap_m),
                SignalTopology::SingleEnded { .. } => None,
            },
            Self::GuardGap => config.coplanar_guard.map(|g| g.gap_m),
            Self::LayerThickness(i) => config.stackup.layers.get(i).map(|l| l.thickness_m),
            Self::LayerEpsilonR(i) => config
                .stackup
                .layers
                .get(i)
                .and_then(|l| l.epsilon_r().map(f64::from)),
        }
    }

    pub fn set(self, config: &mut TransmissionLineConfig, value: f64) {
        match self {
            Self::TraceWidth => match &mut config.topology {
                SignalTopology::SingleEnded { width_m } => *width_m = value,
                SignalTopology::DifferentialPair { width_m, .. } => *width_m = value,
            },
            Self::PairGap => {
                if let SignalTopology::DifferentialPair { gap_m, .. } = &mut config.topology {
                    *gap_m = value;
                }
            }
            Self::GuardGap => {
                if let Some(g) = &mut config.coplanar_guard {
                    g.gap_m = value;
                }
            }
            Self::LayerThickness(i) => {
                if let Some(l) = config.stackup.layers.get_mut(i) {
                    l.thickness_m = value;
                }
            }
            Self::LayerEpsilonR(i) => {
                if let Some(l) = config.stackup.layers.get_mut(i)
                    && let StackupLayerKind::Dielectric { epsilon_r, .. } = &mut l.kind
                {
                    *epsilon_r = value as f32;
                }
            }
        }
    }

    pub fn default_bounds(self, config: &TransmissionLineConfig) -> (f64, f64) {
        let cur = self.get(config).unwrap_or(1.0e-3);
        match self {
            Self::TraceWidth => ((cur * 0.2).max(0.05e-3), (cur * 4.0).min(8.0e-3)),
            Self::PairGap => ((cur * 0.2).max(0.05e-3), (cur * 4.0).min(5.0e-3)),
            Self::GuardGap => ((cur * 0.25).max(0.05e-3), (cur * 4.0).min(4.0e-3)),
            Self::LayerThickness(_) => ((cur * 0.25).max(0.05e-3), (cur * 3.5).min(6.0e-3)),
            Self::LayerEpsilonR(_) => (1.5, 12.0),
        }
    }

    pub fn default_monotonicity(
        self,
        target: SearchTarget,
        config: &TransmissionLineConfig,
    ) -> Monotonicity {
        match (self, target) {
            (
                Self::TraceWidth,
                SearchTarget::Z0
                | SearchTarget::ZDiff
                | SearchTarget::ZComm
                | SearchTarget::Z0Even
                | SearchTarget::Z0Odd
                | SearchTarget::CouplingK,
            ) => Monotonicity::Decreasing,
            (Self::TraceWidth, SearchTarget::EpsEff) => Monotonicity::Increasing,

            (Self::PairGap, SearchTarget::ZDiff | SearchTarget::Z0Odd) => Monotonicity::Increasing,
            (
                Self::PairGap,
                SearchTarget::ZComm | SearchTarget::Z0Even | SearchTarget::CouplingK,
            ) => Monotonicity::Decreasing,
            (Self::PairGap, _) => Monotonicity::AutoDetect,

            (
                Self::GuardGap,
                SearchTarget::Z0
                | SearchTarget::ZDiff
                | SearchTarget::ZComm
                | SearchTarget::Z0Even
                | SearchTarget::Z0Odd,
            ) => Monotonicity::Increasing,
            (Self::GuardGap, _) => Monotonicity::AutoDetect,

            (Self::LayerThickness(idx), target) => {
                let sig = config.signal_layer_index;
                let p_bot = config.plane_below_index();
                let p_top = config.plane_above_index();
                let between_bot = p_bot.is_some_and(|b| idx > sig && idx < b);
                let between_top = p_top.is_some_and(|t| idx > t && idx < sig);
                let is_coverlay = p_top.is_none() && idx < sig;
                if between_bot || between_top {
                    match target {
                        SearchTarget::Z0
                        | SearchTarget::ZDiff
                        | SearchTarget::ZComm
                        | SearchTarget::Z0Even
                        | SearchTarget::Z0Odd => Monotonicity::Increasing,
                        SearchTarget::EpsEff => Monotonicity::Decreasing,
                        SearchTarget::CouplingK => Monotonicity::Increasing,
                    }
                } else if is_coverlay {
                    match target {
                        SearchTarget::EpsEff => Monotonicity::Increasing,
                        SearchTarget::Z0
                        | SearchTarget::ZDiff
                        | SearchTarget::ZComm
                        | SearchTarget::Z0Even
                        | SearchTarget::Z0Odd => Monotonicity::Decreasing,
                        SearchTarget::CouplingK => Monotonicity::AutoDetect,
                    }
                } else {
                    Monotonicity::AutoDetect
                }
            }

            (Self::LayerEpsilonR(_), SearchTarget::EpsEff) => Monotonicity::Increasing,
            (
                Self::LayerEpsilonR(_),
                SearchTarget::Z0
                | SearchTarget::ZDiff
                | SearchTarget::ZComm
                | SearchTarget::Z0Even
                | SearchTarget::Z0Odd,
            ) => Monotonicity::Decreasing,
            (Self::LayerEpsilonR(_), SearchTarget::CouplingK) => Monotonicity::AutoDetect,
        }
    }
}

/// Complete specification of a 1D parametric search run.
#[derive(Clone, Debug, PartialEq)]
pub struct ParametricSearchSpec {
    pub param: SearchParam,
    pub target: SearchTarget,
    pub target_value: f64,
    pub tolerance: f64,
    pub bounds: (f64, f64),
    pub monotonicity: Monotonicity,
    pub freq_eval: FrequencyEval,
    pub max_iterations: usize,
    pub min_param_step: f64,
}

/// One evaluated point saved during a parametric search, preserving its full configuration and
/// FDTD results for post-hoc inspection.
#[derive(Clone, Debug)]
pub struct SearchPoint {
    pub iteration: usize,
    pub param_value: f64,
    pub measured_value: f64,
    pub target_error: f64,
    pub bracket: (f64, f64),
    pub config: TransmissionLineConfig,
    pub results: Option<TransmissionLineResults>,
}

/// Instant analytical goal-seek result: `(solved_param_value, analytical_value, local_slope)`.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticalSolveResult {
    pub param_value: f64,
    pub target_value: f64,
    pub local_slope: Option<f64>,
}

/// Solves `spec` instantaneously against `config.analytics()` when a closed-form model applies.
pub fn solve_analytical(
    base_config: &TransmissionLineConfig,
    spec: &ParametricSearchSpec,
) -> Option<AnalyticalSolveResult> {
    let mut probe_cfg = base_config.clone();
    let eval = |cfg: &mut TransmissionLineConfig, x: f64| -> Option<f64> {
        spec.param.set(cfg, x);
        let a = cfg.analytics()?.ok()?;
        spec.target.extract_analytical(&a)
    };

    // Quick check that analytics exist at current value
    let cur_x = spec.param.get(base_config)?;
    eval(&mut probe_cfg, cur_x)?;

    let mut search = WeightedBinarySearch::new(
        spec.bounds,
        spec.target_value,
        (spec.tolerance * 0.05).max(1e-4),
        (spec.bounds.1 - spec.bounds.0) * 1e-6,
        64,
        spec.monotonicity,
        spec.param.domain_space(),
        Some(cur_x),
        None,
    )
    .ok()?;

    let mut history = Vec::new();
    while let Some(x) = search.next_candidate() {
        let y = eval(&mut probe_cfg, x)?;
        history.push((x, y));
        if search.record(x, y).is_finished() {
            break;
        }
    }

    let best_idx = search.status().best_index()?;
    let (best_x, best_y) = history[best_idx];

    // Estimate local derivative df/dx at best_x for FDTD warm-starting
    let dx = (best_x.abs() * 0.02).max(1e-6);
    let x_lo = (best_x - dx).max(spec.bounds.0);
    let x_hi = (best_x + dx).min(spec.bounds.1);
    let local_slope = if x_hi > x_lo {
        match (eval(&mut probe_cfg, x_lo), eval(&mut probe_cfg, x_hi)) {
            (Some(y0), Some(y1)) => Some((y1 - y0) / (x_hi - x_lo)),
            _ => None,
        }
    } else {
        None
    };

    Some(AnalyticalSolveResult {
        param_value: best_x,
        target_value: best_y,
        local_slope,
    })
}

/// Builds a [`WeightedBinarySearch`] for FDTD, automatically warm-starting from
/// [`solve_analytical`] when an analytical model applies.
pub fn build_fdtd_search(
    base_config: &TransmissionLineConfig,
    spec: &ParametricSearchSpec,
) -> Result<WeightedBinarySearch, String> {
    let warm = solve_analytical(base_config, spec);
    let initial_guess = warm
        .map(|w| w.param_value)
        .or_else(|| spec.param.get(base_config));
    let slope = warm.and_then(|w| w.local_slope);

    WeightedBinarySearch::new(
        spec.bounds,
        spec.target_value,
        spec.tolerance,
        spec.min_param_step,
        spec.max_iterations,
        spec.monotonicity,
        spec.param.domain_space(),
        initial_guess,
        slope,
    )
}

/// Headless async entry point running a full-wave 3D FDTD parametric search to completion.
pub async fn parametric_search_fdtd(
    ctx: &GpuContext,
    base_config: &TransmissionLineConfig,
    spec: &ParametricSearchSpec,
) -> Result<(SearchStatus, Vec<SearchPoint>), String> {
    let mut search = build_fdtd_search(base_config, spec)?;
    let mut points = Vec::new();

    while let Some(x) = search.next_candidate() {
        let mut cfg = base_config.clone();
        spec.param.set(&mut cfg, x);
        let res = simulate_transmission_line(ctx, &cfg).await?;
        let measured = spec
            .target
            .extract_from_results(&res, spec.freq_eval)
            .ok_or_else(|| format!("failed to extract {} from FDTD run", spec.target.label()))?;
        let status = search.record(x, measured);
        points.push(SearchPoint {
            iteration: points.len() + 1,
            param_value: x,
            measured_value: measured,
            target_error: measured - spec.target_value,
            bracket: search.current_bracket(),
            config: cfg,
            results: Some(res),
        });
        if status.is_finished() {
            return Ok((status, points));
        }
    }

    Ok((search.status().clone(), points))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_search_decreasing_log_space_converges_fast() {
        // Mimics microstrip Z0(W) ~ 87 / sqrt(er+1.41) * ln(5.98*h / (0.8*W))
        let h = 0.8e-3_f64;
        let f = |w: f64| 37.0 * (5.98 * h / (0.8 * w)).ln();
        let target = 50.0;
        let mut s = WeightedBinarySearch::new(
            (0.2e-3, 4.0e-3),
            target,
            0.25,
            1e-6,
            15,
            Monotonicity::Decreasing,
            DomainSpace::Log,
            Some(1.0e-3),
            None,
        )
        .unwrap();

        let mut evals = 0;
        while let Some(x) = s.next_candidate() {
            evals += 1;
            let status = s.record(x, f(x));
            if status.is_finished() {
                break;
            }
        }
        assert!(matches!(s.status(), SearchStatus::Converged { .. }));
        assert!(
            evals <= 6,
            "expected fast convergence in log-space, took {evals} evals"
        );
    }

    #[test]
    fn weighted_search_increasing_and_out_of_bounds() {
        // Increasing function f(x) = 10 + 40 * x
        let mut s = WeightedBinarySearch::new(
            (0.1, 2.0),
            50.0,
            0.05,
            1e-6,
            20,
            Monotonicity::Increasing,
            DomainSpace::Linear,
            Some(0.5),
            None,
        )
        .unwrap();
        while let Some(x) = s.next_candidate() {
            if s.record(x, 10.0 + 40.0 * x).is_finished() {
                break;
            }
        }
        assert!(matches!(s.status(), SearchStatus::Converged { .. }));

        // Out of bounds target (unreachable)
        let mut oob = WeightedBinarySearch::new(
            (0.1, 1.0),
            200.0,
            0.1,
            1e-6,
            12,
            Monotonicity::Increasing,
            DomainSpace::Linear,
            Some(0.5),
            None,
        )
        .unwrap();
        while let Some(x) = oob.next_candidate() {
            if oob.record(x, 10.0 + 40.0 * x).is_finished() {
                break;
            }
        }
        assert!(matches!(oob.status(), SearchStatus::OutOfBounds { .. }));
    }

    #[test]
    fn analytical_solve_hits_50ohm_microstrip() {
        let cfg = TransmissionLineConfig::microstrip_50ohm_fr4();
        let spec = ParametricSearchSpec {
            param: SearchParam::TraceWidth,
            target: SearchTarget::Z0,
            target_value: 50.0,
            tolerance: 0.1,
            bounds: (0.2e-3, 5.0e-3),
            monotonicity: Monotonicity::Decreasing,
            freq_eval: FrequencyEval::BandAverage {
                f_lo_ghz: 1.0,
                f_hi_ghz: 5.0,
            },
            max_iterations: 10,
            min_param_step: 1e-6,
        };
        let solved = solve_analytical(&cfg, &spec).expect("analytical solve");
        assert!((solved.target_value - 50.0).abs() < 0.05);
        assert!(solved.local_slope.unwrap() < 0.0);
    }

    #[test]
    fn frequency_eval_single_and_band_average() {
        let curve = [[1.0, 48.0], [2.0, 50.0], [3.0, 52.0]];
        let single = FrequencyEval::SingleFrequency { freq_ghz: 1.5 }
            .eval_curve(&curve)
            .unwrap();
        assert!((single - 49.0).abs() < 1e-12);
        let avg = FrequencyEval::BandAverage {
            f_lo_ghz: 1.0,
            f_hi_ghz: 3.0,
        }
        .eval_curve(&curve)
        .unwrap();
        assert!((avg - 50.0).abs() < 1e-12);
    }
}
