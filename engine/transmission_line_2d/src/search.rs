//! Monotonic safeguarded log-geometry weighted binary search for `transmission_line_2d`.
//!
//! Supports both instant analytical goal-seek (when a closed-form model applies) and iterative
//! 2D quasi-TEM electrostatic search (for arbitrary multi-layer stackups, GCPW, coverlays,
//! trapezoidal etched traces, and exact 2D impedance matching).

use pcb_stackup::StackupLayerKind;
pub use rf_math::{DomainSpace, Monotonicity, SearchStatus, WeightedBinarySearch};

use crate::{
    config::{LineAnalytics2d, SignalTopology2d, TransmissionLine2dConfig},
    results::TransmissionLine2dResults,
    runner::run_sync,
};

/// Target electrical metric to goal-seek in 2D quasi-TEM electrostatics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchTarget2d {
    Z0,
    ZDiff,
    ZComm,
    Z0Even,
    Z0Odd,
    CouplingK,
    EpsEff,
}

impl SearchTarget2d {
    pub fn available_for(config: &TransmissionLine2dConfig) -> Vec<Self> {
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
            Self::Z0 | Self::ZDiff | Self::ZComm | Self::Z0Even | Self::Z0Odd => 0.25,
            Self::CouplingK => 0.005,
            Self::EpsEff => 0.01,
        }
    }

    pub fn extract_analytical(self, analytics: &LineAnalytics2d) -> Option<f64> {
        match (self, analytics) {
            (Self::Z0, LineAnalytics2d::Microstrip(m)) => Some(m.z0_ohms),
            (Self::Z0, LineAnalytics2d::Stripline(s)) => Some(s.z0_ohms),
            (Self::EpsEff, LineAnalytics2d::Microstrip(m)) => Some(m.eps_eff),
            (Self::EpsEff, LineAnalytics2d::Stripline(s)) => Some(s.eps_eff),
            (Self::ZDiff, LineAnalytics2d::CoupledMicrostrip(m)) => Some(m.z_diff_ohms),
            (Self::ZDiff, LineAnalytics2d::CoupledStripline(s)) => Some(s.z_diff_ohms),
            (Self::ZComm, LineAnalytics2d::CoupledMicrostrip(m)) => Some(m.z_common_ohms),
            (Self::ZComm, LineAnalytics2d::CoupledStripline(s)) => Some(s.z_common_ohms),
            (Self::Z0Even, LineAnalytics2d::CoupledMicrostrip(m)) => Some(m.z0_even_ohms),
            (Self::Z0Even, LineAnalytics2d::CoupledStripline(s)) => Some(s.z0_even_ohms),
            (Self::Z0Odd, LineAnalytics2d::CoupledMicrostrip(m)) => Some(m.z0_odd_ohms),
            (Self::Z0Odd, LineAnalytics2d::CoupledStripline(s)) => Some(s.z0_odd_ohms),
            (Self::CouplingK, LineAnalytics2d::CoupledMicrostrip(m)) => Some(m.coupling_k),
            (Self::CouplingK, LineAnalytics2d::CoupledStripline(s)) => Some(s.coupling_k),
            (Self::EpsEff, LineAnalytics2d::CoupledMicrostrip(m)) => Some(m.eps_eff_odd),
            (Self::EpsEff, LineAnalytics2d::CoupledStripline(s)) => Some(s.eps_eff),
            _ => None,
        }
    }

    pub fn extract_from_results(self, results: &TransmissionLine2dResults) -> Option<f64> {
        match self {
            Self::Z0 => results.z0_ohms(),
            Self::ZDiff => results.z_diff_ohms(),
            Self::ZComm => results.z_comm_ohms(),
            Self::Z0Even => results.z_even_ohms(),
            Self::Z0Odd => results.z_odd_ohms(),
            Self::CouplingK => results.coupling_k(),
            Self::EpsEff => results
                .eps_eff()
                .or_else(|| results.eps_eff_odd())
                .or_else(|| results.eps_eff_even()),
        }
    }
}

/// Design parameter on [`TransmissionLine2dConfig`] that can be varied during parametric search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchParam2d {
    TraceWidth,
    PairGap,
    GuardGap,
    LayerThickness(usize),
    LayerEpsilonR(usize),
}

impl SearchParam2d {
    pub fn available_for(config: &TransmissionLine2dConfig) -> Vec<Self> {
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

    pub fn label(self, config: &TransmissionLine2dConfig) -> String {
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

    pub fn get(self, config: &TransmissionLine2dConfig) -> Option<f64> {
        match self {
            Self::TraceWidth => Some(match config.topology {
                SignalTopology2d::SingleEnded { width_m }
                | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
            }),
            Self::PairGap => match config.topology {
                SignalTopology2d::DifferentialPair { gap_m, .. } => Some(gap_m),
                SignalTopology2d::SingleEnded { .. } => None,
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

    pub fn set(self, config: &mut TransmissionLine2dConfig, value: f64) {
        match self {
            Self::TraceWidth => match &mut config.topology {
                SignalTopology2d::SingleEnded { width_m }
                | SignalTopology2d::DifferentialPair { width_m, .. } => *width_m = value,
            },
            Self::PairGap => {
                if let SignalTopology2d::DifferentialPair { gap_m, .. } = &mut config.topology {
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

    pub fn default_bounds(self, config: &TransmissionLine2dConfig) -> (f64, f64) {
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
        target: SearchTarget2d,
        config: &TransmissionLine2dConfig,
    ) -> Monotonicity {
        match (self, target) {
            (
                Self::TraceWidth,
                SearchTarget2d::Z0
                | SearchTarget2d::ZDiff
                | SearchTarget2d::ZComm
                | SearchTarget2d::Z0Even
                | SearchTarget2d::Z0Odd
                | SearchTarget2d::CouplingK,
            ) => Monotonicity::Decreasing,
            (Self::TraceWidth, SearchTarget2d::EpsEff) => Monotonicity::Increasing,

            (Self::PairGap, SearchTarget2d::ZDiff | SearchTarget2d::Z0Odd) => {
                Monotonicity::Increasing
            }
            (
                Self::PairGap,
                SearchTarget2d::ZComm | SearchTarget2d::Z0Even | SearchTarget2d::CouplingK,
            ) => Monotonicity::Decreasing,
            (Self::PairGap, _) => Monotonicity::AutoDetect,

            (
                Self::GuardGap,
                SearchTarget2d::Z0
                | SearchTarget2d::ZDiff
                | SearchTarget2d::ZComm
                | SearchTarget2d::Z0Even
                | SearchTarget2d::Z0Odd,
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
                        SearchTarget2d::Z0
                        | SearchTarget2d::ZDiff
                        | SearchTarget2d::ZComm
                        | SearchTarget2d::Z0Even
                        | SearchTarget2d::Z0Odd
                        | SearchTarget2d::CouplingK => Monotonicity::Increasing,
                        SearchTarget2d::EpsEff => Monotonicity::Decreasing,
                    }
                } else if is_coverlay {
                    match target {
                        SearchTarget2d::EpsEff => Monotonicity::Increasing,
                        SearchTarget2d::Z0
                        | SearchTarget2d::ZDiff
                        | SearchTarget2d::ZComm
                        | SearchTarget2d::Z0Even
                        | SearchTarget2d::Z0Odd => Monotonicity::Decreasing,
                        SearchTarget2d::CouplingK => Monotonicity::AutoDetect,
                    }
                } else {
                    Monotonicity::AutoDetect
                }
            }

            (Self::LayerEpsilonR(_), SearchTarget2d::EpsEff) => Monotonicity::Increasing,
            (
                Self::LayerEpsilonR(_),
                SearchTarget2d::Z0
                | SearchTarget2d::ZDiff
                | SearchTarget2d::ZComm
                | SearchTarget2d::Z0Even
                | SearchTarget2d::Z0Odd,
            ) => Monotonicity::Decreasing,
            (Self::LayerEpsilonR(_), SearchTarget2d::CouplingK) => Monotonicity::AutoDetect,
        }
    }
}

/// Complete specification of a 1D parametric search run.
#[derive(Clone, Debug, PartialEq)]
pub struct ParametricSearchSpec2d {
    pub param: SearchParam2d,
    pub target: SearchTarget2d,
    pub target_value: f64,
    pub tolerance: f64,
    pub bounds: (f64, f64),
    pub monotonicity: Monotonicity,
    pub max_iterations: usize,
    pub min_param_step: f64,
}

/// One evaluated point saved during a parametric search, preserving its full configuration and
/// 2D electrostatic results (including fields for post-hoc Workbench inspection).
#[derive(Clone, Debug)]
pub struct SearchPoint2d {
    pub iteration: usize,
    pub param_value: f64,
    pub measured_value: f64,
    pub target_error: f64,
    pub bracket: (f64, f64),
    pub config: TransmissionLine2dConfig,
    pub results: Option<TransmissionLine2dResults>,
}

/// Instant analytical goal-seek result: `(solved_param_value, analytical_value, local_slope)`.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticalSolveResult2d {
    pub param_value: f64,
    pub target_value: f64,
    pub local_slope: Option<f64>,
}

/// Solves `spec` instantaneously against `config.analytics()` when a closed-form model applies.
pub fn solve_analytical_2d(
    base_config: &TransmissionLine2dConfig,
    spec: &ParametricSearchSpec2d,
) -> Option<AnalyticalSolveResult2d> {
    let mut probe_cfg = base_config.clone();
    let eval = |cfg: &mut TransmissionLine2dConfig, x: f64| -> Option<f64> {
        spec.param.set(cfg, x);
        let a = cfg.analytics()?.ok()?;
        spec.target.extract_analytical(&a)
    };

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

    Some(AnalyticalSolveResult2d {
        param_value: best_x,
        target_value: best_y,
        local_slope,
    })
}

/// Builds a [`WeightedBinarySearch`] for the 2D electrostatic solver, automatically warm-starting
/// from [`solve_analytical_2d`] when a closed-form model applies.
pub fn build_2d_search(
    base_config: &TransmissionLine2dConfig,
    spec: &ParametricSearchSpec2d,
) -> Result<WeightedBinarySearch, String> {
    let warm = solve_analytical_2d(base_config, spec);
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

/// Headless synchronous entry point running a 2D electrostatic parametric search to completion.
pub fn parametric_search_sync(
    base_config: &TransmissionLine2dConfig,
    spec: &ParametricSearchSpec2d,
) -> Result<(SearchStatus, Vec<SearchPoint2d>), String> {
    let mut search = build_2d_search(base_config, spec)?;
    let mut points = Vec::new();

    while let Some(x) = search.next_candidate() {
        let mut cfg = base_config.clone();
        spec.param.set(&mut cfg, x);
        let res = run_sync(&cfg)?;
        let measured = spec
            .target
            .extract_from_results(&res)
            .ok_or_else(|| format!("failed to extract {} from 2D solve", spec.target.label()))?;
        let status = search.record(x, measured);
        points.push(SearchPoint2d {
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
    fn analytical_solve_2d_hits_50ohm_microstrip() {
        let cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
        let spec = ParametricSearchSpec2d {
            param: SearchParam2d::TraceWidth,
            target: SearchTarget2d::Z0,
            target_value: 50.0,
            tolerance: 0.1,
            bounds: (0.2e-3, 5.0e-3),
            monotonicity: Monotonicity::Decreasing,
            max_iterations: 10,
            min_param_step: 1e-6,
        };
        let solved = solve_analytical_2d(&cfg, &spec).expect("analytical solve");
        assert!((solved.target_value - 50.0).abs() < 0.05);
        assert!(solved.local_slope.unwrap() < 0.0);
    }

    #[test]
    fn parametric_search_2d_converges_for_microstrip_and_gcpw() {
        // 1. Microstrip (warm-started from Hammerstad-Jensen)
        let mut ms = TransmissionLine2dConfig::microstrip_50ohm_fr4();
        ms.resolution_m = 0.06e-3;
        let spec_ms = ParametricSearchSpec2d {
            param: SearchParam2d::TraceWidth,
            target: SearchTarget2d::Z0,
            target_value: 50.0,
            tolerance: 0.5,
            bounds: (0.3e-3, 4.0e-3),
            monotonicity: Monotonicity::Decreasing,
            max_iterations: 8,
            min_param_step: 5e-6,
        };
        let (status, pts) = parametric_search_sync(&ms, &spec_ms).expect("microstrip search");
        assert!(
            matches!(status, SearchStatus::Converged { .. }),
            "expected microstrip convergence, got {status:?}"
        );
        let best = &pts[status.best_index().unwrap()];
        assert!((best.measured_value - 50.0).abs() <= 0.5);

        // 2. GCPW (no closed-form analytical model — pure 2D solver search)
        let mut gcpw = TransmissionLine2dConfig::gcpw_50ohm_fr4();
        gcpw.resolution_m = 0.06e-3;
        let spec_gcpw = ParametricSearchSpec2d {
            param: SearchParam2d::TraceWidth,
            target: SearchTarget2d::Z0,
            target_value: 50.0,
            tolerance: 0.5,
            bounds: (0.2e-3, 3.0e-3),
            monotonicity: Monotonicity::Decreasing,
            max_iterations: 10,
            min_param_step: 5e-6,
        };
        let (status_g, pts_g) = parametric_search_sync(&gcpw, &spec_gcpw).expect("gcpw search");
        assert!(
            matches!(status_g, SearchStatus::Converged { .. }),
            "expected GCPW convergence, got {status_g:?}"
        );
        let best_g = &pts_g[status_g.best_index().unwrap()];
        assert!((best_g.measured_value - 50.0).abs() <= 0.5);
    }
}
