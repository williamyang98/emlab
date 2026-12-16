//! Monotonic safeguarded log-geometry weighted binary parametric search for `via_3d`.
//!
//! Uses [`rf_math::WeightedBinarySearch`], supporting instant 2D quasi-static coaxial-cage
//! solving (`coax_z0_2d`) as a theoretical baseline followed by iterative 3D FDTD convergence.

use std::f64::consts::PI;

use gpu_common::GpuContext;
use pcb_stackup::{DielectricKind, StackupLayerKind};
pub use rf_math::{
    DomainSpace, FrequencyEval, Monotonicity, SearchStatus, WeightedBinarySearch,
};

use crate::{
    config::{TraceWidth, ViaConfig, ViaTopology},
    results::ViaResults,
    runner::simulate_via,
};

/// Target electrical metric to goal-seek on a 3D via transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchTarget {
    /// Two-plane coaxial section impedance `Z0(f)` (requires stitching cage).
    CoaxViaZ0,
    /// Median TDR impedance in the core via section.
    TdrCoaxZ,
    /// Minimum TDR impedance across the via transition (capacitive dip).
    TdrMinZ,
    /// Maximum TDR impedance across the via transition (inductive peak).
    TdrMaxZ,
}

impl ViaSearchTarget {
    pub fn available_for(config: &ViaConfig) -> Vec<Self> {
        if config.stitching.is_some() || config.is_differential() {
            vec![Self::CoaxViaZ0, Self::TdrCoaxZ, Self::TdrMinZ, Self::TdrMaxZ]
        } else {
            vec![Self::TdrCoaxZ, Self::TdrMinZ, Self::TdrMaxZ]
        }
    }

    pub fn label(self) -> &'static str {
        self.label_for(false)
    }

    pub fn label_for(self, is_diff: bool) -> &'static str {
        match (self, is_diff) {
            (Self::CoaxViaZ0, false) => "Coax Via Z0(f)",
            (Self::CoaxViaZ0, true) => "Via Core Zdiff(f)",
            (Self::TdrCoaxZ, false) => "TDR Core Z",
            (Self::TdrCoaxZ, true) => "TDR Core Zdiff",
            (Self::TdrMinZ, false) => "TDR Min Z",
            (Self::TdrMinZ, true) => "TDR Min Zdiff",
            (Self::TdrMaxZ, false) => "TDR Max Z",
            (Self::TdrMaxZ, true) => "TDR Max Zdiff",
        }
    }

    pub fn default_tolerance(self) -> f64 {
        match self {
            Self::CoaxViaZ0 => 0.75,
            Self::TdrCoaxZ | Self::TdrMinZ | Self::TdrMaxZ => 1.0,
        }
    }

    pub fn extract_analytical(self, config: &ViaConfig) -> Option<f64> {
        match self {
            Self::CoaxViaZ0 | Self::TdrCoaxZ => config.coax_z0_2d()?.ok(),
            Self::TdrMinZ | Self::TdrMaxZ => None,
        }
    }

    pub fn extract_from_results(
        self,
        results: &ViaResults,
        freq_eval: FrequencyEval,
    ) -> Option<f64> {
        match self {
            Self::CoaxViaZ0 => {
                let vz = results.via_impedance.as_ref()?;
                freq_eval
                    .eval_curve(&vz.curve_ghz_ohms)
                    .or(vz.median_z0_ohms)
            }
            Self::TdrCoaxZ => results.tdr.as_ref()?.coax_section_ohms,
            Self::TdrMinZ => results.tdr.as_ref()?.z_min_ohms,
            Self::TdrMaxZ => results.tdr.as_ref()?.z_max_ohms,
        }
    }
}

/// Design parameter on [`ViaConfig`] that can be varied during parametric search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchParam {
    ViaPitch,
    TraceGap,
    CageRadius,
    BarrelRadius,
    RodRadius,
    AntipadRadius,
    /// Entry/exit trace width. Only offered by [`ViaOptimiser`](crate::ViaOptimiser): none of the
    /// 1D search targets measure the microstrips.
    TraceWidth,
    /// Via pad diameter. Only offered by [`ViaOptimiser`](crate::ViaOptimiser).
    PadDiameter,
    LayerThickness(usize),
    LayerEpsilonR(usize),
}

impl ViaSearchParam {
    pub fn available_for(config: &ViaConfig) -> Vec<Self> {
        let mut params = Vec::new();
        if config.is_differential() {
            params.push(Self::ViaPitch);
            params.push(Self::TraceGap);
        }
        if config.stitching.is_some() {
            params.push(Self::CageRadius);
            params.push(Self::BarrelRadius);
            params.push(Self::RodRadius);
        } else {
            params.push(Self::BarrelRadius);
        }
        params.push(Self::AntipadRadius);
        for (i, layer) in config.stackup.layers.iter().enumerate() {
            if layer.is_dielectric() {
                params.push(Self::LayerThickness(i));
                params.push(Self::LayerEpsilonR(i));
            }
        }
        params
    }

    pub fn label(self, config: &ViaConfig) -> String {
        match self {
            Self::ViaPitch => "Via pitch P".to_owned(),
            Self::TraceGap => "Trace gap S".to_owned(),
            Self::CageRadius => "Cage radius Rc".to_owned(),
            Self::BarrelRadius => "Barrel radius Rb".to_owned(),
            Self::RodRadius => "Stitching rod radius Rr".to_owned(),
            Self::AntipadRadius => "Antipad radius Ra".to_owned(),
            Self::TraceWidth => "Trace width W".to_owned(),
            Self::PadDiameter => "Pad diameter Dp".to_owned(),
            Self::LayerThickness(idx) => {
                let name = config
                    .stackup
                    .layers
                    .get(idx)
                    .map_or("Dielectric", |l| l.name.as_str());
                let di = config
                    .stackup
                    .dielectric_symbol_index(idx)
                    .unwrap_or(idx);
                format!("{name} Height H{di}")
            }
            Self::LayerEpsilonR(idx) => {
                let name = config
                    .stackup
                    .layers
                    .get(idx)
                    .map_or("Dielectric", |l| l.name.as_str());
                let di = config
                    .stackup
                    .dielectric_symbol_index(idx)
                    .unwrap_or(idx);
                format!("{name} ER{di}")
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

    pub fn get(self, config: &ViaConfig) -> Option<f64> {
        match self {
            Self::ViaPitch => config.via_pitch_m(),
            Self::TraceGap => config.trace_gap_m(),
            Self::CageRadius => config.stitching.map(|c| c.cage_radius_m),
            Self::BarrelRadius => Some(config.barrel_radius_m),
            Self::RodRadius => config.stitching.map(|c| c.rod_radius_m),
            Self::AntipadRadius => Some(config.antipad_radius_m),
            Self::TraceWidth => config.resolved_trace_width_m().ok(),
            Self::PadDiameter => Some(config.pad_diameter_m),
            Self::LayerThickness(i) => config.stackup.layers.get(i).map(|l| l.thickness_m),
            Self::LayerEpsilonR(i) => config
                .stackup
                .layers
                .get(i)
                .and_then(|l| l.epsilon_r().map(f64::from)),
        }
    }

    pub fn set(self, config: &mut ViaConfig, value: f64) {
        match self {
            Self::ViaPitch => {
                if let ViaTopology::Differential { via_pitch_m, .. } = &mut config.topology {
                    *via_pitch_m = value;
                }
            }
            Self::TraceGap => {
                if let ViaTopology::Differential { trace_gap_m, .. } = &mut config.topology {
                    *trace_gap_m = value;
                }
            }
            Self::CageRadius => {
                if let Some(c) = &mut config.stitching {
                    c.cage_radius_m = value;
                }
            }
            Self::BarrelRadius => config.barrel_radius_m = value,
            Self::RodRadius => {
                if let Some(c) = &mut config.stitching {
                    c.rod_radius_m = value;
                }
            }
            Self::AntipadRadius => config.antipad_radius_m = value,
            Self::TraceWidth => config.trace_width = TraceWidth::FixedM(value),
            Self::PadDiameter => config.pad_diameter_m = value,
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

    /// Safe geometric default search bounds respecting barrel/rod/antipad/pitch clearances.
    pub fn default_bounds(self, config: &ViaConfig) -> (f64, f64) {
        let cur = self.get(config).unwrap_or(0.5e-3);
        let half_p = 0.5 * config.via_pitch_m().unwrap_or(0.0);
        match self {
            Self::ViaPitch => {
                let lo = (config.pad_diameter_m + 0.05e-3)
                    .max(2.0 * config.barrel_radius_m + 0.10e-3)
                    .max(0.45e-3);
                let cage_r = config
                    .stitching
                    .map_or(config.antipad_radius_m, |c| c.cage_radius_m + c.rod_radius_m);
                let hi = (config.board_width_m - 2.0 * cage_r - 0.4e-3)
                    .min(3.5e-3)
                    .max(lo + 0.3e-3);
                (lo, hi)
            }
            Self::TraceGap => (0.08e-3, 1.5e-3),
            Self::CageRadius => {
                let min_clear = match config.stitching {
                    Some(c) => {
                        let min_barrel = config.barrel_radius_m + c.rod_radius_m + 0.08e-3;
                        let min_antipad = config.antipad_radius_m + c.rod_radius_m + 0.05e-3;
                        let min_neigh = if c.count > 1 && !config.is_differential() {
                            (c.rod_radius_m / (PI / c.count as f64).sin()) + 0.05e-3
                        } else {
                            0.0
                        };
                        min_barrel.max(min_antipad).max(min_neigh).max(0.25e-3)
                    }
                    None => 0.3e-3,
                };
                let max_board = (0.44 * config.board_width_m - half_p).min(3.0e-3);
                (min_clear, max_board.max(min_clear + 0.2e-3))
            }
            Self::BarrelRadius => {
                let pitch_cap = config
                    .via_pitch_m()
                    .map_or(f64::INFINITY, |p| 0.5 * p - 0.05e-3);
                let max_clear = match config.stitching {
                    Some(c) => (c.cage_radius_m - c.rod_radius_m - 0.08e-3)
                        .min(config.antipad_radius_m - 0.05e-3)
                        .min(0.5 * config.pad_diameter_m)
                        .min(pitch_cap),
                    None => (config.antipad_radius_m - 0.05e-3)
                        .min(0.5 * config.pad_diameter_m)
                        .min(pitch_cap),
                }
                .max(0.1e-3);
                (0.05e-3_f64.min(max_clear * 0.5), max_clear)
            }
            Self::RodRadius => {
                let max_clear = match config.stitching {
                    Some(c) => {
                        let by_barrel = c.cage_radius_m - config.barrel_radius_m - 0.08e-3;
                        let by_antipad = c.cage_radius_m - config.antipad_radius_m - 0.04e-3;
                        let by_neigh = if c.count > 1 && !config.is_differential() {
                            c.cage_radius_m * (PI / c.count as f64).sin() - 0.04e-3
                        } else {
                            0.4e-3
                        };
                        by_barrel
                            .min(by_antipad)
                            .min(by_neigh)
                            .clamp(0.08e-3, 0.5e-3)
                    }
                    None => 0.4e-3,
                };
                (0.04e-3_f64.min(max_clear * 0.5), max_clear)
            }
            Self::AntipadRadius => {
                let lo = (config.barrel_radius_m + 0.08e-3).max(0.15e-3);
                let hi = (config
                    .stitching
                    .map_or(2.2e-3, |c| (c.cage_radius_m - c.rod_radius_m - 0.04e-3).max(lo + 0.1e-3)))
                    .min(2.5e-3);
                (lo, hi.max(lo + 0.1e-3))
            }
            Self::TraceWidth => {
                let room = match config.trace_gap_m() {
                    Some(gap) => 0.5 * (config.board_width_m - gap),
                    None => config.board_width_m,
                };
                (0.08e-3, (0.6 * room).max(0.1e-3))
            }
            Self::PadDiameter => {
                // 0.1 mm annular ring up to the antipad edge (or the neighbouring pad).
                let lo = 2.0 * config.barrel_radius_m + 0.2e-3;
                let hi = (2.0 * config.antipad_radius_m)
                    .min(config.via_pitch_m().map_or(f64::INFINITY, |p| p - 0.1e-3));
                (lo, hi.max(lo + 0.05e-3))
            }
            Self::LayerEpsilonR(_) => (1.5, 12.0),
            Self::LayerThickness(i) => {
                let is_mask = matches!(
                    config.stackup.layers.get(i).map(|l| &l.kind),
                    Some(StackupLayerKind::Dielectric {
                        kind: DielectricKind::SolderMask,
                        ..
                    })
                );
                if is_mask {
                    (0.005e-3, 0.2e-3)
                } else {
                    ((cur * 0.35).max(0.1e-3), (cur * 2.5).min(6.0e-3))
                }
            }
        }
    }

    pub fn default_monotonicity(self, target: ViaSearchTarget) -> Monotonicity {
        match (self, target) {
            (Self::ViaPitch, _) => Monotonicity::Increasing,
            (Self::CageRadius, _) => Monotonicity::Increasing,
            (Self::BarrelRadius, _) => Monotonicity::Decreasing,
            (Self::RodRadius, _) => Monotonicity::Decreasing,
            (Self::LayerEpsilonR(_), _) => Monotonicity::Decreasing,
            (Self::TraceWidth | Self::PadDiameter, _) => Monotonicity::Decreasing,
            (Self::AntipadRadius, ViaSearchTarget::TdrMinZ | ViaSearchTarget::TdrCoaxZ) => {
                Monotonicity::Increasing
            }
            _ => Monotonicity::AutoDetect,
        }
    }
}

/// Complete specification of a 1D via parametric search.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaSearchSpec {
    pub param: ViaSearchParam,
    pub target: ViaSearchTarget,
    pub target_value: f64,
    pub tolerance: f64,
    pub bounds: (f64, f64),
    pub monotonicity: Monotonicity,
    pub freq_eval: FrequencyEval,
    pub max_iterations: usize,
    pub min_param_step: f64,
}

/// One evaluated via point saved during parametric search, preserving its full [`ViaConfig`] and
/// [`ViaResults`] for inspection.
#[derive(Clone, Debug)]
pub struct ViaSearchPoint {
    pub iteration: usize,
    pub param_value: f64,
    pub measured_value: f64,
    pub target_error: f64,
    pub bracket: (f64, f64),
    pub config: ViaConfig,
    pub results: Option<ViaResults>,
}

/// Instant 2D quasi-static analytical baseline solve for the coaxial cage section.
#[derive(Clone, Copy, Debug)]
pub struct ViaAnalyticalSolve {
    pub param_value: f64,
    pub target_value: f64,
    pub local_slope: Option<f64>,
}

/// Solves `spec` instantaneously against `ViaConfig::coax_z0_2d()` when applicable.
pub fn solve_via_analytical(
    base_config: &ViaConfig,
    spec: &ViaSearchSpec,
) -> Option<ViaAnalyticalSolve> {
    // Only parameters that affect the 2D coax cross-section have a non-constant 2D response
    if !matches!(
        spec.param,
        ViaSearchParam::ViaPitch
            | ViaSearchParam::CageRadius
            | ViaSearchParam::BarrelRadius
            | ViaSearchParam::RodRadius
            | ViaSearchParam::LayerEpsilonR(_)
    ) {
        return None;
    }
    let mut probe = base_config.clone();
    let cur_x = spec.param.get(base_config)?;
    spec.target.extract_analytical(&probe)?;

    let mut search = WeightedBinarySearch::new(
        spec.bounds,
        spec.target_value,
        (spec.tolerance * 0.05).max(1e-3),
        (spec.bounds.1 - spec.bounds.0) * 1e-5,
        40,
        spec.monotonicity,
        spec.param.domain_space(),
        Some(cur_x),
        None,
    )
    .ok()?;

    let mut history = Vec::new();
    while let Some(x) = search.next_candidate() {
        spec.param.set(&mut probe, x);
        let y = spec.target.extract_analytical(&probe)?;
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
        spec.param.set(&mut probe, x_lo);
        let y0 = spec.target.extract_analytical(&probe);
        spec.param.set(&mut probe, x_hi);
        let y1 = spec.target.extract_analytical(&probe);
        match (y0, y1) {
            (Some(a), Some(b)) => Some((b - a) / (x_hi - x_lo)),
            _ => None,
        }
    } else {
        None
    };

    Some(ViaAnalyticalSolve {
        param_value: best_x,
        target_value: best_y,
        local_slope,
    })
}

/// Builds a [`WeightedBinarySearch`] for 3D via FDTD, warm-started from [`solve_via_analytical`]
/// when available.
pub fn build_via_fdtd_search(
    base_config: &ViaConfig,
    spec: &ViaSearchSpec,
) -> Result<WeightedBinarySearch, String> {
    let warm = solve_via_analytical(base_config, spec);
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

/// Headless async entry point running a 3D FDTD parametric via search to completion.
pub async fn parametric_search_via_fdtd(
    ctx: &GpuContext,
    base_config: &ViaConfig,
    spec: &ViaSearchSpec,
) -> Result<(SearchStatus, Vec<ViaSearchPoint>), String> {
    let mut search = build_via_fdtd_search(base_config, spec)?;
    let mut points = Vec::new();

    while let Some(x) = search.next_candidate() {
        let mut cfg = base_config.clone();
        spec.param.set(&mut cfg, x);
        let res = simulate_via(ctx, &cfg).await?;
        let measured = spec
            .target
            .extract_from_results(&res, spec.freq_eval)
            .ok_or_else(|| format!("failed to extract {} from via FDTD run", spec.target.label()))?;
        let status = search.record(x, measured);
        points.push(ViaSearchPoint {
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
    fn analytical_2d_coax_solve_hits_50ohm_cage_radius() {
        let cfg = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
        let param = ViaSearchParam::CageRadius;
        let spec = ViaSearchSpec {
            param,
            target: ViaSearchTarget::CoaxViaZ0,
            target_value: 50.0,
            tolerance: 0.25,
            bounds: param.default_bounds(&cfg),
            monotonicity: param.default_monotonicity(ViaSearchTarget::CoaxViaZ0),
            freq_eval: FrequencyEval::BandAverage {
                f_lo_ghz: 2.0,
                f_hi_ghz: 15.0,
            },
            max_iterations: 8,
            min_param_step: 5e-6,
        };
        let solved = solve_via_analytical(&cfg, &spec).expect("2D coax solve");
        assert!((solved.target_value - 50.0).abs() < 0.1);
        assert!(solved.local_slope.unwrap() > 0.0);
    }

    #[test]
    fn analytical_2d_diff_coax_solve_hits_100ohm_via_pitch() {
        let cfg = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[1]);
        let param = ViaSearchParam::ViaPitch;
        let spec = ViaSearchSpec {
            param,
            target: ViaSearchTarget::CoaxViaZ0,
            target_value: 100.0,
            tolerance: 0.25,
            bounds: param.default_bounds(&cfg),
            monotonicity: param.default_monotonicity(ViaSearchTarget::CoaxViaZ0),
            freq_eval: FrequencyEval::BandAverage {
                f_lo_ghz: 2.0,
                f_hi_ghz: 15.0,
            },
            max_iterations: 8,
            min_param_step: 5e-6,
        };
        let solved = solve_via_analytical(&cfg, &spec).expect("2D diff coax solve");
        assert!((solved.target_value - 100.0).abs() < 0.2);
        assert!(solved.local_slope.unwrap() > 0.0);
    }
}
