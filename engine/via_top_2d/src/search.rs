//! Monotonic safeguarded weighted binary search for `via_top_2d`, with instant 2D quasi-static
//! analytical warm-start (`rf_math::coax_cage_impedance_2d` / `diff_coax_cage_impedance_2d` /
//! exact coaxial formula) followed by 2D finite-volume convergence.

use std::f64::consts::PI;

pub use rf_math::{DomainSpace, Monotonicity, SearchStatus, WeightedBinarySearch};

use crate::{
    GroundReturn2d, ViaTop2dConfig, ViaTop2dResults, ViaTopAnalytics2d, ViaTopTopology, run_sync,
};

/// Target electrical impedance metric to goal-seek on the 2D top cross-section via.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaTopSearchTarget {
    Z0,
    ZDiff,
    ZComm,
    ZOdd,
    ZEven,
}

impl ViaTopSearchTarget {
    pub fn available_for(config: &ViaTop2dConfig) -> Vec<Self> {
        if config.is_differential() {
            vec![Self::ZDiff, Self::ZComm, Self::ZOdd, Self::ZEven]
        } else {
            vec![Self::Z0]
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Z0 => "Z0",
            Self::ZDiff => "Zdiff",
            Self::ZComm => "Zcomm",
            Self::ZOdd => "Zodd",
            Self::ZEven => "Zeven",
        }
    }

    pub const fn default_target(self) -> f64 {
        match self {
            Self::Z0 => 50.0,
            Self::ZDiff => 100.0,
            Self::ZComm => 25.0,
            Self::ZOdd => 50.0,
            Self::ZEven => 50.0,
        }
    }

    pub const fn default_tolerance(self) -> f64 {
        match self {
            Self::ZDiff => 0.75,
            _ => 0.5,
        }
    }

    pub fn extract_analytical(self, config: &ViaTop2dConfig) -> Option<f64> {
        let a = config.analytics()?.ok()?;
        match (self, a) {
            (Self::Z0, ViaTopAnalytics2d::SingleEnded { z0_ohms, .. }) => Some(z0_ohms),
            (Self::ZDiff, ViaTopAnalytics2d::Differential(d)) => Some(d.z_diff_ohms),
            (Self::ZComm, ViaTopAnalytics2d::Differential(d)) => d.z_common_ohms,
            (Self::ZOdd, ViaTopAnalytics2d::Differential(d)) => Some(d.z0_odd_ohms),
            (Self::ZEven, ViaTopAnalytics2d::Differential(d)) => d.z0_even_ohms,
            _ => None,
        }
    }

    pub fn extract_from_results(self, res: &ViaTop2dResults) -> Option<f64> {
        let modes = res.modes();
        let mode = match self {
            Self::Z0 => modes.single,
            Self::ZDiff => modes.differential(),
            Self::ZComm => modes.common(),
            Self::ZOdd => modes.odd,
            Self::ZEven => modes.even,
        };
        mode.map(|m| m.z0_ohms)
    }
}

/// Design parameter on [`ViaTop2dConfig`] that can be varied during parametric search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaTopSearchParam {
    ViaPitch,
    BarrelDiameter,
    CageRadius,
    RodDiameter,
    AntipadDiameter,
    DielectricEr,
}

impl ViaTopSearchParam {
    pub fn available_for(config: &ViaTop2dConfig) -> Vec<Self> {
        let mut params = Vec::new();
        if config.is_differential() {
            params.push(Self::ViaPitch);
        }
        params.push(Self::BarrelDiameter);
        match config.ground_return {
            GroundReturn2d::StitchingCage(_) => {
                params.push(Self::CageRadius);
                params.push(Self::RodDiameter);
            }
            GroundReturn2d::AntipadPlane { .. } => {
                params.push(Self::AntipadDiameter);
            }
            GroundReturn2d::None => {}
        }
        params.push(Self::DielectricEr);
        params
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ViaPitch => "Via Pitch P",
            Self::BarrelDiameter => "Barrel Diameter DB",
            Self::CageRadius => "Cage Radius Rc",
            Self::RodDiameter => "Stitching Rod Dr",
            Self::AntipadDiameter => "Antipad Diameter DA",
            Self::DielectricEr => "Dielectric εr",
        }
    }

    pub const fn is_length(self) -> bool {
        !matches!(self, Self::DielectricEr)
    }

    pub const fn domain_space(self) -> DomainSpace {
        if self.is_length() {
            DomainSpace::Log
        } else {
            DomainSpace::Linear
        }
    }

    pub fn get(self, config: &ViaTop2dConfig) -> Option<f64> {
        match self {
            Self::ViaPitch => config.via_pitch_m(),
            Self::BarrelDiameter => Some(config.barrel_diameter_m),
            Self::CageRadius => match config.ground_return {
                GroundReturn2d::StitchingCage(c) => Some(c.cage_radius_m),
                _ => None,
            },
            Self::RodDiameter => match config.ground_return {
                GroundReturn2d::StitchingCage(c) => Some(c.rod_diameter_m),
                _ => None,
            },
            Self::AntipadDiameter => match config.ground_return {
                GroundReturn2d::AntipadPlane { antipad_diameter_m } => Some(antipad_diameter_m),
                _ => None,
            },
            Self::DielectricEr => Some(f64::from(config.dielectric_er)),
        }
    }

    pub fn set(self, config: &mut ViaTop2dConfig, value: f64) {
        match self {
            Self::ViaPitch => {
                if let ViaTopTopology::Differential { via_pitch_m } = &mut config.topology {
                    *via_pitch_m = value;
                }
            }
            Self::BarrelDiameter => config.barrel_diameter_m = value,
            Self::CageRadius => {
                if let GroundReturn2d::StitchingCage(c) = &mut config.ground_return {
                    c.cage_radius_m = value;
                }
            }
            Self::RodDiameter => {
                if let GroundReturn2d::StitchingCage(c) = &mut config.ground_return {
                    c.rod_diameter_m = value;
                }
            }
            Self::AntipadDiameter => {
                if let GroundReturn2d::AntipadPlane { antipad_diameter_m } =
                    &mut config.ground_return
                {
                    *antipad_diameter_m = value;
                }
            }
            Self::DielectricEr => config.dielectric_er = value as f32,
        }
    }

    pub fn default_bounds(self, config: &ViaTop2dConfig) -> (f64, f64) {
        let cur = self.get(config).unwrap_or(0.5e-3);
        let rb = 0.5 * config.barrel_diameter_m;
        match self {
            Self::ViaPitch => {
                let lo = (config.barrel_diameter_m + 0.10e-3).max(0.35e-3);
                let hi = (cur * 3.0).clamp(lo + 0.3e-3, 4.0e-3);
                (lo, hi)
            }
            Self::BarrelDiameter => {
                let mut upper = 2.0e-3_f64;
                if let Some(p) = config.via_pitch_m() {
                    upper = upper.min(p - 0.08e-3);
                }
                match config.ground_return {
                    GroundReturn2d::StitchingCage(c) => {
                        upper = upper.min(2.0 * (c.cage_radius_m - 0.5 * c.rod_diameter_m - 0.05e-3));
                    }
                    GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                        upper = upper.min(antipad_diameter_m - 0.08e-3);
                    }
                    GroundReturn2d::None => {}
                }
                let lo = (cur * 0.3).clamp(0.08e-3, (upper * 0.5).max(0.08e-3));
                (lo, upper.max(lo + 0.05e-3))
            }
            Self::CageRadius => {
                let lo = match config.ground_return {
                    GroundReturn2d::StitchingCage(c) => {
                        let rr = 0.5 * c.rod_diameter_m;
                        let by_barrel = rb + rr + 0.08e-3;
                        let by_neigh = if c.count > 1 && !config.is_differential() {
                            (rr / (PI / c.count as f64).sin()) + 0.05e-3
                        } else {
                            0.0
                        };
                        by_barrel.max(by_neigh).max(0.30e-3)
                    }
                    _ => 0.30e-3,
                };
                (lo, (cur * 2.5).clamp(lo + 0.3e-3, 4.0e-3))
            }
            Self::RodDiameter => {
                let upper = match config.ground_return {
                    GroundReturn2d::StitchingCage(c) => {
                        let by_barrel = 2.0 * (c.cage_radius_m - rb - 0.06e-3);
                        let by_neigh = if c.count > 1 && !config.is_differential() {
                            2.0 * (c.cage_radius_m * (PI / c.count as f64).sin() - 0.04e-3)
                        } else {
                            0.8e-3
                        };
                        by_barrel.min(by_neigh).clamp(0.10e-3, 1.0e-3)
                    }
                    _ => 0.6e-3,
                };
                (0.06e-3_f64.min(upper * 0.5), upper)
            }
            Self::AntipadDiameter => {
                let lo = (config.barrel_diameter_m + 0.10e-3).max(0.30e-3);
                let hi = (cur * 3.0).clamp(lo + 0.5e-3, 6.0e-3);
                (lo, hi)
            }
            Self::DielectricEr => (1.5, 12.0),
        }
    }

    pub const fn default_monotonicity(self, _target: ViaTopSearchTarget) -> Monotonicity {
        match self {
            Self::ViaPitch | Self::CageRadius | Self::AntipadDiameter => Monotonicity::Increasing,
            Self::BarrelDiameter | Self::RodDiameter | Self::DielectricEr => {
                Monotonicity::Decreasing
            }
        }
    }
}

/// Complete specification of a 1D parametric search on `via_top_2d`.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaTopSearchSpec {
    pub param: ViaTopSearchParam,
    pub target: ViaTopSearchTarget,
    pub target_value: f64,
    pub tolerance: f64,
    pub bounds: (f64, f64),
    pub monotonicity: Monotonicity,
    pub max_iterations: usize,
    pub min_param_step: f64,
}

/// Instant analytical warm-start solution when a closed-form / BEM model applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViaTopAnalyticalSolve {
    pub param_value: f64,
    pub target_value: f64,
    pub iterations: usize,
}

/// One evaluated point saved during a `via_top_2d` parametric search.
#[derive(Clone, Debug)]
pub struct ViaTopSearchPoint {
    pub iteration: usize,
    pub param_value: f64,
    pub measured_value: f64,
    pub target_error: f64,
    pub bracket: (f64, f64),
    pub config: ViaTop2dConfig,
    pub results: Option<ViaTop2dResults>,
}

/// Runs an instant 2D quasi-static analytical warm-start search when applicable.
pub fn solve_analytical_via_top(
    base_config: &ViaTop2dConfig,
    spec: &ViaTopSearchSpec,
) -> Option<ViaTopAnalyticalSolve> {
    spec.target.extract_analytical(base_config)?;
    let mut search = WeightedBinarySearch::new(
        spec.bounds,
        spec.target_value,
        (spec.tolerance * 0.25).max(1e-3),
        spec.min_param_step * 0.25,
        24,
        spec.monotonicity,
        spec.param.domain_space(),
        spec.param.get(base_config),
        None,
    )
    .ok()?;

    let mut best: Option<ViaTopAnalyticalSolve> = None;
    let mut best_err = f64::INFINITY;
    let mut iters = 0usize;

    while let Some(x) = search.next_candidate() {
        iters += 1;
        let mut cfg = base_config.clone();
        spec.param.set(&mut cfg, x);
        let y = spec.target.extract_analytical(&cfg)?;
        let err = (y - spec.target_value).abs();
        if err < best_err {
            best_err = err;
            best = Some(ViaTopAnalyticalSolve {
                param_value: x,
                target_value: y,
                iterations: iters,
            });
        }
        if search.record(x, y).is_finished() {
            break;
        }
    }
    best
}

/// Builds a [`WeightedBinarySearch`] warm-started from `solve_analytical_via_top` when available.
pub fn build_via_top_search(
    base_config: &ViaTop2dConfig,
    spec: &ViaTopSearchSpec,
) -> Result<WeightedBinarySearch, String> {
    let warm = solve_analytical_via_top(base_config, spec).map(|a| a.param_value);
    let initial_guess = warm.or_else(|| spec.param.get(base_config));
    WeightedBinarySearch::new(
        spec.bounds,
        spec.target_value,
        spec.tolerance,
        spec.min_param_step,
        spec.max_iterations,
        spec.monotonicity,
        spec.param.domain_space(),
        initial_guess,
        None,
    )
}

/// Headless synchronous entry point running a `via_top_2d` parametric search to completion.
pub fn parametric_search_sync(
    base_config: &ViaTop2dConfig,
    spec: &ViaTopSearchSpec,
) -> Result<(SearchStatus, Vec<ViaTopSearchPoint>), String> {
    let mut search = build_via_top_search(base_config, spec)?;
    let mut points = Vec::new();

    while let Some(x) = search.next_candidate() {
        let mut cfg = base_config.clone();
        spec.param.set(&mut cfg, x);
        let res = run_sync(&cfg)?;
        let measured = spec
            .target
            .extract_from_results(&res)
            .ok_or_else(|| format!("could not extract {}", spec.target.label()))?;
        let status = search.record(x, measured);
        points.push(ViaTopSearchPoint {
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
