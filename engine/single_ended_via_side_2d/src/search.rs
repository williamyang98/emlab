//! Monotonic safeguarded weighted binary search for `single_ended_via_side_2d`.
//!
//! Goal-seeks via target impedance `Z0`, capacitance `C`, inductance `L`, or effective
//! permittivity `ε_eff` by varying antipad diameter, pad diameter, barrel diameter, dielectric
//! heights, or dielectric constants using the axisymmetric 2D cylindrical solver.

pub use rf_math::{DomainSpace, Monotonicity, SearchStatus, WeightedBinarySearch};

use crate::{
    config::{SingleEndedVia2dConfig, ViaLayerKind},
    results::SingleEndedVia2dResults,
    runner::run_sync,
};

/// Target electrical metric to goal-seek for the single-ended via.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchTarget {
    Z0,
    CapacitanceFf,
    InductancePh,
    EpsEff,
}

impl ViaSearchTarget {
    pub const ALL: [Self; 4] = [
        Self::Z0,
        Self::CapacitanceFf,
        Self::InductancePh,
        Self::EpsEff,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Z0 => "Impedance Z0",
            Self::CapacitanceFf => "Capacitance (fF)",
            Self::InductancePh => "Inductance (pH)",
            Self::EpsEff => "Effective ε_eff",
        }
    }

    pub const fn unit(self) -> &'static str {
        match self {
            Self::Z0 => "Ω",
            Self::CapacitanceFf => "fF",
            Self::InductancePh => "pH",
            Self::EpsEff => "",
        }
    }

    pub const fn default_target(self) -> f64 {
        match self {
            Self::Z0 => 50.0,
            Self::CapacitanceFf => 150.0,
            Self::InductancePh => 300.0,
            Self::EpsEff => 3.5,
        }
    }

    pub const fn default_tolerance(self) -> f64 {
        match self {
            Self::Z0 => 0.5,
            Self::CapacitanceFf => 1.0,
            Self::InductancePh => 2.0,
            Self::EpsEff => 0.02,
        }
    }

    pub fn extract(self, res: &SingleEndedVia2dResults) -> f64 {
        match self {
            Self::Z0 => res.z0_ohms,
            Self::CapacitanceFf => res.capacitance_f * 1e15,
            Self::InductancePh => res.inductance_h * 1e12,
            Self::EpsEff => res.eps_eff,
        }
    }
}

/// Design parameter on [`SingleEndedVia2dConfig`] that can be varied during parametric search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchParam {
    AntipadDiameter(usize),
    PadDiameter(usize),
    BarrelDiameter,
    DielectricHeight(usize),
    DielectricEr(usize),
    TopSoldermaskHeight,
    BottomSoldermaskHeight,
    TopSoldermaskEr,
    BottomSoldermaskEr,
    BarrelFillEr,
}

impl ViaSearchParam {
    pub fn available_for(config: &SingleEndedVia2dConfig) -> Vec<Self> {
        let mut params = Vec::new();
        for (i, layer) in config.copper_layers.iter().enumerate() {
            match layer.kind {
                ViaLayerKind::Plane {
                    pad_diameter_m, ..
                } => {
                    params.push(Self::AntipadDiameter(i));
                    if pad_diameter_m.is_some() {
                        params.push(Self::PadDiameter(i));
                    }
                }
                ViaLayerKind::Pad {
                    antipad_diameter_m, ..
                } => {
                    params.push(Self::PadDiameter(i));
                    if antipad_diameter_m.is_some() {
                        params.push(Self::AntipadDiameter(i));
                    }
                }
            }
        }
        params.push(Self::BarrelDiameter);
        for i in 0..config.dielectrics.len() {
            params.push(Self::DielectricHeight(i));
            params.push(Self::DielectricEr(i));
        }
        params.push(Self::TopSoldermaskHeight);
        params.push(Self::BottomSoldermaskHeight);
        params.push(Self::TopSoldermaskEr);
        params.push(Self::BottomSoldermaskEr);
        params.push(Self::BarrelFillEr);
        params
    }

    pub fn label(self, config: &SingleEndedVia2dConfig) -> String {
        match self {
            Self::AntipadDiameter(i) => format!("Antipad DA{i}"),
            Self::PadDiameter(i) => format!("Via Pad DP{i}"),
            Self::BarrelDiameter => "Barrel Diameter DB".to_owned(),
            Self::DielectricHeight(i) => {
                let name = config
                    .dielectrics
                    .get(i)
                    .map_or("Dielectric", |d| d.name.as_str());
                format!("{name} Height H{}", i + 1)
            }
            Self::DielectricEr(i) => {
                let name = config
                    .dielectrics
                    .get(i)
                    .map_or("Dielectric", |d| d.name.as_str());
                format!("{name} ER{}", i + 1)
            }
            Self::TopSoldermaskHeight => "Top Soldermask H0".to_owned(),
            Self::BottomSoldermaskHeight => "Bottom Soldermask H_bot".to_owned(),
            Self::TopSoldermaskEr => "Top Soldermask ER0".to_owned(),
            Self::BottomSoldermaskEr => "Bottom Soldermask ER_bot".to_owned(),
            Self::BarrelFillEr => "Barrel Fill ERB".to_owned(),
        }
    }

    pub const fn is_length(self) -> bool {
        !matches!(
            self,
            Self::DielectricEr(_)
                | Self::TopSoldermaskEr
                | Self::BottomSoldermaskEr
                | Self::BarrelFillEr
        )
    }

    pub const fn domain_space(self) -> DomainSpace {
        if self.is_length() {
            DomainSpace::Log
        } else {
            DomainSpace::Linear
        }
    }

    pub fn get(self, config: &SingleEndedVia2dConfig) -> Option<f64> {
        match self {
            Self::AntipadDiameter(i) => config.copper_layers.get(i).and_then(|l| match l.kind {
                ViaLayerKind::Plane {
                    antipad_diameter_m, ..
                } => Some(antipad_diameter_m),
                ViaLayerKind::Pad {
                    antipad_diameter_m, ..
                } => antipad_diameter_m,
            }),
            Self::PadDiameter(i) => config.copper_layers.get(i).and_then(|l| match l.kind {
                ViaLayerKind::Pad { pad_diameter_m, .. } => Some(pad_diameter_m),
                ViaLayerKind::Plane { pad_diameter_m, .. } => pad_diameter_m,
            }),
            Self::BarrelDiameter => Some(config.barrel_diameter_m),
            Self::DielectricHeight(i) => config.dielectrics.get(i).map(|d| d.height_m),
            Self::DielectricEr(i) => config.dielectrics.get(i).map(|d| d.epsilon_r),
            Self::TopSoldermaskHeight => Some(config.top_soldermask_height_m),
            Self::BottomSoldermaskHeight => Some(config.bottom_soldermask_height_m),
            Self::TopSoldermaskEr => Some(config.top_soldermask_er),
            Self::BottomSoldermaskEr => Some(config.bottom_soldermask_er),
            Self::BarrelFillEr => Some(config.barrel_fill_er),
        }
    }

    pub fn set(self, config: &mut SingleEndedVia2dConfig, value: f64) {
        match self {
            Self::AntipadDiameter(i) => {
                if let Some(l) = config.copper_layers.get_mut(i) {
                    match &mut l.kind {
                        ViaLayerKind::Plane {
                            antipad_diameter_m, ..
                        } => *antipad_diameter_m = value,
                        ViaLayerKind::Pad {
                            antipad_diameter_m: Some(da),
                            ..
                        } => *da = value,
                        _ => {}
                    }
                }
            }
            Self::PadDiameter(i) => {
                if let Some(l) = config.copper_layers.get_mut(i) {
                    match &mut l.kind {
                        ViaLayerKind::Pad { pad_diameter_m, .. } => *pad_diameter_m = value,
                        ViaLayerKind::Plane {
                            pad_diameter_m: Some(dp),
                            ..
                        } => *dp = value,
                        _ => {}
                    }
                }
            }
            Self::BarrelDiameter => config.barrel_diameter_m = value,
            Self::DielectricHeight(i) => {
                if let Some(d) = config.dielectrics.get_mut(i) {
                    d.height_m = value;
                }
            }
            Self::DielectricEr(i) => {
                if let Some(d) = config.dielectrics.get_mut(i) {
                    d.epsilon_r = value;
                }
            }
            Self::TopSoldermaskHeight => config.top_soldermask_height_m = value,
            Self::BottomSoldermaskHeight => config.bottom_soldermask_height_m = value,
            Self::TopSoldermaskEr => config.top_soldermask_er = value,
            Self::BottomSoldermaskEr => config.bottom_soldermask_er = value,
            Self::BarrelFillEr => config.barrel_fill_er = value,
        }
    }

    /// Safe physical bounds that keep `pad >= barrel`, `antipad > pad`, and `antipad < 2*board_radius`.
    pub fn default_bounds(self, config: &SingleEndedVia2dConfig) -> (f64, f64) {
        let cur = self.get(config).unwrap_or(0.25e-3);
        let max_d = (2.0 * config.board_radius_m * 0.9).max(cur * 1.2);
        match self {
            Self::AntipadDiameter(i) => {
                let min_inner = config
                    .copper_layers
                    .get(i)
                    .and_then(|l| match l.kind {
                        ViaLayerKind::Plane { pad_diameter_m, .. } => pad_diameter_m,
                        ViaLayerKind::Pad { pad_diameter_m, .. } => Some(pad_diameter_m),
                    })
                    .unwrap_or(config.barrel_diameter_m);
                let lo = (min_inner + 0.03e-3).max(cur * 0.5);
                let hi = (cur * 3.0).min(max_d).max(lo + 0.05e-3);
                (lo, hi)
            }
            Self::PadDiameter(i) => {
                let min_d = config.barrel_diameter_m;
                let max_clear = config
                    .copper_layers
                    .get(i)
                    .and_then(|l| match l.kind {
                        ViaLayerKind::Plane {
                            antipad_diameter_m, ..
                        } => Some(antipad_diameter_m - 0.03e-3),
                        ViaLayerKind::Pad {
                            antipad_diameter_m, ..
                        } => antipad_diameter_m.map(|da| da - 0.03e-3),
                    })
                    .unwrap_or(max_d);
                let lo = min_d.max(cur * 0.5);
                let hi = (cur * 2.5).min(max_clear).max(lo + 0.02e-3);
                (lo, hi)
            }
            Self::BarrelDiameter => {
                let mut upper = max_d;
                for l in &config.copper_layers {
                    match l.kind {
                        ViaLayerKind::Pad { pad_diameter_m, .. } => {
                            upper = upper.min(pad_diameter_m);
                        }
                        ViaLayerKind::Plane {
                            antipad_diameter_m,
                            pad_diameter_m,
                        } => {
                            upper = upper.min(
                                pad_diameter_m.unwrap_or(antipad_diameter_m - 0.03e-3),
                            );
                        }
                    }
                }
                let lo = (cur * 0.4).max(0.05e-3);
                let hi = upper.min(cur * 2.5).max(lo + 0.02e-3);
                (lo, hi)
            }
            Self::DielectricHeight(_) => ((cur * 0.3).max(0.02e-3), (cur * 3.0).min(3.0e-3)),
            Self::TopSoldermaskHeight | Self::BottomSoldermaskHeight => (0.005e-3, 0.15e-3),
            Self::DielectricEr(_)
            | Self::TopSoldermaskEr
            | Self::BottomSoldermaskEr
            | Self::BarrelFillEr => (1.5, 12.0),
        }
    }

    pub const fn default_monotonicity(self, target: ViaSearchTarget) -> Monotonicity {
        match (self, target) {
            // Larger antipad -> lower capacitance -> higher Z0
            (Self::AntipadDiameter(_), ViaSearchTarget::Z0) => Monotonicity::Increasing,
            (Self::AntipadDiameter(_), ViaSearchTarget::CapacitanceFf) => Monotonicity::Decreasing,

            // Larger pad -> higher capacitance -> lower Z0
            (Self::PadDiameter(_), ViaSearchTarget::Z0) => Monotonicity::Decreasing,
            (Self::PadDiameter(_), ViaSearchTarget::CapacitanceFf) => Monotonicity::Increasing,

            // Larger barrel -> higher C and lower L -> lower Z0
            (Self::BarrelDiameter, ViaSearchTarget::Z0) => Monotonicity::Decreasing,
            (Self::BarrelDiameter, ViaSearchTarget::CapacitanceFf) => Monotonicity::Increasing,
            (Self::BarrelDiameter, ViaSearchTarget::InductancePh) => Monotonicity::Decreasing,

            // Higher dielectric constant -> higher C & eps_eff -> lower Z0
            (
                Self::DielectricEr(_)
                | Self::TopSoldermaskEr
                | Self::BottomSoldermaskEr
                | Self::BarrelFillEr,
                ViaSearchTarget::Z0,
            ) => Monotonicity::Decreasing,
            (
                Self::DielectricEr(_)
                | Self::TopSoldermaskEr
                | Self::BottomSoldermaskEr
                | Self::BarrelFillEr,
                ViaSearchTarget::CapacitanceFf | ViaSearchTarget::EpsEff,
            ) => Monotonicity::Increasing,

            // Taller dielectric -> higher L -> typically higher Z0
            (Self::DielectricHeight(_), ViaSearchTarget::InductancePh) => Monotonicity::Increasing,

            _ => Monotonicity::AutoDetect,
        }
    }
}

/// Complete specification of a 1D parametric search run for a single-ended via.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaParametricSearchSpec {
    pub param: ViaSearchParam,
    pub target: ViaSearchTarget,
    pub target_value: f64,
    pub tolerance: f64,
    pub bounds: (f64, f64),
    pub monotonicity: Monotonicity,
    pub max_iterations: usize,
    pub min_param_step: f64,
}

/// One evaluated point saved during a via parametric search.
#[derive(Clone, Debug)]
pub struct ViaSearchPoint {
    pub iteration: usize,
    pub param_value: f64,
    pub measured_value: f64,
    pub target_error: f64,
    pub bracket: (f64, f64),
    pub config: SingleEndedVia2dConfig,
    pub results: Option<SingleEndedVia2dResults>,
}

/// Builds a [`WeightedBinarySearch`] for the 2D cylindrical via solver.
pub fn build_via_search(
    base_config: &SingleEndedVia2dConfig,
    spec: &ViaParametricSearchSpec,
) -> Result<WeightedBinarySearch, String> {
    let initial_guess = spec.param.get(base_config);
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

/// Headless synchronous entry point running a 2D cylindrical via parametric search to completion.
pub fn parametric_search_sync(
    base_config: &SingleEndedVia2dConfig,
    spec: &ViaParametricSearchSpec,
) -> Result<(SearchStatus, Vec<ViaSearchPoint>), String> {
    let mut search = build_via_search(base_config, spec)?;
    let mut points = Vec::new();

    while let Some(x) = search.next_candidate() {
        let mut cfg = base_config.clone();
        spec.param.set(&mut cfg, x);
        let res = run_sync(&cfg)?;
        let measured = spec.target.extract(&res);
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
    fn antipad_search_hits_target_impedance_on_3layer_via() {
        let mut cfg = SingleEndedVia2dConfig::standard_3layer_fr4();
        cfg.resolution_m = 0.025e-3;
        let param = ViaSearchParam::AntipadDiameter(1);
        let target_z0 = 34.0;
        let spec = ViaParametricSearchSpec {
            param,
            target: ViaSearchTarget::Z0,
            target_value: target_z0,
            tolerance: 0.5,
            bounds: (0.28e-3, 1.20e-3),
            monotonicity: param.default_monotonicity(ViaSearchTarget::Z0),
            max_iterations: 10,
            min_param_step: 2e-6,
        };
        let (status, pts) = parametric_search_sync(&cfg, &spec).expect("via antipad search");
        assert!(
            matches!(status, SearchStatus::Converged { .. }),
            "expected convergence to {target_z0} Ω via antipad tuning, got {status:?}"
        );
        let best = &pts[status.best_index().unwrap()];
        assert!((best.measured_value - target_z0).abs() <= 0.5);
    }
}
