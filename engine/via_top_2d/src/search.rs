//! What a search can vary and read on this via. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from [`ViaTop2dConfig::analytics`] when it applies.

use std::f64::consts::PI;

use rf_math::{FrequencyEval, LineTarget, Monotonicity, SearchDesign};

use crate::{GroundReturn2d, TemResults2d, ViaTop2dConfig, ViaTopAnalytics2d, ViaTopTopology};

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

impl SearchDesign for ViaTop2dConfig {
    type Param = ViaTopSearchParam;
    type Target = LineTarget;
    type Results = TemResults2d;

    const MIN_LENGTH_STEP_M: f64 = 2e-6;
    const MAX_RUNS: usize = 10;

    fn param_value(&self, param: ViaTopSearchParam) -> Option<f64> {
        match param {
            ViaTopSearchParam::ViaPitch => self.via_pitch_m(),
            ViaTopSearchParam::BarrelDiameter => Some(self.barrel_diameter_m),
            ViaTopSearchParam::CageRadius => match self.ground_return {
                GroundReturn2d::StitchingCage(c) => Some(c.cage_radius_m),
                _ => None,
            },
            ViaTopSearchParam::RodDiameter => match self.ground_return {
                GroundReturn2d::StitchingCage(c) => Some(c.rod_diameter_m),
                _ => None,
            },
            ViaTopSearchParam::AntipadDiameter => match self.ground_return {
                GroundReturn2d::AntipadPlane { antipad_diameter_m } => Some(antipad_diameter_m),
                _ => None,
            },
            ViaTopSearchParam::DielectricEr => Some(f64::from(self.dielectric_er)),
        }
    }

    fn set_param(&mut self, param: ViaTopSearchParam, value: f64) {
        match param {
            ViaTopSearchParam::ViaPitch => {
                if let ViaTopTopology::Differential { via_pitch_m } = &mut self.topology {
                    *via_pitch_m = value;
                }
            }
            ViaTopSearchParam::BarrelDiameter => self.barrel_diameter_m = value,
            ViaTopSearchParam::CageRadius => {
                if let GroundReturn2d::StitchingCage(c) = &mut self.ground_return {
                    c.cage_radius_m = value;
                }
            }
            ViaTopSearchParam::RodDiameter => {
                if let GroundReturn2d::StitchingCage(c) = &mut self.ground_return {
                    c.rod_diameter_m = value;
                }
            }
            ViaTopSearchParam::AntipadDiameter => {
                if let GroundReturn2d::AntipadPlane { antipad_diameter_m } = &mut self.ground_return
                {
                    *antipad_diameter_m = value;
                }
            }
            ViaTopSearchParam::DielectricEr => self.dielectric_er = value as f32,
        }
    }

    fn is_length(param: ViaTopSearchParam) -> bool {
        !matches!(param, ViaTopSearchParam::DielectricEr)
    }

    fn param_bounds(&self, param: ViaTopSearchParam) -> (f64, f64) {
        let cur = self.param_value(param).unwrap_or(0.5e-3);
        let rb = 0.5 * self.barrel_diameter_m;
        match param {
            ViaTopSearchParam::ViaPitch => {
                let lo = (self.barrel_diameter_m + 0.10e-3).max(0.35e-3);
                let hi = (cur * 3.0).clamp(lo + 0.3e-3, 4.0e-3);
                (lo, hi)
            }
            ViaTopSearchParam::BarrelDiameter => {
                let mut upper = 2.0e-3_f64;
                if let Some(p) = self.via_pitch_m() {
                    upper = upper.min(p - 0.08e-3);
                }
                match self.ground_return {
                    GroundReturn2d::StitchingCage(c) => {
                        upper =
                            upper.min(2.0 * (c.cage_radius_m - 0.5 * c.rod_diameter_m - 0.05e-3));
                    }
                    GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                        upper = upper.min(antipad_diameter_m - 0.08e-3);
                    }
                    GroundReturn2d::None => {}
                }
                let lo = (cur * 0.3).clamp(0.08e-3, (upper * 0.5).max(0.08e-3));
                (lo, upper.max(lo + 0.05e-3))
            }
            ViaTopSearchParam::CageRadius => {
                let lo = match self.ground_return {
                    GroundReturn2d::StitchingCage(c) => {
                        let rr = 0.5 * c.rod_diameter_m;
                        let by_barrel = rb + rr + 0.08e-3;
                        let by_neigh = if c.count > 1 && !self.is_differential() {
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
            ViaTopSearchParam::RodDiameter => {
                let upper = match self.ground_return {
                    GroundReturn2d::StitchingCage(c) => {
                        let by_barrel = 2.0 * (c.cage_radius_m - rb - 0.06e-3);
                        let by_neigh = if c.count > 1 && !self.is_differential() {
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
            ViaTopSearchParam::AntipadDiameter => {
                let lo = (self.barrel_diameter_m + 0.10e-3).max(0.30e-3);
                let hi = (cur * 3.0).clamp(lo + 0.5e-3, 6.0e-3);
                (lo, hi)
            }
            ViaTopSearchParam::DielectricEr => (1.5, 12.0),
        }
    }

    fn param_trend(&self, param: ViaTopSearchParam, target: LineTarget) -> Monotonicity {
        if !target.is_impedance() {
            return Monotonicity::AutoDetect;
        }
        match param {
            ViaTopSearchParam::ViaPitch
            | ViaTopSearchParam::CageRadius
            | ViaTopSearchParam::AntipadDiameter => Monotonicity::Increasing,
            ViaTopSearchParam::BarrelDiameter
            | ViaTopSearchParam::RodDiameter
            | ViaTopSearchParam::DielectricEr => Monotonicity::Decreasing,
        }
    }

    fn measure(
        target: LineTarget,
        results: &TemResults2d,
        _freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        target.read(&results.modes())
    }

    fn estimate(&self, _param: ViaTopSearchParam, target: LineTarget) -> Option<f64> {
        match (self.analytics()?.ok()?, target) {
            (ViaTopAnalytics2d::SingleEnded { z0_ohms, .. }, LineTarget::Z0) => Some(z0_ohms),
            (ViaTopAnalytics2d::SingleEnded { eps_eff, .. }, LineTarget::EpsEff) => Some(eps_eff),
            (ViaTopAnalytics2d::Differential(pair), _) => match target {
                LineTarget::ZDiff => Some(pair.z_diff_ohms),
                LineTarget::ZComm => pair.z_common_ohms,
                LineTarget::Z0Odd => Some(pair.z0_odd_ohms),
                LineTarget::Z0Even => pair.z0_even_ohms,
                LineTarget::CouplingK => pair.coupling_k,
                LineTarget::Z0 | LineTarget::EpsEff => None,
            },
            _ => None,
        }
    }
}
