//! What a search can vary and read on this via. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching.

use pcb_stackup::{DielectricKind, StackupLayerKind};
use rf_math::{FrequencyEval, Monotonicity, SearchDesign};

use crate::{SingleEndedVia2dConfig, SingleEndedVia2dResults};

/// Target electrical metric to goal-seek for the single-ended via.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchTarget {
    Z0,
    CapacitanceFf,
    InductancePh,
    EpsEff,
}

/// Design parameter on [`SingleEndedVia2dConfig`] that can be varied during parametric search.
/// All `usize` indices refer to indices in `config.stackup.layers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchParam {
    AntipadDiameter(usize),
    PadDiameter(usize),
    BarrelDiameter,
    LayerThickness(usize),
    LayerEpsilonR(usize),
    BarrelFillEr,
}

impl SearchDesign for SingleEndedVia2dConfig {
    type Param = ViaSearchParam;
    type Target = ViaSearchTarget;
    type Results = SingleEndedVia2dResults;

    const MIN_LENGTH_STEP_M: f64 = 2e-6;
    const MAX_RUNS: usize = 10;

    fn param_value(&self, param: ViaSearchParam) -> Option<f64> {
        match param {
            ViaSearchParam::AntipadDiameter(i) => {
                if self.stackup.layers.get(i)?.is_plane() {
                    self.copper_spec(i).map(|s| s.antipad_diameter_m)
                } else {
                    None
                }
            }
            ViaSearchParam::PadDiameter(i) => self.copper_spec(i).and_then(|s| s.pad_diameter_m),
            ViaSearchParam::BarrelDiameter => Some(self.barrel_diameter_m),
            ViaSearchParam::LayerThickness(i) => self.stackup.layer_thickness_m(i),
            ViaSearchParam::LayerEpsilonR(i) => self.stackup.layer_epsilon_r(i),
            ViaSearchParam::BarrelFillEr => Some(self.barrel_fill_er),
        }
    }

    fn set_param(&mut self, param: ViaSearchParam, value: f64) {
        match param {
            ViaSearchParam::AntipadDiameter(i) => {
                if let Some(spec) = self.copper_spec_mut(i) {
                    spec.antipad_diameter_m = value;
                }
            }
            ViaSearchParam::PadDiameter(i) => {
                if let Some(spec) = self.copper_spec_mut(i) {
                    spec.pad_diameter_m = Some(value);
                }
            }
            ViaSearchParam::BarrelDiameter => self.barrel_diameter_m = value,
            ViaSearchParam::LayerThickness(i) => self.stackup.set_layer_thickness_m(i, value),
            ViaSearchParam::LayerEpsilonR(i) => self.stackup.set_layer_epsilon_r(i, value),
            ViaSearchParam::BarrelFillEr => self.barrel_fill_er = value,
        }
    }

    fn is_length(param: ViaSearchParam) -> bool {
        !matches!(
            param,
            ViaSearchParam::LayerEpsilonR(_) | ViaSearchParam::BarrelFillEr
        )
    }

    fn param_bounds(&self, param: ViaSearchParam) -> (f64, f64) {
        let cur = self.param_value(param).unwrap_or(0.25e-3);
        let max_d = (2.0 * self.board_radius_m * 0.9).max(cur * 1.2);
        match param {
            ViaSearchParam::AntipadDiameter(i) => {
                let min_inner = self
                    .copper_spec(i)
                    .and_then(|s| s.pad_diameter_m)
                    .unwrap_or(self.barrel_diameter_m);
                let lo = (min_inner + 0.03e-3).max(cur * 0.5);
                let hi = (cur * 3.0).min(max_d).max(lo + 0.05e-3);
                (lo, hi)
            }
            ViaSearchParam::PadDiameter(i) => {
                let min_d = self.barrel_diameter_m;
                let max_clear = if self.stackup.layers.get(i).is_some_and(|l| l.is_plane()) {
                    self.copper_spec(i)
                        .map_or(max_d, |s| s.antipad_diameter_m - 0.03e-3)
                } else {
                    max_d
                };
                let lo = min_d.max(cur * 0.5);
                let hi = (cur * 2.5).min(max_clear).max(lo + 0.02e-3);
                (lo, hi)
            }
            ViaSearchParam::BarrelDiameter => {
                let mut upper = max_d;
                for (ord, &layer_idx) in self.copper_layer_indices().iter().enumerate() {
                    if let Some(spec) = self.copper_specs.get(ord) {
                        if let Some(dp) = spec.pad_diameter_m {
                            upper = upper.min(dp);
                        }
                        if self.stackup.layers[layer_idx].is_plane() {
                            upper = upper.min(spec.antipad_diameter_m - 0.03e-3);
                        }
                    }
                }
                let lo = (cur * 0.4).max(0.05e-3);
                let hi = upper.min(cur * 2.5).max(lo + 0.02e-3);
                (lo, hi)
            }
            ViaSearchParam::LayerThickness(i) => {
                let is_mask = matches!(
                    self.stackup.layers.get(i).map(|l| &l.kind),
                    Some(StackupLayerKind::Dielectric {
                        kind: DielectricKind::SolderMask,
                        ..
                    })
                );
                if is_mask {
                    (0.005e-3, 0.15e-3)
                } else {
                    ((cur * 0.3).max(0.02e-3), (cur * 3.0).min(3.0e-3))
                }
            }
            ViaSearchParam::LayerEpsilonR(_) | ViaSearchParam::BarrelFillEr => (1.5, 12.0),
        }
    }

    fn param_trend(&self, param: ViaSearchParam, target: ViaSearchTarget) -> Monotonicity {
        use Monotonicity::{AutoDetect, Decreasing, Increasing};
        use ViaSearchParam as P;
        use ViaSearchTarget::{CapacitanceFf, EpsEff, InductancePh, Z0};
        match (param, target) {
            (P::AntipadDiameter(_), Z0) => Increasing,
            (P::AntipadDiameter(_), CapacitanceFf) => Decreasing,

            (P::PadDiameter(_), Z0) => Decreasing,
            (P::PadDiameter(_), CapacitanceFf) => Increasing,

            (P::BarrelDiameter, Z0 | InductancePh) => Decreasing,
            (P::BarrelDiameter, CapacitanceFf) => Increasing,

            (P::LayerEpsilonR(_) | P::BarrelFillEr, Z0) => Decreasing,
            (P::LayerEpsilonR(_) | P::BarrelFillEr, CapacitanceFf | EpsEff) => Increasing,

            (P::LayerThickness(_), InductancePh) => Increasing,

            _ => AutoDetect,
        }
    }

    fn measure(
        target: ViaSearchTarget,
        results: &SingleEndedVia2dResults,
        _freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        Some(match target {
            ViaSearchTarget::Z0 => results.z0_ohms,
            ViaSearchTarget::CapacitanceFf => results.capacitance_f * 1e15,
            ViaSearchTarget::InductancePh => results.inductance_h * 1e12,
            ViaSearchTarget::EpsEff => results.eps_eff,
        })
    }
}

#[cfg(test)]
mod tests {
    use rf_math::{ParamSearch, SearchSpec, SearchStatus};

    use super::*;
    use crate::run_sync;

    #[test]
    fn the_antipad_tunes_the_impedance() {
        let mut config = SingleEndedVia2dConfig::standard_3layer_fr4();
        config.resolution_m = 0.025e-3;
        // Layer 3 is the inner ground plane.
        let param = ViaSearchParam::AntipadDiameter(3);
        let spec = SearchSpec {
            bounds: (0.28e-3, 1.20e-3),
            ..SearchSpec::new(&config, param, ViaSearchTarget::Z0, 50.0, 0.5)
        };
        let mut search = ParamSearch::new(&config, spec).unwrap();
        while let Some(config) = search.next_config() {
            let results = run_sync(&config).unwrap();
            search.record(config, results).unwrap();
        }
        assert!(
            matches!(search.status(), SearchStatus::Converged { .. }),
            "{:?}",
            search.status()
        );
        assert!(search.best().unwrap().target_error.abs() <= 0.5);
    }
}
