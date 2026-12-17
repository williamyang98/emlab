//! What a search can vary and read on this line. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from the textbook formula when one applies.

use electrostatic_2d::TemResults2d;
use rf_math::{FrequencyEval, LineParam, LinePlanes, LineTarget, Monotonicity, SearchDesign};

use crate::{SignalTopology2d, TransmissionLine2dConfig};

impl SearchDesign for TransmissionLine2dConfig {
    type Param = LineParam;
    type Target = LineTarget;
    type Results = TemResults2d;

    const MIN_LENGTH_STEP_M: f64 = 2e-6;
    const MAX_RUNS: usize = 10;

    fn param_value(&self, param: LineParam) -> Option<f64> {
        match (param, &self.topology) {
            (
                LineParam::TraceWidth,
                SignalTopology2d::SingleEnded { width_m }
                | SignalTopology2d::DifferentialPair { width_m, .. },
            ) => Some(*width_m),
            (LineParam::PairGap, SignalTopology2d::DifferentialPair { gap_m, .. }) => Some(*gap_m),
            (LineParam::PairGap, SignalTopology2d::SingleEnded { .. }) => None,
            (LineParam::GuardGap, _) => self.coplanar_guard.map(|g| g.gap_m),
            // A search works with ratios, so it can't start at zero
            (LineParam::BroadsideOffset, _) => self.broadside.map(|b| b.offset_m.max(0.01e-3)),
            (LineParam::LayerThickness(i), _) => self.stackup.layer_thickness_m(i),
            (LineParam::LayerEpsilonR(i), _) => self.stackup.layer_epsilon_r(i),
        }
    }

    fn set_param(&mut self, param: LineParam, value: f64) {
        match (param, &mut self.topology) {
            (
                LineParam::TraceWidth,
                SignalTopology2d::SingleEnded { width_m }
                | SignalTopology2d::DifferentialPair { width_m, .. },
            ) => *width_m = value,
            (LineParam::PairGap, SignalTopology2d::DifferentialPair { gap_m, .. }) => {
                *gap_m = value
            }
            (LineParam::PairGap, SignalTopology2d::SingleEnded { .. }) => {}
            (LineParam::GuardGap, _) => {
                if let Some(guard) = &mut self.coplanar_guard {
                    guard.gap_m = value;
                }
            }
            (LineParam::BroadsideOffset, _) => {
                if let Some(broadside) = &mut self.broadside {
                    broadside.offset_m = value;
                }
            }
            (LineParam::LayerThickness(i), _) => self.stackup.set_layer_thickness_m(i, value),
            (LineParam::LayerEpsilonR(i), _) => self.stackup.set_layer_epsilon_r(i, value),
        }
    }

    fn is_length(param: LineParam) -> bool {
        param.is_length()
    }

    fn param_bounds(&self, param: LineParam) -> (f64, f64) {
        param.bounds(self.param_value(param).unwrap_or(1.0e-3))
    }

    fn param_trend(&self, param: LineParam, target: LineTarget) -> Monotonicity {
        // With copper on two layers, what is below one trace can be above another
        if self.broadside.is_some()
            && matches!(param, LineParam::LayerThickness(_) | LineParam::PairGap)
        {
            return Monotonicity::AutoDetect;
        }
        let planes = LinePlanes {
            signal: self.signal_layer_index,
            above: self.plane_above_index(),
            below: self.plane_below_index(),
        };
        param.trend(target, planes)
    }

    fn measure(
        target: LineTarget,
        results: &TemResults2d,
        _freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        target.read(&results.modes())
    }

    fn estimate(&self, _param: LineParam, target: LineTarget) -> Option<f64> {
        target.read(&self.analytics()?.ok()?.modes())
    }
}

#[cfg(test)]
mod tests {
    use rf_math::{ParamSearch, SearchEstimate, SearchSpec, SearchStatus};

    use super::*;
    use crate::{CoplanarGuard2d, run_sync};

    #[test]
    fn the_formula_reaches_50_ohm() {
        let config = TransmissionLine2dConfig::default();
        let spec = SearchSpec::new(&config, LineParam::TraceWidth, LineTarget::Z0, 50.0, 0.1);
        let estimate = SearchEstimate::solve(&config, &spec).unwrap();
        assert!((estimate.target_value - 50.0).abs() < 0.05);
        assert!(estimate.slope.unwrap() < 0.0);
    }

    /// The search starts from traces right below each other, at 100 ohm.
    #[test]
    fn the_offset_of_broadside_traces_can_be_searched() {
        let setups = TransmissionLine2dConfig::presets();
        for config in setups.iter().filter(|c| c.broadside.is_some() && !c.has_pair_per_layer()) {
            let spec =
                SearchSpec::new(config, LineParam::BroadsideOffset, LineTarget::ZDiff, 110.0, 0.5);
            let mut search = ParamSearch::new(config, spec).unwrap();
            while let Some(config) = search.next_config() {
                let results = run_sync(&config).unwrap();
                search.record(config, results).unwrap();
            }
            let status = search.status();
            assert!(
                matches!(status, SearchStatus::Converged { .. }),
                "{}: {status:?}",
                config.label
            );
        }
    }

    #[test]
    fn the_solver_reaches_50_ohm_with_and_without_a_formula() {
        for mut config in [
            TransmissionLine2dConfig::default(),
            TransmissionLine2dConfig {
                coplanar_guard: Some(CoplanarGuard2d { gap_m: 0.25e-3, guard_width_m: None }),
                ..Default::default()
            },
        ] {
            config.resolution_m = 0.06e-3;
            let has_formula = config.analytics().is_some();
            let spec = SearchSpec::new(&config, LineParam::TraceWidth, LineTarget::Z0, 50.0, 0.5);
            let mut search = ParamSearch::new(&config, spec).unwrap();
            assert_eq!(search.estimate().is_some(), has_formula);
            while let Some(config) = search.next_config() {
                let results = run_sync(&config).unwrap();
                search.record(config, results).unwrap();
            }
            let status = search.status();
            assert!(
                matches!(status, SearchStatus::Converged { .. }),
                "{}: {status:?}",
                config.label
            );
            assert!(search.best().unwrap().target_error.abs() <= 0.5);
        }
    }
}
