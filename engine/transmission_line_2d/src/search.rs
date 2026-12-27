//! What a search can vary and read on a line. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from the textbook formula when one applies.

use electrostatic_2d::TemResults2d;
use rf_math::{FrequencyEval, LineParam, LineTarget, Monotonicity, SearchDesign};

use crate::Line2d;

impl SearchDesign for Line2d {
    type Param = LineParam;
    type Target = LineTarget;
    type Results = TemResults2d;

    const MIN_LENGTH_STEP_M: f64 = 2e-6;
    const MAX_RUNS: usize = 10;

    fn param_value(&self, param: LineParam) -> Option<f64> {
        self.0.param_value(param)
    }

    fn set_param(&mut self, param: LineParam, value: f64) {
        self.0.set_param(param, value);
    }

    fn is_length(param: LineParam) -> bool {
        param.is_length()
    }

    fn param_bounds(&self, param: LineParam) -> (f64, f64) {
        self.0.param_bounds(param)
    }

    fn param_trend(&self, param: LineParam, target: LineTarget) -> Monotonicity {
        self.0.param_trend(param, target)
    }

    fn measure(
        target: LineTarget,
        results: &TemResults2d,
        _freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        target.read(&results.modes())
    }

    fn estimate(&self, _param: LineParam, target: LineTarget) -> Option<f64> {
        self.0.formula_value(target)
    }
}

#[cfg(test)]
mod tests {
    use rf_math::{ParamSearch, SearchEstimate, SearchSpec, SearchStatus};

    use super::*;
    use crate::{CoplanarGuard, LineConfig};

    #[test]
    fn the_formula_reaches_50_ohm() {
        let config = Line2d::default();
        let spec = SearchSpec::new(&config, LineParam::TraceWidth, LineTarget::Z0, 50.0, 0.1);
        let estimate = SearchEstimate::solve(&config, &spec).unwrap();
        assert!((estimate.target_value - 50.0).abs() < 0.05);
        assert!(estimate.slope.unwrap() < 0.0);
    }

    /// The search starts from traces right below each other, at 100 ohm.
    #[test]
    fn the_offset_of_broadside_traces_can_be_searched() {
        let setups = LineConfig::presets().into_iter().map(Line2d);
        for config in setups.filter(|c| c.broadside.is_some() && !c.has_pair_per_layer()) {
            let spec =
                SearchSpec::new(&config, LineParam::BroadsideOffset, LineTarget::ZDiff, 110.0, 0.5);
            let mut search = ParamSearch::new(&config, spec).unwrap();
            while let Some(config) = search.next_config() {
                let results = config.solve().unwrap();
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
            Line2d::default(),
            Line2d(LineConfig {
                coplanar_guard: Some(CoplanarGuard { gap_m: 0.25e-3, guard_width_m: None, stitching: None }),
                ..Default::default()
            }),
        ] {
            config.settings_2d.resolution_m = 0.06e-3;
            let has_formula = config.analytics().is_some();
            let spec = SearchSpec::new(&config, LineParam::TraceWidth, LineTarget::Z0, 50.0, 0.5);
            let mut search = ParamSearch::new(&config, spec).unwrap();
            assert_eq!(search.estimate().is_some(), has_formula);
            while let Some(config) = search.next_config() {
                let results = config.solve().unwrap();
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
