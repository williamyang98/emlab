//! Parametric search bindings for [`Via25dConfig`], delegating parameter metadata and bounds to
//! [`via_design::ViaConfig`].

use rf_math::{FrequencyEval, Monotonicity, SearchDesign};
use via_design::{ViaConfig, ViaSearchParam, ViaSearchTarget};

use crate::{Via25dConfig, Via25dResults};

impl SearchDesign for Via25dConfig {
    type Param = ViaSearchParam;
    type Target = ViaSearchTarget;
    type Results = Via25dResults;

    const MIN_LENGTH_STEP_M: f64 = <ViaConfig as SearchDesign>::MIN_LENGTH_STEP_M;
    const MAX_RUNS: usize = 12;

    fn param_value(&self, param: ViaSearchParam) -> Option<f64> {
        self.via.param_value(param)
    }

    fn set_param(&mut self, param: ViaSearchParam, value: f64) {
        self.via.set_param(param, value);
    }

    fn is_length(param: ViaSearchParam) -> bool {
        <ViaConfig as SearchDesign>::is_length(param)
    }

    fn min_length_step_m(param: ViaSearchParam) -> f64 {
        <ViaConfig as SearchDesign>::min_length_step_m(param)
    }

    fn param_bounds(&self, param: ViaSearchParam) -> (f64, f64) {
        self.via.param_bounds(param)
    }

    fn param_trend(&self, param: ViaSearchParam, target: ViaSearchTarget) -> Monotonicity {
        self.via.param_trend(param, target)
    }

    fn measure(
        target: ViaSearchTarget,
        results: &Via25dResults,
        freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        match target {
            ViaSearchTarget::CoaxViaZ0 => {
                if let Some(core) = &results.via_impedance {
                    freq.and_then(|f| f.eval_curve(&core.curve_ghz_ohms))
                        .or(core.median_z0_ohms)
                } else {
                    Some(results.network.core_z_ohms)
                }
            }
            ViaSearchTarget::TdrCoaxZ => results.tdr.via_core_ohms,
            ViaSearchTarget::TdrMinZ => results.tdr.z_min_ohms,
            ViaSearchTarget::TdrMaxZ => results.tdr.z_max_ohms,
        }
    }

    fn estimate(&self, param: ViaSearchParam, target: ViaSearchTarget) -> Option<f64> {
        self.via.estimate(param, target)
    }
}

#[cfg(feature = "ui")]
mod search_page {
    use search_ui::{FreqChoice, SearchLabels, SearchPage};
    use via_design::{ViaSearchParam, ViaSearchTarget};

    use crate::{Via25dConfig, Via25dResults};

    impl SearchPage for Via25dConfig {
        const LABELS: SearchLabels = SearchLabels {
            id: "via_25d",
            solver: "2.5D",
            formula: "Approx. (2D BEM)",
            inspect_hint: "Switch to the Measurements tab to inspect this point's TDR, Z0(f), and S-parameters.",
        };

        fn params(&self) -> Vec<ViaSearchParam> {
            self.via.params()
        }

        fn targets(&self) -> Vec<ViaSearchTarget> {
            self.via.targets()
        }

        fn first_param(&self) -> ViaSearchParam {
            self.via.first_param()
        }

        fn param_label(&self, param: ViaSearchParam) -> String {
            self.via.param_label(param)
        }

        fn target_label(&self, target: ViaSearchTarget) -> &'static str {
            self.via.target_label(target)
        }

        fn default_target(&self, _target: ViaSearchTarget) -> f64 {
            self.via.port_ohms
        }

        fn default_tolerance(_target: ViaSearchTarget) -> f64 {
            0.5
        }

        fn freq_choice(&self) -> Option<FreqChoice> {
            self.via.freq_choice()
        }

        fn grid_label(results: &Via25dResults) -> String {
            let side = results.slices.first().map(|s| {
                let g = s.discrete.grid();
                format!("{}×{}", g.nx(), g.ny())
            });
            side.unwrap_or_else(|| "2.5D".to_owned())
        }
    }
}
