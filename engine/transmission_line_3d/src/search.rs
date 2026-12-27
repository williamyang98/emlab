//! What a search can vary and read on a line. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from the textbook formula when one applies.

use rf_math::{FrequencyEval, LineParam, LineTarget, Monotonicity, SearchDesign};

use crate::{Line3d, LineResultKind, TransmissionLineResults};

impl SearchDesign for Line3d {
    type Param = LineParam;
    type Target = LineTarget;
    type Results = TransmissionLineResults;

    const MIN_LENGTH_STEP_M: f64 = 5e-6;
    const MAX_RUNS: usize = 8;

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

    /// Without a `freq`, takes the median over the pulse's band.
    fn measure(
        target: LineTarget,
        results: &TransmissionLineResults,
        freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        let Some(freq) = freq else {
            return target.read(&results.modes());
        };
        match (&results.kind, target) {
            (LineResultKind::SingleEnded(line), LineTarget::Z0) => freq.eval_curve(&line.z0_curve),
            (LineResultKind::SingleEnded(line), LineTarget::EpsEff) => {
                freq.eval_curve(&line.eps_eff_curve)
            }
            (LineResultKind::SingleEnded(_), _) => None,
            (LineResultKind::Coupled(pair), _) => match target {
                LineTarget::ZDiff => freq.eval_curve(&pair.z_diff_curve),
                LineTarget::ZComm => freq.eval_curve(&pair.z_comm_curve),
                LineTarget::Z0Even => freq.eval_curve(&pair.z0e_curve),
                LineTarget::Z0Odd => freq.eval_curve(&pair.z0o_curve),
                LineTarget::CouplingK => {
                    let even = freq.eval_curve(&pair.z0e_curve)?;
                    let odd = freq.eval_curve(&pair.z0o_curve)?;
                    Some((even - odd) / (even + odd))
                }
                LineTarget::EpsEff if pair.eps_eff_o_curve.is_empty() => {
                    freq.eval_curve(&pair.eps_eff_e_curve)
                }
                LineTarget::EpsEff => freq.eval_curve(&pair.eps_eff_o_curve),
                LineTarget::Z0 => None,
            },
        }
    }

    fn estimate(&self, _param: LineParam, target: LineTarget) -> Option<f64> {
        self.0.formula_value(target)
    }
}

#[cfg(test)]
mod tests {
    use rf_math::{SearchEstimate, SearchSpec};

    use super::*;
    use crate::LineConfig;

    #[test]
    fn the_formula_reaches_50_ohm() {
        let config = Line3d(LineConfig::microstrip_50ohm_fr4());
        let spec = SearchSpec::new(&config, LineParam::TraceWidth, LineTarget::Z0, 50.0, 0.1);
        let estimate = SearchEstimate::solve(&config, &spec).unwrap();
        assert!((estimate.target_value - 50.0).abs() < 0.05);
        assert!(estimate.slope.unwrap() < 0.0);
    }
}
