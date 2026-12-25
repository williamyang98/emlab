//! What a search can vary and read on this line. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from the textbook formula when one applies.
//!
//! The solver's frequency range and margins depend on the board's permittivity and heights but don't
//! follow them by themselves. When searching over one of these, call
//! [`TransmissionLineConfig::sync_solver_from_resolution`] on each config before running it, and
//! give the adjusted config to [`ParamSearch::record`](rf_math::ParamSearch::record).

use rf_math::{FrequencyEval, LineParam, LinePlanes, LineTarget, Monotonicity, SearchDesign};

use crate::{LineResultKind, SignalTopology, TransmissionLineConfig, TransmissionLineResults};

impl SearchDesign for TransmissionLineConfig {
    type Param = LineParam;
    type Target = LineTarget;
    type Results = TransmissionLineResults;

    const MIN_LENGTH_STEP_M: f64 = 5e-6;
    const MAX_RUNS: usize = 8;

    fn param_value(&self, param: LineParam) -> Option<f64> {
        match (param, &self.topology) {
            (
                LineParam::TraceWidth,
                SignalTopology::SingleEnded { width_m }
                | SignalTopology::DifferentialPair { width_m, .. },
            ) => Some(*width_m),
            (LineParam::PairGap, SignalTopology::DifferentialPair { gap_m, .. }) => Some(*gap_m),
            (LineParam::PairGap, SignalTopology::SingleEnded { .. }) => None,
            (LineParam::GuardGap, _) => self.coplanar_guard.map(|g| g.gap_m),
            (LineParam::LayerThickness(i), _) => self.stackup.layer_thickness_m(i),
            (LineParam::LayerEpsilonR(i), _) => self.stackup.layer_epsilon_r(i),
            // Only the 2D line has broadside traces
            (LineParam::BroadsideOffset, _) => None,
        }
    }

    fn set_param(&mut self, param: LineParam, value: f64) {
        match (param, &mut self.topology) {
            (
                LineParam::TraceWidth,
                SignalTopology::SingleEnded { width_m }
                | SignalTopology::DifferentialPair { width_m, .. },
            ) => *width_m = value,
            (LineParam::PairGap, SignalTopology::DifferentialPair { gap_m, .. }) => *gap_m = value,
            (LineParam::PairGap, SignalTopology::SingleEnded { .. }) => {}
            (LineParam::GuardGap, _) => {
                if let Some(guard) = &mut self.coplanar_guard {
                    guard.gap_m = value;
                }
            }
            (LineParam::LayerThickness(i), _) => self.stackup.set_layer_thickness_m(i, value),
            (LineParam::LayerEpsilonR(i), _) => self.stackup.set_layer_epsilon_r(i, value),
            (LineParam::BroadsideOffset, _) => {}
        }
    }

    fn is_length(param: LineParam) -> bool {
        param.is_length()
    }

    fn param_bounds(&self, param: LineParam) -> (f64, f64) {
        param.bounds(self.param_value(param).unwrap_or(1.0e-3))
    }

    fn param_trend(&self, param: LineParam, target: LineTarget) -> Monotonicity {
        let planes = LinePlanes {
            signal: self.signal_layer_index,
            above: self.plane_above_index(),
            below: self.plane_below_index(),
        };
        param.trend(target, planes)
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
        target.read(&self.analytics()?.ok()?.modes())
    }
}

#[cfg(test)]
mod tests {
    use rf_math::{SearchEstimate, SearchSpec};

    use super::*;

    #[test]
    fn the_formula_reaches_50_ohm() {
        let config = TransmissionLineConfig::microstrip_50ohm_fr4();
        let spec = SearchSpec::new(&config, LineParam::TraceWidth, LineTarget::Z0, 50.0, 0.1);
        let estimate = SearchEstimate::solve(&config, &spec).unwrap();
        assert!((estimate.target_value - 50.0).abs() < 0.05);
        assert!(estimate.slope.unwrap() < 0.0);
    }
}
