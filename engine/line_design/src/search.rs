//! What a search can change on a line, the same for both solvers. Each of them has a type of its own for
//! [`SearchDesign`](rf_math::SearchDesign), as they give different results.

use rf_math::{LineParam, LinePlanes, LineTarget, Monotonicity};

use crate::{LineConfig, LineTopology};

impl LineConfig {
    /// The value of `param`, or `None` if the line doesn't have it.
    pub fn param_value(&self, param: LineParam) -> Option<f64> {
        match (param, &self.topology) {
            (LineParam::TraceWidth, _) => Some(self.trace_bottom_width_m()),
            (LineParam::PairGap, LineTopology::DifferentialPair { gap_m, .. }) => Some(*gap_m),
            (LineParam::PairGap, LineTopology::SingleEnded { .. }) => None,
            (LineParam::GuardGap, _) => self.coplanar_guard.map(|g| g.gap_m),
            // A search works with ratios, so it can't start at zero
            (LineParam::BroadsideOffset, _) => self.broadside.map(|b| b.offset_m.max(0.01e-3)),
            (LineParam::LayerThickness(i), _) => self.stackup.layer_thickness_m(i),
            (LineParam::LayerEpsilonR(i), _) => self.stackup.layer_epsilon_r(i),
        }
    }

    /// Does nothing if the line doesn't have `param`.
    pub fn set_param(&mut self, param: LineParam, value: f64) {
        match (param, &mut self.topology) {
            (
                LineParam::TraceWidth,
                LineTopology::SingleEnded { width_m } | LineTopology::DifferentialPair { width_m, .. },
            ) => *width_m = value,
            (LineParam::PairGap, LineTopology::DifferentialPair { gap_m, .. }) => *gap_m = value,
            (LineParam::PairGap, LineTopology::SingleEnded { .. }) => {}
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

    /// The range to search `param` in.
    pub fn param_bounds(&self, param: LineParam) -> (f64, f64) {
        param.bounds(self.param_value(param).unwrap_or(1.0e-3))
    }

    /// Whether `target` rises or falls with `param`.
    pub fn param_trend(&self, param: LineParam, target: LineTarget) -> Monotonicity {
        // With copper on two layers, what is below one trace can be above another
        if self.broadside.is_some() && matches!(param, LineParam::LayerThickness(_) | LineParam::PairGap) {
            return Monotonicity::AutoDetect;
        }
        let planes = LinePlanes {
            signal: self.signal_layer_index,
            above: self.plane_above_index(),
            below: self.plane_below_index(),
        };
        param.trend(target, planes)
    }

    /// `target` according to the textbook formula, if one covers the line.
    pub fn formula_value(&self, target: LineTarget) -> Option<f64> {
        target.read(&self.analytics()?.ok()?.modes())
    }
}
