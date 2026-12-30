//! What a search can change on a line, the same for both solvers. Each of them has a type of its own for
//! [`SearchDesign`](rf_math::SearchDesign), as they give different results.

use rf_math::{LineParam, LinePlanes, LineTarget, Monotonicity};

use crate::{LineConfig, LineTopology, PlaneHatch};

impl LineConfig {
    /// Everything that a search can change on the line.
    pub fn params(&self) -> Vec<LineParam> {
        let layers = self.stackup.layers.iter().enumerate().filter(|(_, layer)| layer.is_dielectric());
        let sizes = [LineParam::TraceWidth, LineParam::PairGap, LineParam::BroadsideOffset, LineParam::GuardGap];
        sizes
            .into_iter()
            .chain([LineParam::HatchBar, LineParam::HatchGap])
            .chain(layers.flat_map(|(i, _)| [LineParam::LayerThickness(i), LineParam::LayerEpsilonR(i)]))
            .filter(|&param| self.param_value(param).is_some())
            .collect()
    }

    /// Everything that a solver can give for the line. The first is the impedance that it is designed for.
    pub fn targets(&self) -> Vec<LineTarget> {
        let mut targets = LineTarget::available(self.is_coupled());
        if !self.has_ground() {
            targets.retain(|target| matches!(target, LineTarget::ZDiff | LineTarget::Z0Odd | LineTarget::EpsEff));
        }
        targets
    }

    /// The letters of `param` in the drawing and beside its field, such as `W`.
    pub fn param_symbol(&self, param: LineParam) -> String {
        match param {
            LineParam::TraceWidth => "W".to_owned(),
            LineParam::PairGap => "S".to_owned(),
            LineParam::GuardGap => "CS".to_owned(),
            LineParam::BroadsideOffset => "BS".to_owned(),
            LineParam::HatchBar => "HB".to_owned(),
            LineParam::HatchGap => "HG".to_owned(),
            LineParam::LayerThickness(i) => {
                let is_copper = self.stackup.layers.get(i).is_some_and(|layer| !layer.is_dielectric());
                format!("{}{i}", if is_copper { 'T' } else { 'H' })
            }
            LineParam::LayerEpsilonR(i) => format!("ER{i}"),
        }
    }

    /// `param` in words, with its [symbol](Self::param_symbol).
    pub fn param_name(&self, param: LineParam) -> String {
        let layer = |i: usize| self.stackup.layers.get(i).map_or("layer", |layer| layer.name.as_str());
        let name = match param {
            LineParam::TraceWidth => "Trace width".to_owned(),
            LineParam::PairGap => "Pair gap".to_owned(),
            LineParam::GuardGap => "Guard gap".to_owned(),
            LineParam::BroadsideOffset => "Broadside spacing".to_owned(),
            LineParam::HatchBar => "Hatch bar".to_owned(),
            LineParam::HatchGap => "Hatch gap".to_owned(),
            LineParam::LayerThickness(i) => format!("Height of {}", layer(i)),
            LineParam::LayerEpsilonR(i) => format!("εr of {}", layer(i)),
        };
        format!("{name} {}", self.param_symbol(param))
    }

    /// The value of `param`, or `None` if the line doesn't have it.
    pub fn param_value(&self, param: LineParam) -> Option<f64> {
        match (param, &self.topology) {
            (LineParam::TraceWidth, _) => Some(self.trace_bottom_width_m()),
            (LineParam::PairGap, LineTopology::DifferentialPair { gap_m, .. }) => Some(*gap_m),
            (LineParam::PairGap, LineTopology::SingleEnded { .. }) => None,
            (LineParam::GuardGap, _) => self.coplanar_guard.map(|g| g.gap_m),
            // A search works with ratios, so it can't start at zero
            (LineParam::BroadsideOffset, _) => self.broadside.map(|b| b.offset_m.max(0.01e-3)),
            (LineParam::HatchBar, _) => self.hatch().map(|hatch| hatch.bar_m),
            (LineParam::HatchGap, _) => self.hatch().map(|hatch| hatch.gap_m),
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
            (LineParam::HatchBar, _) => {
                if let Some(hatch) = self.hatch() {
                    self.set_hatch_pattern(PlaneHatch { bar_m: value, ..hatch });
                }
            }
            (LineParam::HatchGap, _) => {
                if let Some(hatch) = self.hatch() {
                    self.set_hatch_pattern(PlaneHatch { gap_m: value, ..hatch });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_has_its_own_sizes_and_targets() {
        for line in LineConfig::presets() {
            let params = line.params();
            assert_eq!(params[0], LineParam::TraceWidth);
            assert_eq!(params.contains(&LineParam::PairGap), line.has_pair_per_layer(), "{}", line.label);
            assert_eq!(params.contains(&LineParam::BroadsideOffset), line.broadside.is_some(), "{}", line.label);
            assert_eq!(params.contains(&LineParam::GuardGap), line.coplanar_guard.is_some(), "{}", line.label);
            assert!(params.iter().any(|param| matches!(param, LineParam::LayerThickness(_))), "{}", line.label);
            assert_eq!(params.contains(&LineParam::HatchGap), line.is_hatched(), "{}", line.label);
            let main = if line.is_coupled() { LineTarget::ZDiff } else { LineTarget::Z0 };
            assert_eq!(line.targets()[0], main, "{}", line.label);
        }
        assert_eq!(LineConfig::default().param_name(LineParam::TraceWidth), "Trace width W");
        assert_eq!(LineConfig::default().param_symbol(LineParam::LayerThickness(0)), "T0", "copper");
    }
}
