//! What differs between two designs, in words, and which solver that matters to.
//!
//! @design(solver/transmission_line#what-each-solver-gives)

use pcb_stackup::{LengthUnit, StackupLayer, StackupLayerKind};
use rf_math::LineParam;

use crate::{HatchAngle, LineConfig, LineTopology, Settings2d};

impl LineConfig {
    /// Whether 2D solves the same field for both: it doesn't use the settings of a 3D run. Of stitching vias, it only has
    /// the ground that links them on a hatched plane. The loss of the copper is worked out from the field afterwards.
    pub fn is_same_in_2d(&self, other: &Self) -> bool {
        // Most often they are equal
        self == other || {
            let mut same = Self { label: other.label.clone(), settings_3d: other.settings_3d, ..self.clone() };
            same.copper_roughness_m = other.copper_roughness_m;
            if let (Some(guard), Some(others)) = (&mut same.coplanar_guard, other.coplanar_guard)
                && self.plane_strips_m() == other.plane_strips_m()
            {
                guard.stitching = others.stitching;
            }
            same == *other
        }
    }

    /// This line with only what 3D uses. What the materials are called doesn't matter.
    pub fn for_3d_only(&self) -> Self {
        let mut line = Self {
            label: String::new(),
            stackup: self.stackup.clone(),
            settings_2d: Settings2d::default(),
            ..self.clone()
        };
        for layer in &mut line.stackup.layers {
            if let StackupLayerKind::Dielectric { material, loss_tangent, .. } = &mut layer.kind {
                material.clear();
                // One that isn't known is no loss
                loss_tangent.get_or_insert(0.0);
            }
        }
        line
    }

    /// What was changed since `before` that matters in 3D, such as `W 0.30 → 0.34 mm`. Empty if nothing was.
    pub fn changes_in_3d_since(&self, before: &Self, unit: LengthUnit) -> Vec<String> {
        if self.for_3d_only() == before.for_3d_only() {
            return Vec::new();
        }
        if kinds_of_layers(self) != kinds_of_layers(before) {
            return vec!["another board".to_owned()];
        }
        let is_pair = |c: &Self| matches!(c.topology, LineTopology::DifferentialPair { .. });
        let is_other_line = is_pair(self) != is_pair(before)
            || self.broadside.is_some() != before.broadside.is_some()
            || self.signal_layer_index != before.signal_layer_index;
        if is_other_line {
            return vec!["another kind of line".to_owned()];
        }

        let mut changes = Vec::new();
        let mut number = |name: &str, from: f64, to: f64, format: &dyn Fn(f64) -> String| {
            if from != to {
                let (from, to) = (format(from), format(to));
                // The unit once, unless the numbers look the same without more digits
                let short = from.rsplit_once(' ').filter(|(_, u)| to.ends_with(u)).map_or(&*from, |(number, _)| number);
                changes.push(if from == to { format!("{name} slightly") } else { format!("{name} {short} → {to}") });
            }
        };
        let length = |m: f64| unit.format(m);
        let plain = |x: f64| format!("{x:.2}");
        let layers = 0..self.stackup.layers.len();
        let params = [LineParam::TraceWidth, LineParam::PairGap, LineParam::GuardGap]
            .into_iter()
            .chain(layers.flat_map(|i| [LineParam::LayerThickness(i), LineParam::LayerEpsilonR(i)]));
        for param in params {
            if let (Some(from), Some(to)) = (before.param_value(param), self.param_value(param)) {
                let format: &dyn Fn(f64) -> String = if param.is_length() { &length } else { &plain };
                number(&self.param_symbol(param), from, to, format);
            }
        }
        for (from, to) in before.stackup.layers.iter().zip(&self.stackup.layers) {
            let tan = |layer: &StackupLayer| f64::from(layer.loss_tangent().unwrap_or(0.0));
            number(&format!("loss tangent of {}", to.name), tan(from), tan(to), &|x| format!("{x:.4}"));
        }
        if let (Some(from), Some(to)) = (before.copper_roughness_m, self.copper_roughness_m) {
            number("Rz", from, to, &|m| LengthUnit::Um.format(m));
        }
        if let (Some(from), Some(to)) = (before.broadside, self.broadside) {
            number("BS", from.offset_m, to.offset_m, &length);
        }
        let guard_width = |c: &Self| c.coplanar_guard.and_then(|guard| guard.guard_width_m);
        if let (Some(from), Some(to)) = (guard_width(before), guard_width(self)) {
            number("CW", from, to, &length);
        }
        if self.trace_etch != before.trace_etch {
            let format = |deg: f64| format!("{deg:.1}°");
            number("etch angle", before.trace_etch_angle_deg(), self.trace_etch_angle_deg(), &format);
        }
        let hatches = [(before.hatch_below, self.hatch_below, "below"), (before.hatch_above, self.hatch_above, "above")];
        for (from, to, side) in hatches {
            if let (Some(from), Some(to)) = (from, to) {
                number(&format!("hatch bars {side}"), from.bar_m, to.bar_m, &length);
                number(&format!("hatch gaps {side}"), from.gap_m, to.gap_m, &length);
                number(&format!("hatch shift {side}"), from.shift_m, to.shift_m, &length);
            }
        }
        let [from, to] = [before.settings_3d, self.settings_3d];
        number("3D cells", from.resolution_m, to.resolution_m, &length);

        let guards = |c: &Self| c.coplanar_guard.map(|guard| guard.guard_width_m.is_some());
        let stitching = |c: &Self| c.coplanar_guard.and_then(|guard| guard.stitching);
        let others = [
            (guards(self) != guards(before), "guards"),
            (stitching(self) != stitching(before), "stitching vias"),
            (hatch_angles(self) != hatch_angles(before), "hatched planes"),
            (to.excitation != from.excitation, "excitation"),
            (self.copper_roughness_m.is_some() != before.copper_roughness_m.is_some(), "loss of the copper"),
        ];
        changes.extend(others.into_iter().filter(|(is_changed, _)| *is_changed).map(|(_, name)| name.to_owned()));
        if changes.is_empty() {
            changes.push("other settings of 3D".to_owned());
        }
        changes
    }
}

/// Which planes are hatched, and how the bars lie.
fn hatch_angles(line: &LineConfig) -> [Option<HatchAngle>; 2] {
    [line.hatch_below, line.hatch_above].map(|hatch| hatch.map(|hatch| hatch.angle))
}

fn kinds_of_layers<'a>(line: &'a LineConfig) -> Vec<(&'a str, bool, bool)> {
    let kind = |layer: &'a StackupLayer| (layer.name.as_str(), layer.is_signal(), layer.is_dielectric());
    line.stackup.layers.iter().map(kind).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CoplanarGuard, GuardStitchingVias, LinePreset, PlaneHatch, TraceEtch};

    #[test]
    fn changes_name_what_was_edited() {
        let before = LineConfig::from_preset(LinePreset::MicrostripSingle);
        let after = |edit: &dyn Fn(&mut LineConfig)| {
            let mut config = before.clone();
            edit(&mut config);
            config.changes_in_3d_since(&before, LengthUnit::Mm)
        };
        assert!(after(&|_| ()).is_empty());
        assert!(after(&|c| c.settings_2d.resolution_m *= 2.0).is_empty(), "only 2D has these cells");
        assert_eq!(after(&|c| c.set_param(LineParam::TraceWidth, 0.4e-3)), ["W 0.34 → 0.40 mm"]);
        assert_eq!(after(&|c| c.set_param(LineParam::TraceWidth, 0.340_01e-3)), ["W slightly"]);
        assert_eq!(after(&|c| c.trace_etch = TraceEtch::AngleDeg(61.5)).len(), 1);
        assert_eq!(after(&|c| c.settings_3d.resolution_m = 0.5e-3).len(), 1);
        assert_eq!(after(&|c| c.settings_3d.side_margin_m = Some(9e-3)), ["other settings of 3D"]);
        let guard = CoplanarGuard { gap_m: 0.2e-3, guard_width_m: None, stitching: None };
        assert_eq!(after(&|c| c.coplanar_guard = Some(guard)), ["guards"]);
        let pair = LineTopology::DifferentialPair { width_m: 0.3e-3, gap_m: 0.2e-3 };
        assert_eq!(after(&|c| c.topology = pair), ["another kind of line"]);
        assert_eq!(after(&|c| *c = LineConfig::from_preset(LinePreset::ALL[3])).len(), 1);
        assert_eq!(after(&|c| c.hatch_below = Some(PlaneHatch::default())), ["hatched planes"]);
        let hatched = LineConfig { hatch_below: Some(PlaneHatch::default()), ..before.clone() };
        let mut wider = hatched.clone();
        wider.hatch_below.as_mut().unwrap().gap_m = 0.4e-3;
        assert_eq!(wider.changes_in_3d_since(&hatched, LengthUnit::Mm), ["hatch gaps below 0.30 → 0.40 mm"]);

        let layer = before.stackup.layers.iter().position(StackupLayer::is_dielectric).unwrap();
        let both = after(&|c| {
            c.set_param(LineParam::LayerThickness(layer), 1e-3);
            c.set_param(LineParam::LayerEpsilonR(layer), 3.9);
        });
        assert_eq!(both.len(), 2);
        assert!(both[0].starts_with(&format!("H{layer} ")) && both[1].starts_with(&format!("ER{layer} ")), "{both:?}");
    }

    #[test]
    fn what_only_3d_uses_doesnt_matter_in_2d() {
        let guard = CoplanarGuard { gap_m: 0.2e-3, guard_width_m: None, stitching: None };
        let line = LineConfig { coplanar_guard: Some(guard), ..LineConfig::default() };
        let mut other = line.clone();
        other.settings_3d.resolution_m *= 2.0;
        other.coplanar_guard = Some(CoplanarGuard { stitching: Some(GuardStitchingVias::fitting(None)), ..guard });
        assert!(line.is_same_in_2d(&other) && other.is_same_in_2d(&line));
        assert_eq!(other.changes_in_3d_since(&line, LengthUnit::Mm).last().unwrap(), "stitching vias");
        other.coplanar_guard = None;
        assert!(!line.is_same_in_2d(&other));
        other = LineConfig { copper_roughness_m: Some(2e-6), ..line.clone() };
        assert!(line.is_same_in_2d(&other), "the field is the same");
        assert_eq!(other.changes_in_3d_since(&line, LengthUnit::Mm), ["loss of the copper"]);
        let rougher = LineConfig { copper_roughness_m: Some(4e-6), ..line.clone() };
        let changes = rougher.changes_in_3d_since(&other, LengthUnit::Mm);
        assert!(changes.len() == 1 && changes[0].starts_with("Rz 2"), "{changes:?}");
        other.copper_roughness_m = None;
        other.stackup.set_loss_tangent(Some(0.01));
        assert!(!line.is_same_in_2d(&other));
        let changes = other.changes_in_3d_since(&line, LengthUnit::Mm);
        assert!(!changes.is_empty() && changes.iter().all(|c| c.starts_with("loss tangent of ")), "{changes:?}");
        other.stackup.set_loss_tangent(Some(0.0));
        assert!(other.changes_in_3d_since(&line, LengthUnit::Mm).is_empty(), "one that isn't known is none");
        other = line.clone();
        other.settings_2d.max_ratio = 1.4;
        assert!(!line.is_same_in_2d(&other));
    }

    #[test]
    fn default_vias_fit_into_guards_of_any_width() {
        for width_m in [None, Some(0.1e-3), Some(0.34e-3), Some(3e-3)] {
            let guard = CoplanarGuard {
                gap_m: 0.2e-3,
                guard_width_m: width_m,
                stitching: Some(GuardStitchingVias::fitting(width_m)),
            };
            let line = LineConfig { coplanar_guard: Some(guard), ..LineConfig::default() };
            assert_eq!(line.validate(), Ok(()), "{width_m:?}");
        }
    }
}
