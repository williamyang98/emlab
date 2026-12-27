//! What differs between two designs, in words.

use std::collections::BTreeSet;

use pcb_stackup::LengthUnit;

use crate::{FeedEnd, ViaConfig, ViaLayer, ViaSearchParam};

impl ViaConfig {
    /// `self` with the settings of `other` that only a 3D run uses: its cells, and the board and air around the via.
    pub fn with_3d_settings_of(&self, other: &Self) -> Self {
        Self {
            resolution_m: other.resolution_m,
            min_z_step_m: other.min_z_step_m,
            board_width_m: other.board_width_m,
            port_margin_m: other.port_margin_m,
            air_padding_m: other.air_padding_m,
            ..self.clone()
        }
    }

    /// `self` with the settings of `other` that only 2.5D uses: the loss of the copper.
    pub fn with_25d_settings_of(&self, other: &Self) -> Self {
        Self { copper_roughness_m: other.copper_roughness_m, ..self.clone() }
    }

    /// Whether 3D gives the same for both.
    pub fn is_same_in_3d(&self, other: &Self) -> bool {
        // Most often they are equal, or differ in more
        self == other
            || (self.copper_roughness_m != other.copper_roughness_m && self.with_25d_settings_of(other) == *other)
    }

    /// What was changed since `before`, such as `Da 1.00 → 1.20 mm`. Only empty if the designs are equal.
    pub fn changes_since(&self, before: &Self, unit: LengthUnit) -> Vec<String> {
        if self == before {
            return Vec::new();
        }
        let layers = |c: &Self| c.stackup.layers.iter().map(|l| (l.name.clone(), l.is_plane())).collect::<Vec<_>>();
        if self.is_differential() != before.is_differential() || layers(self) != layers(before) {
            return vec!["another kind of via".to_owned()];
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
        let params = [
            ViaSearchParam::ViaPitch,
            ViaSearchParam::TraceGap(FeedEnd::Entry),
            ViaSearchParam::DrillDiameter,
            ViaSearchParam::PadDiameter,
            ViaSearchParam::AntipadDiameter,
            ViaSearchParam::RingDistance,
            ViaSearchParam::ReturnViaDiameter,
        ];
        let params = (params.into_iter())
            .chain(layers.flat_map(|i| [ViaSearchParam::LayerThickness(i), ViaSearchParam::LayerEpsilonR(i)]));
        for param in params {
            if let (Some(from), Some(to)) = (before.param_value(param), self.param_value(param)) {
                let is_plain = matches!(param, ViaSearchParam::LayerEpsilonR(_));
                let format: &dyn Fn(f64) -> String = if is_plain { &plain } else { &length };
                number(&param.symbol(self), from, to, format);
            }
        }
        // The others follow Da and Dp, which are listed already
        type Own = fn(&ViaLayer) -> Option<f64>;
        type At = fn(&ViaConfig, usize) -> f64;
        let of_layers: [(&str, Own, At); 2] = [
            ("antipad", |own| own.antipad_diameter_m, Self::antipad_diameter_at),
            ("pad", |own| own.pad_diameter_m, Self::pad_diameter_at),
        ];
        for (name, own, at) in of_layers {
            let layers = |c: &Self| -> BTreeSet<usize> {
                c.layers.iter().filter(|(_, layer)| own(layer).is_some()).map(|(&i, _)| i).collect()
            };
            for i in &layers(self) | &layers(before) {
                number(&format!("{name} on L{i}"), at(before, i), at(self, i), &length);
            }
        }
        // So does the exit's follow the entry's
        if self.exit_trace_gap_m != before.exit_trace_gap_m
            && let (Some(from), Some(to)) = (before.trace_gap_at(FeedEnd::Exit), self.trace_gap_at(FeedEnd::Exit))
        {
            number(&self.trace_gap_symbol(FeedEnd::Exit), from, to, &length);
        }
        for end in FeedEnd::ALL {
            if let (Some(layer), Some(from), Some(to)) =
                (self.feed_idx(end), before.coplanar_gap_at(end), self.coplanar_gap_at(end))
            {
                number(&format!("G{layer}"), from, to, &length);
            }
        }
        // An automatic width also follows the layers, which are listed already
        if (self.trace_width, self.exit_trace_width) != (before.trace_width, before.exit_trace_width) {
            for end in FeedEnd::ALL {
                if let (Ok(from), Ok(to)) = (before.trace_width_at(end), self.trace_width_at(end)) {
                    number(&self.trace_width_symbol(end).to_string(), from, to, &length);
                }
            }
        }
        number("entry trace length", before.entry_length_m, self.entry_length_m, &length);
        number("exit trace length", before.exit_length_m, self.exit_length_m, &length);
        number("target", before.port_ohms, self.port_ohms, &|z| format!("{z:.1} Ω"));
        number("max frequency", before.f_max_hz, self.f_max_hz, &|f| format!("{:.1} GHz", f * 1e-9));
        number("3D cells", before.resolution_m, self.resolution_m, &length);
        number("smallest z step", before.min_z_step_m, self.min_z_step_m, &length);
        number("board width", before.board_width_m, self.board_width_m, &length);
        number("board past the ports", before.port_margin_m, self.port_margin_m, &length);
        number("air", before.air_padding_m, self.air_padding_m, &length);

        let drilled = |c: &Self| (c.entry_layer, c.exit_layer, c.drill, c.backdrill_top, c.backdrill_bottom);
        let ring = |c: &Self| {
            let mut ring = c.return_vias.clone();
            (ring.distance_m, ring.via.diameter_m) = (0.0, 0.0);
            ring
        };
        let others = [
            (self.copper_roughness_m != before.copper_roughness_m, "loss of the copper"),
            (drilled(self) != drilled(before), "layers of the drill"),
            (ring(self) != ring(before), "return vias"),
            (self.pour.fence != before.pour.fence, "via fence"),
            (
                (0..self.stackup.layers.len()).any(|i| self.has_slot_at(i) != before.has_slot_at(i)),
                "shape of the antipads",
            ),
            (
                (0..self.stackup.layers.len()).any(|i| self.has_pad(i) != before.has_pad(i)),
                "unused pads",
            ),
        ];
        changes.extend(others.into_iter().filter(|(is_changed, _)| *is_changed).map(|(_, name)| name.to_owned()));
        if changes.is_empty() {
            changes.push("other settings".to_owned());
        }
        changes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TraceWidth, ViaPreset, ViaSpan};

    #[test]
    fn the_loss_of_the_copper_changes_nothing_in_3d() {
        let via = ViaConfig::from_preset(ViaPreset::FourLayer);
        let rough = ViaConfig { copper_roughness_m: Some(2e-6), ..via.clone() };
        assert!(via.is_same_in_3d(&rough) && via.is_same_in_3d(&via));
        assert!(!via.is_same_in_3d(&ViaConfig { pad_diameter_m: 0.7e-3, ..rough }));
        assert!(!via.is_same_in_3d(&ViaConfig { pad_diameter_m: 0.7e-3, ..via.clone() }));
    }

    #[test]
    fn changes_name_what_was_edited() {
        let before = ViaConfig::from_preset(ViaPreset::FourLayer);
        let after = |edit: &dyn Fn(&mut ViaConfig)| {
            let mut config = before.clone();
            edit(&mut config);
            config.changes_since(&before, LengthUnit::Mm)
        };
        assert!(after(&|_| ()).is_empty());
        assert_eq!(after(&|c| c.antipad_diameter_m = 1.2e-3), ["Da 1.00 → 1.20 mm"]);
        assert_eq!(after(&|c| c.antipad_diameter_m += 1e-9), ["Da slightly"]);
        assert_eq!(after(&|c| c.port_ohms = 60.0), ["target 50.0 → 60.0 Ω"]);
        assert_eq!(after(&|c| c.unused_pads = true), ["unused pads"]);
        assert_eq!(after(&|c| c.copper_roughness_m = Some(2e-6)), ["loss of the copper"]);
        let pair = ViaConfig::from_preset(ViaPreset::FourLayerDifferential);
        let slotted = ViaConfig { antipad_shape: crate::AntipadShape::Slot, ..pair.clone() };
        assert_eq!(slotted.changes_since(&pair, LengthUnit::Mm), ["shape of the antipads"]);
        let mut one_layer = pair.clone();
        one_layer.edit_layer(2, |own| own.antipad_shape = Some(crate::AntipadShape::Slot));
        assert_eq!(one_layer.changes_since(&pair, LengthUnit::Mm), ["shape of the antipads"]);
        let gap = after(&|c| c.pour.exit_trace_gap_m = Some(0.3e-3));
        let is_poured = before.pour_layer_indices().contains(&before.exit_layer);
        assert_eq!(gap, [if is_poured { "G6 0.25 → 0.30 mm" } else { "other settings" }]);
        let own = ViaLayer {
            antipad_diameter_m: Some(1.3e-3),
            pad: Some(true),
            pad_diameter_m: Some(0.5e-3),
            ..ViaLayer::default()
        };
        let all = ["antipad on L4 1.00 → 1.30 mm", "pad on L4 0.60 → 0.50 mm", "unused pads"];
        assert_eq!(after(&|c| c.edit_layer(4, |l| *l = own)), all);
        assert_eq!(after(&|c| c.return_vias.distance_m = 1.2e-3), ["Rc 1.00 → 1.20 mm"]);
        assert_eq!(after(&|c| c.duration_s *= 2.0), ["other settings"]);
        assert_eq!(after(&|c| *c = c.with_differential(true)), ["another kind of via"]);
        let both = after(&|c| {
            c.pad_diameter_m = 0.7e-3;
            c.drill = ViaSpan::Layers { top: 0, bottom: 6 };
        });
        assert_eq!(both, ["Dp 0.60 → 0.70 mm", "layers of the drill"]);
        // The exit has the same width until it gets one of its own
        let width = after(&|c| c.trace_width = TraceWidth::FixedM(0.5e-3));
        assert!(!width.is_empty() && width.iter().all(|w| w.starts_with('W')), "{width:?}");
    }
}
