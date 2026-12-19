//! The calculator's Parameters card (stackup values, traces and ground pour) and the Via card
//! under it (signal via, return vias and via fence).

use egui::RichText;
use pcb_stackup::{LengthUnit, StackupLayerKind};
use visualiser_ui::ui;

use super::{
    Via3dDriver, copper_thickness_row, layers, param_dielectric_er_row, param_length_row,
    trace_widths_ui,
};
use crate::{ViaSearchParam, ViaTopology};

/// The fields with a search button, which sweeps that parameter.
struct Fields {
    unit: LengthUnit,
    /// The parameter being searched.
    searched: Option<ViaSearchParam>,
    can_search: bool,
    /// The parameter whose search button was clicked.
    picked: Option<ViaSearchParam>,
}

impl Fields {
    fn title(ui: &mut egui::Ui, text: String, help: &str) {
        let label = ui.label(RichText::new(text).strong());
        if !help.is_empty() {
            label.on_hover_text(help);
        }
    }

    #[expect(clippy::too_many_arguments, reason = "one row of a form")]
    fn length(
        &mut self,
        ui: &mut egui::Ui,
        title: &str,
        help: &str,
        symbol: &str,
        value_m: &mut f64,
        range_m: std::ops::RangeInclusive<f64>,
        param: ViaSearchParam,
    ) {
        Self::title(ui, format!("{title} ({})", self.unit.label()), help);
        let active = self.searched == Some(param);
        let (_, search) =
            param_length_row(ui, symbol, value_m, self.unit, range_m, active, self.can_search);
        if search {
            self.picked = Some(param);
        }
        ui.add_space(6.0);
    }
}

impl Via3dDriver {
    fn fields(&self) -> Fields {
        Fields {
            unit: self.unit,
            searched: self.search.searched_param(),
            can_search: !self.is_searching(),
            picked: None,
        }
    }

    /// The stackup's heights, thicknesses and dielectric constants, the traces and the ground
    /// pour. Returns the parameter whose search button was clicked.
    pub(super) fn parameters_card_ui(&mut self, ui: &mut egui::Ui) -> Option<ViaSearchParam> {
        let mut fields = self.fields();
        ui::card(ui, Some("Parameters"), |ui| {
            ui.add_space(4.0);
            ui.columns(2, |cols| {
                self.stackup_fields_ui(&mut cols[0], &mut fields);
                self.trace_fields_ui(&mut cols[1], &mut fields);
            });
            ui.separator();
            if layers::ground_pour_ui(ui, &mut self.draft_config, self.unit) {
                self.search.sync_with_config(&self.draft_config);
            }
        });
        fields.picked
    }

    /// The indices of the dielectric layers, each with the number in its symbols and its name.
    fn dielectric_rows(&self) -> Vec<(usize, usize, String)> {
        let stackup = &self.draft_config.stackup;
        let row = |(idx, layer): (usize, &pcb_stackup::StackupLayer)| {
            Some((idx, stackup.dielectric_symbol_index(idx)?, layer.name.clone()))
        };
        stackup.layers.iter().enumerate().filter_map(row).collect()
    }

    fn stackup_fields_ui(&mut self, ui: &mut egui::Ui, fields: &mut Fields) {
        Fields::title(ui, "Size Unit".to_owned(), "");
        egui::ComboBox::from_id_salt("via_3d:size_unit")
            .width(ui.available_width())
            .selected_text(self.unit.label())
            .show_ui(ui, |ui| {
                for &u in &LengthUnit::ALL {
                    ui.selectable_value(&mut self.unit, u, u.label());
                }
            });
        ui.add_space(8.0);

        for (layer_idx, n, name) in self.dielectric_rows() {
            fields.length(
                ui,
                &format!("{name} Height"),
                "",
                &format!("H{n}"),
                &mut self.draft_config.stackup.layers[layer_idx].thickness_m,
                0.01e-3..=6.0e-3,
                ViaSearchParam::LayerThickness(layer_idx),
            );
        }

        Fields::title(
            ui,
            "Copper Thickness (µm)".to_owned(),
            "Of the traces, pads and pour, or the plane, on each copper layer: 1 oz is 35 µm. At 0 \
             they are thin sheets.",
        );
        for (n, layer_idx) in self.draft_config.copper_indices().into_iter().enumerate() {
            let layer = &mut self.draft_config.stackup.layers[layer_idx];
            copper_thickness_row(ui, n, &layer.name, &mut layer.thickness_m);
            ui.add_space(3.0);
        }
        ui.add_space(4.0);
    }

    fn trace_fields_ui(&mut self, ui: &mut egui::Ui, fields: &mut Fields) {
        let dielectrics = self.dielectric_rows();
        if !dielectrics.is_empty() {
            Fields::title(ui, "Dielectric Constant".to_owned(), "");
        }
        for (layer_idx, n, _) in dielectrics {
            let param = ViaSearchParam::LayerEpsilonR(layer_idx);
            let StackupLayerKind::Dielectric { epsilon_r, material, .. } =
                &mut self.draft_config.stackup.layers[layer_idx].kind
            else {
                continue;
            };
            let active = fields.searched == Some(param);
            let (_, search) = param_dielectric_er_row(
                ui,
                &format!("ER{n}"),
                epsilon_r,
                material,
                active,
                fields.can_search,
            );
            if search {
                fields.picked = Some(param);
            }
            ui.add_space(4.0);
        }
        ui.add_space(4.0);

        trace_widths_ui(ui, &mut self.draft_config, self.unit);
        if let ViaTopology::Differential { trace_gap_m, .. } = &mut self.draft_config.topology {
            ui.add_space(6.0);
            fields.length(
                ui,
                "Trace Gap",
                "Edge-to-edge gap between the parallel entry/exit differential microstrips (45° \
                 dogbone fanout connects to the via pads)",
                "S",
                trace_gap_m,
                0.05e-3..=2.0e-3,
                ViaSearchParam::TraceGap,
            );
        }
    }

    /// The signal via, the return vias round it and the fence along the traces. Returns the
    /// parameter whose search button was clicked.
    pub(super) fn via_card_ui(&mut self, ui: &mut egui::Ui) -> Option<ViaSearchParam> {
        let mut fields = self.fields();
        let unit = self.unit;
        ui::card(ui, Some("Via"), |ui| {
            let config = &mut self.draft_config;
            let mut changed = false;

            ui.label(RichText::new("Signal via").strong());
            ui.add_space(4.0);
            signal_via_sizes_ui(ui, config, &mut fields);
            changed |= layers::via_layers_ui(ui, config, unit);

            ui.add_space(4.0);
            ui.separator();
            changed |= layers::return_vias_toggle_ui(ui, config);
            if let Some(ring) = &mut config.return_vias {
                ui.add_space(4.0);
                ui.columns(2, |cols| {
                    fields.length(
                        &mut cols[0],
                        "Return Ring Radius",
                        "",
                        "Rc",
                        &mut ring.radius_m,
                        0.3e-3..=3.0e-3,
                        ViaSearchParam::RingRadius,
                    );
                    fields.length(
                        &mut cols[1],
                        "Return Via Radius",
                        "",
                        "Rr",
                        &mut ring.via.radius_m,
                        0.05e-3..=0.5e-3,
                        ViaSearchParam::ReturnViaRadius,
                    );
                });
            }
            changed |= layers::return_vias_ui(ui, config);

            ui.add_space(4.0);
            ui.separator();
            changed |= layers::via_fence_ui(ui, config, unit);

            if changed {
                self.search.sync_with_config(&self.draft_config);
            }
        });
        fields.picked
    }
}

/// The pair's pitch, then the barrel, pad and antipad, two to a row.
fn signal_via_sizes_ui(ui: &mut egui::Ui, config: &mut crate::ViaConfig, fields: &mut Fields) {
    ui.columns(2, |cols| {
        if let ViaTopology::Differential { via_pitch_m, .. } = &mut config.topology {
            fields.length(
                &mut cols[0],
                "Via Pitch",
                "Centre-to-centre spacing between the + and − differential via barrels",
                "P",
                via_pitch_m,
                0.4e-3..=3.5e-3,
                ViaSearchParam::ViaPitch,
            );
        }
        fields.length(
            &mut cols[0],
            "Barrel Radius",
            "",
            "Rb",
            &mut config.barrel_radius_m,
            0.05e-3..=1.0e-3,
            ViaSearchParam::BarrelRadius,
        );
        pad_diameter_ui(&mut cols[1], &mut config.pad_diameter_m, fields.unit);
        fields.length(
            &mut cols[1],
            "Antipad Radius",
            "",
            "Ra",
            &mut config.antipad_radius_m,
            0.15e-3..=2.5e-3,
            ViaSearchParam::AntipadRadius,
        );
    });
}

/// The pad's diameter, which has no search.
fn pad_diameter_ui(ui: &mut egui::Ui, diameter_m: &mut f64, unit: LengthUnit) {
    Fields::title(ui, format!("Pad Diameter ({})", unit.label()), "");
    ui.horizontal(|ui| {
        ui.add_sized([36.0, 24.0], egui::Label::new(RichText::new("Dp").weak()));
        let mut d = unit.from_m(*diameter_m);
        let value = egui::DragValue::new(&mut d)
            .speed(unit.drag_speed_in_unit())
            .range(unit.from_m(0.2e-3)..=unit.from_m(2.5e-3));
        if ui.add_sized([ui.available_width().max(54.0), 24.0], value).changed() {
            *diameter_m = unit.to_m(d);
        }
    });
    ui.add_space(6.0);
}
