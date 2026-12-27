//! The panels that edit the design: the board on the left, and the sizes and both meshers in the middle.

use electrostatic_2d_ui::{
    Mesher2dFields, PresetPicker, mesher_2d_panel, param_dielectric_er_row, param_length_row,
};
use line_design::{
    CoplanarGuard, CoupledExcitationMode, GuardStitchingVias, LineConfig, LineTopology, Settings2d, Settings3d,
    TraceEtch,
};
use pcb_stackup::{
    CopperUnit, LengthUnit, StackupLayerKind,
    ui::{
        DiagramBroadside, DiagramGuard, DiagramOverlay, broadside_stackup_list_ui, compact_stackup_list_ui,
        paint_stackup_diagram, stackup_diagram_ui,
    },
};
use rf_math::LineParam;
use transmission_line_3d::{Line3d, RunSettings};
use visualiser_ui::ui::{self, LengthSetting, Mesher3dFields};

/// Height at which the list of layers starts to scroll.
const LAYER_LIST_HEIGHT: f32 = 200.0;
/// The room for the letters before a field, and its height, as in [`param_length_row`].
const SYMBOL_SIZE: [f32; 2] = [36.0, 24.0];
const MIN_FIELD_WIDTH: f32 = 54.0;

/// Which buttons beside the sizes can be used.
#[derive(Clone, Copy, Debug)]
pub struct Searching {
    /// The size that is being looked for.
    pub param: Option<LineParam>,
    pub can_start: bool,
}

/// What the panels remember. The design itself is given to each.
#[derive(Default)]
pub struct LineDesigner {
    pub unit: LengthUnit,
    copper_unit: CopperUnit,
    selected_layer: Option<usize>,
    /// Whether the drawing has numbers instead of letters.
    has_numbers: bool,
    preset_picker: PresetPicker,
}

/// What the drawing of the board shows of `line`, as letters or as numbers.
fn diagram_overlay(line: &LineConfig, show_numeric_values: bool) -> DiagramOverlay {
    let (trace_widths_m, pair_gap_m, trace_polarities) = match line.topology {
        LineTopology::SingleEnded { width_m } => (vec![width_m], None, vec![Some('+')]),
        LineTopology::DifferentialPair { width_m, gap_m } => {
            (vec![width_m, width_m], Some(gap_m), vec![Some('+'), Some('-')])
        }
    };
    let guard = line.coplanar_guard.map(|guard| DiagramGuard {
        gap_m: guard.gap_m,
        guard_width_m: guard.guard_width_m,
        has_stitching_vias: guard.stitching.is_some(),
        via_radius_m: guard.stitching.map_or(0.0, |vias| vias.via_radius_m),
        via_inset_m: guard.stitching.map_or(0.0, |vias| vias.inset_from_edge_m),
    });
    let layers = line.signal_layers().unwrap_or_default();
    let broadside = line
        .broadside
        .and_then(|b| Some(DiagramBroadside { lower_layer: *layers.get(1)?, offset_m: b.offset_m }));
    DiagramOverlay {
        signal_layer: layers.first().copied(),
        trace_top_widths_m: vec![line.trace_top_width_m(); trace_widths_m.len()],
        trace_widths_m,
        pair_gap_m,
        trace_polarities,
        guard,
        broadside,
        ref_plane_below: line.plane_below_index(),
        ref_plane_above: line.plane_above_index(),
        show_numeric_values,
        subtitle: None,
    }
}

/// The name of the preset that the line still is, whatever it is solved with.
fn preset_name(line: &LineConfig) -> String {
    let is_line = |preset: &LineConfig| {
        let solved_alike = LineConfig {
            label: preset.label.clone(),
            settings_2d: preset.settings_2d,
            settings_3d: preset.settings_3d,
            ..line.clone()
        };
        solved_alike == *preset
    };
    LineConfig::presets().into_iter().find(is_line).map_or("Custom design".to_owned(), |preset| preset.label)
}

fn heading(ui: &mut egui::Ui, text: String) -> egui::Response {
    ui.label(egui::RichText::new(text).strong())
}

/// The letters before a field.
fn symbol(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.add_sized(SYMBOL_SIZE, egui::Label::new(egui::RichText::new(text).weak()));
}

fn field_size(ui: &egui::Ui) -> [f32; 2] {
    [ui.available_width().max(MIN_FIELD_WIDTH), SYMBOL_SIZE[1]]
}

/// The fields of the sizes, and which of their search buttons was clicked.
struct Fields {
    unit: LengthUnit,
    searching: Searching,
    clicked: Option<LineParam>,
}

impl Fields {
    fn length(
        &mut self,
        ui: &mut egui::Ui,
        name: &str,
        (param, symbol): (LineParam, String),
        value_m: &mut f64,
        range_m: std::ops::RangeInclusive<f64>,
    ) -> egui::Response {
        let heading = heading(ui, format!("{name} ({})", self.unit.label()));
        let is_searched = self.searching.param == Some(param);
        let can_start = self.searching.can_start;
        let (_, clicked) =
            param_length_row(ui, &symbol, value_m, self.unit, range_m, is_searched, can_start, false);
        if clicked {
            self.clicked = Some(param);
        }
        ui.add_space(6.0);
        heading
    }
}

impl LineDesigner {
    /// The left column: the board, the kind of line, and its drawing.
    pub fn stackup_column(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        ui::Split::designer_left("line:stackup").show(ui, |ui| {
            ui::panel_stack(ui, "line:stackup_scroll", |ui| {
                ui::title_bar(ui, "Stackup", |ui| ui::numbers_button(ui, &mut self.has_numbers));
                ui::panel_body(ui, |ui| {
                    self.preset_ui(ui, line);
                    ui.add_space(4.0);
                    self.topology_ui(ui, line);
                    ui.add_space(6.0);
                    self.layers_ui(ui, line);
                    ui.add_space(8.0);
                    let overlay = diagram_overlay(line, self.has_numbers);
                    stackup_diagram_ui(ui, &line.stackup, self.unit, &overlay, &mut self.selected_layer);
                });
            });
        });
    }

    fn preset_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        let unit = self.unit;
        let picked = self.preset_picker.show(
            ui,
            "line",
            &preset_name(line),
            LineConfig::presets,
            |preset| &preset.label,
            |ui, rect, preset| {
                let overlay = diagram_overlay(preset, false);
                paint_stackup_diagram(ui, rect, &preset.stackup, unit, &overlay, None, None);
            },
        );
        if let Some(preset) = picked {
            self.selected_layer = Some(preset.signal_layer_index);
            *line = preset;
        }
    }

    /// The traces of a layer, guards beside them, and traces on a second layer.
    fn topology_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        let is_pair = line.has_pair_per_layer();
        let [single_label, pair_label] = if line.broadside.is_some() {
            ["one trace per layer", "pair on each layer"]
        } else {
            ["single-ended", "differential"]
        };
        egui::ComboBox::from_id_salt("line:topology")
            .width(ui.available_width())
            .selected_text(if is_pair { pair_label } else { single_label })
            .show_ui(ui, |ui| {
                let width_m = line.trace_bottom_width_m();
                if ui.selectable_label(!is_pair, single_label).clicked() && is_pair {
                    line.topology = LineTopology::SingleEnded { width_m };
                }
                if ui.selectable_label(is_pair, pair_label).clicked() && !is_pair {
                    let gap_m = (0.6 * width_m).clamp(0.15e-3, 1.5e-3);
                    line.topology = LineTopology::DifferentialPair { width_m, gap_m };
                }
            });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let mut has_guard = line.coplanar_guard.is_some();
            if ui::checkbox(ui, &mut has_guard, "Coplanar guard").changed() {
                let guard_width_m = Some(line.trace_bottom_width_m());
                line.coplanar_guard =
                    has_guard.then_some(CoplanarGuard { gap_m: 0.25e-3, guard_width_m, stitching: None });
            }
            ui.add_space(8.0);
            self.broadside_checkbox(ui, line);
        });
    }

    /// Turns broadside traces on and off, with the second signal layer that they need.
    fn broadside_checkbox(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        let mut is_on = line.broadside.is_some();
        let mut switched = line.clone();
        let result = if is_on {
            switched.disable_broadside();
            Ok(())
        } else {
            switched.enable_broadside()
        };
        let checkbox = ui
            .add_enabled_ui(result.is_ok(), |ui| ui::checkbox(ui, &mut is_on, "Broadside"))
            .inner
            .on_hover_text(
                "Traces on two signal layers that face each other. Adds the second signal layer, and turns it into \
                 ground when switched off.",
            );
        if let Err(why) = &result {
            checkbox.on_disabled_hover_text(format!("Not possible with this stackup: {why}."));
        } else if checkbox.changed() {
            self.selected_layer = Some(switched.signal_layer_index);
            *line = switched;
        }
    }

    fn layers_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        egui::ScrollArea::vertical().id_salt("line:layers_scroll").max_height(LAYER_LIST_HEIGHT).show(ui, |ui| {
            let selected = &mut self.selected_layer;
            let list = if line.broadside.is_some() {
                broadside_stackup_list_ui(ui, &mut line.stackup, selected)
            } else {
                compact_stackup_list_ui(ui, &mut line.stackup, selected, Some(line.signal_layer_index))
            };
            if let Some(layer) = list.remapped_active_signal {
                line.signal_layer_index = layer;
            }
            if list.changed {
                line.open_broadside_air();
            }
        });

        let signals = line.stackup.signal_layer_indices();
        if signals.len() < 2 || line.broadside.is_some() {
            return;
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.weak("Layer of the trace:");
            let current = line.active_signal_layer().map_or("(none)", |layer| layer.name.as_str());
            egui::ComboBox::from_id_salt("line:signal_layer").selected_text(current).show_ui(ui, |ui| {
                for i in signals {
                    let name = format!("L{i}: {}", line.stackup.layers[i].name);
                    if ui.selectable_value(&mut line.signal_layer_index, i, name).changed() {
                        self.selected_layer = Some(i);
                    }
                }
            });
        });
    }

    /// The panels of the middle column. Returns the size whose search button was clicked.
    pub fn parameter_panels(
        &mut self,
        ui: &mut egui::Ui,
        line: &mut LineConfig,
        searching: Searching,
    ) -> Option<LineParam> {
        let mut fields = Fields { unit: self.unit, searching, clicked: None };
        ui::panel(ui, "Parameters", |ui| {
            ui.columns(2, |columns| {
                self.dielectrics_ui(&mut columns[0], line, &mut fields);
                self.traces_ui(&mut columns[1], line, &mut fields);
            });
        });

        // 2D follows the fields, so none of them is ever waiting
        let mut solved = line.settings_2d;
        let solved = Some(mesher_2d_fields(&mut solved));
        let draft = mesher_2d_fields(&mut line.settings_2d);
        mesher_2d_panel(ui, "line:mesher_2d", "2D Mesher", self.unit, draft, solved);
        fields.clicked
    }

    /// The height and permittivity of every dielectric.
    fn dielectrics_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig, fields: &mut Fields) {
        heading(ui, "Size Unit".to_owned());
        egui::ComboBox::from_id_salt("line:size_unit")
            .width(ui.available_width())
            .selected_text(self.unit.label())
            .show_ui(ui, |ui| {
                for unit in LengthUnit::ALL {
                    ui.selectable_value(&mut self.unit, unit, unit.label());
                }
            });
        ui.add_space(8.0);

        let layers: Vec<usize> =
            (0..line.stackup.layers.len()).filter(|&i| line.stackup.layers[i].is_dielectric()).collect();
        for &i in &layers {
            let param = LineParam::LayerThickness(i);
            let symbol = line.param_symbol(param);
            let layer = &mut line.stackup.layers[i];
            let name = format!("{} Height", layer.name);
            fields.length(ui, &name, (param, symbol), &mut layer.thickness_m, 0.005e-3..=10.0e-3);
        }
        if !layers.is_empty() {
            heading(ui, "Dielectric Constant".to_owned());
        }
        for i in layers {
            let param = LineParam::LayerEpsilonR(i);
            let symbol = line.param_symbol(param);
            let StackupLayerKind::Dielectric { material, epsilon_r, loss_tangent, .. } =
                &mut line.stackup.layers[i].kind
            else {
                continue;
            };
            let is_searched = fields.searching.param == Some(param);
            let can_start = fields.searching.can_start;
            let (changed, clicked) =
                param_dielectric_er_row(ui, &symbol, epsilon_r, material, is_searched, can_start, false);
            if changed {
                *loss_tangent = None;
            }
            if clicked {
                fields.clicked = Some(param);
            }
            ui.add_space(4.0);
        }
    }

    /// The traces, their guards and their copper.
    fn traces_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig, fields: &mut Fields) {
        heading(ui, "Copper Unit".to_owned());
        egui::ComboBox::from_id_salt("line:copper_unit")
            .width(ui.available_width())
            .selected_text(self.copper_unit.label())
            .show_ui(ui, |ui| {
                for unit in CopperUnit::ALL {
                    ui.selectable_value(&mut self.copper_unit, unit, unit.label());
                }
            });
        ui.add_space(8.0);

        let with_symbol = |line: &LineConfig, param| (param, line.param_symbol(param));
        let width = with_symbol(line, LineParam::TraceWidth);
        let gap = with_symbol(line, LineParam::PairGap);
        let offset = with_symbol(line, LineParam::BroadsideOffset);
        let guard_gap = with_symbol(line, LineParam::GuardGap);
        match &mut line.topology {
            LineTopology::SingleEnded { width_m } => {
                fields.length(ui, "Trace Width", width, width_m, 0.05e-3..=8.0e-3);
            }
            LineTopology::DifferentialPair { width_m, gap_m } => {
                fields.length(ui, "Trace Width", width, width_m, 0.05e-3..=8.0e-3);
                fields.length(ui, "Spacing", gap, gap_m, 0.05e-3..=5.0e-3);
            }
        }
        if let Some(broadside) = &mut line.broadside {
            fields
                .length(ui, "Broadside Spacing", offset, &mut broadside.offset_m, 0.0..=5.0e-3)
                .on_hover_text("Sideways distance from the centre of an upper trace to that of the trace below it");
        }
        let trace_width_m = line.trace_bottom_width_m();
        if let Some(guard) = &mut line.coplanar_guard {
            fields.length(ui, "Guard Gap", guard_gap, &mut guard.gap_m, 0.05e-3..=4.0e-3);
            heading(ui, format!("Guard Width ({})", self.unit.label()));
            guard_width_row(ui, guard, trace_width_m, self.unit);
            ui.add_space(6.0);
            heading(ui, format!("Stitching Vias ({})", self.unit.label()));
            stitching_row(ui, guard, self.unit);
            ui.add_space(6.0);
        }
        self.copper_thickness_ui(ui, line);
        self.etch_ui(ui, line);
    }

    /// The thickness of all copper, or none for perfect sheets.
    fn copper_thickness_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        let unit = self.copper_unit;
        heading(ui, format!("Trace Height ({})", unit.label()));
        let layers = line.signal_layers().unwrap_or_else(|_| vec![line.signal_layer_index]);
        let symbols: Vec<_> = layers.iter().map(|i| format!("T{i}")).collect();
        let mut value = unit.from_m(line.signal_thickness_m());
        let mut is_sheet = line.uses_pec_sheets();
        let (field, sheet) = egui::Sides::new().shrink_left().show(
            ui,
            |ui| {
                symbol(ui, symbols.join(", "));
                let number = egui::DragValue::new(&mut value)
                    .speed(unit.drag_speed_in_unit())
                    .range(0.0..=unit.from_m(1.0e-3));
                ui.add_sized(field_size(ui), number)
            },
            |ui| ui::checkbox(ui, &mut is_sheet, "PEC").on_hover_text("Perfect sheets without thickness"),
        );
        if sheet.changed() {
            line.stackup.set_all_copper_thickness_m(if is_sheet { 0.0 } else { 0.035e-3 });
        } else if field.changed() {
            line.stackup.set_all_copper_thickness_m(unit.to_m(value).max(0.0));
        }
        ui.add_space(6.0);
    }

    /// The slope of the sides of the copper, as an angle or as the width at the top.
    fn etch_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        let (width_m, thickness_m) = (line.trace_bottom_width_m(), line.signal_thickness_m());
        let is_angle = matches!(line.trace_etch, TraceEtch::AngleDeg(_));
        egui::Sides::new().show(
            ui,
            |ui| heading(ui, "Etch".to_owned()).on_hover_text("The slope of the sides of the traces and the guards"),
            |ui| {
                let top = ui.selectable_label(!is_angle, "W0").on_hover_text("Set the width of the trace at its top");
                if top.clicked() && is_angle {
                    line.trace_etch = line.trace_etch.to_top_width_mode(width_m, thickness_m);
                }
                let angle = ui
                    .selectable_label(is_angle, "Angle")
                    .on_hover_text("Set the angle of the sides, which stays when the width changes. 90° is upright");
                if angle.clicked() && !is_angle {
                    line.trace_etch = line.trace_etch.to_angle_mode(width_m, thickness_m);
                }
            },
        );
        let has_thickness = thickness_m > 1e-12;
        ui.add_enabled_ui(has_thickness, |ui| {
            ui.horizontal(|ui| match &mut line.trace_etch {
                TraceEtch::AngleDeg(degrees) => {
                    symbol(ui, "θ");
                    let number =
                        egui::DragValue::new(degrees).speed(0.5).range(30.0..=90.0).fixed_decimals(1).suffix("°");
                    ui.add_sized(field_size(ui), number).on_hover_text(
                        "Angle of the sides of the traces and the guards. 90° is upright, and 65° to 75° is usual for \
                         etched copper",
                    );
                }
                TraceEtch::TopWidthM(top_m) => {
                    symbol(ui, "W0");
                    let mut value = self.unit.from_m(*top_m);
                    let most = self.unit.from_m(width_m).max(0.01);
                    let number = egui::DragValue::new(&mut value)
                        .speed(self.unit.drag_speed_in_unit())
                        .range(self.unit.from_m(0.005e-3).min(most)..=most);
                    let number = ui
                        .add_sized(field_size(ui), number)
                        .on_hover_text("Width of the trace at its top. Guards get the same slope.");
                    if number.changed() {
                        *top_m = self.unit.to_m(value);
                    }
                }
            });
        });
        if !has_thickness {
            ui.weak("Copper without thickness has no sides.");
        } else if let Some(factor) = line.trace_etch_factor() {
            let other = match line.trace_etch {
                TraceEtch::AngleDeg(_) => format!("W0 = {}", self.unit.format(line.trace_top_width_m())),
                TraceEtch::TopWidthM(_) => format!("θ = {:.1}°", line.trace_etch_angle_deg()),
            };
            ui.weak(format!("{other} (EF {factor:.2})"));
        }
    }

    /// The settings of a 3D run. `profile_runs` is there once 3D is.
    pub fn mesher_3d_panel(&mut self, ui: &mut egui::Ui, line: &mut LineConfig, profile_runs: Option<&mut bool>) {
        ui::foldable_panel(ui, "line:mesher_3d", "3D Mesher", false, |ui| {
            let mut run = Line3d(line.clone()).run_settings();
            let settings = &mut line.settings_3d;
            let mut follows_board = {
                let mut following = *settings;
                following.follow_board();
                following == *settings
            };
            if ui::mesher_3d_form(ui, self.unit, mesher_3d_fields(settings, &mut run), Some(&mut follows_board)) {
                if follows_board {
                    settings.follow_board();
                } else {
                    run.fix_in(settings);
                }
            }
            if line.is_coupled() {
                ui.add_space(4.0);
                ui.separator();
                excitation_row(ui, &mut line.settings_3d.excitation);
            }
            if let Some(profile_runs) = profile_runs {
                ui.add_space(4.0);
                ui.separator();
                let help = "Records how long each part of a run takes, for the Profiler tab.";
                ui::setting_row(ui, "Profile runs", help, |ui| ui::checkbox(ui, profile_runs, ""));
            }
        });
    }
}

fn excitation_row(ui: &mut egui::Ui, excitation: &mut CoupledExcitationMode) {
    use CoupledExcitationMode as Mode;
    let help = "How the pair is driven. Modal drives one trace and gets both modes from it. Odd and even each drive \
                one mode, and give only that.";
    ui::setting_row(ui, "Coupled excitation", help, |ui| {
        // Laid out from the right
        [(Mode::EvenCommon, "Even"), (Mode::OddDifferential, "Odd"), (Mode::SingleEndedModal, "Modal")]
            .map(|(mode, label)| ui.selectable_value(excitation, mode, label))
            .into_iter()
            .reduce(|a, b| a | b)
            .expect("three modes")
    });
}

/// The width of the guards, and a checkbox to fill the board with ground instead.
fn guard_width_row(ui: &mut egui::Ui, guard: &mut CoplanarGuard, default_width_m: f64, unit: LengthUnit) {
    let before = guard.guard_width_m;
    let mut is_flood = before.is_none();
    let (_, flood) = egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            symbol(ui, "CW");
            let size = field_size(ui);
            let Some(width_m) = &mut guard.guard_width_m else {
                ui.add_enabled_ui(false, |ui| ui.add_sized(size, egui::Button::new("Board edge")));
                return;
            };
            let mut value = unit.from_m(*width_m);
            let number = egui::DragValue::new(&mut value)
                .speed(unit.drag_speed_in_unit())
                .range(unit.from_m(0.05e-3)..=unit.from_m(20.0e-3));
            let help = "Width of each guard at the bottom of the copper. Its sides slope like the trace's.";
            if ui.add_sized(size, number).on_hover_text(help).changed() {
                *width_m = unit.to_m(value);
            }
        },
        |ui| {
            ui::checkbox(ui, &mut is_flood, "Flood")
                .on_hover_text("Fill the layer with ground up to the edge of the model")
        },
    );
    if flood.changed() {
        guard.guard_width_m = (!is_flood).then_some(default_width_m);
    }
    // The vias stay inside
    if guard.guard_width_m != before
        && let Some(vias) = &mut guard.stitching
    {
        *vias = GuardStitchingVias { pitch_m: vias.pitch_m, ..GuardStitchingVias::fitting(guard.guard_width_m) };
    }
}

/// Whether there are vias along the guards, and how far apart.
fn stitching_row(ui: &mut egui::Ui, guard: &mut CoplanarGuard, unit: LengthUnit) {
    let mut has_vias = guard.stitching.is_some();
    let (_, vias) = egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            symbol(ui, "VP");
            let size = field_size(ui);
            let Some(vias) = &mut guard.stitching else {
                ui.add_enabled_ui(false, |ui| ui.add_sized(size, egui::Button::new("None")));
                return;
            };
            let mut value = unit.from_m(vias.pitch_m);
            let least = unit.from_m(2.2 * vias.via_radius_m);
            let number = egui::DragValue::new(&mut value)
                .speed(unit.drag_speed_in_unit())
                .range(least..=unit.from_m(20.0e-3));
            let help = "From one via to the next along the line";
            if ui.add_sized(size, number).on_hover_text(help).changed() {
                vias.pitch_m = unit.to_m(value);
            }
        },
        |ui| {
            ui::checkbox(ui, &mut has_vias, "Vias").on_hover_text(
                "Ground vias along the guards. Only 3D has them: without them, the guards float there and the \
                 impedance is some percent higher. In 2D, guards are always at ground.",
            )
        },
    );
    if vias.changed() {
        guard.stitching = has_vias.then(|| GuardStitchingVias::fitting(guard.guard_width_m));
    }
}

fn mesher_2d_fields(settings: &mut Settings2d) -> Mesher2dFields<'_> {
    Mesher2dFields {
        resolution_m: &mut settings.resolution_m,
        resolution_range_m: 0.005e-3..=0.2e-3,
        max_cell_m: &mut settings.max_cell_m,
        largest_max_cell_m: 5.0e-3,
        max_ratio: &mut settings.max_ratio,
        domain: vec![
            LengthSetting {
                label: "Side margin",
                help: "Board and air past the outermost conductor. The field at the edges of the copper needs room: \
                       try more if the impedance changes with it.",
                value_m: &mut settings.side_margin_m,
                range_m: 0.2e-3..=20.0e-3,
            },
            LengthSetting {
                label: "Air above",
                help: "Air between the board and the top of the model.",
                value_m: &mut settings.air_above_m,
                range_m: 0.0..=20.0e-3,
            },
            LengthSetting {
                label: "Air below",
                help: "Air between the board and the bottom of the model.",
                value_m: &mut settings.air_below_m,
                range_m: 0.0..=20.0e-3,
            },
        ],
    }
}

fn mesher_3d_fields<'a>(settings: &'a mut Settings3d, run: &'a mut RunSettings) -> Mesher3dFields<'a> {
    Mesher3dFields {
        resolution_m: &mut settings.resolution_m,
        resolution_range_m: 0.04e-3..=0.5e-3,
        presets_m: &[],
        min_z_step_m: None,
        f_max_hz: Some(&mut run.f_max_hz),
        domain: vec![
            LengthSetting {
                label: "Side margin",
                help: "Board past the outermost conductor, before the absorbing layer.",
                value_m: &mut run.side_margin_m,
                range_m: 0.2e-3..=20.0e-3,
            },
            LengthSetting {
                label: "Air above",
                help: "Air between the board and the top absorbing layer.",
                value_m: &mut run.air_above_m,
                range_m: 0.0..=20.0e-3,
            },
            LengthSetting {
                label: "Air below",
                help: "Air between the board and the bottom absorbing layer.",
                value_m: &mut run.air_below_m,
                range_m: 0.0..=20.0e-3,
            },
            LengthSetting {
                label: "Port spacing",
                help: "Distance along the line between the two planes where the wave is measured.",
                value_m: &mut run.port_separation_m,
                range_m: 0.2e-3..=50.0e-3,
            },
        ],
        pml_cells: &mut settings.pml_cells,
    }
}
