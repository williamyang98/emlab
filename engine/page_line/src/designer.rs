//! The panels that edit the design: the board on the left, and the sizes and both meshers in the middle.
//!
//! The 3D drawing of the board turns to the size being edited in the middle, and marks the one being pointed at.

mod guard;
mod tables;

use design_preview::view::DesignPreview3d;
use electrostatic_2d_ui::{Mesher2dFields, PresetPicker, mesher_2d_panel};
use line_design::{CoplanarGuard, CoupledExcitationMode, LineConfig, LineTopology, Settings2d, Settings3d};
use pcb_stackup::{
    LengthUnit,
    ui::{
        DiagramBroadside, DiagramGuard, DiagramOverlay, broadside_stackup_list_ui, compact_stackup_list_ui, layer_tooltip,
        paint_stackup_diagram,
    },
};
use rf_math::LineParam;
use transmission_line_3d::{Line3d, LineKind, LineSize, RunSettings};
use visualiser_ui::ui::{self, LengthSetting, Mesher3dFields, Spotlight, theme};

use self::{
    guard::guard_ui,
    tables::{Fields, copper_ui, dielectrics_ui, hatches_ui, traces_ui},
};

/// Height at which the list of layers starts to scroll.
const LAYER_LIST_HEIGHT: f32 = 200.0;
/// Least height of the 3D drawing. The column scrolls where there is no room for it.
const PREVIEW_HEIGHT: f32 = 280.0;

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
    selected_layer: Option<usize>,
    preset_picker: PresetPicker,
    /// The 3D drawing of a piece of the line.
    preview3d: DesignPreview3d<LineKind>,
    /// The line that `preview3d` has.
    drawn: Option<LineConfig>,
    /// The size being edited or pointed at, which `preview3d` shows.
    spotlight: Spotlight<LineSize>,
}

/// What the cross-section of a preset shows of `line`.
fn diagram_overlay(line: &LineConfig) -> DiagramOverlay {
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
        hatched_layers: line.stackup.copper_indices().into_iter().filter(|&i| line.hatch_of(i).is_some()).collect(),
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

impl LineDesigner {
    /// The left column: the board, the kind of line, and its drawing.
    pub fn stackup_column(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        // In a narrow window, the tables need the width more. The least has room for the buttons over the drawing
        let width = (0.3 * ui.available_width()).clamp(428.0, 480.0);
        ui::Split::designer_left("line:stackup").default_size(width).show(ui, |ui| {
            let height = ui.available_height();
            ui::panel_stack(ui, "line:stackup_scroll", |ui| {
                let top = ui.cursor().top();
                ui::title_bar(ui, "Stackup", |ui| ui::numbers_button(ui, &mut self.preview3d.settings.numeric));
                ui::panel_body(ui, |ui| {
                    self.preset_ui(ui, line);
                    ui.add_space(4.0);
                    self.topology_ui(ui, line);
                    ui.add_space(6.0);
                    self.layers_ui(ui, line);
                    line.fit_hatches();
                    ui.add_space(8.0);
                    // The rest of the column, less the padding below it
                    let rest = height - (ui.cursor().top() - top) - f32::from(theme::PANEL_PADDING);
                    self.preview_ui(ui, line, rest.max(PREVIEW_HEIGHT));
                });
            });
        });
    }

    /// The piece of the line in 3D. A click selects a layer.
    fn preview_ui(&mut self, ui: &mut egui::Ui, line: &LineConfig, height: f32) {
        let view = &mut self.preview3d;
        if self.drawn.as_ref() != Some(line) {
            view.set_preview(Line3d(line.clone()).preview());
            self.drawn = Some(line.clone());
        }
        // As of the last frame, as the fields come after this
        view.set_editing(self.spotlight.editing);
        view.pointed = self.spotlight.pointed;
        view.selected_layer = self.selected_layer;
        let size = egui::vec2(ui.available_width().max(180.0), height);
        let (response, _) = view.show(ui, size, self.unit);
        if response.clicked() {
            self.selected_layer = response.interact_pointer_pos().and_then(|at| view.layer_at(at));
        }
        if let Some(layer) = response.hover_pos().and_then(|at| view.layer_at(at)) {
            response.on_hover_ui_at_pointer(|ui| layer_tooltip(ui, &line.stackup, layer, self.unit));
        }
    }

    fn preset_ui(&mut self, ui: &mut egui::Ui, line: &mut LineConfig) {
        let picked = self.preset_picker.show(
            ui,
            "line",
            &preset_name(line),
            LineConfig::presets,
            |preset| &preset.label,
            |ui, rect, preset| {
                paint_stackup_diagram(ui, rect, &preset.stackup, &diagram_overlay(preset));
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
        let combo = egui::ComboBox::from_id_salt("line:topology")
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
        combo.response.accessible_name("Single-ended or differential").on_hover_text(
            "One trace that carries the signal alone, or a pair of traces that carry it as the difference between them",
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let mut has_guard = line.coplanar_guard.is_some();
            let help = "Ground copper on both sides of the traces, on the same layer. It lowers the impedance, and its \
                        sizes get a panel below the traces.";
            if ui::checkbox(ui, &mut has_guard, "Coplanar guard").on_hover_text(help).changed() {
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
            let label = ui.weak("Layer of the trace:").id;
            let current = line.active_signal_layer().map_or("(none)", |layer| layer.name.as_str());
            let combo = egui::ComboBox::from_id_salt("line:signal_layer").selected_text(current).show_ui(ui, |ui| {
                for i in signals {
                    let name = format!("L{i}: {}", line.stackup.layers[i].name);
                    if ui.selectable_value(&mut line.signal_layer_index, i, name).changed() {
                        self.selected_layer = Some(i);
                    }
                }
            });
            combo.response.labelled_by(label);
        });
    }

    /// The panels of the middle column. Returns the size whose search button was clicked.
    pub fn parameter_panels(
        &mut self,
        ui: &mut egui::Ui,
        line: &mut LineConfig,
        searching: Searching,
    ) -> Option<LineParam> {
        let mut fields = Fields { unit: self.unit, searching, clicked: None, spotlight: Spotlight::default() };
        let selected = &mut self.selected_layer;
        traces_ui(ui, line, &mut self.unit, selected, &mut fields);
        guard_ui(ui, line, &mut fields);
        copper_ui(ui, line, selected, &mut fields);
        hatches_ui(ui, line, selected, &mut fields);
        dielectrics_ui(ui, line, selected, &mut fields);
        mesher_2d_panel(ui, "line:mesher_2d", "2D Mesher", self.unit, mesher_2d_fields(&mut line.settings_2d));

        let is_same = |a: &Spotlight<LineSize>, b: &Spotlight<LineSize>| (a.editing, a.pointed) == (b.editing, b.pointed);
        if !is_same(&self.spotlight, &fields.spotlight) {
            // The drawing of the board comes before this, so it follows in the next frame
            ui.ctx().request_repaint();
        }
        self.spotlight = fields.spotlight;
        fields.clicked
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

#[cfg(test)]
mod tests;
