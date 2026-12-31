//! Which layers and objects of the board are shown.

use egui::{Sense, Vec2};
use visualiser_ui::ui::{self, Tone};

use super::{PageSubTab, PcbImportPage, count, draw::layer_color};
use pcb_import::{FeatureRole, MissingPart, Polarity};

impl PcbImportPage {
    pub(super) fn layers_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Copper Layers");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("All").clicked() {
                    self.canvas.layer_visible.fill(true);
                    self.canvas.preview3d.invalidate();
                }
                if ui.small_button("None").clicked() {
                    self.canvas.layer_visible.fill(false);
                    self.canvas.preview3d.invalidate();
                }
            });
        });
        ui.add_space(2.0);

        let mut solo_idx: Option<usize> = None;
        for (idx, layer) in self.board.layers.iter().enumerate() {
            let n_traces = layer
                .features
                .iter()
                .filter(|f| f.polarity == Polarity::Dark && f.role == FeatureRole::Trace)
                .count();
            let n_pads = layer
                .features
                .iter()
                .filter(|f| f.polarity == Polarity::Dark && f.role == FeatureRole::Pad)
                .count();
            let n_pours = layer
                .features
                .iter()
                .filter(|f| f.polarity == Polarity::Dark && f.role == FeatureRole::Pour)
                .count();

            if let Some(v) = self.canvas.layer_visible.get_mut(idx) {
                ui.horizontal(|ui| {
                    let is_shown = ui::checkbox(ui, v, "");
                    // Its name is after the colour, where a screen reader doesn't find it
                    is_shown.widget_info(|| {
                        egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), *v, &layer.name)
                    });
                    if is_shown.changed() {
                        self.canvas.preview3d.invalidate();
                    }
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    let theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());
                    ui.painter().rect_filled(rect, 2.0, layer_color(theme, idx));
                    ui.strong(&layer.name);
                    let missing = MissingPart::CopperLayer { stackup_row: layer.stackup_row };
                    let problem = self.board.import_problems.iter().find(|p| p.missing == missing);
                    if let Some(problem) = problem {
                        ui::tone_label(ui, Tone::Warn, "missing").on_hover_text(problem.to_string());
                    } else {
                        ui.weak(format!("{n_traces}t · {n_pads}p · {n_pours}z")).on_hover_text(format!(
                            "{}, {} and {} on this layer",
                            count(n_traces, "trace"),
                            count(n_pads, "pad"),
                            count(n_pours, "copper pour")
                        ));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("S")
                            .accessible_name(format!("Solo {}", layer.name))
                            .on_hover_text("Solo: show this copper layer alone")
                            .clicked()
                        {
                            solo_idx = Some(idx);
                        }
                    });
                });
            }
        }
        if let Some(s) = solo_idx {
            for (i, v) in self.canvas.layer_visible.iter_mut().enumerate() {
                *v = i == s;
            }
            self.canvas.preview3d.invalidate();
        }

        ui.add_space(12.0);
        ui.strong("Objects & Display");
        ui.add_space(2.0);

        let pth_count = self.board.drills.iter().filter(|d| d.plated).count();
        let npth_count = self.board.drills.len() - pth_count;
        if ui::checkbox(ui, &mut self.canvas.show_pth_drills, format!("PTH Drills / Vias ({pth_count})"))
            .changed()
        {
            self.canvas.preview3d.invalidate();
        }
        if ui::checkbox(ui, &mut self.canvas.show_npth_drills, format!("NPTH Holes ({npth_count})"))
            .changed()
        {
            self.canvas.preview3d.invalidate();
        }
        ui::checkbox(ui, &mut self.canvas.show_outline, "Board Outline (Edge.Cuts)");
        if ui::checkbox(ui, &mut self.canvas.fill_pours, "Fill Copper Pours").changed() {
            self.canvas.preview3d.invalidate();
        }
        ui::checkbox(ui, &mut self.canvas.show_pad_labels, "Component Pad Labels (J1:2)");
        if self.sub_tab == PageSubTab::Impedance {
            ui::checkbox(ui, &mut self.highlight_trace, "Highlight Chosen Trace")
                .on_hover_text("Dims the rest of the board, and hides the labels of other pads.");
            ui::checkbox(ui, &mut self.show_impedance_labels, "Impedance Labels")
                .on_hover_text("One for each section, where there is room. Zoom in for more.");
        }
        ui::checkbox(ui, &mut self.canvas.flip_bottom, "Flip View (Bottom Side)");

        if let Some((bmin, bmax)) = self.board.bounds_m() {
            ui.add_space(6.0);
            ui.separator();
            ui.weak(format!(
                "Board size: {:.2} × {:.2} mm",
                (bmax[0] - bmin[0]) * 1e3,
                (bmax[1] - bmin[1]) * 1e3
            ));
        }
    }
}
