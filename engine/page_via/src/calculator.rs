//! The Calculator: the design, and the results of both solvers in one table.

use electrostatic_2d_ui::{Mesher2dFields, mesher_2d_panel};
use via_25d::Via25dConfig;
use via_design::{ViaConfig, ui::{
    geometry::geometry_rows,
    measurements::{compared_readings_ui, solver_color},
    readout_rows_ui,
    tdr_view::{TdrLine, tdr_panel},
}};
use visualiser_ui::ui::{self, LengthSetting, Mesher3dFields, Tone, icon_text, icons};

use crate::{
    Tab, ViaPage,
    status::{Fit, Status},
};

fn mesher_2d_fields(config: &mut Via25dConfig) -> Mesher2dFields<'_> {
    Mesher2dFields {
        resolution_m: &mut config.resolution_2d_m,
        resolution_range_m: 5.0e-6..=100.0e-6,
        max_cell_m: &mut config.max_cell_2d_m,
        largest_max_cell_m: 1.0e-3,
        max_ratio: &mut config.max_ratio_2d,
        domain: Vec::new(),
    }
}

/// What the shared mesher form edits.
fn mesher_3d_fields(config: &mut ViaConfig) -> Mesher3dFields<'_> {
    Mesher3dFields {
        resolution_m: &mut config.resolution_m,
        resolution_range_m: 0.025e-3..=0.4e-3,
        presets_m: &ViaConfig::SWEEP_M,
        min_z_step_m: Some(&mut config.min_z_step_m),
        f_max_hz: Some(&mut config.f_max_hz),
        domain: vec![
            LengthSetting {
                label: "Board width",
                help: "Width of the board across the traces. It must hold the via and its return vias.",
                value_m: &mut config.board_width_m,
                range_m: 1.0e-3..=30.0e-3,
            },
            LengthSetting {
                label: "Past the ports",
                help: "Board between each port and the absorbing layer, along the traces.",
                value_m: &mut config.port_margin_m,
                range_m: 0.2e-3..=10.0e-3,
            },
            LengthSetting {
                label: "Air above/below",
                help: "Air between the board and the absorbing layers.",
                value_m: &mut config.air_padding_m,
                range_m: 0.2e-3..=20.0e-3,
            },
        ],
        pml_cells: &mut [],
    }
}

impl ViaPage {
    pub(crate) fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.designer.stackup_column(ui, "via:stackup", &mut self.design.via);
        // Wider than with one solver, for the second column of numbers
        ui::Split::designer_right("via:results").default_size(384.0).show(ui, |ui| self.results_ui(ui));
        ui::main_area(ui, |ui| {
            ui::panel_stack(ui, "via:params_scroll", |ui| {
                let (searched, can_search) = self.inline_search();
                let edit = self.designer.parameter_panels(ui, &mut self.design.via, searched, can_search);
                if let Some(param) = edit.search_param {
                    self.search_param(&ui.ctx().clone(), param);
                }
                self.solver_panels_ui(ui);
            });
        });
    }

    fn solver_panels_ui(&mut self, ui: &mut egui::Ui) {
        let unit = self.designer.unit;
        ui::foldable_panel(ui, "via:signal", "Signal", false, |ui| {
            let help = "Highest frequency of the pulse and of the S-parameters, for both solvers";
            let mut f_ghz = self.design.via.f_max_hz * 1e-9;
            let field = egui::DragValue::new(&mut f_ghz).speed(0.5).range(5.0..=100.0).suffix(" GHz");
            let row = |ui: &mut egui::Ui| ui::number_row(ui, "Max frequency", help, false, field);
            if ui::SettingGrid::new(ui).cell(ui, row).changed() {
                self.design.via.f_max_hz = f_ghz * 1e9;
            }
        });
        // 2.5D follows the fields, so none of them is ever waiting
        let mut solved = self.design.clone();
        let solved = Some(mesher_2d_fields(&mut solved));
        mesher_2d_panel(ui, "via:mesher_2d", "2.5D Mesher", unit, mesher_2d_fields(&mut self.design), solved);
        ui::foldable_panel(ui, "via:mesher_3d", "3D Mesher", false, |ui| {
            let fields = Mesher3dFields { f_max_hz: None, ..mesher_3d_fields(&mut self.design.via) };
            ui::mesher_3d_form(ui, unit, fields, None);
            if let Some(shell) = &mut self.fdtd {
                ui.add_space(4.0);
                ui.separator();
                let help = "Records how long each part of a run takes, for the Profiler tab.";
                ui::setting_row(ui, "Profile runs", help, |ui| {
                    ui::checkbox(ui, shell.driver_mut().profile_runs_mut(), "")
                });
            }
        });
    }

    /// The impedance and its plot come first, so that only the facts below them need scrolling in a low window.
    fn results_ui(&mut self, ui: &mut egui::Ui) {
        let status = self.status(ui.input(|i| i.time));
        let column_height = ui.available_height();
        ui::panel_stack(ui, "via:results_scroll", |ui| {
            let top = ui.cursor().top();
            ui::title_bar(ui, "Impedance", |ui| {
                let (tone, text) = status.chip();
                ui::tone_chip(ui, tone, text);
            });
            ui::panel_body(ui, |ui| self.impedance_ui(ui, &status));
            let room = column_height - (ui.cursor().top() - top);
            self.tdr_ui(ui, &status, room);
            ui::panel(ui, "Geometry", |ui| {
                readout_rows_ui(ui, &geometry_rows(&self.design.via, self.designer.unit));
            });
        });
    }

    /// The TDR of both solvers, once there is one.
    fn tdr_ui(&mut self, ui: &mut egui::Ui, status: &Status, room: f32) {
        let dark = ui.visuals().dark_mode;
        let runs = [self.cuts_run(status), self.fdtd_run()].into_iter().flatten();
        let lines: Vec<_> = runs
            .filter_map(|run| {
                Some(TdrLine {
                    name: run.name(),
                    tdr: run.run.tdr?,
                    color: solver_color(run.run.solver, run.is_current, dark),
                    width: 2.0,
                })
            })
            .collect();
        if !lines.is_empty() && tdr_panel(ui, "via:tdr", &lines, self.design.via.port_ohms, room) {
            self.show(Tab::Measurements);
        }
    }

    fn impedance_ui(&mut self, ui: &mut egui::Ui, status: &Status) {
        let design = &mut self.design.via;
        let label = if design.is_differential() { "Zdiff target" } else { "Z0 target" };
        ui::setting_row(ui, label, "Impedance of the ports, and of traces with an automatic width", |ui| {
            let mut target = design.port_ohms;
            let field = egui::DragValue::new(&mut target).speed(0.5).range(10.0..=300.0).suffix(" Ω");
            let response = ui.add(field);
            if response.changed() {
                design.set_target_ohms(target);
            }
            response
        });
        ui.add_space(8.0);
        compared_readings_ui(ui, &self.design.via, [self.cuts_run(status), self.fdtd_run()]);

        let warn = Tone::Warn.in_ui(ui);
        let fail = Tone::Fail.in_ui(ui);
        if status.fdtd == Fit::Outdated
            && let Some(changes) = self.changes_since_3d()
        {
            ui.add_space(4.0);
            ui.colored_label(warn, format!("3D is of the design before: {changes}"));
        }
        if let Some((name, _)) = self.searches_3d.run_of(&self.design.via) {
            ui.add_space(4.0);
            ui.weak(format!("3D is from {name}"));
        }
        if let Some((tone, text)) = self.inline_search_outcome() {
            ui.add_space(4.0);
            ui.colored_label(tone.in_ui(ui), text);
        }
        let validation = self.design.validate();
        let failed = [validation.as_ref().err().map(String::as_str), self.cuts.error(), self.error_3d()];
        for why in failed.into_iter().flatten() {
            ui.add_space(4.0);
            ui.colored_label(fail, why);
        }
        if status.cuts == Fit::Current {
            for caveat in self.cuts.results().iter().flat_map(|r| &r.caveats) {
                ui.add_space(4.0);
                ui.colored_label(warn, icon_text(icons::ICON_WARNING, format!("2.5D: {caveat}")));
            }
        }
        ui.add_space(8.0);
        self.run_buttons_ui(ui, status, &validation);
    }

    fn run_buttons_ui(&mut self, ui: &mut egui::Ui, status: &Status, validation: &Result<(), String>) {
        let is_paused = status.going.is_some_and(|going| going.is_paused);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
            if status.going.is_some() && ui::cancel_button(ui, "Cancel 3D").clicked() {
                self.cancel_3d();
            }
            if status.going.is_none() || is_paused {
                let button = ui::filled_button(icon_text(
                    icons::ICON_PLAY_ARROW,
                    if is_paused { "Continue 3D" } else { "Run 3D" },
                ));
                let mut response = ui
                    .add_enabled(validation.is_ok(), button)
                    .on_hover_text("Simulate the design as it is now in 3D. It goes on while you look at other tabs.");
                if let Err(why) = validation {
                    response = response.on_disabled_hover_text(why);
                }
                if response.clicked() {
                    self.run_3d();
                    ui.ctx().request_repaint();
                }
            }
            if status.fdtd == Fit::Outdated {
                let hover = "Go back to the design that the 3D results are of";
                if ui.button("Restore design").on_hover_text(hover).clicked() {
                    self.restore_design();
                }
            } else if status.going.is_none() {
                ui.weak(format!("Cells of {}", self.designer.unit.format(self.design.via.resolution_m)));
            }
        });
    }
}
