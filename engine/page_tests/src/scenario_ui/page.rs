//! The scenario workbench's tabs, menus and toolbar, and its plots and mesh-comparison tabs.

use ec_fdtd_scenarios::ScenarioId;
use visualiser_ui::{
    driver::WorkbenchPage,
    ui::{self, Actions, Dock, PlotItem, TabId, TabSpec, Tone},
};

use super::{FOCUSED_TAB, MESH_TAB, PLOTS_TAB, SUITE_TAB, ScenarioDriver, ScenarioRunState};
use crate::mesh_comparison::{self, MeshRow};
use crate::report_view;

impl WorkbenchPage for ScenarioDriver {
    fn take_focus_requests(&mut self) -> Vec<TabId> {
        std::mem::take(&mut self.pending_focus)
    }

    fn tabs(&self) -> Vec<TabSpec> {
        let mut tabs = vec![
            TabSpec::new(SUITE_TAB, "Test Suite", Dock::Left),
            TabSpec::new(FOCUSED_TAB, "Focused Test", Dock::Right),
            TabSpec::new(PLOTS_TAB, "Live Plots", Dock::Bottom),
        ];
        if mesh_comparison::is_mesh_scenario(self.selected_id) {
            tabs.push(TabSpec::new(MESH_TAB, "📊 Mesh comparison", Dock::Bottom));
        }
        tabs
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        match id {
            SUITE_TAB => self.render_suite_overview(ui),
            FOCUSED_TAB => self.render_focused_test(ui),
            PLOTS_TAB => self.render_plots(ui),
            MESH_TAB => self.render_mesh_comparison(ui),
            _ => {}
        }
    }

    fn menu_ui(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) {
        ui.menu_button("Scenarios", |ui| {
            if self.is_suite_running() {
                if ui.button("⏹ Stop Running Suite").clicked() {
                    self.stop_suite();
                    ui.close();
                }
            } else if ui
                .button(format!("▶ Run All {} Tests", ScenarioId::ALL.len()))
                .clicked()
            {
                self.start_run_all();
                ui.close();
            }
            if ui.button("Show Test Suite").clicked() {
                self.pending_focus.push(SUITE_TAB);
                ui.close();
            }
            ui.separator();

            let mut last_category = "";
            for id in ScenarioId::ALL {
                let cat = id.category();
                if cat != last_category {
                    if !last_category.is_empty() {
                        ui.separator();
                    }
                    ui.small(cat);
                    last_category = cat;
                }
                let badge = match self.record_for(id).state {
                    ScenarioRunState::Passed => "[PASS] ",
                    ScenarioRunState::Failed | ScenarioRunState::Error(_) => "[FAIL] ",
                    ScenarioRunState::Running { .. } => "[RUN] ",
                    _ => "",
                };
                if ui
                    .selectable_label(self.selected_id == id, format!("{badge}{}", id.label()))
                    .clicked()
                {
                    let _ = self.focus_scenario(id);
                    ui.close();
                }
            }
        });
    }

    fn toolbar_ui(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) {
        ui.separator();
        if let Some((idx, total, _)) = self.suite_progress() {
            if ui::tone_button(ui, Tone::Warn, format!("⏹ Stop Suite ({idx}/{total})")).clicked()
            {
                self.stop_suite();
            }
        } else if ui::tone_button(ui, Tone::Pass, "▶ Run All Tests")
            .on_hover_text(format!(
                "Run all {} built-in RF & physics validation scenarios sequentially",
                ScenarioId::ALL.len()
            ))
            .clicked()
        {
            self.start_run_all();
            ui.ctx().request_repaint();
        }

        let summary = self.suite_summary();
        let (pill_text, pill_tone) = if summary.failed > 0 {
            (
                format!("Suite: {} PASS · {} FAIL", summary.passed, summary.failed),
                Tone::Fail,
            )
        } else if summary.passed == summary.total {
            (
                format!("Suite: {}/{} PASS", summary.passed, summary.total),
                Tone::Pass,
            )
        } else if summary.passed > 0 || summary.running > 0 {
            (
                format!("Suite: {}/{} PASS", summary.passed, summary.total),
                Tone::Warn,
            )
        } else {
            (format!("Suite: 0/{} run", summary.total), Tone::Neutral)
        };
        if ui
            .button(ui::tone_text(ui, pill_tone, pill_text))
            .on_hover_text("Show the test suite summary of all tests")
            .clicked()
        {
            self.pending_focus.push(SUITE_TAB);
        }
    }
}

impl ScenarioDriver {
    /// The selected scenario's live cartesian and polar plots.
    pub(super) fn render_plots(&mut self, ui: &mut egui::Ui) {
        let n_cartesian = self.last_report.plots.len();
        let total_plots = n_cartesian + self.last_polar_plots.len();
        if self.selected_plot_idx >= total_plots {
            self.selected_plot_idx = 0;
        }

        ui.horizontal(|ui| {
            ui.strong(self.selected_id.label());
            ui.separator();
            let titles = self.last_report.plots.iter().map(|p| p.title.as_str());
            let polar_titles = self.last_polar_plots.iter().map(|p| p.title.as_str());
            ui::tab_strip(
                ui,
                titles.chain(polar_titles),
                &mut self.selected_plot_idx,
                true,
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                report_view::overall_badge(ui, &self.last_report);
                ui.weak(format!("{} samples", self.recorded_samples()));
            });
        });
        ui.separator();

        let id_salt = format!("scenario_plot:{:?}", self.selected_id);
        let idx = self.selected_plot_idx;
        if let Some(plot) = self.last_report.plots.get(idx) {
            let plot = report_view::ui_plot(plot);
            ui::plot_view(
                ui,
                id_salt,
                PlotItem::Cartesian(&plot),
                &mut self.polar_plot_state,
            );
        } else if let Some(polar) = idx
            .checked_sub(n_cartesian)
            .and_then(|i| self.last_polar_plots.get(i))
        {
            let polar = report_view::ui_polar_plot(polar);
            ui::plot_view(
                ui,
                id_salt,
                PlotItem::Polar(&polar),
                &mut self.polar_plot_state,
            );
        } else {
            ui.centered_and_justified(|ui| {
                ui.weak(
                    "No plots available yet — press Run All Tests or Start to record probe data.",
                );
            });
        }
    }

    /// The terminated line on every mesh: table, cross-mesh checks and charts.
    pub(super) fn render_mesh_comparison(&mut self, ui: &mut egui::Ui) {
        let rows: Vec<MeshRow<'_>> = self
            .records
            .iter()
            .filter(|r| mesh_comparison::is_mesh_scenario(r.id))
            .map(|r| MeshRow::new(r.id, &r.state, r.mesh_convergence.as_ref()))
            .collect();
        let focus =
            mesh_comparison::render_comparison(ui, &rows, self.selected_id, &mut self.mesh_chart);
        if let Some(id) = focus
            && id != self.selected_id
            && self.focus_scenario(id).is_ok()
        {
            ui.ctx().request_repaint();
        }
    }
}
