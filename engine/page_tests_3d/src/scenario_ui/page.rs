//! The scenario workbench's tabs, menus and toolbar, and its plots and mesh-comparison tabs.

use visualiser_ui::{
    driver::WorkbenchPage,
    ui::{self, Actions, Dock, PlotItem, TabId, TabSpec, ViewSpec, icons},
};

use super::{
    FAMILY_TAB, FOCUSED_TAB, MESH_TAB, PLOTS_TAB, SCENARIOS_VIEW, SUITE_TAB, ScenarioDriver,
};
use crate::mesh_comparison::{self, MeshRow, MeshChart};

impl WorkbenchPage for ScenarioDriver {
    fn has_pcb_layers(&self) -> bool {
        true
    }

    fn take_focus_requests(&mut self) -> Vec<TabId> {
        std::mem::take(&mut self.pending_focus)
    }

    fn views(&self) -> Vec<ViewSpec> {
        vec![
            ViewSpec::new(SCENARIOS_VIEW, icons::ICON_FACT_CHECK, "Scenarios")
                .hover("The validation suite, the focused test, its plots and its family's views"),
        ]
    }

    /// Every tab is in the Scenarios view: the suite and the focused test either side, and the
    /// plots, the mesh comparison and the family's own tab in the middle.
    fn tabs(&self) -> Vec<TabSpec> {
        let mut tabs = vec![
            TabSpec::new(SUITE_TAB, "Test Suite", Dock::Left),
            TabSpec::new(FOCUSED_TAB, "Focused Test", Dock::Right),
            TabSpec::new(PLOTS_TAB, "Live Plots", Dock::Center),
        ];
        if let Some(title) = self.built.scenario.tab_title() {
            tabs.push(TabSpec::new(FAMILY_TAB, title, Dock::Center));
        }
        if mesh_comparison::is_mesh_scenario(self.selected_id) {
            tabs.push(TabSpec::new(MESH_TAB, "📊 Mesh comparison", Dock::Center));
        }
        tabs.into_iter()
            .map(|t| {
                let t = t.in_view(SCENARIOS_VIEW);
                // What a family draws in its own tab has no panels
                if t.id == FAMILY_TAB { t } else { t.with_panels() }
            })
            .collect()
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        match id {
            SUITE_TAB => self.render_suite_overview(ui),
            FOCUSED_TAB => self.render_focused_test(ui),
            PLOTS_TAB => self.render_plots(ui),
            MESH_TAB => self.render_mesh_comparison(ui),
            FAMILY_TAB => {
                self.built
                    .scenario
                    .tab_ui(ui, &self.built.sim, &mut self.draft_config);
            }
            _ => {}
        }
    }

    fn menu_ui(&mut self, _ui: &mut egui::Ui, _actions: &mut Actions) {}
}

impl ScenarioDriver {
    /// The selected scenario's live cartesian and polar plots.
    pub(super) fn render_plots(&mut self, ui: &mut egui::Ui) {
        let n_cartesian = self.last_report.plots.len();
        let total_plots = n_cartesian + self.last_polar_plots.len();
        if self.selected_plot_idx >= total_plots {
            self.selected_plot_idx = 0;
        }

        let samples = self.recorded_samples();
        ui::page_tabs_sides(
            ui,
            |ui| {
                ui.strong(self.selected_id.label());
                ui.add_space(10.0);
                let titles = self.last_report.plots.iter().map(|p| p.title.as_str());
                let polar_titles = self.last_polar_plots.iter().map(|p| p.title.as_str());
                ui::tab_strip(
                    ui,
                    "scenario_plots_tab_strip",
                    titles.chain(polar_titles),
                    &mut self.selected_plot_idx,
                    true,
                );
            },
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui::overall_badge(ui, self.last_report.metrics.iter().map(|m| m.status));
                ui.weak(format!("{samples} samples"));
            },
        );

        let id_salt = format!("scenario_plot:{:?}", self.selected_id);
        let idx = self.selected_plot_idx;
        if let Some(plot) = self.last_report.plots.get(idx) {
            let plot = PlotItem::Cartesian(plot);
            ui::padded(ui, |ui| ui::plot_view(ui, id_salt, plot, &mut self.polar_plot_state));
        } else if let Some(polar) = idx
            .checked_sub(n_cartesian)
            .and_then(|i| self.last_polar_plots.get(i))
        {
            let plot = PlotItem::Polar(polar);
            ui::padded(ui, |ui| ui::plot_view(ui, id_salt, plot, &mut self.polar_plot_state));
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

        let mut focus = None;
        ui::page_tabs(ui, |ui| {
            ui::tab_strip(
                ui,
                "mesh_comparison_tab_strip",
                ["Table", "Chart"],
                &mut self.selected_mesh_tab_index,
                true,
            );
        });
        match self.selected_mesh_tab_index {
            0 => {
                ui::panel_stack(ui, "mesh_comparison:left", |ui| {
                    ui::panel_body(ui, |ui| {
                        focus = mesh_comparison::render_table(ui, &rows, self.selected_id);
                    });
                    ui::panel(ui, "Checks", |ui| mesh_comparison::render_checks(ui, &rows));
                });
            },
            _ => {
                ui::padded(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.mesh_chart, MeshChart::CellSize, "Z0 vs cell size");
                        ui.selectable_value(&mut self.mesh_chart, MeshChart::Spectrum, "Z0(f) per mesh");
                    });
                    match self.mesh_chart {
                        MeshChart::CellSize => mesh_comparison::render_cell_size_chart(ui, &rows),
                        MeshChart::Spectrum => mesh_comparison::render_spectrum_chart(ui, &rows),
                    }
                });
            },
        }

        if let Some(id) = focus
            && id != self.selected_id
            && self.focus_scenario(id).is_ok()
        {
            ui.ctx().request_repaint();
        }
    }
}
