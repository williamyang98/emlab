//! Script-driven zero-copy [`SimulationDriver`] for external hosts (e.g. Python/NumPy scripts
//! and `asyncio` apps) that keep ownership of their [`ec_fdtd_3d::simulation::Simulation`]
//! instances while displaying live 3D/2D GPU fields, pass/fail metrics, suite summaries, and
//! `egui_plot` charts in a single native window.

use std::collections::VecDeque;

use ec_fdtd_scenarios::report::{MetricStatus, ScenarioReport};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

use crate::{
    driver::{DriverStatus, SimulationDriver},
    ec_fdtd_3d_viewer::GridComponents,
    scenario_ui::{PanelViewMode, render_metrics_table, render_overall_badge},
};

/// Status badge for a scripted test row inside [`ScriptedDriver`]'s Suite Overview.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScriptedItemStatus {
    #[default]
    NotRun,
    Running,
    Passed,
    Failed,
}

impl ScriptedItemStatus {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "not_run" | "idle" | "pending" | "queued" => Ok(Self::NotRun),
            "running" | "run" => Ok(Self::Running),
            "pass" | "passed" | "ok" => Ok(Self::Passed),
            "fail" | "failed" | "error" => Ok(Self::Failed),
            other => Err(format!(
                "Invalid suite item status '{other}'; expected 'not_run', 'running', 'passed', or 'failed'"
            )),
        }
    }
}

/// One test entry displayed in [`ScriptedDriver`]'s Suite Overview panel.
#[derive(Clone)]
pub struct ScriptedSuiteItem {
    pub name: String,
    pub status: ScriptedItemStatus,
    pub summary: String,
    pub report: Option<ScenarioReport>,
    pub components: Option<GridComponents>,
    pub pml_enabled: bool,
    pub suggested_z: usize,
    pub step: usize,
}

/// Zero-copy [`SimulationDriver`] controlled imperatively from an external script (Rust or Python).
///
/// Holds cloned `wgpu::Buffer` handles (`GridComponents`) rather than owning or borrowing a
/// [`ec_fdtd_3d::simulation::Simulation`], so the script can step simulations, swap grids across
/// tests in the same window, and push live metrics/`egui_plot` series without borrow conflicts.
pub struct ScriptedDriver {
    title: String,
    components: GridComponents,
    pml_enabled: bool,
    suggested_z: usize,
    current_step: usize,
    report: ScenarioReport,
    suite_items: Vec<ScriptedSuiteItem>,
    panel_mode: PanelViewMode,
    selected_plot_idx: usize,
    grid_rebind_needed: bool,
    pending_actions: VecDeque<String>,
}

impl ScriptedDriver {
    pub fn new(
        title: impl Into<String>,
        components: GridComponents,
        pml_enabled: bool,
        suggested_z: usize,
        current_step: usize,
    ) -> Self {
        let max_z = components.grid_size.z.saturating_sub(1);
        Self {
            title: title.into(),
            components,
            pml_enabled,
            suggested_z: suggested_z.min(max_z),
            current_step,
            report: ScenarioReport::default(),
            suite_items: Vec::new(),
            panel_mode: PanelViewMode::FocusedTest,
            selected_plot_idx: 0,
            grid_rebind_needed: false,
            pending_actions: VecDeque::new(),
        }
    }

    /// Swaps the active GPU grid displayed by the 3D/2D viewers zero-copy in the same window.
    pub fn set_simulation_view(
        &mut self,
        components: GridComponents,
        title: Option<String>,
        pml_enabled: bool,
        suggested_z: Option<usize>,
        current_step: usize,
    ) {
        let max_z = components.grid_size.z.saturating_sub(1);
        self.suggested_z = suggested_z.unwrap_or(components.grid_size.z / 2).min(max_z);
        self.components = components;
        self.pml_enabled = pml_enabled;
        self.current_step = current_step;
        if let Some(t) = title {
            self.title = t;
        }
        self.grid_rebind_needed = true;
    }

    pub fn set_title(&mut self, title: impl Into<String>) {
        self.title = title.into();
    }

    pub fn set_step(&mut self, step: usize) {
        self.current_step = step;
    }

    pub fn set_report(&mut self, report: ScenarioReport) {
        self.report = report;
        if self.selected_plot_idx >= self.report.plots.len() {
            self.selected_plot_idx = 0;
        }
    }

    pub fn report(&self) -> &ScenarioReport {
        &self.report
    }

    pub fn set_suite_items(&mut self, items: Vec<ScriptedSuiteItem>) {
        let was_empty = self.suite_items.is_empty();
        self.suite_items = items;
        if was_empty && !self.suite_items.is_empty() {
            self.panel_mode = PanelViewMode::SuiteOverview;
        }
    }

    pub fn set_panel_mode(&mut self, mode: PanelViewMode) {
        self.panel_mode = mode;
    }

    /// Pops the next UI action triggered by the user (e.g. `"run_all"`, `"focus:<test_name>"`).
    pub fn take_action(&mut self) -> Option<String> {
        self.pending_actions.pop_front()
    }

    fn suite_counts(&self) -> (usize, usize, usize) {
        let mut passed = 0usize;
        let mut failed = 0usize;
        for item in &self.suite_items {
            match item.status {
                ScriptedItemStatus::Passed => passed += 1,
                ScriptedItemStatus::Failed => failed += 1,
                _ => {}
            }
        }
        (passed, failed, self.suite_items.len())
    }

    fn focus_suite_item(&mut self, index: usize) -> bool {
        let Some(item) = self.suite_items.get(index).cloned() else {
            return false;
        };
        let mut grid_changed = false;
        self.title = item.name.clone();
        self.current_step = item.step;
        if let Some(report) = item.report {
            self.set_report(report);
        }
        if let Some(components) = item.components {
            self.set_simulation_view(
                components,
                Some(item.name.clone()),
                item.pml_enabled,
                Some(item.suggested_z),
                item.step,
            );
            grid_changed = true;
        }
        self.panel_mode = PanelViewMode::FocusedTest;
        self.pending_actions
            .push_back(format!("focus:{}", item.name));
        grid_changed
    }
}

impl SimulationDriver for ScriptedDriver {
    fn grid_components(&self) -> GridComponents {
        self.components.clone()
    }

    fn status(&self) -> DriverStatus {
        DriverStatus {
            title: self.title.clone(),
            current_step: self.current_step,
            is_running: false,
            pml_enabled: self.pml_enabled,
            grid_size: self.components.grid_size,
            can_step: false,
            can_reset: false,
            last_error: None,
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.suggested_z
    }

    fn set_running(&mut self, _running: bool) {}
    fn step(&mut self, _steps: usize) {}
    fn reset(&mut self) {}

    fn take_grid_rebind(&mut self) -> bool {
        std::mem::take(&mut self.grid_rebind_needed)
    }

    fn has_side_panel(&self) -> bool {
        true
    }

    fn side_panel_title(&self) -> &str {
        if self.suite_items.is_empty() {
            "Report & Info"
        } else {
            "Suite & Report"
        }
    }

    fn has_bottom_panel(&self) -> bool {
        !self.report.plots.is_empty()
    }

    fn bottom_panel_title(&self) -> &str {
        "Plots"
    }

    fn render_menu_items(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        ui.menu_button("Script", |ui| {
            if !self.suite_items.is_empty() {
                if ui.button("▶ Run All").clicked() {
                    self.pending_actions.push_back("run_all".to_owned());
                    self.panel_mode = PanelViewMode::SuiteOverview;
                    *show_side_panel = true;
                    ui.close();
                }
                if ui.button("Show Suite Overview").clicked() {
                    self.panel_mode = PanelViewMode::SuiteOverview;
                    *show_side_panel = true;
                    ui.close();
                }
                ui.separator();
            }
            ui.checkbox(show_side_panel, "Show Report Panel");
        });
    }

    fn render_toolbar_actions(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        if self.suite_items.is_empty() {
            return;
        }
        ui.separator();
        if ui
            .button(
                egui::RichText::new("▶ Run All")
                    .color(egui::Color32::from_rgb(80, 210, 115))
                    .strong(),
            )
            .clicked()
        {
            self.pending_actions.push_back("run_all".to_owned());
            self.panel_mode = PanelViewMode::SuiteOverview;
            *show_side_panel = true;
        }

        let (passed, failed, total) = self.suite_counts();
        let (text, color) = if failed > 0 {
            (
                format!("Suite: {passed} PASS · {failed} FAIL"),
                egui::Color32::from_rgb(235, 85, 85),
            )
        } else if passed == total && total > 0 {
            (
                format!("Suite: {passed}/{total} PASS"),
                egui::Color32::from_rgb(65, 200, 95),
            )
        } else {
            (
                format!("Suite: {passed}/{total} PASS"),
                egui::Color32::from_rgb(220, 175, 55),
            )
        };
        if ui
            .add(egui::Button::new(egui::RichText::new(text).color(color)))
            .clicked()
        {
            self.panel_mode = PanelViewMode::SuiteOverview;
            *show_side_panel = true;
        }
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        if !self.suite_items.is_empty() {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.panel_mode,
                    PanelViewMode::SuiteOverview,
                    "Suite Overview",
                );
                ui.selectable_value(
                    &mut self.panel_mode,
                    PanelViewMode::FocusedTest,
                    "Focused Test",
                );
            });
            ui.separator();
        } else {
            self.panel_mode = PanelViewMode::FocusedTest;
        }

        match self.panel_mode {
            PanelViewMode::SuiteOverview => self.render_suite_overview(ui),
            PanelViewMode::FocusedTest => {
                self.render_focused_report(ui);
                false
            }
        }
    }

    fn render_bottom_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong(format!("Live Plots — {}", self.title));
            ui.separator();
            for (idx, plot) in self.report.plots.iter().enumerate() {
                ui.selectable_value(&mut self.selected_plot_idx, idx, &plot.title);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                render_overall_badge(ui, &self.report);
            });
        });
        ui.separator();

        if let Some(plot_data) = self.report.plots.get(self.selected_plot_idx) {
            let plot_id = format!("scripted_plot:{}:{}", self.title, self.selected_plot_idx);
            Plot::new(plot_id)
                .legend(Legend::default())
                .x_axis_label(&plot_data.x_label)
                .y_axis_label(&plot_data.y_label)
                .show(ui, |plot_ui| {
                    for series in &plot_data.series {
                        let mut line =
                            Line::new(&series.name, PlotPoints::from(series.points.clone()));
                        if series.dashed {
                            line = line.style(LineStyle::dashed_dense());
                        }
                        plot_ui.line(line);
                    }
                });
        }
    }
}

impl ScriptedDriver {
    fn render_suite_overview(&mut self, ui: &mut egui::Ui) -> bool {
        let (passed, failed, total) = self.suite_counts();
        let completed = passed + failed;
        let frac = (completed as f32 / total.max(1) as f32).clamp(0.0, 1.0);
        let any_running = self
            .suite_items
            .iter()
            .any(|i| i.status == ScriptedItemStatus::Running);

        ui.add(
            egui::ProgressBar::new(frac)
                .text(format!(
                    "{completed} / {total} completed ({passed} pass, {failed} fail)"
                ))
                .animate(any_running),
        );
        ui.add_space(4.0);

        let mut focus_idx: Option<usize> = None;

        egui::ScrollArea::vertical()
            .id_salt("scripted_driver:suite_scroll")
            .show(ui, |ui| {
                for (idx, item) in self.suite_items.iter().enumerate() {
                    let is_active = item.name == self.title;
                    let mut frame =
                        egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(6));
                    if is_active {
                        frame = frame.stroke(egui::Stroke::new(
                            1.2,
                            egui::Color32::from_rgb(100, 170, 255),
                        ));
                    }

                    frame.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (badge, color) = match item.status {
                                ScriptedItemStatus::Passed => {
                                    ("● PASS", egui::Color32::from_rgb(65, 200, 95))
                                }
                                ScriptedItemStatus::Failed => {
                                    ("● FAIL", egui::Color32::from_rgb(235, 80, 80))
                                }
                                ScriptedItemStatus::Running => {
                                    ("▶ RUN", egui::Color32::from_rgb(80, 175, 255))
                                }
                                ScriptedItemStatus::NotRun => ("— IDLE", egui::Color32::GRAY),
                            };
                            ui.colored_label(color, egui::RichText::new(badge).strong());
                            if ui
                                .add(
                                    egui::Button::new(egui::RichText::new(&item.name).strong())
                                        .frame(false),
                                )
                                .clicked()
                            {
                                focus_idx = Some(idx);
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Focus →").clicked() {
                                        focus_idx = Some(idx);
                                    }
                                    if let Some(rep) = &item.report
                                        && !rep.metrics.is_empty()
                                    {
                                        let p = rep
                                            .metrics
                                            .iter()
                                            .filter(|m| m.status == MetricStatus::Pass)
                                            .count();
                                        ui.weak(format!("{p}/{}", rep.metrics.len()));
                                    }
                                },
                            );
                        });

                        if !item.summary.is_empty() {
                            ui.small(&item.summary);
                        }
                        if let Some(rep) = &item.report {
                            let failed_m: Vec<_> = rep
                                .metrics
                                .iter()
                                .filter(|m| m.status == MetricStatus::Fail)
                                .collect();
                            if !failed_m.is_empty() {
                                for m in failed_m.iter().take(2) {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(235, 95, 95),
                                        format!(
                                            "✗ {}: {} (exp {}, {})",
                                            m.name, m.measured, m.expected, m.error
                                        ),
                                    );
                                }
                            } else if !rep.metrics.is_empty() {
                                let snippet: Vec<String> = rep
                                    .metrics
                                    .iter()
                                    .take(3)
                                    .map(|m| format!("{}: {} ({})", m.name, m.measured, m.error))
                                    .collect();
                                ui.weak(snippet.join("  ·  "));
                            }
                        }
                    });
                }
            });

        if let Some(idx) = focus_idx {
            return self.focus_suite_item(idx);
        }
        false
    }

    fn render_focused_report(&mut self, ui: &mut egui::Ui) {
        if !self.suite_items.is_empty() && ui.button("← Suite Overview").clicked() {
            self.panel_mode = PanelViewMode::SuiteOverview;
            return;
        }
        ui.heading(&self.title);
        ui.separator();

        egui::ScrollArea::vertical()
            .id_salt("scripted_driver:report_scroll")
            .show(ui, |ui| {
                if !self.report.metrics.is_empty() || !self.report.summary.is_empty() {
                    egui::CollapsingHeader::new("Validation Metrics & Errors")
                        .id_salt("scripted_driver:metrics")
                        .default_open(true)
                        .show(ui, |ui| {
                            render_overall_badge(ui, &self.report);
                            if !self.report.summary.is_empty() {
                                ui.small(&self.report.summary);
                            }
                            ui.add_space(4.0);
                            render_metrics_table(ui, &self.report);
                        });
                    ui.add_space(4.0);
                }

                if !self.report.info.is_empty() {
                    egui::CollapsingHeader::new("Setup Information")
                        .id_salt("scripted_driver:info")
                        .default_open(true)
                        .show(ui, |ui| {
                            egui::Grid::new("scripted_driver:info_grid")
                                .num_columns(2)
                                .striped(true)
                                .spacing([8.0, 3.0])
                                .show(ui, |ui| {
                                    for row in &self.report.info {
                                        ui.strong(&row.label);
                                        ui.label(&row.value);
                                        ui.end_row();
                                    }
                                });
                        });
                }
            });
    }
}
