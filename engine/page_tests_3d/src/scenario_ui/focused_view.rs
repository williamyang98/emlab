//! The Focused Test tab: the selected scenario's metrics, setup information and parameters.

use ec_fdtd_scenarios::{StopRule, report::MetricStatus};
use visualiser_ui::{
    driver::SimSource,
    ui::{self, MetricRow, Tone, icons},
};

use super::{MESH_TAB, ScenarioDriver, ScenarioRunState};
use crate::mesh_comparison::{self, MeshRow};


impl ScenarioDriver {
    pub(super) fn render_focused_test(&mut self, ui: &mut egui::Ui) {
        let mut compare_meshes = false;
        let cur = self.built.sim.current_step();
        let dt = self.built.sim.dt();
        let target = self.target_steps().max(1);
        let frac = (cur as f32 / target as f32).clamp(0.0, 1.0);

        // The selected tab is the title of this panel. It stays in view above the others.
        ui::panel_body(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add(ui::filled_button(ui::icon_text(icons::ICON_FAST_FORWARD, "Run to Target")))
                    .clicked()
                {
                    self.stop_suite();
                    if self.is_done() {
                        self.reset();
                    }
                    self.auto_stop_at_target = true;
                    self.is_running = true;
                    self.last_error = None;
                    ui.ctx().request_repaint();
                }
                ui::checkbox(ui, &mut self.auto_stop_at_target, "Auto-stop");
                if ui::checkbox(ui, &mut self.profile_runs, "Profile runs")
                    .on_hover_text("Automatically start and stop the profiler when a scenario runs")
                    .changed()
                    && !self.profile_runs
                {
                    self.profile_session = None;
                }
            });

            ui.add(
                ui::progress_bar(frac)
                    .text(format!("Step {cur} / {target} (target)"))
                    .animate(self.is_running),
            );
            let time_ns = target as f64 * dt * 1e9;
            ui.small(match self.built.stop_rule {
                StopRule::EnergyDecay { decay_db, max_time_s } => format!(
                    "Target: {decay_db:.0} dB of the peak energy left, for at most {:.0} steps (now expected at \
                     {time_ns:.3} ns, dt={:.2} ps)",
                    max_time_s / dt,
                    dt * 1e12,
                ),
                _ => format!("Target: {target} steps ({time_ns:.3} ns, dt={:.2} ps)", dt * 1e12),
            });

            ui.small(self.built.scenario.description());
            ui.add_space(4.0);

            ui.separator();
            if !self.last_report.summary.is_empty() {
                ui.small(&self.last_report.summary);
            }
            // Surface any failed metrics prominently; otherwise show concise key metrics.
            let failed: Vec<_> = self.last_report
                .metrics
                .iter()
                .filter(|m| m.status == MetricStatus::Fail)
                .collect();
            if !failed.is_empty() {
                for m in failed.iter().take(2) {
                    ui.colored_label(
                        Tone::Fail.in_ui(ui),
                        format!(
                            "{} {}: {} (exp {}, {})",
                            icons::ICON_CLOSE.codepoint,
                            m.name, m.measured, m.expected, m.error
                        ),
                    );
                }
            } else if !self.last_report.metrics.is_empty() {
                let snippet: Vec<String> = self.last_report
                    .metrics
                    .iter()
                    .take(3)
                    .map(|m| format!("{}: {} ({})", m.name, m.measured, m.error))
                    .collect();
                ui.weak(snippet.join("  ·  "));
            } else if matches!(
                self.record_for(self.selected_id).state,
                ScenarioRunState::NotRun | ScenarioRunState::Queued
            ) {
                ui.weak(self.selected_id.brief());
            }
        });

        ui::panel_stack(ui, "scenario_driver:side_scroll", |ui| {
            // 1. Live validation metrics & errors
            ui::foldable_panel(ui, "scenario_driver:metrics", "Validation", false, |ui| {
                    ui::overall_badge(ui, self.last_report.metrics.iter().map(|m| m.status));
                    if !self.last_report.summary.is_empty() {
                        ui.small(&self.last_report.summary);
                    }
                    ui.add_space(4.0);
                    if self.last_report.metrics.is_empty() {
                        ui.weak("Press Start to record probes and evaluate metrics.");
                    } else {
                        ui::metrics_table(
                            ui,
                            "scenario_driver:metrics_grid",
                            "Metric",
                            self.last_report.metrics.iter().map(MetricRow::from),
                        );
                    }
                });

            if mesh_comparison::is_mesh_scenario(self.selected_id) {
                ui::foldable_panel(ui, "scenario_driver:mesh_comparison", "Mesh Comparison", false, |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .button(ui::icon_text(icons::ICON_PLAY_ARROW, "Run all meshes"))
                                .on_hover_text("Run every mesh of this line in turn")
                                .clicked()
                            {
                                compare_meshes = true;
                            }
                            if ui
                                .button("📊 Show comparison")
                                .on_hover_text("Table and charts in the bottom panel")
                                .clicked()
                            {
                                self.pending_focus.push(MESH_TAB);
                            }
                        });
                        let rows: Vec<MeshRow<'_>> = self
                            .records
                            .iter()
                            .filter(|r| mesh_comparison::is_mesh_scenario(r.id))
                            .map(|r| MeshRow::new(r.id, &r.state, r.mesh_convergence.as_ref()))
                            .collect();
                        mesh_comparison::render_checks(ui, &rows);
                    });
            }

            // 2. Setup information
            ui::foldable_panel(ui, "scenario_driver:info", "Setup Information", false, |ui| {
                    ui::info_grid(
                        ui,
                        "scenario_driver:info_grid",
                        self.last_report.info.iter().map(|r| (&r.label, &r.value)),
                    );
                });

            // 3. Editable scenario parameters
            ui::folded_panel(ui, "scenario_driver:params", "Setup Parameters", |ui| {
                    self.draft_config.edit(ui);

                    let dirty = self.draft_config != self.active_config;
                    if dirty {
                        ui.colored_label(Tone::Warn.in_ui(ui), "Unapplied parameter changes.");
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .button(ui::icon_text(icons::ICON_CHECK, "Bake & Apply"))
                            .clicked()
                        {
                            let cfg = self.draft_config.clone();
                            let _ = self.load_config(cfg);
                        }
                        if ui
                            .button(ui::icon_text(
                                icons::ICON_SETTINGS_BACKUP_RESTORE,
                                "Reset Defaults",
                            ))
                            .clicked()
                        {
                            self.draft_config = self.selected_id.default_config();
                        }
                    });
                });
        });

        if compare_meshes {
            self.start_mesh_comparison();
            ui.ctx().request_repaint();
        }
    }
}
