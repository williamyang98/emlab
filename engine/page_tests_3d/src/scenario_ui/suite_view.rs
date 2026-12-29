//! The Test Suite tab: totals, filters, and every scenario with its run state.

use ec_fdtd_scenarios::ScenarioId;
use visualiser_ui::ui::{self, Tone, icons};

use super::{ScenarioDriver, ScenarioRunState, SuiteFilter};
use crate::mesh_comparison;
use crate::run_state_view;

impl ScenarioDriver {
    pub(super) fn render_suite_overview(&mut self, ui: &mut egui::Ui) {
        let summary = self.suite_summary();

        // The selected tab is the title of this panel
        ui::panel_body(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some((idx, total, _)) = self.suite_progress() {
                    if ui::cancel_button(ui, &format!("Cancel Suite ({idx}/{total})")).clicked()
                    {
                        self.stop_suite();
                    }
                } else if ui::tone_button(ui, Tone::Pass, ui::icon_text(icons::ICON_PLAY_ARROW, format!("Run All {} Tests", summary.total)))
                    .on_hover_text(format!(
                        "Run all {} built-in RF & physics validation scenarios sequentially",
                        ScenarioId::ALL.len()
                    ))
                    .clicked()
                {
                    self.start_run_all();
                    ui.ctx().request_repaint();
                }

                let can_rerun_failed = !self.is_suite_running() && summary.failed > 0;
                if ui
                    .add_enabled(
                        can_rerun_failed,
                        egui::Button::new(ui::icon_text(
                            icons::ICON_REPLAY,
                            format!("Re-run Failed ({}/{})", summary.failed, summary.total),
                        )),
                    )
                    .clicked()
                {
                    self.start_rerun_failed();
                    ui.ctx().request_repaint();
                }
            });

            ui.add_space(4.0);

            // Overall suite summary strip & progress bar
            let frac = if let Some((idx, total, active_id)) = self.suite_progress() {
                let rec = self.record_for(active_id);
                let sub = if rec.target_steps > 0 {
                    (rec.steps_completed as f32 / rec.target_steps as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ((idx.saturating_sub(1) as f32 + sub) / total.max(1) as f32).clamp(0.0, 1.0)
            } else {
                (summary.completed() as f32 / summary.total.max(1) as f32).clamp(0.0, 1.0)
            };

            let bar_text = if let Some((idx, total, active_id)) = self.suite_progress() {
                let rec = self.record_for(active_id);
                format!(
                    "Running {idx}/{total}: {} ({}/{})",
                    active_id.label(),
                    rec.steps_completed,
                    rec.target_steps
                )
            } else if summary.completed() == 0 {
                format!("0 / {} tests run", summary.total)
            } else if summary.failed == 0 && summary.passed == summary.total {
                format!("All {} / {} tests PASSED", summary.passed, summary.total)
            } else {
                format!(
                    "{} / {} completed ({} pass, {} fail)",
                    summary.completed(),
                    summary.total,
                    summary.passed,
                    summary.failed
                )
            };
            ui.add(
                ui::progress_bar(frac)
                    .text(bar_text)
                    .animate(self.is_suite_running()),
            );

            ui.horizontal(|ui| {
                ui.colored_label(Tone::Pass.in_ui(ui), format!("PASS: {}", summary.passed));
                ui.separator();
                let fail_tone = if summary.failed > 0 {
                    Tone::Fail
                } else {
                    Tone::Neutral
                };
                ui.colored_label(fail_tone.in_ui(ui), format!("FAIL: {}", summary.failed));
                ui.separator();
                ui.weak(format!(
                    "PENDING: {}",
                    summary.not_run + summary.queued + summary.running
                ));
            });

        });

        ui::title_bar(ui, "Scenarios", |_| ());
        ui::padded(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.suite_filter, SuiteFilter::All, "All");
                ui.selectable_value(
                    &mut self.suite_filter,
                    SuiteFilter::Failed,
                    format!("Failed ({})", summary.failed),
                );
                ui.selectable_value(
                    &mut self.suite_filter,
                    SuiteFilter::Passed,
                    format!("Passed ({})", summary.passed),
                );
                ui.selectable_value(
                    &mut self.suite_filter,
                    SuiteFilter::NotRun,
                    format!("Not Run ({})", summary.not_run + summary.queued),
                );
            });
        });

        // Collect actions to execute after immutable iteration over records.
        let mut focus_request: Option<ScenarioId> = None;
        let mut run_one_request: Option<ScenarioId> = None;
        let mut compare_meshes_request = false;

        ui::panel_stack(ui, "scenario_driver:suite_overview_scroll", |ui| {
            ui::padded(ui, |ui| {
                let mut last_category = "";
                for rec in &self.records {
                    let visible = match self.suite_filter {
                        SuiteFilter::All => true,
                        SuiteFilter::Failed => {
                            matches!(rec.state, ScenarioRunState::Failed | ScenarioRunState::Error(_))
                        }
                        SuiteFilter::Passed => matches!(rec.state, ScenarioRunState::Passed),
                        SuiteFilter::NotRun => matches!(
                            rec.state,
                            ScenarioRunState::NotRun
                                | ScenarioRunState::Queued
                                | ScenarioRunState::Running { .. }
                        ),
                    };
                    if !visible {
                        continue;
                    }

                    let cat = rec.id.category();
                    if cat != last_category {
                        if !last_category.is_empty() {
                            ui.add_space(4.0);
                        }
                        if cat == mesh_comparison::CATEGORY {
                            ui.horizontal(|ui| {
                                ui.strong(cat);
                                if ui
                                    .small_button(ui::icon_text(icons::ICON_COMPARE_ARROWS, "Run & compare"))
                                    .on_hover_text("Run every mesh and show the comparison table and charts")
                                    .clicked()
                                {
                                    compare_meshes_request = true;
                                }
                            });
                        } else {
                            ui.strong(cat);
                        }
                        last_category = cat;
                    }

                    let is_active = rec.id == self.selected_id;
                    ui::list_row(ui, is_active).show(ui, |ui| {
                        egui::Sides::new().shrink_left().truncate().show(
                            ui,
                            |ui| {
                                run_state_view::run_state_badge(ui, &rec.state);
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(rec.id.label()).strong(),
                                        )
                                        .frame(false)
                                        .truncate(),
                                    )
                                    .on_hover_text(format!(
                                        "{}\nFocus this scenario to view full plots, metrics, and \
                                         parameters",
                                        rec.id.label()
                                    ))
                                    .clicked()
                                {
                                    focus_request = Some(rec.id);
                                }
                            },
                            |ui| {
                                if ui
                                    .add(ui::icon_button(icons::ICON_PLAY_ARROW))
                                    .accessible_name(format!("Run {}", rec.id.label()))
                                    .on_hover_text("Focus and run this test")
                                    .clicked()
                                {
                                    run_one_request = Some(rec.id);
                                }
                                if rec.total_metrics() > 0 {
                                    let ratio = format!(
                                        "{}/{}",
                                        rec.passed_metrics(),
                                        rec.total_metrics()
                                    );
                                    let tone = if rec.passed_metrics() == rec.total_metrics() {
                                        Tone::Pass
                                    } else if matches!(rec.state, ScenarioRunState::Failed) {
                                        Tone::Fail
                                    } else {
                                        Tone::Neutral
                                    };
                                    ui.colored_label(tone.in_ui(ui), ratio);
                                }
                            },
                        );

                        // Compact per-test summary & key metrics before clicking in
                        match &rec.state {
                            ScenarioRunState::Running {
                                current_step,
                                target_steps,
                            } => {
                                let p = (*current_step as f32 / (*target_steps).max(1) as f32)
                                    .clamp(0.0, 1.0);
                                ui.add(
                                    ui::progress_bar(p)
                                        .desired_height(12.0)
                                        .text(format!("step {current_step} / {target_steps}")),
                                );
                            }
                            ScenarioRunState::Error(err) => {
                                ui.colored_label(Tone::Fail.in_ui(ui), format!("Build error: {err}"));
                            }
                            _ => {}
                        }

                    });
                }
            });
        });

        if compare_meshes_request {
            self.start_mesh_comparison();
            ui.ctx().request_repaint();
        } else if let Some(id) = run_one_request {
            if self.focus_and_run_scenario(id).is_ok() {
                ui.ctx().request_repaint();
            }
        } else if let Some(id) = focus_request
            && self.focus_scenario(id).is_ok()
        {
            ui.ctx().request_repaint();
        }
    }
}
