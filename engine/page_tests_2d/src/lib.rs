//! Interactive 2D electrostatic validation test page (`page_tests_2d`) complementing headless
//! `cargo test -p electrostatic_2d_scenarios` and `bench_scenarios --solver 2d`.
//!
//! Built on top of [`electrostatic_2d_ui::Workbench2dUi`] (`Scenarios | Workbench | Profiler`).

use std::collections::{HashMap, VecDeque};

use electrostatic_2d::RunningSolve2d;
use electrostatic_2d_scenarios::{Scenario2dCategory, Scenario2dId, Scenario2dRun};
use electrostatic_2d_ui::{
    Page2d, ProfileSession, Workbench2dData, Workbench2dUi, profile_session, record_worker_profile,
};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, MetricRow, Tone, ViewTab, icons},
};

struct InFlight {
    id: Scenario2dId,
    runner: RunningSolve2d<Scenario2dRun>,
    _session: ProfileSession,
}

#[derive(Clone, Debug)]
enum ScenarioOutcome {
    Done(Box<Scenario2dRun>),
    Error(String),
}

struct Tests2dDriver {
    selected: Scenario2dId,
    in_flight: Option<InFlight>,
    queue: VecDeque<Scenario2dId>,
    outcomes: HashMap<Scenario2dId, ScenarioOutcome>,
}

impl Tests2dDriver {
    fn new(initial: Scenario2dId) -> Self {
        Self {
            selected: initial,
            in_flight: None,
            queue: VecDeque::new(),
            outcomes: HashMap::new(),
        }
    }

    fn start_scenario(&mut self, id: Scenario2dId, ctx: &egui::Context) {
        let session = profile_session(id.slug());
        match id.build() {
            Ok(built) => {
                let wake = ctx.clone();
                let runner = built.solve.start(move || wake.request_repaint());
                self.in_flight = Some(InFlight {
                    id,
                    runner,
                    _session: session,
                });
            }
            Err(err) => {
                self.outcomes.insert(id, ScenarioOutcome::Error(err));
            }
        }
    }

    fn run_selected(&mut self, ctx: &egui::Context) {
        self.queue.clear();
        self.in_flight = None;
        self.start_scenario(self.selected, ctx);
    }

    fn run_all(&mut self, ctx: &egui::Context) {
        self.queue.clear();
        self.in_flight = None;
        for &id in Scenario2dId::ALL {
            self.queue.push_back(id);
        }
        if let Some(first) = self.queue.pop_front() {
            self.selected = first;
            self.start_scenario(first, ctx);
        }
    }

    fn stop(&mut self) {
        self.queue.clear();
        self.in_flight = None;
    }

    fn status_badge(&self, id: Scenario2dId) -> (&'static str, Tone) {
        if self.in_flight.as_ref().is_some_and(|f| f.id == id) {
            return ("RUN", Tone::Active);
        }
        match self.outcomes.get(&id) {
            Some(ScenarioOutcome::Done(run)) if run.all_passed() => ("PASS", Tone::Pass),
            Some(ScenarioOutcome::Done(_)) => ("FAIL", Tone::Fail),
            Some(ScenarioOutcome::Error(_)) => ("ERR", Tone::Fail),
            None => ("—", Tone::Neutral),
        }
    }

    fn render_catalog(&mut self, ui: &mut egui::Ui) {
        ui::title_bar(ui, "Suite", |_| ());
        ui::panel_body(ui, |ui| {
            ui.horizontal(|ui| {
                let running = self.is_running();
                if ui
                    .add_enabled(!running, egui::Button::new("Run Selected"))
                    .clicked()
                {
                    self.run_selected(ui.ctx());
                }
                if running {
                    if ui.button("Stop").clicked() {
                        self.stop();
                    }
                } else if ui
                    .button(format!("Run All ({})", Scenario2dId::ALL.len()))
                    .clicked()
                {
                    self.run_all(ui.ctx());
                }
            });

            let passed = self
                .outcomes
                .values()
                .filter(|o| matches!(o, ScenarioOutcome::Done(r) if r.all_passed()))
                .count();
            let finished = self.outcomes.len();
            if finished > 0 {
                ui.add_space(4.0);
                ui.label(format!(
                    "Suite: {passed}/{finished} passed ({} total)",
                    Scenario2dId::ALL.len()
                ));
            }
        });

        ui::panel_stack(ui, "tests_2d:catalog_scroll", |ui| {
            for &cat in Scenario2dCategory::ALL {
                ui::panel(ui, cat.label(), |ui| {
                    for &id in Scenario2dId::ALL {
                        if id.category() != cat {
                            continue;
                        }
                        let selected = self.selected == id;
                        let (badge, tone) = self.status_badge(id);
                        ui.horizontal(|ui| {
                            ui.colored_label(tone.in_ui(ui), format!("[{badge}]"));
                            if ui.selectable_label(selected, id.title()).clicked() {
                                self.selected = id;
                                if !self.is_running() && !self.outcomes.contains_key(&id) {
                                    self.start_scenario(id, ui.ctx());
                                }
                            }
                        });
                    }
                });
            }
        });
    }

    fn render_details(&mut self, ui: &mut egui::Ui) {
        let id = self.selected;
        let (badge, tone) = self.status_badge(id);
        let is_solving = self.in_flight.as_ref().is_some_and(|f| f.id == id);
        ui::title_bar(ui, id.title(), |ui| {
            if self.outcomes.contains_key(&id) && !is_solving {
                ui::tone_chip(ui, tone, badge);
            }
        });
        ui::panel_body(ui, |ui| {
            ui.weak(format!("{} · {}", id.slug(), id.category().label()));
            ui.add_space(6.0);
            if is_solving {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Solving 2D electrostatic problem…");
                });
                return;
            }
            match self.outcomes.get(&id) {
                None => {
                    ui.label(
                        "Not run yet. Click \"Run Selected\" or \"Run All\" to solve and validate.",
                    );
                }
                Some(ScenarioOutcome::Error(err)) => {
                    ui.colored_label(Tone::Fail.in_ui(ui), format!("Error: {err}"));
                }
                Some(ScenarioOutcome::Done(run)) => {
                    ui.strong(&run.report.summary);
                    ui.weak("The Workbench shows the potential, the E-field and the mesh.");
                }
            }
        });

        let Some(ScenarioOutcome::Done(run)) = self.outcomes.get(&id).filter(|_| !is_solving) else {
            return;
        };
        if !run.report.info.is_empty() {
            ui::panel(ui, "Setup", |ui| {
                ui::info_grid(
                    ui,
                    "tests_2d_info",
                    run.report.info.iter().map(|row| (&row.label, &row.value)),
                );
            });
        }
        ui::panel(ui, "Validation Checks", |ui| {
            let rows = run.report.metrics.iter().map(MetricRow::from);
            ui::metrics_table(ui, "tests_2d_metrics", "Metric", rows);
        });
    }
}

impl Page2d for Tests2dDriver {
    type Tab = ();

    fn tabs(&self) -> Vec<ViewTab<()>> {
        vec![ViewTab::new((), "Scenarios").icon(icons::ICON_SCIENCE)]
    }

    fn tab(&self) {}

    fn poll(&mut self, ctx: &egui::Context) {
        let finished = if let Some(in_flight) = self.in_flight.as_mut() {
            in_flight.runner.poll().map(|res| (in_flight.id, res))
        } else {
            None
        };
        if let Some((id, res)) = finished {
            self.in_flight = None;
            match res {
                Ok(run) => {
                    for profile in &run.profiles {
                        record_worker_profile(profile);
                    }
                    self.outcomes.insert(id, ScenarioOutcome::Done(Box::new(run)));
                }
                Err(err) => {
                    self.outcomes.insert(id, ScenarioOutcome::Error(err));
                }
            }
            if let Some(next) = self.queue.pop_front() {
                self.selected = next;
                self.start_scenario(next, ctx);
            }
            ctx.request_repaint();
        }
    }

    fn is_running(&self) -> bool {
        self.in_flight.is_some()
    }

    fn page_ui(&mut self, ui: &mut egui::Ui) {
        ui::Split::left("tests_2d_catalog")
            .default_size(380.0)
            .min_size(240.0)
            .show(ui, |ui| self.render_catalog(ui));
        ui::main_area(ui, |ui| {
            ui::panel_stack(ui, "tests_2d:details_scroll", |ui| self.render_details(ui));
        });
    }

    fn workbench_data(&self) -> Option<Workbench2dData<'_>> {
        let ScenarioOutcome::Done(run) = self.outcomes.get(&self.selected)? else {
            return None;
        };
        Some(Workbench2dData {
            scene: Some(&run.scene),
            discrete: &run.discrete,
            report: &run.mesh,
            solutions: &run.solutions,
        })
    }
}

/// Host-agnostic 2D electrostatic validation tests page wrapping [`Workbench2dUi`].
pub struct Tests2dPage {
    shell: Workbench2dUi<Tests2dDriver>,
}

impl Tests2dPage {
    pub fn new(initial_scenario: Scenario2dId) -> Self {
        Self {
            shell: Workbench2dUi::new(Tests2dDriver::new(initial_scenario)),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.shell.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.shell.ui(ui);
    }
}
