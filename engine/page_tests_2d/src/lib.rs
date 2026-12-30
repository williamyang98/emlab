//! Interactive 2D electrostatic validation test page (`page_tests_2d`) complementing headless
//! `cargo test -p test_catalog` and `bench_scenarios --solver 2d`.
//!
//! Built on top of [`electrostatic_2d_ui::Workbench2dUi`] (`2D | Workbench | Profiler`).

use std::collections::{HashMap, VecDeque};

use electrostatic_2d_scenarios::{RunningScenario, Scenario2dCategory, Scenario2dId, Scenario2dRun};
use electrostatic_2d_ui::{
    Page2d, ProfileSession, Workbench2dData, Workbench2dUi, profile_session,
};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    report::Report,
    solver_report::{SolverReport, SolverState, Starts, report_solver},
    ui::{self, MetricRow, OtherParts, Tone, ViewTab, icons},
};

struct InFlight {
    id: Scenario2dId,
    runner: RunningScenario,
    _session: ProfileSession,
}

#[derive(Clone, Debug)]
enum ScenarioOutcome {
    Done(Report),
    Error(String),
}

struct Tests2dDriver {
    selected: Scenario2dId,
    in_flight: Option<InFlight>,
    queue: VecDeque<Scenario2dId>,
    outcomes: HashMap<Scenario2dId, ScenarioOutcome>,
    /// The last one solved, with its fields. The others only keep their report, and are solved again to see theirs.
    solved: Option<Scenario2dRun>,
}

impl Tests2dDriver {
    fn new(initial: Scenario2dId) -> Self {
        Self {
            selected: initial,
            in_flight: None,
            queue: VecDeque::new(),
            outcomes: HashMap::new(),
            solved: None,
        }
    }

    fn start_scenario(&mut self, id: Scenario2dId, ctx: &egui::Context) {
        let session = profile_session(id.slug());
        let wake = ctx.clone();
        match id.build().and_then(|built| built.solve.start(move || wake.request_repaint())) {
            Ok(runner) => {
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

    fn select(&mut self, id: Scenario2dId, ctx: &egui::Context) {
        self.selected = id;
        if !self.is_running() && !self.is_solved(id) {
            self.start_scenario(id, ctx);
        }
    }

    /// Whether the fields of `id` are there to be drawn.
    fn is_solved(&self, id: Scenario2dId) -> bool {
        self.solved.as_ref().is_some_and(|run| run.id == id)
    }

    /// How the selected test is doing. While several run, it is each of them in turn.
    fn report(&self) -> SolverReport {
        let state = match self.outcomes.get(&self.selected) {
            _ if self.is_running() => SolverState::Running { fraction: None, is_paused: false, other: None },
            Some(ScenarioOutcome::Done(_)) => SolverState::Done,
            Some(ScenarioOutcome::Error(why)) => SolverState::Failed(why.clone()),
            None => SolverState::NotStarted,
        };
        SolverReport { name: "2D", is_quick: true, starts: Starts::With("Run Selected"), state }
    }

    fn status_badge(&self, id: Scenario2dId) -> (&'static str, Tone) {
        if self.in_flight.as_ref().is_some_and(|f| f.id == id) {
            return ("RUN", Tone::Active);
        }
        match self.outcomes.get(&id) {
            Some(ScenarioOutcome::Done(report)) if report.all_passed() => ("PASS", Tone::Pass),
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
                .filter(|o| matches!(o, ScenarioOutcome::Done(report) if report.all_passed()))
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
                                self.select(id, ui.ctx());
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
            if is_solving && !self.outcomes.contains_key(&id) {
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
                Some(ScenarioOutcome::Done(report)) => {
                    ui.strong(&report.summary);
                    ui.weak("The Workbench shows the potential, the E-field and the mesh.");
                }
            }
        });

        let Some(ScenarioOutcome::Done(report)) = self.outcomes.get(&id) else {
            return;
        };
        if !report.info.is_empty() {
            ui::panel(ui, "Setup", |ui| {
                ui::info_grid(
                    ui,
                    "tests_2d_info",
                    report.info.iter().map(|row| (&row.label, &row.value)),
                );
            });
        }
        ui::panel(ui, "Validation Checks", |ui| {
            let rows = report.metrics.iter().map(MetricRow::from);
            ui::metrics_table(ui, "tests_2d_metrics", "Metric", rows);
        });
    }
}

impl Page2d for Tests2dDriver {
    type Tab = ();

    fn tabs(&self) -> Vec<ViewTab<()>> {
        let [page, _] = Tests2dPage::tabs();
        vec![page]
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
                    self.outcomes.insert(id, ScenarioOutcome::Done(run.report.clone()));
                    self.solved = Some(run);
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
        let run = self.solved.as_ref().filter(|run| run.id == self.selected)?;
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

    /// The tabs of this page, for the bar of the other tests: the second is its workbench.
    pub fn tabs() -> [ViewTab<()>; 2] {
        let page = ViewTab::new((), "2D").icon(icons::ICON_SCIENCE).hover("The 2D electrostatic tests");
        [page, OtherParts { workbench_of: "2D", ..Default::default() }.workbench(())]
    }

    /// Shows the workbench, or the page that [`Self::open`] shows.
    pub fn show_workbench(&mut self, is_workbench: bool) {
        self.shell.show_workbench(is_workbench);
    }

    /// Shows the tabs of the other tests beside its own.
    pub fn set_other_parts(&mut self, parts: OtherParts) {
        self.shell.set_other_parts(parts);
    }

    /// The part whose tab was clicked, if one was.
    pub fn take_picked_part(&mut self) -> Option<usize> {
        self.shell.take_picked_part()
    }

    /// Shows `id`, and solves it for its fields.
    pub fn open(&mut self, id: Scenario2dId, ctx: &egui::Context) {
        self.shell.show_workbench(false);
        self.shell.driver_mut().select(id, ctx);
    }

    /// Takes over how `id` did in a run elsewhere. Its fields need a run here.
    pub fn set_result(&mut self, id: Scenario2dId, report: &Report) {
        self.shell.driver_mut().outcomes.insert(id, ScenarioOutcome::Done(report.clone()));
    }

    /// The report of the last run of `id`.
    pub fn result(&self, id: Scenario2dId) -> Option<&Report> {
        match self.shell.driver().outcomes.get(&id)? {
            ScenarioOutcome::Done(report) => Some(report),
            ScenarioOutcome::Error(_) => None,
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.shell.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.shell.ui(ui);
        report_solver(ui.ctx(), || self.shell.driver().report());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_to_end(driver: &mut Tests2dDriver, ctx: &egui::Context) {
        let started = std::time::Instant::now();
        while driver.is_running() {
            assert!(started.elapsed().as_secs() < 60, "the queue is stuck");
            driver.poll(ctx);
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_finished_suite_keeps_every_report_but_the_fields_of_one() {
        let ctx = egui::Context::default();
        let mut driver = Tests2dDriver::new(Scenario2dId::LineMicrostripSingle);
        driver.run_all(&ctx);
        run_to_end(&mut driver, &ctx);
        for &id in Scenario2dId::ALL {
            assert_eq!(driver.status_badge(id).0, "PASS", "{}", id.slug());
        }
        let last = *Scenario2dId::ALL.last().unwrap();
        assert!(driver.selected == last && driver.is_solved(last));

        // The fields of another are there once it is solved again
        driver.selected = Scenario2dId::LineMicrostripDiff;
        assert!(driver.workbench_data().is_none());
        driver.run_selected(&ctx);
        run_to_end(&mut driver, &ctx);
        assert!(driver.workbench_data().is_some() && !driver.is_solved(last));
    }
}
