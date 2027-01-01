//! The Tests page of the workbench: a summary of every validation test, which runs them, and the pages that show the
//! fields and plots of one.
//!
//! The tests and what runs them are in [`test_catalog`], which `cargo test` and `bench_scenarios` use too. What the
//! table shows of them is in [`rows`], without a user interface.
//!
//! [`page_tests_3d`] and [`page_tests_2d`] have shells of their own. The page is one of its [`Part`]s at a time, with
//! the tabs of the others in the same bar. A result counts for all of them.

pub mod rows;
mod pacing;
mod running;
mod summary;

use ec_fdtd_scenarios::ScenarioId;
use egui_wgpu::RenderState;
use electrostatic_2d_scenarios::Scenario2dId;
use gpu_common::{GpuContext, PollMode};
use page_tests_2d::Tests2dPage;
use page_tests_3d::Tests3dPage;
use sim_report::Report;
use test_catalog::{TestId, TestState};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    solver_report::{SolverReport, Starts, report_solver},
    ui::{self, OtherParts, ViewBar, ViewTab, icons},
};

use rows::Row;
use running::Running;
use summary::{Action, Summary};

/// What the page can show. The last two have a page and a workbench.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Summary,
    Fdtd3d { is_workbench: bool },
    Electrostatic2d { is_workbench: bool },
}

impl Part {
    /// In the order of the tabs.
    pub const ALL: [Self; 5] = [
        Self::Summary,
        Self::Fdtd3d { is_workbench: false },
        Self::Fdtd3d { is_workbench: true },
        Self::Electrostatic2d { is_workbench: false },
        Self::Electrostatic2d { is_workbench: true },
    ];

    /// Whether both are drawn by the same shell, which switches between them itself.
    fn has_shell_of(self, other: Self) -> bool {
        std::mem::discriminant(&self) == std::mem::discriminant(&other)
    }

    fn tab(self) -> ViewTab<()> {
        let of = |[page, workbench]: [ViewTab<()>; 2], is_workbench| if is_workbench { workbench } else { page };
        match self {
            Self::Summary => ViewTab::new((), "Summary")
                .icon(icons::ICON_CHECKLIST)
                .hover("Every test, how it went and how long it took"),
            Self::Fdtd3d { is_workbench } => of(Tests3dPage::tabs(), is_workbench),
            Self::Electrostatic2d { is_workbench } => of(Tests2dPage::tabs(), is_workbench),
        }
    }

    /// The parts with another shell, in the order of their tabs.
    fn others(self) -> impl Iterator<Item = Self> {
        Self::ALL.into_iter().filter(move |part| !part.has_shell_of(self))
    }

    /// The tabs beside those of the shell of `self`.
    fn other_parts(self) -> OtherParts {
        let first = Self::ALL.iter().position(|part| part.has_shell_of(self)).unwrap_or(0);
        let mut before: Vec<_> = self.others().map(Self::tab).collect();
        let after = before.split_off(first);
        let workbench_of = match self {
            Self::Summary => "",
            Self::Fdtd3d { .. } => "3D",
            Self::Electrostatic2d { .. } => "2D",
        };
        OtherParts { before, after, workbench_of }
    }
}

/// See the [crate].
pub struct TestsPage {
    render_state: RenderState,
    gpu: GpuContext,
    part: Part,
    summary: Summary,
    running: Running,
    /// Made when it is first shown.
    tests_3d: Option<Result<Tests3dPage, String>>,
    tests_2d: Tests2dPage,
    profiler: SharedProfiler,
}

impl TestsPage {
    /// The runner asks `ctx` for a frame when there is something to do.
    pub fn new(render_state: &RenderState, ctx: &egui::Context) -> Self {
        let RenderState { device, queue, .. } = render_state;
        let mut tests_2d = Tests2dPage::new(Scenario2dId::LineMicrostripSingle);
        tests_2d.set_other_parts(Part::Electrostatic2d { is_workbench: false }.other_parts());
        Self {
            render_state: render_state.clone(),
            gpu: GpuContext::from_device_queue(device.clone(), queue.clone(), PollMode::default_for_target()),
            part: Part::Summary,
            summary: Summary::default(),
            running: Running::new(ctx),
            tests_3d: None,
            tests_2d,
            profiler: SharedProfiler::default(),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        if let Some(Ok(page)) = &mut self.tests_3d {
            page.set_profiler(profiler.clone());
        }
        self.tests_2d.set_profiler(profiler.clone());
        self.profiler = profiler;
    }

    pub fn part(&self) -> Part {
        self.part
    }

    /// Every test and how it went.
    pub fn rows(&self) -> Vec<Row<'_>> {
        let row = |id| Row::new(id, self.running.state(id), self.result_on_page(id), self.running.gpu_busy(id));
        TestId::all().map(row).collect()
    }

    /// The last result on the page of `id`.
    fn result_on_page(&self, id: TestId) -> Option<(&Report, bool)> {
        match id {
            TestId::Fdtd3d(id) => self.tests_3d.as_ref()?.as_ref().ok()?.result(id),
            TestId::Electrostatic2d(id) => self.tests_2d.result(id).map(|report| (report, report.all_passed())),
            TestId::Board(_) | TestId::Electrothermal25d(_) | TestId::Pool(_) => None,
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.is_running()
    }

    /// Runs `tests` after those that wait already.
    pub fn run(&mut self, tests: impl IntoIterator<Item = TestId>) {
        self.running.start(tests);
    }

    /// Goes on with the tests that the summary runs. Call it each frame, also while another page shows.
    pub fn poll(&mut self, ctx: &egui::Context) {
        for id in self.running.poll(&self.gpu, &self.profiler, ctx) {
            self.give_to_page(id);
        }
    }

    /// Shows the result of `id` on its own page too.
    fn give_to_page(&mut self, id: TestId) {
        let TestState::Done(Ok(result)) = self.running.state(id) else { return };
        match id {
            TestId::Fdtd3d(id) => {
                if let Some(Ok(page)) = &mut self.tests_3d {
                    page.set_result(id, &result.report, result.steps.unwrap_or_default(), result.passed());
                }
            }
            TestId::Electrostatic2d(id) => self.tests_2d.set_result(id, &result.report),
            TestId::Board(_) | TestId::Electrothermal25d(_) | TestId::Pool(_) => {}
        }
    }

    /// Makes the page of the 3D tests, unless there is one.
    fn need_tests_3d(&mut self) {
        if self.tests_3d.is_some() {
            return;
        }
        let page = Tests3dPage::new(&self.render_state, ScenarioId::Microstrip50OhmFr4).map(|mut page| {
            page.set_other_parts(Part::Fdtd3d { is_workbench: false }.other_parts());
            page.set_profiler(self.profiler.clone());
            page
        });
        self.tests_3d = Some(page);
        for id in ScenarioId::ALL {
            self.give_to_page(TestId::Fdtd3d(id));
        }
    }

    pub fn show(&mut self, part: Part) {
        self.part = part;
        match part {
            Part::Summary => {}
            Part::Fdtd3d { is_workbench } => {
                self.need_tests_3d();
                if let Some(Ok(page)) = &mut self.tests_3d {
                    page.show_workbench(is_workbench);
                }
            }
            Part::Electrostatic2d { is_workbench } => self.tests_2d.show_workbench(is_workbench),
        }
    }

    /// Shows `id` on its own page, if it has one.
    pub fn open(&mut self, id: TestId, ctx: &egui::Context) {
        match id {
            TestId::Fdtd3d(id) => {
                self.show(Part::Fdtd3d { is_workbench: false });
                if let Some(Ok(page)) = &mut self.tests_3d {
                    // The page says what went wrong
                    let _ = page.open(id);
                }
            }
            TestId::Electrostatic2d(id) => {
                self.show(Part::Electrostatic2d { is_workbench: false });
                self.tests_2d.open(id, ctx);
            }
            TestId::Board(_) | TestId::Electrothermal25d(_) | TestId::Pool(_) => {}
        }
    }

    /// Draws the part that shows. [`Self::poll`] is separate.
    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&RenderState>) {
        let picked = match self.part {
            Part::Summary => self.summary_ui(ui),
            Part::Fdtd3d { .. } => {
                self.need_tests_3d();
                match &mut self.tests_3d {
                    Some(Ok(page)) => {
                        page.ui(ui, render_state);
                        page.take_picked_part()
                    }
                    Some(Err(why)) => {
                        let why = why.clone();
                        let picked = bar_ui(ui, self.part, self.part, &self.profiler);
                        ui::main_area(ui, |ui| ui::panel(ui, "3D FDTD", |ui| ui.label(why)));
                        picked
                    }
                    None => None,
                }
            }
            Part::Electrostatic2d { .. } => {
                self.tests_2d.ui(ui);
                self.tests_2d.take_picked_part()
            }
        };
        if let Some(part) = picked.and_then(|i| self.part.others().nth(i)) {
            self.show(part);
            ui.ctx().request_repaint();
        }
    }

    fn summary_ui(&mut self, ui: &mut egui::Ui) -> Option<usize> {
        let picked = bar_ui(ui, self.part, Part::Summary, &self.profiler);
        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| self.profiler.ui(ui));
            return picked;
        }
        let gpu = self.render_state.adapter.get_info().name;
        // Out of `self`, because the rows borrow the results
        let mut summary = std::mem::take(&mut self.summary);
        let action = summary.ui(ui, &self.rows(), self.running.progress(), &gpu);
        self.summary = summary;
        match action {
            Some(Action::Run(tests)) => {
                self.run(tests);
                ui.ctx().request_repaint();
            }
            Some(Action::Cancel) => self.running.stop(),
            Some(Action::Open(id)) => self.open(id, ui.ctx()),
            None => {}
        }
        report_solver(ui.ctx(), || SolverReport {
            name: "Tests",
            is_quick: false,
            starts: Starts::With(self.summary.run_label()),
            state: self.running.report(),
        });
        picked
    }
}

/// The bar above a part that has no shell, with `own` as its tab. Returns which of the others was clicked.
fn bar_ui(ui: &mut egui::Ui, part: Part, own: Part, profiler: &SharedProfiler) -> Option<usize> {
    let tabs = part.other_parts().around(vec![own.tab()]);
    let picked = ViewBar::new("tests:view_bar", &tabs).show(ui, ui::PartView::Own(()), profiler, |_, _| ());
    match picked {
        Some(ui::PartView::Other(i)) => Some(i),
        _ => None,
    }
}
