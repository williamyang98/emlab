//! The Transmission Line page of the workbench: one design, and what 2D and 3D give for it.
//!
//! 2D follows the design ([`quick`]), as it takes well under 0.1 s. 3D runs when it is asked to ([`fdtd`]), and goes on
//! whichever tab shows. The 3D Workbench has the shell of the other 3D pages, and the page draws the rest.
//!
//! @design(line_page)

mod calculator;
mod designer;
pub mod fdtd;
mod goals;
mod hatch_canvas;
pub mod hatch_steps;
mod hatch_view;
mod measurements;
pub mod quick;
mod s_parameters;
pub mod size_curve;
pub mod size_search;

use design_runs::{Following, Going, Lazy3d, QuickSolver as _, Status, short_list};
use egui_wgpu::RenderState;
use electrostatic_2d_ui::{Viewport2d, Workbench2dData};
use line_design::{LineConfig, LinePreset};
use rf_math::{LOSS_REFERENCE_HZ, LineParam, LineTarget};
use transmission_line_3d::{Line3d, TransmissionLineResults};
use visualiser_ui::{
    kept_state::keep_state,
    driver::SimSource as _,
    profiler_panel::SharedProfiler,
    solver_report::{SolverReport, SolverState, Starts, report_solver},
    ui::{self, OtherParts, PartView, ViewBar, ViewTab, theme},
};

pub use hatch_canvas::Quantity;
pub use hatch_view::HatchedView;
pub use measurements::MeasurementsView;
use measurements::Measurements;
use designer::LineDesigner;
use fdtd::SolverFdtd;
use goals::Goals;
use hatch_view::{Cut, HatchView};
use quick::Solver2d;
use size_search::SizeSearch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Calculator,
    Measurements,
    Workbench2d,
    Workbench3d,
}

impl Tab {
    pub const ALL: [Self; 4] = [Self::Calculator, Self::Measurements, Self::Workbench2d, Self::Workbench3d];

    /// Which workbench it is, if it is one.
    fn workbench_of(self) -> &'static str {
        match self {
            Self::Calculator | Self::Measurements => "",
            Self::Workbench2d => "2D",
            Self::Workbench3d => "3D",
        }
    }

    fn others(self) -> impl Iterator<Item = Self> {
        Self::ALL.into_iter().filter(move |&tab| tab != self)
    }
}

/// Where a number comes from. Each has the same colour everywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Solver2d,
    Fdtd3d,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Solver2d => "2D",
            Self::Fdtd3d => "3D",
        }
    }

    fn color(self, dark_mode: bool) -> egui::Color32 {
        match self {
            Self::Solver2d => theme::series(0, dark_mode),
            Self::Fdtd3d => theme::series(1, dark_mode),
        }
    }
}

/// Where a loss is shown. The materials are made for up to 40 GHz, see [`rf_math::loss_shape`]. Below the start, the
/// current goes deep into the copper.
const LOSS_GHZ: (f64, f64) = (0.1, 40.0);

/// The results of a 3D run.
#[derive(Clone, Copy)]
struct FdtdRun<'a> {
    results: &'a TransmissionLineResults,
    /// Whether they are of the design.
    is_current: bool,
    /// Whether they are of two traces.
    is_pair: bool,
}

/// See the [crate].
pub struct LinePage {
    tab: Tab,
    design: LineConfig,
    designer: LineDesigner,
    goals: Goals,
    /// The frequency at which the loss is shown.
    loss_ghz: f64,
    quick: Following<Solver2d>,
    search: SizeSearch,
    fdtd: Lazy3d<SolverFdtd>,
    measurements: Measurements,
    viewport_2d: Viewport2d,
    /// The 2D Workbench of a hatched line.
    hatch: HatchView,
    profiler: SharedProfiler,
}

impl LinePage {
    pub fn new(render_state: &RenderState) -> Self {
        design_preview::view::install(render_state);
        Self {
            tab: Tab::Calculator,
            design: LineConfig::from_preset(LinePreset::MicrostripSingle),
            designer: LineDesigner::default(),
            goals: Goals::default(),
            loss_ghz: LOSS_REFERENCE_HZ / 1e9,
            quick: Following::default(),
            search: SizeSearch::default(),
            fdtd: Lazy3d::new(render_state),
            measurements: Measurements::default(),
            viewport_2d: Viewport2d::default(),
            hatch: HatchView::default(),
            profiler: SharedProfiler::default(),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.fdtd.set_profiler(profiler.clone());
        self.profiler = profiler;
    }

    pub fn tab(&self) -> Tab {
        self.tab
    }

    pub fn show(&mut self, tab: Tab) {
        self.tab = tab;
        if tab == Tab::Workbench3d {
            let design = Line3d(self.design.clone());
            if let Some(driver) = self.fdtd.need(&design, self.designer.unit) {
                driver.show_design();
            }
        }
    }

    /// Shows one plot of the Measurements.
    pub fn show_measurements(&mut self, view: MeasurementsView) {
        self.show(Tab::Measurements);
        self.measurements.view = view;
    }

    /// Whether the 2D Workbench has the charge and the current of a hatched line.
    pub fn is_hatch_solved(&self) -> bool {
        self.hatch.is_solved(&self.design)
    }

    pub fn design(&self) -> &LineConfig {
        &self.design
    }

    pub fn design_mut(&mut self) -> &mut LineConfig {
        &mut self.design
    }

    /// What the search buttons and the Measurements aim for.
    pub fn target_mut(&mut self, target: LineTarget) -> &mut f64 {
        self.goals.value_mut(target)
    }

    /// Whether the 2D results are of the design.
    pub fn is_2d_solved(&self) -> bool {
        self.quick.has_results_of(&self.design)
    }

    /// Whether the curve over one size is complete.
    pub fn is_curve_solved(&self) -> bool {
        self.measurements.is_solved()
    }

    /// The size that is being looked for.
    pub fn searched(&self) -> Option<LineParam> {
        self.search.searched()
    }

    /// Whether 3D was needed so far.
    pub fn has_3d(&self) -> bool {
        self.fdtd.driver().is_some()
    }

    /// How the 3D run is going, if one is.
    pub fn going_3d(&self) -> Option<Going> {
        self.fdtd.driver()?.going()
    }

    /// Starts the design in 3D, or carries on with its run.
    pub fn run_3d(&mut self) {
        let design = Line3d(self.design.clone());
        if let Some(driver) = self.fdtd.need(&design, self.designer.unit) {
            driver.set_running(true);
        }
    }

    fn cancel_3d(&mut self) {
        if let Some(driver) = self.fdtd.driver_mut() {
            driver.reset();
        }
    }

    /// Goes back to the design of the last 3D results. What only 2D uses stays.
    fn restore_design(&mut self) {
        if let Some((config, _)) = self.fdtd.driver().and_then(|driver| driver.latest()) {
            self.design = LineConfig {
                settings_2d: self.design.settings_2d,
                ..config.0.clone()
            };
        }
    }

    /// Whether the design is possible.
    fn validate(&self) -> Result<(), String> {
        Solver2d::validate(&self.design)
    }

    /// Why 2D has no loss of the copper, if it has none.
    fn why_no_copper_loss(&self) -> &'static str {
        if self.design.is_hatched() && self.has_copper_without_thickness() {
            "With a hatched plane, 2D only knows the loss of the copper if all of it has a thickness."
        } else {
            // Where a slanted side of one piece of copper ends in the middle of another
            "2D doesn't know the loss of this shape of copper."
        }
    }

    fn has_copper_without_thickness(&self) -> bool {
        self.design.stackup.layers.iter().any(|layer| layer.is_copper() && layer.thickness_m <= 0.0)
    }

    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }

    /// Why 3D can't do the design, if it can't.
    fn validate_3d(&self) -> Result<(), String> {
        Line3d(self.design.clone()).validate()
    }

    /// Which results fit the design.
    pub fn status(&self, now_s: f64) -> Status {
        Status {
            quick_name: Source::Solver2d.name(),
            is_valid: self.is_valid(),
            quick: self.quick.fit(&self.design, now_s),
            has_quick_failed: self.quick.error().is_some(),
            fdtd: self.fdtd.fit(&Line3d(self.design.clone())),
            going: self.going_3d(),
        }
    }

    /// Whether the 2D results have the modes that the design has.
    fn quick_is_same_kind(&self) -> bool {
        self.quick.solved().is_some_and(|line| line.is_coupled() == self.design.is_coupled())
    }

    /// The 3D results of the design, or else those of the last run.
    fn fdtd_run(&self) -> Option<FdtdRun<'_>> {
        let driver = self.fdtd.driver()?;
        if let Some(results) = driver.results_of(&Line3d(self.design.clone())) {
            return Some(FdtdRun { results, is_current: true, is_pair: self.design.is_coupled() });
        }
        let (line, results) = driver.latest()?;
        Some(FdtdRun { results, is_current: false, is_pair: line.is_coupled() })
    }

    /// [`Self::fdtd_run`], or what the run of the design has measured so far.
    fn fdtd_run_so_far(&self) -> Option<FdtdRun<'_>> {
        let live = self.fdtd.driver().and_then(|driver| driver.live_results());
        match (self.fdtd_run(), live) {
            (Some(run), _) if run.is_current => Some(run),
            (_, Some((config, results))) if config.runs_like(&Line3d(self.design.clone())) => {
                Some(FdtdRun { results, is_current: true, is_pair: config.is_coupled() })
            }
            (run, _) => run,
        }
    }

    /// What was changed since the last 3D results.
    fn changes_since_3d(&self) -> Option<String> {
        let (config, _) = self.fdtd.driver()?.latest()?;
        Some(short_list(&self.design.changes_in_3d_since(config, self.designer.unit)))
    }

    fn view_tab(tab: Tab) -> ViewTab<()> {
        let workbench = |hover| {
            OtherParts { workbench_of: tab.workbench_of(), ..OtherParts::default() }.workbench(()).hover(hover)
        };
        match tab {
            Tab::Calculator => ViewTab::new((), "Calculator")
                .hover("The layers and sizes of the line, and its impedance and loss"),
            Tab::Measurements => ViewTab::new((), "Measurements")
                .hover("What one size does to the impedance, the S-parameters, the loss, and what 3D measured. The \
                        numbers of a plot can be copied"),
            Tab::Workbench2d => {
                workbench("The voltage and electric field across the line, and the charge and current of hatched planes")
            }
            Tab::Workbench3d => workbench("The 3D scene, its layers and mesh, and the fields in it"),
        }
    }

    /// The tabs beside the one that shows, for the bar that it is in.
    fn other_parts(&self) -> OtherParts {
        let first = Tab::ALL.iter().position(|&tab| tab == self.tab).unwrap_or(0);
        let mut before: Vec<_> = self.tab.others().map(Self::view_tab).collect();
        let after = before.split_off(first);
        OtherParts { before, after, workbench_of: self.tab.workbench_of() }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&RenderState>) {
        let ctx = ui.ctx().clone();
        keep_state(&ctx, "line: design", &mut self.design);
        keep_state(&ctx, "line: goals", &mut self.goals);
        keep_state(&ctx, "line: frequency of the loss", &mut self.loss_ghz);
        let repaint = ctx.clone();
        if let Some(found) = self.search.advance(&self.design, move || repaint.request_repaint()) {
            self.design = found;
        }
        if self.search.is_running() {
            // So that nobody takes the size from before for the one that it finds
            let state = SolverState::Running { fraction: None, is_paused: false, other: None };
            report_solver(&ctx, || {
                SolverReport { name: "Size search", is_quick: true, starts: Starts::Elsewhere, state }
            });
        }
        self.quick.follow_in(&ctx, &self.design);
        self.fdtd.follow_in(&ctx, &Line3d(self.design.clone()), self.designer.unit);

        let parts = self.other_parts();
        let picked = if self.tab == Tab::Workbench3d && self.has_3d() {
            self.fdtd.workbench_ui(ui, parts, render_state)
        } else {
            self.fdtd.advance(&ctx);
            self.own_ui(ui, parts)
        };
        if let Some(tab) = picked.and_then(|i| self.tab.others().nth(i)) {
            self.show(tab);
            ctx.request_repaint();
        }
    }

    /// The tabs without the shell of the 3D Workbench. Returns which of the other tabs was clicked.
    fn own_ui(&mut self, ui: &mut egui::Ui, parts: OtherParts) -> Option<usize> {
        let progress = self.fdtd.driver().filter(|d| d.going().is_some()).map(|d| d.run_progress());
        let tabs = parts.around(vec![Self::view_tab(self.tab)]);
        let picked = ViewBar::new("line:view_bar", &tabs).pcb_palette(true).show(
            ui,
            PartView::Own(()),
            &self.profiler,
            |ui, is_narrow| {
                if let Some(progress) = &progress {
                    ui.separator();
                    ui.label("3D");
                    ui::run_progress_bar(ui, progress, is_narrow);
                }
            },
        );
        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| self.profiler.ui(ui));
        } else {
            match self.tab {
                Tab::Calculator => ui::main_area(ui, |ui| self.calculator_ui(ui)),
                Tab::Measurements => ui::main_area(ui, |ui| self.measurements_ui(ui)),
                Tab::Workbench2d => self.workbench_2d_ui(ui),
                Tab::Workbench3d => ui::main_area(ui, |ui| {
                    if self.fdtd.missing_ui(ui) {
                        self.show(Tab::Workbench3d);
                    }
                }),
            }
        }
        match picked {
            Some(PartView::Other(i)) => Some(i),
            _ => None,
        }
    }

    fn workbench_2d_ui(&mut self, ui: &mut egui::Ui) {
        let data = self.quick.results().map(|results| Workbench2dData {
            scene: Some(&results.scene),
            discrete: &results.discrete,
            report: &results.mesh,
            solutions: &results.solutions,
        });
        let is_solving = self.quick.is_solving();
        if self.design.is_hatched() {
            let modes = self.quick.results().map(|results| results.modes());
            let cut = Cut { data, solved: self.quick.solved().zip(modes), is_solving };
            self.hatch.ui(ui, &self.design, cut, &mut self.viewport_2d, self.designer.unit);
            return;
        }
        let add_header = |ui: &mut egui::Ui| {
            ui::title_bar(ui, "Across the Line", |ui| {
                ui.weak("The line is taken as endless, so every cut is the same").on_hover_text(
                    "With solid planes, nothing changes along the line. With a hatched one, this workbench also shows the \
                     charge and the current on the copper from above.",
                );
            });
        };
        self.viewport_2d.ui_with_header(ui, data, is_solving, add_header);
    }
}
