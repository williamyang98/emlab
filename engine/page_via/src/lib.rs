//! The Via page of the workbench: one design, and what 2.5D and 3D give for it, beside each other.
//! @design(via_page)
//!
//! 2.5D follows the design ([`cuts`]), as it takes a fraction of a second. 3D runs when it is asked to ([`fdtd`]), and
//! goes on whichever tab shows. The optimisers of both ([`optimisers`]) run beside that, and 3D does
//! one thing at a time. The 3D Workbench has the shell of the other 3D pages, and the page draws the rest.

mod calculator;
mod circuit_strip;
pub mod cuts;
pub mod fdtd;
pub mod optimiser;
pub mod optimiser_runs;
mod optimiser_tab;
pub mod optimisers;
mod part_fields;
mod run_summary;
pub mod workbench_25d;

use design_runs::{Fit, Lazy3d, Status, short_list};
use egui_wgpu::RenderState;
use via_25d::Via25dConfig;
use via_design::{
    ComparedRun, ViaConfig, ViaPreset, ViaSolver, preview3d,
    ui::{
        designer::ViaDesigner,
        measurements::{MeasurementsState, compared_measurements_ui},
    },
};
use visualiser_ui::{
    kept_state::keep_state,
    solver_report::report_solver,
    driver::SimSource as _,
    profiler_panel::SharedProfiler,
    ui::{self, OtherParts, PartView, ViewBar, ViewTab},
};

use cuts::FollowingCuts;
use fdtd::{FdtdDriver, Going, Via3d};
use optimiser::OptimiserForm;
use optimisers::{Optimiser25d, Optimiser3d};
use workbench_25d::Workbench25d;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Calculator,
    Optimiser,
    Measurements,
    Workbench25d,
    Workbench3d,
}

impl Tab {
    pub const ALL: [Self; 5] = [
        Self::Calculator,
        Self::Optimiser,
        Self::Measurements,
        Self::Workbench25d,
        Self::Workbench3d,
    ];

    /// Which workbench it is, if it is one.
    fn workbench_of(self) -> &'static str {
        match self {
            Self::Calculator | Self::Optimiser | Self::Measurements => "",
            Self::Workbench25d => "2.5D",
            Self::Workbench3d => "3D",
        }
    }

    fn others(self) -> impl Iterator<Item = Self> {
        Self::ALL.into_iter().filter(move |&tab| tab != self)
    }
}

/// See the [crate].
pub struct ViaPage {
    tab: Tab,
    design: Via25dConfig,
    designer: ViaDesigner,
    cuts: FollowingCuts,
    fdtd: Lazy3d<Via3d>,
    pub optimiser_25d: Optimiser25d,
    pub optimiser_3d: Optimiser3d,
    /// What to optimise for. The runs are in [`Self::optimiser_25d`] and [`Self::optimiser_3d`].
    pub optimiser: OptimiserForm,
    /// What the Optimiser works with.
    pub optimiser_solver: ViaSolver,
    /// The design that [`Self::follow_design`] has seen last.
    followed_design: Via25dConfig,
    measurements: MeasurementsState,
    workbench_25d: Workbench25d,
    profiler: SharedProfiler,
}

impl ViaPage {
    pub fn new(render_state: &RenderState) -> Self {
        preview3d::install(render_state);
        let first = ViaConfig { resolution_m: ViaConfig::SWEEP_M[1], ..ViaConfig::from_preset(ViaPreset::FourLayer) };
        let design = Via25dConfig::from_via(first);
        Self {
            tab: Tab::Calculator,
            optimiser_25d: Optimiser25d::new(&design),
            optimiser_3d: Optimiser3d::default(),
            optimiser: OptimiserForm::default(),
            // It starts from a fit in 2.5D anyway
            optimiser_solver: ViaSolver::Fdtd3d,
            followed_design: design.clone(),
            design,
            designer: ViaDesigner::default(),
            cuts: FollowingCuts::default(),
            fdtd: Lazy3d::new(render_state),
            measurements: MeasurementsState::default(),
            workbench_25d: Workbench25d::default(),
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
        if tab == Tab::Workbench3d
            && let Some(driver) = self.need_fdtd()
        {
            driver.show_design();
        }
    }

    pub fn design(&self) -> &ViaConfig {
        &self.design.via
    }

    /// The design as 2.5D solves it.
    pub fn design_25d(&self) -> &Via25dConfig {
        &self.design
    }

    pub fn design_mut(&mut self) -> &mut ViaConfig {
        &mut self.design.via
    }

    /// The panels that edit the design.
    pub fn designer(&self) -> &ViaDesigner {
        &self.designer
    }

    /// Whether the 2.5D results are of the design.
    pub fn is_25d_solved(&self) -> bool {
        self.cuts.has_results_of(&self.design)
    }

    /// Whether 3D was needed so far.
    pub fn has_3d(&self) -> bool {
        self.driver().is_some()
    }

    /// The design that the 3D Workbench shows.
    pub fn live_3d_design(&self) -> Option<&ViaConfig> {
        self.driver().map(FdtdDriver::live_design)
    }

    /// How the 3D run is going, if one is.
    pub fn going_3d(&self) -> Option<Going> {
        self.driver()?.going()
    }

    /// Starts the design in 3D, or carries on with its run.
    pub fn run_3d(&mut self) {
        if let Some(driver) = self.need_fdtd() {
            driver.set_running(true);
        }
    }

    fn cancel_3d(&mut self) {
        if let Some(driver) = self.fdtd.driver_mut() {
            self.optimiser_3d.cancel(driver);
            driver.reset();
        }
    }

    /// Goes back to the design of the last 3D results.
    fn restore_design(&mut self) {
        if let Some((config, _)) = self.driver().and_then(FdtdDriver::latest) {
            self.design.via = config.clone();
        }
    }

    fn driver(&self) -> Option<&FdtdDriver> {
        self.fdtd.driver()
    }

    /// The 3D driver with the design in it. Makes it, unless there is one. `None` if that fails, which
    /// [`Lazy3d::error`] then explains.
    fn need_fdtd(&mut self) -> Option<&mut FdtdDriver> {
        self.fdtd.need(&self.design.via, self.designer.unit)
    }

    /// Which results fit the design.
    pub fn status(&self, now_s: f64) -> Status {
        Status {
            quick_name: ViaSolver::Cuts25d.name(),
            is_valid: self.design.validate().is_ok(),
            quick: self.cuts.fit(&self.design, now_s),
            has_quick_failed: self.cuts.error().is_some(),
            fdtd: self.fdtd.fit(&self.design.via),
            going: self.going_3d(),
        }
    }

    fn cuts_run(&self, status: &Status) -> Option<ComparedRun<'_>> {
        let run = self.cuts.results()?.measurements();
        Some(ComparedRun { run, is_current: status.quick == Fit::Current })
    }

    /// The 3D results of the design, or else those of the last run.
    fn fdtd_run(&self) -> Option<ComparedRun<'_>> {
        let driver = self.driver()?;
        let design = &self.design.via;
        if let Some(results) = driver.results_of(design) {
            return Some(ComparedRun { run: results.measurements(design), is_current: true });
        }
        let (config, results) = driver.latest()?;
        Some(ComparedRun { run: results.measurements(config), is_current: false })
    }

    /// [`Self::fdtd_run`], or what the run of the design has measured so far.
    fn fdtd_run_so_far(&self) -> Option<ComparedRun<'_>> {
        let live = self.driver().and_then(FdtdDriver::live_results);
        match (self.fdtd_run(), live) {
            (Some(run), _) if run.is_current => Some(run),
            (_, Some((config, results))) if *config == self.design.via => {
                Some(ComparedRun { run: results.measurements(config), is_current: true })
            }
            (run, _) => run,
        }
    }

    /// What was changed since the last 3D results.
    fn changes_since_3d(&self) -> Option<String> {
        let (config, _) = self.driver()?.latest()?;
        Some(short_list(&self.design.via.changes_since(config, self.designer.unit)))
    }

    /// Why 3D didn't run, if it didn't.
    fn error_3d(&self) -> Option<&str> {
        self.fdtd.error()
    }

    fn view_tab(&self, tab: Tab) -> ViewTab<()> {
        let workbench = |hover| {
            OtherParts { workbench_of: tab.workbench_of(), ..OtherParts::default() }.workbench(()).hover(hover)
        };
        match tab {
            Tab::Calculator => ViewTab::new((), "Calculator")
                .hover("The layers and sizes of the via, and its impedance"),
            Tab::Optimiser => ViewTab::new((), self.optimiser_title())
                .hover("Tunes several parameters at once, until the TDR is as close to the target as it gets"),
            Tab::Measurements => ViewTab::new((), "Measurements")
                .hover("The TDR, S-parameters and other plots of the results. The numbers of a plot can be copied"),
            Tab::Workbench25d => {
                workbench("The circuit of the via, and the voltage and electric field that its values come from")
            }
            Tab::Workbench3d => workbench("The 3D scene, its layers and mesh, and the fields in it"),
        }
    }

    /// The tabs beside the one that shows, for the bar that it is in.
    fn other_parts(&self) -> OtherParts {
        let first = Tab::ALL.iter().position(|&tab| tab == self.tab).unwrap_or(0);
        let mut before: Vec<_> = self.tab.others().map(|tab| self.view_tab(tab)).collect();
        let after = before.split_off(first);
        OtherParts { before, after, workbench_of: self.tab.workbench_of() }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&RenderState>) {
        let ctx = ui.ctx().clone();
        keep_state(&ctx, "via: design", &mut self.design);
        let inspected = self.inspected_runs();
        if self.design != self.followed_design {
            self.optimiser_25d.forget_tuned();
            self.follow_design();
        }
        self.designer.drive_feed_sizing(&ctx, &self.design.via);
        self.cuts.follow_in(&ctx, &self.design);
        self.fdtd.follow_in(&ctx, &self.design.via, self.designer.unit);

        let parts = self.other_parts();
        let picked = if self.tab == Tab::Workbench3d && self.has_3d() {
            self.fdtd.workbench_ui(ui, parts, render_state)
        } else {
            self.fdtd.advance(&ctx);
            self.own_ui(ui, parts)
        };
        self.advance_optimisers(&ctx);
        // After the page, so that it runs from the frame of the click on
        report_solver(&ctx, || self.optimiser_report());
        self.keep_newest_inspection(inspected);
        self.show_inspected_checks();
        if let Some(tab) = picked.and_then(|i| self.tab.others().nth(i)) {
            self.show(tab);
            ctx.request_repaint();
        }
    }

    /// The tabs without the shell of the 3D Workbench. Returns which of the other tabs was clicked.
    fn own_ui(&mut self, ui: &mut egui::Ui, parts: OtherParts) -> Option<usize> {
        let progress = self.driver().filter(|d| d.going().is_some()).map(|d| d.run_progress());
        let progress_25d = self.optimiser_25d.runs.progress_label();
        let tabs = parts.around(vec![self.view_tab(self.tab)]);
        let picked = ViewBar::new("via:view_bar", &tabs).pcb_palette(true).show(
            ui,
            PartView::Own(()),
            &self.profiler,
            |ui, is_narrow| {
                if let Some(label) = &progress_25d {
                    ui.separator();
                    ui.spinner();
                    ui.label(format!("2.5D: {label}"));
                }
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
                Tab::Optimiser => ui::main_area(ui, |ui| self.optimiser_ui(ui)),
                Tab::Measurements => ui::main_area(ui, |ui| self.measurements_ui(ui)),
                Tab::Workbench25d => self.workbench_25d_ui(ui),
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

    fn measurements_ui(&mut self, ui: &mut egui::Ui) {
        // Out of `self`, because the runs borrow the results
        let mut state = std::mem::take(&mut self.measurements);
        if let Some((name, changes, run)) = self.inspected_run() {
            let is_done = Self::inspection_bar(ui, &name, &changes);
            compared_measurements_ui(ui, "via:measurements", &mut state, &[run], run.run.config.port_ohms);
            self.measurements = state;
            if is_done {
                self.back_to_design();
            }
            return;
        }
        let status = self.status(ui.input(|i| i.time));
        let fdtd = self.fdtd_run_so_far();
        let runs: Vec<_> = [self.cuts_run(&status), fdtd].into_iter().flatten().collect();
        if fdtd.is_some_and(|run| !run.is_current)
            && let Some(changes) = self.changes_since_3d()
        {
            ui::title_bar(ui, "3D is of the design before", |ui| ui.weak(changes));
        }
        compared_measurements_ui(ui, "via:measurements", &mut state, &runs, self.design.via.port_ohms);
        self.measurements = state;
    }
}
