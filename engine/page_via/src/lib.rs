//! The Via page of the workbench: one design, and what 2.5D and 3D give for it, beside each other.
//! @design(via_page)
//!
//! 2.5D follows the design ([`cuts`]), as it takes a fraction of a second. 3D runs when it is asked to ([`fdtd`]), and
//! goes on whichever tab shows. The searches and optimisers of both ([`searches`]) run beside that, and 3D does
//! one thing at a time. The 3D Workbench has the shell of the other 3D pages, and the page draws the rest.

mod calculator;
pub mod cuts;
pub mod fdtd;
pub mod optimiser;
pub mod optimiser_runs;
mod run_summary;
mod search_tabs;
pub mod searches;
pub mod status;

use egui_wgpu::RenderState;
use electrostatic_2d_ui::{Viewport2d, Workbench2dData};
use via_25d::Via25dConfig;
use via_design::{
    ComparedRun, ViaConfig, ViaPreset, ViaSolver, preview3d,
    ui::{
        designer::ViaDesigner,
        measurements::{MeasurementsState, compared_measurements_ui},
    },
};
use visualiser_ui::{
    app::VisualiserUi,
    driver::SimSource as _,
    profiler_panel::SharedProfiler,
    ui::{self, OtherParts, PartView, ViewBar, ViewTab, icon_text, icons},
};

use cuts::FollowingCuts;
use fdtd::{FdtdDriver, Going};
use optimiser::OptimiserForm;
use searches::{Searches3d, Searches25d};
use status::{Fit, Status, short_list};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Calculator,
    Optimiser,
    Search,
    Measurements,
    Workbench25d,
    Workbench3d,
}

impl Tab {
    pub const ALL: [Self; 6] = [
        Self::Calculator,
        Self::Optimiser,
        Self::Search,
        Self::Measurements,
        Self::Workbench25d,
        Self::Workbench3d,
    ];

    /// Which workbench it is, if it is one.
    fn workbench_of(self) -> &'static str {
        match self {
            Self::Calculator | Self::Optimiser | Self::Search | Self::Measurements => "",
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
    render_state: RenderState,
    tab: Tab,
    design: Via25dConfig,
    designer: ViaDesigner,
    cuts: FollowingCuts,
    /// Made when it is first needed, so that 2.5D also works where 3D can't.
    fdtd: Option<VisualiserUi<FdtdDriver>>,
    /// Why there is no 3D.
    fdtd_error: Option<String>,
    pub searches_25d: Searches25d,
    pub searches_3d: Searches3d,
    /// What to optimise for. The runs are in [`Self::searches_25d`] and [`Self::searches_3d`].
    pub optimiser: OptimiserForm,
    /// What the Optimiser works with.
    pub optimiser_solver: ViaSolver,
    /// What the Parameter Search works with, and the buttons beside the parameters.
    pub search_solver: ViaSolver,
    /// The last search was started beside its parameter, and the design wasn't edited since.
    has_inline_search: bool,
    /// The design that [`Self::follow_design`] has seen last.
    followed_design: Via25dConfig,
    measurements: MeasurementsState,
    cuts_viewport: Viewport2d,
    shown_cut: usize,
    profiler: SharedProfiler,
}

impl ViaPage {
    pub fn new(render_state: &RenderState) -> Self {
        preview3d::install(render_state);
        let first = ViaConfig { resolution_m: ViaConfig::SWEEP_M[1], ..ViaConfig::from_preset(ViaPreset::FourLayer) };
        let design = Via25dConfig::from_via(first);
        Self {
            render_state: render_state.clone(),
            tab: Tab::Calculator,
            searches_25d: Searches25d::new(&design),
            searches_3d: Searches3d::new(&design.via),
            optimiser: OptimiserForm::default(),
            // It starts from a fit in 2.5D anyway
            optimiser_solver: ViaSolver::Fdtd3d,
            search_solver: ViaSolver::Cuts25d,
            has_inline_search: false,
            followed_design: design.clone(),
            design,
            designer: ViaDesigner::default(),
            cuts: FollowingCuts::default(),
            fdtd: None,
            fdtd_error: None,
            measurements: MeasurementsState::default(),
            cuts_viewport: Viewport2d::default(),
            shown_cut: 0,
            profiler: SharedProfiler::default(),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
        if let Some(shell) = &mut self.fdtd {
            shell.set_profiler(self.profiler.clone());
        }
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
        self.fdtd.is_some()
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
        if let Some(shell) = &mut self.fdtd {
            self.searches_3d.cancel(shell.driver_mut());
            shell.driver_mut().reset();
        }
    }

    /// Goes back to the design of the last 3D results.
    fn restore_design(&mut self) {
        if let Some((config, _)) = self.driver().and_then(FdtdDriver::latest) {
            self.design.via = config.clone();
        }
    }

    fn driver(&self) -> Option<&FdtdDriver> {
        self.fdtd.as_ref().map(VisualiserUi::driver)
    }

    /// The 3D driver with the design in it. Makes it, unless there is one. `None` if that fails, which
    /// [`Self::fdtd_error`] then explains.
    fn need_fdtd(&mut self) -> Option<&mut FdtdDriver> {
        if self.fdtd.is_none() {
            match self.make_fdtd() {
                Ok(shell) => (self.fdtd, self.fdtd_error) = (Some(shell), None),
                Err(why) => self.fdtd_error = Some(why),
            }
        }
        self.sync_design();
        self.fdtd.as_mut().map(VisualiserUi::driver_mut)
    }

    fn make_fdtd(&self) -> Result<VisualiserUi<FdtdDriver>, String> {
        let RenderState { device, queue, .. } = &self.render_state;
        self.design.via.validate()?;
        let driver = FdtdDriver::new(device.clone(), queue.clone(), self.design.via.clone())?;
        let gpu = driver.gpu_context().clone();
        let mut shell = VisualiserUi::with_driver(device.clone(), driver);
        shell.set_inspector_gpu(gpu);
        shell.on_egui_init(&mut self.render_state.renderer.write(), self.render_state.target_format);
        shell.set_profiler(self.profiler.clone());
        Ok(shell)
    }

    fn sync_design(&mut self) {
        if let Some(shell) = &mut self.fdtd {
            shell.driver_mut().set_design(&self.design.via, self.designer.unit);
        }
    }

    /// Which results fit the design.
    pub fn status(&self, now_s: f64) -> Status {
        let is_valid = self.design.validate().is_ok();
        let fit = |is_there: bool, is_current: bool| match (is_there, is_current) {
            (_, true) => Fit::Current,
            (true, false) => Fit::Outdated,
            (false, false) => Fit::Missing,
        };
        let has_cuts = self.cuts.results().is_some();
        let driver = self.driver();
        Status {
            is_valid,
            cuts: fit(has_cuts, has_cuts && self.cuts.is_current(&self.design, now_s)),
            has_cuts_failed: self.cuts.error().is_some(),
            fdtd: fit(
                driver.is_some_and(|d| d.latest().is_some()),
                driver.is_some_and(|d| d.results_of(&self.design.via).is_some()),
            ),
            going: self.going_3d(),
        }
    }

    fn cuts_run(&self, status: &Status) -> Option<ComparedRun<'_>> {
        let run = self.cuts.results()?.measurements();
        Some(ComparedRun { run, is_current: status.cuts == Fit::Current })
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
        self.fdtd_error.as_deref().or_else(|| self.driver()?.error())
    }

    fn view_tab(&self, tab: Tab) -> ViewTab<()> {
        let workbench = |hover| {
            OtherParts { workbench_of: tab.workbench_of(), ..OtherParts::default() }.workbench(()).hover(hover)
        };
        match tab {
            Tab::Calculator => ViewTab::new((), "Calculator"),
            Tab::Optimiser => ViewTab::new((), self.optimiser_title())
                .hover("Tunes several parameters at once, until the TDR is as close to the target as it gets"),
            Tab::Search => ViewTab::new((), self.search_title())
                .hover("Changes one parameter until one number is what you want"),
            Tab::Measurements => ViewTab::new((), "Measurements"),
            Tab::Workbench25d => workbench("The cuts that 2.5D solves, with their mesh and fields"),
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
        let inspected = self.inspected_runs();
        if self.design != self.followed_design {
            self.has_inline_search &= self.searches_25d.search.is_running() || self.searches_3d.search.is_running();
            self.follow_design();
        }
        self.designer.drive_feed_sizing(&ctx, &self.design.via);
        let repaint = ctx.clone();
        self.cuts.follow(&self.design, ctx.input(|i| i.time), move || repaint.request_repaint());
        self.sync_design();

        let parts = self.other_parts();
        let picked = match (self.tab, &mut self.fdtd) {
            (Tab::Workbench3d, Some(shell)) => {
                shell.set_other_parts(parts);
                shell.render_ui(ui);
                if let Some(render_state) = render_state {
                    shell.sync_renderer(&mut render_state.renderer.write());
                }
                shell.take_picked_part()
            }
            (_, shell) => {
                if let Some(shell) = shell {
                    shell.advance(&ctx);
                }
                self.own_ui(ui, parts)
            }
        };
        self.advance_searches(&ctx);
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
        let progress_25d = self.searches_25d.progress_label();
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
                Tab::Search => ui::main_area(ui, |ui| self.search_tab_ui(ui)),
                Tab::Measurements => ui::main_area(ui, |ui| self.measurements_ui(ui)),
                Tab::Workbench25d => self.workbench_25d_ui(ui),
                Tab::Workbench3d => ui::main_area(ui, |ui| {
                    ui::panel(ui, "3D Workbench", |ui| {
                        let why = self.fdtd_error.as_deref().unwrap_or("3D isn't ready.");
                        ui.label(icon_text(icons::ICON_ERROR, why));
                        if ui.button("Try again").clicked() {
                            self.show(Tab::Workbench3d);
                        }
                    });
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

    fn workbench_25d_ui(&mut self, ui: &mut egui::Ui) {
        // Taken out, as they are drawn while the results are borrowed
        let mut viewport = std::mem::take(&mut self.cuts_viewport);
        let mut shown = self.shown_cut;
        let mut is_done = false;
        let inspected = self.inspected_cuts().is_some().then(|| self.inspected_run()).flatten();
        // Of the run that is looked at, or else of the design
        let results = self.inspected_cuts().map(|(_, results)| results).or(self.cuts.results());
        let names: Vec<&str> = results.iter().flat_map(|r| &r.slices).map(|s| s.name.as_str()).collect();
        if shown >= names.len() {
            shown = 0;
        }
        let data = results.and_then(|r| r.slices.get(shown)).map(|cut| Workbench2dData {
            scene: Some(&cut.scene),
            discrete: &cut.discrete,
            report: &cut.mesh,
            solutions: &cut.solutions,
        });
        viewport.ui_with_header(ui, data, self.cuts.is_solving(), |ui| {
            if let Some((name, changes, _)) = &inspected {
                is_done = Self::inspection_bar(ui, name, changes);
            }
            if !names.is_empty() {
                ui::page_tabs(ui, |ui| {
                    ui::tab_strip(ui, "via:cuts", names.iter().copied(), &mut shown, true);
                });
            }
        });
        (self.cuts_viewport, self.shown_cut) = (viewport, shown);
        if is_done {
            self.back_to_design();
        }
    }
}
