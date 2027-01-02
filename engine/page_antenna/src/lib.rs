//! The Antenna page of the workbench: an antenna made of traces on a board, and what a 3D simulation gives for it. It is
//! a patch, an inverted-F, a slot or a phased array of patches.
//!
//! 3D runs when it is asked to, and goes on whichever tab shows. A single antenna is driven with a pulse, once ([`fdtd`]). An array is driven with a sine, so that its beam can be steered while it runs ([`mod@array`]).
//! The length of a single antenna can be tuned to the target, in a few runs ([`tuner`]).

pub mod array;
mod calculator;
pub mod design;
pub mod drawing;
pub mod fdtd;
mod measurements;
mod plots;
pub mod tuner;

use antenna_3d::{AntennaConfig, AntennaResults};
use design_runs::{Fit, Going, Lazy3d, LazyShell, Status3d, short_list};
use egui_wgpu::RenderState;
use pcb_stackup::LengthUnit;
use phased_array_3d::{PhasedArrayConfig, PhasedArrayResults};
use visualiser_ui::{
    driver::SimSource as _,
    kept_state::keep_state,
    profiler_panel::SharedProfiler,
    solver_report::report_solver,
    ui::{self, OtherParts, PartView, PresetPicker, ViewBar, ViewTab},
};

use array::ArrayDriver;
use design::{AntennaDesign, AntennaKind, array_changes, single_changes};
use drawing::Drawing;
use fdtd::{Antenna3d, FdtdDriver};
use measurements::MeasurementsState;
use tuner::Tuner;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Calculator,
    Measurements,
    Workbench3d,
}

impl Tab {
    pub const ALL: [Self; 3] = [Self::Calculator, Self::Measurements, Self::Workbench3d];

    fn others(self) -> impl Iterator<Item = Self> {
        Self::ALL.into_iter().filter(move |&tab| tab != self)
    }

    fn workbench_of(self) -> &'static str {
        if self == Self::Workbench3d { "3D" } else { "" }
    }
}

/// What 3D gave for a single antenna.
struct SingleRun<'a> {
    /// With the target of the design, if the results are of it.
    config: AntennaConfig,
    results: &'a AntennaResults,
    /// Whether they are of the design, or of one before.
    is_current: bool,
}

/// See the [crate].
pub struct AntennaPage {
    tab: Tab,
    design: AntennaDesign,
    unit: LengthUnit,
    show_numbers: bool,
    picker: PresetPicker,
    /// The symbol of the size in use.
    marked: Option<String>,
    /// Of the last design that can be made.
    drawing: Option<Drawing>,
    /// The run of a single antenna.
    single: Lazy3d<Antenna3d>,
    tuner: Tuner,
    array: LazyShell<ArrayDriver>,
    /// Why there is no [`Self::array`], and for which design.
    array_error: Option<(PhasedArrayConfig, String)>,
    measurements: MeasurementsState,
    profiler: SharedProfiler,
}

impl AntennaPage {
    pub fn new(render_state: &RenderState) -> Self {
        Self {
            tab: Tab::Calculator,
            design: AntennaDesign::default(),
            unit: LengthUnit::Mm,
            show_numbers: true,
            picker: PresetPicker::default(),
            marked: None,
            drawing: None,
            single: Lazy3d::new(render_state),
            tuner: Tuner::default(),
            array: LazyShell::new(render_state),
            array_error: None,
            measurements: MeasurementsState::default(),
            profiler: SharedProfiler::default(),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.single.set_profiler(profiler.clone());
        self.array.set_profiler(profiler.clone());
        self.profiler = profiler;
    }

    pub fn tab(&self) -> Tab {
        self.tab
    }

    pub fn show(&mut self, tab: Tab) {
        self.tab = tab;
        if tab != Tab::Workbench3d {
            return;
        }
        if self.design.kind == AntennaKind::Array {
            if let Some(driver) = self.need_array() {
                driver.show_design();
            }
        } else if let Some(driver) = self.need_single() {
            driver.show_design();
        }
    }

    pub fn design(&self) -> &AntennaDesign {
        &self.design
    }

    pub fn design_mut(&mut self) -> &mut AntennaDesign {
        &mut self.design
    }

    /// The run of a patch or an inverted-F, if it was needed so far.
    pub fn single_driver(&self) -> Option<&FdtdDriver> {
        self.single.driver()
    }

    /// The run of an array, if it was needed so far.
    pub fn array_driver(&self) -> Option<&ArrayDriver> {
        self.array.driver()
    }

    fn need_single(&mut self) -> Option<&mut FdtdDriver> {
        self.single.need(&self.design.single()?, self.unit)
    }

    fn need_array(&mut self) -> Option<&mut ArrayDriver> {
        let design = &self.design.array;
        let make = |device, queue| {
            design.validate()?;
            ArrayDriver::new(device, queue, design.clone())
        };
        let made = self.array.need(make, |driver| driver.gpu_context().clone());
        self.array_error = made.err().map(|why| (design.clone(), why));
        let driver = self.array.driver_mut()?;
        driver.set_design(design);
        Some(driver)
    }

    /// Starts the design in 3D, or carries on with its run.
    pub fn run_3d(&mut self) {
        if self.design.kind == AntennaKind::Array {
            if let Some(driver) = self.need_array() {
                driver.set_running(true);
            }
        } else if let Some(driver) = self.need_single() {
            driver.set_running(true);
        }
    }

    /// Starts to change the length until the antenna resonates at the target. Not for an array.
    pub fn tune(&mut self) {
        let Some(config) = self.design.single() else { return };
        if let Some(driver) = self.single.need(&config, self.unit) {
            self.tuner.start(driver, config);
        }
    }

    pub fn tuner(&self) -> &Tuner {
        &self.tuner
    }

    /// Goes on with the tuning. The antenna that it finds replaces the one that it started from, also if another kind is
    /// shown by now.
    fn advance_tuner(&mut self) {
        let Some(driver) = self.single.driver_mut() else { return };
        if let Some(tuned) = self.tuner.advance(driver, &self.design) {
            let shown = self.design.kind;
            self.design.set_single(tuned);
            self.design.kind = shown;
        }
    }

    fn cancel_3d(&mut self) {
        if self.design.kind == AntennaKind::Array {
            if let Some(driver) = self.array.driver_mut() {
                driver.reset();
            }
        } else if let Some(driver) = self.single.driver_mut() {
            driver.reset();
        }
    }

    /// Goes back to the design of the last 3D results.
    fn restore_design(&mut self) {
        if let Some(design) = self.design.single() {
            let latest = self.single.driver().and_then(|driver| driver.latest_like(&design));
            if let Some((config, _)) = latest {
                self.design.set_single(config.clone());
            }
        } else if let Some(driver) = self.array.driver() {
            let label = self.design.array.label.clone();
            let live = driver.live_design().clone();
            self.design.array = PhasedArrayConfig { label, ntff_decay_cycles: None, ..live };
        }
    }

    /// How the run of the kind that is shown is going, if one is.
    pub fn going_3d(&self) -> Option<Going> {
        match self.design.kind {
            AntennaKind::Array => self.array.driver()?.going(),
            _ => self.single.driver()?.going(),
        }
    }

    fn is_going(&self) -> bool {
        self.going_3d().is_some()
    }

    /// How the 3D results fit the design.
    pub fn fit(&self) -> Fit {
        match self.design.single() {
            Some(config) => self.single.fit(&config),
            None => self.array.driver().map_or(Fit::Missing, |driver| driver.fit(&self.design.array)),
        }
    }

    pub fn status(&self) -> Status3d {
        Status3d {
            is_valid: self.design.validate().is_ok(),
            has_failed: self.error_3d().is_some(),
            fdtd: self.fit(),
            going: self.going_3d(),
        }
    }

    /// Why 3D didn't run, if it didn't.
    fn error_3d(&self) -> Option<&str> {
        if self.design.kind != AntennaKind::Array {
            return self.single.error();
        }
        let start_error = self.array_error.as_ref().map(|(_, why)| why.as_str());
        start_error.or_else(|| self.array.driver()?.error())
    }

    /// The results of the patch or the inverted-F, or else those of the last one of its kind.
    fn single_run(&self) -> Option<SingleRun<'_>> {
        let design = self.design.single()?;
        let driver = self.single.driver()?;
        if let Some(results) = driver.results_of(&design) {
            return Some(SingleRun { config: design, results, is_current: true });
        }
        let (config, results) = driver.latest_like(&design)?;
        Some(SingleRun { config: config.clone(), results, is_current: false })
    }

    /// [`Self::single_run`], or what the run of the design has measured so far.
    fn single_run_so_far(&self) -> Option<SingleRun<'_>> {
        let finished = self.single_run();
        if finished.as_ref().is_some_and(|run| run.is_current) {
            return finished;
        }
        let design = self.design.single()?;
        let live = self.single.driver().and_then(FdtdDriver::live_results);
        let live = live.filter(|(config, _)| config.gives_the_same(&design));
        live.map(|(_, results)| SingleRun { config: design, results, is_current: true }).or(finished)
    }

    /// The array that the last pattern is of, as it is steered now. Without one, the array of the design.
    fn shown_array(&self) -> (&PhasedArrayConfig, Option<&PhasedArrayResults>) {
        let driver = self.array.driver();
        let shown = driver.and_then(|driver| Some((driver.live_design(), driver.results()?)));
        shown.map_or((&self.design.array, None), |(config, results)| (config, Some(results)))
    }

    /// What was changed since the last 3D results.
    fn changes_since_3d(&self) -> Option<String> {
        let changes = match self.design.single() {
            Some(design) => {
                let (solved, _) = self.single.driver()?.latest_like(&design)?;
                single_changes(solved, &design, self.unit)
            }
            None => array_changes(self.array.driver()?.live_design(), &self.design.array, self.unit),
        };
        (!changes.is_empty()).then(|| short_list(&changes))
    }

    fn profile_runs_mut(&mut self) -> Option<&mut bool> {
        match self.design.kind {
            AntennaKind::Array => self.array.driver_mut().map(|driver| &mut driver.profile_runs),
            _ => self.single.driver_mut().map(FdtdDriver::profile_runs_mut),
        }
    }

    fn view_tab(&self, tab: Tab) -> ViewTab<()> {
        match tab {
            Tab::Calculator => {
                ViewTab::new((), "Calculator").hover("The antenna with its sizes, and how well it works")
            }
            Tab::Measurements => ViewTab::new((), "Measurements")
                .hover("S11, the impedance, the pattern and other plots of the results. The numbers of a plot can be copied"),
            Tab::Workbench3d => OtherParts { workbench_of: tab.workbench_of(), ..OtherParts::default() }
                .workbench(())
                .hover("The 3D scene, its layers and mesh, and the fields in it"),
        }
    }

    /// The tabs beside the one that shows, for the bar that it is in.
    fn other_parts(&self) -> OtherParts {
        let first = Tab::ALL.iter().position(|&tab| tab == self.tab).unwrap_or(0);
        let mut before: Vec<_> = self.tab.others().map(|tab| self.view_tab(tab)).collect();
        let after = before.split_off(first);
        OtherParts { before, after, workbench_of: self.tab.workbench_of() }
    }

    /// Hands the design to the run of its kind, and says how that does. The other one keeps what it has.
    fn follow_design(&mut self, ctx: &egui::Context) {
        if let Some(config) = self.design.single() {
            self.single.follow_in(ctx, &config, self.unit);
            return;
        }
        let design = &self.design.array;
        // Another design may work
        if self.array_error.as_ref().is_some_and(|(failed, _)| failed != design) {
            self.array_error = None;
        }
        if let Some(driver) = self.array.driver_mut() {
            driver.set_design(design);
        }
        let failed = self.array_error.as_ref().map(|(_, why)| why.as_str());
        report_solver(ctx, || array::report(self.array.driver(), failed, &self.design.array, self.unit));
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&RenderState>) {
        let ctx = ui.ctx().clone();
        keep_state(&ctx, "antenna: design", &mut self.design);
        self.follow_design(&ctx);

        let parts = self.other_parts();
        let is_array = self.design.kind == AntennaKind::Array;
        let in_workbench = self.tab == Tab::Workbench3d;
        let (shows_array, shows_single) = (
            in_workbench && is_array && self.array.driver().is_some(),
            in_workbench && !is_array && self.single.driver().is_some(),
        );
        if !shows_array {
            self.array.advance(&ctx);
        }
        if !shows_single {
            self.single.advance(&ctx);
        }
        self.advance_tuner();
        let picked = if shows_array {
            let picked = self.array.workbench_ui(ui, parts, render_state);
            // It can be steered there too
            if let Some(driver) = self.array.driver() {
                self.design.array = driver.design().clone();
            }
            picked
        } else if shows_single {
            self.single.workbench_ui(ui, parts, render_state)
        } else {
            self.own_ui(ui, parts)
        };
        if let Some(tab) = picked.and_then(|i| self.tab.others().nth(i)) {
            self.show(tab);
            ctx.request_repaint();
        }
    }

    /// The tabs without the shell of the 3D Workbench. Returns which of the other tabs was clicked.
    fn own_ui(&mut self, ui: &mut egui::Ui, parts: OtherParts) -> Option<usize> {
        let progress = self.is_going().then(|| match self.design.kind {
            AntennaKind::Array => self.array.driver().map(|driver| driver.run_progress()),
            _ => self.single.driver().map(|driver| driver.run_progress()),
        });
        let tabs = parts.around(vec![self.view_tab(self.tab)]);
        let bar = ViewBar::new("antenna:view_bar", &tabs);
        let picked = bar.show(ui, PartView::Own(()), &self.profiler, |ui, is_narrow| {
            if let Some(progress) = progress.flatten() {
                ui.separator();
                ui.label("3D");
                ui::run_progress_bar(ui, &progress, is_narrow);
            }
        });
        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| self.profiler.ui(ui));
        } else {
            ui::main_area(ui, |ui| match self.tab {
                Tab::Calculator => self.calculator_ui(ui),
                Tab::Measurements => self.measurements_ui(ui),
                Tab::Workbench3d => {
                    if LazyShell::<ArrayDriver>::missing_ui(ui, self.error_3d()) {
                        self.show(Tab::Workbench3d);
                    }
                }
            });
        }
        match picked {
            Some(PartView::Other(i)) => Some(i),
            _ => None,
        }
    }
}
