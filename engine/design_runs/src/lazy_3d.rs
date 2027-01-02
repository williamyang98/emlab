//! The 3D run with its workbench, made when it is first needed.

use egui_wgpu::RenderState;
use gpu_common::GpuContext;
use pcb_stackup::LengthUnit;
use visualiser_ui::{
    app::VisualiserUi,
    driver::WorkbenchPage,
    profiler_panel::SharedProfiler,
    solver_report::{SolverReport, SolverState, Starts, report_solver},
    ui::{self, OtherParts, icon_text, icons},
};

use crate::{FdtdDriver, Fit, Solver3d, short_list};

/// The button of a page that starts its design in 3D.
pub const RUN_3D: &str = "Run 3D";

/// The shell of the 3D Workbench around a driver. It is only made when it is first needed, so that the page opens sooner,
/// and the rest of it also works where 3D can't.
pub struct LazyShell<D: WorkbenchPage> {
    render_state: RenderState,
    shell: Option<VisualiserUi<D>>,
    profiler: SharedProfiler,
}

impl<D: WorkbenchPage> LazyShell<D> {
    pub fn new(render_state: &RenderState) -> Self {
        Self { render_state: render_state.clone(), shell: None, profiler: SharedProfiler::default() }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
        if let Some(shell) = &mut self.shell {
            shell.set_profiler(self.profiler.clone());
        }
    }

    pub fn driver(&self) -> Option<&D> {
        self.shell.as_ref().map(VisualiserUi::driver)
    }

    pub fn driver_mut(&mut self) -> Option<&mut D> {
        self.shell.as_mut().map(VisualiserUi::driver_mut)
    }

    /// Makes the shell with what `make_driver` gives, unless there is one.
    pub fn need(
        &mut self,
        make_driver: impl FnOnce(wgpu::Device, wgpu::Queue) -> Result<D, String>,
        gpu_of: impl FnOnce(&D) -> GpuContext,
    ) -> Result<(), String> {
        if self.shell.is_some() {
            return Ok(());
        }
        let RenderState { device, queue, .. } = &self.render_state;
        let driver = make_driver(device.clone(), queue.clone())?;
        let gpu = gpu_of(&driver);
        let mut shell = VisualiserUi::with_driver(device.clone(), driver);
        shell.set_inspector_gpu(gpu);
        shell.on_egui_init(&mut self.render_state.renderer.write(), self.render_state.target_format);
        shell.set_profiler(self.profiler.clone());
        self.shell = Some(shell);
        Ok(())
    }

    /// Lets the run go on while something else shows.
    pub fn advance(&mut self, ctx: &egui::Context) {
        if let Some(shell) = &mut self.shell {
            shell.advance(ctx);
        }
    }

    /// The 3D Workbench, with the tabs of `parts` in its bar. Returns which of those was clicked.
    pub fn workbench_ui(
        &mut self,
        ui: &mut egui::Ui,
        parts: OtherParts,
        render_state: Option<&RenderState>,
    ) -> Option<usize> {
        let shell = self.shell.as_mut()?;
        shell.set_other_parts(parts);
        shell.render_ui(ui);
        if let Some(render_state) = render_state {
            shell.sync_renderer(&mut render_state.renderer.write());
        }
        shell.take_picked_part()
    }

    /// In place of the workbench, while there is none, and `why`. Returns whether to try again.
    pub fn missing_ui(ui: &mut egui::Ui, why: Option<&str>) -> bool {
        ui::panel(ui, "3D Workbench", |ui| {
            ui.label(icon_text(icons::ICON_ERROR, why.unwrap_or("3D isn't ready.")));
            ui.button("Try again").clicked()
        })
    }
}

/// The [`FdtdDriver`] in its [`LazyShell`].
pub struct Lazy3d<S: Solver3d> {
    shell: LazyShell<FdtdDriver<S>>,
    /// Why there is none, and for which design.
    error: Option<(S::Design, String)>,
}

impl<S: Solver3d> Lazy3d<S> {
    pub fn new(render_state: &RenderState) -> Self {
        Self { shell: LazyShell::new(render_state), error: None }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.shell.set_profiler(profiler);
    }

    pub fn driver(&self) -> Option<&FdtdDriver<S>> {
        self.shell.driver()
    }

    pub fn driver_mut(&mut self) -> Option<&mut FdtdDriver<S>> {
        self.shell.driver_mut()
    }

    /// The driver with `design` in it. Makes it, unless there is one. `None` if that fails, which [`Self::error`] then
    /// explains.
    pub fn need(&mut self, design: &S::Design, unit: LengthUnit) -> Option<&mut FdtdDriver<S>> {
        let make = |device, queue| {
            S::validate(design)?;
            FdtdDriver::new(device, queue, design.clone())
        };
        let made = self.shell.need(make, |driver| driver.gpu_context().clone());
        self.error = made.err().map(|why| (design.clone(), why));
        self.sync(design, unit);
        self.driver_mut()
    }

    /// Hands the design to the driver, if there is one. Call it once a frame. Also reports how 3D is doing, so a page has
    /// nothing to do for that.
    pub fn follow_in(&mut self, ctx: &egui::Context, design: &S::Design, unit: LengthUnit) {
        self.sync(design, unit);
        report_solver(ctx, || {
            SolverReport { name: "3D", is_quick: false, starts: Starts::With(RUN_3D), state: self.state(design, unit) }
        });
    }

    fn state(&self, design: &S::Design, unit: LengthUnit) -> SolverState {
        let changes = |from| short_list(&S::changes(from, design, unit));
        if let Some((driver, going)) = self.driver().and_then(|driver| Some((driver, driver.going()?))) {
            let other = if going.is_optimiser {
                Some("the optimiser".to_owned())
            } else if S::gives_the_same(driver.live_design(), design) {
                None
            } else {
                Some(format!("a design before. Changed since: {}", changes(driver.live_design())))
            };
            return SolverState::Running { fraction: Some(going.fraction), is_paused: going.is_paused, other };
        }
        if self.fit(design) == Fit::Current {
            SolverState::Done
        } else if let Err(why) = S::validate(design) {
            SolverState::Impossible(why)
        } else if let Some(why) = self.error() {
            SolverState::Failed(why.to_owned())
        } else {
            let latest = self.driver().and_then(|driver| driver.latest_like(design));
            latest.map_or(SolverState::NotStarted, |(solved, _)| SolverState::Outdated(changes(solved)))
        }
    }

    fn sync(&mut self, design: &S::Design, unit: LengthUnit) {
        // Another design may work
        if self.error.as_ref().is_some_and(|(failed, _)| !S::gives_the_same(failed, design)) {
            self.error = None;
        }
        if let Some(driver) = self.driver_mut() {
            driver.set_design(design, unit);
        }
    }

    /// How the results fit `design`.
    pub fn fit(&self, design: &S::Design) -> Fit {
        let driver = self.driver();
        Fit::new(
            driver.is_some_and(|d| d.latest_like(design).is_some()),
            driver.is_some_and(|d| d.results_of(design).is_some()),
        )
    }

    /// Why there is no 3D.
    pub fn start_error(&self) -> Option<&str> {
        self.error.as_ref().map(|(_, why)| why.as_str())
    }

    /// Why 3D can't run, or why its last run failed.
    pub fn error(&self) -> Option<&str> {
        self.start_error().or_else(|| self.driver()?.error())
    }

    /// See [`LazyShell::advance`].
    pub fn advance(&mut self, ctx: &egui::Context) {
        self.shell.advance(ctx);
    }

    /// See [`LazyShell::workbench_ui`].
    pub fn workbench_ui(
        &mut self,
        ui: &mut egui::Ui,
        parts: OtherParts,
        render_state: Option<&RenderState>,
    ) -> Option<usize> {
        self.shell.workbench_ui(ui, parts, render_state)
    }

    /// See [`LazyShell::missing_ui`].
    pub fn missing_ui(&self, ui: &mut egui::Ui) -> bool {
        LazyShell::<FdtdDriver<S>>::missing_ui(ui, self.start_error())
    }
}
