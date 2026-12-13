//! Dedicated native workbench host for live running EC-FDTD simulations (`remote_workbench`).
//!
//! Designed to be driven zero-copy by the Python bindings (`ec_fdtd_py`) or custom Rust loops
//! without test-suite boilerplate. Presents the standardised `[Remote View, Workbench, Profiler]`
//! page tabs via [`page_remote::RemoteViewer`] and [`visualiser_ui::app::VisualiserUi`]:
//! - **Remote View**: plots, tables, descriptions, info rows, and pass/fail metrics pushed by the
//!   caller.
//! - **Workbench**: live 3D/2D GPU fields together with the simulation setup, overlays, and
//!   optional declared `SceneGeometry` (`RunningWindow::set_scene_geometry`).
//! - **Profiler**: CPU/GPU timeline, flamegraph, and utilisation.
//!
//! `RunningWindow` and `PumpWindow` (on `winit`) host the window; `cargo run -p
//! remote_workbench` runs a demo.

pub mod window;

use std::{cell::RefCell, rc::Rc, sync::Arc, time::Duration};

use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};
pub use gpu_common::GpuContext;
pub use page_remote;
use page_remote::RemoteViewer;
pub use visualiser_ui;
use visualiser_ui::{
    app::VisualiserUi,
    camera::{Camera3D, CameraView},
    driver::{CustomSimulationDriver, FieldDataInspector, StepAction, WorkbenchPage},
    geometry_inspector::{InspectorDisplay, SceneGeometry},
    overlays::OverlayVisibility,
    report::{
        DescriptionSection, InfoRow, MetricCheck, PlotData, PolarPlotData, RadiationPattern3D,
        Report, TableData,
    },
    ui::{Dock, TabId, TabSpec, ViewId},
};
use window::{EguiApp, WinitApplication};
use winit::platform::{
    pump_events::{EventLoopExtPumpEvents, PumpStatus},
    run_on_demand::EventLoopExtRunOnDemand,
};

/// Window and initial workbench settings for launching `remote_workbench`.
#[derive(Clone, Debug)]
pub struct LaunchOptions {
    pub window_title: String,
    pub initial_size: Option<[f32; 2]>,
    pub steps_per_frame: usize,
    pub suggested_z_slice: Option<usize>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            window_title: "EC-FDTD 3D Remote Workbench".to_owned(),
            initial_size: Some([1440.0, 900.0]),
            steps_per_frame: 16,
            suggested_z_slice: None,
        }
    }
}

struct DesktopApp<D: WorkbenchPage>(VisualiserUi<D>);

impl<D: WorkbenchPage> EguiApp for DesktopApp<D> {
    fn on_init(&mut self, renderer: &mut egui_wgpu::Renderer, target_format: wgpu::TextureFormat) {
        self.0.on_egui_init(renderer, target_format);
    }

    fn on_ui(&mut self, ui: &mut egui::Ui) {
        self.0.render_ui(ui);
    }

    fn on_command_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        self.0.on_command_encoder(encoder, renderer);
    }
}

thread_local! {
    static DESKTOP_EVENT_LOOP: RefCell<Option<winit::event_loop::EventLoop<()>>> =
        const { RefCell::new(None) };
}

/// Initializes a native [`GpuContext`] synchronously using `pollster`.
pub fn init_wgpu_blocking() -> anyhow::Result<GpuContext> {
    pollster::block_on(GpuContext::new_default()).map_err(anyhow::Error::new)
}

fn require_surface_handles(ctx: &GpuContext) -> anyhow::Result<(wgpu::Instance, wgpu::Adapter)> {
    let instance = ctx
        .instance
        .clone()
        .ok_or_else(|| anyhow::anyhow!("GpuContext has no wgpu::Instance (created via from_device_queue)"))?;
    let adapter = ctx
        .adapter
        .clone()
        .ok_or_else(|| anyhow::anyhow!("GpuContext has no wgpu::Adapter (created via from_device_queue)"))?;
    Ok((instance, adapter))
}

/// Runs a native desktop window hosting `ui_app`, returning `ui_app` once the window closes.
///
/// Reuses a thread-local `winit::EventLoop` via `run_app_on_demand`, allowing repeated
/// `inspect_simulation` / `launch_driver` calls within one Rust or Python process.
pub fn launch_ui<'a, D: WorkbenchPage + 'a>(
    ctx: &GpuContext,
    mut ui_app: VisualiserUi<D>,
    options: LaunchOptions,
) -> anyhow::Result<VisualiserUi<D>> {
    let (instance, adapter) = require_surface_handles(ctx)?;
    ui_app.set_inspector_gpu(ctx.clone());
    ui_app.set_standalone_chrome(true);
    ui_app.set_steps_per_frame(options.steps_per_frame);

    let desktop_app = Rc::new(RefCell::new(DesktopApp(ui_app)));
    let ui_dyn: Rc<RefCell<dyn EguiApp + 'a>> = desktop_app.clone();

    let mut winit_app = WinitApplication::new(
        instance,
        ctx.device.clone(),
        adapter,
        ctx.queue.clone(),
        ui_dyn,
    )
    .with_title(options.window_title)
    .with_initial_size(options.initial_size);

    DESKTOP_EVENT_LOOP.with(|slot| -> anyhow::Result<()> {
        let mut guard = slot
            .try_borrow_mut()
            .map_err(|_| anyhow::anyhow!("Visualiser window is already open on this thread"))?;
        if guard.is_none() {
            let event_loop = winit::event_loop::EventLoop::new()?;
            event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);
            *guard = Some(event_loop);
        }
        let event_loop = guard.as_mut().unwrap();
        event_loop.run_app_on_demand(&mut winit_app)?;
        Ok(())
    })?;

    drop(winit_app);

    let recovered = Rc::try_unwrap(desktop_app)
        .map_err(|_| anyhow::anyhow!("Visualiser UI still had outstanding references on exit"))?
        .into_inner()
        .0;
    Ok(recovered)
}

/// Launches the native desktop visualiser for any [`WorkbenchPage`] and returns the driver
/// once the window closes.
pub fn launch_driver<'a, D: WorkbenchPage + 'a>(
    ctx: &GpuContext,
    driver: D,
    options: LaunchOptions,
) -> anyhow::Result<D> {
    let ui_app = VisualiserUi::with_driver(ctx.device.clone(), driver);
    let ui_app = launch_ui(ctx, ui_app, options)?;
    Ok(ui_app.into_driver())
}

/// Opens the native desktop visualiser on an existing [`Simulation`] zero-copy (sharing `ctx`'s
/// GPU buffers). Returns control to the caller once the window closes. `geometry` fills the 3D scene's geometry layers and the
/// Geometry tab, and must be the mesh `sim` was baked from.
pub fn inspect_simulation(
    ctx: &GpuContext,
    sim: &mut Simulation,
    title: impl Into<String>,
    read_only: bool,
    geometry: Option<Arc<SceneGeometry>>,
    options: LaunchOptions,
) -> anyhow::Result<()> {
    sim.flush();
    let action = if read_only {
        StepAction::ReadOnly
    } else {
        StepAction::ConstantSources {
            sample_stride: None,
        }
    };
    let mut driver = CustomSimulationDriver::from_borrowed(title, sim, action);
    if let Some(g) = geometry {
        driver = driver.with_scene_geometry(g).map_err(anyhow::Error::msg)?;
    }
    let _ = launch_driver(ctx, driver, options)?;
    Ok(())
}

/// Opens the native desktop visualiser in read-only mode to inspect any baked [`FieldData`]. `geometry` as for
/// [`inspect_simulation`].
pub fn inspect_field_data(
    ctx: &GpuContext,
    field_data: FieldData,
    title: impl Into<String>,
    geometry: Option<Arc<SceneGeometry>>,
    options: LaunchOptions,
) -> anyhow::Result<()> {
    let mut driver = FieldDataInspector::new(title, field_data);
    if let Some(g) = geometry {
        driver = driver.with_scene_geometry(g).map_err(anyhow::Error::msg)?;
    }
    let _ = launch_driver(ctx, driver, options)?;
    Ok(())
}

/// Non-blocking, script-owned native desktop visualiser window backed by `winit`'s
/// `EventLoopExtPumpEvents::pump_app_events`.
pub struct PumpWindow<D: WorkbenchPage + 'static> {
    desktop_app: Rc<RefCell<DesktopApp<D>>>,
    winit_app: WinitApplication<'static>,
}

impl<D: WorkbenchPage + 'static> PumpWindow<D> {
    pub fn open(
        ctx: &GpuContext,
        driver: D,
        options: LaunchOptions,
    ) -> anyhow::Result<Self> {
        let (instance, adapter) = require_surface_handles(ctx)?;
        let mut ui_app = VisualiserUi::with_driver(ctx.device.clone(), driver);
        ui_app.set_inspector_gpu(ctx.clone());
        ui_app.set_standalone_chrome(true);
        ui_app.set_steps_per_frame(options.steps_per_frame);

        let desktop_app = Rc::new(RefCell::new(DesktopApp(ui_app)));
        let ui_dyn: Rc<RefCell<dyn EguiApp + 'static>> = desktop_app.clone();

        let mut winit_app = WinitApplication::new(
            instance,
            ctx.device.clone(),
            adapter,
            ctx.queue.clone(),
            ui_dyn,
        )
        .with_title(options.window_title)
        .with_initial_size(options.initial_size)
        .with_pump_mode(true);

        DESKTOP_EVENT_LOOP.with(|slot| -> anyhow::Result<()> {
            let mut guard = slot
                .try_borrow_mut()
                .map_err(|_| anyhow::anyhow!("Visualiser window is already open on this thread"))?;
            if guard.is_none() {
                let event_loop = winit::event_loop::EventLoop::new()?;
                event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);
                *guard = Some(event_loop);
            }
            let event_loop = guard.as_mut().unwrap();
            let _ = event_loop.pump_app_events(Some(Duration::from_millis(16)), &mut winit_app);
            winit_app.request_redraw();
            let _ = event_loop.pump_app_events(Some(Duration::ZERO), &mut winit_app);
            Ok(())
        })?;

        Ok(Self {
            desktop_app,
            winit_app,
        })
    }

    pub fn is_open(&self) -> bool {
        !self.winit_app.is_closed() && self.winit_app.has_window()
    }

    pub fn set_window_title(&mut self, title: &str) {
        self.winit_app.set_window_title(title);
    }

    pub fn with_driver_mut<R>(&mut self, f: impl FnOnce(&mut D) -> R) -> R {
        let mut app = self.desktop_app.borrow_mut();
        f(app.0.driver_mut())
    }

    pub fn with_ui_mut<R>(&mut self, f: impl FnOnce(&mut VisualiserUi<D>) -> R) -> R {
        let mut app = self.desktop_app.borrow_mut();
        f(&mut app.0)
    }

    pub fn poll(&mut self, timeout: Duration, request_redraw: bool) -> anyhow::Result<bool> {
        if !self.is_open() {
            return Ok(false);
        }
        if request_redraw {
            self.winit_app.request_redraw();
        }
        DESKTOP_EVENT_LOOP.with(|slot| -> anyhow::Result<()> {
            let mut guard = slot
                .try_borrow_mut()
                .map_err(|_| anyhow::anyhow!("Event loop is currently borrowed"))?;
            if let Some(event_loop) = guard.as_mut() {
                let status = event_loop.pump_app_events(Some(timeout), &mut self.winit_app);
                if matches!(status, PumpStatus::Exit(_)) {
                    self.winit_app.close_window();
                }
            }
            Ok(())
        })?;
        Ok(self.is_open())
    }

    pub fn wait_until_closed(&mut self) -> anyhow::Result<()> {
        while self.poll(Duration::from_millis(16), false)? {}
        Ok(())
    }

    pub fn close(&mut self) {
        self.winit_app.close_window();
        DESKTOP_EVENT_LOOP.with(|slot| {
            if let Ok(mut guard) = slot.try_borrow_mut()
                && let Some(event_loop) = guard.as_mut()
            {
                let _ = event_loop.pump_app_events(Some(Duration::ZERO), &mut self.winit_app);
            }
        });
    }
}

impl<D: WorkbenchPage + 'static> Drop for PumpWindow<D> {
    fn drop(&mut self) {
        self.close();
    }
}

/// Dedicated zero-copy native window for inspecting a live running [`Simulation`].
///
/// Wraps [`PumpWindow<RemoteViewer>`] and keeps setup metadata, step/time, field probe
/// locations/sizes, current sources, PEC sheets, and lumped RLC overlays synchronized with the
/// live simulation while never taking ownership of `sim`.
pub struct RunningWindow {
    inner: PumpWindow<RemoteViewer>,
}

impl RunningWindow {
    pub fn open(
        ctx: &GpuContext,
        sim: &mut Simulation,
        options: LaunchOptions,
    ) -> anyhow::Result<Self> {
        sim.flush();
        let driver =
            RemoteViewer::from_simulation(&options.window_title, sim, options.suggested_z_slice);
        let inner = PumpWindow::open(ctx, driver, options)?;
        Ok(Self { inner })
    }

    pub fn is_open(&self) -> bool {
        self.inner.is_open()
    }

    pub fn sync_from_simulation(&mut self, sim: &mut Simulation) {
        sim.flush();
        self.inner.with_driver_mut(|d| d.sync_from_simulation(sim));
    }

    pub fn set_simulation(
        &mut self,
        sim: &mut Simulation,
        title: Option<String>,
        suggested_z: Option<usize>,
    ) {
        sim.flush();
        if let Some(t) = title.as_deref() {
            self.inner.set_window_title(t);
        }
        self.inner
            .with_driver_mut(|d| d.set_simulation(sim, title, suggested_z));
    }

    /// Attaches the declared scene and the mesh the displayed simulation was baked from (see
    /// [`RunningSimDriver::set_scene_geometry`]); `None` detaches it.
    pub fn set_scene_geometry(&mut self, geometry: Option<Arc<SceneGeometry>>) -> anyhow::Result<()> {
        self.inner
            .with_driver_mut(|d| d.set_scene_geometry(geometry))
            .map_err(|e| anyhow::anyhow!("scene geometry does not match the simulation: {e}"))
    }

    pub fn has_scene_geometry(&mut self) -> bool {
        self.inner
            .with_driver_mut(|d| d.scene_geometry_attached().is_some())
    }

    /// Visibility of the geometry, mesh and gizmo layers; `None` leaves a layer as it is.
    pub fn set_geometry_layers(
        &mut self,
        geometry: Option<bool>,
        mesh: Option<bool>,
        gizmos: Option<bool>,
    ) {
        self.inner
            .with_ui_mut(|ui| ui.set_geometry_layers(geometry, mesh, gizmos));
    }

    pub fn geometry_layers(&mut self) -> (bool, bool, bool) {
        self.inner.with_ui_mut(|ui| ui.geometry_layers())
    }

    pub fn set_show_inspector(&mut self, show: bool) {
        self.inner.with_ui_mut(|ui| ui.set_show_inspector(show));
    }

    pub fn inspector_display(&mut self) -> InspectorDisplay {
        self.inner.with_ui_mut(|ui| ui.inspector_display())
    }

    pub fn set_inspector_display(&mut self, display: InspectorDisplay) {
        self.inner
            .with_ui_mut(|ui| ui.set_inspector_display(display));
    }

    /// Every tab on offer: the Setup, Metrics, Plots, Geometry and Layers tabs that have something
    /// to show.
    pub fn tabs(&mut self) -> Vec<TabSpec> {
        self.inner.with_ui_mut(|ui| ui.tabs())
    }

    pub fn dock_open(&mut self, dock: Dock) -> bool {
        self.inner.with_ui_mut(|ui| ui.dock_open(dock))
    }

    pub fn set_dock_open(&mut self, dock: Dock, open: bool) {
        self.inner.with_ui_mut(|ui| ui.set_dock_open(dock, open));
    }

    /// The tab `dock` shows, or `None` when it offers none.
    pub fn active_tab(&mut self, dock: Dock) -> Option<TabId> {
        self.inner.with_ui_mut(|ui| ui.active_tab(dock))
    }

    /// Opens the dock holding tab `id` and selects it; see [`VisualiserUi::focus_tab`].
    pub fn focus_tab(&mut self, id: TabId) {
        self.inner.with_ui_mut(|ui| ui.focus_tab(id));
    }

    /// The non-profiler view currently selected (`REMOTE_VIEW` or `ViewId::WORKBENCH`).
    pub fn view(&mut self) -> ViewId {
        self.inner.with_ui_mut(|ui| ui.view())
    }

    /// Switches to `view` (`REMOTE_VIEW` or `ViewId::WORKBENCH`), hiding the profiler if open.
    pub fn set_view(&mut self, view: ViewId) {
        self.inner.with_ui_mut(|ui| ui.set_view(view));
    }

    /// Whether the Profiler tab is currently showing.
    pub fn showing_profiler(&mut self) -> bool {
        self.inner.with_ui_mut(|ui| ui.showing_profiler())
    }

    /// Shows or hides the Profiler tab.
    pub fn set_showing_profiler(&mut self, show: bool) {
        self.inner.with_ui_mut(|ui| ui.set_showing_profiler(show));
    }

    /// Sets the label of the page-specific tab (defaults to `"Remote View"`).
    pub fn set_view_title(&mut self, title: &str) {
        self.inner.with_driver_mut(|d| d.set_view_title(title));
    }

    pub fn set_title(&mut self, title: &str) {
        self.inner.with_driver_mut(|d| d.set_title(title));
        self.inner.set_window_title(title);
    }

    pub fn set_step(&mut self, step: usize) {
        self.inner.with_driver_mut(|d| d.set_step(step));
    }

    /// Turns the 3D camera to the isometric view or straight down an axis.
    pub fn snap_camera(&mut self, view: CameraView) {
        self.inner.with_ui_mut(|ui| ui.snap_camera(view));
    }

    pub fn set_camera_3d(&mut self, camera: Camera3D) {
        self.inner
            .with_ui_mut(|ui| ui.scene_viewport_mut().set_camera(camera));
    }

    pub fn overlay_visibility(&mut self) -> OverlayVisibility {
        self.inner.with_ui_mut(|ui| ui.overlay_visibility())
    }

    pub fn set_overlay_visibility(&mut self, vis: OverlayVisibility) {
        self.inner
            .with_ui_mut(|ui| ui.set_overlay_visibility(vis));
    }

    pub fn set_report(&mut self, report: Report) {
        self.inner.with_driver_mut(|d| d.set_report(report));
    }

    pub fn set_summary(&mut self, summary: impl Into<String>) {
        self.inner.with_driver_mut(|d| d.set_summary(summary));
    }

    pub fn add_description(&mut self, section: DescriptionSection) {
        self.inner.with_driver_mut(|d| d.add_description(section));
    }

    pub fn add_info(&mut self, row: InfoRow) {
        self.inner.with_driver_mut(|d| d.add_info(row));
    }

    pub fn add_metric(&mut self, check: MetricCheck) {
        self.inner.with_driver_mut(|d| d.add_metric(check));
    }

    pub fn add_table(&mut self, table: TableData) {
        self.inner.with_driver_mut(|d| d.add_table(table));
    }

    pub fn add_plot(&mut self, plot: PlotData) {
        self.inner.with_driver_mut(|d| d.add_plot(plot));
    }

    pub fn add_polar_plot(&mut self, plot: PolarPlotData) {
        self.inner.with_driver_mut(|d| d.add_polar_plot(plot));
    }

    pub fn set_polar_plots(
        &mut self,
        polar_plots: Vec<PolarPlotData>,
    ) {
        self.inner
            .with_driver_mut(|d| d.set_polar_plots(polar_plots));
    }

    pub fn set_radiation_pattern_3d(
        &mut self,
        pattern: Option<RadiationPattern3D>,
    ) {
        self.inner
            .with_driver_mut(|d| d.set_radiation_pattern_3d(pattern));
    }

    pub fn clear_report(&mut self) {
        self.inner.with_driver_mut(|d| d.clear_report());
    }

    pub fn poll(
        &mut self,
        sim: Option<&mut Simulation>,
        timeout: Duration,
        redraw: bool,
    ) -> anyhow::Result<bool> {
        if let Some(s) = sim {
            self.sync_from_simulation(s);
        }
        self.inner.poll(timeout, redraw)
    }

    pub fn wait_until_closed(&mut self) -> anyhow::Result<()> {
        self.inner.wait_until_closed()
    }

    pub fn close(&mut self) {
        self.inner.close();
    }
}
