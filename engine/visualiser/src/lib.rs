pub mod eframe_app;
pub mod window;

use std::{cell::RefCell, rc::Rc, time::Duration};

use ec_fdtd_3d::{runner::Setup, simulation::Simulation};
pub use gpu_common::WgpuContext;
pub use visualiser_ui;
use visualiser_ui::{
    app::{ViewerKind, VisualiserUi},
    driver::{CustomSimulationDriver, SetupInspector, SimulationDriver, StepAction},
};
use window::{EguiApp, WinitApplication};
use winit::platform::{
    pump_events::{EventLoopExtPumpEvents, PumpStatus},
    run_on_demand::EventLoopExtRunOnDemand,
};

/// Window and initial viewer settings for launching the native desktop visualiser.
#[derive(Clone, Debug)]
pub struct LaunchOptions {
    pub window_title: String,
    pub initial_size: Option<[f32; 2]>,
    pub viewer_kind: ViewerKind,
    pub steps_per_frame: usize,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            window_title: "EC-FDTD 3D Visualiser".to_owned(),
            initial_size: Some([1280.0, 800.0]),
            viewer_kind: ViewerKind::Volume3D,
            steps_per_frame: 16,
        }
    }
}

struct DesktopApp<D: SimulationDriver>(VisualiserUi<D>);

impl<D: SimulationDriver> EguiApp for DesktopApp<D> {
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

/// Initializes a native [`WgpuContext`] synchronously using `pollster`.
pub fn init_wgpu_blocking() -> anyhow::Result<WgpuContext> {
    pollster::block_on(WgpuContext::new_default()).map_err(anyhow::Error::msg)
}

/// Runs a native desktop window hosting `ui_app`, returning `ui_app` once the window closes.
///
/// Reuses a thread-local `winit::EventLoop` via `run_app_on_demand`, allowing repeated
/// `inspect_simulation` / `run_simulation_visualiser` calls within one Rust or Python process.
pub fn launch_ui<'a, D: SimulationDriver + 'a>(
    ctx: &WgpuContext,
    mut ui_app: VisualiserUi<D>,
    options: LaunchOptions,
) -> anyhow::Result<VisualiserUi<D>> {
    ui_app.set_viewer_kind(options.viewer_kind);
    ui_app.set_steps_per_frame(options.steps_per_frame);

    let desktop_app = Rc::new(RefCell::new(DesktopApp(ui_app)));
    let ui_dyn: Rc<RefCell<dyn EguiApp + 'a>> = desktop_app.clone();

    let mut winit_app = WinitApplication::new(
        ctx.instance.clone(),
        ctx.device.clone(),
        ctx.adapter.clone(),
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

/// Launches the native desktop visualiser for any [`SimulationDriver`] and returns the driver
/// once the window closes.
pub fn launch_driver<'a, D: SimulationDriver + 'a>(
    ctx: &WgpuContext,
    driver: D,
    options: LaunchOptions,
) -> anyhow::Result<D> {
    let ui_app = VisualiserUi::with_driver(ctx.device.clone(), ctx.queue.clone(), driver);
    let ui_app = launch_ui(ctx, ui_app, options)?;
    Ok(ui_app.into_driver())
}

/// Opens the native desktop visualiser on an existing [`Simulation`] zero-copy (sharing `ctx`'s
/// GPU buffers). Returns control to the caller once the window closes.
///
/// When `read_only` is `false`, the viewer starts paused and allows interactive `Start`/`Step`/`Reset`
/// using constant source values; when `read_only` is `true`, mutation controls are disabled.
pub fn inspect_simulation(
    ctx: &WgpuContext,
    sim: &mut Simulation,
    title: impl Into<String>,
    read_only: bool,
    options: LaunchOptions,
) -> anyhow::Result<()> {
    sim.flush();
    let action = if read_only {
        StepAction::ReadOnly
    } else {
        StepAction::ConstantSources {
            record_stride: None,
        }
    };
    let driver = CustomSimulationDriver::from_borrowed(title, sim, action);
    let _ = launch_driver(ctx, driver, options)?;
    Ok(())
}

/// Opens the native desktop visualiser on an existing [`Simulation`] zero-copy with a custom
/// stepping callback invoked on every `Step` / `Start` frame (e.g., a custom Rust or Python loop).
pub fn run_simulation_visualiser<'a, F>(
    ctx: &WgpuContext,
    sim: &'a mut Simulation,
    title: impl Into<String>,
    options: LaunchOptions,
    on_step: F,
) -> anyhow::Result<()>
where
    F: FnMut(&mut Simulation, usize) -> Result<(), String> + 'a,
{
    sim.flush();
    let driver = CustomSimulationDriver::with_callback(
        title,
        visualiser_ui::driver::SimulationRef::Borrowed(sim),
        on_step,
    );
    let _ = launch_driver(ctx, driver, options)?;
    Ok(())
}

/// Opens the native desktop visualiser in read-only mode to inspect any baked [`Setup`].
pub fn inspect_setup(
    ctx: &WgpuContext,
    setup: &Setup,
    title: impl Into<String>,
    options: LaunchOptions,
) -> anyhow::Result<()> {
    let driver = SetupInspector::new(title, setup);
    let _ = launch_driver(ctx, driver, options)?;
    Ok(())
}

/// Non-blocking, script-owned native desktop visualiser window backed by `winit`'s
/// `EventLoopExtPumpEvents::pump_app_events`.
///
/// Allows an external Rust or Python (sync or `asyncio`) loop to stay in control of execution
/// while periodically pumping OS/GUI events and rendering zero-copy GPU fields at near-zero
/// overhead.
pub struct PumpWindow<D: SimulationDriver + 'static> {
    desktop_app: Rc<RefCell<DesktopApp<D>>>,
    winit_app: WinitApplication<'static>,
}

impl<D: SimulationDriver + 'static> PumpWindow<D> {
    /// Opens a native desktop window hosting `driver` and pumps initial creation/paint events.
    pub fn open(ctx: &WgpuContext, driver: D, options: LaunchOptions) -> anyhow::Result<Self> {
        let mut ui_app = VisualiserUi::with_driver(ctx.device.clone(), ctx.queue.clone(), driver);
        ui_app.set_viewer_kind(options.viewer_kind);
        ui_app.set_steps_per_frame(options.steps_per_frame);

        let desktop_app = Rc::new(RefCell::new(DesktopApp(ui_app)));
        let ui_dyn: Rc<RefCell<dyn EguiApp + 'static>> = desktop_app.clone();

        let winit_app = WinitApplication::new(
            ctx.instance.clone(),
            ctx.device.clone(),
            ctx.adapter.clone(),
            ctx.queue.clone(),
            ui_dyn,
        )
        .with_title(options.window_title)
        .with_initial_size(options.initial_size)
        .with_pump_mode(true);

        let mut win = Self {
            desktop_app,
            winit_app,
        };
        // Pump once to trigger `resumed` (creates OS window) and a second time to draw frame 0.
        win.pump_internal(Duration::ZERO, false)?;
        if win.is_open() {
            win.pump_internal(Duration::ZERO, true)?;
        }
        Ok(win)
    }

    pub fn is_open(&self) -> bool {
        !self.winit_app.is_closed()
    }

    pub fn set_window_title(&mut self, title: &str) {
        self.winit_app.set_window_title(title);
    }

    /// Borrows the underlying [`VisualiserUi`] mutably, automatically rebinding 2D/3D viewers
    /// if the mutation requested a grid rebind.
    pub fn with_ui_mut<R>(&mut self, f: impl FnOnce(&mut VisualiserUi<D>) -> R) -> R {
        let mut app = self.desktop_app.borrow_mut();
        let res = f(&mut app.0);
        if app.0.driver_mut().take_grid_rebind() {
            app.0.rebind_viewers();
        }
        res
    }

    /// Borrows the underlying driver mutably, automatically rebinding 2D/3D viewers if the
    /// driver replaced its active GPU grid buffers.
    pub fn with_driver_mut<R>(&mut self, f: impl FnOnce(&mut D) -> R) -> R {
        self.with_ui_mut(|ui_app| f(ui_app.driver_mut()))
    }

    /// Pumps pending OS/GUI events and optionally renders one frame, returning `true` while the
    /// window remains open and `false` once closed.
    ///
    /// Pass `Duration::ZERO` for strictly non-blocking polling from a simulation or `asyncio` loop.
    pub fn poll(&mut self, timeout: Duration, request_redraw: bool) -> anyhow::Result<bool> {
        if !self.is_open() {
            return Ok(false);
        }
        self.pump_internal(timeout, request_redraw)?;
        Ok(self.is_open())
    }

    /// Keeps pumping the window interactively until the user closes it.
    pub fn wait_until_closed(&mut self) -> anyhow::Result<()> {
        while self.is_open() {
            self.pump_internal(Duration::from_millis(16), false)?;
        }
        Ok(())
    }

    /// Closes the OS window immediately and pumps pending destruction messages.
    pub fn close(&mut self) {
        if self.winit_app.has_window() || !self.winit_app.is_closed() {
            self.winit_app.close_window();
            let _ = self.pump_internal(Duration::ZERO, false);
        }
    }

    fn pump_internal(&mut self, timeout: Duration, request_redraw: bool) -> anyhow::Result<()> {
        if request_redraw {
            self.winit_app.request_redraw();
        }
        DESKTOP_EVENT_LOOP.with(|slot| -> anyhow::Result<()> {
            let mut guard = slot
                .try_borrow_mut()
                .map_err(|_| anyhow::anyhow!("Visualiser event loop is already borrowed"))?;
            if guard.is_none() {
                let event_loop = winit::event_loop::EventLoop::new()?;
                event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);
                *guard = Some(event_loop);
            }
            let event_loop = guard.as_mut().unwrap();
            let status = event_loop.pump_app_events(Some(timeout), &mut self.winit_app);
            if matches!(status, PumpStatus::Exit(_)) {
                self.winit_app.close_window();
            }
            Ok(())
        })
    }
}

impl<D: SimulationDriver + 'static> Drop for PumpWindow<D> {
    fn drop(&mut self) {
        self.close();
    }
}
