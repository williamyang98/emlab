use std::{cell::RefCell, rc::Rc, sync::{Arc, Mutex}};
use cgmath::{Vector2, Vector3};
use futures::{SinkExt, channel::mpsc};
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    runner::{Engine, GpuCurrentSource, Setup},
};
use gpu_common::primitives::Axis3D;
use visualiser::{
    ec_fdtd_3d_viewer::GridViewer,
    volume_viewer::VolumeViewer,
    window::{EguiApp, UserEvent, WinitApplication},
};

fn default_pml_config() -> PmlConfig {
    let mut pml = PmlConfig::uniform(12);
    // Keep the 8..24 z-source clear of the +/-z PML slabs on the 32-cell-tall grid.
    pml.thickness.z = PmlFaceThickness::uniform(6);
    pml
}

#[derive(Clone, Copy, Debug)]
enum ExecutorCommand {
    Start,
    Stop,
    Reset,
    Step,
    SetPml(bool),
    Terminate,
}

#[derive(Default, Clone, Debug)]
struct Statistics {
    pub current_step: usize,
    pub is_running: bool,
    pub pml_enabled: bool,
}

struct Executor {
    pub setup: Arc<Mutex<Setup>>,
    pub stats: Arc<Mutex<Statistics>>,
    pub rx_commands: mpsc::Receiver<ExecutorCommand>,
    pub tx_commands: winit::event_loop::EventLoopProxy<UserEvent>,
    pub engine: Engine,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub wgpu_lock: Arc<Mutex<()>>,
}

impl Executor {
    pub fn new(
        setup: Arc<Mutex<Setup>>,
        stats: Arc<Mutex<Statistics>>,
        rx_commands: mpsc::Receiver<ExecutorCommand>,
        tx_commands: winit::event_loop::EventLoopProxy<UserEvent>,
        device: wgpu::Device, queue: wgpu::Queue,
        wgpu_lock: Arc<Mutex<()>>,
    ) -> Self {
        let engine = Engine::new(device.clone());
        Self {
            setup,
            stats,
            rx_commands,
            tx_commands,
            engine,
            device,
            queue,
            wgpu_lock,
        }
    }

    async fn init(&mut self) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        self.engine.bake_materials_to_gpu(&self.queue, &mut setup);
        self.engine.copy_bake_materials_to_cpu(&self.queue, &mut setup).await;
    }

    fn step(&mut self, total_steps: usize) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        for _ in 0..total_steps {
            self.engine.step_fdtd(&self.queue, &mut setup);
            self.stats.lock().unwrap().current_step += 1;
        }

        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }).unwrap();
    }

    fn reset(&mut self) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();
        setup.grid.clear_fields();
        self.engine.copy_voltage_current_to_gpu(&self.queue, &setup);
        stats.current_step = 0;
        setup.sources[0].cpu.value = 1.0;
    }

    fn set_pml(&mut self, enabled: bool) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();
        setup.grid.pml = if enabled {
            default_pml_config()
        } else {
            PmlConfig::disabled()
        };
        stats.pml_enabled = enabled;
        self.engine.bake_materials_to_gpu(&self.queue, &mut setup);
    }

    pub async fn run(&mut self) {
        const RUNNING_STEP_STRIDE: usize = 32;
        self.init().await;
        loop {
            let command = if !self.stats.lock().unwrap().is_running {
                let command = self.rx_commands.recv().await;
                match command {
                    Ok(command) => Some(command),
                    Err(err) => {
                        log::error!("Command receive channel closed on executor: {:?}", err);
                        break;
                    },
                }
            } else {
                match self.rx_commands.try_recv() {
                    Ok(command) => Some(command),
                    Err(err) => match err {
                        mpsc::TryRecvError::Empty => None,
                        mpsc::TryRecvError::Closed => break,
                    },
                }
            };

            let total_steps = match command {
                Some(ExecutorCommand::Start) => {
                    self.stats.lock().unwrap().is_running = true;
                    RUNNING_STEP_STRIDE
                },
                Some(ExecutorCommand::Stop) => {
                    self.stats.lock().unwrap().is_running = false;
                    continue;
                },
                Some(ExecutorCommand::Terminate) => {
                    break;
                }, 
                Some(ExecutorCommand::Reset) => {
                    self.reset();
                    continue;
                },
                Some(ExecutorCommand::SetPml(enabled)) => {
                    self.set_pml(enabled);
                    continue;
                },
                Some(ExecutorCommand::Step) => {
                    1
                }, 
                None => RUNNING_STEP_STRIDE, // continue doing whatever we are doing
            };

            self.step(total_steps);

            let mut stats = self.stats.lock().unwrap();
            stats.current_step += 1;
            if stats.current_step > 128 {
                let mut setup = self.setup.lock().unwrap();
                let source = &mut setup.sources[0];
                source.cpu.value = 0.0;
            }
            drop(stats);

            let _result = self.tx_commands.send_event(UserEvent::ForceRefresh);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewerKind {
    Volume3D,
    Slice2D,
}

struct UiApp {
    stats: Arc<Mutex<Statistics>>,
    tx_commands: mpsc::Sender<ExecutorCommand>,
    wgpu_lock: Arc<Mutex<()>>,
    grid_viewer: GridViewer,
    volume_viewer: VolumeViewer,
    viewer_kind: ViewerKind,
}

impl UiApp {
    pub fn new(
        setup: Arc<Mutex<Setup>>,
        stats: Arc<Mutex<Statistics>>,
        tx_commands: mpsc::Sender<ExecutorCommand>,
        wgpu_lock: Arc<Mutex<()>>,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let mut grid_viewer = GridViewer::new(
            device.clone(),
            queue.clone(),
            Vector2 { x: 256, y: 256 },
        );
        grid_viewer.set_view_to_grid(&setup.lock().unwrap().grid);
        let mut volume_viewer = VolumeViewer::new(
            device.clone(),
            queue.clone(),
            Vector2 { x: 512, y: 512 },
        );
        volume_viewer.set_view_to_grid(&setup.lock().unwrap().grid);
        Self {
            stats,
            tx_commands,
            wgpu_lock,
            grid_viewer,
            volume_viewer,
            viewer_kind: ViewerKind::Volume3D,
        }
    }
}

impl EguiApp for UiApp {
    fn on_init(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.grid_viewer.on_egui_init(renderer);
        self.volume_viewer.on_egui_init(renderer);
    }

    fn on_ui(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.heading("Equivalent Circuit FDTD 3D Viewer");

            let stats = self.stats.lock().unwrap();
            let mut pml_enabled = stats.pml_enabled;
            ui.label(format!("Current step: {}", stats.current_step));
            ui.horizontal(|ui| {
                if !stats.is_running {
                    if ui.button("Start").clicked() {
                        let _result = self.tx_commands.start_send(ExecutorCommand::Start);
                    }
                } else {
                    if ui.button("Stop").clicked() {
                        let _result = self.tx_commands.start_send(ExecutorCommand::Stop);
                    }
                }
                if ui.button("Step").clicked() {
                    let _result = self.tx_commands.start_send(ExecutorCommand::Step);
                }
                if ui.button("Reset").clicked() {
                    let _result = self.tx_commands.start_send(ExecutorCommand::Reset);
                }
                if ui.checkbox(&mut pml_enabled, "CPML boundary").changed() {
                    let _result = self.tx_commands.start_send(ExecutorCommand::SetPml(pml_enabled));
                }
            });
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Volume3D, "3D volume");
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Slice2D, "2D slice");
            });
            match self.viewer_kind {
                ViewerKind::Volume3D => self.volume_viewer.render(ui),
                ViewerKind::Slice2D => self.grid_viewer.render(ui),
            }
        });
    }

    fn on_command_encoder(&mut self, command_encoder: &mut wgpu::CommandEncoder, renderer: &mut egui_wgpu::Renderer) {
        match self.viewer_kind {
            ViewerKind::Volume3D => self.volume_viewer.on_command_encoder(command_encoder, renderer),
            ViewerKind::Slice2D => self.grid_viewer.on_command_encoder(command_encoder, renderer),
        }
    }

    fn get_wgpu_lock(&self) -> Arc<Mutex<()>> {
        self.wgpu_lock.clone()
    }
}

struct WgpuInit {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

async fn init_wgpu() -> WgpuInit {
    let backends = wgpu::Backends::VULKAN
        | wgpu::Backends::GL
        | wgpu::Backends::METAL
        | wgpu::Backends::DX12;

    // compute only
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .expect("No adapter found");

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("main_device"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .ok()
        .unwrap();

    WgpuInit {
        instance,
        adapter,
        device,
        queue,
    }
}

fn main() -> anyhow::Result<()> {
    env_logger::init(); // Log to stderr (if you run with `RUST_LOG=debug`).

    let wgpu_init = pollster::block_on(init_wgpu());
    let instance = wgpu_init.instance;
    let adapter = wgpu_init.adapter;
    let device = wgpu_init.device;
    let queue = wgpu_init.queue;

    let size = Vector3 { x: 256, y: 256, z: 32 };
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();
    setup.grid.pml = default_pml_config();

    let mut current_source = GpuCurrentSource::new(device.clone(), Some("current_source_0"));
    current_source.cpu.direction = Axis3D::Z;
    current_source.cpu.size = Vector3 { x: 1, y: 1, z: 16 };
    current_source.cpu.offset = Vector3 { x: 128, y: 128, z: 8 };
    current_source.cpu.value = 1.0;
    setup.sources.push(current_source);

    let setup = Arc::new(Mutex::new(setup));
    let wgpu_lock = Arc::new(Mutex::new(()));

    let winit_event_loop = winit::event_loop::EventLoop::<UserEvent>::with_user_event().build()?;
    let (mut tx_executor_commands, rx_executor_commands) = mpsc::channel::<ExecutorCommand>(16);

    let stats = Arc::new(Mutex::new(Statistics {
        current_step: 0,
        is_running: false,
        pml_enabled: true,
    }));
    let mut executor = Executor::new(
        setup.clone(),
        stats.clone(),
        rx_executor_commands,
        winit_event_loop.create_proxy(),
        device.clone(), queue.clone(),
        wgpu_lock.clone(),
    );

    let ui_app = UiApp::new(
        setup.clone(),
        stats.clone(),
        tx_executor_commands.clone(),
        wgpu_lock.clone(),
        device.clone(),
        queue.clone(),
    );
    let ui_app = Rc::new(RefCell::new(ui_app));

    let mut winit_app = WinitApplication::new(
        instance,
        device,
        adapter,
        queue,
        ui_app,
    );
    winit_event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait); // wait for redraw events for reactive ui or externally driven ui

    let executor_thread = std::thread::spawn(move || {
        pollster::block_on(executor.run());
    });
    let _result = winit_event_loop.run_app(&mut winit_app);

    let _result = pollster::block_on(tx_executor_commands.send(ExecutorCommand::Terminate));
    executor_thread.join().expect("Executor failed to join gracefully");

    Ok(())
}