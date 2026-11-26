use std::{cell::RefCell, rc::Rc, sync::{Arc, Mutex}};
use cgmath::Vector3;
use visualiser::window::{EguiApp, UserEvent, WinitApplication};
use ec_fdtd_3d::runner::{Setup, Engine};
use futures::{SinkExt, channel::mpsc};

#[derive(Clone, Copy, Debug)]
enum ExecutorCommand {
    Start,
    Stop,
    Terminate,
}

#[derive(Default, Clone, Debug)]
struct Statistics {
    pub current_step: usize,
    pub is_running: bool,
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
        let mut setup = self.setup.lock().unwrap();
        setup.grid.init_unit_empty();
        self.engine.bake_materials_to_gpu(&self.queue, &mut setup);
        self.engine.copy_bake_materials_to_cpu(&self.queue, &mut setup).await;
    }

    fn step(&mut self, total_steps: usize) {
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

    pub async fn run(&mut self) {
        const TOTAL_STEPS: usize = 128;
        let wgpu_lock = self.wgpu_lock.clone();
        let lock = wgpu_lock.lock().unwrap();
        self.init().await;
        drop(lock);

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

            match command {
                Some(ExecutorCommand::Start) => {
                    self.stats.lock().unwrap().is_running = true;
                },
                Some(ExecutorCommand::Stop) => {
                    self.stats.lock().unwrap().is_running = false;
                    continue;
                },
                Some(ExecutorCommand::Terminate) => {
                    break;
                }, 
                None => (), // continue doing whatever we are doing
            };

            let lock = wgpu_lock.lock().unwrap();
            self.step(TOTAL_STEPS);
            drop(lock);
            self.stats.lock().unwrap().current_step += 1;
            let _result = self.tx_commands.send_event(UserEvent::ForceRefresh);
        }
    }
}

struct UiApp {
    name: String,
    age: u32,
    setup: Arc<Mutex<Setup>>,
    stats: Arc<Mutex<Statistics>>,
    tx_commands: mpsc::Sender<ExecutorCommand>,
    wgpu_lock: Arc<Mutex<()>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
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
        Self {
            name: "Arthur".to_owned(),
            age: 42,
            setup,
            stats,
            tx_commands,
            wgpu_lock,
            device,
            queue,
        }
    }
}

impl EguiApp for UiApp {
    fn on_ui(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.heading("My egui Application");
            ui.horizontal(|ui| {
                let name_label = ui.label("Your name: ");
                ui.text_edit_singleline(&mut self.name)
                    .labelled_by(name_label.id);
            });
            ui.add(egui::Slider::new(&mut self.age, 0..=120).text("age"));
            if ui.button("Increment").clicked() {
                self.age += 1;
            }

            let stats = self.stats.lock().unwrap();
            ui.label(format!("Current step: {}", stats.current_step));
            ui.label(format!("Hello '{}', age {}", self.name, self.age));
            if !stats.is_running {
                if ui.button("Start").clicked() {
                    let _result = self.tx_commands.start_send(ExecutorCommand::Start);
                }
            } else {
                if ui.button("Stop").clicked() {
                    let _result = self.tx_commands.start_send(ExecutorCommand::Stop);
                }
            }
        });
    }

    fn on_command_encoder(&mut self, encoder: &wgpu::CommandEncoder, renderer: &egui_wgpu::Renderer) {
        // custom shaders here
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
    let setup = Setup::new(device.clone(), size);
    let setup = Arc::new(Mutex::new(setup));
    let wgpu_lock = Arc::new(Mutex::new(()));

    let winit_event_loop = winit::event_loop::EventLoop::<UserEvent>::with_user_event().build()?;
    let (mut tx_executor_commands, rx_executor_commands) = mpsc::channel::<ExecutorCommand>(16);

    let stats = Arc::new(Mutex::new(Statistics::default()));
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