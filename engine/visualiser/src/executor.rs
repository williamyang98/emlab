use std::sync::{Arc, Mutex};
use cgmath::Vector3;
use futures::{StreamExt, channel::mpsc};
use ec_fdtd_3d::runner::{Engine, Setup};
use crate::{
    setup_config::{ExcitationConfig, SetupKind, SetupPreset},
    window::UserEvent,
};

#[derive(Clone, Debug)]
pub enum ExecutorCommand {
    Start,
    Stop,
    Reset,
    Step,
    LoadSetup {
        preset: SetupPreset,
        excitation: ExcitationConfig,
    },
    Terminate,
}

#[derive(Clone, Debug)]
pub struct SimulationStats {
    pub current_step: usize,
    pub is_running: bool,
    pub pml_enabled: bool,
    pub active_setup_kind: SetupKind,
    pub active_grid_size: Vector3<usize>,
    pub suggested_z_slice: usize,
    pub setup_generation: u64,
    pub last_error: Option<String>,
}

impl SimulationStats {
    pub fn from_preset(preset: &SetupPreset) -> Self {
        Self {
            current_step: 0,
            is_running: false,
            pml_enabled: preset.pml().is_enabled(),
            active_setup_kind: preset.kind(),
            active_grid_size: preset.size(),
            suggested_z_slice: preset.suggested_z_slice(),
            setup_generation: 0,
            last_error: None,
        }
    }
}

pub struct Executor {
    pub setup: Arc<Mutex<Setup>>,
    pub stats: Arc<Mutex<SimulationStats>>,
    pub rx_commands: mpsc::Receiver<ExecutorCommand>,
    pub tx_events: winit::event_loop::EventLoopProxy<UserEvent>,
    pub engine: Engine,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub wgpu_lock: Arc<Mutex<()>>,
    excitation: ExcitationConfig,
    base_source_values: Vec<f32>,
}

impl Executor {
    pub fn new(
        setup: Arc<Mutex<Setup>>,
        stats: Arc<Mutex<SimulationStats>>,
        excitation: ExcitationConfig,
        rx_commands: mpsc::Receiver<ExecutorCommand>,
        tx_events: winit::event_loop::EventLoopProxy<UserEvent>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        wgpu_lock: Arc<Mutex<()>>,
    ) -> Self {
        let engine = Engine::new(device.clone());
        let base_source_values = setup
            .lock()
            .unwrap()
            .sources
            .iter()
            .map(|s| s.cpu.value)
            .collect();
        Self {
            setup,
            stats,
            rx_commands,
            tx_events,
            engine,
            device,
            queue,
            wgpu_lock,
            excitation,
            base_source_values,
        }
    }

    async fn init(&mut self) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        self.engine.bake_materials_to_gpu(&self.queue, &mut setup);
        self.engine.copy_bake_materials_to_cpu(&self.queue, &mut setup).await;
        self.stats.lock().unwrap().setup_generation = 1;
    }

    fn step(&mut self, total_steps: usize) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        for _ in 0..total_steps {
            let step = self.stats.lock().unwrap().current_step;
            let scale = self.excitation.sample(step);
            for (source, &base) in setup.sources.iter_mut().zip(self.base_source_values.iter()) {
                source.cpu.value = base * scale;
            }
            self.engine.step_fdtd(&self.queue, &mut setup);
            self.stats.lock().unwrap().current_step = step + 1;
        }

        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    }

    fn reset(&mut self) {
        let _wgpu_lock = self.wgpu_lock.lock().unwrap();
        let mut setup = self.setup.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();
        setup.grid.clear_fields();
        self.engine.copy_voltage_current_to_gpu(&self.queue, &setup);
        stats.current_step = 0;
        let scale = self.excitation.sample(0);
        for (source, &base) in setup.sources.iter_mut().zip(self.base_source_values.iter()) {
            source.cpu.value = base * scale;
        }
    }

    async fn load_setup(&mut self, preset: SetupPreset, excitation: ExcitationConfig) {
        let mut new_setup = match preset.build(self.device.clone()) {
            Ok(setup) => setup,
            Err(err) => {
                log::error!("Failed to build setup: {err}");
                let mut stats = self.stats.lock().unwrap();
                stats.is_running = false;
                stats.last_error = Some(err);
                return;
            }
        };

        let new_base_sources: Vec<f32> = new_setup.sources.iter().map(|s| s.cpu.value).collect();

        {
            let _wgpu_lock = self.wgpu_lock.lock().unwrap();
            self.engine.bake_materials_to_gpu(&self.queue, &mut new_setup);
            self.engine.copy_bake_materials_to_cpu(&self.queue, &mut new_setup).await;
            *self.setup.lock().unwrap() = new_setup;
        }

        self.excitation = excitation;
        self.base_source_values = new_base_sources;

        let mut stats = self.stats.lock().unwrap();
        stats.current_step = 0;
        stats.is_running = false;
        stats.pml_enabled = preset.pml().is_enabled();
        stats.active_setup_kind = preset.kind();
        stats.active_grid_size = preset.size();
        stats.suggested_z_slice = preset.suggested_z_slice();
        stats.setup_generation += 1;
        stats.last_error = None;
    }

    pub async fn run(&mut self) {
        const RUNNING_STEP_STRIDE: usize = 32;
        self.init().await;
        let _ = self.tx_events.send_event(UserEvent::ForceRefresh);

        loop {
            let command = if !self.stats.lock().unwrap().is_running {
                match self.rx_commands.next().await {
                    Some(command) => Some(command),
                    None => {
                        log::info!("Command channel closed on executor");
                        break;
                    }
                }
            } else {
                match self.rx_commands.try_recv() {
                    Ok(command) => Some(command),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Closed) => break,
                }
            };

            let total_steps = match command {
                Some(ExecutorCommand::Start) => {
                    self.stats.lock().unwrap().is_running = true;
                    RUNNING_STEP_STRIDE
                }
                Some(ExecutorCommand::Stop) => {
                    self.stats.lock().unwrap().is_running = false;
                    let _ = self.tx_events.send_event(UserEvent::ForceRefresh);
                    continue;
                }
                Some(ExecutorCommand::Terminate) => break,
                Some(ExecutorCommand::Reset) => {
                    self.reset();
                    let _ = self.tx_events.send_event(UserEvent::ForceRefresh);
                    continue;
                }
                Some(ExecutorCommand::LoadSetup { preset, excitation }) => {
                    self.load_setup(preset, excitation).await;
                    let _ = self.tx_events.send_event(UserEvent::ForceRefresh);
                    continue;
                }
                Some(ExecutorCommand::Step) => 1,
                None => RUNNING_STEP_STRIDE,
            };

            self.step(total_steps);
            let _ = self.tx_events.send_event(UserEvent::ForceRefresh);
        }
    }
}
