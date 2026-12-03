use cgmath::Vector3;
use ec_fdtd_3d::runner::{Engine, Setup};

use crate::setup_config::{ExcitationConfig, SetupKind, SetupPreset};

#[derive(Clone, Debug)]
pub struct SimulationStats {
    pub current_step: usize,
    pub is_running: bool,
    pub pml_enabled: bool,
    pub active_setup_kind: SetupKind,
    pub active_grid_size: Vector3<usize>,
    pub suggested_z_slice: usize,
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
            last_error: None,
        }
    }
}

/// Synchronous, single-threaded simulation controller shared across native and WASM hosts.
///
/// All GPU work (`bake_materials_to_gpu`, `step_fdtd`, `copy_voltage_current_to_gpu`) is pure
/// command encoding and `queue.submit(...)` with no CPU readbacks or blocking device polls.
/// Driving it from the UI frame loop serializes compute submissions with surface presentation
/// and swapchain reconfiguration on a single thread, which works identically on desktop
/// (`WgpuWindow` or `eframe`) and `wasm32`.
pub struct SimulationController {
    device: wgpu::Device,
    queue: wgpu::Queue,
    engine: Engine,
    setup: Setup,
    excitation: ExcitationConfig,
    base_source_values: Vec<f32>,
    stats: SimulationStats,
}

impl SimulationController {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        initial_preset: &SetupPreset,
        initial_excitation: ExcitationConfig,
    ) -> Result<Self, String> {
        let mut setup = initial_preset.build(device.clone())?;
        let base_source_values = setup.sources.iter().map(|s| s.cpu.value).collect();
        let mut engine = Engine::new(device.clone());
        engine.bake_materials_to_gpu(&queue, &mut setup);

        Ok(Self {
            device,
            queue,
            engine,
            setup,
            excitation: initial_excitation,
            base_source_values,
            stats: SimulationStats::from_preset(initial_preset),
        })
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    pub fn setup_mut(&mut self) -> &mut Setup {
        &mut self.setup
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    pub fn stats(&self) -> &SimulationStats {
        &self.stats
    }

    pub fn is_running(&self) -> bool {
        self.stats.is_running
    }

    pub fn set_running(&mut self, running: bool) {
        self.stats.is_running = running;
    }

    pub fn step(&mut self, total_steps: usize) {
        for _ in 0..total_steps {
            let step = self.stats.current_step;
            let scale = self.excitation.sample(step);
            for (source, &base) in self
                .setup
                .sources
                .iter_mut()
                .zip(self.base_source_values.iter())
            {
                source.cpu.value = base * scale;
            }
            self.engine.step_fdtd(&self.queue, &mut self.setup);
            self.stats.current_step = step + 1;
        }
    }

    pub fn reset(&mut self) {
        self.setup.grid.clear_fields();
        self.engine
            .copy_voltage_current_to_gpu(&self.queue, &self.setup);
        self.stats.current_step = 0;
        let scale = self.excitation.sample(0);
        for (source, &base) in self
            .setup
            .sources
            .iter_mut()
            .zip(self.base_source_values.iter())
        {
            source.cpu.value = base * scale;
        }
    }

    pub fn load_setup(
        &mut self,
        preset: &SetupPreset,
        excitation: ExcitationConfig,
    ) -> Result<(), String> {
        let mut new_setup = match preset.build(self.device.clone()) {
            Ok(setup) => setup,
            Err(err) => {
                log::error!("Failed to build setup: {err}");
                self.stats.is_running = false;
                self.stats.last_error = Some(err.clone());
                return Err(err);
            }
        };

        let new_base_sources: Vec<f32> = new_setup.sources.iter().map(|s| s.cpu.value).collect();
        self.engine.bake_materials_to_gpu(&self.queue, &mut new_setup);

        self.setup = new_setup;
        self.excitation = excitation;
        self.base_source_values = new_base_sources;
        self.stats = SimulationStats::from_preset(preset);
        Ok(())
    }
}
