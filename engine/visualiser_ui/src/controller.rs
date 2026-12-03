use cgmath::Vector3;
use ec_fdtd_3d::{
    runner::{Engine, Setup},
    simulation::Simulation,
};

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
/// Wraps [`ec_fdtd_3d::simulation::Simulation`] so multi-step frame budgets pack into a single
/// batched `CommandEncoder` / `queue.submit` with no CPU readbacks or blocking device polls.
pub struct SimulationController {
    device: wgpu::Device,
    queue: wgpu::Queue,
    simulation: Simulation,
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
        let setup = initial_preset.build(device.clone())?;
        let base_source_values = setup.sources.iter().map(|s| s.cpu.value).collect();
        let simulation = Simulation::new_baked(device.clone(), queue.clone(), setup);

        Ok(Self {
            device,
            queue,
            simulation,
            excitation: initial_excitation,
            base_source_values,
            stats: SimulationStats::from_preset(initial_preset),
        })
    }

    pub fn simulation(&self) -> &Simulation {
        &self.simulation
    }

    pub fn simulation_mut(&mut self) -> &mut Simulation {
        &mut self.simulation
    }

    pub fn setup(&self) -> &Setup {
        self.simulation.setup()
    }

    pub fn setup_mut(&mut self) -> &mut Setup {
        self.simulation.setup_mut()
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        self.simulation.engine_mut()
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
        if total_steps == 0 {
            return;
        }
        let excitation = self.excitation;
        let base_values = &self.base_source_values;
        self.simulation
            .run_with_generator(total_steps, total_steps, None, |step, src_idx| {
                base_values[src_idx] * excitation.sample(step)
            });
        self.stats.current_step = self.simulation.current_step();
    }

    pub fn reset(&mut self) {
        self.simulation.reset_fields();
        self.stats.current_step = 0;
        let scale = self.excitation.sample(0);
        let values: Vec<f32> = self.base_source_values.iter().map(|&b| b * scale).collect();
        let _ = self.simulation.set_source_values(&values);
    }

    pub fn load_setup(
        &mut self,
        preset: &SetupPreset,
        excitation: ExcitationConfig,
    ) -> Result<(), String> {
        let new_setup = match preset.build(self.device.clone()) {
            Ok(setup) => setup,
            Err(err) => {
                log::error!("Failed to build setup: {err}");
                self.stats.is_running = false;
                self.stats.last_error = Some(err.clone());
                return Err(err);
            }
        };

        let new_base_sources: Vec<f32> = new_setup.sources.iter().map(|s| s.cpu.value).collect();
        self.simulation = Simulation::new_baked(self.device.clone(), self.queue.clone(), new_setup);
        self.excitation = excitation;
        self.base_source_values = new_base_sources;
        self.stats = SimulationStats::from_preset(preset);
        Ok(())
    }
}
