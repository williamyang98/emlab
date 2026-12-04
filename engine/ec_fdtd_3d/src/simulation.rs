use gpu_common::{GpuContext, GpuEvent, GpuReadback, GpuStream, PollMode, primitives::Axis3D};
use ndarray::{Array2, Array3, s};

use crate::{
    grid::FieldView,
    lumped::{LumpedElement, PecSheet},
    probes::{
        FieldComponent, MicrostripPortSpec, PendingProbeReadback, PortProbe, ProbeRecorder,
        ProbeSpec, encode_read_field, read_field_from_gpu,
    },
    runner::{Engine, Setup, StepBindGroups},
    shaders::kernel_extract_subvolume::KernelExtractSubvolume,
    streamer::{
        PendingFieldReadback, StreamChannelSpec, begin_read_channel, encode_read_channel,
    },
};

/// Configuration for energy-decay auto-stop execution ([`Simulation::run_until_decayed`] and
/// [`Simulation::run_with_waveforms_until_decayed`]).
#[derive(Clone, Copy, Debug)]
pub struct DecayStopConfig {
    /// Target energy drop below peak in dB (must be finite and negative, e.g. `-50.0`).
    pub decay_db: f32,
    /// Minimum number of steps to execute before checking convergence.
    pub min_steps: usize,
    /// Hard upper bound on steps executed during this call.
    pub max_steps: usize,
    /// Number of steps between GPU domain-energy checks.
    pub check_every: usize,
    /// Maximum FDTD steps packed per GPU command encoder batch.
    pub batch_size: usize,
    /// Optional probe recording stride (same semantics as [`Simulation::run_steps`]).
    pub record_stride: Option<usize>,
}

impl Default for DecayStopConfig {
    fn default() -> Self {
        Self {
            decay_db: -50.0,
            min_steps: 128,
            max_steps: 4096,
            check_every: 128,
            batch_size: 64,
            record_stride: Some(1),
        }
    }
}

/// Summary returned by [`Simulation::run_until_decayed`] and
/// [`Simulation::run_with_waveforms_until_decayed`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayStopResult {
    /// Total FDTD steps executed during this call.
    pub steps_run: usize,
    /// `true` if both electric and magnetic domain energies decayed below `decay_db`.
    pub converged: bool,
    /// Peak observed electric-field energy proxy (`sum(Vx^2 + Vy^2 + Vz^2)`).
    pub peak_energy: f32,
    /// Final observed electric-field energy proxy at termination.
    pub final_energy: f32,
    /// Worst-case (slowest-decaying) energy ratio across E and H fields in dB relative to peak.
    pub final_decay_db: f32,
}

/// Next chunk instruction returned by [`DecayStopTracker::next_action`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecayAction {
    /// Sample domain energies before running the first chunk (seeds peak energy from any
    /// pre-existing fields in the grid).
    SampleInitialEnergy,
    /// Drive `steps` from waveform columns `wf_start..wf_start + steps`, then sample domain energy.
    RunWaveformChunk { wf_start: usize, steps: usize },
    /// Run `steps` with constant sources (zeroing sources first if `zero_sources == true`), then
    /// sample domain energy.
    RunConstantChunk { steps: usize, zero_sources: bool },
    /// Convergence threshold or `max_steps` has been reached.
    Finished(DecayStopResult),
}

/// Result of one non-blocking [`Simulation::enqueue_decay_step`] call.
///
/// The `PendingEnergy` variant returns a standalone `'static` [`GpuReadback`] so callers in Rust
/// `async`, Python `asyncio`, or browser WASM `requestAnimationFrame` can release their borrow of
/// [`Simulation`], render frames or cancel freely, and feed `(e_v, e_i)` back into
/// [`DecayStopTracker::observe_energy`] once ready.
pub enum DecayStepOutcome {
    /// No more chunks to execute; simulation reached convergence or `max_steps`.
    Finished(DecayStopResult),
    /// Chunk and energy reduction were submitted on GPU; await or poll `energy`, then pass
    /// `(steps_encoded, e_v, e_i)` to [`DecayStopTracker::observe_energy`].
    PendingEnergy {
        steps_encoded: usize,
        energy: GpuReadback<(f32, f32)>,
    },
}

/// Pure-data state machine for non-blocking energy-decay auto-stop execution.
///
/// Decouples convergence logic from `&mut Simulation` so callers never have to hold a mutable
/// borrow of `Simulation` across an `.await` point.
#[derive(Clone, Debug)]
pub struct DecayStopTracker {
    config: DecayStopConfig,
    wf_len: usize,
    has_waveforms: bool,
    threshold_ratio: f64,
    initialized: bool,
    sources_zeroed: bool,
    steps_run: usize,
    peak_v: f64,
    peak_i: f64,
    final_v: f64,
    final_decay_db: f32,
    converged: bool,
    finished: bool,
}

impl DecayStopTracker {
    pub fn new(config: DecayStopConfig, wf_len: Option<usize>) -> Result<Self, String> {
        if !config.decay_db.is_finite() || config.decay_db >= 0.0 {
            return Err(format!(
                "decay_db must be finite and negative (e.g. -50.0), got {}",
                config.decay_db
            ));
        }
        if config.check_every == 0 {
            return Err("check_every must be >= 1".to_owned());
        }
        let finished = config.max_steps == 0;
        Ok(Self {
            config,
            wf_len: wf_len.unwrap_or(0),
            has_waveforms: wf_len.is_some(),
            threshold_ratio: 10.0f64.powf((config.decay_db as f64) / 10.0),
            initialized: false,
            sources_zeroed: false,
            steps_run: 0,
            peak_v: 0.0,
            peak_i: 0.0,
            final_v: 0.0,
            final_decay_db: f32::NEG_INFINITY,
            converged: false,
            finished,
        })
    }

    pub fn config(&self) -> DecayStopConfig {
        self.config
    }

    pub fn steps_run(&self) -> usize {
        self.steps_run
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn current_result(&self) -> DecayStopResult {
        DecayStopResult {
            steps_run: self.steps_run,
            converged: self.converged,
            peak_energy: self.peak_v as f32,
            final_energy: self.final_v as f32,
            final_decay_db: self.final_decay_db,
        }
    }

    /// Returns the next chunk action to encode on [`Simulation`].
    pub fn next_action(&self) -> DecayAction {
        if self.finished {
            return DecayAction::Finished(self.current_result());
        }
        if !self.initialized {
            return DecayAction::SampleInitialEnergy;
        }
        let remaining = self.config.max_steps.saturating_sub(self.steps_run);
        if remaining == 0 {
            return DecayAction::Finished(self.current_result());
        }
        if self.has_waveforms && self.steps_run < self.wf_len {
            let wf_rem = self.wf_len - self.steps_run;
            let steps = self.config.check_every.min(remaining).min(wf_rem);
            DecayAction::RunWaveformChunk {
                wf_start: self.steps_run,
                steps,
            }
        } else {
            let steps = self.config.check_every.min(remaining);
            let zero_sources = self.has_waveforms && !self.sources_zeroed;
            DecayAction::RunConstantChunk {
                steps,
                zero_sources,
            }
        }
    }

    /// Feeds an observed `(e_v, e_i)` energy sample back into the state machine.
    ///
    /// Pass `steps_just_run = 0` for the initial energy sample and the executed chunk step count
    /// for subsequent samples. Returns `Ok(Some(result))` once converged or `max_steps` is reached.
    pub fn observe_energy(
        &mut self,
        steps_just_run: usize,
        e_v: f32,
        e_i: f32,
    ) -> Result<Option<DecayStopResult>, String> {
        if self.finished {
            return Ok(Some(self.current_result()));
        }
        if !e_v.is_finite() || !e_i.is_finite() {
            let msg = if !self.initialized {
                "Field energy is non-finite before starting run_until_decayed".to_owned()
            } else {
                format!(
                    "Field energy became non-finite after {} steps",
                    self.steps_run + steps_just_run
                )
            };
            return Err(msg);
        }

        let e_v_f64 = e_v as f64;
        let e_i_f64 = e_i as f64;
        self.peak_v = self.peak_v.max(e_v_f64);
        self.peak_i = self.peak_i.max(e_i_f64);

        if !self.initialized {
            self.initialized = true;
            return Ok(None);
        }

        if self.has_waveforms && self.steps_run >= self.wf_len && steps_just_run > 0 {
            self.sources_zeroed = true;
        }
        self.steps_run += steps_just_run;
        self.final_v = e_v_f64;

        let ratio_v = if self.peak_v > 0.0 {
            e_v_f64 / self.peak_v
        } else {
            0.0
        };
        let ratio_i = if self.peak_i > 0.0 {
            e_i_f64 / self.peak_i
        } else {
            0.0
        };
        let ratio = ratio_v.max(ratio_i);
        let has_energy = self.peak_v > 0.0 || self.peak_i > 0.0;
        self.final_decay_db = if !has_energy || ratio <= 0.0 {
            f32::NEG_INFINITY
        } else {
            (10.0 * ratio.log10()) as f32
        };

        if self.steps_run >= self.config.min_steps && has_energy && ratio <= self.threshold_ratio {
            self.converged = true;
            self.finished = true;
            return Ok(Some(self.current_result()));
        }
        if self.steps_run >= self.config.max_steps {
            self.finished = true;
            return Ok(Some(self.current_result()));
        }
        Ok(None)
    }
}

/// Composable, physics-driven stop condition for FDTD simulations.
///
/// Supports fixed step counts, physical wave transit / reflection counts
/// (`pulse_duration_s + transits * path_length_m * sqrt(eps_eff) / c0`), GPU energy-decay
/// thresholds, and combined `AnyOf` / `AllOf` rules.
#[derive(Clone, Debug, PartialEq)]
pub enum StopCondition {
    /// Run for an exact number of FDTD timesteps.
    FixedSteps(usize),
    /// Run for `pulse_duration_s + transits * (path_length_m * sqrt(eps_eff) / c0)`.
    ///
    /// Note: one full round-trip reflection equals `2.0` one-way transits (see [`Self::reflections`]).
    TransitTime {
        path_length_m: f64,
        eps_eff: f64,
        transits: f64,
        pulse_duration_s: f64,
    },
    /// Stop early once both E and H domain energies drop below `decay_db` after `min_steps`,
    /// bounded above by `max_steps`.
    EnergyDecay {
        decay_db: f32,
        min_steps: usize,
        max_steps: usize,
        check_every: usize,
    },
    /// Stop as soon as ANY child condition is satisfied (takes the earliest upper bound).
    AnyOf(Vec<StopCondition>),
    /// Stop only once ALL child conditions are satisfied (takes the largest upper bound).
    AllOf(Vec<StopCondition>),
}

impl StopCondition {
    const C0_SI: f64 = 299_792_458.0;

    pub fn fixed_steps(steps: usize) -> Self {
        Self::FixedSteps(steps)
    }

    pub fn transits(
        path_length_m: f64,
        eps_eff: f64,
        transits: f64,
        pulse_duration_s: f64,
    ) -> Self {
        Self::TransitTime {
            path_length_m,
            eps_eff,
            transits,
            pulse_duration_s,
        }
    }

    /// Convenience constructor specifying `max_reflections` round trips (`2.0 * max_reflections`
    /// one-way transits) along a line of length `line_length_m`.
    pub fn reflections(
        line_length_m: f64,
        eps_eff: f64,
        max_reflections: f64,
        pulse_duration_s: f64,
    ) -> Self {
        Self::TransitTime {
            path_length_m: line_length_m,
            eps_eff,
            transits: 2.0 * max_reflections,
            pulse_duration_s,
        }
    }

    pub fn energy_decay(decay_db: f32, min_steps: usize, max_steps: usize, check_every: usize) -> Self {
        Self::EnergyDecay {
            decay_db,
            min_steps,
            max_steps,
            check_every: check_every.max(1),
        }
    }

    /// Combined rule: run at least `min_transits` after the pulse, then stop as soon as EITHER
    /// domain energy decays below `decay_db` OR `max_transits` is reached.
    pub fn transits_or_decay(
        path_length_m: f64,
        eps_eff: f64,
        min_transits: f64,
        max_transits: f64,
        pulse_duration_s: f64,
        decay_db: f32,
        dt: f64,
    ) -> Self {
        let min_s = Self::transits(path_length_m, eps_eff, min_transits, pulse_duration_s).max_steps(dt);
        let max_s = Self::transits(path_length_m, eps_eff, max_transits, pulse_duration_s)
            .max_steps(dt)
            .max(min_s);
        Self::AnyOf(vec![
            Self::transits(path_length_m, eps_eff, max_transits, pulse_duration_s),
            Self::energy_decay(decay_db, min_s, max_s, 64),
        ])
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::FixedSteps(_) => Ok(()),
            Self::TransitTime {
                path_length_m,
                eps_eff,
                transits,
                pulse_duration_s,
            } => {
                if !path_length_m.is_finite() || *path_length_m <= 0.0 {
                    return Err(format!("path_length_m must be finite and > 0 (got {path_length_m})"));
                }
                if !eps_eff.is_finite() || *eps_eff < 1.0 {
                    return Err(format!("eps_eff must be finite and >= 1.0 (got {eps_eff})"));
                }
                if !transits.is_finite() || *transits < 0.0 {
                    return Err(format!("transits must be finite and >= 0.0 (got {transits})"));
                }
                if !pulse_duration_s.is_finite() || *pulse_duration_s < 0.0 {
                    return Err(format!(
                        "pulse_duration_s must be finite and >= 0.0 (got {pulse_duration_s})"
                    ));
                }
                Ok(())
            }
            Self::EnergyDecay {
                decay_db,
                min_steps,
                max_steps,
                check_every,
            } => {
                if !decay_db.is_finite() || *decay_db >= 0.0 {
                    return Err(format!("decay_db must be finite and < 0 (got {decay_db})"));
                }
                if *max_steps == 0 || *min_steps > *max_steps {
                    return Err(format!(
                        "min_steps ({min_steps}) must be <= max_steps ({max_steps}) and max_steps > 0"
                    ));
                }
                if *check_every == 0 {
                    return Err("check_every must be >= 1".to_owned());
                }
                Ok(())
            }
            Self::AnyOf(items) | Self::AllOf(items) => {
                if items.is_empty() {
                    return Err("Composite StopCondition must contain at least one condition".to_owned());
                }
                for item in items {
                    item.validate()?;
                }
                Ok(())
            }
        }
    }

    /// Resolves the maximum number of FDTD steps required for `self` at timestep `dt` (seconds).
    pub fn max_steps(&self, dt: f64) -> usize {
        let dt_safe = dt.max(1e-30);
        match self {
            Self::FixedSteps(n) => *n,
            Self::TransitTime {
                path_length_m,
                eps_eff,
                transits,
                pulse_duration_s,
            } => {
                let one_way_s = path_length_m * eps_eff.max(1.0).sqrt() / Self::C0_SI;
                let total_s = pulse_duration_s.max(0.0) + transits.max(0.0) * one_way_s;
                (total_s / dt_safe).ceil().max(1.0) as usize
            }
            Self::EnergyDecay { max_steps, .. } => *max_steps,
            Self::AnyOf(items) => items
                .iter()
                .map(|c| c.max_steps(dt_safe))
                .min()
                .unwrap_or(0),
            Self::AllOf(items) => items
                .iter()
                .map(|c| c.max_steps(dt_safe))
                .max()
                .unwrap_or(0),
        }
    }

    /// Extracts an effective [`DecayStopConfig`] if this condition includes an `EnergyDecay` clause.
    pub fn decay_config(&self, dt: f64, batch_size: usize, record_stride: Option<usize>) -> Option<DecayStopConfig> {
        let cap = self.max_steps(dt);
        match self {
            Self::EnergyDecay {
                decay_db,
                min_steps,
                check_every,
                ..
            } => Some(DecayStopConfig {
                decay_db: *decay_db,
                min_steps: (*min_steps).min(cap),
                max_steps: cap,
                check_every: (*check_every).max(1),
                batch_size: batch_size.max(1),
                record_stride,
            }),
            Self::AnyOf(items) | Self::AllOf(items) => {
                for item in items {
                    if let Some(mut cfg) = item.decay_config(dt, batch_size, record_stride) {
                        cfg.max_steps = cap;
                        cfg.min_steps = cfg.min_steps.min(cap);
                        return Some(cfg);
                    }
                }
                None
            }
            Self::FixedSteps(_) | Self::TransitTime { .. } => None,
        }
    }

    /// Human-readable description of the stop condition resolved at timestep `dt`.
    pub fn describe(&self, dt: f64) -> String {
        let steps = self.max_steps(dt);
        match self {
            Self::FixedSteps(n) => format!("Fixed {n} steps"),
            Self::TransitTime {
                path_length_m,
                eps_eff,
                transits,
                ..
            } => format!(
                "T_pulse + {:.1} transits ({:.1} refl, L={:.2} mm, eps={:.2}) -> {} steps",
                transits,
                transits * 0.5,
                path_length_m * 1e3,
                eps_eff,
                steps
            ),
            Self::EnergyDecay {
                decay_db,
                min_steps,
                max_steps,
                ..
            } => format!("Decay {decay_db:.0} dB (min {min_steps}, max {max_steps} steps)"),
            Self::AnyOf(items) => {
                let parts: Vec<String> = items.iter().map(|c| c.describe(dt)).collect();
                format!("AnyOf({})", parts.join(" OR "))
            }
            Self::AllOf(items) => {
                let parts: Vec<String> = items.iter().map(|c| c.describe(dt)).collect();
                format!("AllOf({})", parts.join(" AND "))
            }
        }
    }
}

fn count_stride_hits(start_step: usize, steps: usize, stride: usize) -> usize {
    if steps == 0 || stride == 0 {
        return 0;
    }
    let first = start_step + 1;
    let last = start_step + steps;
    (last / stride) - ((first - 1) / stride)
}

/// High-level headless / custom-loop simulation driver owning a [`Setup`], [`Engine`], and
/// [`ProbeRecorder`].
///
/// Exposes both:
/// - **Maximum-throughput batched execution** ([`Simulation::run_steps`],
///   [`Simulation::run_with_waveforms`], [`Simulation::run_with_generator`]), packing many FDTD
///   steps and GPU probe samples into one `CommandEncoder` per batch.
/// - **Fine-grained sub-step control** ([`Simulation::apply_sources`],
///   [`Simulation::step_voltage`], [`Simulation::step_current`], [`Simulation::encode_custom`],
///   [`Simulation::record_probes`]), allowing custom Rust/Python update loops and mid-step hooks.
pub struct Simulation {
    ctx: GpuContext,
    device: wgpu::Device,
    queue: wgpu::Queue,
    engine: Engine,
    setup: Setup,
    probes: ProbeRecorder,
    energy_monitor: Option<ProbeRecorder>,
    current_step: usize,
    field_uniforms_dirty: bool,
    source_uniforms_dirty: bool,
    cached_bind_groups: Option<StepBindGroups>,
    pending_stream: Option<GpuStream>,
    extract_kernel: Option<KernelExtractSubvolume>,
}

impl Simulation {
    /// Creates a new simulation sharing `ctx`'s pooled staging buffers and completion poller.
    pub fn with_context(ctx: GpuContext, setup: Setup) -> Self {
        let device = ctx.device.clone();
        let queue = ctx.queue.clone();
        let engine = Engine::new(device.clone());
        let probes = ProbeRecorder::new(device.clone());
        Self {
            ctx,
            device,
            queue,
            engine,
            setup,
            probes,
            energy_monitor: None,
            current_step: 0,
            field_uniforms_dirty: true,
            source_uniforms_dirty: true,
            cached_bind_groups: None,
            pending_stream: None,
            extract_kernel: None,
        }
    }

    /// Creates a new simulation sharing `ctx` and immediately bakes materials + CPML profiles.
    pub fn with_context_baked(ctx: GpuContext, setup: Setup) -> Self {
        let mut sim = Self::with_context(ctx, setup);
        sim.bake_materials();
        sim
    }

    /// Creates a new simulation from `setup` without baking materials yet, allowing further edits
    /// to `setup.grid.{epsilon_r, sigma_k, mu_r}` before calling [`Simulation::bake_materials`].
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, setup: Setup) -> Self {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        Self::with_context(ctx, setup)
    }

    /// Creates a new simulation and immediately bakes materials + CPML profiles onto the GPU.
    pub fn new_baked(device: wgpu::Device, queue: wgpu::Queue, setup: Setup) -> Self {
        let mut sim = Self::new(device, queue, setup);
        sim.bake_materials();
        sim
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// Returns mutable access to the underlying [`Setup`] after flushing any pending commands.
    ///
    /// Marks field and source uniforms dirty and invalidates cached bind groups so edits to `pml`,
    /// `sources`, or materials are synchronized before subsequent steps. If raw material arrays are
    /// modified, call [`Simulation::bake_materials`] afterwards.
    pub fn setup_mut(&mut self) -> &mut Setup {
        self.flush();
        self.field_uniforms_dirty = true;
        self.source_uniforms_dirty = true;
        self.cached_bind_groups = None;
        self.probes.invalidate_bind_groups();
        if let Some(monitor) = &mut self.energy_monitor {
            monitor.invalidate_bind_groups();
        }
        &mut self.setup
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        self.flush();
        self.cached_bind_groups = None;
        &mut self.engine
    }

    pub fn probes(&self) -> &ProbeRecorder {
        &self.probes
    }

    pub fn current_step(&self) -> usize {
        self.current_step
    }

    /// Uploads raw grid materials and CPML profiles and executes the GPU bake kernels.
    pub fn bake_materials(&mut self) {
        self.flush();
        self.engine
            .bake_materials_to_gpu(&self.queue, &mut self.setup);
        self.field_uniforms_dirty = true;
        self.source_uniforms_dirty = true;
        self.cached_bind_groups = None;
    }

    /// Returns a cheap, `Clone`-able, `'static` zero-copy handle to this simulation's GPU field
    /// and material buffers plus 1D physical axis metadata.
    ///
    /// Pass this to `visualiser_ui`, `OffscreenRenderer`, or `FieldStreamer` to render or stream
    /// directly from VRAM without borrowing `&mut Simulation`.
    pub fn field_view(&self) -> FieldView {
        self.setup.grid.field_view()
    }

    /// Zeroes all voltage, current, CPML auxiliary fields, and lumped inductor branch currents
    /// directly on the GPU via `clear_buffer`, clears recorded probe samples, and resets
    /// `current_step` to 0.
    pub fn reset_fields(&mut self) {
        self.flush();
        self.engine.reset_fields_on_gpu(&self.queue, &self.setup);
        self.probes.clear_samples();
        self.current_step = 0;
    }

    /// Writes a 3D `f32` array directly into one VRAM field buffer (`Vx/Vy/Vz` or `Ix/Iy/Iz`)
    /// with zero CPU mirror allocation, after flushing any pending commands.
    pub fn write_field(
        &mut self,
        component: FieldComponent,
        data: &Array3<f32>,
    ) -> Result<(), String> {
        let expected_shape = component.shape(&self.setup.grid);
        if data.shape() != expected_shape {
            return Err(format!(
                "Field {:?} expects shape {:?}, got {:?}",
                component,
                expected_shape,
                data.shape()
            ));
        }
        self.flush();
        let target = component.array(&self.setup.grid);
        let contiguous = data.as_standard_layout();
        let slice = contiguous
            .as_slice()
            .expect("standard-layout Array3 is contiguous");
        let bytes = bytemuck::cast_slice(slice);
        self.queue.write_buffer(&target.data, 0, bytes);
        Ok(())
    }

    /// Stages a 3D `f32` array write into one VRAM field buffer directly onto `stream` in stream
    /// order.
    pub fn encode_write_field(
        &self,
        stream: &mut GpuStream,
        component: FieldComponent,
        data: &Array3<f32>,
    ) -> Result<(), String> {
        let target = component.array(&self.setup.grid);
        if data.shape() != target.shape {
            return Err(format!(
                "Field {:?} expects shape {:?}, got {:?}",
                component,
                target.shape,
                data.shape()
            ));
        }
        let contiguous = data.as_standard_layout();
        let slice = contiguous
            .as_slice()
            .expect("standard-layout Array3 is contiguous");
        let bytes = bytemuck::cast_slice(slice);
        stream
            .stage_write(&target.data, 0, bytes)
            .map_err(|e| e.to_string())
    }

    pub fn add_probe(&mut self, spec: ProbeSpec) -> Result<usize, String> {
        self.probes.add_probe(&self.setup.grid, spec)
    }

    /// Registers a spatially co-located `(V, I)` planar transmission-line port reference plane.
    pub fn add_microstrip_port(&mut self, spec: &MicrostripPortSpec) -> Result<PortProbe, String> {
        PortProbe::register(&mut self.probes, &self.setup.grid, spec)
    }

    /// Adds a zero-thickness 2D PEC sheet. Call [`Simulation::bake_materials`] afterwards to apply
    /// it onto the GPU coefficients.
    pub fn add_pec_sheet(&mut self, sheet: PecSheet) -> Result<usize, String> {
        self.setup_mut().add_pec_sheet(sheet)
    }

    pub fn clear_pec_sheets(&mut self) {
        self.setup_mut().pec_sheets.clear();
    }

    /// Adds a lumped circuit element (R, C, L, ParallelRLC, or PEC). Call
    /// [`Simulation::bake_materials`] afterwards to apply it onto the GPU coefficients.
    pub fn add_lumped_element(&mut self, element: LumpedElement) -> Result<usize, String> {
        self.setup_mut().add_lumped_element(element)
    }

    pub fn clear_lumped_elements(&mut self) {
        self.setup_mut().lumped_elements.clear();
    }

    pub fn clear_probe_samples(&mut self) {
        self.flush();
        self.probes.clear_samples();
    }

    pub fn clear_probes(&mut self) {
        self.flush();
        self.probes.clear_probes();
    }

    pub fn reserve_probe_samples(&mut self, min_capacity: usize) {
        if self.probes.needs_grow(min_capacity) {
            self.flush();
            self.probes.reserve(&self.queue, min_capacity);
        }
    }

    /// Opens a new explicit [`GpuStream`] on this simulation's shared [`GpuContext`].
    ///
    /// Flushes any commands previously recorded on the implicit custom-loop stream so execution
    /// ordering between implicit (`step_once`, `record_probes`) and explicit (`encode_*`) calls
    /// is always preserved.
    pub fn stream(&mut self, label: Option<&str>) -> GpuStream {
        self.flush();
        self.ctx.stream(label)
    }

    // -------------------------------------------------------------------------
    // Explicit GpuStream-native encoding API (zero hidden flushes, composable
    // with FieldStreamer, OffscreenRenderer, and GpuEvent in a single submit)
    // -------------------------------------------------------------------------

    /// Stages one source's scalar amplitude (`i_source`) onto `stream` in stream order.
    pub fn encode_set_source_value(
        &mut self,
        stream: &mut GpuStream,
        source_idx: usize,
        value: f32,
    ) -> Result<(), String> {
        let len = self.setup.sources.len();
        if source_idx >= len {
            return Err(format!("Source index {source_idx} out of bounds (len={len})"));
        }
        if self.source_uniforms_dirty {
            self.setup.sources[source_idx].cpu.value = value;
            self.ensure_uniforms_on_stream(stream);
        } else {
            self.setup.sources[source_idx]
                .stage_value(stream, value)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Stages all source scalar amplitudes (`i_source`) onto `stream` in stream order.
    pub fn encode_set_source_values(
        &mut self,
        stream: &mut GpuStream,
        values: &[f32],
    ) -> Result<(), String> {
        if values.len() != self.setup.sources.len() {
            return Err(format!(
                "Expected {} source values, got {}",
                self.setup.sources.len(),
                values.len()
            ));
        }
        if self.source_uniforms_dirty {
            for (source, &val) in self.setup.sources.iter_mut().zip(values.iter()) {
                source.cpu.value = val;
            }
            self.ensure_uniforms_on_stream(stream);
        } else {
            for (source, &val) in self.setup.sources.iter_mut().zip(values.iter()) {
                source
                    .stage_value(stream, val)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Encodes external current source injection onto `stream`.
    pub fn encode_apply_sources(&mut self, stream: &mut GpuStream) {
        self.ensure_uniforms_on_stream(stream);
        self.ensure_step_bind_groups();
        let bind_groups = self.cached_bind_groups.as_ref().unwrap();
        self.engine
            .encode_apply_sources_cached(stream.encoder(), bind_groups);
    }

    /// Encodes the Yee voltage (E-field + CPML `psi_v` + lumped inductors) update onto `stream`.
    pub fn encode_step_voltage(&mut self, stream: &mut GpuStream) {
        self.ensure_uniforms_on_stream(stream);
        self.ensure_step_bind_groups();
        let bind_groups = self.cached_bind_groups.as_ref().unwrap();
        self.engine
            .encode_update_voltage_cached(stream.encoder(), bind_groups);
    }

    /// Encodes the Yee current (H-field + CPML `psi_i` + lumped inductors) update onto `stream`
    /// and advances `current_step` by 1.
    pub fn encode_step_current(&mut self, stream: &mut GpuStream) {
        self.ensure_uniforms_on_stream(stream);
        self.ensure_step_bind_groups();
        let bind_groups = self.cached_bind_groups.as_ref().unwrap();
        self.engine
            .encode_update_current_cached(stream.encoder(), bind_groups);
        self.current_step += 1;
    }

    /// Encodes one complete FDTD step (`encode_step_voltage` -> `encode_apply_sources` ->
    /// `encode_step_current`) onto `stream`.
    pub fn encode_step_once(&mut self, stream: &mut GpuStream) {
        self.encode_step_voltage(stream);
        self.encode_apply_sources(stream);
        self.encode_step_current(stream);
    }

    /// Encodes `steps` FDTD steps with constant current source amplitudes onto `stream`.
    ///
    /// When `record_stride` is `Some(k)` (`k >= 1`), probes are sampled in stream order whenever
    /// `current_step % k == 0`.
    pub fn encode_steps(
        &mut self,
        stream: &mut GpuStream,
        steps: usize,
        record_stride: Option<usize>,
    ) {
        if steps == 0 {
            return;
        }
        let stride = record_stride.filter(|&s| s > 0);
        self.ensure_uniforms_on_stream(stream);
        self.ensure_step_bind_groups();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes
                .prepare_stream(stream, &self.setup.grid, total_needed);
        }

        for _ in 0..steps {
            let bind_groups = self.cached_bind_groups.as_ref().unwrap();
            self.engine
                .encode_step_fdtd_cached(stream.encoder(), bind_groups);
            self.current_step += 1;
            if let Some(stride) = stride
                && !self.probes.is_empty()
                && self.current_step.is_multiple_of(stride)
            {
                self.probes
                    .encode_sample_next_stream(stream, &self.setup.grid);
            }
        }
    }

    /// Encodes `waveforms.ncols()` FDTD steps driven by `[num_sources, num_steps]` amplitudes
    /// staged directly onto `stream` without submitting or allocating temporary waveform buffers.
    pub fn encode_waveforms(
        &mut self,
        stream: &mut GpuStream,
        waveforms: &Array2<f32>,
        record_stride: Option<usize>,
    ) -> Result<(), String> {
        if waveforms.nrows() != self.setup.sources.len() {
            return Err(format!(
                "Waveform table has {} rows, but setup has {} sources",
                waveforms.nrows(),
                self.setup.sources.len()
            ));
        }
        let total_steps = waveforms.ncols();
        if total_steps == 0 {
            return Ok(());
        }
        let stride = record_stride.filter(|&s| s > 0);
        self.ensure_uniforms_on_stream(stream);
        self.ensure_step_bind_groups();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, total_steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes
                .prepare_stream(stream, &self.setup.grid, total_needed);
        }

        for wf_step in 0..total_steps {
            for (src_idx, source) in self.setup.sources.iter_mut().enumerate() {
                source
                    .stage_value(stream, waveforms[[src_idx, wf_step]])
                    .map_err(|e| e.to_string())?;
            }
            let bind_groups = self.cached_bind_groups.as_ref().unwrap();
            self.engine
                .encode_step_fdtd_cached(stream.encoder(), bind_groups);
            self.current_step += 1;
            if let Some(stride) = stride
                && !self.probes.is_empty()
                && self.current_step.is_multiple_of(stride)
            {
                self.probes
                    .encode_sample_next_stream(stream, &self.setup.grid);
            }
        }
        Ok(())
    }

    /// Encodes GPU sampling of all registered probes into the next sample slot on `stream`.
    pub fn encode_record_probes(&mut self, stream: &mut GpuStream) -> Option<usize> {
        if self.probes.is_empty() {
            return None;
        }
        Some(
            self.probes
                .encode_sample_next_stream(stream, &self.setup.grid),
        )
    }

    /// Encodes a pooled GPU-to-CPU readback of all currently recorded probe samples onto `stream`.
    pub fn encode_read_probes(&self, stream: &mut GpuStream) -> Option<PendingProbeReadback> {
        self.probes.encode_read_all(stream)
    }

    /// Encodes a pooled GPU-to-CPU readback of one full 3D field component onto `stream`.
    pub fn encode_read_field(
        &self,
        stream: &mut GpuStream,
        component: FieldComponent,
    ) -> GpuReadback<Array3<f32>> {
        encode_read_field(stream, &self.setup.grid, component)
    }

    /// Encodes a pooled GPU-to-CPU 2D slice readback onto `stream`.
    pub fn encode_read_slice(
        &mut self,
        stream: &mut GpuStream,
        component: FieldComponent,
        axis: Axis3D,
        index: usize,
        stride_2d: [usize; 2],
    ) -> Result<PendingFieldReadback, String> {
        let shape = component.shape(&self.setup.grid);
        let spec = StreamChannelSpec::slice("slice", component, axis, index, stride_2d, shape)?;
        let kernel = self
            .extract_kernel
            .get_or_insert_with(|| KernelExtractSubvolume::new(self.device.clone()));
        encode_read_channel(stream, kernel, &self.setup.grid, self.current_step, &spec)
    }

    /// Encodes a pooled GPU-to-CPU 3D ROI/strided subvolume readback onto `stream`.
    pub fn encode_read_subvolume(
        &mut self,
        stream: &mut GpuStream,
        component: FieldComponent,
        offset: [usize; 3],
        box_size: Option<[usize; 3]>,
        stride: [usize; 3],
    ) -> Result<PendingFieldReadback, String> {
        let shape = component.shape(&self.setup.grid);
        let spec = StreamChannelSpec::subvolume(
            "subvolume",
            component,
            offset,
            box_size,
            stride,
            shape,
        )?;
        let kernel = self
            .extract_kernel
            .get_or_insert_with(|| KernelExtractSubvolume::new(self.device.clone()));
        encode_read_channel(stream, kernel, &self.setup.grid, self.current_step, &spec)
    }

    /// Encodes GPU domain-energy reduction (`sum(Vx^2+Vy^2+Vz^2)`, `sum(Ix^2+Iy^2+Iz^2)`) and
    /// pooled readback directly onto `stream`, returning a standalone `'static` [`GpuReadback`].
    pub fn encode_sample_energies(&mut self, stream: &mut GpuStream) -> GpuReadback<(f32, f32)> {
        if self.energy_monitor.is_none() {
            let mut monitor = ProbeRecorder::new(self.device.clone());
            for component in FieldComponent::ALL {
                let spec = ProbeSpec::domain_energy(
                    format!("_energy_{component:?}"),
                    component,
                    &self.setup.grid,
                );
                monitor
                    .add_probe(&self.setup.grid, spec)
                    .expect("domain energy probe is always valid");
            }
            self.energy_monitor = Some(monitor);
        }
        let monitor = self.energy_monitor.as_mut().unwrap();
        monitor.clear_samples();
        monitor.encode_sample_at_stream(stream, &self.setup.grid, 0);
        monitor
            .encode_read_all(stream)
            .expect("energy monitor must produce a readback")
            .map(|row| {
                let e_v = row[[0, 0]] + row[[0, 1]] + row[[0, 2]];
                let e_i = row[[0, 3]] + row[[0, 4]] + row[[0, 5]];
                (e_v, e_i)
            })
    }

    /// Enqueues one non-blocking chunk for `tracker` and returns a standalone
    /// [`DecayStepOutcome`] without holding any borrow of `self` across `.await`.
    pub fn enqueue_decay_step(
        &mut self,
        tracker: &DecayStopTracker,
        waveforms: Option<&Array2<f32>>,
    ) -> Result<DecayStepOutcome, String> {
        if let Some(wf) = waveforms
            && wf.nrows() != self.setup.sources.len()
        {
            return Err(format!(
                "Waveform table has {} rows, but setup has {} sources",
                wf.nrows(),
                self.setup.sources.len()
            ));
        }

        let cfg = tracker.config();
        let batch_size = cfg.batch_size.max(1);

        match tracker.next_action() {
            DecayAction::Finished(res) => Ok(DecayStepOutcome::Finished(res)),
            DecayAction::SampleInitialEnergy => {
                let mut stream = self.stream(Some("simulation:decay_init_energy"));
                let energy = self.encode_sample_energies(&mut stream);
                stream.submit();
                Ok(DecayStepOutcome::PendingEnergy {
                    steps_encoded: 0,
                    energy,
                })
            }
            DecayAction::RunWaveformChunk { wf_start, steps } => {
                let wf = waveforms.ok_or_else(|| {
                    "DecayStopTracker expected waveforms for RunWaveformChunk".to_owned()
                })?;
                if steps <= batch_size {
                    let slice = wf.slice(s![.., wf_start..wf_start + steps]).to_owned();
                    let mut stream = self.stream(Some("simulation:decay_wf_chunk"));
                    self.encode_waveforms(&mut stream, &slice, cfg.record_stride)?;
                    let energy = self.encode_sample_energies(&mut stream);
                    stream.submit();
                    Ok(DecayStepOutcome::PendingEnergy {
                        steps_encoded: steps,
                        energy,
                    })
                } else {
                    let slice = wf.slice(s![.., wf_start..wf_start + steps]).to_owned();
                    self.run_with_waveforms(&slice, batch_size, cfg.record_stride)?;
                    let mut stream = self.stream(Some("simulation:decay_wf_energy"));
                    let energy = self.encode_sample_energies(&mut stream);
                    stream.submit();
                    Ok(DecayStepOutcome::PendingEnergy {
                        steps_encoded: steps,
                        energy,
                    })
                }
            }
            DecayAction::RunConstantChunk {
                steps,
                zero_sources,
            } => {
                if steps <= batch_size {
                    let mut stream = self.stream(Some("simulation:decay_const_chunk"));
                    if zero_sources && !self.setup.sources.is_empty() {
                        let zeros = vec![0.0f32; self.setup.sources.len()];
                        self.encode_set_source_values(&mut stream, &zeros)?;
                    }
                    self.encode_steps(&mut stream, steps, cfg.record_stride);
                    let energy = self.encode_sample_energies(&mut stream);
                    stream.submit();
                    Ok(DecayStepOutcome::PendingEnergy {
                        steps_encoded: steps,
                        energy,
                    })
                } else {
                    if zero_sources && !self.setup.sources.is_empty() {
                        let zeros = vec![0.0f32; self.setup.sources.len()];
                        self.set_source_values(&zeros)?;
                    }
                    self.run_steps(steps, batch_size, cfg.record_stride);
                    let mut stream = self.stream(Some("simulation:decay_const_energy"));
                    let energy = self.encode_sample_energies(&mut stream);
                    stream.submit();
                    Ok(DecayStepOutcome::PendingEnergy {
                        steps_encoded: steps,
                        energy,
                    })
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Implicit custom-loop convenience API (backed by `pending_stream`, with
    // stream-ordered uniform staging and zero mid-loop flushes!)
    // -------------------------------------------------------------------------

    /// Updates one source's scalar amplitude for low-level step-by-step loops.
    ///
    /// Staged in stream order onto any active pending stream without forcing a GPU flush.
    pub fn set_source_value(&mut self, source_idx: usize, value: f32) -> Result<(), String> {
        let len = self.setup.sources.len();
        if source_idx >= len {
            return Err(format!("Source index {source_idx} out of bounds (len={len})"));
        }
        if let Some(mut stream) = self.pending_stream.take() {
            let res = self.encode_set_source_value(&mut stream, source_idx, value);
            self.pending_stream = Some(stream);
            return res;
        }
        self.setup.sources[source_idx].cpu.value = value;
        self.source_uniforms_dirty = true;
        Ok(())
    }

    /// Updates all source scalar amplitudes for low-level step-by-step loops without flushing.
    pub fn set_source_values(&mut self, values: &[f32]) -> Result<(), String> {
        if values.len() != self.setup.sources.len() {
            return Err(format!(
                "Expected {} source values, got {}",
                self.setup.sources.len(),
                values.len()
            ));
        }
        if let Some(mut stream) = self.pending_stream.take() {
            let res = self.encode_set_source_values(&mut stream, values);
            self.pending_stream = Some(stream);
            return res;
        }
        for (source, &val) in self.setup.sources.iter_mut().zip(values.iter()) {
            source.cpu.value = val;
        }
        self.source_uniforms_dirty = true;
        Ok(())
    }

    /// Encodes external current source injection into the pending stream.
    pub fn apply_sources(&mut self) {
        let mut stream = self.take_or_new_pending_stream();
        self.encode_apply_sources(&mut stream);
        self.pending_stream = Some(stream);
    }

    /// Encodes the Yee voltage (E-field + CPML `psi_v`) update into the pending stream.
    pub fn step_voltage(&mut self) {
        let mut stream = self.take_or_new_pending_stream();
        self.encode_step_voltage(&mut stream);
        self.pending_stream = Some(stream);
    }

    /// Encodes the Yee current (H-field + CPML `psi_i`) update into the pending stream
    /// and advances `current_step` by 1.
    pub fn step_current(&mut self) {
        let mut stream = self.take_or_new_pending_stream();
        self.encode_step_current(&mut stream);
        self.pending_stream = Some(stream);
    }

    /// Encodes one complete FDTD step (`step_voltage` -> `apply_sources` -> `step_current`) into
    /// the pending stream.
    pub fn step_once(&mut self) {
        let mut stream = self.take_or_new_pending_stream();
        self.encode_step_once(&mut stream);
        self.pending_stream = Some(stream);
    }

    /// Encodes a custom user GPU pass directly into the pending stream (e.g., between
    /// [`Simulation::step_voltage`] and [`Simulation::step_current`]).
    pub fn encode_custom<F>(&mut self, hook: F)
    where
        F: FnOnce(&wgpu::Device, &mut wgpu::CommandEncoder, &Setup),
    {
        let mut stream = self.take_or_new_pending_stream();
        hook(&self.device, stream.encoder(), &self.setup);
        self.pending_stream = Some(stream);
    }

    /// Encodes GPU sampling of all registered probes into the next sample slot of the pending
    /// stream without forcing a flush. Returns `None` if no probes are registered.
    pub fn record_probes(&mut self) -> Option<usize> {
        if self.probes.is_empty() {
            return None;
        }
        let mut stream = self.take_or_new_pending_stream();
        let slot = self.encode_record_probes(&mut stream);
        self.pending_stream = Some(stream);
        slot
    }

    /// Submits any pending encoded commands to the GPU queue.
    pub fn flush(&mut self) {
        if let Some(stream) = self.pending_stream.take() {
            stream.submit();
        }
    }

    /// Submits any pending commands and returns a non-blocking [`GpuEvent`] that resolves once
    /// all GPU work recorded up to this point has completed.
    pub fn record_event(&mut self) -> GpuEvent {
        match self.pending_stream.take() {
            Some(stream) => stream.submit_with_event(),
            None => self.ctx.stream(Some("simulation:event")).submit_with_event(),
        }
    }

    /// Flushes pending commands and waits for *this simulation's submitted work* to complete
    /// (native only; uses a `SubmissionIndex`-scoped [`gpu_common::GpuEvent`]).
    pub fn sync(&mut self) {
        let ev = self.record_event();
        #[cfg(not(target_arch = "wasm32"))]
        ev.wait_blocking().unwrap();
        #[cfg(target_arch = "wasm32")]
        drop(ev);
    }

    /// Runs `steps` FDTD steps with constant current source values, packing `batch_size` steps
    /// into each [`GpuStream`] submission.
    ///
    /// When `record_stride` is `Some(k)` (`k >= 1`), probes are sampled on GPU whenever
    /// `current_step % k == 0` after each completed step.
    pub fn run_steps(&mut self, steps: usize, batch_size: usize, record_stride: Option<usize>) {
        if steps == 0 {
            return;
        }
        let batch_size = batch_size.max(1);
        let stride = record_stride.filter(|&s| s > 0);
        self.flush();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes.reserve(&self.queue, total_needed);
        }

        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(batch_size);
            let mut stream = self.ctx.stream(Some("simulation:run_steps_batch"));
            self.encode_steps(&mut stream, chunk, stride);
            stream.submit();
            remaining -= chunk;
        }
    }

    /// Runs `waveforms.ncols()` FDTD steps driven by a precomputed `[num_sources, num_steps]`
    /// amplitude table, packing `batch_size` steps into each [`GpuStream`] submission.
    pub fn run_with_waveforms(
        &mut self,
        waveforms: &Array2<f32>,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> Result<(), String> {
        if waveforms.nrows() != self.setup.sources.len() {
            return Err(format!(
                "Waveform table has {} rows, but setup has {} sources",
                waveforms.nrows(),
                self.setup.sources.len()
            ));
        }
        let total_steps = waveforms.ncols();
        if total_steps == 0 {
            return Ok(());
        }
        let batch_size = batch_size.max(1);
        let stride = record_stride.filter(|&s| s > 0);
        self.flush();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, total_steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes.reserve(&self.queue, total_needed);
        }

        let mut step_offset = 0;
        while step_offset < total_steps {
            let chunk = (total_steps - step_offset).min(batch_size);
            let mut stream = self.ctx.stream(Some("simulation:run_waveforms_batch"));
            self.ensure_uniforms_on_stream(&mut stream);
            self.ensure_step_bind_groups();

            if let Some(stride) = stride
                && !self.probes.is_empty()
            {
                let new_samples = count_stride_hits(self.current_step, chunk, stride);
                let total_needed = self.probes.recorded_samples() + new_samples;
                self.probes
                    .prepare_stream(&mut stream, &self.setup.grid, total_needed);
            }

            for local in 0..chunk {
                let wf_step = step_offset + local;
                for (src_idx, source) in self.setup.sources.iter_mut().enumerate() {
                    source
                        .stage_value(&mut stream, waveforms[[src_idx, wf_step]])
                        .map_err(|e| e.to_string())?;
                }
                let bind_groups = self.cached_bind_groups.as_ref().unwrap();
                self.engine
                    .encode_step_fdtd_cached(stream.encoder(), bind_groups);
                self.current_step += 1;
                if let Some(stride) = stride
                    && !self.probes.is_empty()
                    && self.current_step.is_multiple_of(stride)
                {
                    self.probes
                        .encode_sample_next_stream(&mut stream, &self.setup.grid);
                }
            }
            stream.submit();
            step_offset += chunk;
        }
        Ok(())
    }

    /// Runs `steps` FDTD steps using a streaming generator `source_fn(step_index, source_index)`
    /// staged directly onto each batch's [`GpuStream`], packing `batch_size` steps per submission.
    pub fn run_with_generator<F>(
        &mut self,
        steps: usize,
        batch_size: usize,
        record_stride: Option<usize>,
        mut source_fn: F,
    ) where
        F: FnMut(usize, usize) -> f32,
    {
        if steps == 0 {
            return;
        }
        let batch_size = batch_size.max(1);
        let stride = record_stride.filter(|&s| s > 0);
        self.flush();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes.reserve(&self.queue, total_needed);
        }

        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(batch_size);
            let chunk_start_step = self.current_step;
            let mut stream = self.ctx.stream(Some("simulation:run_generator_batch"));
            self.ensure_uniforms_on_stream(&mut stream);
            self.ensure_step_bind_groups();

            if let Some(stride) = stride
                && !self.probes.is_empty()
            {
                let new_samples = count_stride_hits(self.current_step, chunk, stride);
                let total_needed = self.probes.recorded_samples() + new_samples;
                self.probes
                    .prepare_stream(&mut stream, &self.setup.grid, total_needed);
            }

            for local in 0..chunk {
                for (src_idx, source) in self.setup.sources.iter_mut().enumerate() {
                    let val = source_fn(chunk_start_step + local, src_idx);
                    source
                        .stage_value(&mut stream, val)
                        .expect("source value staging must succeed");
                }
                let bind_groups = self.cached_bind_groups.as_ref().unwrap();
                self.engine
                    .encode_step_fdtd_cached(stream.encoder(), bind_groups);
                self.current_step += 1;
                if let Some(stride) = stride
                    && !self.probes.is_empty()
                    && self.current_step.is_multiple_of(stride)
                {
                    self.probes
                        .encode_sample_next_stream(&mut stream, &self.setup.grid);
                }
            }
            stream.submit();
            remaining -= chunk;
        }
    }

    /// Flushes pending GPU work and reads all recorded probe samples as an `Array2<f32>` of shape
    /// `[recorded_samples, num_probes]`.
    pub async fn read_probes(&mut self) -> Array2<f32> {
        self.flush();
        self.probes.read_all(&self.ctx).await
    }

    /// Flushes pending GPU work and initiates a non-blocking GPU probe readback suitable for
    /// real-time UI loops on both native and `wasm32`.
    pub fn begin_read_probes(&mut self) -> Option<PendingProbeReadback> {
        self.flush();
        self.probes.begin_read_all(&self.ctx)
    }

    /// Samples whole-domain electric (`sum(Vx^2 + Vy^2 + Vz^2)`) and magnetic
    /// (`sum(Ix^2 + Iy^2 + Iz^2)`) energy proxies on GPU using an internal probe recorder that does
    /// not disturb user-registered probes.
    pub async fn sample_domain_energies(&mut self) -> (f32, f32) {
        let mut stream = self.stream(Some("simulation:sample_domain_energies"));
        let rb = self.encode_sample_energies(&mut stream);
        stream.submit();
        rb.await.expect("Failed to read domain energies")
    }

    /// Runs FDTD steps with constant current sources until both electric and magnetic domain
    /// energies decay below `config.decay_db` relative to their observed peak, or until
    /// `config.max_steps` is reached.
    pub async fn run_until_decayed(
        &mut self,
        config: DecayStopConfig,
    ) -> Result<DecayStopResult, String> {
        self.run_decay_loop(None, config).await
    }

    /// Drives `waveforms` (`[num_sources, wf_steps]`) for the first `wf_steps` steps and then
    /// continues zero-source ringdown until domain energy decays below `config.decay_db` relative
    /// to peak (after at least `config.min_steps` steps) or until `config.max_steps` is reached.
    pub async fn run_with_waveforms_until_decayed(
        &mut self,
        waveforms: &Array2<f32>,
        config: DecayStopConfig,
    ) -> Result<DecayStopResult, String> {
        if waveforms.nrows() != self.setup.sources.len() {
            return Err(format!(
                "Waveform table has {} rows, but setup has {} sources",
                waveforms.nrows(),
                self.setup.sources.len()
            ));
        }
        self.run_decay_loop(Some(waveforms), config).await
    }

    async fn run_decay_loop(
        &mut self,
        waveforms: Option<&Array2<f32>>,
        config: DecayStopConfig,
    ) -> Result<DecayStopResult, String> {
        let mut tracker = DecayStopTracker::new(config, waveforms.map(Array2::ncols))?;
        loop {
            match self.enqueue_decay_step(&tracker, waveforms)? {
                DecayStepOutcome::Finished(res) => return Ok(res),
                DecayStepOutcome::PendingEnergy {
                    steps_encoded,
                    energy,
                } => {
                    let (e_v, e_i) = energy.await.map_err(|e| e.to_string())?;
                    if let Some(res) = tracker.observe_energy(steps_encoded, e_v, e_i)? {
                        return Ok(res);
                    }
                }
            }
        }
    }

    /// Runs the simulation until `condition` is satisfied (`FixedSteps`, `TransitTime` /
    /// `Reflections`, `EnergyDecay`, or `AnyOf` / `AllOf`).
    ///
    /// When `waveforms` is `Some(wf)` (shape `[num_sources, wf_steps]`), drives sources from `wf`
    /// and zeroes them once `wf` ends; when `None`, holds current source values constant.
    pub async fn run_until_stop(
        &mut self,
        condition: &StopCondition,
        waveforms: Option<&Array2<f32>>,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> Result<DecayStopResult, String> {
        condition.validate()?;
        let dt = self.setup.grid.dt as f64;
        if let Some(decay_cfg) = condition.decay_config(dt, batch_size, record_stride) {
            return match waveforms {
                Some(wf) => self.run_with_waveforms_until_decayed(wf, decay_cfg).await,
                None => self.run_until_decayed(decay_cfg).await,
            };
        }

        let target_steps = condition.max_steps(dt);
        if let Some(wf) = waveforms {
            if wf.nrows() != self.setup.sources.len() {
                return Err(format!(
                    "Waveform table has {} rows, but setup has {} sources",
                    wf.nrows(),
                    self.setup.sources.len()
                ));
            }
            let wf_steps = wf.ncols();
            let drive = target_steps.min(wf_steps);
            if drive > 0 {
                let slice = wf.slice(s![.., 0..drive]).to_owned();
                self.run_with_waveforms(&slice, batch_size, record_stride)?;
            }
            if target_steps > drive {
                let zeros = vec![0.0f32; self.setup.sources.len()];
                self.set_source_values(&zeros)?;
                self.run_steps(target_steps - drive, batch_size, record_stride);
            }
        } else {
            self.run_steps(target_steps, batch_size, record_stride);
        }

        Ok(DecayStopResult {
            steps_run: target_steps,
            converged: true,
            peak_energy: 0.0,
            final_energy: 0.0,
            final_decay_db: f32::NEG_INFINITY,
        })
    }

    /// Flushes pending GPU work and reads one full 3D field component (`shape = [nz, ny, nx]`).
    pub async fn read_field(&mut self, component: FieldComponent) -> Array3<f32> {
        self.flush();
        read_field_from_gpu(&self.ctx, &self.setup.grid, component).await
    }

    /// Starts a non-blocking GPU-to-CPU readback of a 2D slice along `axis` (`X`, `Y`, or `Z`).
    pub fn begin_read_slice(
        &mut self,
        component: FieldComponent,
        axis: Axis3D,
        index: usize,
        stride_2d: [usize; 2],
    ) -> Result<PendingFieldReadback, String> {
        self.flush();
        let shape = component.shape(&self.setup.grid);
        let spec = StreamChannelSpec::slice("slice", component, axis, index, stride_2d, shape)?;
        let kernel = self
            .extract_kernel
            .get_or_insert_with(|| KernelExtractSubvolume::new(self.device.clone()));
        begin_read_channel(
            &self.ctx,
            kernel,
            &self.setup.grid,
            self.current_step,
            &spec,
        )
    }

    /// Starts a non-blocking GPU-to-CPU readback of a 3D ROI / strided downsampled subvolume.
    pub fn begin_read_subvolume(
        &mut self,
        component: FieldComponent,
        offset: [usize; 3],
        box_size: Option<[usize; 3]>,
        stride: [usize; 3],
    ) -> Result<PendingFieldReadback, String> {
        self.flush();
        let shape = component.shape(&self.setup.grid);
        let spec = StreamChannelSpec::subvolume(
            "subvolume",
            component,
            offset,
            box_size,
            stride,
            shape,
        )?;
        let kernel = self
            .extract_kernel
            .get_or_insert_with(|| KernelExtractSubvolume::new(self.device.clone()));
        begin_read_channel(
            &self.ctx,
            kernel,
            &self.setup.grid,
            self.current_step,
            &spec,
        )
    }

    /// Starts a non-blocking GPU-to-CPU readback of one full 3D field (`shape = [nz, ny, nx]`).
    pub fn begin_read_field(
        &mut self,
        component: FieldComponent,
    ) -> Result<PendingFieldReadback, String> {
        self.begin_read_subvolume(component, [0, 0, 0], None, [1, 1, 1])
    }

    fn take_or_new_pending_stream(&mut self) -> GpuStream {
        self.pending_stream
            .take()
            .unwrap_or_else(|| self.ctx.stream(Some("simulation:custom_loop")))
    }

    fn ensure_uniforms_on_stream(&mut self, stream: &mut GpuStream) {
        if self.field_uniforms_dirty {
            self.engine
                .stage_field_uniforms(stream, &self.setup)
                .expect("field uniform staging must succeed");
            self.field_uniforms_dirty = false;
        }
        if self.source_uniforms_dirty {
            self.engine
                .stage_source_uniforms(stream, &mut self.setup)
                .expect("source uniform staging must succeed");
            self.source_uniforms_dirty = false;
        }
    }

    fn ensure_step_bind_groups(&mut self) {
        if self.cached_bind_groups.is_none() {
            self.cached_bind_groups = Some(self.engine.create_step_bind_groups(&self.setup));
        }
    }
}
