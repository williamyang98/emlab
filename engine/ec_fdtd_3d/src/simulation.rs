use gpu_common::{GpuContext, PollMode, primitives::Axis3D};
use ndarray::{Array2, Array3, s};

use crate::{
    lumped::{LumpedElement, PecSheet},
    probes::{
        FieldComponent, MicrostripPortSpec, PendingProbeReadback, PortProbe, ProbeRecorder,
        ProbeSpec, read_field_from_gpu,
    },
    runner::{Engine, GpuWaveformTable, Setup, StepBindGroups},
    shaders::kernel_extract_subvolume::KernelExtractSubvolume,
    streamer::{PendingFieldReadback, StreamChannelSpec, begin_read_channel},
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
#[derive(Clone, Copy, Debug)]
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
    pending_encoder: Option<wgpu::CommandEncoder>,
    pending_has_encoded_sources: bool,
    chunk_waveforms: Option<GpuWaveformTable>,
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
            pending_encoder: None,
            pending_has_encoded_sources: false,
            chunk_waveforms: None,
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

    /// Zeroes all voltage, current, and CPML auxiliary fields on CPU and GPU, clears recorded
    /// probe samples, and resets `current_step` to 0.
    pub fn reset_fields(&mut self) {
        self.flush();
        self.setup.grid.clear_fields();
        self.engine
            .copy_voltage_current_to_gpu(&self.queue, &self.setup);
        self.probes.clear_samples();
        self.current_step = 0;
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

    /// Updates one source's scalar amplitude for low-level step-by-step loops.
    ///
    /// Automatically flushes any pending command encoder that already encoded `apply_sources` so
    /// the uniform write cannot overwrite an earlier step's amplitude.
    pub fn set_source_value(&mut self, source_idx: usize, value: f32) -> Result<(), String> {
        let len = self.setup.sources.len();
        if source_idx >= len {
            return Err(format!("Source index {source_idx} out of bounds (len={len})"));
        }
        if self.pending_has_encoded_sources {
            self.flush();
        }
        self.setup.sources[source_idx].cpu.value = value;
        self.source_uniforms_dirty = true;
        Ok(())
    }

    /// Updates all source scalar amplitudes for low-level step-by-step loops.
    pub fn set_source_values(&mut self, values: &[f32]) -> Result<(), String> {
        if values.len() != self.setup.sources.len() {
            return Err(format!(
                "Expected {} source values, got {}",
                self.setup.sources.len(),
                values.len()
            ));
        }
        if self.pending_has_encoded_sources {
            self.flush();
        }
        for (source, &val) in self.setup.sources.iter_mut().zip(values.iter()) {
            source.cpu.value = val;
        }
        self.source_uniforms_dirty = true;
        Ok(())
    }

    /// Encodes external current source injection into the pending command encoder.
    pub fn apply_sources(&mut self) {
        self.ensure_uniforms();
        self.ensure_step_bind_groups();
        if self.pending_encoder.is_none() {
            self.pending_encoder = Some(self.new_encoder("simulation:custom_loop"));
        }
        let encoder = self.pending_encoder.as_mut().unwrap();
        let bind_groups = self.cached_bind_groups.as_ref().unwrap();
        self.engine.encode_apply_sources_cached(encoder, bind_groups);
        self.pending_has_encoded_sources = true;
    }

    /// Encodes the Yee voltage (E-field + CPML `psi_v`) update into the pending command encoder.
    pub fn step_voltage(&mut self) {
        self.ensure_uniforms();
        self.ensure_step_bind_groups();
        if self.pending_encoder.is_none() {
            self.pending_encoder = Some(self.new_encoder("simulation:custom_loop"));
        }
        let encoder = self.pending_encoder.as_mut().unwrap();
        let bind_groups = self.cached_bind_groups.as_ref().unwrap();
        self.engine.encode_update_voltage_cached(encoder, bind_groups);
    }

    /// Encodes the Yee current (H-field + CPML `psi_i`) update into the pending command encoder
    /// and advances `current_step` by 1.
    pub fn step_current(&mut self) {
        self.ensure_uniforms();
        self.ensure_step_bind_groups();
        if self.pending_encoder.is_none() {
            self.pending_encoder = Some(self.new_encoder("simulation:custom_loop"));
        }
        let encoder = self.pending_encoder.as_mut().unwrap();
        let bind_groups = self.cached_bind_groups.as_ref().unwrap();
        self.engine.encode_update_current_cached(encoder, bind_groups);
        self.current_step += 1;
    }

    /// Encodes one complete FDTD step (`step_voltage` -> `apply_sources` -> `step_current`) into
    /// the pending command encoder.
    pub fn step_once(&mut self) {
        self.step_voltage();
        self.apply_sources();
        self.step_current();
    }

    /// Encodes a custom user GPU pass directly into the pending command encoder (e.g., between
    /// [`Simulation::step_voltage`] and [`Simulation::step_current`]).
    pub fn encode_custom<F>(&mut self, hook: F)
    where
        F: FnOnce(&wgpu::Device, &mut wgpu::CommandEncoder, &Setup),
    {
        if self.pending_encoder.is_none() {
            self.pending_encoder = Some(self.new_encoder("simulation:custom_loop"));
        }
        let encoder = self.pending_encoder.as_mut().unwrap();
        hook(&self.device, encoder, &self.setup);
    }

    /// Encodes GPU sampling of all registered probes into the next sample slot of the pending
    /// command encoder. Returns `None` if no probes are registered.
    pub fn record_probes(&mut self) -> Option<usize> {
        if self.probes.is_empty() {
            return None;
        }
        let next_slot = self.probes.recorded_samples();
        if self.probes.needs_prepare(next_slot + 1) {
            self.flush();
            self.probes
                .prepare(&self.queue, &self.setup.grid, next_slot + 1);
        }
        if self.pending_encoder.is_none() {
            self.pending_encoder = Some(self.new_encoder("simulation:custom_loop"));
        }
        let encoder = self.pending_encoder.as_mut().unwrap();
        Some(self.probes.encode_sample_next(encoder, &self.setup.grid))
    }

    /// Submits any pending encoded commands to the GPU queue.
    pub fn flush(&mut self) {
        if let Some(encoder) = self.pending_encoder.take() {
            self.queue.submit([encoder.finish()]);
            self.pending_has_encoded_sources = false;
        }
    }

    /// Flushes pending commands and blocks until all submitted GPU work completes (native only).
    pub fn sync(&mut self) {
        self.flush();
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    }

    /// Runs `steps` FDTD steps with constant current source values, packing `batch_size` steps
    /// into each `CommandEncoder` / `queue.submit`.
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
        self.engine
            .prepare_step_uniforms(&self.queue, &mut self.setup);
        self.field_uniforms_dirty = false;
        self.source_uniforms_dirty = false;
        self.ensure_step_bind_groups();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes
                .prepare(&self.queue, &self.setup.grid, total_needed);
        }

        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(batch_size);
            let mut encoder = self.new_encoder("simulation:run_steps_batch");
            for _ in 0..chunk {
                self.engine.encode_step_fdtd_cached(
                    &mut encoder,
                    self.cached_bind_groups.as_ref().unwrap(),
                );
                self.current_step += 1;
                if let Some(stride) = stride
                    && !self.probes.is_empty()
                    && self.current_step.is_multiple_of(stride)
                {
                    self.probes
                        .encode_sample_next(&mut encoder, &self.setup.grid);
                }
            }
            self.queue.submit([encoder.finish()]);
            remaining -= chunk;
        }
    }

    /// Runs `waveforms.ncols()` FDTD steps driven by a precomputed `[num_sources, num_steps]`
    /// amplitude table uploaded once to the GPU, packing `batch_size` steps into each
    /// `CommandEncoder`.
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
        self.engine
            .prepare_step_uniforms(&self.queue, &mut self.setup);
        self.field_uniforms_dirty = false;
        self.source_uniforms_dirty = false;
        self.ensure_step_bind_groups();

        let table = GpuWaveformTable::from_array(&self.device, &self.queue, waveforms);

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, total_steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes
                .prepare(&self.queue, &self.setup.grid, total_needed);
        }

        let mut step_offset = 0;
        while step_offset < total_steps {
            let chunk = (total_steps - step_offset).min(batch_size);
            let mut encoder = self.new_encoder("simulation:run_waveforms_batch");
            for local in 0..chunk {
                let wf_step = step_offset + local;
                table.encode_copy_step_to_sources(&mut encoder, &self.setup, wf_step);
                self.engine.encode_step_fdtd_cached(
                    &mut encoder,
                    self.cached_bind_groups.as_ref().unwrap(),
                );
                self.current_step += 1;
                if let Some(stride) = stride
                    && !self.probes.is_empty()
                    && self.current_step.is_multiple_of(stride)
                {
                    self.probes
                        .encode_sample_next(&mut encoder, &self.setup.grid);
                }
            }
            self.queue.submit([encoder.finish()]);
            step_offset += chunk;
        }

        for (src_idx, source) in self.setup.sources.iter_mut().enumerate() {
            source.cpu.value = waveforms[[src_idx, total_steps - 1]];
        }
        Ok(())
    }

    /// Runs `steps` FDTD steps using a streaming generator `source_fn(step_index, source_index)`
    /// evaluated per batch into a reusable GPU staging table, packing `batch_size` steps into each
    /// `CommandEncoder`.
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
        let num_sources = self.setup.sources.len();

        self.flush();
        self.engine
            .prepare_step_uniforms(&self.queue, &mut self.setup);
        self.field_uniforms_dirty = false;
        self.source_uniforms_dirty = false;
        self.ensure_step_bind_groups();

        if let Some(stride) = stride
            && !self.probes.is_empty()
        {
            let new_samples = count_stride_hits(self.current_step, steps, stride);
            let total_needed = self.probes.recorded_samples() + new_samples;
            self.probes
                .prepare(&self.queue, &self.setup.grid, total_needed);
        }

        let need_new_table = match &self.chunk_waveforms {
            Some(t) => t.num_sources() != num_sources || t.num_steps() < batch_size.min(steps),
            None => true,
        };
        if need_new_table && num_sources > 0 {
            self.chunk_waveforms = Some(GpuWaveformTable::new(
                &self.device,
                num_sources,
                batch_size.min(steps),
            ));
        }

        let mut host_chunk = vec![0.0f32; num_sources * batch_size.min(steps)];
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(batch_size);
            let chunk_start_step = self.current_step;

            if num_sources > 0 {
                let active_len = num_sources * chunk;
                for src_idx in 0..num_sources {
                    for local in 0..chunk {
                        host_chunk[src_idx * chunk + local] =
                            source_fn(chunk_start_step + local, src_idx);
                    }
                }
                self.chunk_waveforms
                    .as_ref()
                    .unwrap()
                    .write_rows(&self.queue, &host_chunk[..active_len], chunk);
            }

            let mut encoder = self.new_encoder("simulation:run_generator_batch");
            for local in 0..chunk {
                if let Some(table) = &self.chunk_waveforms
                    && num_sources > 0
                {
                    table.encode_copy_step_to_sources(&mut encoder, &self.setup, local);
                }
                self.engine.encode_step_fdtd_cached(
                    &mut encoder,
                    self.cached_bind_groups.as_ref().unwrap(),
                );
                self.current_step += 1;
                if let Some(stride) = stride
                    && !self.probes.is_empty()
                    && self.current_step.is_multiple_of(stride)
                {
                    self.probes
                        .encode_sample_next(&mut encoder, &self.setup.grid);
                }
            }
            self.queue.submit([encoder.finish()]);

            if num_sources > 0 {
                for (src_idx, source) in self.setup.sources.iter_mut().enumerate() {
                    source.cpu.value = host_chunk[src_idx * chunk + (chunk - 1)];
                }
            }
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
        self.flush();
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
        if monitor.needs_prepare(1) {
            monitor.prepare(&self.queue, &self.setup.grid, 1);
        }
        let mut stream = self.ctx.stream(Some("simulation:sample_domain_energies"));
        monitor.encode_sample_at(stream.encoder(), &self.setup.grid, 0);
        let rb = monitor
            .encode_read_all(&mut stream)
            .expect("energy monitor must produce a readback");
        stream.submit();
        let row = rb.await.expect("Failed to read domain energies");
        let e_v = row[[0, 0]] + row[[0, 1]] + row[[0, 2]];
        let e_i = row[[0, 3]] + row[[0, 4]] + row[[0, 5]];
        (e_v, e_i)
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
        if !config.decay_db.is_finite() || config.decay_db >= 0.0 {
            return Err(format!(
                "decay_db must be finite and negative (e.g. -50.0), got {}",
                config.decay_db
            ));
        }
        if config.check_every == 0 {
            return Err("check_every must be >= 1".to_owned());
        }
        if config.max_steps == 0 {
            return Ok(DecayStopResult {
                steps_run: 0,
                converged: false,
                peak_energy: 0.0,
                final_energy: 0.0,
                final_decay_db: f32::NEG_INFINITY,
            });
        }

        let batch_size = config.batch_size.max(1);
        let threshold_ratio = 10.0f64.powf((config.decay_db as f64) / 10.0);
        let wf_len = waveforms.map_or(0, |w| w.ncols());
        let num_sources = self.setup.sources.len();

        let mut steps_run = 0usize;
        let mut peak_v = 0.0f64;
        let mut peak_i = 0.0f64;
        let mut final_v = 0.0f64;
        let mut final_decay_db = f32::NEG_INFINITY;
        let mut converged = false;
        let mut sources_zeroed = false;

        // Seed peak energy from any fields already present before this call (e.g. ringdown after
        // an earlier waveform call).
        let (init_v, init_i) = self.sample_domain_energies().await;
        if !init_v.is_finite() || !init_i.is_finite() {
            return Err("Field energy is non-finite before starting run_until_decayed".to_owned());
        }
        peak_v = peak_v.max(init_v as f64);
        peak_i = peak_i.max(init_i as f64);

        while steps_run < config.max_steps {
            let remaining = config.max_steps - steps_run;
            let chunk = if let Some(wf) = waveforms
                && steps_run < wf_len
            {
                let wf_rem = wf_len - steps_run;
                let n = config.check_every.min(remaining).min(wf_rem);
                let slice = wf.slice(s![.., steps_run..steps_run + n]).to_owned();
                self.run_with_waveforms(&slice, batch_size, config.record_stride)?;
                n
            } else {
                if waveforms.is_some() && !sources_zeroed && num_sources > 0 {
                    let zeros = vec![0.0f32; num_sources];
                    self.set_source_values(&zeros)?;
                    sources_zeroed = true;
                }
                let n = config.check_every.min(remaining);
                self.run_steps(n, batch_size, config.record_stride);
                n
            };
            steps_run += chunk;

            let (e_v, e_i) = self.sample_domain_energies().await;
            if !e_v.is_finite() || !e_i.is_finite() {
                return Err(format!(
                    "Field energy became non-finite at step {}",
                    self.current_step
                ));
            }
            let e_v_f64 = e_v as f64;
            let e_i_f64 = e_i as f64;
            peak_v = peak_v.max(e_v_f64);
            peak_i = peak_i.max(e_i_f64);
            final_v = e_v_f64;

            let ratio_v = if peak_v > 0.0 { e_v_f64 / peak_v } else { 0.0 };
            let ratio_i = if peak_i > 0.0 { e_i_f64 / peak_i } else { 0.0 };
            let ratio = ratio_v.max(ratio_i);
            let has_energy = peak_v > 0.0 || peak_i > 0.0;
            final_decay_db = if !has_energy || ratio <= 0.0 {
                f32::NEG_INFINITY
            } else {
                (10.0 * ratio.log10()) as f32
            };

            if steps_run >= config.min_steps && has_energy && ratio <= threshold_ratio {
                converged = true;
                break;
            }
        }

        Ok(DecayStopResult {
            steps_run,
            converged,
            peak_energy: peak_v as f32,
            final_energy: final_v as f32,
            final_decay_db,
        })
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

    fn ensure_uniforms(&mut self) {
        if self.field_uniforms_dirty {
            if self.pending_encoder.is_some() {
                self.flush();
            }
            self.engine.prepare_field_uniforms(&self.queue, &self.setup);
            self.field_uniforms_dirty = false;
        }
        if self.source_uniforms_dirty {
            if self.pending_has_encoded_sources {
                self.flush();
            }
            self.engine
                .prepare_source_uniforms(&self.queue, &mut self.setup);
            self.source_uniforms_dirty = false;
        }
    }

    fn ensure_step_bind_groups(&mut self) {
        if self.cached_bind_groups.is_none() {
            self.cached_bind_groups = Some(self.engine.create_step_bind_groups(&self.setup));
        }
    }

    fn new_encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }
}
