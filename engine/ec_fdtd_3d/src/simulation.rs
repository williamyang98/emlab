use ndarray::{Array2, Array3};

use crate::{
    probes::{FieldComponent, ProbeRecorder, ProbeSpec, read_field_from_gpu},
    runner::{Engine, GpuWaveformTable, Setup, StepBindGroups},
};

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
    device: wgpu::Device,
    queue: wgpu::Queue,
    engine: Engine,
    setup: Setup,
    probes: ProbeRecorder,
    current_step: usize,
    field_uniforms_dirty: bool,
    source_uniforms_dirty: bool,
    cached_bind_groups: Option<StepBindGroups>,
    pending_encoder: Option<wgpu::CommandEncoder>,
    pending_has_encoded_sources: bool,
    chunk_waveforms: Option<GpuWaveformTable>,
}

impl Simulation {
    /// Creates a new simulation from `setup` without baking materials yet, allowing further edits
    /// to `setup.grid.{epsilon_r, sigma_k, mu_r}` before calling [`Simulation::bake_materials`].
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, setup: Setup) -> Self {
        let engine = Engine::new(device.clone());
        let probes = ProbeRecorder::new(device.clone());
        Self {
            device,
            queue,
            engine,
            setup,
            probes,
            current_step: 0,
            field_uniforms_dirty: true,
            source_uniforms_dirty: true,
            cached_bind_groups: None,
            pending_encoder: None,
            pending_has_encoded_sources: false,
            chunk_waveforms: None,
        }
    }

    /// Creates a new simulation and immediately bakes materials + CPML profiles onto the GPU.
    pub fn new_baked(device: wgpu::Device, queue: wgpu::Queue, setup: Setup) -> Self {
        let mut sim = Self::new(device, queue, setup);
        sim.bake_materials();
        sim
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

    /// Encodes one complete FDTD step (`apply_sources` -> `step_voltage` -> `step_current`) into
    /// the pending command encoder.
    pub fn step_once(&mut self) {
        self.apply_sources();
        self.step_voltage();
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
        self.probes.read_all(&self.queue).await
    }

    /// Flushes pending GPU work and reads one full 3D field component (`shape = [nz, ny, nx]`).
    pub async fn read_field(&mut self, component: FieldComponent) -> Array3<f32> {
        self.flush();
        read_field_from_gpu(&self.queue, &self.setup.grid, component).await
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
