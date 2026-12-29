use gpu_common::memory::TrackedDevice as _;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use cgmath::Vector3;
use gpu_common::{
    GpuContext, GpuError, GpuEvent, GpuReadback, GpuStream,
    ndgpuarray::GpuBufferBinding,
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};
use ndarray::{Array3, ArrayD};

use crate::{
    cut_copper::CutCopper,
    cpml::PmlConfig,
    error::{FdtdError, FdtdResult},
    features::{
        FarFieldId, LinePortId, LumpedPortHandle, PortId, ProbeId, ScaledProbe, ScaledProbeSpec,
        SceneHandles, SourceId,
    },
    field_component::FieldTarget,
    grid::{FieldData, Grid},
    lumped::{LumpedElement, LumpedInductorGpuState, PecSheet},
    ntff::{FarFieldTicket, NtffBank, NtffProbeHandle, NtffProbeSpec, NtffTicket},
    probes::{
        MicrostripPortSpec, PortProbe, ProbeBank, ProbeHandle, ProbeSpec, ProbeTicket,
        VectorProbeHandle, VectorProbeSpec,
    },
    render::{FieldRenderShader, ReadSpec, RenderView, WriteSpec},
    runner::{DiscreteScene, Engine, GpuCurrentSource, SourceHandle, SourceSpec, StepBindGroups},
    shaders::kernel_write_subvolume::WriteParams,
    streamer::StreamChannelSpec,
};

/// Stream-ordered 3D EC-FDTD runtime simulation created by
/// [`crate::runner::DiscreteScene::bake_simulation`].
///
/// Owns the FDTD compute kernels, dynamic sources, and batched circular-buffer probes, while
/// sharing cheaply cloneable [`FieldData`] and [`GpuStream`] handles with external renderers,
/// streamers, or custom shaders.
pub struct Simulation {
    stream: GpuStream,
    field_data: FieldData,
    engine: Engine,
    grid: Grid,
    lumped_inductors: LumpedInductorGpuState,
    step_bind_groups: StepBindGroups,
    sources: Vec<GpuCurrentSource>,
    probes: ProbeBank,
    ntff: NtffBank,
    pec_sheets: Vec<PecSheet>,
    lumped_elements: Vec<LumpedElement>,
    cut_copper: CutCopper,
    current_step: Arc<AtomicUsize>,
    /// Handles for the baked scene's declared features, indexed by their ids.
    scene: SceneHandles,
}

impl Simulation {
    pub(crate) fn from_baked(
        stream: GpuStream,
        engine: Engine,
        grid: Grid,
        lumped_inductors: LumpedInductorGpuState,
        pec_sheets: Vec<PecSheet>,
        lumped_elements: Vec<LumpedElement>,
        cut_copper: CutCopper,
    ) -> Self {
        let current_step = Arc::new(AtomicUsize::new(0));
        let field_data = FieldData::from_grid(&grid, Arc::clone(&current_step));
        let probes = ProbeBank::new(stream.device().clone());
        let ntff = NtffBank::new(stream.device().clone());
        let step_bind_groups = engine.create_step_bind_groups(&grid, &lumped_inductors);
        Self {
            stream,
            field_data,
            engine,
            grid,
            lumped_inductors,
            step_bind_groups,
            sources: Vec::new(),
            probes,
            ntff,
            pec_sheets,
            lumped_elements,
            cut_copper,
            current_step,
            scene: SceneHandles::default(),
        }
    }

    /// Registers `scene`'s sources, probes, ports, and far-field boxes, in declaration order.
    pub(crate) fn register_scene_features(&mut self, scene: &DiscreteScene) -> FdtdResult<()> {
        gpu_common::profile_scope!("Simulation::register_scene_features");
        for spec in &scene.sources {
            let h = self.add_source(spec.clone())?;
            self.scene.sources.push(h);
        }
        for p in &scene.probes {
            let probe = self.add_scaled_probe(p)?;
            self.scene.probes.push(probe);
        }
        for port in &scene.ports {
            let source = port.source().map(|s| self.add_source(s)).transpose()?;
            let voltage = self.add_scaled_probe(&port.voltage_probe())?;
            let current = self.add_scaled_probe(&port.current_probe())?;
            self.scene.ports.push(LumpedPortHandle {
                label: port.label.clone(),
                source,
                voltage,
                current,
                impedance_ohms: f64::from(port.impedance_ohms),
                source_per_amp: 1.0 / f64::from(port.parallel_edges()),
            });
        }
        for spec in &scene.far_fields {
            let h = self.add_probe(spec.clone())?;
            self.scene.far_fields.push(h);
        }
        for spec in &scene.line_ports {
            let probe = PortProbe {
                label: spec.label.clone(),
                x_index: spec.plane_index,
                v_probe: self.add_probe(spec.voltage.clone())?,
                i_probe: self.add_probe(spec.current.clone())?,
                spatial_average_x: true,
            };
            self.scene.line_ports.push(probe);
        }
        Ok(())
    }

    fn add_scaled_probe(&mut self, p: &ScaledProbeSpec) -> FdtdResult<ScaledProbe> {
        Ok(ScaledProbe {
            handle: self.add_probe(p.spec.clone())?,
            scale: p.scale,
        })
    }

    /// The source a baked scene declared as `id`.
    pub fn source(&self, id: SourceId) -> Option<SourceHandle> {
        self.scene.sources.get(id.index()).copied()
    }

    /// The probe a baked scene declared as `id`, with its scale.
    pub fn probe(&self, id: ProbeId) -> Option<&ScaledProbe> {
        self.scene.probes.get(id.index())
    }

    /// The lumped port a baked scene declared as `id`.
    pub fn port(&self, id: PortId) -> Option<&LumpedPortHandle> {
        self.scene.ports.get(id.index())
    }

    /// The transmission-line measurement plane a baked scene declared as `id`.
    pub fn line_port(&self, id: LinePortId) -> Option<&PortProbe> {
        self.scene.line_ports.get(id.index())
    }

    /// The NTFF box a baked scene declared as `id`.
    pub fn far_field(&self, id: FarFieldId) -> Option<&NtffProbeHandle> {
        self.scene.far_fields.get(id.index())
    }

    pub fn context(&self) -> &GpuContext {
        self.stream.context()
    }

    /// Cheap, cloneable handle to the underlying persistent [`GpuStream`].
    pub fn stream(&self) -> GpuStream {
        self.stream.clone()
    }

    /// Cheap, cloneable, `'static` zero-copy handle to all baked GPU buffers, grid metadata, and
    /// live step counter. Pass to `FieldRenderShader` renderers, `FieldStreamer`, `Window`, or custom shaders.
    pub fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    pub fn size(&self) -> Vector3<usize> {
        self.grid.size
    }

    pub fn dt(&self) -> f64 {
        self.grid.dt
    }

    pub fn pml(&self) -> &PmlConfig {
        &self.grid.pml
    }

    pub fn pec_sheets(&self) -> &[PecSheet] {
        &self.pec_sheets
    }

    pub fn lumped_elements(&self) -> &[LumpedElement] {
        &self.lumped_elements
    }

    pub fn source_specs(&self) -> Vec<SourceSpec> {
        self.sources.iter().map(|s| s.spec.clone()).collect()
    }

    pub fn current_step(&self) -> usize {
        self.current_step.load(Ordering::Acquire)
    }

    pub fn current_time(&self) -> f64 {
        (self.current_step() as f64) * self.grid.dt
    }

    pub fn num_sources(&self) -> usize {
        self.sources.len()
    }

    pub fn num_probes(&self) -> usize {
        self.probes.len()
    }

    pub fn num_ntff_probes(&self) -> usize {
        self.ntff.len()
    }

    /// Returns resolved [`NtffProbeSpec`] metadata for every registered NTFF Huygens box.
    pub fn ntff_probe_specs(&self) -> Vec<NtffProbeSpec> {
        self.ntff.probe_specs()
    }

    pub fn probes(&self) -> Vec<ProbeHandle> {
        self.probes.handles()
    }

    /// Dynamically attaches a current source to this baked simulation.
    pub fn add_source(&mut self, spec: SourceSpec) -> FdtdResult<SourceHandle> {
        let gpu_src = GpuCurrentSource::new(
            self.stream.device(),
            &self.engine,
            &self.grid,
            &self.stream,
            spec,
        )?;
        let handle = SourceHandle(self.sources.len());
        self.sources.push(gpu_src);
        Ok(handle)
    }

    /// Dynamically attaches any probe specification implementing [`ProbeRegistration`]
    /// ([`ProbeSpec`], [`VectorProbeSpec`], [`NtffProbeSpec`], or [`MicrostripPortSpec`]).
    pub fn add_probe<S: ProbeRegistration>(&mut self, spec: S) -> FdtdResult<S::Handle> {
        spec.register(self)
    }

    /// Stream-ordered sparse amplitude update for one or more sources.
    pub fn update_sources(&mut self, updates: &[(SourceHandle, f32)]) -> FdtdResult<()> {
        gpu_common::profile_scope!("Simulation::update_sources");
        let num_sources = self.sources.len();
        for &(handle, value) in updates {
            let idx = handle.0;
            let Some(source) = self.sources.get_mut(idx) else {
                return Err(FdtdError::InvalidSourceHandle {
                    index: idx,
                    num_sources,
                });
            };
            source.stage_value(&self.stream, value)?;
        }
        Ok(())
    }

    /// Stream-ordered amplitude update for a single source.
    pub fn update_source(&mut self, handle: SourceHandle, value: f32) -> FdtdResult<()> {
        self.update_sources(&[(handle, value)])
    }

    /// Enqueues the Yee voltage (E-field + CPML `psi_v` + lumped inductors) update onto the stream.
    pub fn step_voltage(&mut self) {
        gpu_common::profile_scope!("Simulation::step_voltage");
        self.stream.with_encoder(|encoder| {
            self.engine
                .encode_update_voltage_cached(encoder, &self.step_bind_groups);
        });
    }

    /// Enqueues external current source injection onto the stream.
    pub fn apply_sources(&mut self) {
        gpu_common::profile_scope!("Simulation::apply_sources");
        self.stream.with_encoder(|encoder| {
            self.engine.encode_apply_sources(encoder, &self.sources);
        });
    }

    /// Enqueues the Yee current (H-field + CPML `psi_i` + lumped inductors) update onto the stream
    /// and advances `current_step` by 1.
    pub fn step_current(&mut self) {
        gpu_common::profile_scope!("Simulation::step_current");
        self.stream.with_encoder(|encoder| {
            self.engine
                .encode_update_current_cached(encoder, &self.step_bind_groups);
        });
        self.current_step.fetch_add(1, Ordering::AcqRel);
        self.stream.record_op();
    }

    /// Enqueues one complete FDTD step (`voltage -> sources -> current`) onto the stream.
    ///
    /// Running voltage before sources evaluates `V^{n+1} = beta * V^n - alpha * cI + alpha * I_src`
    /// exactly even on edges with finite shunt resistance (`beta != 1`, e.g. 50-ohm lumped ports).
    pub fn step(&mut self) {
        gpu_common::profile_scope!("Simulation::step");
        self.stream.with_encoder(|encoder| {
            self.engine
                .encode_update_voltage_cached(encoder, &self.step_bind_groups);
            self.engine.encode_apply_sources(encoder, &self.sources);
            self.engine
                .encode_update_current_cached(encoder, &self.step_bind_groups);
        });
        self.current_step.fetch_add(1, Ordering::AcqRel);
        self.stream.record_op();
    }

    /// Enqueues GPU sampling of the requested scalar probes onto the stream and returns one
    /// [`ProbeTicket<f32>`] per handle.
    ///
    /// - If a probe's GPU batch buffer (`batch_size`) did not fill, its ticket is
    ///   [`ProbeTicket::Empty`] (resolves immediately to `Ok(None)` with zero allocation).
    /// - If a probe's batch buffer filled (every call when `batch_size == 1`), its ticket is
    ///   [`ProbeTicket::Pending`] (resolves to `Ok(Some(Vec<ProbeSample<f32>>))`).
    pub fn sample_probes(
        &mut self,
        handles: &[&ProbeHandle],
    ) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        gpu_common::profile_scope!("Simulation::sample_probes");
        let time = self.current_time();
        self.probes
            .sample_probes(&self.stream, &self.field_data, handles, time)
    }

    /// Enqueues GPU sampling for any probe handle implementing [`Probe`]
    /// ([`ProbeHandle`], [`VectorProbeHandle`], [`NtffProbeHandle`], or [`PortProbe`]).
    pub fn sample_probe<P: Probe>(&mut self, handle: &P) -> Result<P::Ticket, GpuError> {
        gpu_common::profile_scope!("Simulation::sample_probe");
        handle.sample(self)
    }

    /// Forces a flush / snapshot readback for any probe handle implementing [`Probe`]
    /// ([`ProbeHandle`], [`VectorProbeHandle`], [`NtffProbeHandle`], or [`PortProbe`]).
    pub fn flush_probe<P: Probe>(&mut self, handle: &P) -> Result<P::Ticket, GpuError> {
        gpu_common::profile_scope!("Simulation::flush_probe");
        handle.flush(self)
    }

    /// Forces partial GPU-to-CPU batch readbacks for any requested scalar probes with buffered
    /// samples (`0 < buffered < batch_size`), returning [`ProbeTicket::Empty`] for probes with no
    /// buffered samples.
    pub fn flush_probes(
        &mut self,
        handles: &[&ProbeHandle],
    ) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        gpu_common::profile_scope!("Simulation::flush_probes");
        self.probes.flush_probes(&self.stream, handles)
    }

    /// Forces partial batch readbacks for all registered scalar probes with buffered samples.
    pub fn flush_all_probes(&mut self) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        gpu_common::profile_scope!("Simulation::flush_all_probes");
        self.probes.flush_all(&self.stream)
    }

    /// Evaluates the far-field Huygens integral directly on the GPU from the probe's VRAM DFT
    /// accumulator, returning an async [`FarFieldTicket`] without copying surface phasors to CPU.
    pub fn eval_ntff_far_field(
        &mut self,
        handle: &NtffProbeHandle,
        theta_rad: &[f64],
        phi_rad: &[f64],
        freq_indices: Option<&[usize]>,
    ) -> Result<FarFieldTicket, GpuError> {
        gpu_common::profile_scope!("Simulation::eval_ntff_far_field");
        self.ntff
            .eval_far_field(&self.stream, handle, theta_rad, phi_rad, freq_indices)
    }

    /// GPU-accelerated elevation cut at fixed azimuth `phi_rad` spanning `theta in [0, pi]`.
    pub fn eval_ntff_phi_cut(
        &mut self,
        handle: &NtffProbeHandle,
        phi_rad: f64,
        n_theta: usize,
        freq_indices: Option<&[usize]>,
    ) -> Result<FarFieldTicket, GpuError> {
        gpu_common::profile_scope!("Simulation::eval_ntff_phi_cut");
        let n = n_theta.max(2);
        let theta: Vec<f64> = (0..n)
            .map(|i| std::f64::consts::PI * (i as f64) / ((n - 1) as f64))
            .collect();
        let phi = vec![phi_rad; n];
        self.eval_ntff_far_field(handle, &theta, &phi, freq_indices)
    }

    /// GPU-accelerated azimuth cut at fixed elevation `theta_rad` spanning `phi in [0, 2*pi]`.
    pub fn eval_ntff_theta_cut(
        &mut self,
        handle: &NtffProbeHandle,
        theta_rad: f64,
        n_phi: usize,
        freq_indices: Option<&[usize]>,
    ) -> Result<FarFieldTicket, GpuError> {
        gpu_common::profile_scope!("Simulation::eval_ntff_theta_cut");
        let n = n_phi.max(2);
        let theta = vec![theta_rad; n];
        let phi: Vec<f64> = (0..n)
            .map(|i| 2.0 * std::f64::consts::PI * (i as f64) / ((n - 1) as f64))
            .collect();
        self.eval_ntff_far_field(handle, &theta, &phi, freq_indices)
    }

    /// GPU-accelerated full 360° elevation plane cut at azimuth `phi_rad` (and opposite half-plane
    /// `phi_rad + pi`), returning `2 * n_half - 1` angles in clockwise polar order:
    /// `theta = 0..=pi` at `phi_rad` (indices `0..n_half`), followed by `theta = pi..=0` at
    /// `phi_rad + pi` (indices `n_half..(2 * n_half - 1)`).
    pub fn eval_ntff_full_phi_cut(
        &mut self,
        handle: &NtffProbeHandle,
        phi_rad: f64,
        n_half: usize,
        freq_indices: Option<&[usize]>,
    ) -> Result<FarFieldTicket, GpuError> {
        gpu_common::profile_scope!("Simulation::eval_ntff_full_phi_cut");
        let n = n_half.max(2);
        let total = 2 * n - 1;
        let mut theta = Vec::with_capacity(total);
        let mut phi = Vec::with_capacity(total);
        let opp_phi = (phi_rad + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI);
        for i in 0..n {
            theta.push(std::f64::consts::PI * (i as f64) / ((n - 1) as f64));
            phi.push(phi_rad);
        }
        for i in 1..n {
            let rev = n - 1 - i;
            theta.push(std::f64::consts::PI * (rev as f64) / ((n - 1) as f64));
            phi.push(opp_phi);
        }
        self.eval_ntff_far_field(handle, &theta, &phi, freq_indices)
    }

    /// GPU-accelerated full-sphere `(n_theta × n_phi)` far-field grid spanning `theta in [0, pi]`
    /// and `phi in [0, 2*pi]` in row-major `[it * n_phi + ip]` order.
    pub fn eval_ntff_sphere(
        &mut self,
        handle: &NtffProbeHandle,
        n_theta: usize,
        n_phi: usize,
        freq_indices: Option<&[usize]>,
    ) -> Result<FarFieldTicket, GpuError> {
        gpu_common::profile_scope!("Simulation::eval_ntff_sphere");
        let nt = n_theta.max(3);
        let np = n_phi.max(4);
        let mut theta = Vec::with_capacity(nt * np);
        let mut phi = Vec::with_capacity(nt * np);
        for it in 0..nt {
            let th = std::f64::consts::PI * (it as f64) / ((nt - 1) as f64);
            for ip in 0..np {
                let ph = 2.0 * std::f64::consts::PI * (ip as f64) / ((np - 1) as f64);
                theta.push(th);
                phi.push(ph);
            }
        }
        self.eval_ntff_far_field(handle, &theta, &phi, freq_indices)
    }

    /// Returns the maximum number of consecutive `sample_probes(handles)` calls that can be
    /// encoded before any probe's circular readback ring fills up (useful for non-blocking
    /// frame-loop backpressure on `wasm32`).
    pub fn max_probe_samples_before_ring_full(&self, handles: &[&ProbeHandle]) -> usize {
        self.probes.max_samples_before_ring_full(handles)
    }

    /// Stream-ordered runtime host-to-GPU write into any writable field (`Vx..Iz`) or
    /// equivalent-circuit parameter (`Rx..Lz`).
    ///
    /// Mutating `Resistance(axis)` or `Capacitance(axis)` automatically enqueues a stream-ordered
    /// re-bake of `alpha`/`beta` on `axis`; mutating `Inductance(axis)` changes `phi` of these faces
    /// for the steps after it.
    pub fn write_data(&mut self, data: &Array3<f32>, spec: WriteSpec) -> FdtdResult<()> {
        gpu_common::profile_scope!("Simulation::write_data");
        if !spec.field.is_writable() {
            return Err(FdtdError::ReadOnlyField(spec.field));
        }
        if matches!(
            spec.field,
            FieldTarget::Resistance(_) | FieldTarget::Capacitance(_) | FieldTarget::Inductance(_)
        ) && self.grid.bake_rlc.is_none()
        {
            let rlc = self.engine.encode_materialize_rlc(
                &self.stream,
                &self.grid,
                &self.pec_sheets,
                &self.lumped_elements,
                &self.cut_copper,
            )?;
            self.field_data.rlc = Some(rlc.clone());
            self.grid.bake_rlc = Some(rlc);
        }
        let target = self.grid.target_array(spec.field);
        let dst = Vector3::from_ndarray_shape(&target.shape);
        let offset = spec.offset;
        for axis in Axis3D::ALL {
            if *offset.get_axis(axis) >= *dst.get_axis(axis) {
                return Err(FdtdError::InvalidRange(format!(
                    "WriteSpec offset {offset:?} out of bounds for {:?} shape {dst:?}",
                    spec.field
                )));
            }
        }
        let box_size = spec
            .size
            .unwrap_or_else(|| Vector3::from_axes(|a| *dst.get_axis(a) - *offset.get_axis(a)));
        for axis in Axis3D::ALL {
            let b = *box_size.get_axis(axis);
            if b == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "WriteSpec size must be > 0 on every axis (got {box_size:?})"
                )));
            }
            if *offset.get_axis(axis) + b > *dst.get_axis(axis) {
                return Err(FdtdError::InvalidRange(format!(
                    "WriteSpec range ({offset:?} + {box_size:?}) exceeds {:?} shape {dst:?}",
                    spec.field
                )));
            }
        }
        let expected_shape = box_size.into_ndarray_shape();
        if data.shape() != expected_shape {
            return Err(FdtdError::ShapeMismatch {
                expected: expected_shape.to_vec(),
                actual: data.shape().to_vec(),
            });
        }

        let contiguous = data.as_standard_layout();
        let slice = contiguous
            .as_slice()
            .ok_or_else(|| FdtdError::InvalidRange("write_data array is not contiguous".to_owned()))?;
        let bytes: &[u8] = bytemuck::cast_slice(slice);

        let is_full_contiguous = offset == Vector3::new(0, 0, 0) && box_size == dst;

        if is_full_contiguous {
            self.stream.stage_write(&target.data, target.offset, bytes)?;
        } else {
            let device = self.stream.device().clone();
            let src_buf = device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some("write_data:src_staging"),
                size: (bytes.len() as u64).max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.stream.stage_write(&src_buf, 0, bytes)?;

            let mut params = GpuBufferBinding::new(
                device,
                Some("write_data:params"),
                Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
                None,
            );
            params.cpu = WriteParams {
                dst_size_x: dst.x as u32,
                dst_size_y: dst.y as u32,
                dst_size_z: dst.z as u32,
                src_offset: 0,
                offset_x: offset.x as u32,
                offset_y: offset.y as u32,
                offset_z: offset.z as u32,
                _pad0: 0,
                box_size_x: box_size.x as u32,
                box_size_y: box_size.y as u32,
                box_size_z: box_size.z as u32,
                _pad1: 0,
            };
            params.stage_write(&self.stream)?;

            let total_elems = (box_size.x * box_size.y * box_size.z) as u32;
            let bind_group =
                self.engine
                    .kernel_write_subvolume
                    .create_bind_group(&params, &src_buf, target);
            self.stream.with_encoder(|encoder| {
                let mut pass = gpu_common::profiler::begin_compute_pass(
                    encoder,
                    Some("write_data:scatter"),
                );
                self.engine
                    .kernel_write_subvolume
                    .dispatch_in_pass(&mut pass, &bind_group, total_elems);
            });
        }

        // Automatically re-bake derived Yee coefficients in stream order when RLC parameters change.
        match spec.field {
            FieldTarget::Resistance(axis) | FieldTarget::Capacitance(axis) => {
                self.engine
                    .encode_rebake_alpha_beta_axis(&self.stream, &self.grid, axis);
            }
            FieldTarget::Inductance(axis) => {
                self.grid.phi().set_inductance(&self.stream, axis, offset, data)?;
                self.engine.use_stored_phi();
                self.step_bind_groups = self.engine.create_step_bind_groups(&self.grid, &self.lumped_inductors);
            }
            _ => {}
        }

        Ok(())
    }

    /// Stream-ordered GPU-to-CPU field extraction returning a standalone [`GpuReadback<ArrayD<f32>>`]
    /// ticket (supports full 3D fields, 2D slices, and strided 3D subvolumes on any [`FieldTarget`]).
    pub fn read_data(&self, spec: ReadSpec) -> FdtdResult<GpuReadback<ArrayD<f32>>> {
        gpu_common::profile_scope!("Simulation::read_data");
        let field_shape = self.field_data.target_shape(spec.field);
        let channel = if let Some(axis) = spec.squeeze_axis {
            let (index, stride_2d) = match axis {
                Axis3D::Z => (spec.offset.z, [spec.stride.y, spec.stride.x]),
                Axis3D::Y => (spec.offset.y, [spec.stride.z, spec.stride.x]),
                Axis3D::X => (spec.offset.x, [spec.stride.z, spec.stride.y]),
            };
            StreamChannelSpec::slice("read_data", spec.field, axis, index, stride_2d, field_shape)?
        } else {
            StreamChannelSpec::subvolume(
                "read_data",
                spec.field,
                spec.offset,
                spec.size,
                spec.stride,
                field_shape,
            )?
        };
        if let Some(src) = self.field_data.try_target_slice(spec.field) {
            crate::streamer::encode_read_slice(
                &self.stream,
                &self.engine.kernel_extract_subvolume,
                src,
                &channel,
            )
        } else {
            let rlc = self.engine.encode_materialize_rlc(
                &self.stream,
                &self.grid,
                &self.pec_sheets,
                &self.lumped_elements,
                &self.cut_copper,
            )?;
            let src = rlc
                .slice_for(spec.field)
                .expect("R/C/L target must exist in materialized RlcBuffers");
            crate::streamer::encode_read_slice(
                &self.stream,
                &self.engine.kernel_extract_subvolume,
                src,
                &channel,
            )
        }
    }

    /// Stream-ordered GPU render into `target` (`&RenderTarget` or
    /// `(&wgpu::TextureView, TextureSpec)`), staying 100% on the GPU with no CPU readback.
    /// Chain `target.read_to_cpu(&sim.stream())` on a `RenderTarget` to copy pixels to CPU.
    pub fn render<'a, S: FieldRenderShader>(
        &self,
        shader: &mut S,
        target: impl Into<RenderView<'a>>,
    ) -> FdtdResult<()> {
        gpu_common::profile_scope!("Simulation::render");
        self.field_data.render(&self.stream, shader, target)
    }

    /// Zeroes all dynamic GPU fields (`voltage`, `current`, `psi_v`, `psi_i`) and lumped inductor
    /// branch currents in stream order, resets all probe histories/buffers, and resets
    /// `current_step` to 0.
    pub fn reset_fields(&mut self) {
        gpu_common::profile_scope!("Simulation::reset_fields");
        self.stream.with_encoder(|encoder| {
            self.grid.encode_clear_fields(encoder);
        });
        let _ = self.lumped_inductors.stage_reset_currents(&self.stream);
        self.probes.reset();
        self.ntff.reset(&self.stream);
        self.current_step.store(0, Ordering::Release);
    }

    /// Flushes all pending commands recorded on this simulation's [`GpuStream`].
    pub fn flush(&self) {
        gpu_common::profile_scope!("Simulation::flush");
        self.stream.flush();
    }

    /// Records a [`GpuEvent`] at the current point in this simulation's [`GpuStream`].
    pub fn record_event(&self) -> GpuEvent {
        self.stream.record_event()
    }

    /// Flushes pending commands and blocks until GPU completion (native only).
    pub fn sync(&self) -> Result<(), GpuError> {
        gpu_common::profile_scope!("Simulation::sync");
        self.stream.sync()
    }
}

/// Trait implemented by declarative probe specifications ([`ProbeSpec`], [`VectorProbeSpec`],
/// [`NtffProbeSpec`], [`MicrostripPortSpec`], or custom external specs) so all probe types
/// register uniformly via [`Simulation::add_probe`].
pub trait ProbeRegistration {
    type Handle;
    fn register(self, sim: &mut Simulation) -> FdtdResult<Self::Handle>;
}

/// Trait implemented by registered probe handles ([`ProbeHandle`], [`VectorProbeHandle`],
/// [`NtffProbeHandle`], [`PortProbe`], or custom external probes) so all probe types sample and
/// flush uniformly via [`Simulation::sample_probe`] and [`Simulation::flush_probe`].
pub trait Probe {
    type Ticket;
    fn sample(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError>;
    fn flush(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError>;
}

impl ProbeRegistration for ProbeSpec {
    type Handle = ProbeHandle;

    fn register(self, sim: &mut Simulation) -> FdtdResult<Self::Handle> {
        sim.probes.add_probe(&sim.stream, &sim.field_data, self)
    }
}

impl ProbeRegistration for VectorProbeSpec {
    type Handle = VectorProbeHandle;

    fn register(self, sim: &mut Simulation) -> FdtdResult<Self::Handle> {
        let x = self.x.register(sim)?;
        let y = self.y.register(sim)?;
        let z = self.z.register(sim)?;
        Ok(VectorProbeHandle {
            label: self.label,
            x,
            y,
            z,
        })
    }
}

impl ProbeRegistration for NtffProbeSpec {
    type Handle = NtffProbeHandle;

    fn register(self, sim: &mut Simulation) -> FdtdResult<Self::Handle> {
        sim.ntff.add_probe(&sim.field_data, self)
    }
}

impl ProbeRegistration for MicrostripPortSpec {
    type Handle = PortProbe;

    fn register(self, sim: &mut Simulation) -> FdtdResult<Self::Handle> {
        let (v_spec, i_spec) = self.build_probe_specs(sim.grid.size)?;
        let v_probe = sim.add_probe(v_spec)?;
        let i_probe = sim.add_probe(i_spec)?;
        Ok(PortProbe {
            label: self.label,
            x_index: self.x_index,
            v_probe,
            i_probe,
            spatial_average_x: self.spatial_average_x,
        })
    }
}

impl Probe for ProbeHandle {
    type Ticket = ProbeTicket<f32>;

    fn sample(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        let mut tickets = sim.sample_probes(&[self])?;
        Ok(tickets.pop().unwrap_or(ProbeTicket::Empty))
    }

    fn flush(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        let mut tickets = sim.flush_probes(&[self])?;
        Ok(tickets.pop().unwrap_or(ProbeTicket::Empty))
    }
}

impl Probe for VectorProbeHandle {
    type Ticket = ProbeTicket<Vector3<f32>>;

    fn sample(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        let time = sim.current_time();
        sim.probes
            .sample_vector_probe(&sim.stream, &sim.field_data, self, time)
    }

    fn flush(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        sim.probes.flush_vector_probe(&sim.stream, self)
    }
}

impl Probe for NtffProbeHandle {
    type Ticket = NtffTicket;

    fn sample(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        let time = sim.current_time();
        sim.ntff.sample_probe(&sim.stream, self, time)
    }

    fn flush(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        sim.ntff.flush_probe(&sim.stream, self)
    }
}

impl Probe for PortProbe {
    type Ticket = (ProbeTicket<f32>, ProbeTicket<f32>);

    fn sample(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        let mut tickets = sim.sample_probes(&[&self.v_probe, &self.i_probe])?;
        let i_ticket = tickets.pop().unwrap_or(ProbeTicket::Empty);
        let v_ticket = tickets.pop().unwrap_or(ProbeTicket::Empty);
        Ok((v_ticket, i_ticket))
    }

    fn flush(&self, sim: &mut Simulation) -> Result<Self::Ticket, GpuError> {
        let mut tickets = sim.flush_probes(&[&self.v_probe, &self.i_probe])?;
        let i_ticket = tickets.pop().unwrap_or(ProbeTicket::Empty);
        let v_ticket = tickets.pop().unwrap_or(ProbeTicket::Empty);
        Ok((v_ticket, i_ticket))
    }
}
