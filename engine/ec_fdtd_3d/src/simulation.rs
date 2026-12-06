use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use cgmath::Vector3;
use gpu_common::{
    GpuContext, GpuError, GpuEvent, GpuReadback, GpuStream,
    ndgpuarray::GpuBufferBinding,
    primitives::AsNdArrayShape,
};
use ndarray::{Array3, ArrayD};

use crate::{
    cpml::PmlConfig,
    field_component::FieldTarget,
    grid::{FieldData, Grid},
    lumped::{LumpedElement, LumpedInductorGpuState, PecSheet},
    probes::{
        MicrostripPortSpec, PortProbe, ProbeBank, ProbeHandle, ProbeSpec, ProbeTicket,
        VectorProbeHandle, VectorProbeSpec,
    },
    render::{FieldRenderShader, ReadSpec, RgbaImage, TextureSpec, WriteSpec},
    runner::{Engine, GpuCurrentSource, SourceHandle, SourceSpec, StepBindGroups},
    shaders::kernel_write_subvolume::WriteParams,
    streamer::{StreamChannelSpec, encode_read_channel},
};

/// Stream-ordered 3D EC-FDTD runtime simulation created by [`crate::runner::Setup::bake_simulation`].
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
    pec_sheets: Vec<PecSheet>,
    lumped_elements: Vec<LumpedElement>,
    current_step: Arc<AtomicUsize>,
}

impl Simulation {
    pub(crate) fn from_baked(
        stream: GpuStream,
        engine: Engine,
        grid: Grid,
        lumped_inductors: LumpedInductorGpuState,
        step_bind_groups: StepBindGroups,
        pec_sheets: Vec<PecSheet>,
        lumped_elements: Vec<LumpedElement>,
    ) -> Self {
        let current_step = Arc::new(AtomicUsize::new(0));
        let field_data = FieldData::from_grid(&grid, Arc::clone(&current_step));
        let probes = ProbeBank::new(stream.device().clone());
        Self {
            stream,
            field_data,
            engine,
            grid,
            lumped_inductors,
            step_bind_groups,
            sources: Vec::new(),
            probes,
            pec_sheets,
            lumped_elements,
            current_step,
        }
    }

    pub fn context(&self) -> &GpuContext {
        self.stream.context()
    }

    /// Cheap, cloneable handle to the underlying persistent [`GpuStream`].
    pub fn stream(&self) -> GpuStream {
        self.stream.clone()
    }

    /// Cheap, cloneable, `'static` zero-copy handle to all baked GPU buffers, grid metadata, and
    /// live step counter. Pass to `OffscreenRenderer`, `FieldStreamer`, `Window`, or custom shaders.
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

    pub fn probes(&self) -> Vec<ProbeHandle> {
        self.probes.handles()
    }

    /// Dynamically attaches a current source to this baked simulation.
    pub fn add_source(&mut self, spec: SourceSpec) -> Result<SourceHandle, String> {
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

    /// Dynamically attaches a scalar GPU probe (`f32`) at any time during simulation execution.
    pub fn add_probe(&mut self, spec: ProbeSpec) -> Result<ProbeHandle, String> {
        self.probes.add_probe(&self.stream, &self.field_data, spec)
    }

    /// Dynamically attaches a 3-axis vector GPU probe (`Vector3<f32>`) composed of three scalar
    /// axis probes.
    pub fn add_vector_probe(&mut self, spec: VectorProbeSpec) -> Result<VectorProbeHandle, String> {
        let x = self.add_probe(spec.x)?;
        let y = self.add_probe(spec.y)?;
        let z = self.add_probe(spec.z)?;
        Ok(VectorProbeHandle {
            label: spec.label,
            x,
            y,
            z,
        })
    }

    /// Dynamically attaches a spatially co-located `(V, I)` planar transmission-line port plane.
    pub fn add_microstrip_port(&mut self, spec: &MicrostripPortSpec) -> Result<PortProbe, String> {
        let (v_spec, i_spec) = spec.build_probe_specs(self.grid.size)?;
        let v_probe = self.add_probe(v_spec)?;
        let i_probe = self.add_probe(i_spec)?;
        Ok(PortProbe {
            label: spec.label.clone(),
            x_index: spec.x_index,
            v_probe,
            i_probe,
            spatial_average_x: spec.spatial_average_x,
        })
    }

    /// Stream-ordered sparse amplitude update for one or more sources.
    pub fn update_sources(&mut self, updates: &[(SourceHandle, f32)]) -> Result<(), String> {
        for &(handle, value) in updates {
            let idx = handle.0;
            let Some(source) = self.sources.get_mut(idx) else {
                return Err(format!(
                    "SourceHandle({idx}) out of bounds (num_sources={})",
                    self.sources.len()
                ));
            };
            source
                .stage_value(&self.stream, value)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Stream-ordered amplitude update for a single source.
    pub fn update_source(&mut self, handle: SourceHandle, value: f32) -> Result<(), String> {
        self.update_sources(&[(handle, value)])
    }

    /// Enqueues the Yee voltage (E-field + CPML `psi_v` + lumped inductors) update onto the stream.
    pub fn step_voltage(&mut self) {
        self.stream.with_encoder(|encoder| {
            self.engine
                .encode_update_voltage_cached(encoder, &self.step_bind_groups);
        });
    }

    /// Enqueues external current source injection onto the stream.
    pub fn apply_sources(&mut self) {
        self.stream.with_encoder(|encoder| {
            self.engine.encode_apply_sources(encoder, &self.sources);
        });
    }

    /// Enqueues the Yee current (H-field + CPML `psi_i` + lumped inductors) update onto the stream
    /// and advances `current_step` by 1.
    pub fn step_current(&mut self) {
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
        let time = self.current_time();
        self.probes
            .sample_probes(&self.stream, &self.field_data, handles, time)
    }

    /// Single-probe convenience avoiding `Vec` allocation for hot monitor checks.
    pub fn sample_probe(&mut self, handle: &ProbeHandle) -> Result<ProbeTicket<f32>, GpuError> {
        let mut tickets = self.sample_probes(&[handle])?;
        Ok(tickets.pop().unwrap_or(ProbeTicket::Empty))
    }

    /// Enqueues GPU sampling of a 3-axis vector probe (`Vector3<f32>`) onto the stream.
    pub fn sample_vector_probe(
        &mut self,
        handle: &VectorProbeHandle,
    ) -> Result<ProbeTicket<Vector3<f32>>, GpuError> {
        let time = self.current_time();
        self.probes
            .sample_vector_probe(&self.stream, &self.field_data, handle, time)
    }

    /// Forces partial GPU-to-CPU batch readbacks for any requested probes with buffered samples
    /// (`0 < buffered < batch_size`), returning [`ProbeTicket::Empty`] for probes with no buffered
    /// samples.
    pub fn flush_probes(
        &mut self,
        handles: &[&ProbeHandle],
    ) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        self.probes.flush_probes(&self.stream, handles)
    }

    /// Forces partial batch readbacks for all registered probes with buffered samples.
    pub fn flush_all_probes(&mut self) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        self.probes.flush_all(&self.stream)
    }

    /// Forces partial batch readback for a 3-axis vector probe.
    pub fn flush_vector_probe(
        &mut self,
        handle: &VectorProbeHandle,
    ) -> Result<ProbeTicket<Vector3<f32>>, GpuError> {
        self.probes.flush_vector_probe(&self.stream, handle)
    }

    /// Stream-ordered runtime host-to-GPU write into any writable field (`Vx..Iz`) or
    /// equivalent-circuit parameter (`Rx..Lz`).
    ///
    /// Mutating `Resistance(axis)` or `Capacitance(axis)` automatically enqueues a stream-ordered
    /// re-bake of `alpha`/`beta` on `axis`; mutating `Inductance(_)` automatically enqueues a
    /// stream-ordered re-bake of `phi`.
    pub fn write_data(&mut self, data: &Array3<f32>, spec: WriteSpec) -> Result<(), String> {
        if !spec.field.is_writable() {
            return Err(format!(
                "FieldTarget {:?} is read-only and cannot be mutated via write_data",
                spec.field
            ));
        }
        let target = self.grid.target_array(spec.field);
        let [dst_z, dst_y, dst_x] = target.shape;
        let [ox, oy, oz] = spec.offset;
        if ox >= dst_x || oy >= dst_y || oz >= dst_z {
            return Err(format!(
                "WriteSpec offset {:?} out of bounds for {:?} shape ({dst_x}, {dst_y}, {dst_z})",
                spec.offset, spec.field
            ));
        }
        let box_size = spec
            .size
            .unwrap_or([dst_x - ox, dst_y - oy, dst_z - oz]);
        let [bx, by, bz] = box_size;
        if bx == 0 || by == 0 || bz == 0 {
            return Err(format!(
                "WriteSpec size must be > 0 on every axis (got {box_size:?})"
            ));
        }
        if ox + bx > dst_x || oy + by > dst_y || oz + bz > dst_z {
            return Err(format!(
                "WriteSpec range ({ox}..{}, {oy}..{}, {oz}..{}) exceeds {:?} shape ({dst_x}, {dst_y}, {dst_z})",
                ox + bx,
                oy + by,
                oz + bz,
                spec.field
            ));
        }
        let expected_shape = [bz, by, bx];
        if data.shape() != expected_shape {
            return Err(format!(
                "write_data input shape {:?} does not match WriteSpec shape {:?} (z, y, x)",
                data.shape(),
                expected_shape
            ));
        }

        let contiguous = data.as_standard_layout();
        let slice = contiguous
            .as_slice()
            .expect("standard-layout Array3 is contiguous");
        let bytes: &[u8] = bytemuck::cast_slice(slice);

        let is_full_contiguous =
            ox == 0 && oy == 0 && oz == 0 && bx == dst_x && by == dst_y && bz == dst_z;

        if is_full_contiguous {
            self.stream
                .stage_write(&target.data, 0, bytes)
                .map_err(|e| e.to_string())?;
        } else {
            let device = self.stream.device().clone();
            let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("write_data:src_staging"),
                size: (bytes.len() as u64).max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.stream
                .stage_write(&src_buf, 0, bytes)
                .map_err(|e| e.to_string())?;

            let mut params = GpuBufferBinding::new(
                device,
                Some("write_data:params"),
                Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
                None,
            );
            params.cpu = WriteParams {
                dst_size_x: dst_x as u32,
                dst_size_y: dst_y as u32,
                dst_size_z: dst_z as u32,
                src_offset: 0,
                offset_x: ox as u32,
                offset_y: oy as u32,
                offset_z: oz as u32,
                _pad0: 0,
                box_size_x: bx as u32,
                box_size_y: by as u32,
                box_size_z: bz as u32,
                _pad1: 0,
            };
            params.stage_write(&self.stream).map_err(|e| e.to_string())?;

            let total_elems = (bx * by * bz) as u32;
            let bind_group =
                self.engine
                    .kernel_write_subvolume
                    .create_bind_group(&params, &src_buf, target);
            self.stream.with_encoder(|encoder| {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("write_data:scatter"),
                    timestamp_writes: None,
                });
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
            FieldTarget::Inductance(_) => {
                self.engine.encode_rebake_phi(&self.stream, &self.grid);
            }
            _ => {}
        }

        Ok(())
    }

    /// Stream-ordered GPU-to-CPU field extraction returning a standalone [`GpuReadback<ArrayD<f32>>`]
    /// ticket (supports full 3D fields, 2D slices, and strided 3D subvolumes on any [`FieldTarget`]).
    pub fn read_data(&self, spec: ReadSpec) -> Result<GpuReadback<ArrayD<f32>>, String> {
        let field_shape = self
            .field_data
            .target_shape(spec.field)
            .into_ndarray_shape();
        let channel = if let Some(axis) = spec.squeeze_axis {
            let (index, stride_2d) = match axis {
                gpu_common::primitives::Axis3D::Z => (spec.offset[2], [spec.stride[1], spec.stride[0]]),
                gpu_common::primitives::Axis3D::Y => (spec.offset[1], [spec.stride[2], spec.stride[0]]),
                gpu_common::primitives::Axis3D::X => (spec.offset[0], [spec.stride[2], spec.stride[1]]),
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
        encode_read_channel(
            &self.stream,
            &self.engine.kernel_extract_subvolume,
            &self.field_data,
            &channel,
        )
    }

    /// Stream-ordered offscreen GPU shader render returning a [`GpuReadback<RgbaImage>`] ticket
    /// with identical semantics to [`Self::read_data`] and [`Self::sample_probes`].
    pub fn render_to_texture<S: FieldRenderShader>(
        &self,
        shader: &mut S,
        spec: TextureSpec,
    ) -> Result<GpuReadback<RgbaImage>, String> {
        self.field_data
            .render_to_texture(&self.stream, shader, spec)
    }

    /// Zeroes all dynamic GPU fields (`voltage`, `current`, `psi_v`, `psi_i`) and lumped inductor
    /// branch currents in stream order, resets all probe histories/buffers, and resets
    /// `current_step` to 0.
    pub fn reset_fields(&mut self) {
        self.stream.with_encoder(|encoder| {
            self.grid.encode_clear_fields(encoder);
        });
        self.lumped_inductors.stage_reset_currents(&self.stream);
        self.probes.reset();
        self.current_step.store(0, Ordering::Release);
    }

    /// Flushes all pending commands recorded on this simulation's [`GpuStream`].
    pub fn flush(&self) {
        self.stream.flush();
    }

    /// Records a [`GpuEvent`] at the current point in this simulation's [`GpuStream`].
    pub fn record_event(&self) -> GpuEvent {
        self.stream.record_event()
    }

    /// Flushes pending commands and blocks until GPU completion (native only).
    pub fn sync(&self) -> Result<(), GpuError> {
        self.stream.sync()
    }
}
