use cgmath::Vector3;
use ndarray::Array2;
use gpu_common::{
    GpuError, GpuStream,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::{Axis3D, HasAxis3D},
};
use crate::grid::Grid;
use crate::lumped::{CompiledLumpedData, LumpedElement, LumpedInductorGpuState, PecSheet};
use crate::shaders::{
    kernel_apply_current_source::{
        I_SOURCE_BYTE_OFFSET, KernelApplyCurrentSource, Params as ParamsCurrentSource,
    },
    kernel_apply_edge_overrides::{KernelApplyEdgeOverrides, Params as ParamsEdgeOverrides},
    kernel_bake_alpha_beta::{KernelBakeAlphaBeta, Params as ParamsBakeAlphaBeta},
    kernel_bake_phi::{KernelBakePhi, Params as ParamsBakePhi},
    kernel_bake_rlc::{KernelBakeRlc, Params as ParamsBakeRlc},
    kernel_lumped_inductor::KernelLumpedInductor,
    kernel_update_current::{KernelUpdateCurrent, Params as ParamsUpdateCurrent},
    kernel_update_voltage::{KernelUpdateVoltage, Params as ParamsUpdateVoltage},
};

#[derive(Clone, Copy, Debug)]
pub struct CurrentSource {
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub direction: Axis3D,
    pub value: f32,
}

impl Default for CurrentSource {
    fn default() -> Self {
        Self {
            offset: Vector3 { x: 0, y: 0, z: 0 },
            size: Vector3 { x: 0, y: 0, z: 0 },
            direction: Axis3D::X,
            value: 0.0,
        }
    }
}

pub const MAX_INDUCTANCE: f32 = 1e10;
pub const MAX_RESISTANCE: f32 = 1e10;

#[derive(Clone)]
pub struct GpuCurrentSource {
    pub cpu: CurrentSource,
    pub binding: GpuBufferBinding<ParamsCurrentSource>,
}

impl GpuCurrentSource {
    pub fn new(device: wgpu::Device, label: Option<&str>) -> Self {
        let buffer_usages = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            cpu: CurrentSource::default(),
            binding: GpuBufferBinding::new(device.clone(), label, Some(buffer_usages), None),
        }
    }

    fn fill_params(&mut self, data_size: Vector3<usize>) {
        self.binding.cpu.data_size_x = data_size.x as u32;
        self.binding.cpu.data_size_y = data_size.y as u32;
        self.binding.cpu.data_size_z = data_size.z as u32;
        self.binding.cpu.source_size_x = self.cpu.size.x;
        self.binding.cpu.source_size_y = self.cpu.size.y;
        self.binding.cpu.source_size_z = self.cpu.size.z;
        self.binding.cpu.source_offset_x = self.cpu.offset.x;
        self.binding.cpu.source_offset_y = self.cpu.offset.y;
        self.binding.cpu.source_offset_z = self.cpu.offset.z;
        self.binding.cpu.i_source = self.cpu.value;
    }

    pub fn write(&mut self, queue: &wgpu::Queue, data_size: Vector3<usize>) {
        self.fill_params(data_size);
        self.binding.write(queue);
    }

    /// Stream-ordered full uniform upload onto `stream`.
    pub fn stage_write(
        &mut self,
        stream: &mut GpuStream,
        data_size: Vector3<usize>,
    ) -> Result<(), GpuError> {
        self.fill_params(data_size);
        self.binding.stage_write(stream)
    }

    /// Stream-ordered 4-byte amplitude update (`i_source`) onto `stream` without flushing.
    pub fn stage_value(&mut self, stream: &mut GpuStream, value: f32) -> Result<(), GpuError> {
        self.cpu.value = value;
        self.binding.cpu.i_source = value;
        stream.stage_pod(&self.binding.gpu.data, I_SOURCE_BYTE_OFFSET, &value)
    }
}

/// GPU staging table of time-varying source amplitudes with shape `[num_sources, num_steps]`.
///
/// Copying 4-byte `f32` slices directly into each `GpuCurrentSource`'s uniform buffer inside a
/// `CommandEncoder` allows packing many FDTD time steps into a single `queue.submit(...)` without
/// `queue.write_buffer` ordering hazards.
pub struct GpuWaveformTable {
    buffer: Option<wgpu::Buffer>,
    num_sources: usize,
    num_steps: usize,
}

impl GpuWaveformTable {
    pub fn new(device: &wgpu::Device, num_sources: usize, num_steps: usize) -> Self {
        let total_elems = num_sources.saturating_mul(num_steps);
        let buffer = if total_elems > 0 {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu_waveform_table"),
                size: (total_elems * std::mem::size_of::<f32>()) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        Self {
            buffer,
            num_sources,
            num_steps,
        }
    }

    pub fn from_array(device: &wgpu::Device, queue: &wgpu::Queue, waveforms: &Array2<f32>) -> Self {
        let [num_sources, num_steps] = [waveforms.nrows(), waveforms.ncols()];
        let table = Self::new(device, num_sources, num_steps);
        if let Some(buffer) = &table.buffer {
            if let Some(slice) = waveforms.as_slice() {
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(slice));
            } else {
                let contiguous: Vec<f32> = waveforms.iter().copied().collect();
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(&contiguous));
            }
        }
        table
    }

    pub fn num_sources(&self) -> usize {
        self.num_sources
    }

    pub fn num_steps(&self) -> usize {
        self.num_steps
    }

    /// Writes row-major `[num_sources, active_steps]` values (`active_steps <= num_steps`)
    /// into the GPU buffer. When `active_steps < num_steps`, each source row is written at its
    /// row stride (`src_idx * num_steps`) so `encode_copy_step_to_sources` indexing stays uniform.
    pub fn write_rows(&self, queue: &wgpu::Queue, rows: &[f32], active_steps: usize) {
        assert!(active_steps <= self.num_steps);
        assert_eq!(rows.len(), self.num_sources * active_steps);
        let Some(buffer) = &self.buffer else {
            return;
        };
        if active_steps == 0 || self.num_sources == 0 {
            return;
        }
        if active_steps == self.num_steps {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(rows));
        } else {
            for src_idx in 0..self.num_sources {
                let start = src_idx * active_steps;
                let row = &rows[start..start + active_steps];
                let byte_offset =
                    (src_idx * self.num_steps * std::mem::size_of::<f32>()) as wgpu::BufferAddress;
                queue.write_buffer(buffer, byte_offset, bytemuck::cast_slice(row));
            }
        }
    }

    /// Encodes GPU-to-GPU copies of `waveforms[src_idx, step_idx]` into each source's `i_source`
    /// uniform field inside `command_encoder`.
    pub fn encode_copy_step_to_sources(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        setup: &Setup,
        step_idx: usize,
    ) {
        assert_eq!(
            setup.sources.len(),
            self.num_sources,
            "Waveform table has {} sources but setup has {}",
            self.num_sources,
            setup.sources.len()
        );
        assert!(
            step_idx < self.num_steps,
            "Waveform step index {step_idx} out of bounds for length {}",
            self.num_steps
        );
        let Some(buffer) = &self.buffer else {
            return;
        };
        let elem_bytes = std::mem::size_of::<f32>() as u64;
        for (src_idx, source) in setup.sources.iter().enumerate() {
            let src_offset = ((src_idx * self.num_steps + step_idx) as u64) * elem_bytes;
            command_encoder.copy_buffer_to_buffer(
                buffer,
                src_offset,
                &source.binding.gpu.data,
                I_SOURCE_BYTE_OFFSET,
                elem_bytes,
            );
        }
    }
}

#[derive(Clone)]
pub struct Setup {
    pub size: Vector3<usize>,
    pub grid: Grid,
    pub sources: Vec<GpuCurrentSource>,
    pub pec_sheets: Vec<PecSheet>,
    pub lumped_elements: Vec<LumpedElement>,
    pub(crate) lumped_inductors: LumpedInductorGpuState,
}

/// Pre-built GPU bind groups for all per-step FDTD compute kernels (sources, voltage, current,
/// and any active lumped inductors).
///
/// Caching these across time steps avoids recreating ~7+ `wgpu::BindGroup` objects on every step.
/// Rebuild whenever `setup.sources` changes, `bake_materials` runs, or grid GPU buffers are
/// reallocated.
pub struct StepBindGroups {
    pub size: Vector3<usize>,
    pub sources: Vec<(Vector3<u32>, wgpu::BindGroup)>,
    pub voltage: Vector3<wgpu::BindGroup>,
    pub current: Vector3<wgpu::BindGroup>,
    pub inductors: Vec<(u32, wgpu::BindGroup)>,
}

impl Setup {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        Self {
            size,
            grid: Grid::new(device.clone(), size),
            sources: Vec::default(),
            pec_sheets: Vec::default(),
            lumped_elements: Vec::default(),
            lumped_inductors: LumpedInductorGpuState::default(),
        }
    }

    pub fn add_pec_sheet(&mut self, sheet: PecSheet) -> Result<usize, String> {
        sheet.validate(self.size)?;
        let idx = self.pec_sheets.len();
        self.pec_sheets.push(sheet);
        Ok(idx)
    }

    pub fn add_lumped_element(&mut self, element: LumpedElement) -> Result<usize, String> {
        element.validate(self.size)?;
        let idx = self.lumped_elements.len();
        self.lumped_elements.push(element);
        Ok(idx)
    }
}

pub struct Engine {
    pub device: wgpu::Device,
    pub kernel_apply_current_source: KernelApplyCurrentSource,
    pub kernel_apply_edge_overrides: KernelApplyEdgeOverrides,
    pub kernel_bake_alpha_beta: KernelBakeAlphaBeta,
    pub kernel_bake_phi: KernelBakePhi,
    pub kernel_bake_rlc: KernelBakeRlc,
    pub kernel_lumped_inductor: KernelLumpedInductor,
    pub kernel_update_current: KernelUpdateCurrent,
    pub kernel_update_voltage: KernelUpdateVoltage,
    pub params_bake_alpha_beta: GpuBufferBinding<ParamsBakeAlphaBeta>,
    pub params_bake_phi: GpuBufferBinding<ParamsBakePhi>,
    pub params_bake_rlc: GpuBufferBinding<ParamsBakeRlc>,
    pub params_edge_overrides: Vector3<GpuBufferBinding<ParamsEdgeOverrides>>,
    pub params_update_voltage: GpuBufferBinding<ParamsUpdateVoltage>,
    pub params_update_current: GpuBufferBinding<ParamsUpdateCurrent>,
}

impl Engine {
    pub fn new(device: wgpu::Device) -> Self {
        let workgroup_size = Vector3 { x: 16, y: 16, z: 1 };
        let uniform_usage = Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        Self {
            device: device.clone(),
            kernel_apply_current_source: KernelApplyCurrentSource::new(device.clone(), workgroup_size),
            kernel_apply_edge_overrides: KernelApplyEdgeOverrides::new(device.clone()),
            kernel_bake_alpha_beta: KernelBakeAlphaBeta::new(device.clone(), workgroup_size),
            kernel_bake_phi: KernelBakePhi::new(device.clone(), workgroup_size),
            kernel_bake_rlc: KernelBakeRlc::new(device.clone(), workgroup_size),
            kernel_lumped_inductor: KernelLumpedInductor::new(device.clone()),
            kernel_update_current: KernelUpdateCurrent::new(device.clone(), workgroup_size),
            kernel_update_voltage: KernelUpdateVoltage::new(device.clone(), workgroup_size),
            params_bake_alpha_beta: GpuBufferBinding::new(
                device.clone(),
                Some("params_bake_alpha_beta:uniform"),
                uniform_usage,
                None,
            ),
            params_bake_phi: GpuBufferBinding::new(
                device.clone(),
                Some("params_bake_phi:uniform"),
                uniform_usage,
                None,
            ),
            params_bake_rlc: GpuBufferBinding::new(
                device.clone(),
                Some("params_bake_rlc:uniform"),
                uniform_usage,
                None,
            ),
            params_edge_overrides: Vector3 {
                x: GpuBufferBinding::new(
                    device.clone(),
                    Some("params_edge_overrides_x:uniform"),
                    uniform_usage,
                    None,
                ),
                y: GpuBufferBinding::new(
                    device.clone(),
                    Some("params_edge_overrides_y:uniform"),
                    uniform_usage,
                    None,
                ),
                z: GpuBufferBinding::new(
                    device.clone(),
                    Some("params_edge_overrides_z:uniform"),
                    uniform_usage,
                    None,
                ),
            },
            params_update_voltage: GpuBufferBinding::new(
                device.clone(),
                Some("params_update_voltage:uniform"),
                uniform_usage,
                None,
            ),
            params_update_current: GpuBufferBinding::new(
                device.clone(),
                Some("params_update_current:uniform"),
                uniform_usage,
                None,
            ),
        }
    }

    /// Uploads raw grid materials and encodes the RLC -> (alpha, beta, phi) bake passes into
    /// `command_encoder` without submitting.
    pub fn encode_bake_materials(
        &mut self,
        queue: &wgpu::Queue,
        command_encoder: &mut wgpu::CommandEncoder,
        setup: &mut Setup,
    ) {
        // grid spacing, grid lines, and 1D CPML profiles
        setup.grid.bake_cpml();
        setup.grid.grid_lines.x.write(queue);
        setup.grid.grid_lines.y.write(queue);
        setup.grid.grid_lines.z.write(queue);
        setup.grid.grid_spacing.x.write(queue);
        setup.grid.grid_spacing.y.write(queue);
        setup.grid.grid_spacing.z.write(queue);
        setup.grid.cpml_e.x.write(queue);
        setup.grid.cpml_e.y.write(queue);
        setup.grid.cpml_e.z.write(queue);
        setup.grid.cpml_m.x.write(queue);
        setup.grid.cpml_m.y.write(queue);
        setup.grid.cpml_m.z.write(queue);
        // epsilon_r, sigma_k, mu_r -> resistance, inductance, capacitance
        setup.grid.epsilon_r.write(queue);
        setup.grid.sigma_k.write(queue);
        setup.grid.mu_r.write(queue);
        self.params_bake_rlc.cpu.size_x = setup.size.x as u32;
        self.params_bake_rlc.cpu.size_y = setup.size.y as u32;
        self.params_bake_rlc.cpu.size_z = setup.size.z as u32;
        self.params_bake_rlc.cpu.max_inductance = MAX_INDUCTANCE;
        self.params_bake_rlc.cpu.max_resistance = MAX_RESISTANCE;
        self.params_bake_rlc.write(queue);
        self.kernel_bake_rlc.create_pass(
            command_encoder,
            &setup.grid.grid_spacing.as_vec_ref(),
            &setup.grid.epsilon_r.gpu,
            &setup.grid.sigma_k.gpu,
            &setup.grid.mu_r.gpu,
            &setup.grid.bake_resistance.as_vec_ref(),
            &setup.grid.bake_capacitance.as_vec_ref(),
            &setup.grid.bake_inductance.as_vec_ref(),
            &self.params_bake_rlc,
        );
        // Apply 2D zero-thickness PEC sheets and lumped R/C/L elements onto baked RLC / inductor state.
        if !setup.pec_sheets.is_empty() || !setup.lumped_elements.is_empty() {
            let compiled = CompiledLumpedData::compile(
                setup.size,
                setup.grid.dt,
                &setup.pec_sheets,
                &setup.lumped_elements,
            )
            .expect("PEC sheets and lumped elements must be valid for grid size");

            for axis in Axis3D::ALL {
                let overrides = compiled.edge_overrides.get_axis(axis);
                if overrides.is_empty() {
                    continue;
                }
                let params = self.params_edge_overrides.get_axis_mut(axis);
                params.cpu.count = overrides.len() as u32;
                params.cpu.max_resistance = MAX_RESISTANCE;
                params.write(queue);

                let bytes: &[u8] = bytemuck::cast_slice(overrides);
                let overrides_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("edge_overrides:{axis:?}")),
                    size: bytes.len() as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&overrides_buffer, 0, bytes);

                self.kernel_apply_edge_overrides.create_pass(
                    command_encoder,
                    params,
                    &overrides_buffer,
                    &setup.grid.bake_resistance.get_axis(axis).gpu,
                    &setup.grid.bake_capacitance.get_axis(axis).gpu,
                );
            }

            setup
                .lumped_inductors
                .upload_from_compiled(&self.device, queue, compiled.inductors);
        } else {
            setup.lumped_inductors = LumpedInductorGpuState::default();
        }
        // resistance, capacitance -> alpha, beta
        self.params_bake_alpha_beta.cpu.size_x = setup.size.x as u32;
        self.params_bake_alpha_beta.cpu.size_y = setup.size.y as u32;
        self.params_bake_alpha_beta.cpu.size_z = setup.size.z as u32;
        self.params_bake_alpha_beta.cpu.dt = setup.grid.dt;
        self.params_bake_alpha_beta.cpu.max_resistance = MAX_RESISTANCE;
        self.params_bake_alpha_beta.write(queue);
        self.kernel_bake_alpha_beta.create_pass(
            command_encoder,
            &setup.grid.bake_resistance.as_vec_ref(),
            &setup.grid.bake_capacitance.as_vec_ref(),
            &setup.grid.bake_alpha.as_vec_ref(),
            &setup.grid.bake_beta.as_vec_ref(),
            &self.params_bake_alpha_beta,
        );
        // inductance -> phi
        self.params_bake_phi.cpu.size_x = setup.size.x as u32;
        self.params_bake_phi.cpu.size_y = setup.size.y as u32;
        self.params_bake_phi.cpu.size_z = setup.size.z as u32;
        self.params_bake_phi.cpu.dt = setup.grid.dt;
        self.params_bake_phi.cpu.max_inductance = MAX_INDUCTANCE;
        self.params_bake_phi.write(queue);
        self.kernel_bake_phi.create_pass(
            command_encoder,
            &setup.grid.bake_inductance.as_vec_ref(),
            &setup.grid.bake_phi.as_vec_ref(),
            &self.params_bake_phi,
        );
    }

    pub fn bake_materials_to_gpu(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        let mut command_encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bake_materials:command_encoder"),
            });
        self.encode_bake_materials(queue, &mut command_encoder, setup);
        queue.submit([command_encoder.finish()]);
    }

    pub async fn copy_bake_materials_to_cpu(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        // copy baked gpu buffers to cpu
        let readback_buffer = setup.grid.readback_buffer().clone();
        setup.grid.bake_resistance.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_resistance.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_resistance.z.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_capacitance.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_capacitance.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_capacitance.z.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_inductance.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_inductance.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_inductance.z.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_alpha.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_alpha.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_alpha.z.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_beta.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_beta.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_beta.z.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_phi.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_phi.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.bake_phi.z.mapped_read(queue, &readback_buffer).await;
    }

    pub async fn copy_voltage_current_to_cpu(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        let readback_buffer = setup.grid.readback_buffer().clone();
        setup.grid.voltage.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.voltage.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.voltage.z.mapped_read(queue, &readback_buffer).await;
        setup.grid.current.x.mapped_read(queue, &readback_buffer).await;
        setup.grid.current.y.mapped_read(queue, &readback_buffer).await;
        setup.grid.current.z.mapped_read(queue, &readback_buffer).await;
    }

    pub fn copy_voltage_current_to_gpu(&mut self, queue: &wgpu::Queue, setup: &Setup) {
        setup.grid.voltage.x.write(queue);
        setup.grid.voltage.y.write(queue);
        setup.grid.voltage.z.write(queue);
        setup.grid.current.x.write(queue);
        setup.grid.current.y.write(queue);
        setup.grid.current.z.write(queue);
        setup.grid.psi_v.x.write(queue);
        setup.grid.psi_v.y.write(queue);
        setup.grid.psi_v.z.write(queue);
        setup.grid.psi_i.x.write(queue);
        setup.grid.psi_i.y.write(queue);
        setup.grid.psi_i.z.write(queue);
        setup.lumped_inductors.reset_currents(queue);
    }

    /// Uploads uniform buffers for the voltage and current update kernels.
    pub fn prepare_field_uniforms(&mut self, queue: &wgpu::Queue, setup: &Setup) {
        self.params_update_voltage.cpu.size_x = setup.size.x as u32;
        self.params_update_voltage.cpu.size_y = setup.size.y as u32;
        self.params_update_voltage.cpu.size_z = setup.size.z as u32;
        self.params_update_voltage.cpu.pec_boundary = u32::from(setup.grid.pml.is_enabled());
        self.params_update_voltage.write(queue);
        self.params_update_current.cpu.size_x = setup.size.x as u32;
        self.params_update_current.cpu.size_y = setup.size.y as u32;
        self.params_update_current.cpu.size_z = setup.size.z as u32;
        self.params_update_current.write(queue);
    }

    /// Stream-ordered uniform upload for voltage and current update kernels.
    pub fn stage_field_uniforms(
        &mut self,
        stream: &mut GpuStream,
        setup: &Setup,
    ) -> Result<(), GpuError> {
        self.params_update_voltage.cpu.size_x = setup.size.x as u32;
        self.params_update_voltage.cpu.size_y = setup.size.y as u32;
        self.params_update_voltage.cpu.size_z = setup.size.z as u32;
        self.params_update_voltage.cpu.pec_boundary = u32::from(setup.grid.pml.is_enabled());
        self.params_update_voltage.stage_write(stream)?;
        self.params_update_current.cpu.size_x = setup.size.x as u32;
        self.params_update_current.cpu.size_y = setup.size.y as u32;
        self.params_update_current.cpu.size_z = setup.size.z as u32;
        self.params_update_current.stage_write(stream)
    }

    /// Uploads geometry metadata and current CPU amplitudes for every source in `setup.sources`.
    pub fn prepare_source_uniforms(&self, queue: &wgpu::Queue, setup: &mut Setup) {
        for source in setup.sources.iter_mut() {
            let voltage = setup.grid.voltage.get_axis(source.cpu.direction);
            let [nz, ny, nx] = voltage.gpu.shape;
            let data_size = Vector3 {
                x: nx,
                y: ny,
                z: nz,
            };
            source.write(queue, data_size);
        }
    }

    /// Stream-ordered geometry metadata and amplitude upload for every source in `setup.sources`.
    pub fn stage_source_uniforms(
        &self,
        stream: &mut GpuStream,
        setup: &mut Setup,
    ) -> Result<(), GpuError> {
        for source in setup.sources.iter_mut() {
            let voltage = setup.grid.voltage.get_axis(source.cpu.direction);
            let [nz, ny, nx] = voltage.gpu.shape;
            let data_size = Vector3 {
                x: nx,
                y: ny,
                z: nz,
            };
            source.stage_write(stream, data_size)?;
        }
        Ok(())
    }

    /// Uploads all uniforms required before calling `encode_apply_sources`,
    /// `encode_update_voltage`, `encode_update_current`, or `encode_step_fdtd`.
    pub fn prepare_step_uniforms(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        self.prepare_field_uniforms(queue, setup);
        self.prepare_source_uniforms(queue, setup);
    }

    /// Builds reusable GPU bind groups for all per-step kernels (sources, voltage, current).
    ///
    /// Call `prepare_step_uniforms` at least once beforehand so uniform buffer metadata matches
    /// the grid and source shapes.
    pub fn create_step_bind_groups(&self, setup: &Setup) -> StepBindGroups {
        let sources = setup
            .sources
            .iter()
            .map(|source| {
                let voltage = setup.grid.voltage.get_axis(source.cpu.direction);
                let alpha = setup.grid.bake_alpha.get_axis(source.cpu.direction);
                let bind_group = self.kernel_apply_current_source.create_bind_group(
                    &voltage.gpu,
                    &alpha.gpu,
                    &source.binding,
                );
                (source.cpu.size, bind_group)
            })
            .collect();
        let voltage = self.kernel_update_voltage.create_bind_groups(
            &setup.grid.voltage.as_vec_ref(),
            &setup.grid.current.as_vec_ref(),
            &setup.grid.bake_alpha.as_vec_ref(),
            &setup.grid.bake_beta.as_vec_ref(),
            &setup.grid.psi_v.as_vec_ref(),
            &setup.grid.cpml_e.as_vec_ref(),
            &self.params_update_voltage,
        );
        let current = self.kernel_update_current.create_bind_groups(
            &setup.grid.current.as_vec_ref(),
            &setup.grid.voltage.as_vec_ref(),
            &setup.grid.bake_phi.as_vec_ref(),
            &setup.grid.psi_i.as_vec_ref(),
            &setup.grid.cpml_m.as_vec_ref(),
            &self.params_update_current,
        );
        let mut inductors = Vec::new();
        for axis in Axis3D::ALL {
            if let Some(ind) = setup.lumped_inductors.get_axis(axis) {
                let bind_group = self.kernel_lumped_inductor.create_bind_group(
                    &ind.params,
                    &setup.grid.voltage.get_axis(axis).gpu,
                    &setup.grid.bake_alpha.get_axis(axis).gpu,
                    &ind.buffer,
                );
                inductors.push((ind.count, bind_group));
            }
        }
        StepBindGroups {
            size: setup.size,
            sources,
            voltage,
            current,
            inductors,
        }
    }

    /// Encodes external current source injection passes using pre-built [`StepBindGroups`].
    pub fn encode_apply_sources_cached(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        bind_groups: &StepBindGroups,
    ) {
        for (source_size, bind_group) in &bind_groups.sources {
            self.kernel_apply_current_source
                .create_pass_with_bind_group(command_encoder, *source_size, bind_group);
        }
    }

    /// Encodes the three-axis Yee voltage update passes (plus any lumped inductor voltage
    /// contributions) using pre-built [`StepBindGroups`].
    pub fn encode_update_voltage_cached(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        bind_groups: &StepBindGroups,
    ) {
        self.kernel_update_voltage.create_pass_with_bind_groups(
            command_encoder,
            bind_groups.size,
            &bind_groups.voltage,
        );
        for (count, bind_group) in &bind_groups.inductors {
            self.kernel_lumped_inductor
                .encode_apply_to_voltage(command_encoder, *count, bind_group);
        }
    }

    /// Encodes the three-axis Yee current update passes (plus any lumped inductor branch current
    /// updates) using pre-built [`StepBindGroups`].
    pub fn encode_update_current_cached(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        bind_groups: &StepBindGroups,
    ) {
        self.kernel_update_current.create_pass_with_bind_groups(
            command_encoder,
            bind_groups.size,
            &bind_groups.current,
        );
        for (count, bind_group) in &bind_groups.inductors {
            self.kernel_lumped_inductor
                .encode_update_current(command_encoder, *count, bind_group);
        }
    }

    /// Encodes one complete FDTD step (voltage -> sources -> current) using pre-built
    /// [`StepBindGroups`].
    ///
    /// Running voltage before sources evaluates `V^{n+1} = beta * V^n - alpha * cI + alpha * I_src`
    /// exactly even on edges with finite shunt resistance (`beta != 1`, e.g. 50-ohm lumped ports).
    pub fn encode_step_fdtd_cached(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        bind_groups: &StepBindGroups,
    ) {
        self.encode_update_voltage_cached(command_encoder, bind_groups);
        self.encode_apply_sources_cached(command_encoder, bind_groups);
        self.encode_update_current_cached(command_encoder, bind_groups);
    }

    /// Encodes external current source injection passes into `command_encoder` without submitting.
    ///
    /// Call `prepare_source_uniforms` (or `prepare_step_uniforms`) at least once before encoding;
    /// for multi-step batching with varying amplitudes, pair with
    /// `GpuWaveformTable::encode_copy_step_to_sources`.
    pub fn encode_apply_sources(&self, command_encoder: &mut wgpu::CommandEncoder, setup: &Setup) {
        for source in setup.sources.iter() {
            let voltage = setup.grid.voltage.get_axis(source.cpu.direction);
            let alpha = setup.grid.bake_alpha.get_axis(source.cpu.direction);
            self.kernel_apply_current_source.create_pass(
                command_encoder,
                &voltage.gpu,
                &alpha.gpu,
                &source.binding,
            );
        }
    }

    /// Encodes the three-axis Yee voltage (E-field + CPML `psi_v` + lumped inductors) update passes
    /// without submitting.
    pub fn encode_update_voltage(&self, command_encoder: &mut wgpu::CommandEncoder, setup: &Setup) {
        self.kernel_update_voltage.create_pass(
            command_encoder,
            &setup.grid.voltage.as_vec_ref(),
            &setup.grid.current.as_vec_ref(),
            &setup.grid.bake_alpha.as_vec_ref(),
            &setup.grid.bake_beta.as_vec_ref(),
            &setup.grid.psi_v.as_vec_ref(),
            &setup.grid.cpml_e.as_vec_ref(),
            &self.params_update_voltage,
        );
        for axis in Axis3D::ALL {
            if let Some(ind) = setup.lumped_inductors.get_axis(axis) {
                let bind_group = self.kernel_lumped_inductor.create_bind_group(
                    &ind.params,
                    &setup.grid.voltage.get_axis(axis).gpu,
                    &setup.grid.bake_alpha.get_axis(axis).gpu,
                    &ind.buffer,
                );
                self.kernel_lumped_inductor
                    .encode_apply_to_voltage(command_encoder, ind.count, &bind_group);
            }
        }
    }

    /// Encodes the three-axis Yee current (H-field + CPML `psi_i` + lumped inductors) update passes
    /// without submitting.
    pub fn encode_update_current(&self, command_encoder: &mut wgpu::CommandEncoder, setup: &Setup) {
        self.kernel_update_current.create_pass(
            command_encoder,
            &setup.grid.current.as_vec_ref(),
            &setup.grid.voltage.as_vec_ref(),
            &setup.grid.bake_phi.as_vec_ref(),
            &setup.grid.psi_i.as_vec_ref(),
            &setup.grid.cpml_m.as_vec_ref(),
            &self.params_update_current,
        );
        for axis in Axis3D::ALL {
            if let Some(ind) = setup.lumped_inductors.get_axis(axis) {
                let bind_group = self.kernel_lumped_inductor.create_bind_group(
                    &ind.params,
                    &setup.grid.voltage.get_axis(axis).gpu,
                    &setup.grid.bake_alpha.get_axis(axis).gpu,
                    &ind.buffer,
                );
                self.kernel_lumped_inductor
                    .encode_update_current(command_encoder, ind.count, &bind_group);
            }
        }
    }

    /// Encodes one complete FDTD step (voltage -> sources -> current) into `command_encoder`
    /// without submitting.
    pub fn encode_step_fdtd(&self, command_encoder: &mut wgpu::CommandEncoder, setup: &Setup) {
        self.encode_update_voltage(command_encoder, setup);
        self.encode_apply_sources(command_encoder, setup);
        self.encode_update_current(command_encoder, setup);
    }

    pub fn step_fdtd(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        self.prepare_step_uniforms(queue, setup);
        let mut command_encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("step_fdtd:command_encoder"),
            });
        self.encode_step_fdtd(&mut command_encoder, setup);
        queue.submit([command_encoder.finish()]);
    }
}
