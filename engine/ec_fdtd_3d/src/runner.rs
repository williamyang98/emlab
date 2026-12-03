use cgmath::Vector3;
use gpu_common::{
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref}, primitives::{Axis3D, HasAxis3D},
};
use crate::grid::Grid;
use crate::shaders::{
    kernel_apply_current_source::{KernelApplyCurrentSource, Params as ParamsCurrentSource},
    kernel_bake_alpha_beta::{KernelBakeAlphaBeta, Params as ParamsBakeAlphaBeta},
    kernel_bake_phi::{KernelBakePhi, Params as ParamsBakePhi},
    kernel_bake_rlc::{KernelBakeRlc, Params as ParamsBakeRlc},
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

    pub fn write(&mut self, queue: &wgpu::Queue, data_size: Vector3<usize>) {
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
        self.binding.write(queue);
    }
}


#[derive(Clone)]
pub struct Setup {
    pub size: Vector3<usize>,
    pub grid: Grid,
    pub sources: Vec<GpuCurrentSource>,
}

impl Setup {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        Self {
            size,
            grid: Grid::new(device.clone(), size),
            sources: Vec::default(),
        } 
    }
}

pub struct Engine {
    pub device: wgpu::Device,
    pub kernel_apply_current_source: KernelApplyCurrentSource,
    pub kernel_bake_alpha_beta: KernelBakeAlphaBeta,
    pub kernel_bake_phi: KernelBakePhi,
    pub kernel_bake_rlc: KernelBakeRlc,
    pub kernel_update_current: KernelUpdateCurrent,
    pub kernel_update_voltage: KernelUpdateVoltage,
    pub params_bake_alpha_beta: GpuBufferBinding<ParamsBakeAlphaBeta>,
    pub params_bake_phi: GpuBufferBinding<ParamsBakePhi>,
    pub params_bake_rlc: GpuBufferBinding<ParamsBakeRlc>,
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
            kernel_bake_alpha_beta: KernelBakeAlphaBeta::new(device.clone(), workgroup_size),
            kernel_bake_phi: KernelBakePhi::new(device.clone(), workgroup_size),
            kernel_bake_rlc: KernelBakeRlc::new(device.clone(), workgroup_size),
            kernel_update_current: KernelUpdateCurrent::new(device.clone(), workgroup_size),
            kernel_update_voltage: KernelUpdateVoltage::new(device.clone(), workgroup_size),
            params_bake_alpha_beta: GpuBufferBinding::new(device.clone(), Some("params_bake_alpha_beta:uniform"), uniform_usage, None),
            params_bake_phi: GpuBufferBinding::new(device.clone(), Some("params_bake_alpha_beta:uniform"), uniform_usage, None),
            params_bake_rlc: GpuBufferBinding::new(device.clone(), Some("params_bake_alpha_beta:uniform"), uniform_usage, None),
            params_update_voltage: GpuBufferBinding::new(device.clone(), Some("params_update_voltage:uniform"), uniform_usage, None),
            params_update_current: GpuBufferBinding::new(device.clone(), Some("params_update_current:uniform"), uniform_usage, None),
        }
    }

    pub fn bake_materials_to_gpu(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        // Convert raw material parameters into reused parameters to save computation cost
        let mut command_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bake_materials:command_encoder"),
        });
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
            &mut command_encoder,
            &setup.grid.grid_spacing.as_vec_ref(),
            &setup.grid.epsilon_r.gpu,
            &setup.grid.sigma_k.gpu,
            &setup.grid.mu_r.gpu,
            &setup.grid.bake_resistance.as_vec_ref(),
            &setup.grid.bake_capacitance.as_vec_ref(),
            &setup.grid.bake_inductance.as_vec_ref(),
            &self.params_bake_rlc,
        );
        // resistance, capacitance -> alpha, beta
        self.params_bake_alpha_beta.cpu.size_x = setup.size.x as u32;
        self.params_bake_alpha_beta.cpu.size_y = setup.size.y as u32;
        self.params_bake_alpha_beta.cpu.size_z = setup.size.z as u32;
        self.params_bake_alpha_beta.cpu.dt = setup.grid.dt;
        self.params_bake_alpha_beta.cpu.max_resistance = MAX_RESISTANCE;
        self.params_bake_alpha_beta.write(queue);
        self.kernel_bake_alpha_beta.create_pass(
            &mut command_encoder,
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
            &mut command_encoder,
            &setup.grid.bake_inductance.as_vec_ref(),
            &setup.grid.bake_phi.as_vec_ref(),
            &self.params_bake_phi,
        );
        queue.submit([command_encoder.finish()]);
    }

    pub async fn copy_bake_materials_to_cpu(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        // copy baked gpu buffers to cpu
        let readback_buffer = &setup.grid.readback_buffer;
        setup.grid.bake_resistance.x.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_resistance.y.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_resistance.z.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_capacitance.x.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_capacitance.y.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_capacitance.z.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_inductance.x.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_inductance.y.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_inductance.z.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_alpha.x.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_alpha.y.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_alpha.z.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_beta.x.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_beta.y.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_beta.z.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_phi.x.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_phi.y.mapped_read(queue, readback_buffer).await;
        setup.grid.bake_phi.z.mapped_read(queue, readback_buffer).await;
    }

    pub async fn copy_voltage_current_to_cpu(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        let readback_buffer = &setup.grid.readback_buffer;
        setup.grid.voltage.x.mapped_read(queue, readback_buffer).await;
        setup.grid.voltage.y.mapped_read(queue, readback_buffer).await;
        setup.grid.voltage.z.mapped_read(queue, readback_buffer).await;
        setup.grid.current.x.mapped_read(queue, readback_buffer).await;
        setup.grid.current.y.mapped_read(queue, readback_buffer).await;
        setup.grid.current.z.mapped_read(queue, readback_buffer).await;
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
    }

    pub fn step_fdtd(&mut self, queue: &wgpu::Queue, setup: &mut Setup) {
        self.params_update_voltage.cpu.size_x = setup.size.x as u32;
        self.params_update_voltage.cpu.size_y = setup.size.y as u32;
        self.params_update_voltage.cpu.size_z = setup.size.z as u32;
        self.params_update_voltage.cpu.pec_boundary = u32::from(setup.grid.pml.is_enabled());
        self.params_update_voltage.write(queue);
        self.params_update_current.cpu.size_x = setup.size.x as u32;
        self.params_update_current.cpu.size_y = setup.size.y as u32;
        self.params_update_current.cpu.size_z = setup.size.z as u32;
        self.params_update_current.write(queue);

        let mut command_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("step_fdtd:comamnd_encoder"),
        });
        for source in setup.sources.iter_mut() {
            let voltage = setup.grid.voltage.get_axis(source.cpu.direction);
            let alpha = setup.grid.bake_alpha.get_axis(source.cpu.direction);
            let [nz, ny, nx] = voltage.gpu.shape;
            let data_size = Vector3 {
                x: nx,
                y: ny,
                z: nz,
            };
            source.write(queue, data_size);
            self.kernel_apply_current_source.create_pass(
                &mut command_encoder,
                &voltage.gpu,
                &alpha.gpu,
                &source.binding,
            );
        }
        self.kernel_update_voltage.create_pass(
            &mut command_encoder,
            &setup.grid.voltage.as_vec_ref(), &setup.grid.current.as_vec_ref(),
            &setup.grid.bake_alpha.as_vec_ref(), &setup.grid.bake_beta.as_vec_ref(),
            &setup.grid.psi_v.as_vec_ref(), &setup.grid.cpml_e.as_vec_ref(),
            &self.params_update_voltage,
        );
        self.kernel_update_current.create_pass(
            &mut command_encoder,
            &setup.grid.current.as_vec_ref(), &setup.grid.voltage.as_vec_ref(),
            &setup.grid.bake_phi.as_vec_ref(),
            &setup.grid.psi_i.as_vec_ref(), &setup.grid.cpml_m.as_vec_ref(),
            &self.params_update_current,
        );
        queue.submit([command_encoder.finish()]);
    }
}