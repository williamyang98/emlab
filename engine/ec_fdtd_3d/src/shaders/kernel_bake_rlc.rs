// @bindings(wgpu) kernel_bake_rlc
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Params {
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub max_resistance: f32,
    pub max_inductance: f32,
    pub _pad_0: u32,
    pub _pad_1: u32,
    pub _pad_2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 32);
};

pub struct KernelBakeRlc {
    pub device: wgpu::Device,
    pub label: String,
    pub workgroup_size: Vector3<usize>,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}


impl KernelBakeRlc {
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>) -> Self {
        let label = "kernel_bake_rlc";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_bake_rlc.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE), // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true ), // dx
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true ), // dy
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true ), // dz
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true ), // epsilon_r
                layout_storage(5, wgpu::ShaderStages::COMPUTE, true ), // sigma_k
                layout_storage(6, wgpu::ShaderStages::COMPUTE, true ), // mu_r
                layout_storage(7, wgpu::ShaderStages::COMPUTE, false ), // Rx
                layout_storage(8, wgpu::ShaderStages::COMPUTE, false ), // Ry
                layout_storage(9, wgpu::ShaderStages::COMPUTE, false ), // Rz
                layout_storage(10, wgpu::ShaderStages::COMPUTE, false ), // Cx
                layout_storage(11, wgpu::ShaderStages::COMPUTE, false ), // Cy
                layout_storage(12, wgpu::ShaderStages::COMPUTE, false ), // Cz
                layout_storage(13, wgpu::ShaderStages::COMPUTE, false ), // Lx
                layout_storage(14, wgpu::ShaderStages::COMPUTE, false ), // Ly
                layout_storage(15, wgpu::ShaderStages::COMPUTE, false ), // Lz
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{label}:compute_pipeline")),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[
                    ("workgroup_size_x", workgroup_size.x as f64),
                    ("workgroup_size_y", workgroup_size.y as f64),
                    ("workgroup_size_z", workgroup_size.z as f64),
                ],
                zero_initialize_workgroup_memory: false,
            },
        });

        Self {
            device,
            label: label.to_owned(),
            workgroup_size,
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            compute_pipeline,
        }
    }

    pub fn create_pass(&self,
        command_encoder: &mut wgpu::CommandEncoder,
        grid_spacing: &Vector3<&NdGpuArray<f32, 1>>,
        epsilon_r: &NdGpuArray<f32, 3>,
        sigma_k: &NdGpuArray<f32, 3>,
        mu_r: &NdGpuArray<f32, 3>,
        resistance: &Vector3<&NdGpuArray<f32, 3>>,
        capacitance: &Vector3<&NdGpuArray<f32, 3>>,
        inductance: &Vector3<&NdGpuArray<f32, 3>>,
        params: &GpuBufferBinding<Params>,
    ) {
        let dispatch_size: Vector3<u32> = Vector3 {
            x: ((params.cpu.size_x + 1) as f32 / self.workgroup_size.x as f32).ceil() as u32,
            y: ((params.cpu.size_y + 1) as f32 / self.workgroup_size.y as f32).ceil() as u32,
            z: ((params.cpu.size_z + 1) as f32 / self.workgroup_size.z as f32).ceil() as u32,
        };
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(grid_spacing.x.shape, [nx]);
        assert_eq!(grid_spacing.y.shape, [ny]);
        assert_eq!(grid_spacing.z.shape, [nz]);
        assert_eq!(epsilon_r.shape, [nz,ny,nx]);
        assert_eq!(sigma_k.shape, [nz,ny,nx]);
        assert_eq!(mu_r.shape, [nz,ny,nx]);
        assert_eq!(resistance.x.shape, [nz+1,ny+1,nx]);
        assert_eq!(resistance.y.shape, [nz+1,ny,nx+1]);
        assert_eq!(resistance.z.shape, [nz,ny+1,nx+1]);
        assert_eq!(capacitance.x.shape, [nz+1,ny+1,nx]);
        assert_eq!(capacitance.y.shape, [nz+1,ny,nx+1]);
        assert_eq!(capacitance.z.shape, [nz,ny+1,nx+1]);
        assert_eq!(inductance.x.shape, [nz,ny,nx+1]);
        assert_eq!(inductance.y.shape, [nz,ny+1,nx]);
        assert_eq!(inductance.z.shape, [nz+1,ny,nx]);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &grid_spacing.x.data),
                bind_gpu_buffer(2, &grid_spacing.y.data),
                bind_gpu_buffer(3, &grid_spacing.z.data),
                bind_gpu_buffer(4, &epsilon_r.data),
                bind_gpu_buffer(5, &sigma_k.data),
                bind_gpu_buffer(6, &mu_r.data),
                bind_gpu_buffer(7, &resistance.x.data),
                bind_gpu_buffer(8, &resistance.y.data),
                bind_gpu_buffer(9, &resistance.z.data),
                bind_gpu_buffer(10, &capacitance.x.data),
                bind_gpu_buffer(11, &capacitance.y.data),
                bind_gpu_buffer(12, &capacitance.z.data),
                bind_gpu_buffer(13, &inductance.x.data),
                bind_gpu_buffer(14, &inductance.y.data),
                bind_gpu_buffer(15, &inductance.z.data),
            ],
        });

        let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("{}:compute_pass", self.label)),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
    }
}
