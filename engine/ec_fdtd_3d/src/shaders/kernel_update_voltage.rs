// @bindings(wgpu) kernel_update_voltage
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
    pub _pad_0: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 16);
};

pub struct KernelUpdateVoltage {
    pub device: wgpu::Device,
    pub label: String,
    pub workgroup_size: Vector3<usize>,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}


impl KernelUpdateVoltage {
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>) -> Self {
        let label = "kernel_update_voltage";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_update_voltage.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE), // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, false ), // Vx
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false ), // Vy
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false ), // Vz
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true ), // Ix
                layout_storage(5, wgpu::ShaderStages::COMPUTE, true ), // Iy
                layout_storage(6, wgpu::ShaderStages::COMPUTE, true ), // Iz
                layout_storage(7, wgpu::ShaderStages::COMPUTE, true ), // alpha_x
                layout_storage(8, wgpu::ShaderStages::COMPUTE, true ), // alpha_y
                layout_storage(9, wgpu::ShaderStages::COMPUTE, true ), // alpha_z
                layout_storage(10, wgpu::ShaderStages::COMPUTE, true ), // beta_x
                layout_storage(11, wgpu::ShaderStages::COMPUTE, true ), // beta_y
                layout_storage(12, wgpu::ShaderStages::COMPUTE, true ), // beta_z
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
        voltage: &Vector3<&NdGpuArray<f32, 3>>, current: &Vector3<&NdGpuArray<f32, 3>>,
        alpha: &Vector3<&NdGpuArray<f32, 3>>, beta: &Vector3<&NdGpuArray<f32, 3>>,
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
        assert_eq!(voltage.x.shape, [nz+1,ny+1,nx]);
        assert_eq!(voltage.y.shape, [nz+1,ny,nx+1]);
        assert_eq!(voltage.z.shape, [nz,ny+1,nx+1]);
        assert_eq!(current.x.shape, [nz,ny,nx+1]);
        assert_eq!(current.y.shape, [nz,ny+1,nx]);
        assert_eq!(current.z.shape, [nz+1,ny,nx]);
        assert_eq!(alpha.x.shape, [nz+1,ny+1,nx]);
        assert_eq!(alpha.y.shape, [nz+1,ny,nx+1]);
        assert_eq!(alpha.z.shape, [nz,ny+1,nx+1]);
        assert_eq!(beta.x.shape, [nz+1,ny+1,nx]);
        assert_eq!(beta.y.shape, [nz+1,ny,nx+1]);
        assert_eq!(beta.z.shape, [nz,ny+1,nx+1]);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &voltage.x.data),
                bind_gpu_buffer(2, &voltage.y.data),
                bind_gpu_buffer(3, &voltage.z.data),
                bind_gpu_buffer(4, &current.x.data),
                bind_gpu_buffer(5, &current.y.data),
                bind_gpu_buffer(6, &current.z.data),
                bind_gpu_buffer(7, &alpha.x.data),
                bind_gpu_buffer(8, &alpha.y.data),
                bind_gpu_buffer(9, &alpha.z.data),
                bind_gpu_buffer(10, &beta.x.data),
                bind_gpu_buffer(11, &beta.y.data),
                bind_gpu_buffer(12, &beta.z.data),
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
