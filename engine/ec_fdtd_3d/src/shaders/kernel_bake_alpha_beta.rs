// @bindings(wgpu) kernel_bake_alpha_beta
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::{Axis3D, HasAxis3D},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Params {
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub dt: f32,
    pub max_resistance: f32,
    pub _pad_0: u32,
    pub _pad_1: u32,
    pub _pad_2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 32);
};

pub struct KernelBakeAlphaBeta {
    pub device: wgpu::Device,
    pub label: String,
    pub workgroup_size: Vector3<usize>,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub pipelines: Vector3<wgpu::ComputePipeline>,
}

impl KernelBakeAlphaBeta {
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>) -> Self {
        let label = "kernel_bake_alpha_beta";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_bake_alpha_beta.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        // 4 storage buffers total (<= WebGPU baseline limit of 8)
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // R_in
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // C_in
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // alpha_out
                layout_storage(4, wgpu::ShaderStages::COMPUTE, false), // beta_out
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let create_pipeline = |entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{label}:{entry_point}:compute_pipeline")),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some(entry_point),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        ("workgroup_size_x", workgroup_size.x as f64),
                        ("workgroup_size_y", workgroup_size.y as f64),
                        ("workgroup_size_z", workgroup_size.z as f64),
                    ],
                    zero_initialize_workgroup_memory: false,
                },
            })
        };
        let pipelines = Vector3 {
            x: create_pipeline("bake_x"),
            y: create_pipeline("bake_y"),
            z: create_pipeline("bake_z"),
        };

        Self {
            device,
            label: label.to_owned(),
            workgroup_size,
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            pipelines,
        }
    }

    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        resistance: &Vector3<&NdGpuArray<f32, 3>>,
        capacitance: &Vector3<&NdGpuArray<f32, 3>>,
        alpha: &Vector3<&NdGpuArray<f32, 3>>,
        beta: &Vector3<&NdGpuArray<f32, 3>>,
        params: &GpuBufferBinding<Params>,
    ) {
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(resistance.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(resistance.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(resistance.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(capacitance.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(capacitance.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(capacitance.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(alpha.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(alpha.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(alpha.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(beta.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(beta.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(beta.z.shape, [nz, ny + 1, nx + 1]);

        for axis in Axis3D::ALL {
            let r = resistance.get_axis(axis);
            let c = capacitance.get_axis(axis);
            let a = alpha.get_axis(axis);
            let b = beta.get_axis(axis);
            let [dim_z, dim_y, dim_x] = r.shape;
            let dispatch_size = Vector3 {
                x: (dim_x as f32 / self.workgroup_size.x as f32).ceil() as u32,
                y: (dim_y as f32 / self.workgroup_size.y as f32).ceil() as u32,
                z: (dim_z as f32 / self.workgroup_size.z as f32).ceil() as u32,
            };
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{}:{axis:?}:bind_group", self.label)),
                layout: &self.bind_group_layout,
                entries: &[
                    bind_gpu_buffer(0, &params.gpu.data),
                    bind_gpu_buffer(1, &r.data),
                    bind_gpu_buffer(2, &c.data),
                    bind_gpu_buffer(3, &a.data),
                    bind_gpu_buffer(4, &b.data),
                ],
            });
            let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("{}:{axis:?}:compute_pass", self.label)),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(self.pipelines.get_axis(axis));
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
        }
    }
}
