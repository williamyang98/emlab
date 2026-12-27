// @bindings(wgpu) kernel_bake_rlc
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
    pub grid_bind_group_layout: wgpu::BindGroupLayout,
    pub rc_bind_group_layout: wgpu::BindGroupLayout,
    pub rc_pipeline_layout: wgpu::PipelineLayout,
    pub rc_pipelines: Vector3<wgpu::ComputePipeline>,
    pub l_bind_group_layout: wgpu::BindGroupLayout,
    pub l_pipeline_layout: wgpu::PipelineLayout,
    pub l_pipelines: Vector3<wgpu::ComputePipeline>,
}

impl KernelBakeRlc {
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>) -> Self {
        let label = "kernel_bake_rlc";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_bake_rlc.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });

        // @group(0): Shared grid parameters and cell spacings (3 storage buffers + 1 uniform)
        let grid_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:grid:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),       // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true), // dx
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true), // dy
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true), // dz
            ],
        });

        // @group(1) for RC: 4 storage buffers (7 total with @group(0) <= WebGPU baseline limit of 8)
        let rc_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:rc:bind_group_layout")),
            entries: &[
                layout_storage(0, wgpu::ShaderStages::COMPUTE, true),  // epsilon_r
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // sigma_k
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false), // R_out
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // C_out
            ],
        });
        let rc_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:rc:pipeline_layout")),
            bind_group_layouts: &[Some(&grid_bind_group_layout), Some(&rc_bind_group_layout)],
            immediate_size: 0,
        });

        // @group(1) for L: 2 storage buffers (5 total with @group(0) <= WebGPU baseline limit of 8)
        let l_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:l:bind_group_layout")),
            entries: &[
                layout_storage(0, wgpu::ShaderStages::COMPUTE, true),  // mu_r
                layout_storage(1, wgpu::ShaderStages::COMPUTE, false), // L_out
            ],
        });
        let l_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:l:pipeline_layout")),
            bind_group_layouts: &[Some(&grid_bind_group_layout), Some(&l_bind_group_layout)],
            immediate_size: 0,
        });

        let create_pipeline = |layout: &wgpu::PipelineLayout, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{label}:{entry_point}:compute_pipeline")),
                layout: Some(layout),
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

        let rc_pipelines = Vector3 {
            x: create_pipeline(&rc_pipeline_layout, "bake_rc_x"),
            y: create_pipeline(&rc_pipeline_layout, "bake_rc_y"),
            z: create_pipeline(&rc_pipeline_layout, "bake_rc_z"),
        };
        let l_pipelines = Vector3 {
            x: create_pipeline(&l_pipeline_layout, "bake_l_x"),
            y: create_pipeline(&l_pipeline_layout, "bake_l_y"),
            z: create_pipeline(&l_pipeline_layout, "bake_l_z"),
        };

        Self {
            device,
            label: label.to_owned(),
            workgroup_size,
            shader_source,
            shader_module,
            grid_bind_group_layout,
            rc_bind_group_layout,
            rc_pipeline_layout,
            rc_pipelines,
            l_bind_group_layout,
            l_pipeline_layout,
            l_pipelines,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_pass(
        &self,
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
        self.create_rc_pass(command_encoder, grid_spacing, epsilon_r, sigma_k, resistance, capacitance, params);
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(grid_spacing.x.shape, [nx]);
        assert_eq!(grid_spacing.y.shape, [ny]);
        assert_eq!(grid_spacing.z.shape, [nz]);
        assert_eq!(mu_r.shape, [nz, ny, nx]);
        assert_eq!(inductance.x.shape, [nz, ny, nx + 1]);
        assert_eq!(inductance.y.shape, [nz, ny + 1, nx]);
        assert_eq!(inductance.z.shape, [nz + 1, ny, nx]);

        let grid_bind_group = self.create_grid_bind_group(grid_spacing, params);
        for axis in Axis3D::ALL {
            let l = inductance.get_axis(axis);
            let [dim_z, dim_y, dim_x] = l.shape;
            let dispatch_size = Vector3 {
                x: (dim_x as f32 / self.workgroup_size.x as f32).ceil() as u32,
                y: (dim_y as f32 / self.workgroup_size.y as f32).ceil() as u32,
                z: (dim_z as f32 / self.workgroup_size.z as f32).ceil() as u32,
            };
            let l_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{}:l:{axis:?}:bind_group", self.label)),
                layout: &self.l_bind_group_layout,
                entries: &[
                    bind_gpu_buffer(0, &mu_r.data),
                    bind_gpu_buffer(1, &l.data),
                ],
            });
            let mut compute_pass = gpu_common::profiler::begin_compute_pass(
                command_encoder,
                Some(&format!("{}:l:{axis:?}:compute_pass", self.label)),
            );
            compute_pass.set_pipeline(self.l_pipelines.get_axis(axis));
            compute_pass.set_bind_group(0, &grid_bind_group, &[]);
            compute_pass.set_bind_group(1, &l_bind_group, &[]);
            compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
        }
    }

    /// Only the resistance and capacitance of the edges.
    #[allow(clippy::too_many_arguments)]
    pub fn create_rc_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        grid_spacing: &Vector3<&NdGpuArray<f32, 1>>,
        epsilon_r: &NdGpuArray<f32, 3>,
        sigma_k: &NdGpuArray<f32, 3>,
        resistance: &Vector3<&NdGpuArray<f32, 3>>,
        capacitance: &Vector3<&NdGpuArray<f32, 3>>,
        params: &GpuBufferBinding<Params>,
    ) {
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(epsilon_r.shape, [nz, ny, nx]);
        assert_eq!(sigma_k.shape, [nz, ny, nx]);
        assert_eq!(resistance.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(resistance.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(resistance.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(capacitance.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(capacitance.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(capacitance.z.shape, [nz, ny + 1, nx + 1]);

        let grid_bind_group = self.create_grid_bind_group(grid_spacing, params);
        for axis in Axis3D::ALL {
            let r = resistance.get_axis(axis);
            let c = capacitance.get_axis(axis);
            let [dim_z, dim_y, dim_x] = r.shape;
            let dispatch_size = Vector3 {
                x: (dim_x as f32 / self.workgroup_size.x as f32).ceil() as u32,
                y: (dim_y as f32 / self.workgroup_size.y as f32).ceil() as u32,
                z: (dim_z as f32 / self.workgroup_size.z as f32).ceil() as u32,
            };
            let rc_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{}:rc:{axis:?}:bind_group", self.label)),
                layout: &self.rc_bind_group_layout,
                entries: &[
                    bind_gpu_buffer(0, &epsilon_r.data),
                    bind_gpu_buffer(1, &sigma_k.data),
                    r.bind_entry(2),
                    c.bind_entry(3),
                ],
            });
            let mut compute_pass = gpu_common::profiler::begin_compute_pass(
                command_encoder,
                Some(&format!("{}:rc:{axis:?}:compute_pass", self.label)),
            );
            compute_pass.set_pipeline(self.rc_pipelines.get_axis(axis));
            compute_pass.set_bind_group(0, &grid_bind_group, &[]);
            compute_pass.set_bind_group(1, &rc_bind_group, &[]);
            compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
        }
    }

    fn create_grid_bind_group(
        &self,
        grid_spacing: &Vector3<&NdGpuArray<f32, 1>>,
        params: &GpuBufferBinding<Params>,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:grid:bind_group", self.label)),
            layout: &self.grid_bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &grid_spacing.x.data),
                bind_gpu_buffer(2, &grid_spacing.y.data),
                bind_gpu_buffer(3, &grid_spacing.z.data),
            ],
        })
    }
}
