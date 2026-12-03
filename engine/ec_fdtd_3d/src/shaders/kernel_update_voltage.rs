// @bindings(wgpu) kernel_update_voltage
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use crate::cpml::{CpmlCoefficients, CpmlPsi};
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
    pub pec_boundary: u32,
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
    pub pipelines: Vector3<wgpu::ComputePipeline>,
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
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, false), // V
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // I_next
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // I_prev
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true),  // alpha
                layout_storage(5, wgpu::ShaderStages::COMPUTE, true),  // beta
                layout_storage(6, wgpu::ShaderStages::COMPUTE, false), // psi_v
                layout_storage(7, wgpu::ShaderStages::COMPUTE, true),  // cpml_next
                layout_storage(8, wgpu::ShaderStages::COMPUTE, true),  // cpml_prev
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
            x: create_pipeline("update_vx"),
            y: create_pipeline("update_vy"),
            z: create_pipeline("update_vz"),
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

    #[allow(clippy::too_many_arguments)]
    pub fn create_bind_groups(
        &self,
        voltage: &Vector3<&NdGpuArray<f32, 3>>,
        current: &Vector3<&NdGpuArray<f32, 3>>,
        alpha: &Vector3<&NdGpuArray<f32, 3>>,
        beta: &Vector3<&NdGpuArray<f32, 3>>,
        psi_v: &Vector3<&NdGpuArray<CpmlPsi, 3>>,
        cpml_e: &Vector3<&NdGpuArray<CpmlCoefficients, 1>>,
        params: &GpuBufferBinding<Params>,
    ) -> Vector3<wgpu::BindGroup> {
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(voltage.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(voltage.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(voltage.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(current.x.shape, [nz, ny, nx + 1]);
        assert_eq!(current.y.shape, [nz, ny + 1, nx]);
        assert_eq!(current.z.shape, [nz + 1, ny, nx]);
        assert_eq!(alpha.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(alpha.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(alpha.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(beta.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(beta.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(beta.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(psi_v.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(psi_v.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(psi_v.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(cpml_e.x.shape, [nx + 1]);
        assert_eq!(cpml_e.y.shape, [ny + 1]);
        assert_eq!(cpml_e.z.shape, [nz + 1]);

        let make = |axis: Axis3D| {
            let (next, prev) = axis.curl_axes();
            let v = voltage.get_axis(axis);
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{}:{axis:?}:bind_group", self.label)),
                layout: &self.bind_group_layout,
                entries: &[
                    bind_gpu_buffer(0, &params.gpu.data),
                    bind_gpu_buffer(1, &v.data),
                    bind_gpu_buffer(2, &current.get_axis(prev).data),
                    bind_gpu_buffer(3, &current.get_axis(next).data),
                    bind_gpu_buffer(4, &alpha.get_axis(axis).data),
                    bind_gpu_buffer(5, &beta.get_axis(axis).data),
                    bind_gpu_buffer(6, &psi_v.get_axis(axis).data),
                    bind_gpu_buffer(7, &cpml_e.get_axis(next).data),
                    bind_gpu_buffer(8, &cpml_e.get_axis(prev).data),
                ],
            })
        };

        Vector3 {
            x: make(Axis3D::X),
            y: make(Axis3D::Y),
            z: make(Axis3D::Z),
        }
    }

    pub fn create_pass_with_bind_groups(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        size: Vector3<usize>,
        bind_groups: &Vector3<wgpu::BindGroup>,
    ) {
        let nx = size.x;
        let ny = size.y;
        let nz = size.z;

        for axis in Axis3D::ALL {
            let [dim_z, dim_y, dim_x] = match axis {
                Axis3D::X => [nz + 1, ny + 1, nx],
                Axis3D::Y => [nz + 1, ny, nx + 1],
                Axis3D::Z => [nz, ny + 1, nx + 1],
            };
            let dispatch_size = Vector3 {
                x: (dim_x as f32 / self.workgroup_size.x as f32).ceil() as u32,
                y: (dim_y as f32 / self.workgroup_size.y as f32).ceil() as u32,
                z: (dim_z as f32 / self.workgroup_size.z as f32).ceil() as u32,
            };
            let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("{}:{axis:?}:compute_pass", self.label)),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(self.pipelines.get_axis(axis));
            compute_pass.set_bind_group(0, bind_groups.get_axis(axis), &[]);
            compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        voltage: &Vector3<&NdGpuArray<f32, 3>>,
        current: &Vector3<&NdGpuArray<f32, 3>>,
        alpha: &Vector3<&NdGpuArray<f32, 3>>,
        beta: &Vector3<&NdGpuArray<f32, 3>>,
        psi_v: &Vector3<&NdGpuArray<CpmlPsi, 3>>,
        cpml_e: &Vector3<&NdGpuArray<CpmlCoefficients, 1>>,
        params: &GpuBufferBinding<Params>,
    ) {
        let bind_groups =
            self.create_bind_groups(voltage, current, alpha, beta, psi_v, cpml_e, params);
        let size = Vector3::new(
            params.cpu.size_x as usize,
            params.cpu.size_y as usize,
            params.cpu.size_z as usize,
        );
        self.create_pass_with_bind_groups(command_encoder, size, &bind_groups);
    }
}
