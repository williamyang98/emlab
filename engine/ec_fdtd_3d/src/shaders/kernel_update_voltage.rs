// @bindings(wgpu) kernel_update_voltage
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use crate::{
    cpml::{CpmlCoefficients, CpmlPsi},
    dielectric_loss::DielectricLoss,
};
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
    pub pec_boundary: u32,
    pub v_off_y: u32,
    pub v_off_z: u32,
    pub i_off_y: u32,
    pub i_off_z: u32,
    pub psi_off_y: u32,
    pub psi_off_z: u32,
    pub cpml_off_y: u32,
    pub cpml_off_z: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 48);
};

pub struct KernelUpdateVoltage {
    pub device: wgpu::Device,
    pub label: String,
    /// Compute pass label, built once so encoding a step allocates nothing.
    pass_label: String,
    pub workgroup_size: Vector3<usize>,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub pipeline: wgpu::ComputePipeline,
}

impl KernelUpdateVoltage {
    /// `with_loss` is for a grid with a [`DielectricLoss`], and slower.
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>, with_loss: bool) -> Self {
        let label = "kernel_update_voltage";
        let update_edge = if with_loss {
            include_str!("../../shaders/update_edge_with_loss.wgsl")
        } else {
            include_str!("../../shaders/update_edge_without_loss.wgsl")
        };
        let shader_source: Cow<'static, str> =
            Cow::from(format!("{}\n{update_edge}", include_str!("../../shaders/kernel_update_voltage.wgsl")));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let mut entries = vec![
            layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
            layout_storage(1, wgpu::ShaderStages::COMPUTE, false), // V (Vx || Vy || Vz)
            layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // I (Ix || Iy || Iz)
            layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // alpha_beta (vec2<f32>)
            layout_storage(4, wgpu::ShaderStages::COMPUTE, false), // psi_v (x || y || z)
            layout_storage(5, wgpu::ShaderStages::COMPUTE, true),  // cpml_e (x || y || z)
        ];
        if with_loss {
            // 7 storage buffers in total (<= WebGPU baseline limit of 8)
            entries.extend([
                layout_storage(6, wgpu::ShaderStages::COMPUTE, true),  // loss_capacitance (x || y || z)
                layout_storage(7, wgpu::ShaderStages::COMPUTE, false), // delayed_voltage (x || y || z)
                layout_uniform(8, wgpu::ShaderStages::COMPUTE),        // loss_terms
            ]);
        }
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{label}:update_v:compute_pipeline")),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("update_v"),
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
            pass_label: format!("{label}:compute_pass"),
            workgroup_size,
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_bind_group(
        &self,
        voltage: &Vector3<&NdGpuArray<f32, 3>>,
        current: &Vector3<&NdGpuArray<f32, 3>>,
        alpha_beta: &Vector3<&NdGpuArray<[f32; 2], 3>>,
        psi_v: &Vector3<&NdGpuArray<CpmlPsi, 3>>,
        cpml_e: &Vector3<&NdGpuArray<CpmlCoefficients, 1>>,
        loss: Option<&DielectricLoss>,
        params: &GpuBufferBinding<Params>,
    ) -> wgpu::BindGroup {
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(voltage.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(voltage.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(voltage.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(current.x.shape, [nz, ny, nx + 1]);
        assert_eq!(current.y.shape, [nz, ny + 1, nx]);
        assert_eq!(current.z.shape, [nz + 1, ny, nx]);
        assert_eq!(alpha_beta.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(alpha_beta.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(alpha_beta.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(psi_v.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(psi_v.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(psi_v.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(cpml_e.x.shape, [nx + 1]);
        assert_eq!(cpml_e.y.shape, [ny + 1]);
        assert_eq!(cpml_e.z.shape, [nz + 1]);
        debug_assert_eq!(voltage.x.elem_offset(), 0);
        debug_assert_eq!(alpha_beta.x.elem_offset(), 0);
        debug_assert_eq!(alpha_beta.y.elem_offset(), psi_v.y.elem_offset());
        debug_assert_eq!(alpha_beta.z.elem_offset(), psi_v.z.elem_offset());

        let mut entries = vec![
            bind_gpu_buffer(0, &params.gpu.data),
            bind_gpu_buffer(1, &voltage.x.data),
            bind_gpu_buffer(2, &current.x.data),
            bind_gpu_buffer(3, &alpha_beta.x.data),
            bind_gpu_buffer(4, &psi_v.x.data),
            bind_gpu_buffer(5, &cpml_e.x.data),
        ];
        if let Some(loss) = loss {
            debug_assert_eq!(loss.capacitance.y.elem_offset(), voltage.y.elem_offset());
            debug_assert_eq!(loss.capacitance.z.elem_offset(), voltage.z.elem_offset());
            debug_assert_eq!(loss.delayed_voltage.y.elem_offset(), psi_v.y.elem_offset());
            debug_assert_eq!(loss.delayed_voltage.z.elem_offset(), psi_v.z.elem_offset());
            entries.extend([
                bind_gpu_buffer(6, &loss.capacitance.x.data),
                bind_gpu_buffer(7, &loss.delayed_voltage.x.data),
                bind_gpu_buffer(8, &loss.terms.gpu.data),
            ]);
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &entries,
        })
    }

    pub fn create_pass_with_bind_group(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        size: Vector3<usize>,
        bind_group: &wgpu::BindGroup,
    ) {
        let dispatch_x = (size.x + 1).div_ceil(self.workgroup_size.x) as u32;
        let dispatch_y = (size.y + 1).div_ceil(self.workgroup_size.y) as u32;
        let dispatch_z = (size.z + 1).div_ceil(self.workgroup_size.z) as u32;
        let mut compute_pass =
            gpu_common::profiler::begin_compute_pass(command_encoder, Some(&self.pass_label));
        compute_pass.set_pipeline(&self.pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(dispatch_x, dispatch_y, dispatch_z);
    }
}
