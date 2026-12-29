// @bindings(wgpu) kernel_update_current
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use crate::{
    cpml::{CpmlCoefficients, CpmlMemory},
    current_factors::StoredPhi,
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
    pub _pad_0: u32,
    pub i_off_y: u32,
    pub i_off_z: u32,
    pub v_off_y: u32,
    pub v_off_z: u32,
    pub cpml_off_y: u32,
    pub cpml_off_z: u32,
    pub psi_layers: [u32; 2],
    pub psi_off_x: [u32; 2],
    pub psi_off_y: [u32; 2],
    pub psi_off_z: [u32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 72);
};

pub struct KernelUpdateCurrent {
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
    pub(crate) with_stored_phi: bool,
}

impl KernelUpdateCurrent {
    /// `with_stored_phi` is for a grid where some faces have a [`StoredPhi`], and slower.
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>, with_stored_phi: bool) -> Self {
        let label = "kernel_update_current";
        let phi_of_face = if with_stored_phi {
            include_str!("../../shaders/stored_phi.wgsl")
        } else {
            include_str!("../../shaders/no_stored_phi.wgsl")
        };
        let shader_source: Cow<'static, str> =
            Cow::from(format!("{}\n{phi_of_face}", include_str!("../../shaders/kernel_update_current.wgsl")));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let mut entries = vec![
            layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
            layout_storage(1, wgpu::ShaderStages::COMPUTE, false), // I (Ix || Iy || Iz)
            layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // V (Vx || Vy || Vz)
            layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // phi_axes (x || y || z)
            layout_storage(4, wgpu::ShaderStages::COMPUTE, false), // psi_i (6 blocks, see CpmlMemory)
            layout_storage(5, wgpu::ShaderStages::COMPUTE, true),  // cpml_m (x || y || z)
        ];
        if with_stored_phi {
            // 7 storage buffers in total (<= WebGPU baseline limit of 8)
            entries.extend([
                layout_storage(6, wgpu::ShaderStages::COMPUTE, true), // phi_marks
                layout_storage(7, wgpu::ShaderStages::COMPUTE, true), // stored_phi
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
            label: Some(&format!("{label}:update_i:compute_pipeline")),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("update_i"),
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
            with_stored_phi,
        }
    }

    /// `stored_phi` is there if the kernel is one with it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_bind_group(
        &self,
        current: &Vector3<&NdGpuArray<f32, 3>>,
        voltage: &Vector3<&NdGpuArray<f32, 3>>,
        phi_axes: &wgpu::Buffer,
        stored_phi: Option<&StoredPhi>,
        psi_i: &CpmlMemory,
        cpml_m: &Vector3<&NdGpuArray<CpmlCoefficients, 1>>,
        params: &GpuBufferBinding<Params>,
    ) -> wgpu::BindGroup {
        let nx = params.cpu.size_x as usize;
        let ny = params.cpu.size_y as usize;
        let nz = params.cpu.size_z as usize;
        assert_eq!(current.x.shape, [nz, ny, nx + 1]);
        assert_eq!(current.y.shape, [nz, ny + 1, nx]);
        assert_eq!(current.z.shape, [nz + 1, ny, nx]);
        assert_eq!(voltage.x.shape, [nz + 1, ny + 1, nx]);
        assert_eq!(voltage.y.shape, [nz + 1, ny, nx + 1]);
        assert_eq!(voltage.z.shape, [nz, ny + 1, nx + 1]);
        assert_eq!(cpml_m.x.shape, [nx]);
        assert_eq!(cpml_m.y.shape, [ny]);
        assert_eq!(cpml_m.z.shape, [nz]);
        debug_assert_eq!(current.x.elem_offset(), 0);
        assert_eq!(stored_phi.is_some(), self.with_stored_phi);

        let mut entries = vec![
            bind_gpu_buffer(0, &params.gpu.data),
            bind_gpu_buffer(1, &current.x.data),
            bind_gpu_buffer(2, &voltage.x.data),
            bind_gpu_buffer(3, phi_axes),
            bind_gpu_buffer(4, psi_i.buffer()),
            bind_gpu_buffer(5, &cpml_m.x.data),
        ];
        if let Some(stored) = stored_phi {
            entries.extend([bind_gpu_buffer(6, &stored.marks), bind_gpu_buffer(7, &stored.values)]);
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
