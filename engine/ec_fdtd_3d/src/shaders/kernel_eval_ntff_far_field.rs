// @bindings(wgpu) kernel_eval_ntff_far_field
use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use gpu_common::bindings::{bind_gpu_buffer, layout_storage, layout_uniform};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NtffEvalParams {
    pub total_cells: u32,
    pub num_angles: u32,
    pub num_eval_freqs: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NtffCellGeom {
    pub rel_pos: [f32; 3],
    pub area_m2: f32,
    pub inv_du: f32,
    pub inv_dv: f32,
    pub inv_dual_du: f32,
    pub inv_dual_dv: f32,
    pub t1_axis: u32,
    pub t2_axis: u32,
    pub face_sign: f32,
    pub face_accum_base: u32,
    pub face_cells: u32,
    pub local_cell: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NtffFreqDesc {
    pub orig_freq_idx: u32,
    pub k0: f32,
    pub dt_eff: f32,
    pub h_cos: f32,
    pub h_sin: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NtffAngleDesc {
    pub r_hat: [f32; 3],
    pub _pad0: f32,
    pub th_hat: [f32; 3],
    pub _pad1: f32,
    pub ph_hat: [f32; 3],
    pub _pad2: f32,
}

const _: () = {
    assert!(std::mem::size_of::<NtffEvalParams>() == 16);
    assert!(std::mem::size_of::<NtffCellGeom>() == 64);
    assert!(std::mem::size_of::<NtffFreqDesc>() == 32);
    assert!(std::mem::size_of::<NtffAngleDesc>() == 48);
};

pub struct KernelEvalNtffFarField {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub p_rad_pipeline: wgpu::ComputePipeline,
    pub far_field_pipeline: wgpu::ComputePipeline,
}

impl KernelEvalNtffFarField {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_eval_ntff_far_field";
        let shader_source = Cow::from(include_str!(
            "../../shaders/kernel_eval_ntff_far_field.wgsl"
        ));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // accum
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // cells
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // eval_freqs
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true),  // angles
                layout_storage(5, wgpu::ShaderStages::COMPUTE, false), // p_rad_out
                layout_storage(6, wgpu::ShaderStages::COMPUTE, false), // ff_out
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        // Every thread writes its entry before any is read. Clearing them first takes DirectX 12's compiler 10 s
        // (@pitfall(PIT-015)).
        let compilation_options = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let p_rad_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{label}:eval_p_rad")),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("eval_p_rad"),
            cache: None,
            compilation_options: compilation_options.clone(),
        });
        let far_field_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{label}:eval_far_field")),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("eval_far_field"),
            cache: None,
            compilation_options,
        });

        Self {
            device,
            label: label.to_owned(),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            p_rad_pipeline,
            far_field_pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_bind_group(
        &self,
        params_buffer: &wgpu::Buffer,
        accum_buffer: &wgpu::Buffer,
        cells_buffer: &wgpu::Buffer,
        eval_freqs_buffer: &wgpu::Buffer,
        angles_buffer: &wgpu::Buffer,
        p_rad_out_buffer: &wgpu::Buffer,
        ff_out_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, params_buffer),
                bind_gpu_buffer(1, accum_buffer),
                bind_gpu_buffer(2, cells_buffer),
                bind_gpu_buffer(3, eval_freqs_buffer),
                bind_gpu_buffer(4, angles_buffer),
                bind_gpu_buffer(5, p_rad_out_buffer),
                bind_gpu_buffer(6, ff_out_buffer),
            ],
        })
    }

    pub fn dispatch_all<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        bind_group: &'a wgpu::BindGroup,
        num_angles: u32,
        num_eval_freqs: u32,
    ) {
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_pipeline(&self.p_rad_pipeline);
        pass.dispatch_workgroups(1, num_eval_freqs, 1);
        pass.set_pipeline(&self.far_field_pipeline);
        pass.dispatch_workgroups(num_angles, num_eval_freqs, 1);
    }
}
