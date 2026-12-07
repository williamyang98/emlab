// @bindings(wgpu) kernel_accumulate_ntff_dft
use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::NdGpuArray,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NtffFaceParams {
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub axis: u32,
    pub plane_index: u32,
    pub u_start: u32,
    pub u_len: u32,
    pub v_start: u32,
    pub v_len: u32,
    pub num_freqs: u32,
    pub accum_base_f32: u32,
    pub decay: f32,
}

const _: () = {
    assert!(std::mem::size_of::<NtffFaceParams>() == 48);
};

pub struct KernelAccumulateNtffDft {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}

impl KernelAccumulateNtffDft {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_accumulate_ntff_dft";
        let shader_source = Cow::from(include_str!(
            "../../shaders/kernel_accumulate_ntff_dft.wgsl"
        ));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // vt1
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // vt2
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // it1
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true),  // it2
                layout_storage(5, wgpu::ShaderStages::COMPUTE, true),  // trig
                layout_storage(6, wgpu::ShaderStages::COMPUTE, false), // accum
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
            compilation_options: Default::default(),
        });

        Self {
            device,
            label: label.to_owned(),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            compute_pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_bind_group(
        &self,
        params_buffer: &wgpu::Buffer,
        vt1: &NdGpuArray<f32, 3>,
        vt2: &NdGpuArray<f32, 3>,
        it1: &NdGpuArray<f32, 3>,
        it2: &NdGpuArray<f32, 3>,
        trig_buffer: &wgpu::Buffer,
        accum_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, params_buffer),
                bind_gpu_buffer(1, &vt1.data),
                bind_gpu_buffer(2, &vt2.data),
                bind_gpu_buffer(3, &it1.data),
                bind_gpu_buffer(4, &it2.data),
                bind_gpu_buffer(5, trig_buffer),
                bind_gpu_buffer(6, accum_buffer),
            ],
        })
    }

    pub fn dispatch<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        bind_group: &'a wgpu::BindGroup,
        u_len: u32,
        v_len: u32,
    ) {
        let wg_x = u_len.div_ceil(8);
        let wg_y = v_len.div_ceil(8);
        pass.set_pipeline(&self.compute_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}
