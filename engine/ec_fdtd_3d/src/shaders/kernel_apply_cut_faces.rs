// @bindings(wgpu) kernel_apply_cut_faces
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct Params {
    pub count: u32,
    pub max_inductance: f32,
    pub _pad_0: u32,
    pub _pad_1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct FaceChange {
    pub face_idx: u32,
    /// The part of the face outside of the copper.
    pub free: f32,
    /// What copper with loss adds (H).
    pub added_inductance: f32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 16);
    assert!(std::mem::size_of::<FaceChange>() == 12);
};

const WORKGROUP_SIZE: u32 = 64;

pub struct KernelApplyCutFaces {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}

impl KernelApplyCutFaces {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_apply_cut_faces";
        let shader_source = Cow::from(include_str!(
            "../../shaders/kernel_apply_cut_faces.wgsl"
        ));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // faces
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false), // L_buf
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

    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        params: &GpuBufferBinding<Params>,
        faces_buffer: &wgpu::Buffer,
        inductance: &NdGpuArray<f32, 3>,
    ) {
        let count = params.cpu.count;
        if count == 0 {
            return;
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, faces_buffer),
                bind_gpu_buffer(2, &inductance.data),
            ],
        });
        let workgroups = count.div_ceil(WORKGROUP_SIZE);
        let mut compute_pass = gpu_common::profiler::begin_compute_pass(
            command_encoder,
            Some(&format!("{}:compute_pass", self.label)),
        );
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(workgroups, 1, 1);
    }
}
