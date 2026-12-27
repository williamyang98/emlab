// @bindings(wgpu) kernel_apply_edge_overrides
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
    pub max_resistance: f32,
    pub _pad_0: u32,
    pub _pad_1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct EdgeOverride {
    pub edge_idx: u32,
    pub added_conductance: f32,
    pub added_capacitance: f32,
    pub is_pec: u32,
    /// The part of the edge outside of the copper.
    pub free: f32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 16);
    assert!(std::mem::size_of::<EdgeOverride>() == 20);
};

const WORKGROUP_SIZE: u32 = 64;

pub struct KernelApplyEdgeOverrides {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
    pub loss_bind_group_layout: wgpu::BindGroupLayout,
    pub loss_pipeline: wgpu::ComputePipeline,
}

impl KernelApplyEdgeOverrides {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_apply_edge_overrides";
        let shader_source = Cow::from(include_str!(
            "../../shaders/kernel_apply_edge_overrides.wgsl"
        ));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // overrides
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false), // R_buf
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // C_buf
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let loss_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:loss:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // overrides
                layout_storage(4, wgpu::ShaderStages::COMPUTE, false), // K_buf
            ],
        });
        let loss_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:loss:pipeline_layout")),
            bind_group_layouts: &[Some(&loss_bind_group_layout)],
            immediate_size: 0,
        });
        let create_pipeline = |layout: &wgpu::PipelineLayout, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{label}:{entry_point}:compute_pipeline")),
                layout: Some(layout),
                module: &shader_module,
                entry_point: Some(entry_point),
                cache: None,
                compilation_options: Default::default(),
            })
        };
        let compute_pipeline = create_pipeline(&pipeline_layout, "main");
        let loss_pipeline = create_pipeline(&loss_pipeline_layout, "cut_loss");

        Self {
            device,
            label: label.to_owned(),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            compute_pipeline,
            loss_bind_group_layout,
            loss_pipeline,
        }
    }

    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        params: &GpuBufferBinding<Params>,
        overrides_buffer: &wgpu::Buffer,
        resistance: &NdGpuArray<f32, 3>,
        capacitance: &NdGpuArray<f32, 3>,
    ) {
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, overrides_buffer),
                bind_gpu_buffer(2, &resistance.data),
                bind_gpu_buffer(3, &capacitance.data),
            ],
        });
        self.dispatch(command_encoder, &self.compute_pipeline, &bind_group, params.cpu.count);
    }

    /// Cuts the loss of the dielectric as [`create_pass`](Self::create_pass) does the capacitance.
    pub fn create_loss_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        params: &GpuBufferBinding<Params>,
        overrides_buffer: &wgpu::Buffer,
        loss_capacitance: &NdGpuArray<f32, 3>,
    ) {
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:loss:bind_group", self.label)),
            layout: &self.loss_bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, overrides_buffer),
                loss_capacitance.bind_entry(4),
            ],
        });
        self.dispatch(command_encoder, &self.loss_pipeline, &bind_group, params.cpu.count);
    }

    fn dispatch(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        count: u32,
    ) {
        let mut compute_pass = gpu_common::profiler::begin_compute_pass(
            command_encoder,
            Some(&format!("{}:compute_pass", self.label)),
        );
        compute_pass.set_pipeline(pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(count.div_ceil(WORKGROUP_SIZE), 1, 1);
    }
}
