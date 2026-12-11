// @bindings(wgpu) kernel_lumped_inductor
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
    pub _pad_0: u32,
    pub _pad_1: u32,
    pub _pad_2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LumpedInductorEdge {
    pub edge_idx: u32,
    pub dt_over_l: f32,
    pub current: f32,
    pub _pad_0: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 16);
    assert!(std::mem::size_of::<LumpedInductorEdge>() == 16);
};

const WORKGROUP_SIZE: u32 = 64;

pub struct KernelLumpedInductor {
    pub device: wgpu::Device,
    pub label: String,
    /// Compute pass labels, built once so encoding allocates nothing.
    apply_label: String,
    update_label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub pipeline_apply_voltage: wgpu::ComputePipeline,
    pub pipeline_update_current: wgpu::ComputePipeline,
}

impl KernelLumpedInductor {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_lumped_inductor";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_lumped_inductor.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, false), // V
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // alpha
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // inductors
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
                compilation_options: Default::default(),
            })
        };
        let pipeline_apply_voltage = create_pipeline("apply_to_voltage");
        let pipeline_update_current = create_pipeline("update_current");

        Self {
            device,
            label: label.to_owned(),
            apply_label: format!("{label}:apply_to_voltage"),
            update_label: format!("{label}:update_current"),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            pipeline_apply_voltage,
            pipeline_update_current,
        }
    }

    pub fn create_bind_group(
        &self,
        params: &GpuBufferBinding<Params>,
        voltage: &NdGpuArray<f32, 3>,
        alpha: &NdGpuArray<f32, 3>,
        inductors_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &voltage.data),
                bind_gpu_buffer(2, &alpha.data),
                bind_gpu_buffer(3, inductors_buffer),
            ],
        })
    }

    pub fn encode_apply_to_voltage(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        count: u32,
        bind_group: &wgpu::BindGroup,
    ) {
        if count == 0 {
            return;
        }
        let workgroups = count.div_ceil(WORKGROUP_SIZE);
        let mut compute_pass = gpu_common::profiler::begin_compute_pass(
            command_encoder,
            Some(&self.apply_label),
        );
        compute_pass.set_pipeline(&self.pipeline_apply_voltage);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(workgroups, 1, 1);
    }

    pub fn encode_update_current(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        count: u32,
        bind_group: &wgpu::BindGroup,
    ) {
        if count == 0 {
            return;
        }
        let workgroups = count.div_ceil(WORKGROUP_SIZE);
        let mut compute_pass = gpu_common::profiler::begin_compute_pass(
            command_encoder,
            Some(&self.update_label),
        );
        compute_pass.set_pipeline(&self.pipeline_update_current);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(workgroups, 1, 1);
    }
}
