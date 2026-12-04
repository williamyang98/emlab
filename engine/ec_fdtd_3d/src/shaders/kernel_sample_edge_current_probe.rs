// @bindings(wgpu) kernel_sample_edge_current_probe
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::Axis3D,
};

use crate::shaders::kernel_sample_probes::SampleCursor;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct EdgeCurrentProbeParams {
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub probe_count: u32,
}

const _: () = {
    assert!(std::mem::size_of::<EdgeCurrentProbeParams>() == 16);
};

pub struct KernelSampleEdgeCurrentProbes {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub pipeline_x: wgpu::ComputePipeline,
    pub pipeline_y: wgpu::ComputePipeline,
    pub pipeline_z: wgpu::ComputePipeline,
}

impl KernelSampleEdgeCurrentProbes {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_sample_edge_current_probe";
        let shader_source =
            Cow::from(include_str!("../../shaders/kernel_sample_edge_current_probe.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_uniform(1, wgpu::ShaderStages::COMPUTE),        // cursor
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // i_next
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // i_prev
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true),  // probes
                layout_storage(5, wgpu::ShaderStages::COMPUTE, false), // output
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{label}:{entry}")),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some(entry),
                cache: None,
                compilation_options: Default::default(),
            })
        };
        let pipeline_x = make_pipeline("sample_edge_x");
        let pipeline_y = make_pipeline("sample_edge_y");
        let pipeline_z = make_pipeline("sample_edge_z");

        Self {
            device,
            label: label.to_owned(),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            pipeline_x,
            pipeline_y,
            pipeline_z,
        }
    }

    pub fn pipeline(&self, axis: Axis3D) -> &wgpu::ComputePipeline {
        match axis {
            Axis3D::X => &self.pipeline_x,
            Axis3D::Y => &self.pipeline_y,
            Axis3D::Z => &self.pipeline_z,
        }
    }

    pub fn create_bind_group(
        &self,
        params: &GpuBufferBinding<EdgeCurrentProbeParams>,
        cursor: &GpuBufferBinding<SampleCursor>,
        i_next: &NdGpuArray<f32, 3>,
        i_prev: &NdGpuArray<f32, 3>,
        probes_buffer: &wgpu::Buffer,
        output_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &cursor.gpu.data),
                bind_gpu_buffer(2, &i_next.data),
                bind_gpu_buffer(3, &i_prev.data),
                bind_gpu_buffer(4, probes_buffer),
                bind_gpu_buffer(5, output_buffer),
            ],
        })
    }

    pub fn create_pass_with_bind_group(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        axis: Axis3D,
        probe_count: u32,
        bind_group: &wgpu::BindGroup,
    ) {
        if probe_count == 0 {
            return;
        }
        let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("{}:compute_pass:{axis:?}", self.label)),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(self.pipeline(axis));
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(probe_count, 1, 1);
    }
}
