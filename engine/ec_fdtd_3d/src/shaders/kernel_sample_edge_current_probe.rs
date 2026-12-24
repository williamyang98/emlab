// @bindings(wgpu) kernel_sample_edge_current_probe
use std::borrow::Cow;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::Axis3D,
};

use crate::shaders::kernel_sample_probes::ProbeParams;

const _: () = {
    assert!(std::mem::size_of::<ProbeParams>() == 16);
};

pub struct KernelSampleEdgeCurrentProbes {
    pub device: wgpu::Device,
    pub label: String,
    /// Per-axis compute pass labels, built once so encoding allocates nothing.
    pass_labels: [String; 3],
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
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // i_next
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // i_prev
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // probes (auto-increments output_index)
                layout_storage(4, wgpu::ShaderStages::COMPUTE, false), // output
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
                compilation_options: wgpu::PipelineCompilationOptions {
                    // Every thread writes its entry before any is read (@pitfall(PIT-015))
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
            })
        };
        let pipeline_x = make_pipeline("sample_edge_x");
        let pipeline_y = make_pipeline("sample_edge_y");
        let pipeline_z = make_pipeline("sample_edge_z");

        Self {
            device,
            label: label.to_owned(),
            pass_labels: Axis3D::ALL.map(|axis| format!("{label}:compute_pass:{axis:?}")),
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
        params: &GpuBufferBinding<ProbeParams>,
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
                i_next.bind_entry(1),
                i_prev.bind_entry(2),
                bind_gpu_buffer(3, probes_buffer),
                bind_gpu_buffer(4, output_buffer),
            ],
        })
    }

    pub fn dispatch_in_pass<'a>(
        &'a self,
        compute_pass: &mut wgpu::ComputePass<'a>,
        axis: Axis3D,
        probe_count: u32,
        bind_group: &'a wgpu::BindGroup,
    ) {
        if probe_count == 0 {
            return;
        }
        compute_pass.set_pipeline(self.pipeline(axis));
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(probe_count, 1, 1);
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
        let mut compute_pass = gpu_common::profiler::begin_compute_pass(
            command_encoder,
            Some(&self.pass_labels[axis as usize]),
        );
        self.dispatch_in_pass(&mut compute_pass, axis, probe_count, bind_group);
    }
}
