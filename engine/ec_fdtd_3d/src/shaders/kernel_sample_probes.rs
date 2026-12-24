// @bindings(wgpu) kernel_sample_probes
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ProbeParams {
    pub data_size_x: u32,
    pub data_size_y: u32,
    pub data_size_z: u32,
    pub probe_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ProbeDesc {
    pub offset_x: u32,
    pub offset_y: u32,
    pub offset_z: u32,
    pub reduction: u32,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub output_index: u32,
    pub stride_x: u32,
    pub stride_y: u32,
    pub stride_z: u32,
    pub _pad: u32,
}

pub const PROBE_COUNT_BYTE_OFFSET: u64 = std::mem::offset_of!(ProbeParams, probe_count) as u64;

const _: () = {
    assert!(std::mem::size_of::<ProbeParams>() == 16);
    assert!(std::mem::size_of::<ProbeDesc>() == 48);
    assert!(PROBE_COUNT_BYTE_OFFSET == 12);
    assert!(PROBE_COUNT_BYTE_OFFSET.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT));
};

pub struct KernelSampleProbes {
    pub device: wgpu::Device,
    pub label: String,
    /// Compute pass label, built once so encoding allocates nothing.
    pass_label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}

impl KernelSampleProbes {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_sample_probes";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_sample_probes.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // field
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false), // probes (auto-increments output_index)
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // output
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
            compilation_options: wgpu::PipelineCompilationOptions {
                // Every thread writes its entry before any is read (@pitfall(PIT-015))
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
        });

        Self {
            device,
            label: label.to_owned(),
            pass_label: format!("{label}:compute_pass"),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            compute_pipeline,
        }
    }

    pub fn create_bind_group(
        &self,
        params: &GpuBufferBinding<ProbeParams>,
        field: &NdGpuArray<f32, 3>,
        probes_buffer: &wgpu::Buffer,
        output_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let [nz, ny, nx] = field.shape;
        assert_eq!(params.cpu.data_size_x as usize, nx);
        assert_eq!(params.cpu.data_size_y as usize, ny);
        assert_eq!(params.cpu.data_size_z as usize, nz);

        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                field.bind_entry(1),
                bind_gpu_buffer(2, probes_buffer),
                bind_gpu_buffer(3, output_buffer),
            ],
        })
    }

    pub fn pass_label(&self) -> &str {
        &self.pass_label
    }

    pub fn dispatch_in_pass<'a>(
        &'a self,
        compute_pass: &mut wgpu::ComputePass<'a>,
        probe_count: u32,
        bind_group: &'a wgpu::BindGroup,
    ) {
        if probe_count == 0 {
            return;
        }
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(probe_count, 1, 1);
    }

    pub fn create_pass_with_bind_group(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        probe_count: u32,
        bind_group: &wgpu::BindGroup,
    ) {
        if probe_count == 0 {
            return;
        }
        let mut compute_pass = gpu_common::profiler::begin_compute_pass(
            command_encoder,
            Some(&self.pass_label),
        );
        self.dispatch_in_pass(&mut compute_pass, probe_count, bind_group);
    }
}
