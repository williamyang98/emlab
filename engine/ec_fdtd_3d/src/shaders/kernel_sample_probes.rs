// @bindings(wgpu) kernel_sample_probes
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ComponentParams {
    pub data_size_x: u32,
    pub data_size_y: u32,
    pub data_size_z: u32,
    pub probe_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SampleCursor {
    pub sample_index: u32,
    pub total_probes: u32,
    pub _pad_0: u32,
    pub _pad_1: u32,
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
    pub output_slot: u32,
    pub stride_x: u32,
    pub stride_y: u32,
    pub stride_z: u32,
    pub sample_stride: u32,
}

pub const SAMPLE_INDEX_BYTE_OFFSET: u64 = std::mem::offset_of!(SampleCursor, sample_index) as u64;

const _: () = {
    assert!(std::mem::size_of::<ComponentParams>() == 16);
    assert!(std::mem::size_of::<SampleCursor>() == 16);
    assert!(std::mem::size_of::<ProbeDesc>() == 48);
    assert!(SAMPLE_INDEX_BYTE_OFFSET == 0);
    assert!(SAMPLE_INDEX_BYTE_OFFSET.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT));
};

pub struct KernelSampleProbes {
    pub device: wgpu::Device,
    pub label: String,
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
                layout_uniform(1, wgpu::ShaderStages::COMPUTE),        // cursor
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true),  // field
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true),  // probes
                layout_storage(4, wgpu::ShaderStages::COMPUTE, false), // output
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

    pub fn create_bind_group(
        &self,
        params: &GpuBufferBinding<ComponentParams>,
        cursor: &GpuBufferBinding<SampleCursor>,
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
                bind_gpu_buffer(1, &cursor.gpu.data),
                bind_gpu_buffer(2, &field.data),
                bind_gpu_buffer(3, probes_buffer),
                bind_gpu_buffer(4, output_buffer),
            ],
        })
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
        let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("{}:compute_pass", self.label)),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(probe_count, 1, 1);
    }

    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        params: &GpuBufferBinding<ComponentParams>,
        cursor: &GpuBufferBinding<SampleCursor>,
        field: &NdGpuArray<f32, 3>,
        probes_buffer: &wgpu::Buffer,
        output_buffer: &wgpu::Buffer,
    ) {
        let probe_count = params.cpu.probe_count;
        if probe_count == 0 {
            return;
        }
        let bind_group =
            self.create_bind_group(params, cursor, field, probes_buffer, output_buffer);
        self.create_pass_with_bind_group(command_encoder, probe_count, &bind_group);
    }
}
