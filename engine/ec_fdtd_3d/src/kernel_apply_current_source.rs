// @bindings(wgpu) kernel_apply_current_source
use std::{borrow::Cow, num::NonZeroU64};
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use crate::ndgpuarray::{NdGpuArray, GpuBufferBinding};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Params {
    pub data_size_x: u32,
    pub data_size_y: u32,
    pub data_size_z: u32,
    pub source_offset_x: u32,
    pub source_offset_y: u32,
    pub source_offset_z: u32,
    pub source_size_x: u32,
    pub source_size_y: u32,
    pub source_size_z: u32,
    pub i_source: f32,
    pub _pad_0: u32,
    pub _pad_1: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 48);
};

pub struct KernelApplyCurrentSource {
    pub device: wgpu::Device,
    pub label: String,
    pub workgroup_size: Vector3<usize>,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn storage_entry(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn bind_gpu_buffer(binding: u32, buffer: &'_ wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    let size_bytes = NonZeroU64::try_from(buffer.size()).expect("Binded gpu buffer must be greater than 0 bytes in size");
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: Some(size_bytes),
        }),
    }
}

impl KernelApplyCurrentSource {
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>) -> Self {
        let label = "kernel_apply_current_source";
        let shader_source = Cow::from(include_str!("../shaders/kernel_apply_current_source.wgsl")); 
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false ),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true ),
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
            workgroup_size,
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            compute_pipeline,
        }
    }

    pub fn create_pass(&self,
        command_encoder: &mut wgpu::CommandEncoder,
        voltage: &NdGpuArray<f32, 3>, beta: &NdGpuArray<f32, 3>,
        params: &GpuBufferBinding<Params>,
    ) {
        let dispatch_size: Vector3<u32> = Vector3 {
            x: (params.cpu.source_size_x as f32 / self.workgroup_size.x as f32).ceil() as u32,
            y: (params.cpu.source_size_y as f32 / self.workgroup_size.y as f32).ceil() as u32,
            z: (params.cpu.source_size_z as f32 / self.workgroup_size.z as f32).ceil() as u32,
        };

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &voltage.data),
                bind_gpu_buffer(2, &beta.data),
            ],
        });

        let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("{}:compute_pass", self.label)), 
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
    }
}
