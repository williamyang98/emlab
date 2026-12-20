// @bindings(wgpu) kernel_extract_subvolume
use std::{borrow::Cow, num::NonZeroU64};
use bytemuck::{Pod, Zeroable};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::GpuBufferBinding,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ExtractParams {
    pub src_size_x: u32,
    pub src_size_y: u32,
    pub src_size_z: u32,
    pub dst_offset: u32,
    pub offset_x: u32,
    pub offset_y: u32,
    pub offset_z: u32,
    pub src_elem_stride: u32,
    pub out_size_x: u32,
    pub out_size_y: u32,
    pub out_size_z: u32,
    pub src_elem_offset: u32,
    pub stride_x: u32,
    pub stride_y: u32,
    pub stride_z: u32,
    pub _pad2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ExtractParams>() == 64);
};

pub struct KernelExtractSubvolume {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}

impl KernelExtractSubvolume {
    pub const WORKGROUP_SIZE: u32 = 64;
    pub const MAX_WORKGROUPS_X: u32 = 65_535;

    pub fn new(device: wgpu::Device) -> Self {
        let label = "kernel_extract_subvolume";
        let shader_source =
            Cow::from(include_str!("../../shaders/kernel_extract_subvolume.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),       // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true), // src
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false), // dst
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
        params: &GpuBufferBinding<ExtractParams>,
        src: &wgpu::Buffer,
        src_offset: wgpu::BufferAddress,
        src_size: wgpu::BufferAddress,
        dst: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: src,
                        offset: src_offset,
                        size: NonZeroU64::new(src_size),
                    }),
                },
                bind_gpu_buffer(2, dst),
            ],
        })
    }

    pub fn dispatch_in_pass<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        bind_group: &'a wgpu::BindGroup,
        total_elems: u32,
    ) {
        if total_elems == 0 {
            return;
        }
        let workgroups = total_elems
            .div_ceil(Self::WORKGROUP_SIZE)
            .min(Self::MAX_WORKGROUPS_X);
        pass.set_pipeline(&self.compute_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
}
