// @bindings(wgpu) kernel_copper_loss
use gpu_common::bindings::{bind_gpu_buffer, layout_storage, layout_uniform};

use crate::copper_loss::{CopperLoss, FaceInStep, SkinTerms};

const _: () = {
    assert!(std::mem::size_of::<SkinTerms>() == 112);
    assert!(std::mem::size_of::<FaceInStep>() == 8);
};

const WORKGROUP_SIZE: u32 = 64;
/// The most that every device allows along an axis.
const MAX_GROUPS: u32 = 65535;

pub struct KernelCopperLoss {
    device: wgpu::Device,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl KernelCopperLoss {
    const LABEL: &str = "kernel_copper_loss";

    pub fn new(device: wgpu::Device) -> Self {
        let label = Some(Self::LABEL);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/kernel_copper_loss.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE),        // terms
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true),  // faces
                layout_storage(2, wgpu::ShaderStages::COMPUTE, false), // delayed_current
                layout_storage(3, wgpu::ShaderStages::COMPUTE, false), // I
                layout_storage(4, wgpu::ShaderStages::COMPUTE, true),  // phi
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            cache: None,
            compilation_options: Default::default(),
        });
        Self { device, bind_group_layout, pipeline }
    }

    /// `current` and `phi` have those of all axes.
    pub(crate) fn create_bind_group(
        &self,
        loss: &CopperLoss,
        current: &wgpu::Buffer,
        phi: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(Self::LABEL),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &loss.terms),
                bind_gpu_buffer(1, &loss.faces_in_step),
                bind_gpu_buffer(2, &loss.delayed_current),
                bind_gpu_buffer(3, current),
                bind_gpu_buffer(4, phi),
            ],
        })
    }

    pub(crate) fn create_pass(&self, encoder: &mut wgpu::CommandEncoder, count: u32, bind_group: &wgpu::BindGroup) {
        let groups = count.div_ceil(WORKGROUP_SIZE);
        let mut pass = gpu_common::profiler::begin_compute_pass(encoder, Some(Self::LABEL));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(groups.min(MAX_GROUPS), groups.div_ceil(MAX_GROUPS), 1);
    }
}
