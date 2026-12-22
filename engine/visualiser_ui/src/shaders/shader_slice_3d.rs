// @bindings(wgpu) shader_slice_3d
use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use gpu_common::{GpuStream, bindings::layout_storage, ndgpuarray::GpuBufferBinding};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Slice3DUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub origin_and_slice: [f32; 4],
    pub u_vec_and_axis: [f32; 4],
    pub v_vec_and_opacity: [f32; 4],
    pub flags: [f32; 4],
    /// Viewport colours (display RGBA): zero field, material ramp low and high, plane border.
    pub neutral: [f32; 4],
    pub material_low: [f32; 4],
    pub material_high: [f32; 4],
    pub border: [f32; 4],
}

/// Reusable WGPU pipeline bindings for `shaders/shader_slice_3d.wgsl`.
pub struct ShaderSlice3D {
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    sample_count: u32,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl ShaderSlice3D {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_slice_3d"),
            source: wgpu::ShaderSource::Wgsl(Cow::from(include_str!(
                "../../shaders/shader_slice_3d.wgsl"
            ))),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_slice_3d:bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // Grid lines per axis, read in the metres frame.
                layout_storage(3, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(4, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(5, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });

        let sample_count = 1;
        let pipeline =
            Self::create_pipeline(&device, &shader, &bind_group_layout, target_format, sample_count);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shader_slice_3d:sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        Self {
            device,
            target_format,
            sample_count,
            pipeline,
            bind_group_layout,
            sampler,
        }
    }

    fn create_pipeline(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> wgpu::RenderPipeline {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_slice_3d:layout"),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shader_slice_3d:pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_slice"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_slice"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: sample_count.max(1),
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn set_target_format(&mut self, format: wgpu::TextureFormat) {
        self.set_target_format_and_samples(format, self.sample_count);
    }

    pub fn set_target_format_and_samples(
        &mut self,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let sample_count = sample_count.max(1);
        if self.target_format != format || self.sample_count != sample_count {
            let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shader_slice_3d"),
                source: wgpu::ShaderSource::Wgsl(Cow::from(include_str!(
                    "../../shaders/shader_slice_3d.wgsl"
                ))),
            });
            self.pipeline = Self::create_pipeline(
                &self.device,
                &shader,
                &self.bind_group_layout,
                format,
                sample_count,
            );
            self.target_format = format;
            self.sample_count = sample_count;
        }
    }

    pub fn encode_pass_stream(
        &self,
        stream: &GpuStream,
        uniforms: &mut GpuBufferBinding<Slice3DUniforms>,
        volume_view: &wgpu::TextureView,
        lines: [&wgpu::Buffer; 3],
        target_view: &wgpu::TextureView,
        load_op: wgpu::LoadOp<wgpu::Color>,
    ) {
        uniforms
            .stage_write(stream)
            .expect("ShaderSlice3D uniform staging must succeed");

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shader_slice_3d:bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.gpu.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(volume_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lines[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lines[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lines[2].as_entire_binding(),
                },
            ],
        });

        stream.with_encoder(|encoder| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shader_slice_3d:pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..6, 0..1);
        });
    }
}
