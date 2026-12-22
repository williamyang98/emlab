// @bindings(wgpu) shader_radiation_lobe
use gpu_common::memory::TrackedDevice as _;
use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LobeVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub dbi: f32,
    pub norm_val: f32,
}

impl LobeVertex {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32,
        3 => Float32,
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct LobeUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub light_dir: [f32; 4],
    pub db_params: [f32; 4],
    pub light_params: [f32; 4],
}

/// Reusable WGPU pipelines and offscreen `Depth32Float` + color target cache for
/// `shaders/shader_radiation_lobe.wgsl`, used by [`crate::layers::Lobe3DLayer`].
pub struct ShaderRadiationLobe {
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    sample_count: u32,
    lobe_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    offscreen_size: [u32; 2],
    color_texture: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    blit_bind_group: Option<wgpu::BindGroup>,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    uploaded_version: u64,
}

impl ShaderRadiationLobe {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self::new_with_samples(device, target_format, 1)
    }

    pub fn new_with_samples(
        device: wgpu::Device,
        target_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Self {
        let sample_count = sample_count.max(1);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_radiation_lobe"),
            source: wgpu::ShaderSource::Wgsl(Cow::from(include_str!(
                "../../shaders/shader_radiation_lobe.wgsl"
            ))),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_radiation_lobe:uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shader_radiation_lobe:blit_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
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
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let (lobe_pipeline, blit_pipeline) = Self::create_pipelines(
            &device,
            &shader,
            &uniform_bgl,
            &blit_bind_group_layout,
            target_format,
            sample_count,
        );

        let init_uniforms = LobeUniforms::zeroed();
        let uniform_buffer = device.tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shader_radiation_lobe:uniforms"),
            contents: bytemuck::bytes_of(&init_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shader_radiation_lobe:uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shader_radiation_lobe:blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            device,
            target_format,
            sample_count,
            lobe_pipeline,
            blit_pipeline,
            uniform_buffer,
            uniform_bind_group,
            blit_bind_group_layout,
            blit_sampler,
            offscreen_size: [0, 0],
            color_texture: None,
            color_view: None,
            depth_texture: None,
            depth_view: None,
            blit_bind_group: None,
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            uploaded_version: 0,
        }
    }

    fn create_pipelines(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        uniform_bgl: &wgpu::BindGroupLayout,
        blit_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
        let lobe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_radiation_lobe:lobe_layout"),
            bind_group_layouts: &[Some(uniform_bgl)],
            immediate_size: 0,
        });
        let lobe_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shader_radiation_lobe:lobe_pipeline"),
            layout: Some(&lobe_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_lobe"),
                buffers: &[Some(LobeVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_lobe"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_radiation_lobe:blit_layout"),
            bind_group_layouts: &[Some(blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shader_radiation_lobe:blit_pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: sample_count.max(1),
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });

        (lobe_pipeline, blit_pipeline)
    }

    pub fn ensure_target_format(&mut self, format: wgpu::TextureFormat) {
        self.ensure_target_and_samples(format, self.sample_count);
    }

    pub fn ensure_target_and_samples(&mut self, format: wgpu::TextureFormat, sample_count: u32) {
        let sample_count = sample_count.max(1);
        if self.target_format != format || self.sample_count != sample_count {
            *self = Self::new_with_samples(self.device.clone(), format, sample_count);
        }
    }

    pub fn ensure_offscreen_targets(&mut self, width: u32, height: u32) {
        let w = width.clamp(16, 4096);
        let h = height.clamp(16, 4096);
        if self.offscreen_size == [w, h] && self.color_view.is_some() && self.depth_view.is_some() {
            return;
        }
        let color_tex = self.device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("shader_radiation_lobe:offscreen_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = self.device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("shader_radiation_lobe:offscreen_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shader_radiation_lobe:blit_bg"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        });

        self.color_texture = Some(color_tex);
        self.color_view = Some(color_view);
        self.depth_texture = Some(depth_tex);
        self.depth_view = Some(depth_view);
        self.blit_bind_group = Some(blit_bg);
        self.offscreen_size = [w, h];
    }

    pub fn upload_mesh(&mut self, vertices: &[LobeVertex], indices: &[u32], version: u64) {
        if self.uploaded_version == version {
            return;
        }
        if vertices.is_empty() || indices.is_empty() {
            self.vertex_buffer = None;
            self.index_buffer = None;
            self.index_count = 0;
            self.uploaded_version = version;
            return;
        }
        self.vertex_buffer = Some(self.device.tracked_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("shader_radiation_lobe:vb"),
                contents: bytemuck::cast_slice(vertices),
                usage: wgpu::BufferUsages::VERTEX,
            },
        ));
        self.index_buffer = Some(self.device.tracked_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("shader_radiation_lobe:ib"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            },
        ));
        self.index_count = indices.len() as u32;
        self.uploaded_version = version;
    }

    pub fn write_uniforms(&self, queue: &wgpu::Queue, uniforms: &LobeUniforms) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// Pass 1: renders the uploaded lobe mesh into the internal offscreen color + `Depth32Float`
    /// target cleared to `offscreen_clear`.
    pub fn encode_offscreen_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        offscreen_clear: wgpu::Color,
    ) {
        let (Some(color_view), Some(depth_view)) = (&self.color_view, &self.depth_view) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shader_radiation_lobe:offscreen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(offscreen_clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if self.index_count > 0
            && let (Some(vb), Some(ib)) = (&self.vertex_buffer, &self.index_buffer)
        {
            pass.set_pipeline(&self.lobe_pipeline);
            pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
    }

    /// Pass 2 (inline inside an existing `RenderPass`, e.g. `egui_wgpu::CallbackTrait::paint`):
    /// composites the offscreen color texture with premultiplied alpha.
    pub fn draw_blit(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        let Some(blit_bg) = &self.blit_bind_group else {
            return;
        };
        render_pass.set_pipeline(&self.blit_pipeline);
        render_pass.set_bind_group(0, blit_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }

    /// Pass 2 (standalone): begins a render pass on `target_view` with `load_op` and blits the
    /// offscreen lobe texture onto it with premultiplied alpha.
    pub fn encode_blit_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        load_op: wgpu::LoadOp<wgpu::Color>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shader_radiation_lobe:composite"),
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
        self.draw_blit(&mut pass);
    }
}
