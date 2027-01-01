//! WebGPU 4× MSAA offscreen 3D board renderer with cached vertex/index buffers and frame caching.
//!
//! Uses [`visualiser_ui::viewport_3d::MsaaBlitPipeline`] and [`MsaaOffscreenTarget`] for the
//! shared offscreen MSAA target + blit pass.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use visualiser_ui::viewport_3d::{
    MSAA_COLOR_FORMAT, MSAA_DEPTH_FORMAT, MSAA_SAMPLES, MsaaBlitPipeline, MsaaOffscreenTarget,
};
use wgpu::util::DeviceExt as _;

use super::mesh::{BoardMesh3d, BoardVertex, CopperMaps};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub depth_params: [f32; 4],
    /// See `board3d.wgsl`.
    pub map_place: [f32; 4],
    pub map_cells: [f32; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameKey {
    pub mesh_gen: u64,
    pub globals: Globals,
    pub size: [u32; 2],
    pub bg: [f32; 4],
}

struct MeshBuffers {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    opaque_count: u32,
    translucent_range: std::ops::Range<u32>,
}

struct Entry {
    globals_buf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    mesh_gen: u64,
    buffers: Option<MeshBuffers>,
    target: Option<MsaaOffscreenTarget>,
    last_frame: Option<FrameKey>,
}

/// Shared GPU pipelines and per-widget cached buffers/targets installed on `egui_wgpu::RenderState`.
pub struct BoardGpuResources {
    opaque: wgpu::RenderPipeline,
    translucent: wgpu::RenderPipeline,
    globals_layout: wgpu::BindGroupLayout,
    blit: MsaaBlitPipeline,
    entries: HashMap<u64, Entry>,
}

/// Installs [`BoardGpuResources`] once per `egui_wgpu::RenderState`.
pub fn install(render_state: &egui_wgpu::RenderState) {
    let mut r = render_state.renderer.write();
    if r.callback_resources.get::<BoardGpuResources>().is_some() {
        return;
    }
    let res = BoardGpuResources::new(&render_state.device, render_state.target_format);
    r.callback_resources.insert(res);
}

impl BoardGpuResources {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("page_pcb board3d shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("board3d.wgsl").into()),
        });

        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("page_pcb board3d globals layout"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("page_pcb board3d pipeline layout"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BoardVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 40,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 44,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        };

        let make_pipeline = |label: &str, translucent: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vertex_layout.clone())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: MSAA_COLOR_FORMAT,
                        blend: Some(if translucent {
                            wgpu::BlendState::ALPHA_BLENDING
                        } else {
                            wgpu::BlendState::REPLACE
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: MSAA_DEPTH_FORMAT,
                    depth_write_enabled: Some(!translucent),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: if translucent {
                        wgpu::DepthBiasState {
                            constant: 2,
                            slope_scale: 1.0,
                            clamp: 0.0,
                        }
                    } else {
                        Default::default()
                    },
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let opaque = make_pipeline("page_pcb board3d opaque", false);
        let translucent = make_pipeline("page_pcb board3d translucent", true);
        let blit = MsaaBlitPipeline::new(device, target_format, "page_pcb board3d blit");

        Self {
            opaque,
            translucent,
            globals_layout,
            blit,
            entries: HashMap::new(),
        }
    }
}

pub(crate) struct Board3dCallback {
    pub id: u64,
    pub frame: FrameKey,
    pub mesh: Arc<BoardMesh3d>,
    pub maps: Option<Arc<CopperMaps>>,
}

/// With an empty picture if there are no maps.
fn bind(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    maps: Option<&CopperMaps>,
) -> wgpu::BindGroup {
    let links = maps.map_or(&[][..], |maps| &maps.links);
    let maps = maps.map_or(&[][..], |maps| &maps.maps);
    let [width, height] = maps.first().map_or([1, 1], |map| map.image.size.map(|size| size as u32));
    let images: Vec<&egui::ColorImage> = maps.iter().map(|map| &map.image).chain(links.iter().flatten()).collect();
    let pixels: Vec<egui::Color32> = match images[..] {
        [] => vec![egui::Color32::TRANSPARENT],
        _ => images.iter().flat_map(|image| &image.pixels).copied().collect(),
    };
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: images.len().max(1) as u32 };
    let descriptor = wgpu::TextureDescriptor {
        label: Some("page_pcb board3d maps"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // As the colours of the vertices, without a conversion
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    };
    let bytes = bytemuck::cast_slice(&pixels);
    let texture = device.create_texture_with_data(queue, &descriptor, wgpu::util::TextureDataOrder::LayerMajor, bytes);
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("page_pcb board3d maps"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("page_pcb board3d bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    })
}

impl egui_wgpu::CallbackTrait for Board3dCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = resources.get_mut::<BoardGpuResources>() else {
            return Vec::new();
        };

        if !res.entries.contains_key(&self.id) {
            let globals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("page_pcb board3d globals"),
                contents: bytemuck::bytes_of(&self.frame.globals),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bind = bind(device, queue, &res.globals_layout, &globals_buf, None);
            res.entries.insert(
                self.id,
                Entry {
                    globals_buf,
                    bind,
                    mesh_gen: 0,
                    buffers: None,
                    target: None,
                    last_frame: None,
                },
            );
        }

        let need_target = res
            .entries
            .get(&self.id)
            .and_then(|e| e.target.as_ref())
            .is_none_or(|t| t.size != self.frame.size);
        let new_target = need_target.then(|| {
            res.blit
                .create_target(device, self.frame.size, "page_pcb board3d")
        });

        let layout = res.globals_layout.clone();
        let entry = res.entries.get_mut(&self.id).unwrap();
        if let Some(t) = new_target {
            entry.target = Some(t);
            entry.last_frame = None;
        }

        if entry.buffers.is_none() || entry.mesh_gen != self.frame.mesh_gen {
            let verts: &[BoardVertex] = if self.mesh.vertices.is_empty() {
                &[BoardVertex::zeroed()]
            } else {
                &self.mesh.vertices
            };
            let idxs: &[u32] = if self.mesh.indices.is_empty() {
                &[0]
            } else {
                &self.mesh.indices
            };
            let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("page_pcb board3d vertices"),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("page_pcb board3d indices"),
                contents: bytemuck::cast_slice(idxs),
                usage: wgpu::BufferUsages::INDEX,
            });
            entry.buffers = Some(MeshBuffers {
                vertex,
                index,
                opaque_count: self.mesh.opaque_index_count,
                translucent_range: self.mesh.translucent_range(),
            });
            entry.bind = bind(device, queue, &layout, &entry.globals_buf, self.maps.as_deref());
            entry.mesh_gen = self.frame.mesh_gen;
            entry.last_frame = None;
        }

        if entry.last_frame.as_ref() == Some(&self.frame) {
            return Vec::new();
        }
        queue.write_buffer(&entry.globals_buf, 0, bytemuck::bytes_of(&self.frame.globals));

        let Some(target) = entry.target.as_ref() else {
            return Vec::new();
        };
        let Some(bufs) = entry.buffers.as_ref() else {
            return Vec::new();
        };

        let bg = self.frame.bg;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("page_pcb board3d pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.msaa,
                    depth_slice: None,
                    resolve_target: Some(&target.resolved),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(bg[0]),
                            g: f64::from(bg[1]),
                            b: f64::from(bg[2]),
                            a: f64::from(bg[3]),
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &entry.bind, &[]);
            pass.set_vertex_buffer(0, bufs.vertex.slice(..));
            pass.set_index_buffer(bufs.index.slice(..), wgpu::IndexFormat::Uint32);

            if bufs.opaque_count > 0 {
                pass.set_pipeline(&res.opaque);
                pass.draw_indexed(0..bufs.opaque_count, 0, 0..1);
            }
            if !bufs.translucent_range.is_empty() {
                pass.set_pipeline(&res.translucent);
                pass.draw_indexed(bufs.translucent_range.clone(), 0, 0..1);
            }
        }

        entry.last_frame = Some(self.frame.clone());
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = resources.get::<BoardGpuResources>() else {
            return;
        };
        let Some(target) = res.entries.get(&self.id).and_then(|e| e.target.as_ref()) else {
            return;
        };
        res.blit.blit(render_pass, target);
    }
}
