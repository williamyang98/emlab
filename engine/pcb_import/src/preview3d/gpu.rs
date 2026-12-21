//! WebGPU 4x MSAA offscreen 3D board renderer with cached vertex/index buffers and frame caching.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use wgpu::util::DeviceExt as _;

use super::mesh::{BoardMesh3d, BoardVertex};

const OFFSCREEN: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;

const BLIT_WGSL: &str = r"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct Out { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: Out;
    o.pos = vec4(p[i], 0.0, 1.0);
    o.uv = vec2(0.5 * (p[i].x + 1.0), 0.5 * (1.0 - p[i].y));
    return o;
}
@fragment fn fs(o: Out) -> @location(0) vec4<f32> { return textureSample(src, smp, o.uv); }
";

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameKey {
    pub mesh_gen: u64,
    pub globals: Globals,
    pub size: [u32; 2],
    pub bg: [f32; 4],
}

struct Target {
    size: [u32; 2],
    msaa: wgpu::TextureView,
    resolved: wgpu::TextureView,
    depth: wgpu::TextureView,
    blit_bind: wgpu::BindGroup,
}

struct MeshBuffers {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    opaque_count: u32,
    translucent_range: std::ops::Range<u32>,
}

struct Entry {
    globals_buf: wgpu::Buffer,
    globals_bind: wgpu::BindGroup,
    mesh_gen: u64,
    buffers: Option<MeshBuffers>,
    target: Option<Target>,
    last_frame: Option<FrameKey>,
}

/// Shared GPU pipelines and per-widget cached buffers/targets installed on `egui_wgpu::RenderState`.
pub struct BoardGpuResources {
    opaque: wgpu::RenderPipeline,
    translucent: wgpu::RenderPipeline,
    globals_layout: wgpu::BindGroupLayout,
    blit: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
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
            label: Some("pcb_import board3d shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("board3d.wgsl").into()),
        });

        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcb_import board3d globals layout"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcb_import board3d pipeline layout"),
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
                        format: OFFSCREEN,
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
                    format: DEPTH,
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
                    count: SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let opaque = make_pipeline("pcb_import board3d opaque", false);
        let translucent = make_pipeline("pcb_import board3d translucent", true);

        let blit_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcb_import board3d blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcb_import board3d blit layout"),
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
            ],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcb_import board3d blit pl"),
            bind_group_layouts: &[Some(&blit_layout)],
            immediate_size: 0,
        });
        let blit = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcb_import board3d blit"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(target_format.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            opaque,
            translucent,
            globals_layout,
            blit,
            blit_layout,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            entries: HashMap::new(),
        }
    }

    fn make_target(&self, device: &wgpu::Device, size: [u32; 2]) -> Target {
        let mk_view = |format, samples, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("pcb_import board3d target"),
                    size: wgpu::Extent3d {
                        width: size[0].max(1),
                        height: size[1].max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let msaa = mk_view(OFFSCREEN, SAMPLES, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let resolved = mk_view(
            OFFSCREEN,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth = mk_view(DEPTH, SAMPLES, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let blit_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcb_import board3d blit bind"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolved),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        Target {
            size,
            msaa,
            resolved,
            depth,
            blit_bind,
        }
    }
}

pub(crate) struct Board3dCallback {
    pub id: u64,
    pub frame: FrameKey,
    pub mesh: Arc<BoardMesh3d>,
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

        // Ensure entry exists.
        if !res.entries.contains_key(&self.id) {
            let globals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pcb_import board3d globals"),
                contents: bytemuck::bytes_of(&self.frame.globals),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let globals_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcb_import board3d globals bind"),
                layout: &res.globals_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buf.as_entire_binding(),
                }],
            });
            res.entries.insert(
                self.id,
                Entry {
                    globals_buf,
                    globals_bind,
                    mesh_gen: 0,
                    buffers: None,
                    target: None,
                    last_frame: None,
                },
            );
        }

        // Rebuild offscreen target if widget resized.
        let need_target = res
            .entries
            .get(&self.id)
            .and_then(|e| e.target.as_ref())
            .is_none_or(|t| t.size != self.frame.size);
        let new_target = need_target.then(|| res.make_target(device, self.frame.size));

        let entry = res.entries.get_mut(&self.id).unwrap();
        if let Some(t) = new_target {
            entry.target = Some(t);
            entry.last_frame = None;
        }

        // Upload vertex/index buffers only when mesh generation changes.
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
                label: Some("pcb_import board3d vertices"),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pcb_import board3d indices"),
                contents: bytemuck::cast_slice(idxs),
                usage: wgpu::BufferUsages::INDEX,
            });
            entry.buffers = Some(MeshBuffers {
                vertex,
                index,
                opaque_count: self.mesh.opaque_index_count,
                translucent_range: self.mesh.translucent_range(),
            });
            entry.mesh_gen = self.frame.mesh_gen;
            entry.last_frame = None;
        }

        // Skip GPU render when camera, mesh, size, and background are unchanged.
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
                label: Some("pcb_import board3d pass"),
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
            pass.set_bind_group(0, &entry.globals_bind, &[]);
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
        render_pass.set_pipeline(&res.blit);
        render_pass.set_bind_group(0, &target.blit_bind, &[]);
        render_pass.draw(0..3, 0..1);
    }
}
