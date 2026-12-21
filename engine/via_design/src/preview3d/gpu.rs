//! The preview's GPU side: pipelines installed once per app with egui's own target format, a
//! cached entry per widget, and a paint callback that renders offscreen (depth, 4x MSAA) only
//! when the mesh, camera, size or background changed, then copies the image into the widget.

use gpu_common::memory::TrackedDevice as _;
use std::{collections::HashMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;

use super::mesh::{CpuMesh, CutPrimitive, Vertex};

const OFFSCREEN: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;

const BLIT: &str = r"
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
    pub light: [f32; 4],
    /// Dielectric, planes, pour, unused.
    pub opacity: [f32; 4],
    /// Mask of the groups in focus (0: no focus), the opacity of everything else, and the only
    /// layer in focus plus one (0: any), and the opacity of the see-through solids out of focus.
    pub focus: [f32; 4],
}

/// What one frame of a widget draws. Equal frames reuse the last image.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameKey {
    pub generation: u64,
    pub size: [u32; 2],
    pub globals: Globals,
    /// See-through ranges of the mesh, far to near.
    pub order: Vec<usize>,
    pub clear: [f32; 4],
}

/// The paint callback of one widget's frame.
pub(crate) struct Frame {
    pub id: u64,
    pub mesh: Arc<CpuMesh>,
    pub key: FrameKey,
}

struct MeshBuffers {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    bind: wgpu::BindGroup,
    opaque_index_count: u32,
    translucent: Vec<(u32, u32)>,
}

struct Target {
    size: [u32; 2],
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    resolved: wgpu::TextureView,
    blit: wgpu::BindGroup,
}

struct Entry {
    globals: wgpu::Buffer,
    generation: Option<u64>,
    mesh: Option<MeshBuffers>,
    target: Option<Target>,
    last: Option<FrameKey>,
    renders: u64,
}

/// Installed into egui's callback resources by [`super::install`].
pub(crate) struct Renderer {
    opaque: wgpu::RenderPipeline,
    back_faces: wgpu::RenderPipeline,
    front_faces: wgpu::RenderPipeline,
    /// Solid copper out of focus, faint.
    ghost: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    blit: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    entries: HashMap<u64, Entry>,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("via preview"),
            source: wgpu::ShaderSource::Wgsl(include_str!("preview.wgsl").into()),
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("via preview"),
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
                storage(1),
                storage(2),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("via preview"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 3 => Uint32x2, 4 => Uint32
            ],
        };
        let pipeline = |label, cull: Option<wgpu::Face>, see_through: bool, fragment: &str| {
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
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OFFSCREEN,
                        blend: see_through.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(!see_through),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        // Copper is drawn from both sides: a cut can open a solid up to its inside.
        let opaque = pipeline("via preview opaque", None, false, "fs_main");
        let back_faces = pipeline("via preview back faces", Some(wgpu::Face::Front), true, "fs_main");
        let front_faces = pipeline("via preview front faces", Some(wgpu::Face::Back), true, "fs_main");
        let ghost = pipeline("via preview ghost", Some(wgpu::Face::Back), true, "fs_ghost");

        let blit_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("via preview blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("via preview blit"),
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
        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("via preview blit"),
            bind_group_layouts: &[Some(&blit_layout)],
            immediate_size: 0,
        });
        let blit = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("via preview blit"),
            layout: Some(&blit_pipeline_layout),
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
            back_faces,
            front_faces,
            ghost,
            layout,
            blit,
            blit_layout,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor::default()),
            entries: HashMap::new(),
        }
    }

    /// How many times widget `id` has rendered its image.
    pub fn renders(&self, id: u64) -> Option<u64> {
        self.entries.get(&id).map(|e| e.renders)
    }

    /// Forgets widget `id`'s buffers and textures.
    pub fn forget(&mut self, id: u64) {
        self.entries.remove(&id);
    }

    fn upload(&self, device: &wgpu::Device, globals: &wgpu::Buffer, mesh: &CpuMesh) -> MeshBuffers {
        let init = |label, contents: &[u8], usage| {
            device.tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        // Storage buffers can't be empty.
        let cuts: &[CutPrimitive] = if mesh.cuts.is_empty() { &[CutPrimitive { a: [0.0; 4], b: [0.0; 4] }] } else { &mesh.cuts };
        let lists: &[u32] = if mesh.cut_lists.is_empty() { &[0] } else { &mesh.cut_lists };
        let cuts = init("via preview cuts", bytemuck::cast_slice(cuts), wgpu::BufferUsages::STORAGE);
        let lists = init("via preview cut lists", bytemuck::cast_slice(lists), wgpu::BufferUsages::STORAGE);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("via preview"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cuts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lists.as_entire_binding() },
            ],
        });
        let vertices: &[Vertex] = if mesh.vertices.is_empty() { &[Vertex::zeroed()] } else { &mesh.vertices };
        let indices: &[u32] = if mesh.indices.is_empty() { &[0] } else { &mesh.indices };
        MeshBuffers {
            vertex: init("via preview vertices", bytemuck::cast_slice(vertices), wgpu::BufferUsages::VERTEX),
            index: init("via preview indices", bytemuck::cast_slice(indices), wgpu::BufferUsages::INDEX),
            bind,
            opaque_index_count: mesh.opaque_index_count,
            translucent: mesh.translucent.iter().map(|t| (t.first_index, t.index_count)).collect(),
        }
    }

    fn target(&self, device: &wgpu::Device, size: [u32; 2]) -> Target {
        let texture = |format, samples, usage| {
            device
                .tracked_texture(&wgpu::TextureDescriptor {
                    label: Some("via preview"),
                    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let resolved = texture(OFFSCREEN, 1, attachment | wgpu::TextureUsages::TEXTURE_BINDING);
        let blit = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("via preview blit"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolved) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        Target {
            size,
            msaa: texture(OFFSCREEN, SAMPLES, attachment),
            depth: texture(DEPTH, SAMPLES, attachment),
            resolved,
            blit,
        }
    }
}

impl egui_wgpu::CallbackTrait for Frame {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(renderer) = resources.get_mut::<Renderer>() else {
            return Vec::new();
        };
        let mut entry = renderer.entries.remove(&self.id).unwrap_or_else(|| Entry {
            globals: device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some("via preview globals"),
                size: std::mem::size_of::<Globals>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            generation: None,
            mesh: None,
            target: None,
            last: None,
            renders: 0,
        });
        if entry.last.as_ref() != Some(&self.key) {
            if entry.generation != Some(self.key.generation) {
                entry.mesh = Some(renderer.upload(device, &entry.globals, &self.mesh));
                entry.generation = Some(self.key.generation);
            }
            if entry.target.as_ref().is_none_or(|t| t.size != self.key.size) {
                entry.target = Some(renderer.target(device, self.key.size));
            }
            queue.write_buffer(&entry.globals, 0, bytemuck::bytes_of(&self.key.globals));
            if let (Some(mesh), Some(target)) = (&entry.mesh, &entry.target) {
                draw(renderer, encoder, mesh, target, &self.key);
                entry.renders += 1;
            }
            entry.last = Some(self.key.clone());
        }
        renderer.entries.insert(self.id, entry);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(renderer) = resources.get::<Renderer>() else { return };
        let Some(target) = renderer.entries.get(&self.id).and_then(|e| e.target.as_ref()) else {
            return;
        };
        pass.set_pipeline(&renderer.blit);
        pass.set_bind_group(0, &target.blit, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn draw(
    renderer: &Renderer,
    encoder: &mut wgpu::CommandEncoder,
    mesh: &MeshBuffers,
    target: &Target,
    key: &FrameKey,
) {
    let [r, g, b, a] = key.clear.map(f64::from);
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("via preview"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &target.msaa,
            resolve_target: Some(&target.resolved),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                store: wgpu::StoreOp::Discard,
            },
            depth_slice: None,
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
    pass.set_bind_group(0, &mesh.bind, &[]);
    pass.set_vertex_buffer(0, mesh.vertex.slice(..));
    pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
    if mesh.opaque_index_count > 0 {
        pass.set_pipeline(&renderer.opaque);
        pass.draw_indexed(0..mesh.opaque_index_count, 0, 0..1);
        if key.globals.focus[0] != 0.0 {
            // Out-of-focus copper, faint, before the sheets that tint it.
            pass.set_pipeline(&renderer.ghost);
            pass.draw_indexed(0..mesh.opaque_index_count, 0, 0..1);
        }
    }
    // Each see-through slab far to near, its far side before its near side.
    for &k in &key.order {
        let Some(&(first, count)) = mesh.translucent.get(k) else { continue };
        for pipeline in [&renderer.back_faces, &renderer.front_faces] {
            pass.set_pipeline(pipeline);
            pass.draw_indexed(first..first + count, 0, 0..1);
        }
    }
}
