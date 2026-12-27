//! The preview's GPU side: pipelines installed once per app with egui's own target format, a
//! cached entry per widget, and a paint callback that renders offscreen (depth, 4x MSAA) only
//! when the mesh, camera, size or background changed, then copies the image into the widget.

use gpu_common::memory::TrackedDevice as _;
use std::{collections::HashMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use visualiser_ui::viewport_3d::{
    MSAA_COLOR_FORMAT, MSAA_DEPTH_FORMAT, MSAA_SAMPLES, MsaaBlitPipeline, MsaaOffscreenTarget,
};

use super::mesh::{CpuMesh, CutPrimitive, Vertex};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub light: [f32; 4],
    /// Dielectric, planes, pour, solder mask.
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

struct Entry {
    globals: wgpu::Buffer,
    generation: Option<u64>,
    mesh: Option<MeshBuffers>,
    target: Option<MsaaOffscreenTarget>,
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
    blit: MsaaBlitPipeline,
    entries: HashMap<u64, Entry>,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("design preview"),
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
            label: Some("design preview"),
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
            label: Some("design preview"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 3 => Uint32x2, 4 => Uint32, 5 => Float32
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
                        format: MSAA_COLOR_FORMAT,
                        blend: see_through.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: MSAA_DEPTH_FORMAT,
                    depth_write_enabled: Some(!see_through),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: if see_through {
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
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        // Copper is drawn from both sides: a cut can open a solid up to its inside.
        let opaque = pipeline("design preview opaque", None, false, "fs_main");
        let back_faces = pipeline("design preview back faces", Some(wgpu::Face::Front), true, "fs_main");
        let front_faces = pipeline("design preview front faces", Some(wgpu::Face::Back), true, "fs_main");
        let ghost = pipeline("design preview ghost", Some(wgpu::Face::Back), true, "fs_ghost");
        let blit = MsaaBlitPipeline::new(device, target_format, "design preview blit");
        Self {
            opaque,
            back_faces,
            front_faces,
            ghost,
            layout,
            blit,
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
        let cuts = init("design preview cuts", bytemuck::cast_slice(cuts), wgpu::BufferUsages::STORAGE);
        let lists = init("design preview cut lists", bytemuck::cast_slice(lists), wgpu::BufferUsages::STORAGE);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("design preview"),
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
            vertex: init("design preview vertices", bytemuck::cast_slice(vertices), wgpu::BufferUsages::VERTEX),
            index: init("design preview indices", bytemuck::cast_slice(indices), wgpu::BufferUsages::INDEX),
            bind,
            opaque_index_count: mesh.opaque_index_count,
            translucent: mesh.translucent.iter().map(|t| (t.first_index, t.index_count)).collect(),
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
                label: Some("design preview globals"),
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
                entry.target = Some(renderer.blit.create_target(device, self.key.size, "design preview"));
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
        renderer.blit.blit(pass, target);
    }
}

fn draw(
    renderer: &Renderer,
    encoder: &mut wgpu::CommandEncoder,
    mesh: &MeshBuffers,
    target: &MsaaOffscreenTarget,
    key: &FrameKey,
) {
    let [r, g, b, a] = key.clear.map(f64::from);
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("design preview"),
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
