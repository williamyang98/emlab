// @bindings(wgpu) shader_gizmo_lines
use gpu_common::memory::TrackedDevice as _;
use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

use super::VIEW_DEPTH_FORMAT;
use crate::camera::PhysicalView;

/// One gizmo line segment (instance of `shaders/shader_gizmo_lines.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GizmoSegment {
    /// `(x, y, z, width_px)` in metres.
    pub a: [f32; 4],
    /// `(x, y, z, 0)` in metres.
    pub b: [f32; 4],
    /// Straight (non-premultiplied) RGBA.
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Uniforms {
    pub view_proj: [[f32; 4]; 4],
    /// `(camera xyz, pull fraction toward the camera)`.
    pub camera: [f32; 4],
    /// `(viewport width px, height px, alpha_scale, min clip w)`.
    pub viewport: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Uniforms>() == 96);
const _: () = assert!(std::mem::size_of::<GizmoSegment>() == 48);

/// How gizmos are drawn against the view's depth buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GizmoStyle {
    /// Alpha multiplier for gizmo parts hidden behind geometry; `0` disables the X-ray pass.
    pub xray_alpha: f32,
    /// Fraction of the camera distance each vertex is pulled toward the camera, so lines lying
    /// on surfaces win the depth test.
    pub depth_pull: f32,
}

impl Default for GizmoStyle {
    fn default() -> Self {
        Self {
            xray_alpha: 0.3,
            depth_pull: 2e-3,
        }
    }
}

struct Pass {
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Draws [`GizmoSegment`]s into a pass that has a [`VIEW_DEPTH_FORMAT`] depth attachment
/// (read-only: gizmos never write depth).
pub struct ShaderGizmoLines {
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    sample_count: u32,
    visible: Pass,
    xray: Pass,
    instances: wgpu::Buffer,
    instance_count: u32,
    xray_enabled: bool,
}

impl ShaderGizmoLines {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self::new_with_samples(device, target_format, 1)
    }

    pub fn new_with_samples(
        device: wgpu::Device,
        target_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Self {
        let sample_count = sample_count.max(1);
        let label = "shader_gizmo_lines";
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::from(include_str!(
                "../../shaders/shader_gizmo_lines.wgsl"
            ))),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_gizmo_lines:bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_gizmo_lines:layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make_pass = |name: &str, compare: wgpu::CompareFunction| {
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{label}:{name}")),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("gizmo_vertex"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GizmoSegment>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x4, 1 => Float32x4, 2 => Float32x4
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: VIEW_DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("gizmo_fragment"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            let uniforms = device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}:{name}:uniforms")),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{label}:{name}:bg")),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                }],
            });
            Pass {
                pipeline,
                uniforms,
                bind_group,
            }
        };
        let visible = make_pass("visible", wgpu::CompareFunction::LessEqual);
        let xray = make_pass("xray", wgpu::CompareFunction::Greater);
        let instances = Self::instance_buffer(&device, 64);
        Self {
            device,
            target_format,
            sample_count,
            visible,
            xray,
            instances,
            instance_count: 0,
            xray_enabled: true,
        }
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    fn instance_buffer(device: &wgpu::Device, segments: usize) -> wgpu::Buffer {
        device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some("shader_gizmo_lines:instances"),
            size: (segments.max(1) * std::mem::size_of::<GizmoSegment>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Uploads `segments` and the camera for a `viewport_px`-sized target.
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        view: &PhysicalView,
        viewport_px: [u32; 2],
        segments: &[GizmoSegment],
        style: GizmoStyle,
    ) {
        let bytes: &[u8] = bytemuck::cast_slice(segments);
        if bytes.len() as u64 > self.instances.size() {
            self.instances =
                Self::instance_buffer(&self.device, segments.len().next_power_of_two());
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.instances, 0, bytes);
        }
        self.instance_count = segments.len() as u32;
        self.xray_enabled = style.xray_alpha > 0.0;

        let vp: [[f32; 4]; 4] = view.view_proj().into();
        let p = view.position;
        let w_min = view.near * 1.001;
        let mut u = Uniforms {
            view_proj: vp,
            camera: [p.x, p.y, p.z, style.depth_pull],
            viewport: [
                viewport_px[0].max(1) as f32,
                viewport_px[1].max(1) as f32,
                1.0,
                w_min,
            ],
        };
        queue.write_buffer(&self.visible.uniforms, 0, bytemuck::bytes_of(&u));
        u.viewport[2] = style.xray_alpha;
        queue.write_buffer(&self.xray.uniforms, 0, bytemuck::bytes_of(&u));
    }

    /// Records the X-ray pass (hidden parts, dimmed) then the visible pass.
    pub fn draw(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        if self.instance_count == 0 {
            return;
        }
        render_pass.set_vertex_buffer(0, self.instances.slice(..));
        let passes: &[&Pass] = if self.xray_enabled {
            &[&self.xray, &self.visible]
        } else {
            &[&self.visible]
        };
        for pass in passes {
            render_pass.set_pipeline(&pass.pipeline);
            render_pass.set_bind_group(0, &pass.bind_group, &[]);
            render_pass.draw(0..6, 0..self.instance_count);
        }
    }
}
