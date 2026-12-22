//! Depth-tested 3D gizmo line layer (`GizmoLayer`).
//!
//! Draws world-space [`GizmoSegment`]s (selection boxes, grid planes, grading rulers, circuit
//! glyphs) against the depth the geometry layers wrote, dimming the parts they hide. It only
//! draws inside a [`super::SceneComposer`] in the metres frame, which provides the depth buffer.

use cgmath::Vector3;
use gpu_common::GpuStream;

use crate::{
    camera::Camera3D,
    frame::WorldFrame,
    shaders::shader_gizmo_lines::{GizmoSegment, GizmoStyle, ShaderGizmoLines},
    ui::theme::ViewportPalette,
};

/// World-space line gizmos, in metres.
pub struct GizmoLayer {
    pub visible: bool,
    pub opacity: f32,
    pub camera: Camera3D,
    pub frame: WorldFrame,
    pub segments: Vec<GizmoSegment>,
    pub style: GizmoStyle,
    /// Darkens the segment colours on a light scene (synced by [`super::SceneComposer`]).
    pub viewport: ViewportPalette,
    pub sample_count: u32,
    gpu: Option<ShaderGizmoLines>,
    /// `segments` with their alpha scaled by `opacity`, as last uploaded.
    faded: Vec<GizmoSegment>,
}

impl Default for GizmoLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 1.0,
            camera: Camera3D::default(),
            frame: WorldFrame::Cells,
            segments: Vec::new(),
            style: GizmoStyle::default(),
            viewport: ViewportPalette::DARK,
            sample_count: 1,
            gpu: None,
            faded: Vec::new(),
        }
    }
}

impl GizmoLayer {
    /// Records the gizmos into `target_view`, testing against `depth_view` (a
    /// [`crate::shaders::VIEW_DEPTH_FORMAT`] texture of the same size).
    pub fn encode_with_depth(
        &mut self,
        stream: &GpuStream,
        grid_size: Vector3<usize>,
        target_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        spec: ec_fdtd_3d::TextureSpec,
    ) {
        if !self.visible || self.opacity <= 1e-4 || self.segments.is_empty() {
            return;
        }
        let size = [spec.width.max(1), spec.height.max(1)];
        let aspect = size[0] as f32 / size[1] as f32;
        let Some(view) = self.frame.physical_view(&self.camera, grid_size, aspect) else {
            return;
        };
        let device = stream.device();
        let sample_count = self.sample_count.max(1);
        let gpu = self.gpu.get_or_insert_with(|| {
            ShaderGizmoLines::new_with_samples(device.clone(), spec.format, sample_count)
        });
        if gpu.target_format() != spec.format || gpu.sample_count() != sample_count {
            *gpu = ShaderGizmoLines::new_with_samples(device.clone(), spec.format, sample_count);
        }
        let alpha = self.opacity.clamp(0.0, 1.0);
        self.faded.clear();
        self.faded.extend(self.segments.iter().map(|s| {
            let mut s = *s;
            s.color = self.viewport.ink(s.color);
            s.color[3] *= alpha;
            s
        }));
        gpu.prepare(stream.queue(), &view, size, &self.faded, self.style);
        stream.with_encoder(|encoder| {
            let mut pass = begin_depth_pass(encoder, "gizmo_layer:pass", target_view, depth_view);
            gpu.draw(&mut pass);
        });
    }
}

/// A pass that blends over `target_view` and loads and keeps `depth_view`, for the layers that
/// draw against the composer's shared depth.
pub(super) fn begin_depth_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    target_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}
