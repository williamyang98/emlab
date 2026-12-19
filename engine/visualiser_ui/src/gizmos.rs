//! Debug gizmos for 3D views: a CPU-side list of world-space line segments (boxes, arrows,
//! crosses) built per frame, plus an offscreen colour + depth target so raymarched layers and
//! gizmos depth-test against each other.
//!
//! The usual frame:
//! 1. [`ViewTarget::ensure`] to the viewport's pixel size,
//! 2. raymarch into it with a depth pipeline (`ShaderCsgRaymarch::with_depth` / `ShaderYeeDda::with_depth`),
//!    which writes each pixel's surface depth,
//! 3. draw a [`GizmoList`] with [`ShaderGizmoLines`] in the same pass (or a later one that loads
//!    the depth),
//! 4. blit the colour texture into the UI.

use cgmath::{InnerSpace, Vector3};
use gpu_common::memory::TrackedDevice as _;

pub use crate::shaders::shader_gizmo_lines::{GizmoStyle, ShaderGizmoLines};
use crate::shaders::{VIEW_DEPTH_FORMAT, shader_gizmo_lines::GizmoSegment};

/// Straight RGBA colour.
pub type Rgba = [f32; 4];

/// World-space line segments to draw this frame.
#[derive(Clone, Debug, Default)]
pub struct GizmoList {
    pub segments: Vec<GizmoSegment>,
}

impl GizmoList {
    pub fn clear(&mut self) {
        self.segments.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    pub fn line(&mut self, a: Vector3<f32>, b: Vector3<f32>, color: Rgba, width_px: f32) {
        self.segments.push(GizmoSegment {
            a: [a.x, a.y, a.z, width_px],
            b: [b.x, b.y, b.z, 0.0],
            color,
        });
    }

    /// The 12 edges of an axis-aligned box. Flat boxes (zero extent on an axis) draw as a
    /// rectangle, a line, or a point cross, without doubled edges.
    pub fn aabb(&mut self, min: Vector3<f32>, max: Vector3<f32>, color: Rgba, width_px: f32) {
        let flat = [min.x == max.x, min.y == max.y, min.z == max.z];
        if flat.iter().all(|&f| f) {
            let s = 0.0;
            self.cross(min, s, color, width_px);
            return;
        }
        let corner = |i: usize| {
            Vector3::new(
                if i & 1 != 0 { max.x } else { min.x },
                if i & 2 != 0 { max.y } else { min.y },
                if i & 4 != 0 { max.z } else { min.z },
            )
        };
        for i in 0..8usize {
            for (axis, bit) in [1usize, 2, 4].into_iter().enumerate() {
                // Each edge once, from its low corner; skip edges along flat axes (zero length)
                // and duplicates across flat axes (both corners coincide).
                if i & bit != 0 || flat[axis] {
                    continue;
                }
                let dup = (0..3).any(|other| other != axis && flat[other] && i & (1 << other) != 0);
                if dup {
                    continue;
                }
                self.line(corner(i), corner(i | bit), color, width_px);
            }
        }
    }

    /// An arrow from `from` to `to` with a 4-line head sized to `head` (a fraction of its length).
    pub fn arrow(
        &mut self,
        from: Vector3<f32>,
        to: Vector3<f32>,
        head: f32,
        color: Rgba,
        width_px: f32,
    ) {
        self.line(from, to, color, width_px);
        let d = to - from;
        let len = d.magnitude();
        if len <= 0.0 {
            return;
        }
        let dir = d / len;
        let helper = if dir.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let u = dir.cross(helper).normalize();
        let v = dir.cross(u);
        let h = len * head;
        let base = to - dir * h;
        for side in [u, -u, v, -v] {
            self.line(to, base + side * (0.4 * h), color, width_px);
        }
    }

    /// Three axis-aligned lines of half-length `half` through `p` (a point marker). With
    /// `half == 0` the lines are degenerate and render as a dot of `width_px`.
    pub fn cross(&mut self, p: Vector3<f32>, half: f32, color: Rgba, width_px: f32) {
        for axis in [Vector3::unit_x(), Vector3::unit_y(), Vector3::unit_z()] {
            self.line(p - axis * half, p + axis * half, color, width_px);
        }
    }
}

/// An offscreen colour texture plus a [`VIEW_DEPTH_FORMAT`] depth texture of one size, for
/// views that composite raymarched layers with depth-tested geometry, then blit to the UI.
pub struct ViewTarget {
    pub size: [u32; 2],
    pub color_format: wgpu::TextureFormat,
    pub color: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

impl ViewTarget {
    pub fn new(device: &wgpu::Device, size: [u32; 2], color_format: wgpu::TextureFormat) -> Self {
        let size = [size[0].max(1), size[1].max(1)];
        let extent = wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        };
        let color = device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("view_target:color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("view_target:depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        Self {
            size,
            color_format,
            color_view: color.create_view(&wgpu::TextureViewDescriptor::default()),
            color,
            depth_view: depth.create_view(&wgpu::TextureViewDescriptor::default()),
            depth,
        }
    }

    /// Recreates the textures if the size or format changed; returns whether it did (any bind
    /// groups on the colour view must then be rebuilt).
    pub fn ensure(
        this: &mut Option<Self>,
        device: &wgpu::Device,
        size: [u32; 2],
        color_format: wgpu::TextureFormat,
    ) -> bool {
        let size = [size[0].max(1), size[1].max(1)];
        let stale = this
            .as_ref()
            .is_none_or(|t| t.size != size || t.color_format != color_format);
        if stale {
            *this = Some(Self::new(device, size, color_format));
        }
        stale
    }

    /// Begins a pass that clears colour to `clear` and depth to the far plane.
    pub fn begin_pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("view_target:pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }
}
