//! Debug gizmos for 3D views: a CPU-side list of world-space line segments (boxes, arrows,
//! crosses) built per frame, which [`ShaderGizmoLines`] draws into a pass with a depth buffer.

use cgmath::{InnerSpace, Vector3};

pub use crate::shaders::shader_gizmo_lines::{GizmoStyle, ShaderGizmoLines};
use crate::shaders::shader_gizmo_lines::GizmoSegment;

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
