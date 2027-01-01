//! Unified 3D orbit camera shared across all composable render layers (`VolumeLayer`,
//! `Slice3DLayer`, `Lobe3DLayer`, `OverlayLayer`) and the interactive `SceneViewport`.

use cgmath::{InnerSpace, Matrix4, Vector3};
use gpu_common::primitives::Axis3D;

/// A standard direction to view the scene from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraView {
    /// The default three-quarter view.
    Iso,
    /// Looking straight down an axis, from its positive side towards the scene centre.
    Axis(Axis3D),
}

impl CameraView {
    pub fn label(self) -> &'static str {
        match self {
            CameraView::Iso => "Iso",
            CameraView::Axis(Axis3D::X) => "X",
            CameraView::Axis(Axis3D::Y) => "Y",
            CameraView::Axis(Axis3D::Z) => "Z",
        }
    }
}

/// Shared 3D orbit camera in grid-cell coordinates (`[0..nx] × [0..ny] × [0..nz]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3D {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_deg: f32,
    /// Visual-only axis expansion `[sx, sy, sz]` (default `[1.0, 1.0, 1.0]`). Stretches all 3D
    /// layers consistently without altering physics or meshing.
    ///
    /// @design(pcb_visualisation#visual-axis-scaling)
    pub axis_scale: [f32; 3],
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            yaw: 0.7,
            pitch: 0.45,
            distance: 50.0,
            fov_deg: 45.0,
            axis_scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Camera3D {
    /// Fits the camera to look at the center of a `[0..nx] × [0..ny] × [0..nz]` grid.
    pub fn fit_to_grid(grid_size: Vector3<usize>) -> Self {
        let mut cam = Self::default();
        cam.fit_in_place(grid_size);
        cam
    }

    /// Updates `target` and `distance` to frame `grid_size` while keeping `yaw`/`pitch`/`fov_deg`.
    pub fn fit_in_place(&mut self, grid_size: Vector3<usize>) {
        let extent = Vector3::new(grid_size.x as f32, grid_size.y as f32, grid_size.z as f32);
        let t = extent * 0.5;
        self.target = [t.x, t.y, t.z];
        self.distance = (extent.magnitude() * 1.4).max(1.0);
    }

    /// Fits the camera to a physical bounding box `[bounds_min, bounds_max]` using the canonical
    /// normalized physical coordinate frame (longest axis scaled to `10.0`, origin at `bounds_min`).
    pub fn fit_to_physical_bounds(bounds_min: Vector3<f32>, bounds_max: Vector3<f32>) -> Self {
        let mut cam = Self::default();
        let (extent, _) = physical_extent_and_scale(bounds_min, bounds_max);
        let t = extent * 0.5;
        cam.target = [t.x, t.y, t.z];
        cam.distance = (extent.magnitude() * 1.4).max(1.0);
        cam
    }

    /// Returns `(position_phys, forward, right, up)` in physical world coordinates (meters)
    /// corresponding to this camera orbiting the normalized physical box `[bounds_min, bounds_max]`.
    pub fn basis_physical(
        &self,
        bounds_min: Vector3<f32>,
        bounds_max: Vector3<f32>,
    ) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let (_, scale) = physical_extent_and_scale(bounds_min, bounds_max);
        let (pos_norm, forward, right, up) = self.basis();
        let pos_phys = bounds_min + pos_norm / scale;
        (pos_phys, forward, right, up)
    }

    /// Clamped positive visual axis scale `[sx, sy, sz]`.
    pub fn safe_axis_scale(&self) -> [f32; 3] {
        [
            self.axis_scale[0].clamp(0.1, 50.0),
            self.axis_scale[1].clamp(0.1, 50.0),
            self.axis_scale[2].clamp(0.1, 50.0),
        ]
    }

    /// The camera as a pinhole in physical coordinates for a viewport of `aspect`, with a depth
    /// range that encloses `[bounds_min, bounds_max]` from the current position (including
    /// [`Self::axis_scale`]).
    ///
    /// @design(pcb_visualisation#tight-near-plane-translucent-hardware-bias)
    pub fn physical_view(
        &self,
        bounds_min: Vector3<f32>,
        bounds_max: Vector3<f32>,
        aspect: f32,
    ) -> PhysicalView {
        let s = self.safe_axis_scale();
        let scale_v = |v: Vector3<f32>| Vector3::new(v.x * s[0], v.y * s[1], v.z * s[2]);
        let s_min = scale_v(bounds_min);
        let s_max = scale_v(bounds_max);
        let (position, forward, right, up) = self.basis_physical(s_min, s_max);
        let center = (s_min + s_max) * 0.5;
        let radius = (s_max - s_min).magnitude().max(1e-12);
        // Generous far margin so gizmos just outside the scene box are not clipped, paired with a
        // tighter near plane (`~2e-3 * far` at normal orbit, relaxing toward `1e-4 * far` when
        // zoomed right in) so `Depth32Float` retains ~20× more precision across the scene.
        let dist = (center - position).dot(forward).max(0.0);
        let far = dist + 2.0 * radius;
        let near = (dist * 0.02).clamp(far * 1e-4, far * 2e-3);
        PhysicalView {
            position,
            forward,
            right,
            up,
            tan_half_fov: (0.5 * self.fov_rad()).tan(),
            aspect: aspect.max(1e-3),
            near,
            far,
            axis_scale: s,
        }
    }

    /// Positions the camera head-on perpendicular to an axis-aligned slice plane so the slice
    /// fills the viewport (orthographic-equivalent projection for a flat quad).
    pub fn fit_slice(
        grid_size: Vector3<usize>,
        slice_axis: Axis3D,
        slice_index: usize,
        aspect: f32,
        fov_deg: f32,
    ) -> Self {
        let (nx, ny, nz) = (grid_size.x as f32, grid_size.y as f32, grid_size.z as f32);
        let (target, span_u, span_v, yaw, pitch) = match slice_axis {
            Axis3D::X => {
                let s = (slice_index.min(grid_size.x.saturating_sub(1)) as f32) + 0.5;
                ([s, ny * 0.5, nz * 0.5], nz, ny, std::f32::consts::FRAC_PI_2, 0.0)
            }
            Axis3D::Y => {
                let s = (slice_index.min(grid_size.y.saturating_sub(1)) as f32) + 0.5;
                ([nx * 0.5, s, nz * 0.5], nx, nz, 0.0, std::f32::consts::FRAC_PI_2)
            }
            Axis3D::Z => {
                let s = (slice_index.min(grid_size.z.saturating_sub(1)) as f32) + 0.5;
                ([nx * 0.5, ny * 0.5, s], nx, ny, 0.0, 0.0)
            }
        };
        let fov_rad = fov_deg.clamp(10.0, 140.0).to_radians();
        let tan_half = (0.5 * fov_rad).tan().max(1e-4);
        let aspect = aspect.max(1e-3);
        let dist_v = (0.5 * span_v) / tan_half;
        let dist_u = (0.5 * span_u) / (tan_half * aspect);
        let distance = dist_v.max(dist_u).max(0.5) * 1.04;
        Self {
            target,
            yaw,
            pitch,
            distance,
            fov_deg,
            axis_scale: [1.0, 1.0, 1.0],
        }
    }

    /// Sets `target`, `distance`, `yaw`, and `pitch` so the camera sits at `position` looking at
    /// `target`. Returns `false` if `position` and `target` coincide.
    pub fn look_at(&mut self, position: [f32; 3], target: [f32; 3]) -> bool {
        let dx = position[0] - target[0];
        let dy = position[1] - target[1];
        let dz = position[2] - target[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist < 1e-6 {
            return false;
        }
        self.target = target;
        self.distance = dist;
        self.pitch = (dy / dist)
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        self.yaw = dx.atan2(dz);
        true
    }

    pub fn fov_rad(&self) -> f32 {
        self.fov_deg.clamp(10.0, 140.0).to_radians()
    }

    pub fn target_vec(&self) -> Vector3<f32> {
        Vector3::new(self.target[0], self.target[1], self.target[2])
    }

    /// Returns `(position, forward, right, up)` matching `shader_volume_render.wgsl` and
    /// `VolumeProjection3D` exactly, including pole-safe `±Y` views (`|pitch| == π/2`).
    pub fn basis(&self) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let target = self.target_vec();
        let distance = self.distance.clamp(0.1, 1e5);
        let pitch = self
            .pitch
            .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        let horizontal = pitch.cos();
        let offset = Vector3::new(
            distance * horizontal * self.yaw.sin(),
            distance * pitch.sin(),
            distance * horizontal * self.yaw.cos(),
        );
        let position = target + offset;
        let forward = (target - position).normalize();
        // Smooth pole handling when looking straight along ±Y (e.g., head-on XZ slice),
        // matching the continuous limit as |pitch| -> π/2 without a 180° roll flip.
        let world_up = if forward.y.abs() > 0.999 {
            Vector3::new(self.yaw.sin(), 0.0, self.yaw.cos()) * forward.y.signum()
        } else {
            Vector3::unit_y()
        };
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        (position, forward, right, up)
    }

    /// Builds a WebGPU (`z` in `[0, 1]`) view-projection matrix that matches the volume
    /// raymarcher's exact `(position, forward, right, up, fov, aspect)` ray formulation.
    pub fn view_proj(&self, aspect: f32, near: f32, far: f32) -> Matrix4<f32> {
        let (position, forward, right, up) = self.basis();
        view_proj_from_basis(position, forward, right, up, self.fov_rad(), aspect, near..far)
    }

    /// Builds a `VolumeProjection3D` for `egui` 2D-projected overlays on `rect`.
    pub fn overlay_projection(&self, rect: egui::Rect) -> crate::overlays::VolumeProjection3D {
        let (position, forward, right, up) = self.basis();
        let aspect_ratio = (rect.width() / rect.height().max(1.0)).max(1e-3);
        crate::overlays::VolumeProjection3D {
            rect,
            position,
            forward,
            right,
            up,
            aspect_ratio,
            tan_half_fov: (0.5 * self.fov_rad()).tan(),
            frame: crate::frame::WorldFrame::Cells,
            axis_scale: self.safe_axis_scale(),
        }
    }

    /// Turns the camera to a standard view, keeping `target` and `distance`.
    pub fn snap_to(&mut self, view: CameraView) {
        match view {
            CameraView::Iso => self.set_preset_iso(),
            CameraView::Axis(Axis3D::X) => self.set_preset_yz(),
            CameraView::Axis(Axis3D::Y) => self.set_preset_xz(),
            CameraView::Axis(Axis3D::Z) => self.set_preset_top_z(),
        }
    }

    /// Quick camera presets preserving `target` and `distance`.
    pub fn set_preset_iso(&mut self) {
        self.yaw = 0.7;
        self.pitch = 0.45;
    }

    pub fn set_preset_top_z(&mut self) {
        self.yaw = 0.0;
        self.pitch = 0.0;
    }

    pub fn set_preset_xz(&mut self) {
        self.yaw = 0.0;
        self.pitch = std::f32::consts::FRAC_PI_2;
    }

    pub fn set_preset_yz(&mut self) {
        self.yaw = std::f32::consts::FRAC_PI_2;
        self.pitch = 0.0;
    }

    /// Snaps the camera to look from a signed world axis (`±X`, `±Y`, `±Z`) towards `target`,
    /// preserving `target` and `distance`.
    pub fn snap_to_triad(&mut self, axis: crate::viewport_3d::TriadAxis) {
        use crate::viewport_3d::TriadAxis;
        match axis {
            TriadAxis::PosX => {
                self.yaw = std::f32::consts::FRAC_PI_2;
                self.pitch = 0.0;
            }
            TriadAxis::NegX => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 0.0;
            }
            TriadAxis::PosY => {
                self.yaw = 0.0;
                self.pitch = std::f32::consts::FRAC_PI_2;
            }
            TriadAxis::NegY => {
                self.yaw = 0.0;
                self.pitch = -std::f32::consts::FRAC_PI_2;
            }
            TriadAxis::PosZ => {
                self.yaw = 0.0;
                self.pitch = 0.0;
            }
            TriadAxis::NegZ => {
                self.yaw = std::f32::consts::PI;
                self.pitch = 0.0;
            }
        }
    }
}

/// A pinhole camera in physical coordinates (metres), shared by the raymarched views, the gizmo
/// renderer, and CPU picking so rays, projections, and depth values agree exactly.
///
/// Rays follow the raymarch shaders: `dir = normalize(forward + right * ndc.x * aspect * tan +
/// up * ndc.y * tan)` with `ndc` in `[-1, 1]` and `y` up. Depth is standard WebGPU perspective
/// depth in `[0, 1]` of the view-space distance along `forward`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalView {
    pub position: Vector3<f32>,
    pub forward: Vector3<f32>,
    pub right: Vector3<f32>,
    pub up: Vector3<f32>,
    pub tan_half_fov: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
    /// Visual-only axis expansion `[sx, sy, sz]`; `position` and `(forward, right, up)` live in
    /// the scaled space `p' = p * axis_scale`.
    pub axis_scale: [f32; 3],
}

impl PhysicalView {
    /// The unit ray in unscaled physical world coordinates through normalised device coordinates
    /// `ndc` (`y` up).
    pub fn ray(&self, ndc: [f32; 2]) -> (Vector3<f32>, Vector3<f32>) {
        let dir_scaled = self.forward
            + self.right * (ndc[0] * self.aspect * self.tan_half_fov)
            + self.up * (ndc[1] * self.tan_half_fov);
        let s = self.axis_scale;
        let origin = Vector3::new(
            self.position.x / s[0],
            self.position.y / s[1],
            self.position.z / s[2],
        );
        let dir = Vector3::new(
            dir_scaled.x / s[0],
            dir_scaled.y / s[1],
            dir_scaled.z / s[2],
        )
        .normalize();
        (origin, dir)
    }

    /// The ray through a point of the viewport `rect` (`y` down, as in egui).
    pub fn ray_at(&self, rect: egui::Rect, pos: egui::Pos2) -> (Vector3<f32>, Vector3<f32>) {
        let u = (pos.x - rect.left()) / rect.width().max(1.0);
        let v = (pos.y - rect.top()) / rect.height().max(1.0);
        self.ray([2.0 * u - 1.0, 1.0 - 2.0 * v])
    }

    /// View-space distance of unscaled world point `p` along `forward`.
    pub fn view_z(&self, p: Vector3<f32>) -> f32 {
        let s = self.axis_scale;
        let ps = Vector3::new(p.x * s[0], p.y * s[1], p.z * s[2]);
        (ps - self.position).dot(self.forward)
    }

    /// Perspective depth in `[0, 1]` for a view-space distance (`1` behind the camera).
    pub fn depth(&self, view_z: f32) -> f32 {
        if view_z <= 0.0 || self.far <= self.near {
            return 1.0;
        }
        (self.far * (view_z - self.near) / (view_z * (self.far - self.near))).clamp(0.0, 1.0)
    }

    /// `(ndc, depth)` of unscaled world point `p`, or `None` if it is behind the near plane.
    pub fn project(&self, p: Vector3<f32>) -> Option<([f32; 2], f32)> {
        let s = self.axis_scale;
        let ps = Vector3::new(p.x * s[0], p.y * s[1], p.z * s[2]);
        let d = ps - self.position;
        let vz = d.dot(self.forward);
        if vz < self.near {
            return None;
        }
        let x = d.dot(self.right) / (vz * self.aspect * self.tan_half_fov);
        let y = d.dot(self.up) / (vz * self.tan_half_fov);
        Some(([x, y], self.depth(vz)))
    }

    /// Screen position of `p` in `rect` (`y` down), or `None` if behind the camera.
    pub fn project_to_rect(&self, rect: egui::Rect, p: Vector3<f32>) -> Option<egui::Pos2> {
        let ([x, y], _) = self.project(p)?;
        Some(egui::pos2(
            rect.left() + (x + 1.0) * 0.5 * rect.width(),
            rect.top() + (1.0 - y) * 0.5 * rect.height(),
        ))
    }

    /// Clip-space view-projection matrix (WebGPU depth) equal to [`project`](Self::project).
    pub fn view_proj(&self) -> Matrix4<f32> {
        let s = self.axis_scale;
        let vp = view_proj_from_basis(
            self.position,
            self.forward,
            self.right,
            self.up,
            2.0 * self.tan_half_fov.atan(),
            self.aspect,
            self.near..self.far,
        );
        vp * Matrix4::from_nonuniform_scale(s[0], s[1], s[2])
    }
}

/// Builds a WebGPU (`z` in `[0, 1]`) view-projection matrix matching `shader_volume_render.wgsl`'s
/// exact `(position, forward, right, up, fov_y_rad, aspect)` ray camera.
pub fn view_proj_from_basis(
    position: Vector3<f32>,
    forward: Vector3<f32>,
    right: Vector3<f32>,
    up: Vector3<f32>,
    fov_y_rad: f32,
    aspect: f32,
    depth: std::ops::Range<f32>,
) -> Matrix4<f32> {
    let (near, far) = (depth.start, depth.end);
    let view = Matrix4::new(
        right.x, up.x, forward.x, 0.0,
        right.y, up.y, forward.y, 0.0,
        right.z, up.z, forward.z, 0.0,
        -right.dot(position), -up.dot(position), -forward.dot(position), 1.0,
    );
    let inv_tan = 1.0 / (0.5 * fov_y_rad).tan();
    let fx = inv_tan / aspect.max(1e-3);
    let fy = inv_tan;
    let a = far / (far - near);
    let b = -(far * near) / (far - near);
    let proj = Matrix4::new(
        fx, 0.0, 0.0, 0.0,
        0.0, fy, 0.0, 0.0,
        0.0, 0.0, a, 1.0,
        0.0, 0.0, b, 0.0,
    );
    proj * view
}

/// Maps a physical bounding box `[bounds_min, bounds_max]` into a well-conditioned camera space
/// where the longest physical axis has length `10.0`, preserving exact physical aspect ratios.
/// Returns `(normalized_extent, scale)` where `pos_norm = (pos_phys - bounds_min) * scale`.
pub fn physical_extent_and_scale(
    bounds_min: Vector3<f32>,
    bounds_max: Vector3<f32>,
) -> (Vector3<f32>, f32) {
    let size = bounds_max - bounds_min;
    let max_dim = size.x.max(size.y).max(size.z).max(1e-12);
    let scale = 10.0 / max_dim;
    (size * scale, scale)
}

#[cfg(test)]
mod physical_view_tests {
    use super::*;

    #[test]
    fn ray_project_and_view_proj_agree() {
        let cam = Camera3D {
            yaw: 0.9,
            pitch: 0.3,
            ..Camera3D::fit_to_physical_bounds(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.02, 0.01, 0.005))
        };
        let view = cam.physical_view(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.02, 0.01, 0.005), 1.6);
        assert!(view.near > 0.0 && view.near < view.far);
        for ndc in [[0.0f32, 0.0], [0.7, -0.4], [-0.9, 0.8]] {
            let (o, d) = view.ray(ndc);
            let p = o + d * (0.6 * view.far);
            let (back, depth) = view.project(p).unwrap();
            assert!((back[0] - ndc[0]).abs() < 1e-4 && (back[1] - ndc[1]).abs() < 1e-4);
            let clip = view.view_proj() * p.extend(1.0);
            assert!((clip.x / clip.w - ndc[0]).abs() < 1e-4);
            assert!((clip.y / clip.w - ndc[1]).abs() < 1e-4);
            assert!((clip.z / clip.w - depth).abs() < 1e-5, "{} vs {depth}", clip.z / clip.w);
        }
        // Depth increases with distance and the far plane maps to 1.
        assert!(view.depth(view.near * 2.0) < view.depth(view.far * 0.5));
        assert!((view.depth(view.far) - 1.0).abs() < 1e-6);
        assert!(view.project(view.position - view.forward).is_none());
    }

    #[test]
    fn ray_project_and_view_proj_agree_with_nonuniform_axis_scale() {
        let cam = Camera3D {
            yaw: 0.75,
            pitch: 0.42,
            axis_scale: [1.0, 1.0, 4.0],
            ..Camera3D::fit_to_physical_bounds(
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(0.02, 0.01, 0.0016),
            )
        };
        let view = cam.physical_view(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.02, 0.01, 0.0016),
            1.6,
        );
        for ndc in [[0.0f32, 0.0], [0.6, -0.35], [-0.75, 0.55]] {
            let (o, d) = view.ray(ndc);
            let p = o + d * (0.25 * view.far);
            let (back, depth) = view.project(p).unwrap();
            assert!((back[0] - ndc[0]).abs() < 1e-4 && (back[1] - ndc[1]).abs() < 1e-4);
            let clip = view.view_proj() * p.extend(1.0);
            assert!((clip.x / clip.w - ndc[0]).abs() < 1e-4);
            assert!((clip.y / clip.w - ndc[1]).abs() < 1e-4);
            assert!((clip.z / clip.w - depth).abs() < 1e-5);
        }
    }

    #[test]
    fn axis_views_look_straight_down_their_axis() {
        let mut cam = Camera3D::default();
        for (axis, expected) in [
            (Axis3D::X, Vector3::new(-1.0, 0.0, 0.0)),
            (Axis3D::Y, Vector3::new(0.0, -1.0, 0.0)),
            (Axis3D::Z, Vector3::new(0.0, 0.0, -1.0)),
        ] {
            cam.snap_to(CameraView::Axis(axis));
            let (_, forward, _, _) = cam.basis();
            assert!((forward - expected).magnitude() < 1e-5, "{axis:?}: {forward:?}");
        }
        cam.snap_to(CameraView::Iso);
        assert_eq!((cam.yaw, cam.pitch), (0.7, 0.45));
    }
}
