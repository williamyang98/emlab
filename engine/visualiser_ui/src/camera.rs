//! Unified 3D orbit camera shared across all composable render layers (`VolumeLayer`,
//! `Slice3DLayer`, `Lobe3DLayer`, `OverlayLayer`) and the interactive `SceneViewport`.

use cgmath::{InnerSpace, Matrix4, Vector3};
use gpu_common::primitives::Axis3D;

/// Shared 3D orbit camera in grid-cell coordinates (`[0..nx] × [0..ny] × [0..nz]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3D {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_deg: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            yaw: 0.7,
            pitch: 0.45,
            distance: 50.0,
            fov_deg: 45.0,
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
        view_proj_from_basis(position, forward, right, up, self.fov_rad(), aspect, near, far)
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
    near: f32,
    far: f32,
) -> Matrix4<f32> {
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
