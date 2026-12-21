//! Interactive WebGPU 3D PCB preview widget (orbit camera + Z-stretch + cached vertex buffers).

pub mod gpu;
pub mod mesh;

use std::sync::Arc;

use cgmath::{Deg, Matrix4, Point3, Vector3, perspective};
use egui::{Sense, Vec2};

pub use gpu::install;
pub use mesh::{BoardMesh3d, CachedPolygon, Mesh3dOptions, build_board_mesh_3d};

use gpu::{Board3dCallback, FrameKey, Globals};

/// Interactive 3D orbit-camera preview state for a [`crate::PcbBoard`].
pub struct BoardPreview3d {
    widget_id: u64,
    yaw_rad: f32,
    pitch_rad: f32,
    distance_factor: f32,
    pan: [f32; 3],
    pub z_scale: f64,
    mesh_gen: u64,
    mesh: Arc<BoardMesh3d>,
    dirty: bool,
}

impl Default for BoardPreview3d {
    fn default() -> Self {
        Self::new()
    }
}

impl BoardPreview3d {
    pub fn new() -> Self {
        Self {
            widget_id: 0x5043_4233_4401, // "PCB3D\x01"
            yaw_rad: -0.65,
            pitch_rad: 0.62,
            distance_factor: 2.3,
            pan: [0.0; 3],
            z_scale: 4.0,
            mesh_gen: 1,
            mesh: Arc::new(BoardMesh3d::default()),
            dirty: true,
        }
    }

    /// Marks the 3D GPU mesh dirty so it will be rebuilt and re-uploaded on the next frame.
    pub fn invalidate(&mut self) {
        self.dirty = true;
    }

    pub fn set_iso(&mut self) {
        self.yaw_rad = -0.65;
        self.pitch_rad = 0.62;
        self.distance_factor = 2.3;
        self.pan = [0.0; 3];
    }

    pub fn set_top(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = 1.54;
        self.distance_factor = 2.2;
        self.pan = [0.0; 3];
    }

    pub fn set_front(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = 0.08;
        self.distance_factor = 2.3;
        self.pan = [0.0; 3];
    }

    pub fn set_side(&mut self) {
        self.yaw_rad = std::f32::consts::FRAC_PI_2;
        self.pitch_rad = 0.08;
        self.distance_factor = 2.3;
        self.pan = [0.0; 3];
    }

    /// Rebuilds the CPU mesh if dirty, then draws the interactive 3D GPU preview into `rect`.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        size: Vec2,
        board: &crate::PcbBoard,
        poly_cache: &[Vec<Option<CachedPolygon>>],
        opts: &Mesh3dOptions<'_>,
    ) {
        if self.dirty {
            self.mesh = Arc::new(build_board_mesh_3d(board, poly_cache, opts));
            self.mesh_gen = self.mesh_gen.wrapping_add(1);
            self.dirty = false;
        }

        let (rect, resp) = ui.allocate_exact_size(
            Vec2::new(size.x.max(200.0), size.y.max(160.0)),
            Sense::click_and_drag(),
        );

        // Orbit (primary drag), Pan (secondary/middle drag or Shift+drag), Zoom (scroll).
        if resp.dragged() {
            let d = resp.drag_delta();
            let shift = ui.input(|i| i.modifiers.shift);
            if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
                || shift
            {
                let pan_scale = self.mesh.radius_m * self.distance_factor * 0.002;
                let (sy, cy) = self.yaw_rad.sin_cos();
                let right = [cy, sy, 0.0];
                self.pan[0] -= d.x * pan_scale * right[0];
                self.pan[1] -= d.x * pan_scale * right[1];
                self.pan[2] += d.y * pan_scale;
            } else {
                self.yaw_rad -= d.x * 0.007;
                self.pitch_rad = (self.pitch_rad + d.y * 0.007).clamp(-1.54, 1.54);
            }
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                let factor = (1.0 - scroll * 0.002).clamp(0.6, 1.5);
                self.distance_factor = (self.distance_factor * factor).clamp(0.4, 10.0);
            }
        }

        let ppp = ui.ctx().pixels_per_point();
        let px_w = ((rect.width() * ppp).round() as u32).max(1);
        let px_h = ((rect.height() * ppp).round() as u32).max(1);
        let aspect = px_w as f32 / px_h as f32;

        let radius = self.mesh.radius_m.max(1e-3);
        let dist = radius * self.distance_factor;
        let (sp, cp) = self.pitch_rad.sin_cos();
        let (sy, cy) = self.yaw_rad.sin_cos();
        let target = Point3::new(self.pan[0], self.pan[1], self.pan[2]);
        let eye = Point3::new(
            target.x + dist * cp * sy,
            target.y - dist * cp * cy,
            target.z + dist * sp,
        );
        let view = Matrix4::look_at_rh(eye, target, Vector3::unit_z());
        let near = (dist * 0.05).max(1e-4);
        let far = dist * 8.0 + radius * 4.0;
        let proj = gl_to_wgpu_clip() * perspective(Deg(38.0), aspect, near, far);
        let view_proj: [[f32; 4]; 4] = (proj * view).into();

        // Key light slightly above and to the right of the camera.
        let light_dir = [
            cp * (self.yaw_rad + 0.5).sin(),
            -cp * (self.yaw_rad + 0.5).cos(),
            (sp + 0.65).clamp(-1.0, 1.0),
            0.0,
        ];

        let bg = if ui.visuals().dark_mode {
            [0.075, 0.090, 0.110, 1.0]
        } else {
            [0.945, 0.955, 0.968, 1.0]
        };

        let callback = egui_wgpu::Callback::new_paint_callback(
            rect,
            Board3dCallback {
                id: self.widget_id,
                frame: FrameKey {
                    mesh_gen: self.mesh_gen,
                    globals: Globals {
                        view_proj,
                        light_dir,
                    },
                    size: [px_w, px_h],
                    bg,
                },
                mesh: self.mesh.clone(),
            },
        );
        ui.painter().add(callback);

        // Subtle vertex/triangle readout in bottom-left of 3D canvas
        let tri_count = self.mesh.indices.len() / 3;
        let col = if ui.visuals().dark_mode {
            egui::Color32::from_gray(165)
        } else {
            egui::Color32::from_gray(90)
        };
        ui.painter().text(
            egui::Pos2::new(rect.left() + 10.0, rect.bottom() - 8.0),
            egui::Align2::LEFT_BOTTOM,
            format!(
                "GPU 3D · {} tris · Z×{:.1} · Drag: orbit · Right-drag/Shift: pan · Scroll: zoom",
                tri_count, self.z_scale
            ),
            egui::FontId::proportional(10.5),
            col,
        );
    }
}

/// Converts OpenGL `[-1, 1]` clip-space Z to WebGPU `[0, 1]` clip-space Z.
fn gl_to_wgpu_clip() -> Matrix4<f32> {
    Matrix4::new(
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.5, 0.0, //
        0.0, 0.0, 0.5, 1.0, //
    )
}
