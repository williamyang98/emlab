//! Interactive WebGPU 3D PCB preview widget (orbit camera + Z-stretch + cached vertex buffers).

pub mod gpu;
pub mod mesh;

use std::sync::Arc;

use cgmath::{Deg, Matrix4, Point3, SquareMatrix, Vector3, Vector4, perspective};
use egui::{Pos2, Rect, Sense, Vec2};

pub use gpu::install;
pub use mesh::{BoardMesh3d, CachedPolygon, Mesh3dOptions, build_board_mesh_3d};

use gpu::{Board3dCallback, FrameKey, Globals};

/// Output of one rendered 3D preview frame, exposing camera projection & ray unprojection for
/// hover picking, click-to-highlight, and projected 3D labels.
pub struct Preview3dFrame {
    pub response: egui::Response,
    pub rect: Rect,
    view_proj: Matrix4<f32>,
    inv_view_proj: Option<Matrix4<f32>>,
    /// Board centre `(cx, cy, cz_scaled)` subtracted when building the 3D mesh.
    pub center: [f64; 3],
    pub z_scale: f64,
    /// Approximate world-space metres per pixel at the board centre (for pick tolerances).
    pub meters_per_pixel: f64,
    /// True when the pointer is over the top-right 3D axis triad overlay (suppresses board pick).
    pub triad_hovered: bool,
}

impl Preview3dFrame {
    /// Converts a board-space 3D point `(x, y, z_real)` (metres) into screen coordinates, returning
    /// `None` if behind the camera or outside `self.rect`.
    pub fn project_board_point(&self, x: f64, y: f64, z_real: f64) -> Option<Pos2> {
        let p = Vector4::new(
            (x - self.center[0]) as f32,
            (y - self.center[1]) as f32,
            (z_real * self.z_scale - self.center[2]) as f32,
            1.0,
        );
        let clip = self.view_proj * p;
        if clip.w <= 1e-6 {
            return None;
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;
        if !(0.0..=1.0).contains(&ndc_z) {
            return None;
        }
        let sx = self.rect.left() + (0.5 * (ndc_x + 1.0)) * self.rect.width();
        let sy = self.rect.top() + (0.5 * (1.0 - ndc_y)) * self.rect.height();
        let sp = Pos2::new(sx, sy);
        self.rect.contains(sp).then_some(sp)
    }

    /// Unprojects a screen position inside `self.rect` into a 3D ray `(origin, unit_dir)` in the
    /// centred mesh frame (where `x_mesh = x_board - center[0]`, `z_mesh = z_real * z_scale - center[2]`).
    pub fn unproject_ray(&self, screen_pos: Pos2) -> Option<([f64; 3], [f64; 3])> {
        let inv = self.inv_view_proj?;
        let ndc_x = 2.0 * (screen_pos.x - self.rect.left()) / self.rect.width().max(1.0) - 1.0;
        let ndc_y = 1.0 - 2.0 * (screen_pos.y - self.rect.top()) / self.rect.height().max(1.0);
        let near_h = inv * Vector4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv * Vector4::new(ndc_x, ndc_y, 1.0, 1.0);
        if near_h.w.abs() <= 1e-8 || far_h.w.abs() <= 1e-8 {
            return None;
        }
        let o = [
            f64::from(near_h.x / near_h.w),
            f64::from(near_h.y / near_h.w),
            f64::from(near_h.z / near_h.w),
        ];
        let f = [
            f64::from(far_h.x / far_h.w),
            f64::from(far_h.y / far_h.w),
            f64::from(far_h.z / far_h.w),
        ];
        let d = [f[0] - o[0], f[1] - o[1], f[2] - o[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len <= 1e-12 {
            return None;
        }
        Some((o, [d[0] / len, d[1] / len, d[2] / len]))
    }
}

/// Interactive 3D orbit-camera preview state for a [`crate::PcbBoard`].
pub struct BoardPreview3d {
    widget_id: u64,
    yaw_rad: f32,
    pitch_rad: f32,
    distance_factor: f32,
    pan: [f32; 3],
    pub z_scale: f64,
    pub dielectric_alpha: f32,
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
            dielectric_alpha: 1.0,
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

    pub fn set_bottom(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = -1.54;
        self.distance_factor = 2.2;
        self.pan = [0.0; 3];
    }

    /// Draws a clickable spinning 3D X/Y/Z axis triad in the top-right corner of `rect`.
    /// Clicking any axis ball snaps the camera to that axis view. Returns `true` when the
    /// pointer is over the triad widget so callers can suppress board picking underneath it.
    fn draw_axis_triad(&mut self, ui: &mut egui::Ui, rect: Rect, view: &Matrix4<f32>) -> bool {
        let triad_r = 32.0_f32;
        let disk_r = triad_r + 8.0;
        let center = Pos2::new(rect.right() - triad_r - 14.0, rect.top() + triad_r + 14.0);
        let painter = ui.painter_at(rect);

        // Subtle backdrop disk
        let bg = if ui.visuals().dark_mode {
            egui::Color32::from_rgba_unmultiplied(18, 22, 28, 150)
        } else {
            egui::Color32::from_rgba_unmultiplied(245, 247, 250, 175)
        };
        let border = if ui.visuals().dark_mode {
            egui::Color32::from_rgba_unmultiplied(90, 100, 115, 110)
        } else {
            egui::Color32::from_rgba_unmultiplied(140, 150, 165, 120)
        };
        painter.circle_filled(center, disk_r, bg);
        painter.circle_stroke(center, disk_r, egui::Stroke::new(1.0, border));

        struct AxisSpec {
            dir: [f32; 3],
            label: &'static str,
            color: egui::Color32,
            positive: bool,
            snap_yaw: f32,
            snap_pitch: f32,
        }

        // Project the 6 axis directions through the camera's view rotation (upper-left 3x3).
        let axes = [
            AxisSpec {
                dir: [1.0, 0.0, 0.0],
                label: "X",
                color: egui::Color32::from_rgb(235, 85, 80),
                positive: true,
                snap_yaw: std::f32::consts::FRAC_PI_2,
                snap_pitch: 0.02,
            },
            AxisSpec {
                dir: [-1.0, 0.0, 0.0],
                label: "-X",
                color: egui::Color32::from_rgb(165, 65, 62),
                positive: false,
                snap_yaw: -std::f32::consts::FRAC_PI_2,
                snap_pitch: 0.02,
            },
            AxisSpec {
                dir: [0.0, 1.0, 0.0],
                label: "Y",
                color: egui::Color32::from_rgb(80, 200, 105),
                positive: true,
                snap_yaw: std::f32::consts::PI,
                snap_pitch: 0.02,
            },
            AxisSpec {
                dir: [0.0, -1.0, 0.0],
                label: "-Y",
                color: egui::Color32::from_rgb(60, 135, 78),
                positive: false,
                snap_yaw: 0.0,
                snap_pitch: 0.02,
            },
            AxisSpec {
                dir: [0.0, 0.0, 1.0],
                label: "Z",
                color: egui::Color32::from_rgb(85, 155, 245),
                positive: true,
                snap_yaw: 0.0,
                snap_pitch: 1.54,
            },
            AxisSpec {
                dir: [0.0, 0.0, -1.0],
                label: "-Z",
                color: egui::Color32::from_rgb(62, 105, 165),
                positive: false,
                snap_yaw: 0.0,
                snap_pitch: -1.54,
            },
        ];

        struct ProjAxis {
            tip: Pos2,
            depth: f32,
            label: &'static str,
            color: egui::Color32,
            positive: bool,
            snap_yaw: f32,
            snap_pitch: f32,
        }

        let mut projected: Vec<ProjAxis> = axes
            .into_iter()
            .map(|spec| {
                let cv = view * Vector4::new(spec.dir[0], spec.dir[1], spec.dir[2], 0.0);
                // Camera space: +x right, +y up, -z forward (so larger cv.z = closer to camera).
                let tip = Pos2::new(center.x + cv.x * triad_r, center.y - cv.y * triad_r);
                ProjAxis {
                    tip,
                    depth: cv.z,
                    label: spec.label,
                    color: spec.color,
                    positive: spec.positive,
                    snap_yaw: spec.snap_yaw,
                    snap_pitch: spec.snap_pitch,
                }
            })
            .collect();

        // Sort back-to-front by camera-space Z.
        projected.sort_by(|a, b| a.depth.total_cmp(&b.depth));

        let pointer_pos = ui.input(|i| i.pointer.hover_pos());
        let clicked = ui.input(|i| i.pointer.primary_clicked());

        // Pick the frontmost hovered axis ball so overlapping axes snap to the closest one.
        let hovered_idx = pointer_pos.and_then(|p| {
            projected
                .iter()
                .enumerate()
                .rev()
                .find(|(_, ax)| {
                    let ball_r = if ax.positive { 8.5 } else { 5.5 };
                    p.distance(ax.tip) <= ball_r + 3.0
                })
                .map(|(idx, _)| idx)
        });

        for (idx, ax) in projected.iter().enumerate() {
            let ball_r = if ax.positive { 8.5 } else { 5.5 };
            let hovered = hovered_idx == Some(idx);
            if ax.positive {
                painter.line_segment([center, ax.tip], egui::Stroke::new(2.0, ax.color));
            } else {
                painter.line_segment(
                    [center, ax.tip],
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(
                            ax.color.r(),
                            ax.color.g(),
                            ax.color.b(),
                            110,
                        ),
                    ),
                );
            }
            painter.circle_filled(ax.tip, ball_r, ax.color);
            if hovered {
                painter.circle_stroke(
                    ax.tip,
                    ball_r + 1.5,
                    egui::Stroke::new(1.5, egui::Color32::WHITE),
                );
            }
            if ax.positive || hovered {
                painter.text(
                    ax.tip,
                    egui::Align2::CENTER_CENTER,
                    ax.label,
                    egui::FontId::proportional(9.5),
                    egui::Color32::WHITE,
                );
            }
            if hovered && clicked {
                self.yaw_rad = ax.snap_yaw;
                self.pitch_rad = ax.snap_pitch;
                self.pan = [0.0; 3];
            }
        }

        hovered_idx.is_some() || pointer_pos.is_some_and(|p| p.distance(center) <= disk_r + 2.0)
    }

    /// Rebuilds the CPU mesh if dirty, draws the interactive 3D GPU preview into `rect`, and
    /// returns [`Preview3dFrame`] for 3D ray picking and projected labels.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        size: Vec2,
        board: &crate::PcbBoard,
        poly_cache: &[Vec<Option<CachedPolygon>>],
        opts: &Mesh3dOptions<'_>,
    ) -> Preview3dFrame {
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
        let vp_mat = proj * view;
        let view_proj: [[f32; 4]; 4] = vp_mat.into();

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

        // Clickable spinning 3D X/Y/Z axis triad in top-right corner
        let triad_hovered = self.draw_axis_triad(ui, rect, &view);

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

        let (bmin, bmax) = board
            .bounds_m()
            .unwrap_or(([-10e-3, -10e-3], [10e-3, 10e-3]));
        let center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * board.stackup.total_thickness_m() * self.z_scale,
        ];
        let meters_per_pixel =
            (2.0 * f64::from(dist) * (19.0_f64.to_radians()).tan()) / f64::from(rect.height().max(1.0));

        Preview3dFrame {
            response: resp,
            rect,
            view_proj: vp_mat,
            inv_view_proj: vp_mat.invert(),
            center,
            z_scale: self.z_scale,
            meters_per_pixel,
            triad_hovered,
        }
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
