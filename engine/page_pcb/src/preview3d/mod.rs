//! Interactive WebGPU 3D PCB board preview built on [`visualiser_ui::viewport_3d`].
//!
//! @design(pcb_visualisation#three-3d-viewers)

pub mod gpu;
pub mod mesh;

use std::{collections::BTreeMap, sync::Arc};

use cgmath::{Matrix4, SquareMatrix, Vector4};
use egui::{Pos2, Rect, Response, Sense, Vec2};
use visualiser_ui::viewport_3d::{OrbitCamera3d, draw_axis_triad};

use self::gpu::{Board3dCallback, FrameKey, Globals};
pub use self::gpu::install;
use crate::highlight::Highlight;
pub use self::mesh::{
    BarrelPart, BoardMesh3d, CachedPolygon, CopperMap, CopperMaps, JOINED_ALPHA, Mesh3dOptions, Volume, build_board_mesh_3d,
};

/// Projection and interaction state returned by [`BoardPreview3d::ui`] for 3D ray picking and
/// projected 2D overlays (pad labels, hover callouts).
pub struct Preview3dFrame {
    pub response: Response,
    pub rect: Rect,
    view_proj: Matrix4<f32>,
    inv_view_proj: Option<Matrix4<f32>>,
    /// Board-space origin of the centred mesh `[cx, cy, cz_scaled]` in metres.
    pub center: [f64; 3],
    /// Where it is seen from, in board space without the exaggeration.
    pub eye: [f64; 3],
    /// Vertical exaggeration applied to Z coordinates in the mesh.
    pub z_scale: f64,
    /// Approximate world-space metres per pixel at the board centre (for pick tolerances).
    pub meters_per_pixel: f64,
    /// True when the pointer is over the top-right 3D axis triad overlay (suppresses board pick).
    pub triad_hovered: bool,
}

impl Preview3dFrame {
    /// Converts a board-space 3D point `(x, y, z_real)` (metres) into screen coordinates, returning
    /// `None` if behind the camera. It can be outside `self.rect`, for shapes that are partly in it.
    pub fn project_unclipped(&self, x: f64, y: f64, z_real: f64) -> Option<Pos2> {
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
        Some(Pos2::new(sx, sy))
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

/// Interactive 3D orbit-camera preview state for a [`pcb_import::PcbBoard`].
pub struct BoardPreview3d {
    widget_id: u64,
    pub camera: OrbitCamera3d,
    pub z_scale: f64,
    pub dielectric_alpha: f32,
    last_theme: pcb_stackup::PcbTheme,
    last_volumes: Vec<Volume>,
    last_highlight: Highlight,
    last_maps: Option<Arc<CopperMaps>>,
    last_barrels: BTreeMap<usize, Vec<BarrelPart>>,
    pending_focus: Option<([f64; 2], f64)>,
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
            camera: OrbitCamera3d::default(),
            z_scale: 4.0,
            dielectric_alpha: 1.0,
            last_theme: pcb_stackup::PcbTheme::default(),
            last_volumes: Vec::new(),
            last_highlight: Highlight::None,
            last_maps: None,
            last_barrels: BTreeMap::new(),
            pending_focus: None,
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
        self.camera.set_iso();
        self.pending_focus = None;
    }

    pub fn set_top(&mut self) {
        self.camera.set_top();
    }

    pub fn set_bottom(&mut self) {
        self.camera.set_bottom();
    }

    pub fn set_front(&mut self) {
        self.camera.set_front();
    }

    pub fn set_side(&mut self) {
        self.camera.set_side();
    }

    /// Moves the camera in the next frame to a circle on the board, without turning it. `center` is from the
    /// board's middle (metres). The circle fits into the view on each layer.
    pub fn focus(&mut self, center: [f64; 2], circle_radius_m: f64) {
        self.pending_focus = Some((center, circle_radius_m));
    }

    /// Needs the mesh of the board, for its size. `aspect` is the width of the view by its height.
    fn move_camera(&mut self, center: [f64; 2], circle_radius_m: f64, thickness_m: f64, aspect: f32) {
        self.camera.pan = [center[0] as f32, center[1] as f32, 0.0];
        let half_fov = (0.5 * self.camera.fov_deg).to_radians();
        let half_angle = (half_fov.tan() * aspect.min(1.0)).atan();
        // Of a ball around the circle at the top and the bottom of the board, as it is stretched
        let ball_radius_m = circle_radius_m.hypot(0.5 * thickness_m * self.z_scale);
        let distance = ball_radius_m as f32 / half_angle.sin();
        self.camera.distance_factor = (distance / self.mesh.radius_m.max(1e-3)).clamp(OrbitCamera3d::CLOSEST, OrbitCamera3d::FURTHEST);
    }

    /// Rebuilds the CPU mesh if dirty, draws the interactive 3D GPU preview into `rect`, and
    /// returns [`Preview3dFrame`] for 3D ray picking and projected labels.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        size: Vec2,
        board: &pcb_import::PcbBoard,
        poly_cache: &[Vec<Option<CachedPolygon>>],
        opts: &Mesh3dOptions<'_>,
    ) -> Preview3dFrame {
        let is_same = self.last_theme == opts.theme
            && self.last_volumes == opts.volumes
            && self.last_highlight == *opts.highlight
            && self.last_maps.as_ref().map(Arc::as_ptr) == opts.maps.map(Arc::as_ptr)
            && self.last_barrels == *opts.barrels;
        if self.dirty || !is_same {
            self.mesh = Arc::new(build_board_mesh_3d(board, poly_cache, opts));
            self.last_theme = opts.theme;
            self.last_volumes = opts.volumes.to_vec();
            self.last_highlight = opts.highlight.clone();
            self.last_maps = opts.maps.cloned();
            self.last_barrels.clone_from(opts.barrels);
            self.mesh_gen = self.mesh_gen.wrapping_add(1);
            self.dirty = false;
        }
        if let Some((center, radius_m)) = self.pending_focus.take() {
            self.move_camera(center, radius_m, board.stackup.total_thickness_m(), size.x / size.y.max(1.0));
        }

        let (rect, resp) = ui.allocate_exact_size(
            Vec2::new(size.x.max(200.0), size.y.max(160.0)),
            Sense::click_and_drag(),
        );

        let radius = self.mesh.radius_m.max(1e-3);
        self.camera.handle_input(ui, &resp, radius);

        let ppp = ui.ctx().pixels_per_point();
        let px_w = ((rect.width() * ppp).round() as u32).max(1);
        let px_h = ((rect.height() * ppp).round() as u32).max(1);
        let aspect = px_w as f32 / px_h as f32;

        let (_, forward, right, up) = self.camera.basis(radius);
        let (near, far) = self.camera.depth_range(radius);
        let vp_mat = self.camera.view_proj(radius, aspect);
        let view_proj: [[f32; 4]; 4] = vp_mat.into();
        let light_dir = self.camera.key_light_dir();

        let bg = if ui.visuals().dark_mode {
            [0.075, 0.090, 0.110, 1.0]
        } else {
            [0.945, 0.955, 0.968, 1.0]
        };

        let (bmin, bmax) = board
            .bounds_m()
            .unwrap_or(([-10e-3, -10e-3], [10e-3, 10e-3]));
        let middle = [0, 1].map(|k| 0.5 * (bmin[k] + bmax[k]));
        let map_place = self.last_maps.as_ref().map_or([0.0; 4], |maps| {
            let [low, high] = maps.corners_m;
            let scale = [0, 1].map(|k| 1.0 / (high[k] - low[k]).max(1e-9));
            let [x, y] = [0, 1].map(|k| (middle[k] - low[k]) * scale[k]);
            [scale[0], scale[1], x, y].map(|value| value as f32)
        });

        let maps_shown = self.last_maps.as_ref().map_or(0, |maps| maps.maps.len());
        let has_links = self.last_maps.as_ref().is_some_and(|maps| !maps.links.is_empty());
        let map_cells = self.last_maps.as_ref().filter(|maps| maps.is_cells).and_then(|maps| maps.maps.first()).map_or([0.0; 4], |map| {
            let [nx, ny] = map.image.size.map(|size| size as f32);
            [nx, ny, maps_shown as f32, if ui.visuals().dark_mode { 0.9 } else { 0.1 }]
        });

        let callback = egui_wgpu::Callback::new_paint_callback(
            rect,
            Board3dCallback {
                id: self.widget_id,
                frame: FrameKey {
                    mesh_gen: self.mesh_gen,
                    globals: Globals {
                        view_proj,
                        light_dir,
                        depth_params: [near, far, if has_links { 1.0 } else { 0.0 }, 0.0],
                        map_place,
                        map_cells,
                    },
                    size: [px_w, px_h],
                    bg,
                },
                mesh: self.mesh.clone(),
                maps: self.last_maps.clone(),
            },
        );
        ui.painter().add(callback);

        // Shared clickable spinning 3D X/Y/Z axis triad in top-right corner
        let triad = draw_axis_triad(ui, rect, right, up, forward);
        if let Some(axis) = triad.clicked {
            self.camera.snap_to_axis(axis);
        }

        // Subtle vertex/triangle readout in bottom-left of 3D canvas
        let tri_count = self.mesh.indices.len() / 3;
        let col = if ui.visuals().dark_mode {
            egui::Color32::from_gray(165)
        } else {
            egui::Color32::from_gray(90)
        };
        ui.painter().text(
            Pos2::new(rect.left() + 10.0, rect.bottom() - 8.0),
            egui::Align2::LEFT_BOTTOM,
            format!(
                "GPU 3D · {} tris · Z×{:.1} · Drag: orbit · Right-drag/Shift: pan · Scroll: zoom",
                tri_count, self.z_scale
            ),
            egui::FontId::proportional(10.5),
            col,
        );

        let center = [
            middle[0],
            middle[1],
            0.5 * board.stackup.total_thickness_m() * self.z_scale,
        ];
        let dist = radius * self.camera.distance_factor;
        let half_fov_rad = f64::from(self.camera.fov_deg * 0.5).to_radians();
        let meters_per_pixel =
            (2.0 * f64::from(dist) * half_fov_rad.tan()) / f64::from(rect.height().max(1.0));

        let (eye, ..) = self.camera.basis(radius);
        let [x, y, z] = [0, 1, 2].map(|k| f64::from(eye[k]) + center[k]);
        Preview3dFrame {
            response: resp,
            eye: [x, y, z / self.z_scale],
            rect,
            view_proj: vp_mat,
            inv_view_proj: vp_mat.invert(),
            center,
            z_scale: self.z_scale,
            meters_per_pixel,
            triad_hovered: triad.hovered,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_circle_is_in_view_on_the_top_and_the_bottom_from_everywhere() {
        let (center, radius_m, thickness_m) = ([40.0e-3, -20.0e-3], 3.0e-3, 1.6e-3);
        let mut preview = BoardPreview3d::new();
        // Of a board with 300 x 100 mm
        preview.mesh = Arc::new(BoardMesh3d { radius_m: 0.158, ..Default::default() });
        for turn in [BoardPreview3d::set_iso, BoardPreview3d::set_top, BoardPreview3d::set_front, BoardPreview3d::set_side] {
            for aspect in [0.6, 2.0] {
                turn(&mut preview);
                preview.move_camera(center, radius_m, thickness_m, aspect);
                let view_proj = preview.camera.view_proj(preview.mesh.radius_m, aspect);
                let mut furthest = 0.0_f32;
                for (i, z) in (0..32).flat_map(|i| [(i, -0.5), (i, 0.5)]) {
                    let angle = f64::from(i) * std::f64::consts::TAU / 32.0;
                    let [x, y] = [center[0] + radius_m * angle.cos(), center[1] + radius_m * angle.sin()];
                    let at = Vector4::new(x as f32, y as f32, (z * thickness_m * preview.z_scale) as f32, 1.0);
                    let clip = view_proj * at;
                    assert!(clip.w > 0.0);
                    furthest = furthest.max((clip.x / clip.w).abs()).max((clip.y / clip.w).abs());
                }
                assert!((0.5..=1.0).contains(&furthest), "{furthest}");
            }
        }
    }
}
