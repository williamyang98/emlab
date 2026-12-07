//! Dedicated hardware-depth-buffered WGPU 3D radiation lobe viewer.
//!
//! Renders a full-sphere `(theta, phi)` far-field directivity pattern using a dedicated WGSL
//! triangle-mesh shader (`shaders/shader_radiation_lobe.wgsl`) with Turbo perceptual colormap,
//! two-sided Blinn-Phong + Fresnel shading, anti-aliased iso-dB contour lines, and a Z-up orbit
//! camera with 3D coordinate axes and colorbar legend.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};

use cgmath::{InnerSpace, Matrix4, Point3, Vector3, Vector4};

use crate::shaders::shader_radiation_lobe::{LobeUniforms, LobeVertex, ShaderRadiationLobe};

static NEXT_LOBE_VIEWER_ID: AtomicU64 = AtomicU64::new(1);

/// Full-sphere 3D far-field directivity grid passed into [`RadiationLobeViewer`].
#[derive(Clone, Debug, PartialEq)]
pub struct RadiationPattern3DData {
    pub title: String,
    pub freq_hz: f64,
    pub n_theta: usize,
    pub n_phi: usize,
    pub theta_rad: Vec<f64>,
    pub phi_rad: Vec<f64>,
    /// Row-major `[it * n_phi + ip]` directivity in dBi.
    pub directivity_dbi: Vec<f64>,
    pub radiated_power_w: f64,
    /// Optional 3D origin in grid-cell coordinates (e.g. NTFF Huygens box center).
    /// When `None`, `Lobe3DLayer` falls back to the FDTD grid center (`0.5 * grid_size`).
    pub origin: Option<[f32; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LobeScaleMode {
    /// Radial distance linear in dBi from `floor_db` to `ceil_db`.
    Decibel,
    /// Radial distance proportional to normalized linear power `10^((dBi - d_max)/10)`.
    LinearPower,
}

/// Right-handed WebGPU perspective projection (`z` in `[0, 1]`).
fn perspective_wgpu_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Matrix4<f32> {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    let nf = 1.0 / (near - far);
    Matrix4::new(
        f / aspect.max(1e-3), 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, far * nf, -1.0,
        0.0, 0.0, far * near * nf, 0.0,
    )
}

#[derive(Clone, Copy, Debug)]
struct LobeOrbitCamera {
    azimuth: f32,
    elevation: f32,
    distance: f32,
    fov_y_rad: f32,
}

impl Default for LobeOrbitCamera {
    fn default() -> Self {
        Self {
            azimuth: 0.65,
            elevation: 0.45,
            distance: 3.1,
            fov_y_rad: 38.0f32.to_radians(),
        }
    }
}

impl LobeOrbitCamera {
    fn position(&self) -> Vector3<f32> {
        let ce = self.elevation.cos();
        Vector3::new(
            self.distance * ce * self.azimuth.cos(),
            self.distance * ce * self.azimuth.sin(),
            self.distance * self.elevation.sin(),
        )
    }

    fn view_proj(&self, aspect: f32) -> Matrix4<f32> {
        let eye = self.position();
        let view = Matrix4::look_at_rh(
            Point3::new(eye.x, eye.y, eye.z),
            Point3::new(0.0, 0.0, 0.0),
            Vector3::unit_z(),
        );
        let proj = perspective_wgpu_rh(self.fov_y_rad, aspect, 0.05, 50.0);
        proj * view
    }

    fn project(&self, world: Vector3<f32>, rect: egui::Rect) -> Option<(egui::Pos2, f32)> {
        let aspect = (rect.width() / rect.height().max(1.0)).max(1e-3);
        let vp = self.view_proj(aspect);
        let clip: Vector4<f32> = vp * Vector4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;
        let sx = rect.left() + (ndc_x * 0.5 + 0.5) * rect.width();
        let sy = rect.top() + (0.5 - ndc_y * 0.5) * rect.height();
        Some((egui::pos2(sx, sy), ndc_z))
    }
}

/// Builds a smooth triangle mesh with averaged seam/pole normals from a `(n_theta × n_phi)`
/// directivity grid. Returns `(vertices, indices, floor_db, ceil_db, d_max)`.
pub(crate) fn build_lobe_mesh(
    pattern: &RadiationPattern3DData,
    scale_mode: LobeScaleMode,
    dynamic_range_db: f64,
) -> (Vec<LobeVertex>, Vec<u32>, f64, f64, f64) {
    let nt = pattern.n_theta;
    let np = pattern.n_phi;
    if nt < 2 || np < 3 || pattern.directivity_dbi.len() < nt * np {
        return (Vec::new(), Vec::new(), -30.0, 10.0, 0.0);
    }

    let mut d_max = f64::NEG_INFINITY;
    for &v in &pattern.directivity_dbi[..(nt * np)] {
        if v.is_finite() && v > d_max {
            d_max = v;
        }
    }
    if !d_max.is_finite() {
        return (Vec::new(), Vec::new(), -30.0, 10.0, 0.0);
    }

    let ceil_db = d_max;
    let floor_db = ceil_db - dynamic_range_db.max(5.0);
    let span_db = (ceil_db - floor_db).max(1.0);

    let mut positions = Vec::with_capacity(nt * np);
    let mut r_hats = Vec::with_capacity(nt * np);
    let mut dbis = Vec::with_capacity(nt * np);
    let mut norms = Vec::with_capacity(nt * np);

    for it in 0..nt {
        let th = pattern
            .theta_rad
            .get(it)
            .copied()
            .unwrap_or_else(|| std::f64::consts::PI * (it as f64) / ((nt - 1) as f64));
        let (st, ct) = th.sin_cos();
        for ip in 0..np {
            let ph = pattern
                .phi_rad
                .get(ip)
                .copied()
                .unwrap_or_else(|| 2.0 * std::f64::consts::PI * (ip as f64) / ((np - 1) as f64));
            let (sp, cp) = ph.sin_cos();
            let dbi = pattern.directivity_dbi[it * np + ip];
            let dbi_clean = if dbi.is_finite() { dbi } else { floor_db };

            let norm_color = ((dbi_clean - floor_db) / span_db).clamp(0.0, 1.0) as f32;
            let r = match scale_mode {
                LobeScaleMode::Decibel => norm_color,
                LobeScaleMode::LinearPower => {
                    10.0f64.powf((dbi_clean - d_max) / 10.0).clamp(0.0, 1.0) as f32
                }
            };

            let r_hat = Vector3::new((st * cp) as f32, (st * sp) as f32, ct as f32);
            positions.push(r_hat * r);
            r_hats.push(r_hat);
            dbis.push(dbi_clean as f32);
            norms.push(norm_color);
        }
    }

    let mut indices = Vec::with_capacity((nt - 1) * (np - 1) * 6);
    let mut normal_accum = vec![Vector3::new(0.0f32, 0.0, 0.0); nt * np];

    for it in 0..(nt - 1) {
        for ip in 0..(np - 1) {
            let i00 = it * np + ip;
            let i10 = (it + 1) * np + ip;
            let i01 = it * np + (ip + 1);
            let i11 = (it + 1) * np + (ip + 1);

            let tris = [[i00, i10, i11], [i00, i11, i01]];
            for [a, b, c] in tris {
                let pa = positions[a];
                let pb = positions[b];
                let pc = positions[c];
                let face_n = (pb - pa).cross(pc - pa);
                if face_n.magnitude2() > 1e-14 {
                    normal_accum[a] += face_n;
                    normal_accum[b] += face_n;
                    normal_accum[c] += face_n;
                }
                indices.push(a as u32);
                indices.push(b as u32);
                indices.push(c as u32);
            }
        }
    }

    // Stitch normals across the phi = 0 / 2*pi seam
    for it in 0..nt {
        let a = it * np;
        let b = it * np + (np - 1);
        let avg = normal_accum[a] + normal_accum[b];
        normal_accum[a] = avg;
        normal_accum[b] = avg;
    }

    // Stitch normals at the north (theta = 0) and south (theta = pi) poles
    for pole_row in [0usize, nt - 1] {
        let mut sum = Vector3::new(0.0f32, 0.0, 0.0);
        for ip in 0..(np - 1) {
            sum += normal_accum[pole_row * np + ip];
        }
        if sum.magnitude2() > 1e-12 {
            for ip in 0..np {
                normal_accum[pole_row * np + ip] = sum;
            }
        }
    }

    let vertices: Vec<LobeVertex> = (0..(nt * np))
        .map(|i| {
            let n = if normal_accum[i].magnitude2() > 1e-12 {
                normal_accum[i].normalize()
            } else {
                r_hats[i]
            };
            LobeVertex {
                position: [positions[i].x, positions[i].y, positions[i].z],
                normal: [n.x, n.y, n.z],
                dbi: dbis[i],
                norm_val: norms[i],
            }
        })
        .collect();

    (vertices, indices, floor_db, ceil_db, d_max)
}

#[derive(Default)]
struct LobeRenderResources {
    entries: HashMap<u64, ShaderRadiationLobe>,
}

#[derive(Clone, Copy)]
struct LobePaintCallback {
    viewer_id: u64,
    uniforms: LobeUniforms,
    clear_color: [f64; 4],
    pixel_width: u32,
    pixel_height: u32,
}

impl egui_wgpu::CallbackTrait for LobePaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(resources) = callback_resources.get_mut::<LobeRenderResources>() else {
            return Vec::new();
        };
        let Some(entry) = resources.entries.get_mut(&self.viewer_id) else {
            return Vec::new();
        };

        entry.ensure_offscreen_targets(self.pixel_width, self.pixel_height);
        entry.write_uniforms(queue, &self.uniforms);
        entry.encode_offscreen_pass(
            egui_encoder,
            wgpu::Color {
                r: self.clear_color[0],
                g: self.clear_color[1],
                b: self.clear_color[2],
                a: self.clear_color[3],
            },
        );
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(resources) = callback_resources.get::<LobeRenderResources>() else {
            return;
        };
        let Some(entry) = resources.entries.get(&self.viewer_id) else {
            return;
        };
        entry.draw_blit(render_pass);
    }
}

/// Interactive dedicated WGPU 3D radiation lobe viewer.
pub struct RadiationLobeViewer {
    viewer_id: u64,
    device: wgpu::Device,
    camera: LobeOrbitCamera,
    scale_mode: LobeScaleMode,
    dynamic_range_db: f64,
    show_contours: bool,
    contour_step_db: f32,
    show_axes: bool,
    pattern: Option<RadiationPattern3DData>,
    mesh_vertices: Vec<LobeVertex>,
    mesh_indices: Vec<u32>,
    floor_db: f64,
    ceil_db: f64,
    peak_dbi: f64,
    mesh_version: u64,
    mesh_dirty: bool,
}

impl RadiationLobeViewer {
    pub fn new(device: wgpu::Device) -> Self {
        Self {
            viewer_id: NEXT_LOBE_VIEWER_ID.fetch_add(1, Ordering::Relaxed),
            device,
            camera: LobeOrbitCamera::default(),
            scale_mode: LobeScaleMode::Decibel,
            dynamic_range_db: 35.0,
            show_contours: true,
            contour_step_db: 3.0,
            show_axes: true,
            pattern: None,
            mesh_vertices: Vec::new(),
            mesh_indices: Vec::new(),
            floor_db: -30.0,
            ceil_db: 10.0,
            peak_dbi: 0.0,
            mesh_version: 1,
            mesh_dirty: true,
        }
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        if renderer
            .callback_resources
            .get::<LobeRenderResources>()
            .is_none()
        {
            renderer
                .callback_resources
                .insert(LobeRenderResources::default());
        }
        let resources = renderer
            .callback_resources
            .get_mut::<LobeRenderResources>()
            .unwrap();
        let entry = ShaderRadiationLobe::new(self.device.clone(), target_format);
        resources.entries.insert(self.viewer_id, entry);
        self.sync_renderer(renderer);
    }

    pub fn set_pattern(&mut self, pattern: Option<RadiationPattern3DData>) {
        if self.pattern != pattern {
            self.pattern = pattern;
            self.mesh_dirty = true;
        }
    }

    pub fn has_pattern(&self) -> bool {
        self.pattern.is_some()
    }

    pub fn scale_mode(&self) -> LobeScaleMode {
        self.scale_mode
    }

    pub fn set_scale_mode(&mut self, mode: LobeScaleMode) {
        if self.scale_mode != mode {
            self.scale_mode = mode;
            self.mesh_dirty = true;
        }
    }

    pub fn dynamic_range_db(&self) -> f64 {
        self.dynamic_range_db
    }

    pub fn set_dynamic_range_db(&mut self, dr: f64) {
        if (self.dynamic_range_db - dr).abs() > 1e-6 {
            self.dynamic_range_db = dr;
            self.mesh_dirty = true;
        }
    }

    pub fn show_contours(&self) -> bool {
        self.show_contours
    }

    pub fn set_show_contours(&mut self, show: bool) {
        self.show_contours = show;
    }

    pub fn contour_step_db(&self) -> f32 {
        self.contour_step_db
    }

    pub fn set_contour_step_db(&mut self, step: f32) {
        self.contour_step_db = step;
    }

    fn rebuild_mesh_if_needed(&mut self) {
        if !self.mesh_dirty {
            return;
        }
        self.mesh_dirty = false;
        self.mesh_version = self.mesh_version.wrapping_add(1).max(1);
        if let Some(pat) = &self.pattern {
            let (verts, idxs, floor_db, ceil_db, d_max) =
                build_lobe_mesh(pat, self.scale_mode, self.dynamic_range_db);
            self.mesh_vertices = verts;
            self.mesh_indices = idxs;
            self.floor_db = floor_db;
            self.ceil_db = ceil_db;
            self.peak_dbi = d_max;
        } else {
            self.mesh_vertices.clear();
            self.mesh_indices.clear();
        }
    }

    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.rebuild_mesh_if_needed();
        if let Some(resources) = renderer.callback_resources.get_mut::<LobeRenderResources>()
            && let Some(entry) = resources.entries.get_mut(&self.viewer_id)
        {
            entry.upload_mesh(&self.mesh_vertices, &self.mesh_indices, self.mesh_version);
        }
    }

    pub fn render(&mut self, ui: &mut egui::Ui) {
        let mut settings_changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Scale:");
            settings_changed |= ui
                .selectable_value(&mut self.scale_mode, LobeScaleMode::Decibel, "dBi")
                .changed();
            settings_changed |= ui
                .selectable_value(
                    &mut self.scale_mode,
                    LobeScaleMode::LinearPower,
                    "Linear Power",
                )
                .changed();

            ui.separator();
            ui.label("Range:");
            for &dr in &[20.0, 30.0, 35.0, 45.0] {
                settings_changed |= ui
                    .selectable_value(&mut self.dynamic_range_db, dr, format!("{dr:.0} dB"))
                    .changed();
            }

            ui.separator();
            ui.checkbox(&mut self.show_contours, "Iso-dB");
            if self.show_contours {
                ui.selectable_value(&mut self.contour_step_db, 3.0, "3 dB");
                ui.selectable_value(&mut self.contour_step_db, 5.0, "5 dB");
            }
            ui.checkbox(&mut self.show_axes, "Axes & Rings");

            ui.separator();
            if ui.small_button("Iso").clicked() {
                self.camera = LobeOrbitCamera::default();
            }
            if ui.small_button("+Z Top").clicked() {
                self.camera.azimuth = 0.0;
                self.camera.elevation = 1.52;
            }
            if ui.small_button("E-Plane (XZ)").clicked() {
                self.camera.azimuth = -0.5 * PI;
                self.camera.elevation = 0.0;
            }
            if ui.small_button("H-Plane (YZ)").clicked() {
                self.camera.azimuth = 0.0;
                self.camera.elevation = 0.0;
            }
        });

        if settings_changed {
            self.mesh_dirty = true;
        }
        self.rebuild_mesh_if_needed();

        let avail = ui.available_size();
        let desired = egui::vec2(avail.x.max(200.0), avail.y.max(200.0));
        let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());

        if self.pattern.is_none() || self.mesh_indices.is_empty() {
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(17, 19, 26));
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "No 3D far-field radiation pattern yet.\nRun an antenna scenario (e.g. Patch or Slot Antenna) to compute GPU NTFF directivity.",
                egui::FontId::proportional(14.0),
                egui::Color32::from_rgb(165, 175, 195),
            );
            return;
        }

        // Orbit & zoom controls
        if response.dragged() {
            let delta = response.drag_delta();
            self.camera.azimuth -= delta.x * 0.008;
            self.camera.elevation = (self.camera.elevation + delta.y * 0.008).clamp(-1.54, 1.54);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.camera.distance = (self.camera.distance * (1.0 - scroll * 0.0015)).clamp(1.25, 9.0);
            }
        }

        let aspect = (rect.width() / rect.height().max(1.0)).max(1e-3);
        let vp = self.camera.view_proj(aspect);
        let eye = self.camera.position();
        let light_dir = (eye + Vector3::new(0.8, 0.5, 1.5)).normalize();

        let uniforms = LobeUniforms {
            view_proj: vp.into(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            db_params: [
                self.floor_db as f32,
                self.ceil_db as f32,
                self.contour_step_db,
                if self.show_contours { 1.0 } else { 0.0 },
            ],
            light_params: [0.34, 0.72, 0.24, 1.0],
        };

        let ppp = ui.ctx().pixels_per_point();
        let pixel_width = (rect.width() * ppp).round().max(16.0) as u32;
        let pixel_height = (rect.height() * ppp).round().max(16.0) as u32;

        let callback = egui_wgpu::Callback::new_paint_callback(
            rect,
            LobePaintCallback {
                viewer_id: self.viewer_id,
                uniforms,
                clear_color: [0.065, 0.075, 0.100, 1.0],
                pixel_width,
                pixel_height,
            },
        );
        ui.painter().add(callback);

        // Draw 3D axes, equatorial/meridian rings, title readout, and Turbo colorbar on top
        let painter = ui.painter_at(rect);
        if self.show_axes {
            self.paint_axes_and_rings(&painter, rect);
        }
        self.paint_hud(&painter, rect);
    }

    fn paint_axes_and_rings(&self, painter: &egui::Painter, rect: egui::Rect) {
        let ring_stroke =
            egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(150, 165, 195, 75));
        // Equatorial XY unit ring + XZ and YZ reference rings
        let steps = 72usize;
        for ring_kind in 0..3 {
            let mut pts = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                let a = 2.0 * PI * (i as f32) / (steps as f32);
                let (s, c) = a.sin_cos();
                let w = match ring_kind {
                    0 => Vector3::new(c, s, 0.0), // XY
                    1 => Vector3::new(c, 0.0, s), // XZ
                    _ => Vector3::new(0.0, c, s), // YZ
                };
                if let Some((p, _)) = self.camera.project(w, rect) {
                    pts.push(p);
                }
            }
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(pts, ring_stroke));
            }
        }

        // +X, +Y, +Z (Broadside) coordinate axes
        let axes = [
            (
                Vector3::new(1.22, 0.0, 0.0),
                "+X",
                egui::Color32::from_rgb(245, 95, 95),
            ),
            (
                Vector3::new(0.0, 1.22, 0.0),
                "+Y",
                egui::Color32::from_rgb(90, 230, 130),
            ),
            (
                Vector3::new(0.0, 0.0, 1.25),
                "+Z (Broadside)",
                egui::Color32::from_rgb(95, 175, 255),
            ),
        ];
        if let Some((origin, _)) = self.camera.project(Vector3::new(0.0, 0.0, 0.0), rect) {
            for (tip_w, label, color) in axes {
                if let Some((tip, _)) = self.camera.project(tip_w, rect) {
                    painter.line_segment([origin, tip], egui::Stroke::new(1.8, color));
                    painter.text(
                        tip + egui::vec2(5.0, -4.0),
                        egui::Align2::LEFT_CENTER,
                        label,
                        egui::FontId::monospace(11.0),
                        color,
                    );
                }
            }
        }
    }

    fn paint_hud(&self, painter: &egui::Painter, rect: egui::Rect) {
        if let Some(pat) = &self.pattern {
            let header = format!(
                "{}  ·  Peak: {:+.2} dBi  ·  P_rad: {:.3e} W  ·  Grid: {}×{}",
                pat.title, self.peak_dbi, pat.radiated_power_w, pat.n_theta, pat.n_phi
            );
            painter.text(
                egui::pos2(rect.left() + 10.0, rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                header,
                egui::FontId::monospace(11.5),
                egui::Color32::from_rgb(225, 232, 246),
            );
        }

        // Vertical Turbo colorbar on the right side
        let bar_w = 14.0;
        let bar_h = (rect.height() * 0.45).clamp(90.0, 220.0);
        let bar_rect = egui::Rect::from_min_size(
            egui::pos2(rect.right() - bar_w - 52.0, rect.top() + 34.0),
            egui::vec2(bar_w, bar_h),
        );
        let segments = 32usize;
        for i in 0..segments {
            let t0 = i as f32 / segments as f32;
            let t1 = (i + 1) as f32 / segments as f32;
            let val = 1.0 - 0.5 * (t0 + t1);
            let [r, g, b] = turbo_rgb_u8(val);
            let seg_rect = egui::Rect::from_min_max(
                egui::pos2(bar_rect.left(), bar_rect.top() + t0 * bar_h),
                egui::pos2(bar_rect.right(), bar_rect.top() + t1 * bar_h + 0.5),
            );
            painter.rect_filled(seg_rect, 0.0, egui::Color32::from_rgb(r, g, b));
        }
        painter.rect_stroke(
            bar_rect,
            1.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(130, 140, 160)),
            egui::StrokeKind::Outside,
        );

        let ticks = 5usize;
        for i in 0..ticks {
            let frac = i as f64 / (ticks - 1) as f64;
            let y = bar_rect.top() + (frac as f32) * bar_h;
            let val_db = self.ceil_db - frac * (self.ceil_db - self.floor_db);
            painter.text(
                egui::pos2(bar_rect.right() + 5.0, y),
                egui::Align2::LEFT_CENTER,
                format!("{val_db:+.0} dBi"),
                egui::FontId::monospace(10.0),
                egui::Color32::from_rgb(205, 215, 230),
            );
        }
    }
}

fn turbo_rgb_u8(x_in: f32) -> [u8; 3] {
    let x = x_in.clamp(0.0, 1.0);
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let x5 = x4 * x;
    let r = (0.13572138 + 4.61539260 * x - 42.66032258 * x2 + 132.13108234 * x3
        - 152.94239396 * x4
        + 59.28637943 * x5)
        .clamp(0.0, 1.0);
    let g = (0.09140261 + 2.19418839 * x + 4.84296658 * x2 - 14.18503333 * x3
        + 4.27729857 * x4
        + 2.82956604 * x5)
        .clamp(0.0, 1.0);
    let b = (0.10667330 + 12.64194608 * x - 60.58204836 * x2 + 110.36276771 * x3
        - 89.90310912 * x4
        + 27.34824973 * x5)
        .clamp(0.0, 1.0);
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dipole_pattern(n_theta: usize, n_phi: usize) -> RadiationPattern3DData {
        let mut theta_rad = Vec::with_capacity(n_theta);
        let mut phi_rad = Vec::with_capacity(n_phi);
        let mut directivity_dbi = Vec::with_capacity(n_theta * n_phi);
        for it in 0..n_theta {
            theta_rad.push(std::f64::consts::PI * (it as f64) / ((n_theta - 1) as f64));
        }
        for ip in 0..n_phi {
            phi_rad.push(2.0 * std::f64::consts::PI * (ip as f64) / ((n_phi - 1) as f64));
        }
        for &th in &theta_rad {
            let pat = (th.cos().max(0.0)).powi(2).max(1e-4);
            let dbi = 7.0 + 10.0 * pat.log10();
            for _ in &phi_rad {
                directivity_dbi.push(dbi);
            }
        }
        RadiationPattern3DData {
            title: "Synthetic Broadside Lobe".to_owned(),
            freq_hz: 10.0e9,
            n_theta,
            n_phi,
            theta_rad,
            phi_rad,
            directivity_dbi,
            radiated_power_w: 1.0e-3,
            origin: None,
        }
    }

    #[test]
    fn build_lobe_mesh_produces_valid_seam_stitched_geometry() {
        let pat = synthetic_dipole_pattern(19, 37);
        let (verts, indices, floor_db, ceil_db, d_max) =
            build_lobe_mesh(&pat, LobeScaleMode::Decibel, 35.0);
        assert_eq!(verts.len(), 19 * 37);
        assert_eq!(indices.len(), 18 * 36 * 6);
        assert!((d_max - 7.0).abs() < 1e-6);
        assert!((ceil_db - 7.0).abs() < 1e-6);
        assert!((floor_db - (-28.0)).abs() < 1e-6);

        for v in &verts {
            let n_len = (v.normal[0] * v.normal[0]
                + v.normal[1] * v.normal[1]
                + v.normal[2] * v.normal[2])
                .sqrt();
            assert!((n_len - 1.0).abs() < 1e-3, "non-unit normal: {n_len}");
            assert!(v.position.iter().all(|c| c.is_finite()));
        }

        // Verify phi seam normals match exactly
        for it in 0..19 {
            let a = verts[it * 37].normal;
            let b = verts[it * 37 + 36].normal;
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn lobe_shader_pipeline_compiles_and_renders_offscreen() {
        let (device, queue) = pollster::block_on(gpu_common::tests::get_test_harness());

        let pat = synthetic_dipole_pattern(19, 37);
        let (verts, idxs, floor_db, ceil_db, _) =
            build_lobe_mesh(&pat, LobeScaleMode::Decibel, 35.0);

        let mut entry = ShaderRadiationLobe::new(device.clone(), wgpu::TextureFormat::Rgba8Unorm);
        entry.ensure_offscreen_targets(128, 128);
        entry.upload_mesh(&verts, &idxs, 1);

        let cam = LobeOrbitCamera::default();
        let vp = cam.view_proj(1.0);
        let eye = cam.position();
        let uniforms = LobeUniforms {
            view_proj: vp.into(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            light_dir: [0.5, 0.5, 0.7, 0.0],
            db_params: [floor_db as f32, ceil_db as f32, 3.0, 1.0],
            light_params: [0.34, 0.72, 0.24, 1.0],
        };
        entry.write_uniforms(&queue, &uniforms);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lobe_test_encoder"),
        });
        entry.encode_offscreen_pass(&mut encoder, wgpu::Color::BLACK);
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    #[test]
    fn volume_basis_projection_matches_raymarcher_ndc() {
        let pos = Vector3::new(40.0, 25.0, 60.0);
        let target = Vector3::new(20.0, 20.0, 15.0);
        let forward = (target - pos).normalize();
        let right = forward.cross(Vector3::unit_y()).normalize();
        let up = right.cross(forward).normalize();
        let fov = 50.0f32.to_radians();
        let aspect = 1.6f32;

        let vp = crate::camera::view_proj_from_basis(pos, forward, right, up, fov, aspect, 0.5, 500.0);
        let p = Vector3::new(26.0, 17.0, 21.0);
        let clip = vp * Vector4::new(p.x, p.y, p.z, 1.0);
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;

        let d = p - pos;
        let z_cam = d.dot(forward);
        let tan_half = (0.5 * fov).tan();
        let expected_x = d.dot(right) / (z_cam * aspect * tan_half);
        let expected_y = d.dot(up) / (z_cam * tan_half);

        assert!((ndc_x - expected_x).abs() < 1e-5);
        assert!((ndc_y - expected_y).abs() < 1e-5);
        assert!((0.0..=1.0).contains(&ndc_z));
    }
}
