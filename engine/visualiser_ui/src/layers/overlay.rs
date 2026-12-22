//! Composable 3D geometry, probe, axis, and text-label overlay layer implementing
//! [`ec_fdtd_3d::FieldRenderShader`].
//!
//! Uses a lazily cached headless `egui::Context` + `egui_wgpu::Renderer`, so PEC sheets,
//! lumped elements, sources, probes, CPML bounds, axis labels, and colorbars render identically
//! into any offscreen [`ec_fdtd_3d::RenderTarget`] or interactive viewport without needing an OS window.

use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::GpuStream;

use crate::{
    camera::Camera3D,
    frame::WorldFrame,
    overlays::{OverlayVisibility, SceneOverlay, paint_3d_overlays},
    ui::theme::ViewportPalette,
};

struct HeadlessEguiCache {
    target_format: wgpu::TextureFormat,
    sample_count: u32,
    ctx: egui::Context,
    renderer: egui_wgpu::Renderer,
}

impl HeadlessEguiCache {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, sample_count: u32) -> Self {
        let sample_count = sample_count.max(1);
        let renderer = egui_wgpu::Renderer::new(
            device,
            target_format,
            egui_wgpu::RendererOptions {
                msaa_samples: sample_count,
                ..Default::default()
            },
        );
        Self {
            target_format,
            sample_count,
            ctx: egui::Context::default(),
            renderer,
        }
    }

    fn ensure_format_and_samples(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let sample_count = sample_count.max(1);
        if self.target_format != format || self.sample_count != sample_count {
            *self = Self::new(device, format, sample_count);
        }
    }
}

/// Layer 4: 3D setup geometry (PEC sheets, lumped RLC, sources, probes, CPML bounds), axis
/// labels, and optional radiation-lobe dBi colorbar rendered via headless `egui`.
pub struct OverlayLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    /// Where cells sit in the camera's world (synced by [`super::SceneComposer`]).
    pub frame: WorldFrame,
    pub scene_overlay: Option<SceneOverlay>,
    pub visibility: OverlayVisibility,
    /// When `true`, a declared `ContinuousScene` is attached and `GeometryInspector` already draws
    /// semantic feature gizmos/labels, so raw lowered `sources`, `probes`, and `ntff_boxes` are
    /// suppressed unless explicitly highlighted.
    pub suppress_declared_features: bool,
    /// Optional `(floor_db, ceil_db, peak_dbi)` colorbar badge painted in the bottom-right corner.
    pub lobe_colorbar: Option<(f64, f64, f64)>,
    /// HUD and overlay colours (synced by [`super::SceneComposer`]).
    pub viewport: ViewportPalette,
    pub sample_count: u32,
    egui_cache: Option<HeadlessEguiCache>,
}

impl Default for OverlayLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 1.0,
            clear_color: None,
            camera: Camera3D::default(),
            frame: WorldFrame::Cells,
            scene_overlay: None,
            visibility: OverlayVisibility::default(),
            suppress_declared_features: false,
            lobe_colorbar: None,
            viewport: ViewportPalette::DARK,
            sample_count: 1,
            egui_cache: None,
        }
    }
}

impl OverlayLayer {
    fn effective_visibility(&self) -> OverlayVisibility {
        let mut vis = self.visibility;
        if self.suppress_declared_features {
            vis.sources = false;
            vis.probes = false;
            vis.ntff_boxes = false;
        }
        vis
    }

    /// Paints this overlay directly onto an `egui::Painter` for `rect`.
    pub fn paint_to_painter(&self, painter: &egui::Painter, rect: egui::Rect) {
        if !self.visible || self.opacity <= 1e-4 {
            return;
        }
        if let Some(overlay) = &self.scene_overlay {
            let proj = self.frame.overlay_projection(&self.camera, overlay.metadata.grid_size, rect);
            paint_3d_overlays(painter, &proj, overlay, self.effective_visibility(), &self.viewport);
        }
        if let Some((floor_db, ceil_db, peak_dbi)) = self.lobe_colorbar {
            paint_lobe_colorbar(painter, rect, floor_db, ceil_db, peak_dbi, &self.viewport);
        }
    }
}

impl FieldRenderShader for OverlayLayer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        _field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        if !self.visible || self.opacity <= 1e-4 {
            return Ok(());
        }
        if self.scene_overlay.is_none() && self.lobe_colorbar.is_none() && self.clear_color.is_none() {
            return Ok(());
        }

        let eff_vis = self.effective_visibility();
        let device = stream.device().clone();
        let queue = stream.queue().clone();
        let cache = self
            .egui_cache
            .get_or_insert_with(|| HeadlessEguiCache::new(&device, spec.format, self.sample_count));
        cache.ensure_format_and_samples(&device, spec.format, self.sample_count);

        let w = spec.width.max(1);
        let h = spec.height.max(1);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32));

        let raw_input = egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        };

        cache.ctx.begin_pass(raw_input);
        let painter = cache.ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("overlay_layer_headless"),
        ));
        if let Some(overlay) = &self.scene_overlay {
            let proj = self.frame.overlay_projection(&self.camera, overlay.metadata.grid_size, rect);
            paint_3d_overlays(&painter, &proj, overlay, eff_vis, &self.viewport);
        }
        if let Some((floor_db, ceil_db, peak_dbi)) = self.lobe_colorbar {
            paint_lobe_colorbar(&painter, rect, floor_db, ceil_db, peak_dbi, &self.viewport);
        }
        let mut full_output = cache.ctx.end_pass();
        let paint_jobs = cache
            .ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, deltas) in full_output.textures_delta.set.iter_mut() {
            while let Some(delta) = deltas.pop() {
                cache.renderer.update_texture(&device, &queue, *id, &delta);
            }
        }
        for id in full_output.textures_delta.free.iter() {
            cache.renderer.free_texture(id);
        }
        full_output.textures_delta.clear();

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: full_output.pixels_per_point,
        };

        let load_op = match self.clear_color {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                r: c[0] as f64,
                g: c[1] as f64,
                b: c[2] as f64,
                a: c[3] as f64,
            }),
            None => wgpu::LoadOp::Load,
        };

        stream.with_encoder(|encoder| {
            let _extra = cache.renderer.update_buffers(
                &device,
                &queue,
                encoder,
                paint_jobs.as_slice(),
                &screen_descriptor,
            );
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay_layer:headless_egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut render_pass = render_pass.forget_lifetime();
            cache
                .renderer
                .render(&mut render_pass, paint_jobs.as_slice(), &screen_descriptor);
        });
        Ok(())
    }
}

fn paint_lobe_colorbar(
    painter: &egui::Painter,
    rect: egui::Rect,
    floor_db: f64,
    ceil_db: f64,
    peak_dbi: f64,
    vp: &ViewportPalette,
) {
    let bar_w = 12.0;
    let bar_h = (rect.height() * 0.30).clamp(72.0, 150.0);
    let bar_rect = egui::Rect::from_min_size(
        egui::pos2(rect.right() - bar_w - 50.0, rect.bottom() - bar_h - 14.0),
        egui::vec2(bar_w, bar_h),
    );
    let bg_rect = egui::Rect::from_min_max(
        egui::pos2((bar_rect.left() - 36.0).max(rect.left() + 4.0), bar_rect.top() - 24.0),
        egui::pos2(rect.right() - 6.0, bar_rect.bottom() + 8.0),
    );
    painter.rect_filled(
        bg_rect,
        4.0,
        vp.plate,
    );
    painter.text(
        egui::pos2(bg_rect.right() - 6.0, bg_rect.top() + 5.0),
        egui::Align2::RIGHT_TOP,
        format!("Lobe {:+.1} dBi", peak_dbi),
        egui::FontId::monospace(10.0),
        vp.text,
    );

    let segments = 24usize;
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
        egui::Stroke::new(1.0, vp.colorbar_frame),
        egui::StrokeKind::Outside,
    );

    for i in 0..3 {
        let frac = i as f64 / 2.0;
        let y = bar_rect.top() + (frac as f32) * bar_h;
        let val_db = ceil_db - frac * (ceil_db - floor_db);
        painter.text(
            egui::pos2(bar_rect.right() + 5.0, y),
            egui::Align2::LEFT_CENTER,
            format!("{val_db:+.0}"),
            egui::FontId::monospace(9.5),
            vp.text_muted,
        );
    }
}

fn turbo_rgb_u8(x_in: f32) -> [u8; 3] {
    // Google's Turbo polynomial, evaluated in f64 so its published coefficients stay exact.
    let x = f64::from(x_in.clamp(0.0, 1.0));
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
