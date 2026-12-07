use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use cgmath::{InnerSpace, Vector3};
use ec_fdtd_3d::{
    grid::FieldData,
    shaders::{
        compute_copy_to_texture_3d_edge::{
            ComputeCopyToTexture3DEdge, Params as ComputeEdgeParams,
        },
        compute_copy_to_texture_3d_volume::{
            ComputeCopyToTexture3DVolume, Params as ComputeVolumeParams,
        },
        shader_volume_render::{
            Params as RenderParams, PreparedVolumeDraw, RenderSettings, ShaderVolumeRender,
        },
    },
};
use gpu_common::{
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::{Axis3D, RGBA},
};

use crate::{
    ec_fdtd_3d_viewer::Quantity,
    lobe_viewer::{LobeScaleMode, RadiationLobeViewer, RadiationPattern3DData},
    overlays::{OverlayVisibility, SceneOverlay, VolumeProjection3D, paint_3d_overlays},
    renderers::VolumeCameraConfig,
};

static NEXT_VOLUME_VIEWER_ID: AtomicU64 = AtomicU64::new(1);

struct OrbitCamera {
    target: Vector3<f32>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    field_of_view: f32,
    aspect_ratio: f32,
}

impl OrbitCamera {
    fn fit_to_extent(&mut self, extent: Vector3<f32>) {
        self.target = extent * 0.5;
        self.distance = (extent.magnitude() * 1.4).max(1.0);
    }

    /// Returns `(position, forward, right, up)` in grid/world space.
    fn basis(&self) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let horizontal = self.pitch.cos();
        let offset = Vector3::new(
            self.distance * horizontal * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * horizontal * self.yaw.cos(),
        );
        let position = self.target + offset;
        let forward = (self.target - position).normalize();
        let world_up = Vector3::unit_y();
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        (position, forward, right, up)
    }
}

struct VolumeResourceEntry {
    device: wgpu::Device,
    label: String,
    volume_texture: Option<wgpu::Texture>,
    volume_texture_view: Option<wgpu::TextureView>,
    volume_shape: Vector3<usize>,
    compute_volume_params: GpuBufferBinding<ComputeVolumeParams>,
    compute_edge_params: GpuBufferBinding<ComputeEdgeParams>,
    render_params: GpuBufferBinding<RenderParams>,
    shader_copy_volume: ComputeCopyToTexture3DVolume,
    shader_copy_edge: ComputeCopyToTexture3DEdge,
    shader_render_volume: ShaderVolumeRender,
    components: Option<FieldData>,
    prepared: Option<PreparedVolumeDraw>,
}

impl VolumeResourceEntry {
    fn new(device: wgpu::Device, label: String, target_format: wgpu::TextureFormat) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let compute_volume_params = GpuBufferBinding::new(
            device.clone(),
            Some(&format!("{label}:compute_volume_params")),
            Some(uniform_usage),
            None,
        );
        let compute_edge_params = GpuBufferBinding::new(
            device.clone(),
            Some(&format!("{label}:compute_edge_params")),
            Some(uniform_usage),
            None,
        );
        let render_params = GpuBufferBinding::new(
            device.clone(),
            Some(&format!("{label}:render_params")),
            Some(uniform_usage),
            None,
        );
        let shader_copy_volume = ComputeCopyToTexture3DVolume::new(device.clone());
        let shader_copy_edge = ComputeCopyToTexture3DEdge::new(device.clone());
        let shader_render_volume = ShaderVolumeRender::new(device.clone(), target_format);

        Self {
            device,
            label,
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
            compute_volume_params,
            compute_edge_params,
            render_params,
            shader_copy_volume,
            shader_copy_edge,
            shader_render_volume,
            components: None,
            prepared: None,
        }
    }

    fn ensure_volume_texture(&mut self, shape: Vector3<usize>) {
        if shape == self.volume_shape && self.volume_texture.is_some() {
            return;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{}:volume_texture", self.label)),
            size: wgpu::Extent3d {
                width: shape.x as u32,
                height: shape.y as u32,
                depth_or_array_layers: shape.z as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(&format!("{}:volume_texture_view", self.label)),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.volume_texture = Some(texture);
        self.volume_texture_view = Some(view);
        self.volume_shape = shape;
    }
}

#[derive(Default)]
struct VolumeRenderResources {
    entries: HashMap<u64, VolumeResourceEntry>,
}

/// Plain `Send + Sync` paint payload passed to `egui_wgpu::Callback`.
///
/// All `wgpu` handles live inside `egui_wgpu::Renderer::callback_resources` so this callback
/// stays `Send + Sync` on both native and `wasm32`.
#[derive(Clone, Copy)]
struct VolumePaintCallback {
    viewer_id: u64,
    quantity: Quantity,
    axis_mode: Axis3D,
    scale: f32,
    camera_position: [f32; 3],
    camera_forward: [f32; 3],
    camera_right: [f32; 3],
    camera_up: [f32; 3],
    field_of_view: f32,
    aspect_ratio: f32,
    max_steps: usize,
    density: f32,
    clip_min: [f32; 3],
    clip_max: [f32; 3],
    show_bounds: bool,
    background: RGBA<f32>,
}

impl egui_wgpu::CallbackTrait for VolumePaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(resources) = callback_resources.get_mut::<VolumeRenderResources>() else {
            return Vec::new();
        };
        let Some(entry) = resources.entries.get_mut(&self.viewer_id) else {
            return Vec::new();
        };
        let Some(components) = entry.components.as_ref() else {
            entry.prepared = None;
            return Vec::new();
        };

        let shape = components.grid_size;
        entry.ensure_volume_texture(shape);

        let components = entry.components.as_ref().unwrap();
        let volume_view = entry.volume_texture_view.as_ref().unwrap();
        let grid_size = [shape.x, shape.y, shape.z];
        let topology = self.quantity.topology(self.axis_mode);

        // Step 1: project the selected field into the 3D texture on egui's command encoder.
        if self.quantity.is_direct() {
            let data = self
                .quantity
                .direct_data(components, self.axis_mode)
                .expect("quantity should use the direct component shader");
            entry.shader_copy_volume.create_pass(
                egui_encoder,
                queue,
                volume_view,
                topology,
                &mut entry.compute_volume_params,
                grid_size,
                data,
                self.scale,
            );
        } else {
            entry.shader_copy_edge.create_pass(
                egui_encoder,
                queue,
                volume_view,
                topology,
                &mut entry.compute_edge_params,
                grid_size,
                &components.current.as_vec_ref(),
                self.scale,
            );
        }

        // Step 2: prepare the volume ray-march draw for egui's render pass.
        let settings = RenderSettings {
            camera_position: Vector3::new(
                self.camera_position[0],
                self.camera_position[1],
                self.camera_position[2],
            ),
            camera_forward: Vector3::new(
                self.camera_forward[0],
                self.camera_forward[1],
                self.camera_forward[2],
            ),
            camera_right: Vector3::new(
                self.camera_right[0],
                self.camera_right[1],
                self.camera_right[2],
            ),
            camera_up: Vector3::new(self.camera_up[0], self.camera_up[1], self.camera_up[2]),
            field_of_view: self.field_of_view,
            aspect_ratio: self.aspect_ratio,
            grid_size: shape,
            max_steps: self.max_steps,
            density: self.density,
            clip_min: Vector3::new(self.clip_min[0], self.clip_min[1], self.clip_min[2]),
            clip_max: Vector3::new(self.clip_max[0], self.clip_max[1], self.clip_max[2]),
            show_bounds: self.show_bounds,
            background: self.background,
        };
        let prepared = entry.shader_render_volume.prepare_draw(
            queue,
            volume_view,
            &mut entry.render_params,
            settings,
        );
        entry.prepared = Some(prepared);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(resources) = callback_resources.get::<VolumeRenderResources>() else {
            return;
        };
        let Some(entry) = resources.entries.get(&self.viewer_id) else {
            return;
        };
        if let Some(prepared) = &entry.prepared {
            prepared.draw(render_pass);
        }
    }
}

/// Egui widget for rendering the whole 3D FDTD volume with an orbit camera directly into egui's
/// native render pass via `egui_wgpu::Callback` at full viewport resolution.
pub struct VolumeViewer {
    viewer_id: u64,
    label: String,
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    volume_shape: Vector3<usize>,
    camera: OrbitCamera,
    quantity: Quantity,
    axis_mode: Axis3D,
    scale_db: f32,
    density: f32,
    max_steps: usize,
    clip_min: Vector3<f32>,
    clip_max: Vector3<f32>,
    show_bounds: bool,
    background: RGBA<f32>,
    components: Option<FieldData>,
    components_dirty: bool,
    scene_overlay: Option<SceneOverlay>,
    overlay_visibility: OverlayVisibility,
    lobe_overlay: RadiationLobeViewer,
    show_lobe_overlay: bool,
    lobe_opacity: f32,
    lobe_scale: f32,
}

impl VolumeViewer {
    pub fn new(device: wgpu::Device) -> Self {
        let lobe_overlay = RadiationLobeViewer::new(device.clone());
        Self {
            viewer_id: NEXT_VOLUME_VIEWER_ID.fetch_add(1, Ordering::Relaxed),
            label: "volume_viewer".to_owned(),
            device,
            target_format: wgpu::TextureFormat::Bgra8Unorm,
            volume_shape: Vector3::new(0, 0, 0),
            camera: OrbitCamera {
                target: Vector3::new(0.0, 0.0, 0.0),
                yaw: 0.7,
                pitch: 0.45,
                distance: 10.0,
                field_of_view: 50_f32.to_radians(),
                aspect_ratio: 1.0,
            },
            quantity: Quantity::Voltage,
            axis_mode: Axis3D::Z,
            scale_db: 0.0,
            density: 0.1,
            max_steps: 1024,
            clip_min: Vector3::new(0.0, 0.0, 0.0),
            clip_max: Vector3::new(1.0, 1.0, 1.0),
            show_bounds: true,
            background: RGBA {
                r: 0.02,
                g: 0.03,
                b: 0.06,
                a: 1.0,
            },
            components: None,
            components_dirty: true,
            scene_overlay: None,
            overlay_visibility: OverlayVisibility::default(),
            lobe_overlay,
            show_lobe_overlay: true,
            lobe_opacity: 0.55,
            lobe_scale: 0.90,
        }
    }

    pub fn set_radiation_pattern(&mut self, pattern: Option<RadiationPattern3DData>) {
        self.lobe_overlay.set_pattern(pattern);
    }

    pub fn set_show_lobe_overlay(&mut self, show: bool) {
        self.show_lobe_overlay = show;
    }

    pub fn set_lobe_opacity(&mut self, opacity: f32) {
        self.lobe_opacity = opacity.clamp(0.0, 1.0);
    }

    pub fn set_scene_overlay(
        &mut self,
        overlay: Option<SceneOverlay>,
        visibility: OverlayVisibility,
    ) {
        self.scene_overlay = overlay;
        self.overlay_visibility = visibility;
    }

    pub fn set_field_data(&mut self, data: FieldData) {
        let size = data.grid_size;
        self.components = Some(data);
        self.components_dirty = true;
        let extent = Vector3::new(size.x as f32, size.y as f32, size.z as f32);
        self.camera.fit_to_extent(extent);
        self.clip_min = Vector3::new(0.0, 0.0, 0.0);
        self.clip_max = Vector3::new(1.0, 1.0, 1.0);
        // A DDA ray crosses at most nx + ny + nz cells; add margin for
        // corner ties and clipped entry faces.
        self.max_steps = (size.x + size.y + size.z + 8).clamp(64, 4096);
        self.volume_shape = size;
    }

    pub fn set_quantity(&mut self, quantity: Quantity) {
        self.quantity = quantity;
    }

    pub fn set_axis_mode(&mut self, axis_mode: Axis3D) {
        self.axis_mode = axis_mode;
    }

    /// Applies a programmatic [`VolumeCameraConfig`] (camera orbit, transfer function, clip box,
    /// quantity, axis, background) directly to this live viewer.
    pub fn apply_camera_config(&mut self, cfg: &VolumeCameraConfig) {
        let (default_target, default_dist) = VolumeCameraConfig::default_fit(self.volume_shape);
        let t = cfg.target.unwrap_or(default_target);
        self.camera.target = Vector3::new(t[0], t[1], t[2]);
        self.camera.yaw = cfg.yaw;
        self.camera.pitch = cfg.pitch.clamp(-1.55, 1.55);
        self.camera.distance = cfg.distance.unwrap_or(default_dist).clamp(0.1, 1e5);
        self.camera.field_of_view = cfg.fov_deg.clamp(10.0, 140.0).to_radians();
        self.quantity = cfg.quantity;
        self.axis_mode = cfg.axis;
        self.scale_db = cfg.scale_db;
        self.density = cfg.density.clamp(1e-4, 2.0);
        if let Some(steps) = cfg.max_steps {
            self.max_steps = steps.clamp(16, 4096);
        }
        self.clip_min = Vector3::new(cfg.clip_min[0], cfg.clip_min[1], cfg.clip_min[2]);
        self.clip_max = Vector3::new(cfg.clip_max[0], cfg.clip_max[1], cfg.clip_max[2]);
        self.show_bounds = cfg.show_bounds;
        self.background = RGBA {
            r: cfg.background[0],
            g: cfg.background[1],
            b: cfg.background[2],
            a: cfg.background[3],
        };
    }

    pub fn background(&self) -> RGBA<f32> {
        self.background
    }

    pub fn camera_aspect_ratio(&self) -> f32 {
        self.camera.aspect_ratio
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.target_format = target_format;
        let resources = renderer
            .callback_resources
            .entry::<VolumeRenderResources>()
            .or_insert_with(VolumeRenderResources::default);
        let entry = resources.entries.entry(self.viewer_id).or_insert_with(|| {
            VolumeResourceEntry::new(self.device.clone(), self.label.clone(), target_format)
        });
        entry.shader_render_volume.set_target_format(target_format);
        entry.components = self.components.clone();
        entry.prepared = None;
        self.components_dirty = false;
        self.lobe_overlay.on_egui_init(renderer, target_format);
    }

    /// Synchronizes any updated grid buffers into `renderer.callback_resources` before
    /// `renderer.update_buffers(...)` invokes the volume compute & render callback.
    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.lobe_overlay.sync_renderer(renderer);
        if !self.components_dirty {
            return;
        }
        let resources = renderer
            .callback_resources
            .entry::<VolumeRenderResources>()
            .or_insert_with(VolumeRenderResources::default);
        let entry = resources.entries.entry(self.viewer_id).or_insert_with(|| {
            VolumeResourceEntry::new(self.device.clone(), self.label.clone(), self.target_format)
        });
        entry.components = self.components.clone();
        entry.prepared = None;
        self.components_dirty = false;
    }

    pub fn on_command_encoder(
        &mut self,
        _command_encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        self.sync_renderer(renderer);
    }

    pub fn render(&mut self, ui: &mut egui::Ui) {
        egui_extras::StripBuilder::new(ui)
            .size(egui_extras::Size::exact(180.0))
            .size(egui_extras::Size::remainder())
            .horizontal(|mut strip| {
                strip.cell(|ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.render_controls(ui));
                });
                strip.cell(|ui| self.render_viewer(ui));
            });
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new(format!("{}:controls", self.label))
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Quantity");
                egui::ComboBox::from_id_salt(format!("{}:quantity", self.label))
                    .selected_text(format!("{:?}", self.quantity))
                    .show_ui(ui, |ui| {
                        for quantity in Quantity::ALL {
                            ui.selectable_value(
                                &mut self.quantity,
                                quantity,
                                format!("{:?}", quantity),
                            );
                        }
                    });
                ui.end_row();

                ui.label("Axis");
                ui.add_enabled_ui(self.quantity.uses_axis(), |ui| {
                    egui::ComboBox::from_id_salt(format!("{}:axis", self.label))
                        .selected_text(format!("{:?}", self.axis_mode))
                        .show_ui(ui, |ui| {
                            for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
                                ui.selectable_value(
                                    &mut self.axis_mode,
                                    axis,
                                    format!("{:?}", axis),
                                );
                            }
                        });
                });
                ui.end_row();

                const MAX_SCALE_DB: f32 = 100.0;
                ui.label("Scale (dB)");
                ui.add(egui::Slider::new(
                    &mut self.scale_db,
                    -MAX_SCALE_DB..=MAX_SCALE_DB,
                ));
                ui.end_row();

                ui.label("Density");
                ui.add(egui::Slider::new(&mut self.density, 0.001..=1.0).logarithmic(true));
                ui.end_row();

                ui.label("Max cell steps");
                ui.add(egui::Slider::new(&mut self.max_steps, 64..=4096).logarithmic(true));
                ui.end_row();

                ui.label("FOV (deg)");
                let mut fov_degrees = self.camera.field_of_view.to_degrees();
                if ui
                    .add(egui::Slider::new(&mut fov_degrees, 20.0..=100.0))
                    .changed()
                {
                    self.camera.field_of_view = fov_degrees.to_radians();
                }
                ui.end_row();

                ui.label("Clip x min");
                ui.add(egui::Slider::new(&mut self.clip_min.x, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip x max");
                ui.add(egui::Slider::new(&mut self.clip_max.x, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip y min");
                ui.add(egui::Slider::new(&mut self.clip_min.y, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip y max");
                ui.add(egui::Slider::new(&mut self.clip_max.y, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip z min");
                ui.add(egui::Slider::new(&mut self.clip_min.z, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip z max");
                ui.add(egui::Slider::new(&mut self.clip_max.z, 0.0..=1.0));
                ui.end_row();

                ui.label("Show bounds");
                ui.checkbox(&mut self.show_bounds, "");
                ui.end_row();
            });

        ui.separator();
        ui.label("Drag: orbit  ·  Scroll: zoom");
        ui.label(format!(
            "Yaw {:.0}°  Pitch {:.0}°  Distance {:.1}",
            self.camera.yaw.to_degrees(),
            self.camera.pitch.to_degrees(),
            self.camera.distance,
        ));
        if ui.button("Reset view").clicked() {
            let extent = Vector3::new(
                self.volume_shape.x as f32,
                self.volume_shape.y as f32,
                self.volume_shape.z as f32,
            );
            self.camera.yaw = 0.7;
            self.camera.pitch = 0.45;
            self.camera.fit_to_extent(extent);
            ui.ctx().request_repaint();
        }

        if self.lobe_overlay.has_pattern() {
            ui.separator();
            ui.strong("3D Radiation Lobe");
            ui.checkbox(&mut self.show_lobe_overlay, "Show lobe overlay");
            if self.show_lobe_overlay {
                egui::Grid::new("volume_lobe_overlay_grid")
                    .num_columns(2)
                    .spacing([6.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("Opacity");
                        ui.add(egui::Slider::new(&mut self.lobe_opacity, 0.05..=1.0).fixed_decimals(2));
                        ui.end_row();

                        ui.label("Size");
                        ui.add(egui::Slider::new(&mut self.lobe_scale, 0.25..=2.5).fixed_decimals(2));
                        ui.end_row();

                        ui.label("Scale");
                        ui.horizontal(|ui| {
                            let mut mode = self.lobe_overlay.scale_mode();
                            let changed = ui
                                .selectable_value(&mut mode, LobeScaleMode::Decibel, "dBi")
                                .changed()
                                | ui.selectable_value(&mut mode, LobeScaleMode::LinearPower, "Lin")
                                    .changed();
                            if changed {
                                self.lobe_overlay.set_scale_mode(mode);
                            }
                        });
                        ui.end_row();

                        ui.label("Range");
                        let mut dr = self.lobe_overlay.dynamic_range_db();
                        if ui
                            .add(egui::Slider::new(&mut dr, 15.0..=50.0).suffix(" dB").fixed_decimals(0))
                            .changed()
                        {
                            self.lobe_overlay.set_dynamic_range_db(dr);
                        }
                        ui.end_row();

                        ui.label("Iso-dB");
                        let mut show_c = self.lobe_overlay.show_contours();
                        if ui.checkbox(&mut show_c, "").changed() {
                            self.lobe_overlay.set_show_contours(show_c);
                        }
                        ui.end_row();
                    });
            }
        }
    }

    fn render_viewer(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        let desired = egui::Vec2::new(available.x.max(1.0), available.y.max(1.0));
        let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());

        let width = rect.width().max(1.0);
        let height = rect.height().max(1.0);
        self.camera.aspect_ratio = width / height;

        if response.hovered() {
            let scroll = ui.input(|input| input.smooth_scroll_delta.y);
            let zoom = ui.input(|input| input.zoom_delta());
            if scroll != 0.0 || zoom != 1.0 {
                let factor = if scroll != 0.0 {
                    1.0 + scroll * 1e-2
                } else {
                    zoom
                };
                self.camera.distance = (self.camera.distance / factor).clamp(0.1, 1e5);
                ui.ctx().request_repaint();
            }
        }
        if response.dragged() {
            let delta = response.drag_delta();
            self.camera.yaw -= delta.x * 0.005;
            self.camera.pitch = (self.camera.pitch + delta.y * 0.005).clamp(-1.55, 1.55);
            ui.ctx().request_repaint();
        }

        let bg_color32 = egui::Color32::from_rgb(
            (self.background.r * 255.0).clamp(0.0, 255.0) as u8,
            (self.background.g * 255.0).clamp(0.0, 255.0) as u8,
            (self.background.b * 255.0).clamp(0.0, 255.0) as u8,
        );
        ui.painter().rect_filled(rect, 0.0, bg_color32);

        if self.components.is_some() {
            let (position, forward, right, up) = self.camera.basis();
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                VolumePaintCallback {
                    viewer_id: self.viewer_id,
                    quantity: self.quantity,
                    axis_mode: self.axis_mode,
                    scale: 10.0_f32.powf(self.scale_db / 20.0),
                    camera_position: [position.x, position.y, position.z],
                    camera_forward: [forward.x, forward.y, forward.z],
                    camera_right: [right.x, right.y, right.z],
                    camera_up: [up.x, up.y, up.z],
                    field_of_view: self.camera.field_of_view,
                    aspect_ratio: self.camera.aspect_ratio,
                    max_steps: self.max_steps,
                    density: self.density,
                    clip_min: [self.clip_min.x, self.clip_min.y, self.clip_min.z],
                    clip_max: [self.clip_max.x, self.clip_max.y, self.clip_max.z],
                    show_bounds: self.show_bounds,
                    background: self.background,
                },
            ));
            // Pass 2: depth-buffered translucent 3D radiation lobe composited over the volume.
            if self.show_lobe_overlay && self.lobe_overlay.has_pattern() {
                let center = Vector3::new(
                    self.volume_shape.x as f32 * 0.5,
                    self.volume_shape.y as f32 * 0.5,
                    self.volume_shape.z as f32 * 0.5,
                );
                let min_dim = (self.volume_shape.x.min(self.volume_shape.y).min(self.volume_shape.z) as f32).max(1.0);
                let radius = self.lobe_scale * 0.5 * min_dim;
                self.lobe_overlay.paint_volume_overlay(
                    ui,
                    rect,
                    position,
                    forward,
                    right,
                    up,
                    self.camera.field_of_view,
                    self.camera.aspect_ratio,
                    center,
                    radius,
                    self.lobe_opacity,
                );
            }

            // Pass 3: PECs, lumped elements, sources, probes, CPML bounds, and axis labels.
            if let Some(overlay) = &self.scene_overlay {
                let proj = VolumeProjection3D {
                    rect,
                    position,
                    forward,
                    right,
                    up,
                    aspect_ratio: self.camera.aspect_ratio,
                    tan_half_fov: (0.5 * self.camera.field_of_view).tan(),
                };
                paint_3d_overlays(ui.painter(), &proj, overlay, self.overlay_visibility);
            }

            if self.show_lobe_overlay && self.lobe_overlay.has_pattern() {
                let painter = ui.painter_at(rect);
                self.lobe_overlay.paint_overlay_legend(&painter, rect);
            }
        }

        ui.painter().rect_stroke(
            rect,
            0.0,
            egui::Stroke::new(1.0, egui::Color32::from_gray(80)),
            egui::StrokeKind::Inside,
        );
    }
}
