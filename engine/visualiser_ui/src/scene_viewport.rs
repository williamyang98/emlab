//! Interactive Photoshop-style layered 3D viewport powered by [`crate::layers::SceneComposer`].
//!
//! Renders the exact same [`ec_fdtd_3d::FieldRenderShader`] layer stack (`VolumeLayer`,
//! `Slice3DLayer`, `Lobe3DLayer`, `OverlayLayer`) that `Simulation::render(&mut composer, &target)`
//! uses headlessly, guaranteeing pixel-identical output between offscreen renders and live UI.

use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use cgmath::Vector3;
use ec_fdtd_3d::{FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::{GpuContext, PollMode, primitives::Axis3D};

use crate::{
    ec_fdtd_3d_viewer::Quantity,
    layers::{SceneComposer, SceneLayer},
    lobe_viewer::{LobeScaleMode, RadiationPattern3DData},
    overlays::{OverlayVisibility, SceneOverlay},
};

static NEXT_SCENE_VIEWPORT_ID: AtomicU64 = AtomicU64::new(1);

const SCENE_BLIT_WGSL: &str = r#"
struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: BlitOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(scene_tex, scene_sampler, in.uv);
}
"#;

struct SceneViewportEntry {
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    offscreen_size: [u32; 2],
    offscreen_texture: Option<wgpu::Texture>,
    offscreen_view: Option<wgpu::TextureView>,
    blit_bind_group: Option<wgpu::BindGroup>,
    composer: Arc<Mutex<SceneComposer>>,
    field_data: Option<FieldData>,
}

impl SceneViewportEntry {
    fn new(
        device: wgpu::Device,
        target_format: wgpu::TextureFormat,
        composer: Arc<Mutex<SceneComposer>>,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene_viewport:blit_shader"),
            source: wgpu::ShaderSource::Wgsl(SCENE_BLIT_WGSL.into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_viewport:blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene_viewport:blit_layout"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene_viewport:blit_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene_viewport:blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            device,
            target_format,
            blit_pipeline,
            blit_bgl,
            blit_sampler,
            offscreen_size: [0, 0],
            offscreen_texture: None,
            offscreen_view: None,
            blit_bind_group: None,
            composer,
            field_data: None,
        }
    }

    fn ensure_offscreen(&mut self, width: u32, height: u32) {
        let w = width.clamp(16, 4096);
        let h = height.clamp(16, 4096);
        if self.offscreen_size == [w, h] && self.offscreen_view.is_some() {
            return;
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene_viewport:offscreen"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_viewport:blit_bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });
        self.offscreen_texture = Some(tex);
        self.offscreen_view = Some(view);
        self.blit_bind_group = Some(bg);
        self.offscreen_size = [w, h];
    }
}

#[derive(Default)]
struct SceneViewportResources {
    entries: HashMap<u64, SceneViewportEntry>,
}

#[derive(Clone, Copy)]
struct SceneViewportCallback {
    viewer_id: u64,
    pixel_width: u32,
    pixel_height: u32,
}

impl egui_wgpu::CallbackTrait for SceneViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(resources) = callback_resources.get_mut::<SceneViewportResources>() else {
            return Vec::new();
        };
        let Some(entry) = resources.entries.get_mut(&self.viewer_id) else {
            return Vec::new();
        };
        if entry.field_data.is_none() {
            return Vec::new();
        }
        entry.ensure_offscreen(self.pixel_width, self.pixel_height);
        let (Some(field_data), Some(offscreen_view)) =
            (entry.field_data.as_ref(), entry.offscreen_view.as_ref())
        else {
            return Vec::new();
        };

        let ctx = GpuContext::from_device_queue(device.clone(), queue.clone(), PollMode::Manual);
        let stream = ctx.stream(Some("scene_viewport"));
        let spec = TextureSpec {
            width: entry.offscreen_size[0],
            height: entry.offscreen_size[1],
            format: entry.target_format,
        };

        if let Ok(mut composer) = entry.composer.lock() {
            let _ = composer.encode_render(&stream, field_data, offscreen_view, spec);
        }
        stream.flush();
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(resources) = callback_resources.get::<SceneViewportResources>() else {
            return;
        };
        let Some(entry) = resources.entries.get(&self.viewer_id) else {
            return;
        };
        let Some(blit_bg) = entry.blit_bind_group.as_ref() else {
            return;
        };
        render_pass.set_pipeline(&entry.blit_pipeline);
        render_pass.set_bind_group(0, blit_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

/// Interactive Photoshop-style 3D scene viewport with reorderable layers and per-layer controls.
pub struct SceneViewport {
    viewer_id: u64,
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    composer: Arc<Mutex<SceneComposer>>,
    field_data: Option<FieldData>,
    field_data_dirty: bool,
    grid_size: Vector3<usize>,
    selected_layer_idx: usize,
}

impl SceneViewport {
    pub fn new(device: wgpu::Device) -> Self {
        Self {
            viewer_id: NEXT_SCENE_VIEWPORT_ID.fetch_add(1, Ordering::Relaxed),
            device,
            target_format: wgpu::TextureFormat::Bgra8Unorm,
            composer: Arc::new(Mutex::new(SceneComposer::default_3d())),
            field_data: None,
            field_data_dirty: true,
            grid_size: Vector3::new(0, 0, 0),
            selected_layer_idx: 0,
        }
    }

    pub fn set_field_data(&mut self, data: FieldData) {
        let size = data.grid_size;
        self.grid_size = size;
        self.field_data = Some(data);
        self.field_data_dirty = true;
        if let Ok(mut c) = self.composer.lock() {
            c.fit_camera_to_grid(size);
        }
    }

    pub fn set_suggested_z_slice(&mut self, z: usize) {
        if let Ok(mut c) = self.composer.lock() {
            c.set_suggested_z_slice(z);
        }
    }

    pub fn set_scene_overlay(
        &mut self,
        overlay: Option<SceneOverlay>,
        visibility: OverlayVisibility,
    ) {
        if let Ok(mut c) = self.composer.lock() {
            c.set_scene_overlay(overlay, visibility);
        }
    }

    pub fn set_radiation_pattern(&mut self, pattern: Option<RadiationPattern3DData>) {
        if let Ok(mut c) = self.composer.lock() {
            c.set_radiation_pattern(pattern);
        }
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.target_format = target_format;
        let resources = renderer
            .callback_resources
            .entry::<SceneViewportResources>()
            .or_insert_with(SceneViewportResources::default);
        let entry = resources.entries.entry(self.viewer_id).or_insert_with(|| {
            SceneViewportEntry::new(self.device.clone(), target_format, self.composer.clone())
        });
        entry.field_data = self.field_data.clone();
        self.field_data_dirty = false;
    }

    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        if !self.field_data_dirty {
            return;
        }
        let resources = renderer
            .callback_resources
            .entry::<SceneViewportResources>()
            .or_insert_with(SceneViewportResources::default);
        let entry = resources.entries.entry(self.viewer_id).or_insert_with(|| {
            SceneViewportEntry::new(
                self.device.clone(),
                self.target_format,
                self.composer.clone(),
            )
        });
        entry.field_data = self.field_data.clone();
        self.field_data_dirty = false;
    }

    pub fn render(&mut self, ui: &mut egui::Ui) {
        egui_extras::StripBuilder::new(ui)
            .size(egui_extras::Size::exact(225.0))
            .size(egui_extras::Size::remainder())
            .horizontal(|mut strip| {
                strip.cell(|ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.render_layers_panel(ui));
                });
                strip.cell(|ui| self.render_canvas(ui));
            });
    }

    fn render_layers_panel(&mut self, ui: &mut egui::Ui) {
        let Ok(mut composer) = self.composer.lock() else {
            return;
        };

        ui.strong("Layers (top → bottom)");
        ui.add_space(2.0);

        let n_layers = composer.layers.len();
        if self.selected_layer_idx >= n_layers {
            self.selected_layer_idx = n_layers.saturating_sub(1);
        }

        let mut move_up: Option<usize> = None;
        let mut move_down: Option<usize> = None;

        // Photoshop convention: top-most composited layer (last index) shown at the top of the list.
        for idx in (0..n_layers).rev() {
            let is_selected = self.selected_layer_idx == idx;
            let frame_fill = if is_selected {
                egui::Color32::from_rgba_unmultiplied(70, 110, 170, 65)
            } else {
                egui::Color32::from_rgba_unmultiplied(40, 44, 54, 40)
            };
            egui::Frame::new()
                .fill(frame_fill)
                .corner_radius(3.0)
                .inner_margin(egui::Margin::symmetric(5, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let mut vis = composer.layers[idx].visible();
                        if ui.checkbox(&mut vis, "").changed() {
                            composer.layers[idx].set_visible(vis);
                        }
                        let name = composer.layers[idx].name();
                        if ui.selectable_label(is_selected, name).clicked() {
                            self.selected_layer_idx = idx;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(idx > 0, egui::Button::new("↓").small())
                                .on_hover_text("Move layer down")
                                .clicked()
                            {
                                move_down = Some(idx);
                            }
                            if ui
                                .add_enabled(idx + 1 < n_layers, egui::Button::new("↑").small())
                                .on_hover_text("Move layer up")
                                .clicked()
                            {
                                move_up = Some(idx);
                            }
                        });
                    });

                    // Compact per-layer opacity slider
                    let mut op = composer.layers[idx].opacity();
                    ui.horizontal(|ui| {
                        ui.weak("α");
                        if ui
                            .add(
                                egui::Slider::new(&mut op, 0.0..=1.0)
                                    .show_value(false)
                                    .clamping(egui::SliderClamping::Always),
                            )
                            .changed()
                        {
                            composer.layers[idx].set_opacity(op);
                        }
                        ui.monospace(format!("{:.0}%", op * 100.0));
                    });
                });
            ui.add_space(2.0);
        }

        if let Some(idx) = move_up
            && let Some(new_idx) = composer.move_layer_up(idx)
        {
            if self.selected_layer_idx == idx {
                self.selected_layer_idx = new_idx;
            } else if self.selected_layer_idx == new_idx {
                self.selected_layer_idx = idx;
            }
        }
        if let Some(idx) = move_down
            && let Some(new_idx) = composer.move_layer_down(idx)
        {
            if self.selected_layer_idx == idx {
                self.selected_layer_idx = new_idx;
            } else if self.selected_layer_idx == new_idx {
                self.selected_layer_idx = idx;
            }
        }

        ui.separator();

        // Selected Layer Inspector
        if let Some(layer) = composer.layers.get_mut(self.selected_layer_idx) {
            ui.strong(format!("{} Controls", layer.name()));
            ui.add_space(2.0);
            match layer {
                SceneLayer::Volume(v) => {
                    egui::Grid::new("scene_vp:vol_ctrl")
                        .num_columns(2)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("Quantity");
                            egui::ComboBox::from_id_salt("scene_vp:vol_qty")
                                .selected_text(v.quantity.label())
                                .show_ui(ui, |ui| {
                                    for q in Quantity::ALL {
                                        ui.selectable_value(&mut v.quantity, q, q.label());
                                    }
                                });
                            ui.end_row();

                            if v.quantity.uses_axis() {
                                ui.label("Axis");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(&mut v.axis, Axis3D::X, "X");
                                    ui.selectable_value(&mut v.axis, Axis3D::Y, "Y");
                                    ui.selectable_value(&mut v.axis, Axis3D::Z, "Z");
                                });
                                ui.end_row();
                            }

                            ui.label("Gain (dB)");
                            ui.add(egui::Slider::new(&mut v.scale_db, -60.0..=60.0).fixed_decimals(1));
                            ui.end_row();

                            ui.label("Density");
                            ui.add(egui::Slider::new(&mut v.density, 0.001..=1.0).logarithmic(true));
                            ui.end_row();

                            ui.label("Bounds");
                            ui.checkbox(&mut v.show_bounds, "");
                            ui.end_row();

                            ui.label("Clip X");
                            ui.horizontal(|ui| {
                                ui.add(egui::DragValue::new(&mut v.clip_min[0]).speed(0.01).range(0.0..=1.0));
                                ui.add(egui::DragValue::new(&mut v.clip_max[0]).speed(0.01).range(0.0..=1.0));
                            });
                            ui.end_row();
                            ui.label("Clip Y");
                            ui.horizontal(|ui| {
                                ui.add(egui::DragValue::new(&mut v.clip_min[1]).speed(0.01).range(0.0..=1.0));
                                ui.add(egui::DragValue::new(&mut v.clip_max[1]).speed(0.01).range(0.0..=1.0));
                            });
                            ui.end_row();
                            ui.label("Clip Z");
                            ui.horizontal(|ui| {
                                ui.add(egui::DragValue::new(&mut v.clip_min[2]).speed(0.01).range(0.0..=1.0));
                                ui.add(egui::DragValue::new(&mut v.clip_max[2]).speed(0.01).range(0.0..=1.0));
                            });
                            ui.end_row();
                        });
                }
                SceneLayer::Slice3D(s) => {
                    let max_idx = match s.slice_axis {
                        Axis3D::X => self.grid_size.x.saturating_sub(1),
                        Axis3D::Y => self.grid_size.y.saturating_sub(1),
                        Axis3D::Z => self.grid_size.z.saturating_sub(1),
                    };
                    if s.slice_index > max_idx {
                        s.slice_index = max_idx;
                    }
                    egui::Grid::new("scene_vp:slice_ctrl")
                        .num_columns(2)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("Plane");
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut s.slice_axis, Axis3D::X, "X");
                                ui.selectable_value(&mut s.slice_axis, Axis3D::Y, "Y");
                                ui.selectable_value(&mut s.slice_axis, Axis3D::Z, "Z");
                            });
                            ui.end_row();

                            ui.label("Index");
                            ui.add(egui::Slider::new(&mut s.slice_index, 0..=max_idx));
                            ui.end_row();

                            ui.label("Quantity");
                            egui::ComboBox::from_id_salt("scene_vp:slice_qty")
                                .selected_text(s.quantity.label())
                                .show_ui(ui, |ui| {
                                    for q in Quantity::ALL {
                                        ui.selectable_value(&mut s.quantity, q, q.label());
                                    }
                                });
                            ui.end_row();

                            if s.quantity.uses_axis() {
                                ui.label("Field");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(&mut s.field_axis, Axis3D::X, "X");
                                    ui.selectable_value(&mut s.field_axis, Axis3D::Y, "Y");
                                    ui.selectable_value(&mut s.field_axis, Axis3D::Z, "Z");
                                });
                                ui.end_row();
                            }

                            ui.label("Gain (dB)");
                            ui.add(egui::Slider::new(&mut s.scale_db, -60.0..=60.0).fixed_decimals(1));
                            ui.end_row();

                            ui.label("X-Ray");
                            ui.checkbox(&mut s.xray_transparency, "Transparent zero");
                            ui.end_row();

                            ui.label("Border");
                            ui.checkbox(&mut s.show_border, "");
                            ui.end_row();
                        });
                }
                SceneLayer::Lobe3D(l) => {
                    if !l.has_pattern() {
                        ui.weak("Run an antenna scenario (Patch / Slot) to compute GPU NTFF directivity.");
                    }
                    egui::Grid::new("scene_vp:lobe_ctrl")
                        .num_columns(2)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("Scale");
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut l.scale_mode, LobeScaleMode::Decibel, "dBi");
                                ui.selectable_value(&mut l.scale_mode, LobeScaleMode::LinearPower, "Lin");
                            });
                            ui.end_row();

                            ui.label("Size");
                            ui.add(egui::Slider::new(&mut l.size_scale, 0.25..=2.5).fixed_decimals(2));
                            ui.end_row();

                            ui.label("Range");
                            ui.add(
                                egui::Slider::new(&mut l.dynamic_range_db, 15.0..=50.0)
                                    .suffix(" dB")
                                    .fixed_decimals(0),
                            );
                            ui.end_row();

                            ui.label("Iso-dB");
                            ui.horizontal(|ui| {
                                ui.checkbox(&mut l.show_contours, "");
                                if l.show_contours {
                                    ui.selectable_value(&mut l.contour_step_db, 3.0, "3");
                                    ui.selectable_value(&mut l.contour_step_db, 5.0, "5");
                                }
                            });
                            ui.end_row();
                        });
                }
                SceneLayer::Overlay(o) => {
                    ui.weak("Per-category visibility (synced with side panel):");
                    ui.checkbox(&mut o.visibility.pec_sheets, "PEC sheets");
                    ui.checkbox(&mut o.visibility.lumped_elements, "Lumped RLC");
                    ui.checkbox(&mut o.visibility.sources, "Sources");
                    ui.checkbox(&mut o.visibility.probes, "Probes");
                    ui.checkbox(&mut o.visibility.pml_bounds, "CPML bounds");
                    ui.checkbox(&mut o.visibility.labels, "Text labels");
                }
            }
        }

        ui.separator();
        ui.strong("Camera");
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Iso").clicked() {
                composer.camera.set_preset_iso();
            }
            if ui.small_button("+Z").clicked() {
                composer.camera.set_preset_top_z();
            }
            if ui.small_button("XZ").clicked() {
                composer.camera.set_preset_xz();
            }
            if ui.small_button("YZ").clicked() {
                composer.camera.set_preset_yz();
            }
            if ui.small_button("Reset").clicked() {
                composer.camera.set_preset_iso();
                composer.camera.fit_in_place(self.grid_size);
            }
        });
        ui.add(
            egui::Slider::new(&mut composer.camera.fov_deg, 15.0..=110.0)
                .prefix("FOV ")
                .suffix("°")
                .fixed_decimals(0),
        );
        ui.weak("Drag: orbit  ·  Scroll: zoom");
    }

    fn render_canvas(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        let desired = egui::Vec2::new(available.x.max(1.0), available.y.max(1.0));
        let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());

        if let Ok(mut composer) = self.composer.lock() {
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                let zoom = ui.input(|i| i.zoom_delta());
                if scroll != 0.0 || zoom != 1.0 {
                    let factor = if scroll != 0.0 {
                        1.0 + scroll * 1e-2
                    } else {
                        zoom
                    };
                    composer.camera.distance = (composer.camera.distance / factor).clamp(0.1, 1e5);
                    ui.ctx().request_repaint();
                }
            }
            if response.dragged() {
                let delta = response.drag_delta();
                composer.camera.yaw -= delta.x * 0.005;
                composer.camera.pitch = (composer.camera.pitch + delta.y * 0.005).clamp(-1.55, 1.55);
                ui.ctx().request_repaint();
            }
        }

        let ppp = ui.ctx().pixels_per_point();
        let pixel_width = (rect.width() * ppp).round().max(16.0) as u32;
        let pixel_height = (rect.height() * ppp).round().max(16.0) as u32;

        if self.field_data.is_some() {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                SceneViewportCallback {
                    viewer_id: self.viewer_id,
                    pixel_width,
                    pixel_height,
                },
            ));
        }

        ui.painter().rect_stroke(
            rect,
            0.0,
            egui::Stroke::new(1.0, egui::Color32::from_gray(80)),
            egui::StrokeKind::Inside,
        );
    }
}
