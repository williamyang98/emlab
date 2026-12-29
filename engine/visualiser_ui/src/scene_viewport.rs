//! Interactive Photoshop-style layered 3D viewport powered by [`crate::layers::SceneComposer`].
//!
//! Renders the exact same [`ec_fdtd_3d::FieldRenderShader`] layer stack (`VolumeLayer`,
//! `Slice3DLayer`, `Lobe3DLayer`, `OverlayLayer`) that `Simulation::render(&mut composer, &target)`
//! uses headlessly, guaranteeing pixel-identical output between offscreen renders and live UI.
//! The viewport works in metres ([`WorldFrame::Metres`]), so graded meshes keep their proportions
//! and the scene's analytical geometry, Yee mesh, and inspector gizmos can join the stack.

use gpu_common::memory::TrackedDevice as _;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex, MutexGuard,
    atomic::{AtomicU64, Ordering},
};

use cgmath::Vector3;
use ec_fdtd_3d::{FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::{GpuContext, PollMode, primitives::Axis3D};

use crate::{
    camera::{CameraView, PhysicalView},
    frame::WorldFrame,
    layers::{LobeScaleMode, Quantity, SceneComposer, SceneLayer},
    overlays::{OverlayVisibility, SceneOverlay},
    report::RadiationPattern3D,
    shaders::shader_scene_blit::ShaderSceneBlit,
    ui::{icon_text, icons},
};

static NEXT_SCENE_VIEWPORT_ID: AtomicU64 = AtomicU64::new(1);

struct SceneViewportEntry {
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    blit_shader: ShaderSceneBlit,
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
        let blit_shader = ShaderSceneBlit::new(device.clone(), target_format);
        Self {
            device,
            target_format,
            blit_shader,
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
        let tex = self.device.tracked_texture(&wgpu::TextureDescriptor {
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
        let bg = self.blit_shader.create_bind_group(&view);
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
        entry.blit_shader.draw(render_pass, blit_bg);
    }
}

/// The 3D canvas as last drawn, for callers that pick or paint on it.
pub struct SceneCanvas {
    pub rect: egui::Rect,
    pub response: egui::Response,
    /// The camera in metres for `rect`, matching the geometry layers' rays.
    pub view: Option<PhysicalView>,
    /// True while the pointer is over the top-right clickable axis triad overlay.
    pub triad_hovered: bool,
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
    /// The standard view the camera is on, until the user orbits away from it.
    camera_view: Option<CameraView>,
    /// The axis last snapped to, for switching back from the isometric view.
    snap_axis: Axis3D,
}

impl SceneViewport {
    pub fn new(device: wgpu::Device) -> Self {
        Self {
            viewer_id: NEXT_SCENE_VIEWPORT_ID.fetch_add(1, Ordering::Relaxed),
            device,
            target_format: wgpu::TextureFormat::Bgra8Unorm,
            composer: Arc::new(Mutex::new(SceneComposer::with_geometry())),
            field_data: None,
            field_data_dirty: true,
            grid_size: Vector3::new(0, 0, 0),
            selected_layer_idx: 0,
            camera_view: Some(CameraView::Iso),
            snap_axis: Axis3D::Z,
        }
    }

    pub fn set_field_data(&mut self, data: FieldData) {
        let size = data.grid_size;
        self.grid_size = size;
        let frame = WorldFrame::metres(&data);
        self.field_data = Some(data);
        self.field_data_dirty = true;
        let mut c = self.composer();
        c.frame = frame;
        c.fit_camera_to_grid(size);
    }

    /// The layer stack, locked.
    pub fn composer(&self) -> MutexGuard<'_, SceneComposer> {
        self.composer.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        self.grid_size
    }

    pub fn set_camera(&mut self, camera: crate::camera::Camera3D) {
        if let Ok(mut c) = self.composer.lock() {
            c.camera = camera;
        }
        self.camera_view = None;
    }

    /// The standard view the camera is on, or `None` once it has been orbited or set freely.
    pub fn camera_view(&self) -> Option<CameraView> {
        self.camera_view
    }

    /// The axis last snapped to (`Z` until one is chosen).
    pub fn snap_axis(&self) -> Axis3D {
        self.snap_axis
    }

    /// Turns the camera to `view`, keeping its target and distance.
    pub fn snap_camera(&mut self, view: CameraView) {
        self.composer().camera.snap_to(view);
        if let CameraView::Axis(axis) = view {
            self.snap_axis = axis;
        }
        self.camera_view = Some(view);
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

    pub fn set_radiation_pattern(&mut self, pattern: Option<RadiationPattern3D>) {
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

    /// Draws the canvas over all of `ui`; returns it for picking and labels. The layer list and
    /// camera controls are drawn separately by [`Self::layers_ui`].
    pub fn render(&mut self, ui: &mut egui::Ui) -> Option<SceneCanvas> {
        Some(self.render_canvas(ui))
    }

    /// The layer stack (visibility, order, opacity), the selected layer's controls and the
    /// camera presets. Shown by the workbench as the "Layers" tab of the left dock.
    pub fn layers_ui(&mut self, ui: &mut egui::Ui) {
        let Ok(mut composer) = self.composer.lock() else {
            return;
        };

        // The selected tab is the title of this panel
        crate::ui::panel_body(ui, |ui| {
            ui.weak("Top to bottom");

            let n_layers = composer.layers.len();
            if self.selected_layer_idx >= n_layers {
                self.selected_layer_idx = n_layers.saturating_sub(1);
            }

            let mut move_up: Option<usize> = None;
            let mut move_down: Option<usize> = None;

            // Photoshop convention: top-most composited layer (last index) shown at the top of the list.
            for idx in (0..n_layers).rev() {
                let is_selected = self.selected_layer_idx == idx;
                let name = composer.layers[idx].name();
                crate::ui::list_row(ui, is_selected)
                    .show(ui, |ui| {
                        egui::Sides::new().shrink_left().truncate().show(
                            ui,
                            |ui| {
                                let mut vis = composer.layers[idx].visible();
                                if crate::ui::checkbox(ui, &mut vis, "")
                                    .accessible_name(format!("Show {name}"))
                                    .changed()
                                {
                                    composer.layers[idx].set_visible(vis);
                                }
                                if ui
                                    .add(egui::Button::selectable(is_selected, name).truncate())
                                    .clicked()
                                {
                                    self.selected_layer_idx = idx;
                                }
                            },
                            |ui| {
                                if ui
                                    .add_enabled(
                                        idx > 0,
                                        crate::ui::icon_button(icons::ICON_ARROW_DOWNWARD),
                                    )
                                    .accessible_name(format!("Move {name} down"))
                                    .on_hover_text("Move layer down")
                                    .clicked()
                                {
                                    move_down = Some(idx);
                                }
                                if ui
                                    .add_enabled(
                                        idx + 1 < n_layers,
                                        crate::ui::icon_button(icons::ICON_ARROW_UPWARD),
                                    )
                                    .accessible_name(format!("Move {name} up"))
                                    .on_hover_text("Move layer up")
                                    .clicked()
                                {
                                    move_up = Some(idx);
                                }
                            },
                        );

                        // Compact per-layer opacity slider
                        let mut op = composer.layers[idx].opacity();
                        ui.horizontal(|ui| {
                            ui.weak("α");
                            if ui
                                .add(
                                    crate::ui::slider(&mut op, 0.0..=1.0)
                                        .show_value(false)
                                        .clamping(egui::SliderClamping::Always),
                                )
                                .accessible_name(format!("Opacity of {name}"))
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
        });

        // Selected Layer Inspector
        if let Some(layer) = composer.layers.get_mut(self.selected_layer_idx) {
            let title = format!("{} Controls", layer.name());
            crate::ui::panel(ui, &title, |ui| match layer {
                SceneLayer::Volume(v) => {
                    egui::Grid::new("scene_vp:vol_ctrl")
                        .num_columns(2)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            let label = ui.label("Quantity").id;
                            egui::ComboBox::from_id_salt("scene_vp:vol_qty")
                                .selected_text(v.quantity.label())
                                .show_ui(ui, |ui| {
                                    for q in Quantity::ALL {
                                        ui.selectable_value(&mut v.quantity, q, q.label());
                                    }
                                })
                                .response
                                .labelled_by(label);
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

                            let label = ui.label("Gain (dB)").id;
                            ui.add(crate::ui::slider(&mut v.scale_db, -60.0..=60.0).fixed_decimals(1)).labelled_by(label);
                            ui.end_row();

                            let label = ui.label("Density").id;
                            ui.add(crate::ui::slider(&mut v.density, 0.001..=1.0).logarithmic(true)).labelled_by(label);
                            ui.end_row();

                            let label = ui.label("Bounds").id;
                            crate::ui::checkbox(ui, &mut v.show_bounds, "").labelled_by(label);
                            ui.end_row();

                            ui.label("Clip X");
                            ui.horizontal(|ui| {
                                for (value, name) in [(&mut v.clip_min[0], "from"), (&mut v.clip_max[0], "to")] {
                                    let field = egui::DragValue::new(value).speed(0.01).range(0.0..=1.0);
                                    ui.add(field).accessible_name(format!("Clip X {name}"));
                                }
                            });
                            ui.end_row();
                            ui.label("Clip Y");
                            ui.horizontal(|ui| {
                                for (value, name) in [(&mut v.clip_min[1], "from"), (&mut v.clip_max[1], "to")] {
                                    let field = egui::DragValue::new(value).speed(0.01).range(0.0..=1.0);
                                    ui.add(field).accessible_name(format!("Clip Y {name}"));
                                }
                            });
                            ui.end_row();
                            ui.label("Clip Z");
                            ui.horizontal(|ui| {
                                for (value, name) in [(&mut v.clip_min[2], "from"), (&mut v.clip_max[2], "to")] {
                                    let field = egui::DragValue::new(value).speed(0.01).range(0.0..=1.0);
                                    ui.add(field).accessible_name(format!("Clip Z {name}"));
                                }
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

                            let label = ui.label("Index").id;
                            ui.add(crate::ui::slider(&mut s.slice_index, 0..=max_idx)).labelled_by(label);
                            ui.end_row();

                            let label = ui.label("Quantity").id;
                            egui::ComboBox::from_id_salt("scene_vp:slice_qty")
                                .selected_text(s.quantity.label())
                                .show_ui(ui, |ui| {
                                    for q in Quantity::ALL {
                                        ui.selectable_value(&mut s.quantity, q, q.label());
                                    }
                                })
                                .response
                                .labelled_by(label);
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

                            let label = ui.label("Gain (dB)").id;
                            ui.add(crate::ui::slider(&mut s.scale_db, -60.0..=60.0).fixed_decimals(1)).labelled_by(label);
                            ui.end_row();

                            ui.label("X-Ray");
                            crate::ui::checkbox(ui, &mut s.xray_transparency, "Transparent zero");
                            ui.end_row();

                            let label = ui.label("Border").id;
                            crate::ui::checkbox(ui, &mut s.show_border, "").labelled_by(label);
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

                            let label = ui.label("Size").id;
                            ui.add(crate::ui::slider(&mut l.size_scale, 0.25..=2.5).fixed_decimals(2)).labelled_by(label);
                            ui.end_row();

                            let label = ui.label("Range").id;
                            ui.add(
                                crate::ui::slider(&mut l.dynamic_range_db, 15.0..=50.0)
                                    .suffix(" dB")
                                    .fixed_decimals(0),
                            )
                            .labelled_by(label);
                            ui.end_row();

                            let label = ui.label("Iso-dB").id;
                            ui.horizontal(|ui| {
                                crate::ui::checkbox(ui, &mut l.show_contours, "")
                                    .labelled_by(label)
                                    .on_hover_text("Lines of equal gain on the lobes, every so many dB");
                                if l.show_contours {
                                    ui.selectable_value(&mut l.contour_step_db, 3.0, "3");
                                    ui.selectable_value(&mut l.contour_step_db, 5.0, "5");
                                }
                            });
                            ui.end_row();
                        });
                }
                SceneLayer::Overlay(o) => {
                    let flags = &mut o.visibility;
                    let scene = &mut o.scene_overlay.as_ref();
                    ui.weak("Text labels, ports, probes and domain bounds:");
                    crate::ui::checkbox(ui, &mut flags.labels, "Text labels");
                    crate::ui::checkbox(ui, &mut flags.sources, format!("Sources ({})", scene.map(|s| s.sources.len()).unwrap_or(0)));
                    crate::ui::checkbox(ui, &mut flags.probes, format!("Probes ({})", scene.map(|s| s.probes.len()).unwrap_or(0)));
                    crate::ui::checkbox(ui, &mut flags.ntff_boxes, format!("NTFF Huygens boxes ({})", scene.map(|s| s.ntff_probes.len()).unwrap_or(0)));
                    crate::ui::checkbox(ui, &mut flags.pml_bounds, "CPML bounds");
                }
                SceneLayer::Geometry(g) => {
                    if !g.has_scene() {
                        ui.weak("This scenario has no declared scene to display.");
                    }
                    ui.weak("The declared shapes. Materials, cutaway, and selection are in the Inspector.");
                }
                SceneLayer::Mesh(m) => {
                    if !m.has_mesh() {
                        ui.weak("This scenario has no declared scene to mesh.");
                    }
                    ui.weak("The solver's cells. Colour-by and cutaway are in the Inspector.");
                    crate::ui::checkbox(ui, &mut m.show_gridlines, "Grid lines");
                    if m.show_gridlines {
                        ui.add(
                            crate::ui::slider(&mut m.gridline_width, 0.01..=0.15).text("Line width"),
                        );
                    }
                }
                SceneLayer::Gizmos(g) => {
                    ui.weak("Selection, grid planes, rulers, and circuit glyphs from the Inspector.");
                    ui.add(
                        crate::ui::slider(&mut g.style.xray_alpha, 0.0..=1.0)
                            .text("X-ray")
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Opacity of gizmo parts hidden behind geometry");
                }
            });
        }

        crate::ui::panel(ui, "Camera", |ui| {
            ui.horizontal(|ui| {
                if ui
                    .small_button(icon_text(icons::ICON_FIT_SCREEN, "Fit"))
                    .on_hover_text("Frame the whole grid, keeping the view direction")
                    .clicked()
                {
                    let c = &mut *composer;
                    c.frame.fit_camera(&mut c.camera, self.grid_size);
                }
                ui.add(
                    crate::ui::slider(&mut composer.camera.fov_deg, 15.0..=110.0)
                        .prefix("FOV ")
                        .suffix("°")
                        .fixed_decimals(0),
                )
                .accessible_name("Field of view");
            });
            ui.horizontal(|ui| {
                ui.label("Scale");
                for (idx, prefix) in [(0, "X×"), (1, "Y×"), (2, "Z×")] {
                    ui.add(
                        egui::DragValue::new(&mut composer.camera.axis_scale[idx])
                            .prefix(prefix)
                            .speed(0.1)
                            .range(0.25..=20.0)
                            .fixed_decimals(1),
                    )
                    .accessible_name(format!("Scale of {}", ["X", "Y", "Z"][idx]));
                }
                if composer.camera.axis_scale != [1.0, 1.0, 1.0]
                    && ui.small_button("1:1").on_hover_text("Reset axis scale to 1:1:1").clicked()
                {
                    composer.camera.axis_scale = [1.0, 1.0, 1.0];
                }
            });
            ui.weak(
                "Drag: orbit  ·  Right-drag/Shift: pan  ·  Scroll: zoom  ·  Iso / X / Y / Z in the scene",
            );
        });
    }

    /// What is in the scene, and from where it is seen.
    fn description(&self) -> String {
        if self.field_data.is_none() {
            return "Empty, as nothing has been meshed yet".to_owned();
        }
        let view = self.camera_view.map_or("turned by hand".to_owned(), |view| view.label().to_owned());
        let composer = self.composer();
        let has_something = |layer: &&SceneLayer| match layer {
            SceneLayer::Lobe3D(lobe) => lobe.has_pattern(),
            SceneLayer::Geometry(geometry) => geometry.has_scene(),
            SceneLayer::Mesh(mesh) => mesh.has_mesh(),
            _ => true,
        };
        let is_shown = |layer: &&SceneLayer| layer.visible() && layer.opacity() > 0.0 && has_something(layer);
        let layers = composer.layers.iter().rev().filter(is_shown);
        let layers = layers.map(|layer| match layer {
            SceneLayer::Volume(volume) => format!("{} of {}", layer.name(), volume.quantity.label()),
            SceneLayer::Slice3D(slice) => {
                let (axis, cell) = (CameraView::Axis(slice.slice_axis).label(), slice.slice_index);
                format!("{} of {} at cell {cell} along {axis}", layer.name(), slice.quantity.label())
            }
            _ => layer.name().to_owned(),
        });
        let layers = layers.collect::<Vec<_>>().join(", ");
        let size = self.grid_size;
        format!("View: {view}. {} × {} × {} cells. Layers: {layers}", size.x, size.y, size.z)
    }

    fn render_canvas(&mut self, ui: &mut egui::Ui) -> SceneCanvas {
        let available = ui.available_size();
        let desired = egui::Vec2::new(available.x.max(1.0), available.y.max(1.0));
        let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());

        if let Ok(mut composer) = self.composer.lock() {
            // Follow egui's light/dark mode, which the theme picker and the web header set.
            composer.set_viewport(crate::ui::ViewportPalette::of_ui(ui));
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
                let shift = ui.input(|i| i.modifiers.shift);
                if response.dragged_by(egui::PointerButton::Secondary)
                    || response.dragged_by(egui::PointerButton::Middle)
                    || shift
                {
                    let (_, _, right, up) = composer.camera.basis();
                    let tan_half = (0.5 * composer.camera.fov_rad()).tan();
                    let units_per_px =
                        composer.camera.distance * 2.0 * tan_half / rect.height().max(1.0);
                    let shift_vec = -right * (delta.x * units_per_px)
                        + up * (delta.y * units_per_px);
                    composer.camera.target[0] += shift_vec.x;
                    composer.camera.target[1] += shift_vec.y;
                    composer.camera.target[2] += shift_vec.z;
                } else {
                    composer.camera.yaw -= delta.x * 0.005;
                    composer.camera.pitch =
                        (composer.camera.pitch + delta.y * 0.005).clamp(-1.55, 1.55);
                    self.camera_view = None;
                }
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

        crate::ui::describe_view(ui, &response, "3D scene", || self.description());

        ui.painter().rect_stroke(
            rect,
            0.0,
            egui::Stroke::new(1.0, crate::ui::Palette::of_ui(ui).border_strong),
            egui::StrokeKind::Inside,
        );

        let triad = {
            let (_, forward, right, up) = self.composer().camera.basis();
            crate::viewport_3d::draw_axis_triad(ui, rect, right, up, forward)
        };
        if let Some(axis) = triad.clicked {
            if let Ok(mut composer) = self.composer.lock() {
                composer.camera.snap_to_triad(axis);
            }
            self.camera_view = match axis {
                crate::viewport_3d::TriadAxis::PosX => Some(CameraView::Axis(Axis3D::X)),
                crate::viewport_3d::TriadAxis::PosY => Some(CameraView::Axis(Axis3D::Y)),
                crate::viewport_3d::TriadAxis::PosZ => Some(CameraView::Axis(Axis3D::Z)),
                _ => None,
            };
            ui.ctx().request_repaint();
        }

        let aspect = rect.width() / rect.height().max(1.0);
        let view = {
            let c = self.composer();
            c.frame.physical_view(&c.camera, self.grid_size, aspect)
        };
        SceneCanvas {
            rect,
            response,
            view,
            triad_hovered: triad.hovered,
        }
    }
}
