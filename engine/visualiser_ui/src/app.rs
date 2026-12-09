use gpu_common::GpuContext;

use crate::{
    driver::SimulationDriver,
    ec_fdtd_3d_viewer::GridViewer,
    geometry_inspector::{GeometryInspector, GeometryViews, InspectorDisplay},
    layers::SceneLayer,
    lobe_viewer::RadiationLobeViewer,
    scene_viewport::SceneViewport,
    volume_viewer::VolumeViewer,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewerKind {
    Volume3D,
    Slice2D,
    RadiationLobe3D,
}

/// Platform-agnostic EC-FDTD visualiser UI and GPU render pass coordinator.
///
/// Generic over any [`SimulationDriver`] (e.g., [`crate::running_driver::RunningSimDriver`] for
/// live Python/Rust simulations or `page_tests::scenario_ui::ScenarioDriver` for the validation workbench).
/// Contains no windowing (`winit`), threading (`std::thread`), or async runtime dependencies, so
/// the same struct works in a native desktop host, an `eframe` app, or a `wasm32` canvas.
pub struct VisualiserUi<D: SimulationDriver> {
    driver: D,
    grid_viewer: GridViewer,
    volume_viewer: VolumeViewer,
    scene_viewport: SceneViewport,
    lobe_viewer: RadiationLobeViewer,
    /// Explains the driver's declared scene and mesh in the 3D scene.
    geometry_inspector: GeometryInspector,
    show_inspector: bool,
    viewer_kind: ViewerKind,
    show_side_panel: bool,
    show_bottom_panel: bool,
    steps_per_frame: usize,
}

impl<D: SimulationDriver> VisualiserUi<D> {
    pub fn with_driver(device: wgpu::Device, driver: D) -> Self {
        let mut grid_viewer = GridViewer::new(device.clone());
        let mut volume_viewer = VolumeViewer::new(device.clone());
        let mut scene_viewport = SceneViewport::new(device.clone());
        let lobe_viewer = RadiationLobeViewer::new(device);

        let data = driver.field_data();
        let suggested_z = driver.suggested_z_slice();
        grid_viewer.set_field_data(data.clone());
        grid_viewer.set_z_slice(suggested_z);
        volume_viewer.set_field_data(data.clone());
        scene_viewport.set_field_data(data);
        scene_viewport.set_suggested_z_slice(suggested_z);

        let show_side_panel = driver.has_side_panel();

        Self {
            driver,
            grid_viewer,
            volume_viewer,
            scene_viewport,
            lobe_viewer,
            geometry_inspector: GeometryInspector::default(),
            show_inspector: true,
            viewer_kind: ViewerKind::Volume3D,
            show_side_panel,
            show_bottom_panel: true,
            steps_per_frame: 16,
        }
    }

    pub fn driver(&self) -> &D {
        &self.driver
    }

    pub fn driver_mut(&mut self) -> &mut D {
        &mut self.driver
    }

    pub fn into_driver(self) -> D {
        self.driver
    }

    pub fn viewer_kind(&self) -> ViewerKind {
        self.viewer_kind
    }

    pub fn scene_viewport_mut(&mut self) -> &mut SceneViewport {
        &mut self.scene_viewport
    }

    /// Lets the geometry inspector bake and read back the equivalent circuit on `gpu`.
    pub fn set_inspector_gpu(&mut self, gpu: GpuContext) {
        self.geometry_inspector.set_gpu(gpu);
    }

    pub fn geometry_inspector(&self) -> &GeometryInspector {
        &self.geometry_inspector
    }

    /// Whether the geometry inspector panel is open (it only shows while there is a scene).
    pub fn show_inspector(&self) -> bool {
        self.show_inspector
    }

    pub fn set_show_inspector(&mut self, show: bool) {
        self.show_inspector = show;
    }

    pub fn inspector_display(&self) -> InspectorDisplay {
        self.geometry_inspector.display()
    }

    pub fn set_inspector_display(&mut self, display: InspectorDisplay) {
        self.geometry_inspector.set_display(display);
    }

    /// Visibility of the 3D scene's geometry layers: the declared shapes, the Yee mesh, and the
    /// inspector gizmos. `None` leaves a layer as it is.
    pub fn set_geometry_layers(
        &mut self,
        geometry: Option<bool>,
        mesh: Option<bool>,
        gizmos: Option<bool>,
    ) {
        let mut composer = self.scene_viewport.composer();
        for layer in &mut composer.layers {
            let visible = match layer {
                SceneLayer::Geometry(_) => geometry,
                SceneLayer::Mesh(_) => mesh,
                SceneLayer::Gizmos(_) => gizmos,
                _ => None,
            };
            if let Some(v) = visible {
                layer.set_visible(v);
            }
        }
    }

    /// Visibility of the geometry, mesh and gizmo layers.
    pub fn geometry_layers(&self) -> (bool, bool, bool) {
        let composer = self.scene_viewport.composer();
        let find = |pick: fn(&SceneLayer) -> bool| {
            composer
                .layers
                .iter()
                .find(|l| pick(l))
                .is_some_and(SceneLayer::visible)
        };
        (
            find(|l| matches!(l, SceneLayer::Geometry(_))),
            find(|l| matches!(l, SceneLayer::Mesh(_))),
            find(|l| matches!(l, SceneLayer::Gizmos(_))),
        )
    }

    /// Loads the driver's scene geometry into the inspector and the composer's geometry
    /// layers when it changed.
    fn sync_scene_geometry(&mut self) {
        let geometry = self.driver.scene_geometry();
        if self.geometry_inspector.set_geometry(geometry) {
            let g = self.geometry_inspector.geometry();
            self.scene_viewport
                .composer()
                .set_geometry(g.map(|g| (&g.scene, &g.discrete, &g.report)));
            self.geometry_inspector.repush_cell_colors();
        }
    }

    pub fn set_viewer_kind(&mut self, kind: ViewerKind) {
        self.viewer_kind = kind;
    }

    pub fn steps_per_frame(&self) -> usize {
        self.steps_per_frame
    }

    pub fn set_steps_per_frame(&mut self, steps: usize) {
        self.steps_per_frame = steps.clamp(1, 256);
    }

    pub fn set_show_side_panel(&mut self, show: bool) {
        self.show_side_panel = show;
    }

    pub fn set_show_bottom_panel(&mut self, show: bool) {
        self.show_bottom_panel = show;
    }

    pub fn grid_viewer(&self) -> &GridViewer {
        &self.grid_viewer
    }

    pub fn grid_viewer_mut(&mut self) -> &mut GridViewer {
        &mut self.grid_viewer
    }

    pub fn volume_viewer(&self) -> &VolumeViewer {
        &self.volume_viewer
    }

    pub fn volume_viewer_mut(&mut self) -> &mut VolumeViewer {
        &mut self.volume_viewer
    }

    /// Rebinds the 2D and 3D viewers to the driver's current GPU grid buffers.
    pub fn rebind_viewers(&mut self) {
        let data = self.driver.field_data();
        let suggested_z = self.driver.suggested_z_slice();
        self.grid_viewer.set_field_data(data.clone());
        self.grid_viewer.set_z_slice(suggested_z);
        self.volume_viewer.set_field_data(data.clone());
        self.scene_viewport.set_field_data(data);
        self.scene_viewport.set_suggested_z_slice(suggested_z);
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.grid_viewer.on_egui_init(renderer, target_format);
        self.volume_viewer.on_egui_init(renderer, target_format);
        self.scene_viewport.on_egui_init(renderer, target_format);
        self.lobe_viewer.on_egui_init(renderer, target_format);
    }

    pub fn render_ui(&mut self, ui: &mut egui::Ui) {
        if self.driver.status().is_running {
            self.driver.step(self.steps_per_frame.max(1));
            if self.driver.status().is_running {
                ui.ctx().request_repaint();
            }
        }
        if self.driver.poll_async() {
            ui.ctx().request_repaint();
        }

        self.render_menu_bar(ui);
        if self.driver.take_grid_rebind() {
            self.rebind_viewers();
            ui.ctx().request_repaint();
        }

        if self.driver.has_side_panel() && self.show_side_panel {
            egui::Panel::right("visualiser:side_panel")
                .resizable(true)
                .default_size(400.0)
                .min_size(300.0)
                .show(ui, |ui| {
                    if self.driver.render_side_panel(ui) || self.driver.take_grid_rebind() {
                        self.rebind_viewers();
                        ui.ctx().request_repaint();
                    }
                });
        }

        if self.viewer_kind == ViewerKind::Volume3D {
            self.sync_scene_geometry();
        }
        let inspecting = self.viewer_kind == ViewerKind::Volume3D
            && self.geometry_inspector.geometry().is_some();
        if inspecting && self.show_inspector {
            egui::Panel::left("visualiser:geometry_inspector")
                .resizable(true)
                .default_size(340.0)
                .min_size(260.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("visualiser:geometry_inspector_scroll")
                        .show(ui, |ui| {
                            let mut composer = self.scene_viewport.composer();
                            self.geometry_inspector.ui(ui, &mut composer);
                        });
                });
        }

        if self.driver.has_bottom_panel() && self.show_bottom_panel {
            egui::Panel::bottom("visualiser:bottom_panel")
                .resizable(true)
                .default_size(240.0)
                .min_size(140.0)
                .show(ui, |ui| {
                    self.driver.render_bottom_panel(ui);
                });
        }

        egui::CentralPanel::default().show(ui, |ui| {
            let status = self.driver.status();
            ui.horizontal(|ui| {
                ui.heading("EC-FDTD 3D Viewer");
                ui.separator();
                let sz = status.grid_size;
                let pml_str = if status.pml_enabled {
                    "CPML On"
                } else {
                    "CPML Off"
                };
                ui.label(format!(
                    "Active: {} ({}×{}×{}, {pml_str})  ·  Step: {}",
                    status.title, sz.x, sz.y, sz.z, status.current_step,
                ));
            });

            ui.horizontal(|ui| {
                if status.can_step {
                    if !status.is_running {
                        if ui.button("Start").clicked() {
                            self.driver.set_running(true);
                            ui.ctx().request_repaint();
                        }
                    } else if ui.button("Stop").clicked() {
                        self.driver.set_running(false);
                    }
                    if ui.button("Step").clicked() {
                        self.driver.step(1);
                        ui.ctx().request_repaint();
                    }
                }
                if status.can_reset && ui.button("Reset").clicked() {
                    self.driver.reset();
                    ui.ctx().request_repaint();
                }
                if status.can_step {
                    ui.separator();
                    ui.label("Steps/frame:");
                    ui.add(egui::DragValue::new(&mut self.steps_per_frame).range(1..=256));
                }
                if status.can_step || status.can_reset {
                    ui.separator();
                }
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Volume3D, "3D scene");
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Slice2D, "2D slice");
                ui.selectable_value(
                    &mut self.viewer_kind,
                    ViewerKind::RadiationLobe3D,
                    "3D lobe",
                );
                if inspecting {
                    ui.separator();
                    ui.toggle_value(&mut self.show_inspector, "Geometry")
                        .on_hover_text("The declared scene, its mesh, and the inspector");
                }
                if self.driver.has_side_panel() {
                    ui.separator();
                    ui.toggle_value(&mut self.show_side_panel, self.driver.side_panel_title());
                }
                if self.driver.has_bottom_panel() {
                    ui.toggle_value(&mut self.show_bottom_panel, self.driver.bottom_panel_title());
                }
                self.driver
                    .render_toolbar_actions(ui, &mut self.show_side_panel);
                if self.driver.take_grid_rebind() {
                    self.rebind_viewers();
                    ui.ctx().request_repaint();
                }
            });

            if let Some(err) = &status.last_error {
                ui.colored_label(egui::Color32::RED, format!("Error: {err}"));
            }

            ui.separator();
            let overlay = self.driver.scene_overlay().cloned();
            let vis = self
                .driver
                .overlay_visibility()
                .unwrap_or_default();
            let pattern_3d = self.driver.radiation_pattern_3d();
            self.scene_viewport.set_scene_overlay(overlay.clone(), vis);
            self.scene_viewport.set_radiation_pattern(pattern_3d.clone());
            self.volume_viewer.set_scene_overlay(overlay.clone(), vis);
            self.grid_viewer.set_scene_overlay(overlay, vis);
            self.lobe_viewer.set_pattern(pattern_3d);
            match self.viewer_kind {
                ViewerKind::Volume3D => {
                    if let Some(canvas) = self.scene_viewport.render(ui) {
                        let views = GeometryViews::of(&self.scene_viewport.composer());
                        self.geometry_inspector.on_canvas(ui, &canvas, views);
                    }
                    if inspecting {
                        self.geometry_inspector
                            .sync_composer(&mut self.scene_viewport.composer());
                    }
                }
                ViewerKind::Slice2D => self.grid_viewer.render(ui),
                ViewerKind::RadiationLobe3D => self.lobe_viewer.render(ui),
            }
        });
    }

    /// Synchronizes any updated grid buffer handles into `egui_wgpu::Renderer::callback_resources`.
    ///
    /// Call once per frame after [`Self::render_ui`] (e.g. inside `eframe::App::ui` via
    /// `wgpu_render_state.renderer.write()` or before `renderer.update_buffers` in a custom host).
    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.volume_viewer.sync_renderer(renderer);
        self.scene_viewport.sync_renderer(renderer);
        self.grid_viewer.sync_renderer(renderer);
        self.lobe_viewer.sync_renderer(renderer);
    }

    pub fn on_command_encoder(
        &mut self,
        _command_encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        self.sync_renderer(renderer);
    }

    fn render_menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("visualiser:menu_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                self.driver
                    .render_menu_items(ui, &mut self.show_side_panel);

                ui.menu_button("View", |ui| {
                    if ui
                        .selectable_label(self.viewer_kind == ViewerKind::Volume3D, "3D Volume")
                        .clicked()
                    {
                        self.viewer_kind = ViewerKind::Volume3D;
                        ui.close();
                    }
                    if ui
                        .selectable_label(self.viewer_kind == ViewerKind::Slice2D, "2D Slice")
                        .clicked()
                    {
                        self.viewer_kind = ViewerKind::Slice2D;
                        ui.close();
                    }
                    if ui
                        .selectable_label(
                            self.viewer_kind == ViewerKind::RadiationLobe3D,
                            "3D Radiation Lobe",
                        )
                        .clicked()
                    {
                        self.viewer_kind = ViewerKind::RadiationLobe3D;
                        ui.close();
                    }
                    if self.driver.has_bottom_panel() {
                        ui.separator();
                        ui.checkbox(&mut self.show_bottom_panel, "Show Plots Panel");
                    }
                });
            });
        });
    }
}
