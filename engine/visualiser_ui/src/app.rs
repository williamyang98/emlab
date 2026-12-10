use gpu_common::GpuContext;

use crate::{
    driver::SimulationDriver,
    ec_fdtd_3d_viewer::GridViewer,
    geometry_inspector::{GeometryInspector, GeometryViews, InspectorDisplay},
    layers::SceneLayer,
    lobe_viewer::RadiationLobeViewer,
    scene_viewport::SceneViewport,
    ui::{self, Action, Actions, Panel, Tone},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewerKind {
    Volume3D,
    Slice2D,
    RadiationLobe3D,
}

impl ViewerKind {
    pub const ALL: [ViewerKind; 3] = [
        ViewerKind::Volume3D,
        ViewerKind::Slice2D,
        ViewerKind::RadiationLobe3D,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ViewerKind::Volume3D => "3D scene",
            ViewerKind::Slice2D => "2D slice",
            ViewerKind::RadiationLobe3D => "3D lobe",
        }
    }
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
        let mut scene_viewport = SceneViewport::new(device.clone());
        let lobe_viewer = RadiationLobeViewer::new(device);

        let data = driver.field_data();
        let suggested_z = driver.suggested_z_slice();
        grid_viewer.set_field_data(data.clone());
        grid_viewer.set_z_slice(suggested_z);
        scene_viewport.set_field_data(data);
        scene_viewport.set_suggested_z_slice(suggested_z);

        let show_side_panel = driver.has_side_panel();

        Self {
            driver,
            grid_viewer,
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

    /// Rebinds the 2D and 3D viewers to the driver's current GPU grid buffers.
    pub fn rebind_viewers(&mut self) {
        let data = self.driver.field_data();
        let suggested_z = self.driver.suggested_z_slice();
        self.grid_viewer.set_field_data(data.clone());
        self.grid_viewer.set_z_slice(suggested_z);
        self.scene_viewport.set_field_data(data);
        self.scene_viewport.set_suggested_z_slice(suggested_z);
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.grid_viewer.on_egui_init(renderer, target_format);
        self.scene_viewport.on_egui_init(renderer, target_format);
        self.lobe_viewer.on_egui_init(renderer, target_format);
    }

    /// Draws one frame: steps a running driver, lets the driver's menus and panels queue
    /// [`Action`]s, applies them, polls the driver once, then draws the viewport.
    pub fn render_ui(&mut self, ui: &mut egui::Ui) {
        if self.driver.status().is_running {
            self.driver.step(self.steps_per_frame.max(1));
            if self.driver.status().is_running {
                ui.ctx().request_repaint();
            }
        }

        let mut actions = Actions::default();
        self.render_menu_bar(ui, &mut actions);

        if self.driver.has_side_panel() && self.show_side_panel {
            egui::Panel::right("visualiser:side_panel")
                .resizable(true)
                .default_size(400.0)
                .min_size(300.0)
                .show(ui, |ui| self.driver.render_side_panel(ui, &mut actions));
        }

        if self.viewer_kind == ViewerKind::Volume3D {
            self.sync_scene_geometry();
        }
        if self.inspecting() && self.show_inspector {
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
                .show(ui, |ui| self.driver.render_bottom_panel(ui, &mut actions));
        }

        egui::CentralPanel::default().show(ui, |ui| {
            self.render_header(ui, &mut actions);
            self.apply_actions(actions, ui.ctx());
            self.poll_driver(ui.ctx());
            self.render_viewport(ui);
        });
    }

    /// Whether the 3D scene is shown with a declared scene the geometry inspector can explain.
    fn inspecting(&self) -> bool {
        self.viewer_kind == ViewerKind::Volume3D && self.geometry_inspector.geometry().is_some()
    }

    /// Title and status line, then the toolbar: playback, viewer switcher, panel toggles and the
    /// driver's own toolbar actions.
    fn render_header(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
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
            ui::playback_bar(ui, &status, &mut self.steps_per_frame, actions);
            if status.can_step || status.can_reset {
                ui.separator();
            }
            ui::view_switcher(ui, self.viewer_kind, actions);
            if self.inspecting() {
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
            self.driver.render_toolbar_actions(ui, actions);
        });

        if let Some(err) = &status.last_error {
            ui.colored_label(Tone::Fail.in_ui(ui), format!("Error: {err}"));
        }
        ui.separator();
    }

    /// Applies the actions queued this frame, in order.
    fn apply_actions(&mut self, actions: Actions, ctx: &egui::Context) {
        if actions.is_empty() {
            return;
        }
        for action in actions {
            match action {
                Action::SetRunning(running) => self.driver.set_running(running),
                Action::Step(steps) => self.driver.step(steps),
                Action::Reset => self.driver.reset(),
                Action::SetView(kind) => self.viewer_kind = kind,
                Action::ShowPanel(Panel::Side, show) => self.show_side_panel = show,
                Action::ShowPanel(Panel::Bottom, show) => self.show_bottom_panel = show,
                Action::ShowPanel(Panel::Inspector, show) => self.show_inspector = show,
            }
        }
        ctx.request_repaint();
    }

    /// The frame's single [`SimulationDriver::poll`]: rebinds the viewers if the grid was
    /// replaced and keeps repainting while the driver asks to.
    fn poll_driver(&mut self, ctx: &egui::Context) {
        let events = self.driver.poll();
        if events.grid_replaced {
            self.rebind_viewers();
        }
        if events.repaint || events.grid_replaced {
            ctx.request_repaint();
        }
    }

    /// Pushes the driver's overlays and radiation pattern into the viewers and draws the active one.
    fn render_viewport(&mut self, ui: &mut egui::Ui) {
        let overlay = self.driver.scene_overlay().cloned();
        let vis = self.driver.overlay_visibility().unwrap_or_default();
        let pattern_3d = self.driver.radiation_pattern_3d();
        self.scene_viewport.set_scene_overlay(overlay.clone(), vis);
        self.scene_viewport.set_radiation_pattern(pattern_3d.clone());
        self.grid_viewer.set_scene_overlay(overlay, vis);
        self.lobe_viewer.set_pattern(pattern_3d);
        match self.viewer_kind {
            ViewerKind::Volume3D => {
                if let Some(canvas) = self.scene_viewport.render(ui) {
                    let views = GeometryViews::of(&self.scene_viewport.composer());
                    self.geometry_inspector.on_canvas(ui, &canvas, views);
                }
                if self.inspecting() {
                    self.geometry_inspector
                        .sync_composer(&mut self.scene_viewport.composer());
                }
            }
            ViewerKind::Slice2D => self.grid_viewer.render(ui),
            ViewerKind::RadiationLobe3D => self.lobe_viewer.render(ui),
        }
    }

    /// Synchronizes any updated grid buffer handles into `egui_wgpu::Renderer::callback_resources`.
    ///
    /// Call once per frame after [`Self::render_ui`] (e.g. inside `eframe::App::ui` via
    /// `wgpu_render_state.renderer.write()` or before `renderer.update_buffers` in a custom host).
    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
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

    fn render_menu_bar(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
        egui::Panel::top("visualiser:menu_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                self.driver.render_menu_items(ui, actions);

                ui.menu_button("View", |ui| {
                    for kind in ViewerKind::ALL {
                        if ui
                            .selectable_label(self.viewer_kind == kind, kind.label())
                            .clicked()
                        {
                            actions.push(Action::SetView(kind));
                            ui.close();
                        }
                    }
                    ui.separator();
                    if self.driver.has_side_panel() {
                        let title = format!("Show {}", self.driver.side_panel_title());
                        ui.checkbox(&mut self.show_side_panel, title);
                    }
                    if self.driver.has_bottom_panel() {
                        let title = format!("Show {}", self.driver.bottom_panel_title());
                        ui.checkbox(&mut self.show_bottom_panel, title);
                    }
                    if self.geometry_inspector.geometry().is_some() {
                        ui.checkbox(&mut self.show_inspector, "Show Geometry Inspector");
                    }
                });
            });
        });
    }
}
