use gpu_common::GpuContext;

use crate::{
    camera::CameraView,
    driver::WorkbenchPage,
    geometry_inspector::{GeometryInspector, GeometryViews, InspectorDisplay},
    layers::SceneLayer,
    overlays::{OverlayVisibility, SceneOverlay, format_time_si},
    plot_panel::PolarPlotState,
    profiler_panel::{self, SharedProfiler},
    scene_viewport::SceneViewport,
    ui::{self, Action, Actions, Dock, DockLayout, TabId, TabSpec, Tone, dock_label},
};

/// Platform-agnostic EC-FDTD workbench: the layered 3D scene, with docks of tabs around it.
///
/// Generic over any [`WorkbenchPage`] (e.g., [`crate::running_driver::RunningSimDriver`] for
/// live Python/Rust simulations or `page_tests::scenario_ui::ScenarioDriver` for the validation
/// workbench). The shell adds Setup, Metrics, Plots, Geometry and Layers tabs for whatever the
/// page's source describes, around the page's own tabs.
/// Contains no windowing (`winit`), threading (`std::thread`), or async runtime dependencies, so
/// the same struct works in a native desktop host, an `eframe` app, or a `wasm32` canvas.
pub struct VisualiserUi<D: WorkbenchPage> {
    driver: D,
    /// The layered 3D scene: field volume, slices, radiation lobe, geometry and overlays.
    scene_viewport: SceneViewport,
    /// Explains the driver's declared scene and mesh in the 3D scene.
    geometry_inspector: GeometryInspector,
    /// Which docks are open and which tab each shows.
    docks: DockLayout,
    steps_per_frame: usize,
    /// Which overlay categories are drawn, and which element is highlighted.
    overlay_visibility: OverlayVisibility,
    /// The Plots tab's selected plot and polar-plot view.
    plot_idx: usize,
    polar_state: PolarPlotState,
    /// The host's profiler, if it offers one: the menu bar then switches between the workspace
    /// and the profiler.
    profiler: Option<SharedProfiler>,
}

impl<D: WorkbenchPage> VisualiserUi<D> {
    pub fn with_driver(device: wgpu::Device, driver: D) -> Self {
        let mut scene_viewport = SceneViewport::new(device);

        let data = driver.field_data();
        let suggested_z = driver.suggested_z_slice();
        scene_viewport.set_field_data(data);
        scene_viewport.set_suggested_z_slice(suggested_z);

        Self {
            driver,
            scene_viewport,
            geometry_inspector: GeometryInspector::default(),
            docks: DockLayout::default(),
            steps_per_frame: 16,
            overlay_visibility: OverlayVisibility::default(),
            plot_idx: 0,
            polar_state: PolarPlotState::default(),
            profiler: None,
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

    pub fn scene_viewport_mut(&mut self) -> &mut SceneViewport {
        &mut self.scene_viewport
    }

    pub fn overlay_visibility(&self) -> OverlayVisibility {
        self.overlay_visibility
    }

    pub fn set_overlay_visibility(&mut self, vis: OverlayVisibility) {
        self.overlay_visibility = vis;
    }

    pub fn overlay_visibility_mut(&mut self) -> &mut OverlayVisibility {
        &mut self.overlay_visibility
    }

    /// Lets the geometry inspector bake and read back the equivalent circuit on `gpu`.
    pub fn set_inspector_gpu(&mut self, gpu: GpuContext) {
        self.geometry_inspector.set_gpu(gpu);
    }

    pub fn geometry_inspector(&self) -> &GeometryInspector {
        &self.geometry_inspector
    }

    /// Whether the geometry inspector is showing: the left dock is open on its Geometry tab,
    /// which is only offered while the 3D scene has a declared scene.
    pub fn show_inspector(&self) -> bool {
        self.docks.is_open(Dock::Left) && self.active_tab(Dock::Left) == Some(TabId::GEOMETRY)
    }

    /// Opens the left dock on the geometry inspector, or closes the left dock.
    pub fn set_show_inspector(&mut self, show: bool) {
        if show {
            self.focus_tab(TabId::GEOMETRY);
        } else {
            self.docks.set_open(Dock::Left, false);
        }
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

    /// The standard view the 3D camera is on, or `None` once it has been orbited away from it.
    pub fn camera_view(&self) -> Option<CameraView> {
        self.scene_viewport.camera_view()
    }

    /// Turns the 3D camera to the isometric view or straight down an axis.
    pub fn snap_camera(&mut self, view: CameraView) {
        self.scene_viewport.snap_camera(view);
    }

    pub fn steps_per_frame(&self) -> usize {
        self.steps_per_frame
    }

    pub fn set_steps_per_frame(&mut self, steps: usize) {
        self.steps_per_frame = steps.clamp(1, 256);
    }

    pub fn dock_open(&self, dock: Dock) -> bool {
        self.docks.is_open(dock)
    }

    pub fn set_dock_open(&mut self, dock: Dock, open: bool) {
        self.docks.set_open(dock, open);
    }

    /// Every tab on offer this frame: the page's, then the shell's own, each only when the source
    /// has something for it: Setup (an overlay), Metrics and Plots (a report), Geometry (a
    /// declared scene), and always the 3D scene's Layers.
    pub fn tabs(&self) -> Vec<TabSpec> {
        let mut tabs = self.driver.tabs();
        if self.driver.scene_overlay().is_some() {
            tabs.push(TabSpec::new(TabId::SETUP, "Setup", Dock::Right));
        }
        let report = self.driver.report();
        if report.is_some_and(ui::has_metrics) {
            tabs.push(TabSpec::new(TabId::METRICS, "Metrics", Dock::Right));
        }
        if report.is_some_and(|r| !r.plots.is_empty()) || !self.driver.polar_plots().is_empty() {
            tabs.push(TabSpec::new(TabId::PLOTS, "Plots", Dock::Bottom));
        }
        if self.inspecting() {
            tabs.push(TabSpec::new(TabId::GEOMETRY, "Geometry", Dock::Left));
        }
        tabs.push(TabSpec::new(TabId::LAYERS, "Layers", Dock::Left));
        tabs
    }

    /// The tab `dock` shows, or `None` when it has no tabs.
    pub fn active_tab(&self, dock: Dock) -> Option<TabId> {
        self.docks.active(dock, &self.tabs())
    }

    /// Opens the dock offering tab `id` and selects it. A shell tab not on offer yet (Geometry
    /// before the scene geometry arrives, Metrics before a report) is selected in its own dock and
    /// shows once it is offered. Does nothing for a page tab no dock offers.
    pub fn focus_tab(&mut self, id: TabId) {
        let dock = self
            .tabs()
            .into_iter()
            .find(|t| t.id == id)
            .map(|t| t.dock)
            .or_else(|| id.built_in_dock());
        if let Some(dock) = dock {
            self.docks.focus(dock, id);
        }
    }

    /// Rebinds the 3D scene to the driver's current GPU grid buffers.
    pub fn rebind_viewers(&mut self) {
        let data = self.driver.field_data();
        let suggested_z = self.driver.suggested_z_slice();
        self.scene_viewport.set_field_data(data);
        self.scene_viewport.set_suggested_z_slice(suggested_z);
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.scene_viewport.on_egui_init(renderer, target_format);
    }

    /// Draws one frame: steps a running source, lets the menus and tabs queue [`Action`]s,
    /// applies them, polls the source once, then draws the viewport.
    /// Offers `profiler` in the menu bar, as a tab beside the workspace. Give every page of a
    /// host a clone of the same handle.
    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = Some(profiler);
    }

    pub fn render_ui(&mut self, ui: &mut egui::Ui) {
        if self.driver.status().is_running {
            self.driver.step(self.steps_per_frame.max(1));
            if self.driver.status().is_running {
                ui.ctx().request_repaint();
            }
        }

        let mut actions = Actions::default();
        self.render_menu_bar(ui, &mut actions);

        if let Some(profiler) = self.profiler.clone().filter(SharedProfiler::showing) {
            // The simulation keeps running behind the profiler; only the workspace is not drawn.
            egui::CentralPanel::default().show(ui, |ui| {
                self.apply_actions(actions, ui.ctx());
                self.poll_driver(ui.ctx());
                profiler.ui(ui);
            });
            return;
        }

        self.sync_scene_geometry();
        let overlay = self.grouped_overlay();
        let tabs = self.tabs();
        // egui lays panels out in the order they are shown: the side docks first, so the bottom
        // dock spans only the space between them.
        for dock in [Dock::Right, Dock::Left, Dock::Bottom] {
            let driver = &mut self.driver;
            let inspector = &mut self.geometry_inspector;
            let viewport = &mut self.scene_viewport;
            let vis = &mut self.overlay_visibility;
            let plot_idx = &mut self.plot_idx;
            let polar_state = &mut self.polar_state;
            let actions = &mut actions;
            self.docks.show(ui, dock, &tabs, |ui, id| match id {
                TabId::SETUP => {
                    let status = driver.status();
                    if let Some(overlay) = &overlay {
                        ui::setup_tab(ui, &status.title, overlay, status.current_step, vis);
                    }
                }
                TabId::METRICS => {
                    if let Some(report) = driver.report() {
                        ui::metrics_tab(ui, report);
                    }
                }
                TabId::PLOTS => {
                    let polar = driver.polar_plots();
                    ui::plots_tab(ui, driver.report(), polar, plot_idx, polar_state);
                }
                TabId::LAYERS => {
                    egui::ScrollArea::vertical()
                        .id_salt("visualiser:layers_scroll")
                        .show(ui, |ui| viewport.layers_ui(ui));
                }
                TabId::GEOMETRY => {
                    egui::ScrollArea::vertical()
                        .id_salt("visualiser:geometry_inspector_scroll")
                        .show(ui, |ui| inspector.ui(ui, &mut viewport.composer()));
                }
                _ => driver.tab_ui(id, ui, actions),
            });
        }

        egui::CentralPanel::default().show(ui, |ui| {
            self.render_header(ui, &mut actions);
            self.apply_actions(actions, ui.ctx());
            self.poll_driver(ui.ctx());
            self.render_viewport(ui);
        });
    }

    /// Whether there is a declared scene for the geometry inspector to explain.
    fn inspecting(&self) -> bool {
        self.geometry_inspector.geometry().is_some()
    }

    /// Title and status line, then the toolbar: playback, camera views, dock toggles and the
    /// page's own toolbar widgets.
    fn render_header(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
        let status = self.driver.status();
        ui.horizontal(|ui| {
            ui.heading(&status.title);
            ui.add_space(6.0);
            let sz = status.grid_size;
            ui::chip(ui, format!("{} × {} × {}", sz.x, sz.y, sz.z))
                .on_hover_text("Grid size in cells");
            let pml = if status.pml_enabled {
                "CPML on"
            } else {
                "CPML off"
            };
            ui::chip(ui, pml);
            ui::chip(ui, format!("Step {}", status.current_step));
            if let Some(overlay) = self.driver.scene_overlay()
                && overlay.metadata.dt > 0.0
            {
                let t = status.current_step as f64 * overlay.metadata.dt;
                ui::chip(ui, format!("t = {}", format_time_si(t)));
            }
        });
        ui.add_space(2.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui::playback_bar(ui, &status, &mut self.steps_per_frame, actions);
            let viewport = &self.scene_viewport;
            ui::camera_bar(ui, viewport.camera_view(), viewport.snap_axis(), actions);
            self.driver.toolbar_ui(ui, actions);
        });

        if let Some(err) = &status.last_error {
            ui.colored_label(
                Tone::Fail.in_ui(ui),
                ui::icon_text(ui::icons::ICON_ERROR, format!("Error: {err}")),
            );
        }
        ui.add_space(2.0);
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
                Action::SnapCamera(view) => self.scene_viewport.snap_camera(view),
                Action::ShowDock(dock, open) => self.docks.set_open(dock, open),
                Action::FocusTab(id) => self.focus_tab(id),
            }
        }
        ctx.request_repaint();
    }

    /// The frame's single [`crate::driver::SimSource::poll`]: rebinds the 3D scene and drops the
    /// stale highlight if the grid was replaced, brings forward the tabs the page asks for, and
    /// keeps repainting while the source asks to.
    fn poll_driver(&mut self, ctx: &egui::Context) {
        let events = self.driver.poll();
        if events.grid_replaced {
            self.rebind_viewers();
            self.overlay_visibility.highlighted = None;
        }
        let focus = self.driver.take_focus_requests();
        if events.repaint || events.grid_replaced || !focus.is_empty() {
            ctx.request_repaint();
        }
        for id in focus {
            self.focus_tab(id);
        }
    }

    /// The source's overlay, with its PEC sheets and lumped elements grouped by the declaration
    /// behind each when the source has a declared scene (see
    /// [`SceneOverlay::group_by_declaration`]).
    fn grouped_overlay(&self) -> Option<SceneOverlay> {
        let mut overlay = self.driver.scene_overlay()?.clone();
        if let Some(g) = self.geometry_inspector.geometry() {
            overlay.group_by_declaration(&g.scene, &g.report);
        }
        Some(overlay)
    }

    /// Pushes the source's overlays and radiation pattern into the 3D scene and draws it.
    fn render_viewport(&mut self, ui: &mut egui::Ui) {
        let overlay = self.grouped_overlay();
        if let Some(overlay) = &overlay {
            self.overlay_visibility.clamp_highlight(overlay);
        }
        self.scene_viewport
            .set_scene_overlay(overlay, self.overlay_visibility);
        self.scene_viewport
            .set_radiation_pattern(self.driver.radiation_pattern_3d());
        if let Some(canvas) = self.scene_viewport.render(ui) {
            let views = GeometryViews::of(&self.scene_viewport.composer());
            self.geometry_inspector.on_canvas(ui, &canvas, views);
        }
        if self.inspecting() {
            self.geometry_inspector
                .sync_composer(&mut self.scene_viewport.composer());
        }
    }

    /// Synchronizes any updated grid buffer handles into `egui_wgpu::Renderer::callback_resources`.
    ///
    /// Call once per frame after [`Self::render_ui`] (e.g. inside `eframe::App::ui` via
    /// `wgpu_render_state.renderer.write()` or before `renderer.update_buffers` in a custom host).
    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.scene_viewport.sync_renderer(renderer);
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
                if let Some(profiler) = &self.profiler {
                    let showing = profiler.showing();
                    if ui::tab(
                        ui,
                        !showing,
                        ui::icon_text(ui::icons::ICON_DASHBOARD, "Workspace"),
                    )
                    .on_hover_text("The simulation's views and controls")
                    .clicked()
                    {
                        profiler.show(false);
                    }
                    let shortcut = ui.ctx().format_shortcut(&profiler_panel::SHORTCUT);
                    if ui::tab(
                        ui,
                        showing,
                        ui::icon_text(ui::icons::ICON_SPEED, "Profiler"),
                    )
                    .on_hover_text(format!(
                        "CPU and GPU time on one timeline, a flamegraph, and why the GPU sat \
                             idle: {shortcut}"
                    ))
                    .clicked()
                    {
                        profiler.show(true);
                    }
                    if showing {
                        return;
                    }
                    ui.separator();
                }
                self.driver.menu_ui(ui, actions);
                ui.menu_button("Panels", |ui| {
                    let tabs = self.tabs();
                    for dock in Dock::ALL {
                        let Some(label) = dock_label(&tabs, dock) else {
                            continue;
                        };
                        let mut open = self.docks.is_open(dock);
                        let text = format!("{}: {label}", dock.name());
                        if ui.checkbox(&mut open, text).changed() {
                            actions.push(Action::ShowDock(dock, open));
                        }
                    }
                });
            });
        });
    }
}
