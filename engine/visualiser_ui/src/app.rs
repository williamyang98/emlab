use gpu_common::GpuContext;

use crate::{
    camera::CameraView,
    driver::WorkbenchPage,
    geometry_inspector::{GeometryInspector, GeometryViews, InspectorDisplay},
    layers::SceneLayer,
    overlays::{OverlayVisibility, SceneOverlay, format_time_si},
    profiler_panel::{self, SharedProfiler},
    scene_viewport::SceneViewport,
    ui::{
        self, Action, Actions, Dock, DockLayout, OtherParts, PartView, StyleGallery, TabId, TabSpec, Tone,
        ViewBar, ViewId, ViewTab, dock_label, is_all_center,
    },
};

/// Opens and closes the style gallery: every palette colour and widget in both themes.
pub const GALLERY_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(
    egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT),
    egui::Key::G,
);

/// Platform-agnostic EC-FDTD workbench shell: standardised `[<Page Tabs>, Workbench, Profiler]`
/// tabs, with docks of tabs around the 3D scene in `Workbench` and page-specific tabs (plots,
/// tables, metrics, descriptions, controls) in the page's own view.
///
/// Generic over any [`WorkbenchPage`] (e.g., `page_remote::RemoteViewer` for live Python/Rust
/// simulations, `page_tests_3d::scenario_ui::ScenarioDriver` for the validation workbench, or
/// `phased_array_3d::PhasedArray3dDriver`). Contains no windowing (`winit`), threading
/// (`std::thread`), or async runtime dependencies, so the same struct works in a native desktop
/// host, an `eframe` app, or a `wasm32` canvas.
pub struct VisualiserUi<D: WorkbenchPage> {
    driver: D,
    /// The layered 3D scene: field volume, slices, radiation lobe, geometry and overlays.
    scene_viewport: SceneViewport,
    /// Explains the driver's declared scene and mesh in the 3D scene.
    geometry_inspector: GeometryInspector,
    /// The view shown when the profiler is not: [`ViewId::WORKBENCH`] or one of the page's.
    view: ViewId,
    /// Each view's docks: which are open and which tab each shows.
    layouts: Vec<(ViewId, DockLayout)>,
    steps_per_frame: usize,
    /// Which overlay categories are drawn, and which element is highlighted.
    overlay_visibility: OverlayVisibility,
    /// Always-available profiler tab. Standalone hosts use the default per-instance handle;
    /// multi-page hosts inject a shared handle via [`Self::set_profiler`].
    profiler: SharedProfiler,
    /// When `true`, an outer multi-page host handles [`profiler_panel::SHORTCUT`] and calls
    /// [`SharedProfiler::collect`] once per frame.
    profiler_managed_by_host: bool,
    /// When `true` (standalone windows with no outer host bar), the menu bar shows a right-aligned
    /// theme picker and draws the [`StyleGallery`] window.
    standalone_chrome: bool,
    /// The parts beside this one, if it is only a part of a page, and the one whose tab was clicked.
    other_parts: OtherParts,
    picked_part: Option<usize>,
}

impl<D: WorkbenchPage> VisualiserUi<D> {
    pub fn with_driver(device: wgpu::Device, driver: D) -> Self {
        let mut scene_viewport = SceneViewport::new(device);

        let data = driver.field_data();
        let suggested_z = driver.suggested_z_slice();
        scene_viewport.set_field_data(data);
        scene_viewport.set_suggested_z_slice(suggested_z);

        let view = driver.initial_view();
        Self {
            driver,
            scene_viewport,
            geometry_inspector: GeometryInspector::default(),
            view,
            layouts: Vec::new(),
            steps_per_frame: 64,
            overlay_visibility: OverlayVisibility::default(),
            profiler: SharedProfiler::default(),
            profiler_managed_by_host: false,
            standalone_chrome: false,
            other_parts: OtherParts::default(),
            picked_part: None,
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

    /// Lets the geometry inspector bake and read back the equivalent circuit on `gpu`.
    pub fn set_inspector_gpu(&mut self, gpu: GpuContext) {
        self.geometry_inspector.set_gpu(gpu);
    }

    pub fn geometry_inspector(&self) -> &GeometryInspector {
        &self.geometry_inspector
    }

    /// Whether the mesh/geometry inspector is showing: the right dock is open on its Mesh tab.
    pub fn show_inspector(&self) -> bool {
        let tabs = self.tabs();
        let layout = self.layout(ViewId::WORKBENCH);
        layout.is_open(Dock::Right)
            && layout.active(Dock::Right, &in_view(&tabs, ViewId::WORKBENCH)) == Some(TabId::MESH)
    }

    /// Opens the right dock on the Mesh inspector, or closes the workbench's right dock.
    pub fn set_show_inspector(&mut self, show: bool) {
        if show {
            self.focus_tab(TabId::MESH);
        } else {
            self.layout_mut(ViewId::WORKBENCH)
                .set_open(Dock::Right, false);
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

    /// Whether `dock` of the view showing is open.
    pub fn dock_open(&self, dock: Dock) -> bool {
        self.layout(self.view()).is_open(dock)
    }

    /// Opens or hides `dock` of the view showing.
    pub fn set_dock_open(&mut self, dock: Dock, open: bool) {
        let view = self.view();
        self.layout_mut(view).set_open(dock, open);
    }

    /// The view shown when the profiler is not: the one chosen if still offered, else the
    /// workbench.
    pub fn view(&self) -> ViewId {
        let offered = self.view == ViewId::WORKBENCH
            || self.driver.views().iter().any(|v| v.id == self.view);
        if offered {
            self.view
        } else {
            ViewId::WORKBENCH
        }
    }

    /// Shows `view`: the workbench or one of the page's views, hiding the profiler if it was open.
    pub fn set_view(&mut self, view: ViewId) {
        self.view = view;
        self.profiler.show(false);
    }

    /// Whether the Profiler tab is currently showing.
    pub fn showing_profiler(&self) -> bool {
        self.profiler.showing()
    }

    /// Switches to or away from the Profiler tab.
    pub fn set_showing_profiler(&mut self, show: bool) {
        self.profiler.show(show);
    }

    /// Enables or disables standalone window chrome (right-aligned theme picker and style gallery
    /// window) for single-page hosts that have no outer `workbench_app` top bar.
    pub fn set_standalone_chrome(&mut self, enabled: bool) {
        self.standalone_chrome = enabled;
    }

    /// Shows the tabs of `parts` beside its own.
    pub fn set_other_parts(&mut self, parts: OtherParts) {
        self.other_parts = parts;
    }

    /// The part whose tab was clicked since the last call: see [`PartView::Other`].
    pub fn take_picked_part(&mut self) -> Option<usize> {
        self.picked_part.take()
    }

    fn layout(&self, view: ViewId) -> &DockLayout {
        static DEFAULT: std::sync::LazyLock<DockLayout> = std::sync::LazyLock::new(DockLayout::default);
        self.layouts
            .iter()
            .find(|(v, _)| *v == view)
            .map_or(&*DEFAULT, |(_, l)| l)
    }

    fn layout_mut(&mut self, view: ViewId) -> &mut DockLayout {
        layout_in(&mut self.layouts, view)
    }

    /// Every tab on offer this frame, in every view: the page's own tabs, then the shell's
    /// workbench tabs: Layers on the left, and Search + Mesh on the right.
    pub fn tabs(&self) -> Vec<TabSpec> {
        let mut tabs = self.driver.tabs();
        let has_scene_or_overlay = self.driver.scene_overlay().is_some() || self.inspecting();
        if has_scene_or_overlay {
            tabs.push(TabSpec::new(TabId::SEARCH, "Search", Dock::Right).with_panels());
            tabs.push(TabSpec::new(TabId::MESH, "Mesh", Dock::Right).with_panels());
        }
        tabs.push(TabSpec::new(TabId::LAYERS, "Layers", Dock::Left).with_panels());
        tabs
    }

    /// The tab `dock` of the view showing shows, or `None` when it has no tabs.
    pub fn active_tab(&self, dock: Dock) -> Option<TabId> {
        let view = self.view();
        self.layout(view).active(dock, &in_view(&self.tabs(), view))
    }

    /// Shows the view holding tab `id`, hides the profiler if open, opens its dock and selects
    /// it. A shell tab not on offer yet (Geometry before the scene geometry arrives) is selected
    /// in its own workbench dock and shows once it is offered. Does nothing for a page tab no dock
    /// offers.
    pub fn focus_tab(&mut self, id: TabId) {
        let place = self
            .tabs()
            .into_iter()
            .find(|t| t.id == id)
            .map(|t| (t.view, t.dock))
            .or_else(|| id.built_in_dock().map(|d| (ViewId::WORKBENCH, d)));
        if let Some((view, dock)) = place {
            self.view = view;
            self.profiler.show(false);
            self.layout_mut(view).focus(dock, id);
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

    /// Replaces the default per-instance profiler with a host-shared handle so multi-page hosts
    /// share one profiler state across pages. The host is then responsible for calling
    /// [`SharedProfiler::collect`] and handling [`profiler_panel::SHORTCUT`] once per frame.
    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
        self.profiler_managed_by_host = true;
    }

    /// Goes on with what is running, without drawing it. Call it in a frame without [`Self::render_ui`], which does
    /// this too.
    pub fn advance(&mut self, ctx: &egui::Context) {
        self.step_driver(ctx);
        self.poll_driver(ctx);
    }

    fn step_driver(&mut self, ctx: &egui::Context) {
        if self.driver.status().is_running {
            self.driver.step(self.steps_per_frame.max(1));
            if self.driver.status().is_running {
                ctx.request_repaint();
            }
        }
    }

    pub fn render_ui(&mut self, ui: &mut egui::Ui) {
        if self.standalone_chrome {
            StyleGallery::window_ui(ui.ctx());
            crate::ui::Toast::window_ui(ui.ctx());
        }
        if !self.profiler_managed_by_host {
            if ui.ctx().input_mut(|i| i.consume_shortcut(&profiler_panel::SHORTCUT)) {
                self.profiler.toggle();
            }
            self.profiler.collect();
        }

        self.step_driver(ui.ctx());

        let mut actions = Actions::default();
        self.render_menu_bar(ui, &mut actions);

        if self.profiler.showing() {
            // The simulation keeps running behind the profiler; only the workbench is not drawn.
            let profiler = self.profiler.clone();
            egui::CentralPanel::default().show(ui, |ui| {
                self.apply_actions(actions, ui.ctx());
                self.poll_driver(ui.ctx());
                profiler.ui(ui);
            });
            return;
        }

        self.sync_scene_geometry();
        let frame = egui::Frame::central_panel(ui.style()).inner_margin(0);
        let view = self.view();
        let overlay = self.grouped_overlay();
        let tabs = in_view(&self.tabs(), view);
        // egui lays panels out in the order they are shown: the side docks first, so the bottom
        // dock spans only the space between them.
        for dock in [Dock::Right, Dock::Left, Dock::Bottom] {
            let layout = layout_in(&mut self.layouts, view);
            let driver = &mut self.driver;
            let inspector = &mut self.geometry_inspector;
            let viewport = &mut self.scene_viewport;
            let vis = &mut self.overlay_visibility;
            let actions = &mut actions;
            layout.show(ui, dock, &tabs, |ui, id| match id {
                TabId::SEARCH => {
                    inspector.search_panel_ui(ui, overlay.as_ref(), vis);
                }
                TabId::MESH => {
                    let status = driver.status();
                    ui::panel_stack(ui, "visualiser:mesh_inspector_scroll", |ui| {
                        inspector.mesh_panel_ui(
                            ui,
                            &mut viewport.composer(),
                            overlay.as_ref(),
                            status.current_step,
                        );
                    });
                }
                TabId::LAYERS => {
                    ui::panel_stack(ui, "visualiser:layers_scroll", |ui| viewport.layers_ui(ui));
                }
                _ => driver.tab_ui(id, ui, actions),
            });
        }

        if view != ViewId::WORKBENCH {
            // A page's view: its centre tabs, under the header. They have their own padding.
            egui::CentralPanel::default().frame(frame).show(ui, |ui| {
                self.render_error(ui);
                let layout = layout_in(&mut self.layouts, view);
                let driver = &mut self.driver;
                layout.show(ui, Dock::Center, &tabs, |ui, id| {
                    driver.tab_ui(id, ui, &mut actions);
                });
                self.apply_actions(actions, ui.ctx());
                self.poll_driver(ui.ctx());
            });
            return;
        }

        egui::CentralPanel::default().frame(frame).show(ui, |ui| {
            self.render_error(ui);
            self.apply_actions(actions, ui.ctx());
            self.poll_driver(ui.ctx());
            let mut actions = Actions::default();
            self.render_viewport(ui, &mut actions);
            self.apply_actions(actions, ui.ctx());
        });
    }

    /// Whether there is a declared scene for the geometry inspector to explain.
    fn inspecting(&self) -> bool {
        self.geometry_inspector.geometry().is_some()
    }

    /// Why the last run failed, if it did.
    fn render_error(&self, ui: &mut egui::Ui) {
        if let Some(err) = &self.driver.status().last_error {
            let text = ui::icon_text(ui::icons::ICON_ERROR, format!("Error: {err}"));
            ui::padded(ui, |ui| ui.colored_label(Tone::Fail.in_ui(ui), text));
        }
    }

    /// The end of the menu row, the same in every view and over the profiler: the run controls,
    /// then the progress of whatever is running, with the simulation's facts on hover.
    fn render_run_controls(&mut self, ui: &mut egui::Ui, is_narrow: bool, actions: &mut Actions) {
        let status = self.driver.status();
        let blocked = if status.is_running { None } else { self.driver.cannot_start() };
        let steps = &mut self.steps_per_frame;
        ui::playback_bar(ui, &status, blocked.as_deref(), steps, is_narrow, actions);
        let size = status.grid_size;
        let mut facts = format!(
            "{}\nGrid: {} × {} × {} cells\nCPML: {}",
            status.title,
            size.x,
            size.y,
            size.z,
            if status.pml_enabled { "on" } else { "off" },
        );
        if let Some(overlay) = self.driver.scene_overlay()
            && overlay.metadata.dt > 0.0
        {
            let t = status.current_step as f64 * overlay.metadata.dt;
            facts += &format!("\nSimulated time: {}", format_time_si(t));
        }
        if let Some(bar) = ui::run_progress_bar(ui, &self.driver.run_progress(), is_narrow) {
            bar.on_hover_text(facts);
        }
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
                Action::ShowDock(dock, open) => self.set_dock_open(dock, open),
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

    /// Pushes the source's overlays and radiation pattern into the 3D scene and draws it, with the
    /// camera's views over its top left corner.
    fn render_viewport(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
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
            let viewport = &self.scene_viewport;
            let (view, axis) = (viewport.camera_view(), viewport.snap_axis());
            let corner = egui::UiBuilder::new()
                .max_rect(canvas.rect.shrink(8.0))
                .layout(egui::Layout::left_to_right(egui::Align::Min));
            ui.scope_builder(corner, |ui| ui::camera_bar(ui, view, axis, actions));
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
        // A view that is all main area has a tab in the bar for each of its own
        let all_tabs = self.tabs();
        let mut tabs: Vec<ViewTab<(ViewId, Option<TabId>)>> = Vec::new();
        for spec in self.driver.views() {
            let own = in_view(&all_tabs, spec.id);
            if is_all_center(&own) {
                tabs.extend(own.into_iter().map(|t| ViewTab::new((spec.id, Some(t.id)), t.title)));
            } else {
                tabs.push(ViewTab::new((spec.id, None), spec.title).icon(spec.icon).hover(spec.hover));
            }
        }
        tabs.push(self.other_parts.workbench((ViewId::WORKBENCH, None)));
        let tabs = self.other_parts.around(tabs);
        let (view, profiler) = (self.view(), self.profiler.clone());
        let view_tabs = in_view(&all_tabs, view);
        let shown_tab = if is_all_center(&view_tabs) { self.active_tab(Dock::Center) } else { None };
        let picked = ViewBar::new("visualiser:menu_bar", &tabs)
            .pcb_palette(self.driver.has_pcb_layers())
            .theme_picker(self.standalone_chrome)
            .show(ui, PartView::Own((view, shown_tab)), &profiler, |ui, is_narrow| {
                ui.separator();
                // Greyed out over the profiler, so that the run controls stay in place.
                ui.add_enabled_ui(!profiler.showing(), |ui| {
                    self.driver.menu_ui(ui, actions);
                    let docks: Vec<(Dock, String)> = Dock::ALL
                        .into_iter()
                        .filter_map(|dock| Some((dock, dock_label(&view_tabs, dock)?)))
                        .collect();
                    // Greyed out in a view that is all main area
                    let menu = ui.add_enabled_ui(!docks.is_empty(), |ui| {
                        ui.menu_button("Panels", |ui| {
                            for (dock, label) in &docks {
                                let mut open = self.layout(view).is_open(*dock);
                                let text = format!("{}: {label}", dock.name());
                                if ui::checkbox(ui, &mut open, text).changed() {
                                    actions.push(Action::ShowDock(*dock, open));
                                }
                            }
                        })
                    });
                    menu.inner.response.on_disabled_hover_text("This view has no side panels");
                });
                ui.separator();
                self.render_run_controls(ui, is_narrow, actions);
            });
        match picked {
            Some(PartView::Own((view, tab))) => {
                self.view = view;
                if let Some(tab) = tab {
                    self.layout_mut(view).focus(Dock::Center, tab);
                }
            }
            Some(PartView::Other(part)) => self.picked_part = Some(part),
            None => {}
        }
    }
}

/// The tabs of `tabs` in `view`.
fn in_view(tabs: &[TabSpec], view: ViewId) -> Vec<TabSpec> {
    tabs.iter().filter(|t| t.view == view).cloned().collect()
}

/// `view`'s docks in `layouts`, added with every dock open the first time.
fn layout_in(layouts: &mut Vec<(ViewId, DockLayout)>, view: ViewId) -> &mut DockLayout {
    let i = match layouts.iter().position(|(v, _)| *v == view) {
        Some(i) => i,
        None => {
            layouts.push((view, DockLayout::default()));
            layouts.len() - 1
        }
    };
    &mut layouts[i].1
}
