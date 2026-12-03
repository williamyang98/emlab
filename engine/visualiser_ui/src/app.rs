use ec_fdtd_scenarios::ScenarioId;

use crate::{
    driver::SimulationDriver,
    ec_fdtd_3d_viewer::GridViewer,
    scenario_ui::ScenarioDriver,
    volume_viewer::VolumeViewer,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewerKind {
    Volume3D,
    Slice2D,
}

/// Platform-agnostic EC-FDTD visualiser UI and GPU render pass coordinator.
///
/// Generic over any [`SimulationDriver`] (defaulting to [`ScenarioDriver`] for the interactive
/// built-in validation suite). Contains no windowing (`winit`), threading (`std::thread`), or
/// async runtime dependencies, so the same struct works in a native desktop host, a Python
/// debugging session (`sim.inspect()` / `sim.run_visualiser()`), an `eframe` app, or a `wasm32`
/// canvas.
pub struct VisualiserUi<D: SimulationDriver = ScenarioDriver> {
    driver: D,
    grid_viewer: GridViewer,
    volume_viewer: VolumeViewer,
    viewer_kind: ViewerKind,
    show_side_panel: bool,
    show_bottom_panel: bool,
    steps_per_frame: usize,
}

impl VisualiserUi<ScenarioDriver> {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        initial_scenario: ScenarioId,
    ) -> Result<Self, String> {
        let driver = ScenarioDriver::new(device.clone(), queue.clone(), initial_scenario)?;
        Ok(Self::with_driver(device, queue, driver))
    }
}

impl<D: SimulationDriver> VisualiserUi<D> {
    pub fn with_driver(device: wgpu::Device, _queue: wgpu::Queue, driver: D) -> Self {
        let mut grid_viewer = GridViewer::new(device.clone());
        let mut volume_viewer = VolumeViewer::new(device);

        let grid = &driver.setup().grid;
        grid_viewer.set_view_to_grid(grid);
        grid_viewer.set_z_slice(driver.suggested_z_slice());
        volume_viewer.set_view_to_grid(grid);

        let show_side_panel = driver.has_side_panel();
        let show_bottom_panel = driver.has_bottom_panel();

        Self {
            driver,
            grid_viewer,
            volume_viewer,
            viewer_kind: ViewerKind::Volume3D,
            show_side_panel,
            show_bottom_panel,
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

    /// Rebinds the 2D and 3D viewers to the driver's current [`ec_fdtd_3d::grid::Grid`].
    pub fn rebind_viewers(&mut self) {
        let grid = &self.driver.setup().grid;
        let suggested_z = self.driver.suggested_z_slice();
        self.grid_viewer.set_view_to_grid(grid);
        self.grid_viewer.set_z_slice(suggested_z);
        self.volume_viewer.set_view_to_grid(grid);
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.grid_viewer.on_egui_init(renderer, target_format);
        self.volume_viewer.on_egui_init(renderer, target_format);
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
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Volume3D, "3D volume");
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Slice2D, "2D slice");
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
            match self.viewer_kind {
                ViewerKind::Volume3D => self.volume_viewer.render(ui),
                ViewerKind::Slice2D => self.grid_viewer.render(ui),
            }
        });
    }

    /// Synchronizes any updated grid buffer handles into `egui_wgpu::Renderer::callback_resources`.
    ///
    /// Call once per frame after [`Self::render_ui`] (e.g. inside `eframe::App::ui` via
    /// `wgpu_render_state.renderer.write()` or before `renderer.update_buffers` in a custom host).
    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.volume_viewer.sync_renderer(renderer);
        self.grid_viewer.sync_renderer(renderer);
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
                    if self.driver.has_bottom_panel() {
                        ui.separator();
                        ui.checkbox(&mut self.show_bottom_panel, "Show Plots Panel");
                    }
                });
            });
        });
    }
}
