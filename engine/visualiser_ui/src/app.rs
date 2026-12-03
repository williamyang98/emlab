use cgmath::Vector2;

use crate::{
    controller::SimulationController,
    ec_fdtd_3d_viewer::GridViewer,
    setup_config::{ExcitationConfig, SetupEditor, SetupKind, SetupPreset},
    volume_viewer::VolumeViewer,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewerKind {
    Volume3D,
    Slice2D,
}

/// Platform-agnostic EC-FDTD visualiser UI and GPU render pass coordinator.
///
/// Contains no windowing (`winit`), threading (`std::thread`), or async runtime dependencies,
/// so the same struct can be embedded in a native desktop host, an `eframe` app, or a `wasm32`
/// WebGPU canvas host.
pub struct VisualiserUi {
    controller: SimulationController,
    grid_viewer: GridViewer,
    volume_viewer: VolumeViewer,
    viewer_kind: ViewerKind,
    setup_editor: SetupEditor,
    show_setup_panel: bool,
    steps_per_frame: usize,
}

impl VisualiserUi {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        initial_preset: SetupPreset,
        initial_excitation: ExcitationConfig,
    ) -> Result<Self, String> {
        let controller = SimulationController::new(
            device.clone(),
            queue.clone(),
            &initial_preset,
            initial_excitation,
        )?;

        let mut grid_viewer =
            GridViewer::new(device.clone(), queue.clone(), Vector2 { x: 256, y: 256 });
        let mut volume_viewer =
            VolumeViewer::new(device, queue, Vector2 { x: 512, y: 512 });

        grid_viewer.set_view_to_grid(&controller.setup().grid);
        grid_viewer.set_z_slice(initial_preset.suggested_z_slice());
        volume_viewer.set_view_to_grid(&controller.setup().grid);

        Ok(Self {
            controller,
            grid_viewer,
            volume_viewer,
            viewer_kind: ViewerKind::Volume3D,
            setup_editor: SetupEditor::new(initial_preset, initial_excitation),
            show_setup_panel: true,
            steps_per_frame: 16,
        })
    }

    pub fn controller(&self) -> &SimulationController {
        &self.controller
    }

    pub fn controller_mut(&mut self) -> &mut SimulationController {
        &mut self.controller
    }

    pub fn on_egui_init(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.grid_viewer.on_egui_init(renderer);
        self.volume_viewer.on_egui_init(renderer);
    }

    pub fn render_ui(&mut self, ui: &mut egui::Ui) {
        if self.controller.is_running() {
            self.controller.step(self.steps_per_frame.max(1));
            ui.ctx().request_repaint();
        }

        self.render_menu_bar(ui);

        if self.show_setup_panel {
            egui::Panel::right("visualiser:setup_panel")
                .resizable(true)
                .default_size(300.0)
                .min_size(240.0)
                .show(ui, |ui| {
                    if let Some((preset, excitation)) = self.setup_editor.render(ui) {
                        if self.controller.load_setup(&preset, excitation).is_ok() {
                            self.setup_editor.mark_applied(preset.clone(), excitation);
                            self.rebind_viewers(preset.suggested_z_slice());
                            ui.ctx().request_repaint();
                        }
                    }
                    if let Some(err) = &self.controller.stats().last_error {
                        ui.separator();
                        ui.colored_label(egui::Color32::RED, format!("Bake error: {err}"));
                    }
                });
        }

        egui::CentralPanel::default().show(ui, |ui| {
            let stats = self.controller.stats().clone();
            ui.horizontal(|ui| {
                ui.heading("EC-FDTD 3D Viewer");
                ui.separator();
                let sz = stats.active_grid_size;
                let pml_str = if stats.pml_enabled {
                    "CPML On"
                } else {
                    "CPML Off"
                };
                ui.label(format!(
                    "Active: {} ({}×{}×{}, {pml_str})  ·  Step: {}",
                    stats.active_setup_kind.label(),
                    sz.x,
                    sz.y,
                    sz.z,
                    stats.current_step,
                ));
            });

            ui.horizontal(|ui| {
                if !stats.is_running {
                    if ui.button("Start").clicked() {
                        self.controller.set_running(true);
                        ui.ctx().request_repaint();
                    }
                } else if ui.button("Stop").clicked() {
                    self.controller.set_running(false);
                }
                if ui.button("Step").clicked() {
                    self.controller.step(1);
                    ui.ctx().request_repaint();
                }
                if ui.button("Reset").clicked() {
                    self.controller.reset();
                    ui.ctx().request_repaint();
                }
                ui.separator();
                ui.label("Steps/frame:");
                ui.add(egui::DragValue::new(&mut self.steps_per_frame).range(1..=64));
                ui.separator();
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Volume3D, "3D volume");
                ui.selectable_value(&mut self.viewer_kind, ViewerKind::Slice2D, "2D slice");
                ui.separator();
                ui.toggle_value(&mut self.show_setup_panel, "Setup Config");
            });

            ui.separator();
            match self.viewer_kind {
                ViewerKind::Volume3D => self.volume_viewer.render(ui),
                ViewerKind::Slice2D => self.grid_viewer.render(ui),
            }
        });
    }

    pub fn on_command_encoder(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        match self.viewer_kind {
            ViewerKind::Volume3D => self
                .volume_viewer
                .on_command_encoder(command_encoder, renderer),
            ViewerKind::Slice2D => self
                .grid_viewer
                .on_command_encoder(command_encoder, renderer),
        }
    }

    fn rebind_viewers(&mut self, suggested_z_slice: usize) {
        let grid = &self.controller.setup().grid;
        self.grid_viewer.set_view_to_grid(grid);
        self.grid_viewer.set_z_slice(suggested_z_slice);
        self.volume_viewer.set_view_to_grid(grid);
    }

    fn render_menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("visualiser:menu_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("Setups", |ui| {
                    for kind in SetupKind::ALL {
                        let is_selected = self.setup_editor.selected == kind;
                        if ui.selectable_label(is_selected, kind.label()).clicked() {
                            self.setup_editor.select_kind(kind);
                            self.show_setup_panel = true;
                            ui.close();
                        }
                    }
                    ui.separator();
                    ui.checkbox(&mut self.show_setup_panel, "Show Configuration Panel");
                });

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
                });
            });
        });
    }
}
