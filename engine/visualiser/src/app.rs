use std::sync::{Arc, Mutex};
use cgmath::Vector2;
use futures::channel::mpsc;
use ec_fdtd_3d::runner::Setup;
use crate::{
    ec_fdtd_3d_viewer::GridViewer,
    executor::{ExecutorCommand, SimulationStats},
    setup_config::{ExcitationConfig, SetupEditor, SetupKind, SetupPreset},
    volume_viewer::VolumeViewer,
    window::EguiApp,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewerKind {
    Volume3D,
    Slice2D,
}

pub struct VisualiserApp {
    setup: Arc<Mutex<Setup>>,
    stats: Arc<Mutex<SimulationStats>>,
    tx_commands: mpsc::Sender<ExecutorCommand>,
    wgpu_lock: Arc<Mutex<()>>,
    grid_viewer: GridViewer,
    volume_viewer: VolumeViewer,
    viewer_kind: ViewerKind,
    setup_editor: SetupEditor,
    show_setup_panel: bool,
    applied_setup_generation: u64,
}

impl VisualiserApp {
    pub fn new(
        setup: Arc<Mutex<Setup>>,
        stats: Arc<Mutex<SimulationStats>>,
        initial_preset: SetupPreset,
        initial_excitation: ExcitationConfig,
        tx_commands: mpsc::Sender<ExecutorCommand>,
        wgpu_lock: Arc<Mutex<()>>,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let mut grid_viewer = GridViewer::new(
            device.clone(),
            queue.clone(),
            Vector2 { x: 256, y: 256 },
        );
        let mut volume_viewer = VolumeViewer::new(
            device.clone(),
            queue.clone(),
            Vector2 { x: 512, y: 512 },
        );
        {
            let locked_setup = setup.lock().unwrap();
            grid_viewer.set_view_to_grid(&locked_setup.grid);
            grid_viewer.set_z_slice(initial_preset.suggested_z_slice());
            volume_viewer.set_view_to_grid(&locked_setup.grid);
        }
        let applied_setup_generation = stats.lock().unwrap().setup_generation;

        Self {
            setup,
            stats,
            tx_commands,
            wgpu_lock,
            grid_viewer,
            volume_viewer,
            viewer_kind: ViewerKind::Volume3D,
            setup_editor: SetupEditor::new(initial_preset, initial_excitation),
            show_setup_panel: true,
            applied_setup_generation,
        }
    }

    fn sync_viewers_if_setup_changed(&mut self, generation: u64, suggested_z_slice: usize) {
        if generation != self.applied_setup_generation {
            let locked_setup = self.setup.lock().unwrap();
            self.grid_viewer.set_view_to_grid(&locked_setup.grid);
            self.grid_viewer.set_z_slice(suggested_z_slice);
            self.volume_viewer.set_view_to_grid(&locked_setup.grid);
            self.applied_setup_generation = generation;
        }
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

impl EguiApp for VisualiserApp {
    fn on_init(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.grid_viewer.on_egui_init(renderer);
        self.volume_viewer.on_egui_init(renderer);
    }

    fn on_ui(&mut self, ui: &mut egui::Ui) {
        let stats_snapshot = self.stats.lock().unwrap().clone();
        self.sync_viewers_if_setup_changed(
            stats_snapshot.setup_generation,
            stats_snapshot.suggested_z_slice,
        );

        self.render_menu_bar(ui);

        if self.show_setup_panel {
            egui::Panel::right("visualiser:setup_panel")
                .resizable(true)
                .default_size(300.0)
                .min_size(240.0)
                .show(ui, |ui| {
                    if let Some((preset, excitation)) = self.setup_editor.render(ui) {
                        self.setup_editor.mark_applied(preset.clone(), excitation);
                        let _ = self.tx_commands.start_send(ExecutorCommand::LoadSetup {
                            preset,
                            excitation,
                        });
                    }
                    if let Some(err) = &stats_snapshot.last_error {
                        ui.separator();
                        ui.colored_label(egui::Color32::RED, format!("Bake error: {err}"));
                    }
                });
        }

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("EC-FDTD 3D Viewer");
                ui.separator();
                let sz = stats_snapshot.active_grid_size;
                let pml_str = if stats_snapshot.pml_enabled { "CPML On" } else { "CPML Off" };
                ui.label(format!(
                    "Active: {} ({}×{}×{}, {pml_str})  ·  Step: {}",
                    stats_snapshot.active_setup_kind.label(),
                    sz.x,
                    sz.y,
                    sz.z,
                    stats_snapshot.current_step,
                ));
            });

            ui.horizontal(|ui| {
                if !stats_snapshot.is_running {
                    if ui.button("Start").clicked() {
                        let _ = self.tx_commands.start_send(ExecutorCommand::Start);
                    }
                } else if ui.button("Stop").clicked() {
                    let _ = self.tx_commands.start_send(ExecutorCommand::Stop);
                }
                if ui.button("Step").clicked() {
                    let _ = self.tx_commands.start_send(ExecutorCommand::Step);
                }
                if ui.button("Reset").clicked() {
                    let _ = self.tx_commands.start_send(ExecutorCommand::Reset);
                }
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

    fn on_command_encoder(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        match self.viewer_kind {
            ViewerKind::Volume3D => self.volume_viewer.on_command_encoder(command_encoder, renderer),
            ViewerKind::Slice2D => self.grid_viewer.on_command_encoder(command_encoder, renderer),
        }
    }

    fn get_wgpu_lock(&self) -> Arc<Mutex<()>> {
        self.wgpu_lock.clone()
    }
}
