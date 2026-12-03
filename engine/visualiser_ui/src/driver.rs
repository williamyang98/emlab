use std::ops::{Deref, DerefMut};

use cgmath::Vector3;
use ec_fdtd_3d::{runner::Setup, simulation::Simulation};

use crate::{
    controller::SimulationController,
    setup_config::{ExcitationConfig, SetupEditor, SetupKind, SetupPreset},
};

/// Status snapshot displayed in the [`crate::app::VisualiserUi`] header and toolbar.
#[derive(Clone, Debug)]
pub struct DriverStatus {
    pub title: String,
    pub current_step: usize,
    pub is_running: bool,
    pub pml_enabled: bool,
    pub grid_size: Vector3<usize>,
    pub can_step: bool,
    pub can_reset: bool,
    pub last_error: Option<String>,
}

/// Pluggable backend for [`crate::app::VisualiserUi`].
///
/// Decouples the 2D/3D visualiser UI from built-in setup presets so the same UI can drive:
/// - [`PresetDriver`]: interactive built-in setup editor (standalone desktop and WASM apps).
/// - [`CustomSimulationDriver`]: any externally constructed [`Simulation`] (e.g. Rust tests,
///   headless scripts, or Python/NumPy bindings) with constant sources, a custom step callback,
///   or read-only inspection.
/// - [`SetupInspector`]: lightweight read-only inspection of any [`Setup`] / [`Grid`].
pub trait SimulationDriver {
    fn setup(&self) -> &Setup;
    fn status(&self) -> DriverStatus;

    fn suggested_z_slice(&self) -> usize {
        self.setup().size.z / 2
    }

    fn set_running(&mut self, running: bool);
    fn step(&mut self, steps: usize);
    fn reset(&mut self);

    fn has_side_panel(&self) -> bool {
        false
    }

    fn side_panel_title(&self) -> &str {
        "Configuration"
    }

    fn render_menu_items(&mut self, _ui: &mut egui::Ui, _show_side_panel: &mut bool) {}

    /// Renders optional side-panel controls. Returns `true` when the active [`Setup`] / [`Grid`]
    /// was replaced and the 2D/3D viewers must rebind their GPU buffers.
    fn render_side_panel(&mut self, _ui: &mut egui::Ui) -> bool {
        false
    }
}

/// Built-in interactive preset driver combining [`SimulationController`] and [`SetupEditor`].
pub struct PresetDriver {
    controller: SimulationController,
    editor: SetupEditor,
}

impl PresetDriver {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        initial_preset: SetupPreset,
        initial_excitation: ExcitationConfig,
    ) -> Result<Self, String> {
        let controller = SimulationController::new(
            device,
            queue,
            &initial_preset,
            initial_excitation,
        )?;
        Ok(Self {
            controller,
            editor: SetupEditor::new(initial_preset, initial_excitation),
        })
    }

    pub fn controller(&self) -> &SimulationController {
        &self.controller
    }

    pub fn controller_mut(&mut self) -> &mut SimulationController {
        &mut self.controller
    }

    pub fn editor(&self) -> &SetupEditor {
        &self.editor
    }

    pub fn editor_mut(&mut self) -> &mut SetupEditor {
        &mut self.editor
    }
}

impl SimulationDriver for PresetDriver {
    fn setup(&self) -> &Setup {
        self.controller.setup()
    }

    fn status(&self) -> DriverStatus {
        let stats = self.controller.stats();
        DriverStatus {
            title: stats.active_setup_kind.label().to_owned(),
            current_step: stats.current_step,
            is_running: stats.is_running,
            pml_enabled: stats.pml_enabled,
            grid_size: stats.active_grid_size,
            can_step: true,
            can_reset: true,
            last_error: stats.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.controller.stats().suggested_z_slice
    }

    fn set_running(&mut self, running: bool) {
        self.controller.set_running(running);
    }

    fn step(&mut self, steps: usize) {
        self.controller.step(steps);
    }

    fn reset(&mut self) {
        self.controller.reset();
    }

    fn has_side_panel(&self) -> bool {
        true
    }

    fn side_panel_title(&self) -> &str {
        "Setup Config"
    }

    fn render_menu_items(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        ui.menu_button("Setups", |ui| {
            for kind in SetupKind::ALL {
                let is_selected = self.editor.selected == kind;
                if ui.selectable_label(is_selected, kind.label()).clicked() {
                    self.editor.select_kind(kind);
                    *show_side_panel = true;
                    ui.close();
                }
            }
            ui.separator();
            ui.checkbox(show_side_panel, "Show Configuration Panel");
        });
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        let mut grid_changed = false;
        if let Some((preset, excitation)) = self.editor.render(ui)
            && self.controller.load_setup(&preset, excitation).is_ok()
        {
            self.editor.mark_applied(preset, excitation);
            grid_changed = true;
        }
        grid_changed
    }
}

impl SimulationDriver for SimulationController {
    fn setup(&self) -> &Setup {
        SimulationController::setup(self)
    }

    fn status(&self) -> DriverStatus {
        let stats = self.stats();
        DriverStatus {
            title: stats.active_setup_kind.label().to_owned(),
            current_step: stats.current_step,
            is_running: stats.is_running,
            pml_enabled: stats.pml_enabled,
            grid_size: stats.active_grid_size,
            can_step: true,
            can_reset: true,
            last_error: stats.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.stats().suggested_z_slice
    }

    fn set_running(&mut self, running: bool) {
        SimulationController::set_running(self, running);
    }

    fn step(&mut self, steps: usize) {
        SimulationController::step(self, steps);
    }

    fn reset(&mut self) {
        SimulationController::reset(self);
    }
}

/// Holds either an owned [`Simulation`] or a mutable borrow of an existing one so callers (such
/// as Python `sim.inspect()` / `sim.run_visualiser()`) retain ownership after the window closes.
pub enum SimulationRef<'a> {
    Owned(Simulation),
    Borrowed(&'a mut Simulation),
}

impl Deref for SimulationRef<'_> {
    type Target = Simulation;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(sim) => sim,
            Self::Borrowed(sim) => sim,
        }
    }
}

impl DerefMut for SimulationRef<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Owned(sim) => sim,
            Self::Borrowed(sim) => sim,
        }
    }
}

/// Stepping policy for [`CustomSimulationDriver`].
pub enum StepAction<'a> {
    /// Step the simulation using constant current sources (`Simulation::run_steps`).
    ConstantSources { record_stride: Option<usize> },
    /// Invoke a custom Rust or Python callback `(sim, steps) -> Result<(), String>`.
    ///
    /// Returning `Err(message)` pauses playback and displays the message in the UI.
    Callback(Box<dyn FnMut(&mut Simulation, usize) -> Result<(), String> + 'a>),
    /// Read-only inspection: disables Start/Stop/Step/Reset controls.
    ReadOnly,
}

/// Visualiser driver wrapping any externally constructed [`Simulation`] (owned or borrowed).
pub struct CustomSimulationDriver<'a> {
    title: String,
    sim: SimulationRef<'a>,
    action: StepAction<'a>,
    is_running: bool,
    suggested_z: usize,
    last_error: Option<String>,
}

impl<'a> CustomSimulationDriver<'a> {
    pub fn new(
        title: impl Into<String>,
        sim: SimulationRef<'a>,
        action: StepAction<'a>,
    ) -> Self {
        let suggested_z = sim.setup().size.z / 2;
        Self {
            title: title.into(),
            sim,
            action,
            is_running: false,
            suggested_z,
            last_error: None,
        }
    }

    pub fn from_owned(
        title: impl Into<String>,
        sim: Simulation,
        action: StepAction<'a>,
    ) -> Self {
        Self::new(title, SimulationRef::Owned(sim), action)
    }

    pub fn from_borrowed(
        title: impl Into<String>,
        sim: &'a mut Simulation,
        action: StepAction<'a>,
    ) -> Self {
        Self::new(title, SimulationRef::Borrowed(sim), action)
    }

    pub fn with_callback<F>(
        title: impl Into<String>,
        sim: SimulationRef<'a>,
        callback: F,
    ) -> Self
    where
        F: FnMut(&mut Simulation, usize) -> Result<(), String> + 'a,
    {
        Self::new(title, sim, StepAction::Callback(Box::new(callback)))
    }

    pub fn with_suggested_z_slice(mut self, z: usize) -> Self {
        self.suggested_z = z.min(self.sim.setup().size.z.saturating_sub(1));
        self
    }

    pub fn simulation(&self) -> &Simulation {
        &self.sim
    }

    pub fn simulation_mut(&mut self) -> &mut Simulation {
        &mut self.sim
    }

    pub fn into_simulation(self) -> Option<Simulation> {
        match self.sim {
            SimulationRef::Owned(sim) => Some(sim),
            SimulationRef::Borrowed(_) => None,
        }
    }
}

impl SimulationDriver for CustomSimulationDriver<'_> {
    fn setup(&self) -> &Setup {
        self.sim.setup()
    }

    fn status(&self) -> DriverStatus {
        let setup = self.sim.setup();
        let can_mutate = !matches!(self.action, StepAction::ReadOnly);
        DriverStatus {
            title: self.title.clone(),
            current_step: self.sim.current_step(),
            is_running: self.is_running && can_mutate,
            pml_enabled: setup.grid.pml.is_enabled(),
            grid_size: setup.size,
            can_step: can_mutate,
            can_reset: can_mutate,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.suggested_z
    }

    fn set_running(&mut self, running: bool) {
        if matches!(self.action, StepAction::ReadOnly) {
            self.is_running = false;
            return;
        }
        if running {
            self.last_error = None;
        }
        self.is_running = running;
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        match &mut self.action {
            StepAction::ConstantSources { record_stride } => {
                self.sim.run_steps(steps, steps, *record_stride);
                self.last_error = None;
            }
            StepAction::Callback(cb) => {
                if let Err(err) = cb(&mut self.sim, steps) {
                    self.is_running = false;
                    self.last_error = Some(err);
                } else {
                    self.sim.flush();
                    self.last_error = None;
                }
            }
            StepAction::ReadOnly => {}
        }
    }

    fn reset(&mut self) {
        if matches!(self.action, StepAction::ReadOnly) {
            return;
        }
        self.is_running = false;
        self.last_error = None;
        self.sim.reset_fields();
    }

    fn has_side_panel(&self) -> bool {
        true
    }

    fn side_panel_title(&self) -> &str {
        "Simulation Info"
    }

    fn render_menu_items(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        ui.menu_button("Simulation", |ui| {
            ui.checkbox(show_side_panel, "Show Simulation Info Panel");
        });
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        let setup = self.sim.setup();
        let grid = &setup.grid;
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(&self.title);
            ui.separator();

            egui::Grid::new("custom_sim_info_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Grid size:");
                    ui.label(format!("{} × {} × {}", setup.size.x, setup.size.y, setup.size.z));
                    ui.end_row();

                    ui.label("Timestep dt:");
                    ui.label(format!("{:.4e} s", grid.dt));
                    ui.end_row();

                    ui.label("CPML:");
                    if grid.pml.is_enabled() {
                        let t = grid.pml.thickness;
                        ui.label(format!(
                            "X({}/{}) Y({}/{}) Z({}/{})",
                            t.x.neg, t.x.pos, t.y.neg, t.y.pos, t.z.neg, t.z.pos
                        ));
                    } else {
                        ui.label("Disabled");
                    }
                    ui.end_row();

                    ui.label("Current step:");
                    ui.label(format!("{}", self.sim.current_step()));
                    ui.end_row();
                });

            ui.add_space(8.0);
            ui.strong(format!("Sources ({})", setup.sources.len()));
            for (idx, src) in setup.sources.iter().enumerate() {
                let c = src.cpu;
                ui.label(format!(
                    "#{idx}: {:?} @ ({},{},{}) size ({},{},{}) I={:.3e}",
                    c.direction,
                    c.offset.x,
                    c.offset.y,
                    c.offset.z,
                    c.size.x,
                    c.size.y,
                    c.size.z,
                    c.value
                ));
            }

            ui.add_space(8.0);
            let probes = self.sim.probes();
            ui.strong(format!(
                "Probes ({} · {} samples)",
                probes.len(),
                probes.recorded_samples()
            ));
            for (idx, spec) in probes.specs().iter().enumerate() {
                ui.label(format!(
                    "#{idx}: {} ({:?}, {:?})",
                    spec.label, spec.field, spec.reduction
                ));
            }
        });
        false
    }
}

/// Lightweight read-only driver for inspecting any baked [`Setup`] without a [`Simulation`].
pub struct SetupInspector<'a> {
    title: String,
    setup: &'a Setup,
    suggested_z: usize,
}

impl<'a> SetupInspector<'a> {
    pub fn new(title: impl Into<String>, setup: &'a Setup) -> Self {
        Self {
            title: title.into(),
            setup,
            suggested_z: setup.size.z / 2,
        }
    }

    pub fn with_suggested_z_slice(mut self, z: usize) -> Self {
        self.suggested_z = z.min(self.setup.size.z.saturating_sub(1));
        self
    }
}

impl SimulationDriver for SetupInspector<'_> {
    fn setup(&self) -> &Setup {
        self.setup
    }

    fn status(&self) -> DriverStatus {
        DriverStatus {
            title: self.title.clone(),
            current_step: 0,
            is_running: false,
            pml_enabled: self.setup.grid.pml.is_enabled(),
            grid_size: self.setup.size,
            can_step: false,
            can_reset: false,
            last_error: None,
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.suggested_z
    }

    fn set_running(&mut self, _running: bool) {}
    fn step(&mut self, _steps: usize) {}
    fn reset(&mut self) {}
}
