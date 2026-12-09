use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use cgmath::Vector3;
use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};

use crate::{
    geometry_inspector::SceneGeometry,
    lobe_viewer::RadiationPattern3DData,
    overlays::{OverlayVisibility, SceneOverlay},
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
/// Decouples the 2D/3D visualiser UI from any specific simulation source so the same UI can drive:
/// - `page_tests::scenario_ui::ScenarioDriver`: built-in RF/physics validation scenarios with
///   live `egui_plot` charts, error metrics, setup info, and parameter editing (desktop and WASM).
/// - [`CustomSimulationDriver`]: any externally constructed [`Simulation`] (e.g. Rust tests,
///   headless scripts, or Python/NumPy bindings) with constant sources, a custom step callback,
///   or read-only inspection.
/// - [`FieldDataInspector`]: lightweight zero-copy read-only inspection of any [`FieldData`].
pub trait SimulationDriver {
    fn field_data(&self) -> FieldData;
    fn status(&self) -> DriverStatus;

    fn suggested_z_slice(&self) -> usize {
        self.field_data().grid_size.z / 2
    }

    /// Optional setup/probe/source/PEC/lumped overlay rendered on top of the 3D and 2D viewers.
    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        None
    }

    /// Optional overlay visibility toggles corresponding to [`Self::scene_overlay`].
    fn overlay_visibility(&self) -> Option<OverlayVisibility> {
        None
    }

    /// Optional full-sphere 3D far-field directivity pattern rendered by the dedicated 3D lobe viewer.
    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3DData> {
        None
    }

    /// The declared scene behind the simulation and the mesh it was baked from, for the 3D
    /// scene's geometry layers and inspector. Called each frame the 3D scene is shown, so compute
    /// it lazily and return the same `Arc` until the simulation changes. `None` for simulations
    /// built cell by cell.
    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        None
    }

    fn set_running(&mut self, running: bool);
    fn step(&mut self, steps: usize);
    fn reset(&mut self);

    /// Polls any non-blocking GPU readbacks (e.g. live probe buffers). Returns `true` when the
    /// UI should repaint (either because fresh data arrived or an async map is still in flight).
    fn poll_async(&mut self) -> bool {
        false
    }

    /// Returns `true` if a menu or external action replaced the active [`FieldData`] and
    /// the 2D/3D viewers must rebind their GPU buffers.
    fn take_grid_rebind(&mut self) -> bool {
        false
    }

    fn has_side_panel(&self) -> bool {
        false
    }

    fn side_panel_title(&self) -> &str {
        "Configuration"
    }

    fn has_bottom_panel(&self) -> bool {
        false
    }

    fn bottom_panel_title(&self) -> &str {
        "Plots & Metrics"
    }

    fn render_menu_items(&mut self, _ui: &mut egui::Ui, _show_side_panel: &mut bool) {}

    /// Renders optional compact action widgets (e.g. a one-click "Run All Tests" button and
    /// suite pass/fail pill) directly in the main toolbar.
    fn render_toolbar_actions(&mut self, _ui: &mut egui::Ui, _show_side_panel: &mut bool) {}

    /// Renders optional side-panel controls. Returns `true` when the active [`FieldData`]
    /// was replaced and the 2D/3D viewers must rebind their GPU buffers.
    fn render_side_panel(&mut self, _ui: &mut egui::Ui) -> bool {
        false
    }

    /// Renders optional bottom-panel plots or diagnostics (e.g. `egui_plot` live charts).
    fn render_bottom_panel(&mut self, _ui: &mut egui::Ui) {}
}

/// Holds either an owned [`Simulation`] or a mutable borrow of an existing one so callers (such
/// as Python `sim.inspect()` / `sim.run_visualiser()`) retain ownership after the window closes.
pub enum SimulationRef<'a> {
    Owned(Box<Simulation>),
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

/// Custom stepping callback invoked by [`StepAction::Callback`].
pub type StepCallback<'a> = Box<dyn FnMut(&mut Simulation, usize) -> Result<(), String> + 'a>;

/// Stepping policy for [`CustomSimulationDriver`].
pub enum StepAction<'a> {
    /// Step the simulation using constant current sources, optionally sampling all attached probes
    /// every `sample_stride` steps (`Some(1)` samples every step, `None` disables probe sampling).
    ConstantSources { sample_stride: Option<usize> },
    /// Invoke a custom Rust or Python callback `(sim, steps) -> Result<(), String>`.
    ///
    /// Returning `Err(message)` pauses playback and displays the message in the UI.
    Callback(StepCallback<'a>),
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
    overlay: SceneOverlay,
    visibility: OverlayVisibility,
}

impl<'a> CustomSimulationDriver<'a> {
    pub fn new(
        title: impl Into<String>,
        sim: SimulationRef<'a>,
        action: StepAction<'a>,
    ) -> Self {
        let suggested_z = sim.size().z / 2;
        let overlay = SceneOverlay::from_simulation(&sim);
        Self {
            title: title.into(),
            sim,
            action,
            is_running: false,
            suggested_z,
            last_error: None,
            overlay,
            visibility: OverlayVisibility::default(),
        }
    }

    pub fn from_owned(
        title: impl Into<String>,
        sim: Simulation,
        action: StepAction<'a>,
    ) -> Self {
        Self::new(title, SimulationRef::Owned(Box::new(sim)), action)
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
        self.suggested_z = z.min(self.sim.size().z.saturating_sub(1));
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
            SimulationRef::Owned(sim) => Some(*sim),
            SimulationRef::Borrowed(_) => None,
        }
    }
}

impl SimulationDriver for CustomSimulationDriver<'_> {
    fn field_data(&self) -> FieldData {
        self.sim.field_data()
    }

    fn status(&self) -> DriverStatus {
        let can_mutate = !matches!(self.action, StepAction::ReadOnly);
        DriverStatus {
            title: self.title.clone(),
            current_step: self.sim.current_step(),
            is_running: self.is_running && can_mutate,
            pml_enabled: self.sim.pml().is_enabled(),
            grid_size: self.sim.size(),
            can_step: can_mutate,
            can_reset: can_mutate,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.suggested_z
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn overlay_visibility(&self) -> Option<OverlayVisibility> {
        Some(self.visibility)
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
            StepAction::ConstantSources { sample_stride } => {
                let probes = self.sim.probes();
                let probe_refs: Vec<_> = probes.iter().collect();
                let stride = sample_stride.filter(|&s| s > 0);
                for _ in 0..steps {
                    self.sim.step();
                    if let Some(s) = stride
                        && !probe_refs.is_empty()
                        && (self.sim.current_step() - 1).is_multiple_of(s)
                        && let Err(err) = self.sim.sample_probes(&probe_refs)
                    {
                        self.is_running = false;
                        self.last_error = Some(err.to_string());
                        break;
                    }
                }
                self.sim.flush();
                if self.last_error.is_none() {
                    self.last_error = None;
                }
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
        self.overlay = SceneOverlay::from_simulation(&self.sim);
    }

    fn reset(&mut self) {
        if matches!(self.action, StepAction::ReadOnly) {
            return;
        }
        self.is_running = false;
        self.last_error = None;
        self.sim.reset_fields();
        self.overlay = SceneOverlay::from_simulation(&self.sim);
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
        let size = self.sim.size();
        let pml = self.sim.pml().clone();
        let sources = self.sim.source_specs();
        let probes = self.sim.probes();

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(&self.title);
            ui.separator();

            egui::Grid::new("custom_sim_info_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Grid size:");
                    ui.label(format!("{} × {} × {}", size.x, size.y, size.z));
                    ui.end_row();

                    ui.label("Timestep dt:");
                    ui.label(format!("{:.4e} s", self.sim.dt()));
                    ui.end_row();

                    ui.label("CPML:");
                    if pml.is_enabled() {
                        let t = pml.thickness;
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
            ui.strong(format!("Sources ({})", sources.len()));
            for (idx, c) in sources.iter().enumerate() {
                ui.label(format!(
                    "#{idx}: {} {:?} @ ({},{},{}) size ({},{},{}) I={:.3e}",
                    c.label,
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
            let max_samples = probes
                .iter()
                .map(|p| p.history().len())
                .max()
                .unwrap_or(0);
            ui.strong(format!("Probes ({} · {} samples)", probes.len(), max_samples));
            for handle in &probes {
                let spec = handle.spec();
                ui.label(format!(
                    "#{}: {} ({:?}, {:?}, {} samples)",
                    handle.id(),
                    spec.label,
                    spec.field,
                    spec.reduction,
                    handle.history().len(),
                ));
            }
        });
        false
    }
}

/// Lightweight zero-copy read-only driver for inspecting any baked [`FieldData`] without a
/// [`Simulation`].
pub struct FieldDataInspector {
    title: String,
    field_data: FieldData,
    overlay: SceneOverlay,
    suggested_z: usize,
}

impl FieldDataInspector {
    pub fn new(title: impl Into<String>, field_data: FieldData) -> Self {
        let suggested_z = field_data.grid_size.z / 2;
        let overlay = SceneOverlay::from_field_data(&field_data);
        Self {
            title: title.into(),
            field_data,
            overlay,
            suggested_z,
        }
    }

    pub fn with_suggested_z_slice(mut self, z: usize) -> Self {
        self.suggested_z = z.min(self.field_data.grid_size.z.saturating_sub(1));
        self
    }

    pub fn with_overlay(mut self, overlay: SceneOverlay) -> Self {
        self.overlay = overlay;
        self
    }
}

impl SimulationDriver for FieldDataInspector {
    fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    fn status(&self) -> DriverStatus {
        DriverStatus {
            title: self.title.clone(),
            current_step: self.field_data.current_step(),
            is_running: false,
            pml_enabled: self.field_data.pml.is_enabled(),
            grid_size: self.field_data.grid_size,
            can_step: false,
            can_reset: false,
            last_error: None,
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.suggested_z
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn set_running(&mut self, _running: bool) {}
    fn step(&mut self, _steps: usize) {}
    fn reset(&mut self) {}
}
