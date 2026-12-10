use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use cgmath::Vector3;
use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};

use crate::{
    geometry_inspector::SceneGeometry,
    lobe_viewer::RadiationPattern3DData,
    overlays::{OverlayVisibility, SceneOverlay},
    ui::{self, Actions, Dock, TabId, TabSpec},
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

    /// Called by the shell once per frame, after the driver's UI ran and queued actions were
    /// applied, just before the viewport draws. Finish any non-blocking GPU readbacks here and
    /// report whether the [`FieldData`] was replaced since the last poll (by stepping, by the
    /// driver's own UI, or by an external caller), and which tabs to bring forward.
    fn poll(&mut self) -> DriverEvents {
        DriverEvents::default()
    }

    /// The tabs this driver adds to the workbench docks, in order. Called every frame, so the
    /// set may change with the driver's state.
    ///
    /// Defaults to the legacy panels: [`Self::render_side_panel`] as a right-dock tab and
    /// [`Self::render_bottom_panel`] as a bottom-dock tab.
    fn tabs(&self) -> Vec<TabSpec> {
        let mut tabs = Vec::new();
        if self.has_side_panel() {
            tabs.push(TabSpec::new(
                TabId::DRIVER_SIDE,
                self.side_panel_title(),
                Dock::Right,
            ));
        }
        if self.has_bottom_panel() {
            tabs.push(TabSpec::new(
                TabId::DRIVER_BOTTOM,
                self.bottom_panel_title(),
                Dock::Bottom,
            ));
        }
        tabs
    }

    /// Draws the tab `id`, one of [`Self::tabs`], when it is the active tab of an open dock.
    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, actions: &mut Actions) {
        match id {
            TabId::DRIVER_SIDE => self.render_side_panel(ui, actions),
            TabId::DRIVER_BOTTOM => self.render_bottom_panel(ui, actions),
            _ => {}
        }
    }

    /// Whether the default [`Self::tabs`] include the side panel.
    fn has_side_panel(&self) -> bool {
        false
    }

    fn side_panel_title(&self) -> &str {
        "Configuration"
    }

    /// Whether the default [`Self::tabs`] include the bottom panel.
    fn has_bottom_panel(&self) -> bool {
        false
    }

    fn bottom_panel_title(&self) -> &str {
        "Plots & Metrics"
    }

    /// Driver-specific menus shown before the shell's "View" menu.
    fn render_menu_items(&mut self, _ui: &mut egui::Ui, _actions: &mut Actions) {}

    /// Compact action widgets (e.g. a one-click "Run All Tests" button and suite pass/fail pill)
    /// at the end of the main toolbar.
    fn render_toolbar_actions(&mut self, _ui: &mut egui::Ui, _actions: &mut Actions) {}

    /// The default side-panel tab, shown when [`Self::has_side_panel`].
    fn render_side_panel(&mut self, _ui: &mut egui::Ui, _actions: &mut Actions) {}

    /// The default bottom-panel tab, shown when [`Self::has_bottom_panel`].
    fn render_bottom_panel(&mut self, _ui: &mut egui::Ui, _actions: &mut Actions) {}
}

/// What changed in a driver since the shell last called [`SimulationDriver::poll`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriverEvents {
    /// Fresh data arrived or a readback is still in flight: draw another frame.
    pub repaint: bool,
    /// The active [`FieldData`] was replaced, so the viewers must rebind their GPU buffers.
    pub grid_replaced: bool,
    /// Tabs to open and select, in order (e.g. the suite when a run starts).
    pub focus_tabs: Vec<TabId>,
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

    fn render_menu_items(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) {
        ui::overlay_menu(ui, &mut self.visibility);
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) {
        let step = self.sim.current_step();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(&self.title);
            ui.separator();
            ui.strong("Simulation Setup");
            ui::sim_setup_grid(ui, "custom_sim:setup_grid", &self.overlay, step);

            ui.add_space(6.0);
            ui.separator();
            ui.strong("3D / 2D Overlays & Elements");
            ui::overlay_inspector(ui, "custom_sim", &self.overlay, &mut self.visibility);
        });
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
