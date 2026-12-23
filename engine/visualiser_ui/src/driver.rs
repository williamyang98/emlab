use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use cgmath::Vector3;
use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};

use crate::{
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    report::RadiationPattern3D,
    ui::{Actions, TabId, TabSpec, ViewId, ViewSpec},
};

/// Status snapshot behind the toolbar of [`crate::app::VisualiserUi`].
#[derive(Clone, Debug)]
pub struct SourceStatus {
    pub title: String,
    pub current_step: usize,
    pub is_running: bool,
    pub pml_enabled: bool,
    pub grid_size: Vector3<usize>,
    pub can_step: bool,
    pub can_reset: bool,
    pub last_error: Option<String>,
}

/// What the toolbar's progress bar says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunProgress {
    /// What is running and how far it is, or what was last run.
    pub text: String,
    /// How much of the run is done, from 0 to 1. `None` for a run without an end.
    pub fraction: Option<f32>,
}

/// What changed in a source since the shell last called [`SimSource::poll`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceEvents {
    /// Fresh data arrived or a readback is still in flight: draw another frame.
    pub repaint: bool,
    /// The active [`FieldData`] was replaced, so the 3D scene must rebind its GPU buffers.
    pub grid_replaced: bool,
}

/// Where the workbench's fields come from: a simulation, or a snapshot of one.
///
/// Implement only [`Self::field_data`] and [`Self::status`] for a read-only view. Everything
/// the source can also describe — its setup overlay, a radiation pattern, a declared scene — the
/// shell shows in its Workbench tab (`Setup`, `Geometry`, `Layers`) and in the 3D scene's layers.
pub trait SimSource {
    fn field_data(&self) -> FieldData;
    fn status(&self) -> SourceStatus;

    /// What the toolbar's progress bar says. By default just the step, as the run's length isn't
    /// known here.
    fn run_progress(&self) -> RunProgress {
        let SourceStatus { is_running, current_step, .. } = self.status();
        let text = match (is_running, current_step) {
            (true, step) => format!("Running — step {step}"),
            (false, 0) => "Not started".to_owned(),
            (false, step) => format!("Step {step}"),
        };
        RunProgress { text, fraction: None }
    }

    /// Why there is nothing to start or step, such as an invalid design. Not asked while running.
    fn cannot_start(&self) -> Option<String> {
        None
    }

    fn suggested_z_slice(&self) -> usize {
        self.field_data().grid_size.z / 2
    }

    /// Probes, sources, PEC sheets, lumped elements and CPML bounds, drawn over the 3D scene and
    /// listed in the Setup tab.
    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        None
    }

    /// A full-sphere far-field directivity pattern, drawn by the scene's lobe layer.
    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        None
    }

    /// The declared scene behind the simulation and the mesh it was baked from, for the 3D
    /// scene's geometry layers and inspector. Called every frame, so compute it lazily and
    /// return the same `Arc` until the simulation changes. `None` for simulations built cell by
    /// cell.
    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        None
    }

    /// Starts or pauses stepping. Ignored unless [`SourceStatus::can_step`].
    fn set_running(&mut self, _running: bool) {}

    /// Advances `steps` time steps. Ignored unless [`SourceStatus::can_step`].
    fn step(&mut self, _steps: usize) {}

    /// Zeroes the fields. Ignored unless [`SourceStatus::can_reset`].
    fn reset(&mut self) {}

    /// Called by the shell once per frame, after the page's UI ran and queued actions were
    /// applied, just before the viewport draws. Finish any non-blocking GPU readbacks here and
    /// report whether the [`FieldData`] was replaced since the last poll (by stepping, by the
    /// page's own UI, or by an external caller).
    fn poll(&mut self) -> SourceEvents {
        SourceEvents::default()
    }
}

/// A [`SimSource`] plus whatever UI it adds to the workbench beyond the shell's own tabs.
///
/// Every method has a default, so a plain source is a page with `impl WorkbenchPage for X {}`.
/// Pages with their own controls (the validation suite, the phased array) add tabs and menus, and
/// change shell state by pushing [`crate::ui::Action`]s.
pub trait WorkbenchPage: SimSource {
    /// Full-window views the page adds to the menu bar, before the workbench; the first one is
    /// shown at start (unless [`Self::initial_view`] overrides it). Fill one with tabs placed in
    /// it with [`TabSpec::in_view`].
    fn views(&self) -> Vec<ViewSpec> {
        Vec::new()
    }

    /// The view shown when the page first opens. Defaults to the first view in [`Self::views`],
    /// or [`ViewId::WORKBENCH`] if the page declares none.
    fn initial_view(&self) -> ViewId {
        self.views()
            .first()
            .map_or(ViewId::WORKBENCH, |v| v.id)
    }

    /// The tabs this page adds to the docks, in order, before the shell's own. Called every
    /// frame, so the set may change with the page's state.
    fn tabs(&self) -> Vec<TabSpec> {
        Vec::new()
    }

    /// Draws the tab `id`, one of [`Self::tabs`], when it is the active tab of an open dock.
    fn tab_ui(&mut self, _id: TabId, _ui: &mut egui::Ui, _actions: &mut Actions) {}

    /// Tabs to open and select, in order, since the shell last asked (e.g. the suite when a run
    /// starts from code rather than from the page's own UI). Polled once per frame.
    fn take_focus_requests(&mut self) -> Vec<TabId> {
        Vec::new()
    }

    /// Whether the page draws the layers of a board, so that the view bar offers their colours.
    fn has_pcb_layers(&self) -> bool {
        false
    }

    /// Page menus, shown before the shell's "Panels" menu.
    fn menu_ui(&mut self, _ui: &mut egui::Ui, _actions: &mut Actions) {}
}

/// Holds either an owned [`Simulation`] or a mutable borrow of an existing one so callers (such
/// as Python `em_lab.ui.inspect` / `em_lab.ui.run_visualiser`) retain ownership after the window closes.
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
    /// The declared scene and mesh attached with [`Self::with_scene_geometry`].
    geometry: Option<Arc<SceneGeometry>>,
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
            geometry: None,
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

    /// Attaches the declared scene and the mesh the simulation was baked from, for the 3D
    /// scene's geometry layers and the Geometry tab. Fails when the mesh is not this grid.
    pub fn with_scene_geometry(mut self, geometry: Arc<SceneGeometry>) -> Result<Self, String> {
        geometry.check_matches(&self.sim.field_data())?;
        self.geometry = Some(geometry);
        Ok(self)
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

impl SimSource for CustomSimulationDriver<'_> {
    fn field_data(&self) -> FieldData {
        self.sim.field_data()
    }

    fn status(&self) -> SourceStatus {
        let can_mutate = !matches!(self.action, StepAction::ReadOnly);
        SourceStatus {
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

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.geometry.clone()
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
}

impl WorkbenchPage for CustomSimulationDriver<'_> {}

/// Lightweight zero-copy read-only driver for inspecting any baked [`FieldData`] without a
/// [`Simulation`].
pub struct FieldDataInspector {
    title: String,
    field_data: FieldData,
    overlay: SceneOverlay,
    suggested_z: usize,
    /// The declared scene and mesh attached with [`Self::with_scene_geometry`].
    geometry: Option<Arc<SceneGeometry>>,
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
            geometry: None,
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

    /// Attaches the declared scene and the mesh the fields were baked from, for the 3D scene's
    /// geometry layers and the Geometry tab. Fails when the mesh is not this grid.
    pub fn with_scene_geometry(mut self, geometry: Arc<SceneGeometry>) -> Result<Self, String> {
        geometry.check_matches(&self.field_data)?;
        self.geometry = Some(geometry);
        Ok(self)
    }
}

impl SimSource for FieldDataInspector {
    fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    fn status(&self) -> SourceStatus {
        SourceStatus {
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

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.geometry.clone()
    }
}

impl WorkbenchPage for FieldDataInspector {}
