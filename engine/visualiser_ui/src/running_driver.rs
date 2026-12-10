//! Dedicated zero-copy [`SimSource`] for visualizing a live running simulation
//! driven externally (e.g. from Python/NumPy scripts, `asyncio` apps, or KiCad 9 IPC plugins).
//!
//! Displays the exact simulation setup sent to the engine (grid dimensions, physical size,
//! spacing, `dt`, current step & physical time, CPML slabs), interactive 3D & 2D overlays for
//! field probe locations/extents, current sources, PEC sheets, and lumped RLC elements, plus
//! optional user-supplied plots/metrics.

use std::sync::Arc;

use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};

use crate::{
    driver::{SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    lobe_viewer::RadiationPattern3DData,
    overlays::SceneOverlay,
    plot_panel::{UiPolarPlotData, UiReport},
};

/// Live running-simulation inspector backend for `visualise_running`.
///
/// Shares GPU field buffers zero-copy ([`FieldData`]) without borrowing or owning the
/// [`Simulation`], so Python scripts or Rust loops remain in full control of stepping,
/// async probe readbacks, and streaming while optionally inspecting setup geometry and fields.
pub struct RunningSimDriver {
    title: String,
    field_data: FieldData,
    overlay: SceneOverlay,
    suggested_z: usize,
    current_step: usize,
    report: UiReport,
    polar_plots: Vec<UiPolarPlotData>,
    radiation_pattern: Option<RadiationPattern3DData>,
    grid_rebind_needed: bool,
    /// The declared scene and mesh the caller attached with [`Self::set_scene_geometry`].
    geometry: Option<Arc<SceneGeometry>>,
}

impl RunningSimDriver {
    pub fn from_simulation(
        title: impl Into<String>,
        sim: &Simulation,
        suggested_z: Option<usize>,
    ) -> Self {
        let field_data = sim.field_data();
        let overlay = SceneOverlay::from_simulation(sim);
        let max_z = field_data.grid_size.z.saturating_sub(1);
        let z = suggested_z
            .unwrap_or(field_data.grid_size.z / 2)
            .min(max_z);
        Self {
            title: title.into(),
            field_data,
            overlay,
            suggested_z: z,
            current_step: sim.current_step(),
            report: UiReport::default(),
            polar_plots: Vec::new(),
            radiation_pattern: None,
            grid_rebind_needed: false,
            geometry: None,
        }
    }

    /// Synchronizes step count, probe sample count, and live setup/probe/source/PEC/lumped
    /// overlays from `sim` without rebinding GPU buffers when the grid is unchanged.
    pub fn sync_from_simulation(&mut self, sim: &Simulation) {
        self.current_step = sim.current_step();
        let new_overlay = SceneOverlay::from_simulation(sim);
        if new_overlay.metadata.grid_size != self.field_data.grid_size {
            self.field_data = sim.field_data();
            self.suggested_z = self
                .suggested_z
                .min(self.field_data.grid_size.z.saturating_sub(1));
            self.grid_rebind_needed = true;
        }
        self.overlay = new_overlay;
    }

    /// Replaces the displayed simulation zero-copy (rebinds 3D/2D viewers to `sim`'s GPU buffers).
    /// Clears any attached scene geometry, which described the previous simulation.
    pub fn set_simulation(
        &mut self,
        sim: &Simulation,
        title: Option<String>,
        suggested_z: Option<usize>,
    ) {
        let field_data = sim.field_data();
        let max_z = field_data.grid_size.z.saturating_sub(1);
        self.suggested_z = suggested_z
            .unwrap_or(field_data.grid_size.z / 2)
            .min(max_z);
        self.field_data = field_data;
        self.overlay = SceneOverlay::from_simulation(sim);
        self.current_step = sim.current_step();
        if let Some(t) = title {
            self.title = t;
        }
        self.grid_rebind_needed = true;
        self.geometry = None;
    }

    /// Attaches the declared scene and the mesh the simulation was baked from, filling the 3D
    /// scene's geometry and mesh layers and the geometry inspector. Fails, leaving the current
    /// geometry, when the mesh is not the displayed simulation's grid. `None` detaches it.
    pub fn set_scene_geometry(&mut self, geometry: Option<Arc<SceneGeometry>>) -> Result<(), String> {
        if let Some(g) = &geometry {
            g.check_matches(&self.field_data)?;
        }
        self.geometry = geometry;
        Ok(())
    }

    pub fn scene_geometry_attached(&self) -> Option<&Arc<SceneGeometry>> {
        self.geometry.as_ref()
    }

    pub fn set_title(&mut self, title: impl Into<String>) {
        self.title = title.into();
    }

    pub fn set_step(&mut self, step: usize) {
        self.current_step = step;
    }

    pub fn overlay(&self) -> &SceneOverlay {
        &self.overlay
    }

    pub fn set_report(&mut self, report: UiReport) {
        self.report = report;
    }

    pub fn set_polar_plots(&mut self, polar_plots: Vec<UiPolarPlotData>) {
        self.polar_plots = polar_plots;
    }

    pub fn set_radiation_pattern_3d(&mut self, pattern: Option<RadiationPattern3DData>) {
        self.radiation_pattern = pattern;
    }

    pub fn clear_report(&mut self) {
        self.report = UiReport::default();
        self.polar_plots.clear();
        self.radiation_pattern = None;
    }
}

impl SimSource for RunningSimDriver {
    fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    fn status(&self) -> SourceStatus {
        SourceStatus {
            title: self.title.clone(),
            current_step: self.current_step,
            is_running: false,
            pml_enabled: self.overlay.pml.enabled,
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

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3DData> {
        self.radiation_pattern.clone()
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.geometry.clone()
    }

    fn report(&self) -> Option<&UiReport> {
        (!self.report.is_empty()).then_some(&self.report)
    }

    fn polar_plots(&self) -> &[UiPolarPlotData] {
        &self.polar_plots
    }

    fn poll(&mut self) -> SourceEvents {
        SourceEvents {
            repaint: false,
            grid_replaced: std::mem::take(&mut self.grid_rebind_needed),
        }
    }
}

impl WorkbenchPage for RunningSimDriver {}
