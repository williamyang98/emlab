//! Remote viewer workbench page (`page_remote`) for live externally-driven EC-FDTD
//! simulations (Python/NumPy scripts, `asyncio` apps, KiCad IPC plugins, or custom Rust loops).
//!
//! Shares GPU field buffers zero-copy ([`FieldData`]) without borrowing or owning the
//! [`Simulation`], and presents the standardised `[Remote View, Workbench, Profiler]` page tabs:
//! - **Remote View**: plots (cartesian & polar), tables, descriptions, info rows, and pass/fail
//!   metric checks supplied by the remote caller (plus a live setup summary before a report
//!   arrives).
//! - **Workbench**: the 3D/2D scene with `Geometry`, `Layers`, and `Setup` docks.
//! - **Profiler**: CPU/GPU timeline, flamegraph, and utilisation provided by `VisualiserUi`.

use std::sync::Arc;

use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};
use visualiser_ui::{
    driver::{SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    plot_panel::PolarPlotState,
    report::{
        DescriptionSection, InfoRow, MetricCheck, PlotData, PolarPlotData, RadiationPattern3D,
        Report, TableData,
    },
    ui::{self, Actions, Dock, TabId, TabSpec, ViewId, ViewSpec, icons},
};

/// The Remote Viewer's page-specific view: plots, tables, metrics, and descriptions.
pub const REMOTE_VIEW: ViewId = ViewId("remote:view");
/// Summary, descriptions, info rows, metric checks (and setup summary) in the right dock.
pub const OVERVIEW_TAB: TabId = TabId("remote:overview");
/// Cartesian and polar plots in the centre of [`REMOTE_VIEW`].
pub const PLOTS_TAB: TabId = TabId("remote:plots");
/// Structured data tables in the centre of [`REMOTE_VIEW`] (offered when tables exist).
pub const TABLES_TAB: TabId = TabId("remote:tables");

/// Live externally-driven simulation page for `remote_workbench` and Python bindings.
///
/// Shares GPU field buffers zero-copy ([`FieldData`]) without borrowing or owning the
/// [`Simulation`], so Python scripts or Rust loops remain in full control of stepping,
/// async probe readbacks, and streaming while inspecting setup geometry, fields, plots,
/// tables, and metrics.
pub struct RemoteViewer {
    title: String,
    view_title: String,
    field_data: FieldData,
    overlay: SceneOverlay,
    suggested_z: usize,
    current_step: usize,
    report: Report,
    polar_plots: Vec<PolarPlotData>,
    radiation_pattern: Option<RadiationPattern3D>,
    grid_rebind_needed: bool,
    /// The declared scene and mesh the caller attached with [`Self::set_scene_geometry`].
    geometry: Option<Arc<SceneGeometry>>,
    plot_idx: usize,
    table_idx: usize,
    polar_state: PolarPlotState,
}

impl RemoteViewer {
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
            view_title: "Remote View".to_owned(),
            field_data,
            overlay,
            suggested_z: z,
            current_step: sim.current_step(),
            report: Report::default(),
            polar_plots: Vec::new(),
            radiation_pattern: None,
            grid_rebind_needed: false,
            geometry: None,
            plot_idx: 0,
            table_idx: 0,
            polar_state: PolarPlotState::default(),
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

    /// Sets the label of the page-specific tab (defaults to `"Remote View"`).
    pub fn set_view_title(&mut self, title: impl Into<String>) {
        self.view_title = title.into();
    }

    pub fn set_step(&mut self, step: usize) {
        self.current_step = step;
    }

    pub fn overlay(&self) -> &SceneOverlay {
        &self.overlay
    }

    pub fn set_report(&mut self, report: Report) {
        self.report = report;
    }

    pub fn report(&self) -> Option<&Report> {
        (!self.report.is_empty()).then_some(&self.report)
    }

    pub fn polar_plots(&self) -> &[PolarPlotData] {
        &self.polar_plots
    }

    pub fn report_data(&self) -> &Report {
        &self.report
    }

    pub fn report_data_mut(&mut self) -> &mut Report {
        &mut self.report
    }

    pub fn set_summary(&mut self, summary: impl Into<String>) {
        self.report.summary = summary.into();
    }

    pub fn add_description(&mut self, section: DescriptionSection) {
        self.report.descriptions.push(section);
    }

    pub fn add_info(&mut self, row: InfoRow) {
        self.report.info.push(row);
    }

    pub fn add_metric(&mut self, check: MetricCheck) {
        self.report.metrics.push(check);
    }

    pub fn add_table(&mut self, table: TableData) {
        self.report.tables.push(table);
    }

    pub fn add_plot(&mut self, plot: PlotData) {
        self.report.plots.push(plot);
    }

    pub fn set_polar_plots(&mut self, polar_plots: Vec<PolarPlotData>) {
        self.polar_plots = polar_plots;
    }

    pub fn add_polar_plot(&mut self, plot: PolarPlotData) {
        self.polar_plots.push(plot);
    }

    pub fn set_radiation_pattern_3d(&mut self, pattern: Option<RadiationPattern3D>) {
        self.radiation_pattern = pattern;
    }

    pub fn clear_report(&mut self) {
        self.report = Report::default();
        self.polar_plots.clear();
        self.radiation_pattern = None;
        self.plot_idx = 0;
        self.table_idx = 0;
    }

    fn render_overview(&self, ui: &mut egui::Ui) {
        if ui::has_metrics(&self.report) {
            ui::metrics_tab(ui, &self.report);
        } else {
            egui::ScrollArea::vertical()
                .id_salt("remote:overview_empty_scroll")
                .show(ui, |ui| {
                    ui::card(ui, Some("Simulation setup"), |ui| {
                        ui::sim_setup_grid(
                            ui,
                            "remote:overview_setup_grid",
                            &self.overlay,
                            self.current_step,
                        );
                    });
                    ui::card(ui, Some("Remote content"), |ui| {
                        ui.weak(
                            "Push summary, descriptions, info rows, metrics, tables, or plots \
                             from Python or Rust to populate this view. Switch to Workbench for \
                             the live 3D scene.",
                        );
                    });
                });
        }
    }
}

impl SimSource for RemoteViewer {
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

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        self.radiation_pattern.clone()
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.geometry.clone()
    }

    fn poll(&mut self) -> SourceEvents {
        SourceEvents {
            repaint: false,
            grid_replaced: std::mem::take(&mut self.grid_rebind_needed),
        }
    }
}

impl WorkbenchPage for RemoteViewer {
    fn views(&self) -> Vec<ViewSpec> {
        vec![
            ViewSpec::new(REMOTE_VIEW, icons::ICON_ANALYTICS, &self.view_title)
                .hover("Live remote plots, tables, metrics and descriptions"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        let mut tabs = vec![
            TabSpec::new(OVERVIEW_TAB, "Overview", Dock::Right).in_view(REMOTE_VIEW),
            TabSpec::new(PLOTS_TAB, "Plots", Dock::Center).in_view(REMOTE_VIEW),
        ];
        if !self.report.tables.is_empty() {
            tabs.push(TabSpec::new(TABLES_TAB, "Tables", Dock::Center).in_view(REMOTE_VIEW));
        }
        tabs
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        match id {
            OVERVIEW_TAB => self.render_overview(ui),
            PLOTS_TAB => {
                let report = (!self.report.is_empty()).then_some(&self.report);
                ui::plots_tab(
                    ui,
                    report,
                    &self.polar_plots,
                    &mut self.plot_idx,
                    &mut self.polar_state,
                );
            }
            TABLES_TAB => {
                ui::tables_tab(ui, &self.report.tables, &mut self.table_idx);
            }
            _ => {}
        }
    }
}
