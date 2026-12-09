//! Dedicated zero-copy [`SimulationDriver`] for visualizing a live running simulation
//! driven externally (e.g. from Python/NumPy scripts, `asyncio` apps, or KiCad 9 IPC plugins).
//!
//! Displays the exact simulation setup sent to the engine (grid dimensions, physical size,
//! spacing, `dt`, current step & physical time, CPML slabs), interactive 3D & 2D overlays for
//! field probe locations/extents, current sources, PEC sheets, and lumped RLC elements, plus
//! optional user-supplied plots/metrics.

use std::sync::Arc;

use ec_fdtd_3d::{grid::FieldData, simulation::Simulation};

use crate::{
    driver::{DriverStatus, SimulationDriver},
    geometry_inspector::SceneGeometry,
    lobe_viewer::RadiationPattern3DData,
    overlays::{
        OverlayVisibility, SceneOverlay, format_length_si, format_time_si, render_overlays_widget,
    },
    plot_panel::{
        PolarPlotState, UiPolarPlotData, UiReport, render_metrics_table, render_overall_badge,
        render_plots_panel, render_polar_plot,
    },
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
    visibility: OverlayVisibility,
    suggested_z: usize,
    current_step: usize,
    report: UiReport,
    polar_plots: Vec<UiPolarPlotData>,
    polar_state: PolarPlotState,
    radiation_pattern: Option<RadiationPattern3DData>,
    selected_plot_idx: usize,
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
            visibility: OverlayVisibility::default(),
            suggested_z: z,
            current_step: sim.current_step(),
            report: UiReport::default(),
            polar_plots: Vec::new(),
            polar_state: PolarPlotState::default(),
            radiation_pattern: None,
            selected_plot_idx: 0,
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
        self.visibility.clamp_highlight(&new_overlay);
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
        self.visibility.highlighted = None;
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

    pub fn overlay_visibility(&self) -> OverlayVisibility {
        self.visibility
    }

    pub fn set_overlay_visibility(&mut self, vis: OverlayVisibility) {
        self.visibility = vis;
    }

    pub fn overlay_visibility_mut(&mut self) -> &mut OverlayVisibility {
        &mut self.visibility
    }

    pub fn set_report(&mut self, report: UiReport) {
        self.report = report;
        let total = self.report.plots.len() + self.polar_plots.len();
        if self.selected_plot_idx >= total {
            self.selected_plot_idx = 0;
        }
    }

    pub fn set_polar_plots(&mut self, polar_plots: Vec<UiPolarPlotData>) {
        self.polar_plots = polar_plots;
        let total = self.report.plots.len() + self.polar_plots.len();
        if self.selected_plot_idx >= total {
            self.selected_plot_idx = 0;
        }
    }

    pub fn set_radiation_pattern_3d(&mut self, pattern: Option<RadiationPattern3DData>) {
        self.radiation_pattern = pattern;
    }

    pub fn clear_report(&mut self) {
        self.report = UiReport::default();
        self.polar_plots.clear();
        self.radiation_pattern = None;
        self.selected_plot_idx = 0;
    }
}

impl SimulationDriver for RunningSimDriver {
    fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    fn status(&self) -> DriverStatus {
        DriverStatus {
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

    fn overlay_visibility(&self) -> Option<OverlayVisibility> {
        Some(self.visibility)
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3DData> {
        self.radiation_pattern.clone()
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.geometry.clone()
    }

    fn set_running(&mut self, _running: bool) {}
    fn step(&mut self, _steps: usize) {}
    fn reset(&mut self) {}

    fn take_grid_rebind(&mut self) -> bool {
        std::mem::take(&mut self.grid_rebind_needed)
    }

    fn has_side_panel(&self) -> bool {
        true
    }

    fn side_panel_title(&self) -> &str {
        "Setup & Probes"
    }

    fn has_bottom_panel(&self) -> bool {
        !self.report.plots.is_empty() || !self.polar_plots.is_empty()
    }

    fn bottom_panel_title(&self) -> &str {
        "Live Plots"
    }

    fn render_menu_items(&mut self, ui: &mut egui::Ui, _show_side_panel: &mut bool) {
        ui.menu_button("Overlays", |ui| {
            ui.checkbox(&mut self.visibility.probes, "Field Probes");
            ui.checkbox(&mut self.visibility.sources, "Current Sources");
            ui.checkbox(&mut self.visibility.pec_sheets, "PEC Sheets");
            ui.checkbox(&mut self.visibility.lumped_elements, "Lumped RLC");
            ui.checkbox(&mut self.visibility.pml_bounds, "CPML Inner Bounds");
            ui.separator();
            ui.checkbox(&mut self.visibility.labels, "Overlay Labels");
        });
    }

    fn render_toolbar_actions(&mut self, ui: &mut egui::Ui, _show_side_panel: &mut bool) {
        ui.separator();
        let t_sim = (self.current_step as f64) * self.overlay.metadata.dt;
        ui.monospace(format!("t = {}", format_time_si(t_sim)));
        if !self.overlay.probes.is_empty() {
            ui.separator();
            ui.toggle_value(
                &mut self.visibility.probes,
                format!("Probes ({})", self.overlay.probes.len()),
            );
        }
        if !self.overlay.sources.is_empty() {
            ui.toggle_value(
                &mut self.visibility.sources,
                format!("Sources ({})", self.overlay.sources.len()),
            );
        }
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(&self.title);
            let meta = &self.overlay.metadata;
            let sz = meta.grid_size;
            let sim_time = (self.current_step as f64) * meta.dt;

            // 1. Setup Summary
            ui.separator();
            ui.strong("Simulation Setup");
            egui::Grid::new("running_sim:setup_grid")
                .num_columns(2)
                .striped(true)
                .spacing([12.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Step");
                    ui.monospace(format!("{}", self.current_step));
                    ui.end_row();

                    ui.label("Simulated Time");
                    ui.monospace(format_time_si(sim_time));
                    ui.end_row();

                    ui.label("Timestep dt");
                    ui.monospace(format_time_si(meta.dt));
                    ui.end_row();

                    ui.label("Grid Cells");
                    ui.monospace(format!("{} × {} × {}", sz.x, sz.y, sz.z));
                    ui.end_row();

                    ui.label("Physical Domain");
                    ui.monospace(format!(
                        "{} × {} × {}",
                        format_length_si(meta.physical_extent[0]),
                        format_length_si(meta.physical_extent[1]),
                        format_length_si(meta.physical_extent[2]),
                    ));
                    ui.end_row();

                    ui.label("Cell Spacing");
                    if meta.is_uniform {
                        ui.monospace(format!(
                            "({}, {}, {})",
                            format_length_si(meta.cell_spacing_min[0]),
                            format_length_si(meta.cell_spacing_min[1]),
                            format_length_si(meta.cell_spacing_min[2]),
                        ));
                    } else {
                        ui.monospace(format!(
                            "non-uniform ({}..{})",
                            format_length_si(
                                meta.cell_spacing_min[0]
                                    .min(meta.cell_spacing_min[1])
                                    .min(meta.cell_spacing_min[2])
                            ),
                            format_length_si(
                                meta.cell_spacing_max[0]
                                    .max(meta.cell_spacing_max[1])
                                    .max(meta.cell_spacing_max[2])
                            ),
                        ));
                    }
                    ui.end_row();

                    ui.label("CPML Slabs");
                    if self.overlay.pml.enabled {
                        let p = &self.overlay.pml;
                        ui.monospace(format!(
                            "x:({},{}) y:({},{}) z:({},{})",
                            p.x_neg, p.x_pos, p.y_neg, p.y_pos, p.z_neg, p.z_pos
                        ));
                    } else {
                        ui.monospace("Disabled (PEC)");
                    }
                    ui.end_row();

                    ui.label("Probe Samples");
                    ui.monospace(format!("{}", meta.recorded_probe_samples));
                    ui.end_row();
                });

            // 2. Shared 3D / 2D Overlays & Interactive Element Inspector
            ui.add_space(6.0);
            ui.separator();
            ui.strong("3D / 2D Overlays & Elements");
            render_overlays_widget(ui, "running_sim", &self.overlay, &mut self.visibility);

            // 7. Optional User-Supplied Report (hidden unless populated)
            if !self.report.is_empty() {
                ui.add_space(6.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.strong("User Diagnostics");
                    if !self.report.metrics.is_empty() {
                        render_overall_badge(ui, &self.report.metrics);
                    }
                });
                if !self.report.summary.is_empty() {
                    ui.label(&self.report.summary);
                }
                if !self.report.info.is_empty() {
                    egui::Grid::new("running_sim:user_info")
                        .num_columns(2)
                        .striped(true)
                        .spacing([12.0, 4.0])
                        .show(ui, |ui| {
                            for row in &self.report.info {
                                ui.label(&row.label);
                                ui.monospace(&row.value);
                                ui.end_row();
                            }
                        });
                }
                if !self.report.metrics.is_empty() {
                    ui.add_space(4.0);
                    render_metrics_table(ui, "running_sim:user_metrics", &self.report.metrics);
                }
            }
        });
        false
    }

    fn render_bottom_panel(&mut self, ui: &mut egui::Ui) {
        if self.polar_plots.is_empty() {
            render_plots_panel(
                ui,
                "running_sim:plot",
                &self.report.plots,
                &mut self.selected_plot_idx,
            );
            return;
        }
        let n_cart = self.report.plots.len();
        let total = n_cart + self.polar_plots.len();
        if self.selected_plot_idx >= total {
            self.selected_plot_idx = 0;
        }
        ui.horizontal(|ui| {
            for (idx, plot) in self.report.plots.iter().enumerate() {
                ui.selectable_value(&mut self.selected_plot_idx, idx, &plot.title);
            }
            for (p_idx, polar) in self.polar_plots.iter().enumerate() {
                ui.selectable_value(&mut self.selected_plot_idx, n_cart + p_idx, &polar.title);
            }
        });
        if self.selected_plot_idx < n_cart {
            let mut single = 0usize;
            render_plots_panel(
                ui,
                "running_sim:plot",
                &self.report.plots[self.selected_plot_idx..=self.selected_plot_idx],
                &mut single,
            );
        } else if let Some(polar) = self.polar_plots.get(self.selected_plot_idx - n_cart) {
            render_polar_plot(ui, polar, &mut self.polar_state);
        }
    }
}
