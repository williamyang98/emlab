//! Dedicated zero-copy [`SimulationDriver`] for visualizing a live running simulation
//! driven externally (e.g. from Python/NumPy scripts, `asyncio` apps, or KiCad 9 IPC plugins).
//!
//! Displays the exact simulation setup sent to the engine (grid dimensions, physical size,
//! spacing, `dt`, current step & physical time, CPML slabs), interactive 3D & 2D overlays for
//! field probe locations/extents, current sources, PEC sheets, and lumped RLC elements, plus
//! optional user-supplied plots/metrics.

use ec_fdtd_3d::simulation::Simulation;

use crate::{
    driver::{DriverStatus, SimulationDriver},
    ec_fdtd_3d_viewer::GridComponents,
    overlays::{
        OverlayVisibility, SceneOverlay, format_length_si, format_time_si, probe_palette_color,
    },
    plot_panel::{UiReport, render_metrics_table, render_overall_badge, render_plots_panel},
};

/// Live running-simulation inspector backend for `visualise_running`.
///
/// Shares GPU field buffers zero-copy (`GridComponents`) without borrowing or owning the
/// [`Simulation`], so Python scripts or Rust loops remain in full control of stepping,
/// async probe readbacks, and streaming while optionally inspecting setup geometry and fields.
pub struct RunningSimDriver {
    title: String,
    components: GridComponents,
    overlay: SceneOverlay,
    visibility: OverlayVisibility,
    suggested_z: usize,
    current_step: usize,
    report: UiReport,
    selected_plot_idx: usize,
    grid_rebind_needed: bool,
}

impl RunningSimDriver {
    pub fn from_simulation(
        title: impl Into<String>,
        sim: &Simulation,
        suggested_z: Option<usize>,
    ) -> Self {
        let components: GridComponents = (&sim.setup().grid).into();
        let overlay = SceneOverlay::from_simulation(sim);
        let max_z = components.grid_size.z.saturating_sub(1);
        let z = suggested_z
            .unwrap_or(components.grid_size.z / 2)
            .min(max_z);
        Self {
            title: title.into(),
            components,
            overlay,
            visibility: OverlayVisibility::default(),
            suggested_z: z,
            current_step: sim.current_step(),
            report: UiReport::default(),
            selected_plot_idx: 0,
            grid_rebind_needed: false,
        }
    }

    /// Synchronizes step count, probe sample count, and live setup/probe/source/PEC/lumped
    /// overlays from `sim` without rebinding GPU buffers when the grid is unchanged.
    pub fn sync_from_simulation(&mut self, sim: &Simulation) {
        self.current_step = sim.current_step();
        let new_overlay = SceneOverlay::from_simulation(sim);
        if new_overlay.metadata.grid_size != self.components.grid_size {
            self.components = (&sim.setup().grid).into();
            self.suggested_z = self
                .suggested_z
                .min(self.components.grid_size.z.saturating_sub(1));
            self.grid_rebind_needed = true;
        }
        if let Some(hl) = self.visibility.highlighted_probe
            && hl >= new_overlay.probes.len()
        {
            self.visibility.highlighted_probe = None;
        }
        self.overlay = new_overlay;
    }

    /// Replaces the displayed simulation zero-copy (rebinds 3D/2D viewers to `sim`'s GPU buffers).
    pub fn set_simulation(
        &mut self,
        sim: &Simulation,
        title: Option<String>,
        suggested_z: Option<usize>,
    ) {
        let components: GridComponents = (&sim.setup().grid).into();
        let max_z = components.grid_size.z.saturating_sub(1);
        self.suggested_z = suggested_z
            .unwrap_or(components.grid_size.z / 2)
            .min(max_z);
        self.components = components;
        self.overlay = SceneOverlay::from_simulation(sim);
        self.visibility.highlighted_probe = None;
        self.current_step = sim.current_step();
        if let Some(t) = title {
            self.title = t;
        }
        self.grid_rebind_needed = true;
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
        if self.selected_plot_idx >= self.report.plots.len() {
            self.selected_plot_idx = 0;
        }
    }

    pub fn clear_report(&mut self) {
        self.report = UiReport::default();
        self.selected_plot_idx = 0;
    }
}

impl SimulationDriver for RunningSimDriver {
    fn grid_components(&self) -> GridComponents {
        self.components.clone()
    }

    fn status(&self) -> DriverStatus {
        DriverStatus {
            title: self.title.clone(),
            current_step: self.current_step,
            is_running: false,
            pml_enabled: self.overlay.pml.enabled,
            grid_size: self.components.grid_size,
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
        !self.report.plots.is_empty()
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
        let t_sim = (self.current_step as f64) * (self.overlay.metadata.dt as f64);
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
            let sim_time = (self.current_step as f64) * (meta.dt as f64);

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
                    ui.monospace(format_time_si(meta.dt as f64));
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

            // 2. Overlay Layer Toggles
            ui.add_space(6.0);
            ui.separator();
            ui.strong("3D / 2D Overlays");
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.visibility.probes, "Probes");
                ui.checkbox(&mut self.visibility.sources, "Sources");
                ui.checkbox(&mut self.visibility.pec_sheets, "PEC");
                ui.checkbox(&mut self.visibility.lumped_elements, "Lumped");
                ui.checkbox(&mut self.visibility.pml_bounds, "CPML");
                ui.checkbox(&mut self.visibility.labels, "Labels");
            });

            // 3. Field Probes Inspector (click row to highlight box in 3D/2D!)
            ui.add_space(6.0);
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong(format!("Field Probes ({})", self.overlay.probes.len()));
                if self.visibility.highlighted_probe.is_some()
                    && ui.small_button("Clear highlight").clicked()
                {
                    self.visibility.highlighted_probe = None;
                }
            });
            if self.overlay.probes.is_empty() {
                ui.label("No field probes registered.");
            } else {
                ui.small("Click a probe to highlight its bounding box in the 3D/2D view:");
                egui::Grid::new("running_sim:probes_table")
                    .num_columns(5)
                    .striped(true)
                    .spacing([6.0, 3.0])
                    .show(ui, |ui| {
                        ui.strong("Label");
                        ui.strong("Field");
                        ui.strong("Offset");
                        ui.strong("Size");
                        ui.strong("Op");
                        ui.end_row();

                        for probe in &self.overlay.probes {
                            let is_hl = self.visibility.highlighted_probe == Some(probe.id);
                            let col = probe_palette_color(probe.id);
                            let text = egui::RichText::new(format!("#{} {}", probe.id, probe.label))
                                .color(if is_hl {
                                    egui::Color32::from_rgb(255, 255, 110)
                                } else {
                                    col
                                });
                            if ui.selectable_label(is_hl, text).clicked() {
                                self.visibility.highlighted_probe =
                                    if is_hl { None } else { Some(probe.id) };
                            }
                            ui.monospace(probe.field_short());
                            ui.monospace(format!(
                                "({},{},{})",
                                probe.offset[0], probe.offset[1], probe.offset[2]
                            ));
                            ui.monospace(format!(
                                "{}×{}×{}",
                                probe.size[0], probe.size[1], probe.size[2]
                            ));
                            ui.monospace(probe.reduction_short());
                            ui.end_row();
                        }
                    });
            }

            // 4. Current Sources
            if !self.overlay.sources.is_empty() {
                ui.add_space(6.0);
                ui.collapsing(
                    format!("Current Sources ({})", self.overlay.sources.len()),
                    |ui| {
                        egui::Grid::new("running_sim:sources_table")
                            .num_columns(4)
                            .striped(true)
                            .spacing([8.0, 3.0])
                            .show(ui, |ui| {
                                ui.strong("#");
                                ui.strong("Dir");
                                ui.strong("Offset / Size");
                                ui.strong("Value");
                                ui.end_row();
                                for src in &self.overlay.sources {
                                    ui.monospace(format!("{}", src.index));
                                    ui.monospace(format!("{:?}", src.direction));
                                    ui.monospace(format!(
                                        "({},{},{}) + {}×{}×{}",
                                        src.offset[0],
                                        src.offset[1],
                                        src.offset[2],
                                        src.size[0],
                                        src.size[1],
                                        src.size[2],
                                    ));
                                    ui.monospace(format!("{:.3e}", src.value));
                                    ui.end_row();
                                }
                            });
                    },
                );
            }

            // 5. PEC Sheets
            if !self.overlay.pec_sheets.is_empty() {
                ui.collapsing(
                    format!("PEC Sheets ({})", self.overlay.pec_sheets.len()),
                    |ui| {
                        egui::Grid::new("running_sim:pec_table")
                            .num_columns(4)
                            .striped(true)
                            .spacing([8.0, 3.0])
                            .show(ui, |ui| {
                                ui.strong("#");
                                ui.strong("Plane");
                                ui.strong("U");
                                ui.strong("V");
                                ui.end_row();
                                for pec in &self.overlay.pec_sheets {
                                    ui.monospace(format!("{}", pec.index));
                                    ui.monospace(format!("{:?}={}", pec.normal, pec.plane_index));
                                    ui.monospace(format!("{}..{}", pec.u_range.start, pec.u_range.end));
                                    ui.monospace(format!("{}..{}", pec.v_range.start, pec.v_range.end));
                                    ui.end_row();
                                }
                            });
                    },
                );
            }

            // 6. Lumped RLC Elements
            if !self.overlay.lumped_elements.is_empty() {
                ui.collapsing(
                    format!("Lumped Elements ({})", self.overlay.lumped_elements.len()),
                    |ui| {
                        egui::Grid::new("running_sim:lumped_table")
                            .num_columns(4)
                            .striped(true)
                            .spacing([8.0, 3.0])
                            .show(ui, |ui| {
                                ui.strong("#");
                                ui.strong("Kind");
                                ui.strong("Dir");
                                ui.strong("Offset / Size");
                                ui.end_row();
                                for elem in &self.overlay.lumped_elements {
                                    ui.monospace(format!("{}", elem.index));
                                    ui.monospace(&elem.kind_label);
                                    ui.monospace(format!("{:?}", elem.direction));
                                    ui.monospace(format!(
                                        "({},{},{}) + {}×{}×{}",
                                        elem.offset[0],
                                        elem.offset[1],
                                        elem.offset[2],
                                        elem.size[0],
                                        elem.size[1],
                                        elem.size[2],
                                    ));
                                    ui.end_row();
                                }
                            });
                    },
                );
            }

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
        render_plots_panel(
            ui,
            "running_sim:plot",
            &self.report.plots,
            &mut self.selected_plot_idx,
        );
    }
}
