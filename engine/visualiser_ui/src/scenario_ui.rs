//! Interactive validation-scenario driver with live `egui_plot` charts, error metrics,
//! setup inspection, and parameter editing (desktop and WASM compatible).

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    probes::PendingProbeReadback,
    runner::Setup,
};
use ec_fdtd_scenarios::{
    BuiltScenario, LoadTerminationKind, ScenarioConfig, ScenarioId,
    cases::{
        lumped_circuits::{LumpedLcSpec, LumpedRcSpec},
        lumped_load::LumpedLoadSpec,
        microstrip_z0::MicrostripSpec,
        stepped_sparams::SteppedMicrostripSpec,
    },
    report::{MetricStatus, ScenarioReport},
    setups::{DifferentialPairConfig, DipoleConfig, SingleEndedPairConfig},
};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};
use gpu_common::primitives::Axis3D;
use ndarray::Array2;

use crate::driver::{DriverStatus, SimulationDriver};

const LIVE_READBACK_INTERVAL_STEPS: usize = 16;

/// Built-in validation workbench driver running any [`ec_fdtd_scenarios::ScenarioId`] with
/// live 3D/2D field visualization, non-blocking probe readback, `egui_plot` waveforms/RF plots,
/// setup info, editable parameters, and real-time pass/fail error metrics.
pub struct ScenarioDriver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    selected_id: ScenarioId,
    draft_config: ScenarioConfig,
    active_config: ScenarioConfig,
    built: BuiltScenario,
    is_running: bool,
    auto_stop_at_target: bool,
    last_error: Option<String>,
    pending_readback: Option<PendingProbeReadback>,
    last_report: ScenarioReport,
    last_readback_step: usize,
    selected_plot_idx: usize,
    grid_rebind_needed: bool,
}

impl ScenarioDriver {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        initial_scenario: ScenarioId,
    ) -> Result<Self, String> {
        let config = initial_scenario.default_config();
        Self::with_config(device, queue, initial_scenario, config)
    }

    pub fn with_config(
        device: wgpu::Device,
        queue: wgpu::Queue,
        scenario_id: ScenarioId,
        config: ScenarioConfig,
    ) -> Result<Self, String> {
        let built = config.build(device.clone(), queue.clone())?;
        let empty = Array2::<f32>::zeros((0, built.sim.probes().len()));
        let last_report = built.evaluate_probes(&empty);
        Ok(Self {
            device,
            queue,
            selected_id: scenario_id,
            draft_config: config.clone(),
            active_config: config,
            built,
            is_running: false,
            auto_stop_at_target: true,
            last_error: None,
            pending_readback: None,
            last_report,
            last_readback_step: 0,
            selected_plot_idx: 0,
            grid_rebind_needed: false,
        })
    }

    pub fn selected_id(&self) -> ScenarioId {
        self.selected_id
    }

    pub fn active_config(&self) -> &ScenarioConfig {
        &self.active_config
    }

    pub fn draft_config(&self) -> &ScenarioConfig {
        &self.draft_config
    }

    pub fn draft_config_mut(&mut self) -> &mut ScenarioConfig {
        &mut self.draft_config
    }

    pub fn built(&self) -> &BuiltScenario {
        &self.built
    }

    pub fn report(&self) -> &ScenarioReport {
        &self.last_report
    }

    pub fn auto_stop_at_target(&self) -> bool {
        self.auto_stop_at_target
    }

    pub fn set_auto_stop_at_target(&mut self, auto_stop: bool) {
        self.auto_stop_at_target = auto_stop;
    }

    /// Switches to `scenario_id` using its default configuration and rebuilds the GPU simulation.
    pub fn select_scenario(&mut self, scenario_id: ScenarioId) -> Result<(), String> {
        let cfg = scenario_id.default_config();
        self.selected_id = scenario_id;
        self.draft_config = cfg.clone();
        self.load_config(cfg)
    }

    /// Builds and activates `config`, resetting playback, probes, and report state.
    pub fn load_config(&mut self, config: ScenarioConfig) -> Result<(), String> {
        let built = match config.build(self.device.clone(), self.queue.clone()) {
            Ok(built) => built,
            Err(err) => {
                log::error!("Failed to build scenario: {err}");
                self.is_running = false;
                self.last_error = Some(err.clone());
                return Err(err);
            }
        };
        let empty = Array2::<f32>::zeros((0, built.sim.probes().len()));
        self.last_report = built.evaluate_probes(&empty);
        self.built = built;
        self.active_config = config;
        self.is_running = false;
        self.last_error = None;
        self.pending_readback = None;
        self.last_readback_step = 0;
        self.selected_plot_idx = 0;
        self.grid_rebind_needed = true;
        Ok(())
    }

    /// Asynchronously reads GPU probes and refreshes [`ScenarioReport`].
    pub async fn refresh_report(&mut self) -> &ScenarioReport {
        self.pending_readback = None;
        let raw = self.built.sim.read_probes().await;
        self.last_readback_step = raw.nrows();
        self.last_report = self.built.evaluate_probes(&raw);
        if self.selected_plot_idx >= self.last_report.plots.len() {
            self.selected_plot_idx = 0;
        }
        &self.last_report
    }

    fn maybe_start_readback(&mut self, force: bool) {
        if self.pending_readback.is_some() {
            return;
        }
        let samples = self.built.sim.probes().recorded_samples();
        if samples == 0 {
            return;
        }
        if !force && samples.saturating_sub(self.last_readback_step) < LIVE_READBACK_INTERVAL_STEPS
        {
            return;
        }
        if samples == self.last_readback_step && !force {
            return;
        }
        self.pending_readback = self.built.sim.begin_read_probes();
    }

    fn poll_readback(&mut self) -> bool {
        let Some(pending) = self.pending_readback.as_ref() else {
            return false;
        };
        if let Some(raw) = pending.try_take(&self.device) {
            self.pending_readback = None;
            self.last_readback_step = raw.nrows();
            self.last_report = self.built.evaluate_probes(&raw);
            if self.selected_plot_idx >= self.last_report.plots.len() {
                self.selected_plot_idx = 0;
            }
            return true;
        }
        // Readback still in flight on GPU; keep repainting so it resolves promptly.
        true
    }
}

impl SimulationDriver for ScenarioDriver {
    fn setup(&self) -> &Setup {
        self.built.sim.setup()
    }

    fn status(&self) -> DriverStatus {
        let setup = self.built.sim.setup();
        DriverStatus {
            title: self.built.scenario.title(),
            current_step: self.built.sim.current_step(),
            is_running: self.is_running,
            pml_enabled: setup.grid.pml.is_enabled(),
            grid_size: setup.size,
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.built
            .scenario
            .suggested_z_slice()
            .min(self.built.sim.setup().size.z.saturating_sub(1))
    }

    fn set_running(&mut self, running: bool) {
        if running {
            self.last_error = None;
            let target = self.built.scenario.recommended_steps();
            if self.auto_stop_at_target && self.built.sim.current_step() >= target {
                self.auto_stop_at_target = false;
            }
        }
        self.is_running = running;
        if !running {
            self.maybe_start_readback(true);
        }
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        let target = self.built.scenario.recommended_steps();
        let cur = self.built.sim.current_step();
        let (actual_steps, hit_target) = if self.is_running && self.auto_stop_at_target {
            if cur >= target {
                self.is_running = false;
                self.maybe_start_readback(true);
                return;
            }
            let remaining = target - cur;
            let run = steps.min(remaining);
            (run, run == remaining)
        } else {
            (steps, false)
        };

        self.built.step(actual_steps);
        if hit_target {
            self.is_running = false;
        }
        let _ = self.poll_readback();
        self.maybe_start_readback(hit_target || !self.is_running);
    }

    fn reset(&mut self) {
        self.is_running = false;
        self.last_error = None;
        self.pending_readback = None;
        self.last_readback_step = 0;
        self.built.reset();
        let empty = Array2::<f32>::zeros((0, self.built.sim.probes().len()));
        self.last_report = self.built.evaluate_probes(&empty);
    }

    fn poll_async(&mut self) -> bool {
        let updated = self.poll_readback();
        if !self.is_running
            && self.pending_readback.is_none()
            && self.built.sim.probes().recorded_samples() > self.last_readback_step
        {
            self.maybe_start_readback(true);
            return true;
        }
        updated
    }

    fn take_grid_rebind(&mut self) -> bool {
        std::mem::take(&mut self.grid_rebind_needed)
    }

    fn has_side_panel(&self) -> bool {
        true
    }

    fn side_panel_title(&self) -> &str {
        "Validation Suite"
    }

    fn has_bottom_panel(&self) -> bool {
        true
    }

    fn bottom_panel_title(&self) -> &str {
        "Plots & Metrics"
    }

    fn render_menu_items(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        ui.menu_button("Scenarios", |ui| {
            let mut last_category = "";
            for id in ScenarioId::ALL {
                let cat = id.category();
                if cat != last_category {
                    if !last_category.is_empty() {
                        ui.separator();
                    }
                    ui.small(cat);
                    last_category = cat;
                }
                if ui.selectable_label(self.selected_id == id, id.label()).clicked() {
                    let _ = self.select_scenario(id);
                    *show_side_panel = true;
                    ui.close();
                }
            }
            ui.separator();
            ui.checkbox(show_side_panel, "Show Validation Panel");
        });
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        let mut grid_changed = false;

        ui.heading("Validation Scenarios");

        let mut picked = self.selected_id;
        egui::ComboBox::from_id_salt("scenario_driver:selector")
            .width(ui.available_width().max(180.0))
            .selected_text(self.selected_id.label())
            .show_ui(ui, |ui| {
                let mut last_category = "";
                for id in ScenarioId::ALL {
                    let cat = id.category();
                    if cat != last_category {
                        if !last_category.is_empty() {
                            ui.separator();
                        }
                        ui.weak(cat);
                        last_category = cat;
                    }
                    ui.selectable_value(&mut picked, id, id.label());
                }
            });
        if picked != self.selected_id && self.select_scenario(picked).is_ok() {
            grid_changed = true;
        }

        ui.small(self.built.scenario.description());
        ui.add_space(4.0);

        let cur = self.built.sim.current_step();
        let target = self.built.scenario.recommended_steps().max(1);
        let frac = (cur as f32 / target as f32).clamp(0.0, 1.0);
        ui.add(
            egui::ProgressBar::new(frac)
                .text(format!("Step {cur} / {target} (target)"))
                .animate(self.is_running),
        );

        ui.horizontal(|ui| {
            if ui.button("Run to Target").clicked() {
                if cur >= target {
                    self.reset();
                }
                self.auto_stop_at_target = true;
                self.is_running = true;
                self.last_error = None;
            }
            ui.checkbox(&mut self.auto_stop_at_target, "Auto-stop");
        });

        ui.separator();

        egui::ScrollArea::vertical()
            .id_salt("scenario_driver:side_scroll")
            .show(ui, |ui| {
                // 1. Live validation metrics & errors
                egui::CollapsingHeader::new("Validation Metrics & Errors")
                    .id_salt("scenario_driver:metrics")
                    .default_open(true)
                    .show(ui, |ui| {
                        render_overall_badge(ui, &self.last_report);
                        if !self.last_report.summary.is_empty() {
                            ui.small(&self.last_report.summary);
                        }
                        ui.add_space(4.0);
                        render_metrics_table(ui, &self.last_report);
                    });

                ui.add_space(4.0);

                // 2. Setup information
                egui::CollapsingHeader::new("Setup Information")
                    .id_salt("scenario_driver:info")
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::Grid::new("scenario_driver:info_grid")
                            .num_columns(2)
                            .striped(true)
                            .spacing([8.0, 3.0])
                            .show(ui, |ui| {
                                for row in &self.last_report.info {
                                    ui.strong(&row.label);
                                    ui.label(&row.value);
                                    ui.end_row();
                                }
                            });
                    });

                ui.add_space(4.0);

                // 3. Editable scenario parameters
                egui::CollapsingHeader::new("Setup Parameters")
                    .id_salt("scenario_driver:params")
                    .default_open(false)
                    .show(ui, |ui| {
                        render_config_editor(ui, &mut self.draft_config);

                        let dirty = self.draft_config != self.active_config;
                        if dirty {
                            ui.colored_label(
                                egui::Color32::from_rgb(220, 155, 20),
                                "Unapplied parameter changes.",
                            );
                        }
                        ui.horizontal(|ui| {
                            if ui.button("Bake & Apply").clicked() {
                                let cfg = self.draft_config.clone();
                                if self.load_config(cfg).is_ok() {
                                    grid_changed = true;
                                }
                            }
                            if ui.button("Reset Defaults").clicked() {
                                self.draft_config = self.selected_id.default_config();
                            }
                        });
                    });
            });

        grid_changed
    }

    fn render_bottom_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Live RF & Probe Plots");
            ui.separator();
            for (idx, plot) in self.last_report.plots.iter().enumerate() {
                ui.selectable_value(&mut self.selected_plot_idx, idx, &plot.title);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                render_overall_badge(ui, &self.last_report);
                ui.weak(format!(
                    "{} samples",
                    self.built.sim.probes().recorded_samples()
                ));
            });
        });
        ui.separator();

        if let Some(plot_data) = self.last_report.plots.get(self.selected_plot_idx) {
            let plot_id = format!(
                "scenario_plot:{:?}:{}",
                self.selected_id, self.selected_plot_idx
            );
            Plot::new(plot_id)
                .legend(Legend::default())
                .x_axis_label(&plot_data.x_label)
                .y_axis_label(&plot_data.y_label)
                .show(ui, |plot_ui| {
                    for series in &plot_data.series {
                        let mut line =
                            Line::new(&series.name, PlotPoints::from(series.points.clone()));
                        if series.dashed {
                            line = line.style(LineStyle::dashed_dense());
                        }
                        plot_ui.line(line);
                    }
                });
        } else {
            ui.centered_and_justified(|ui| {
                ui.weak("No plots available yet — press Start or Run to Target to record probe data.");
            });
        }
    }
}

fn render_overall_badge(ui: &mut egui::Ui, report: &ScenarioReport) {
    if report.metrics.is_empty() {
        ui.weak("NO METRICS");
        return;
    }
    let any_fail = report
        .metrics
        .iter()
        .any(|m| m.status == MetricStatus::Fail);
    let any_pending = report
        .metrics
        .iter()
        .any(|m| m.status == MetricStatus::Pending);
    if any_fail {
        ui.colored_label(egui::Color32::from_rgb(230, 75, 75), "● FAIL");
    } else if any_pending {
        ui.colored_label(egui::Color32::from_rgb(215, 165, 45), "● RUNNING / PENDING");
    } else {
        ui.colored_label(egui::Color32::from_rgb(65, 200, 95), "● PASS");
    }
}

fn render_metrics_table(ui: &mut egui::Ui, report: &ScenarioReport) {
    if report.metrics.is_empty() {
        ui.weak("Press Start to record probes and evaluate metrics.");
        return;
    }
    egui::Grid::new("scenario_driver:metrics_grid")
        .num_columns(3)
        .striped(true)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.strong("Metric");
            ui.strong("Measured / Expected");
            ui.strong("Status");
            ui.end_row();

            for m in &report.metrics {
                ui.label(&m.name);
                ui.vertical(|ui| {
                    ui.label(format!("{} (exp: {})", m.measured, m.expected));
                    ui.small(&m.error);
                });
                let (text, color) = match m.status {
                    MetricStatus::Pass => ("PASS", egui::Color32::from_rgb(65, 200, 95)),
                    MetricStatus::Fail => ("FAIL", egui::Color32::from_rgb(230, 75, 75)),
                    MetricStatus::Pending => ("WAIT", egui::Color32::GRAY),
                };
                ui.colored_label(color, text);
                ui.end_row();
            }
        });
}

fn render_config_editor(ui: &mut egui::Ui, config: &mut ScenarioConfig) {
    match config {
        ScenarioConfig::Dipole(c) => render_dipole_editor(ui, c),
        ScenarioConfig::SingleEnded(c) => render_single_ended_editor(ui, c),
        ScenarioConfig::Differential(c) => render_differential_editor(ui, c),
        ScenarioConfig::MicrostripZ0(c) => render_microstrip_spec_editor(ui, c),
        ScenarioConfig::SteppedImpedance(c) => render_stepped_spec_editor(ui, c),
        ScenarioConfig::LumpedLoad(c) => render_lumped_load_editor(ui, c),
        ScenarioConfig::LumpedRc(c) => render_lumped_rc_editor(ui, c),
        ScenarioConfig::LumpedLc(c) => render_lumped_lc_editor(ui, c),
    }
}

fn render_dipole_editor(ui: &mut egui::Ui, cfg: &mut DipoleConfig) {
    render_grid_size_spacing(ui, "dipole", &mut cfg.size, &mut cfg.cell_spacing, false);
    egui::Grid::new("cfg:dipole").num_columns(2).show(ui, |ui| {
        ui.label("Direction");
        egui::ComboBox::from_id_salt("cfg:dipole:dir")
            .selected_text(format!("{:?}", cfg.source_direction))
            .show_ui(ui, |ui| {
                for axis in Axis3D::ALL {
                    ui.selectable_value(&mut cfg.source_direction, axis, format!("{axis:?}"));
                }
            });
        ui.end_row();

        ui.label("Length (cells)");
        ui.add(egui::DragValue::new(&mut cfg.source_length).range(1..=128));
        ui.end_row();

        ui.label("Amplitude (A)");
        ui.add(egui::DragValue::new(&mut cfg.source_amplitude).speed(0.05));
        ui.end_row();
    });
    render_pml_editor(ui, "dipole", &mut cfg.pml);
}

fn render_single_ended_editor(ui: &mut egui::Ui, cfg: &mut SingleEndedPairConfig) {
    render_grid_size_spacing(ui, "se", &mut cfg.size, &mut cfg.cell_spacing, true);
    egui::Grid::new("cfg:se").num_columns(2).show(ui, |ui| {
        ui.label("Trace width");
        ui.add(egui::DragValue::new(&mut cfg.trace_width).range(1..=64));
        ui.end_row();

        ui.label("Substrate height");
        ui.add(egui::DragValue::new(&mut cfg.substrate_thickness).range(1..=32));
        ui.end_row();

        ui.label("Metal thickness");
        ui.add(egui::DragValue::new(&mut cfg.metal_thickness).range(1..=8));
        ui.end_row();

        ui.label("Substrate eps_r");
        ui.add(
            egui::DragValue::new(&mut cfg.substrate_epsilon_r)
                .speed(0.1)
                .range(1.0..=50.0),
        );
        ui.end_row();
    });
    render_pml_editor(ui, "se", &mut cfg.pml);
}

fn render_differential_editor(ui: &mut egui::Ui, cfg: &mut DifferentialPairConfig) {
    render_grid_size_spacing(ui, "diff", &mut cfg.size, &mut cfg.cell_spacing, true);
    egui::Grid::new("cfg:diff").num_columns(2).show(ui, |ui| {
        ui.label("Trace width");
        ui.add(egui::DragValue::new(&mut cfg.trace_width).range(1..=64));
        ui.end_row();

        ui.label("Trace gap");
        ui.add(egui::DragValue::new(&mut cfg.trace_gap).range(1..=64));
        ui.end_row();

        ui.label("Substrate height");
        ui.add(egui::DragValue::new(&mut cfg.substrate_thickness).range(1..=32));
        ui.end_row();

        ui.label("Substrate eps_r");
        ui.add(
            egui::DragValue::new(&mut cfg.substrate_epsilon_r)
                .speed(0.1)
                .range(1.0..=50.0),
        );
        ui.end_row();
    });
    render_pml_editor(ui, "diff", &mut cfg.pml);
}

fn render_microstrip_spec_editor(ui: &mut egui::Ui, spec: &mut MicrostripSpec) {
    egui::Grid::new("cfg:microstrip")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Trace width (cells)");
            ui.add(egui::DragValue::new(&mut spec.trace_width_cells).range(2..=40));
            ui.end_row();

            ui.label("Sub height (cells)");
            ui.add(egui::DragValue::new(&mut spec.substrate_height_cells).range(2..=24));
            ui.end_row();

            ui.label("Cell size (mm)");
            let mut mm = spec.cell_size_m * 1e3;
            if ui
                .add(egui::DragValue::new(&mut mm).speed(0.01).range(0.02..=5.0))
                .changed()
            {
                spec.cell_size_m = mm * 1e-3;
            }
            ui.end_row();

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut spec.epsilon_r)
                    .speed(0.1)
                    .range(1.0..=30.0),
            );
            ui.end_row();

            ui.label("2D PEC sheet (t=0)");
            if ui.checkbox(&mut spec.use_pec_sheets, "").changed() {
                spec.metal_thickness_cells = if spec.use_pec_sheets { 0 } else { 1 };
            }
            ui.end_row();

            ui.label("Port spacing (cells)");
            ui.add(egui::DragValue::new(&mut spec.port_separation_cells).range(8..=80));
            ui.end_row();
        });
}

fn render_stepped_spec_editor(ui: &mut egui::Ui, spec: &mut SteppedMicrostripSpec) {
    egui::Grid::new("cfg:stepped").num_columns(2).show(ui, |ui| {
        ui.label("Feed width (cells)");
        ui.add(egui::DragValue::new(&mut spec.feed_width_cells).range(2..=24));
        ui.end_row();

        ui.label("Section width (cells)");
        ui.add(egui::DragValue::new(&mut spec.section_width_cells).range(2..=40));
        ui.end_row();

        ui.label("Section length (cells)");
        ui.add(egui::DragValue::new(&mut spec.section_length_cells).range(8..=80));
        ui.end_row();

        ui.label("Sub height (cells)");
        ui.add(egui::DragValue::new(&mut spec.substrate_height_cells).range(2..=16));
        ui.end_row();

        ui.label("Substrate eps_r");
        ui.add(
            egui::DragValue::new(&mut spec.epsilon_r)
                .speed(0.1)
                .range(1.0..=30.0),
        );
        ui.end_row();
    });
}

fn render_lumped_load_editor(ui: &mut egui::Ui, spec: &mut LumpedLoadSpec) {
    egui::Grid::new("cfg:lumped_load")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Load type");
            let current_label = spec.load.label();
            egui::ComboBox::from_id_salt("cfg:lumped_load:kind")
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::Resistor(r) if (r - 50.0).abs() < 1.0),
                            "50 Ω Matched",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::Resistor(50.0);
                    }
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::Resistor(r) if (r - 150.0).abs() < 1.0),
                            "150 Ω Mismatched",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::Resistor(150.0);
                    }
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::PecShort),
                            "PEC Short",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::PecShort;
                    }
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::InfiniteCpml),
                            "Infinite CPML Ref",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::InfiniteCpml;
                    }
                });
            ui.end_row();

            if let LoadTerminationKind::Resistor(ref mut r) = spec.load {
                ui.label("Load R (Ω)");
                ui.add(egui::DragValue::new(r).speed(1.0).range(1.0..=5000.0));
                ui.end_row();
            }

            ui.label("Source R (Ω)");
            ui.add(
                egui::DragValue::new(&mut spec.source_ohms)
                    .speed(1.0)
                    .range(1.0..=1000.0),
            );
            ui.end_row();

            ui.label("Trace width (cells)");
            ui.add(egui::DragValue::new(&mut spec.trace_width_cells).range(2..=24));
            ui.end_row();
        });
}

fn render_lumped_rc_editor(ui: &mut egui::Ui, spec: &mut LumpedRcSpec) {
    egui::Grid::new("cfg:rc").num_columns(2).show(ui, |ui| {
        ui.label("Resistance (Ω)");
        ui.add(
            egui::DragValue::new(&mut spec.r_ohms)
                .speed(1.0)
                .range(1.0..=10000.0),
        );
        ui.end_row();

        ui.label("Capacitance (pF)");
        let mut pf = spec.c_farads * 1e12;
        if ui
            .add(egui::DragValue::new(&mut pf).speed(0.1).range(0.05..=1000.0))
            .changed()
        {
            spec.c_farads = pf * 1e-12;
        }
        ui.end_row();

        ui.label("Step Current (A)");
        ui.add(
            egui::DragValue::new(&mut spec.step_current_a)
                .speed(0.1)
                .range(0.01..=100.0),
        );
        ui.end_row();
    });
}

fn render_lumped_lc_editor(ui: &mut egui::Ui, spec: &mut LumpedLcSpec) {
    egui::Grid::new("cfg:lc").num_columns(2).show(ui, |ui| {
        ui.label("Inductance (nH)");
        let mut nh = spec.l_henries * 1e9;
        if ui
            .add(egui::DragValue::new(&mut nh).speed(0.1).range(0.1..=1000.0))
            .changed()
        {
            spec.l_henries = nh * 1e-9;
        }
        ui.end_row();

        ui.label("Capacitance (pF)");
        let mut pf = spec.c_farads * 1e12;
        if ui
            .add(egui::DragValue::new(&mut pf).speed(0.1).range(0.1..=1000.0))
            .changed()
        {
            spec.c_farads = pf * 1e-12;
        }
        ui.end_row();
    });
}

fn render_grid_size_spacing(
    ui: &mut egui::Ui,
    id: &str,
    size: &mut Vector3<usize>,
    spacing: &mut Vector3<f32>,
    edit_in_mm: bool,
) {
    egui::Grid::new(format!("cfg:{id}:grid"))
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Grid (Nx,Ny,Nz)");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut size.x).range(12..=256).prefix("x:"));
                ui.add(egui::DragValue::new(&mut size.y).range(12..=256).prefix("y:"));
                ui.add(egui::DragValue::new(&mut size.z).range(12..=128).prefix("z:"));
            });
            ui.end_row();

            if edit_in_mm {
                ui.label("Spacing (mm)");
                ui.horizontal(|ui| {
                    let mut x = spacing.x * 1e3;
                    let mut y = spacing.y * 1e3;
                    let mut z = spacing.z * 1e3;
                    if ui
                        .add(egui::DragValue::new(&mut x).speed(0.01).range(0.01..=50.0).prefix("x:"))
                        .changed()
                    {
                        spacing.x = x * 1e-3;
                    }
                    if ui
                        .add(egui::DragValue::new(&mut y).speed(0.01).range(0.01..=50.0).prefix("y:"))
                        .changed()
                    {
                        spacing.y = y * 1e-3;
                    }
                    if ui
                        .add(egui::DragValue::new(&mut z).speed(0.01).range(0.01..=50.0).prefix("z:"))
                        .changed()
                    {
                        spacing.z = z * 1e-3;
                    }
                });
            } else {
                ui.label("Spacing (m)");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut spacing.x).speed(0.05).range(1e-3..=50.0).prefix("x:"));
                    ui.add(egui::DragValue::new(&mut spacing.y).speed(0.05).range(1e-3..=50.0).prefix("y:"));
                    ui.add(egui::DragValue::new(&mut spacing.z).speed(0.05).range(1e-3..=50.0).prefix("z:"));
                });
            }
            ui.end_row();
        });
}

fn render_pml_editor(ui: &mut egui::Ui, id: &str, pml: &mut PmlConfig) {
    let mut enabled = pml.is_enabled();
    if ui.checkbox(&mut enabled, "Enable CPML").changed() {
        *pml = if enabled {
            PmlConfig::uniform(8)
        } else {
            PmlConfig::disabled()
        };
    }
    if enabled {
        egui::Grid::new(format!("cfg:{id}:pml"))
            .num_columns(2)
            .show(ui, |ui| {
                let mut px = pml.thickness.x.neg;
                let mut py = pml.thickness.y.neg;
                let mut pz = pml.thickness.z.neg;
                ui.label("CPML cells");
                ui.horizontal(|ui| {
                    if ui.add(egui::DragValue::new(&mut px).range(0..=32).prefix("x:")).changed() {
                        pml.thickness.x = PmlFaceThickness::uniform(px);
                    }
                    if ui.add(egui::DragValue::new(&mut py).range(0..=32).prefix("y:")).changed() {
                        pml.thickness.y = PmlFaceThickness::uniform(py);
                    }
                    if ui.add(egui::DragValue::new(&mut pz).range(0..=32).prefix("z:")).changed() {
                        pml.thickness.z = PmlFaceThickness::uniform(pz);
                    }
                });
                ui.end_row();
            });
    }
}
