//! Interactive 3D Via Designer page (`Via3dDriver` + `Via3dPage`), enabled by the `ui` feature.
//!
//! Layout mirrors `page_phased_array_2d`:
//! - `VIA_DESIGN_VIEW`: stackup/via editor (left), tabbed TDR / S-parameter / `Z0(f)` / port
//!   voltage plots (centre), and impedance & mesh summary metrics (right).
//! - Built-in `ViewId::WORKBENCH`: 3D E-field propagation, CSG/mesh Geometry Inspector, Setup
//!   overlay, plus a compact live summary tab.

use std::sync::Arc;

use ec_fdtd_3d::{grid::FieldData, probes::ProbeTicket};
use gpu_common::{GpuContext, GpuError, PollMode};
use visualiser_ui::{
    app::VisualiserUi,
    driver::{SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    plot_panel::PolarPlotState,
    report::{MetricCheck, MetricStatus, PlotData, PlotSeries},
    ui::{self, Actions, Dock, MetricRow, PlotItem, TabId, TabSpec, ViewId, ViewSpec, icons},
};

use crate::{
    StitchingCage, TraceWidth, ViaConfig, ViaResults, ViaSimulation,
};

/// The via designer's page-specific view: stackup controls, plots, and impedance summary.
pub const VIA_DESIGN_VIEW: ViewId = ViewId("via_3d:view");
/// Stackup & via geometry controls in the left dock of [`VIA_DESIGN_VIEW`].
pub const CONTROLS_TAB: TabId = TabId("via_3d:controls");
/// Port voltages, TDR, `Z0(f)` and S-parameters in the centre of [`VIA_DESIGN_VIEW`].
pub const PLOTS_TAB: TabId = TabId("via_3d:plots");
/// Measured vs. analytical impedance metrics in the right dock of [`VIA_DESIGN_VIEW`].
pub const METRICS_TAB: TabId = TabId("via_3d:metrics");
/// Compact playback and impedance readout pinned in [`ViewId::WORKBENCH`]'s right dock.
pub const LIVE_SUMMARY_TAB: TabId = TabId("via_3d:live_summary");

/// Ring-down threshold matching the coaxial-via scenario check (2% of peak).
const RING_DOWN_PCT: f64 = 2.0;

struct BuiltVia {
    runner: ViaSimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
}

fn build_via_sim(ctx: &GpuContext, config: &ViaConfig) -> Result<BuiltVia, String> {
    let stream = ctx.stream(Some("via_3d_page"));
    let (runner, scene, discrete, report) = ViaSimulation::from_config(stream, config.clone())?;
    let overlay = SceneOverlay::from_simulation(runner.sim());
    let geometry = Arc::new(SceneGeometry {
        scene,
        discrete,
        report,
    });
    Ok(BuiltVia {
        runner,
        geometry,
        overlay,
    })
}

/// Interactive [`WorkbenchPage`] for designing and simulating 3D PCB vias.
pub struct Via3dDriver {
    ctx: GpuContext,
    active_config: ViaConfig,
    draft_config: ViaConfig,
    runner: ViaSimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
    is_running: bool,
    last_error: Option<String>,
    pending_flush_tickets: Vec<ProbeTicket<f32>>,
    needs_final_flush: bool,
    last_readback_samples: usize,
    last_readback_step: usize,
    cached_results: ViaResults,
    tdr_x_distance: bool,
    selected_plot_index: usize,
    polar_state: PolarPlotState,
    grid_replaced: bool,
    profile_runs: bool,
    profile_session: Option<gpu_common::profiler::ProfileSession>,
}

impl Via3dDriver {
    /// Creates a new driver initialized with the 0.1 mm 4-layer coaxial via preset (fast
    /// interactive run; finer resolutions are one click away in the controls panel).
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        Self::with_config(device, queue, ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]))
    }

    pub fn with_config(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: ViaConfig,
    ) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let BuiltVia {
            runner,
            geometry,
            overlay,
        } = build_via_sim(&ctx, &config)?;
        let cached_results = runner.results();
        Ok(Self {
            ctx,
            active_config: config.clone(),
            draft_config: config,
            runner,
            geometry,
            overlay,
            is_running: true,
            last_error: None,
            pending_flush_tickets: Vec::new(),
            needs_final_flush: false,
            last_readback_samples: 0,
            last_readback_step: 0,
            cached_results,
            tdr_x_distance: false,
            selected_plot_index: 1, // Start on Reflectometer (TDR)
            polar_state: PolarPlotState::default(),
            grid_replaced: false,
            profile_runs: true,
            profile_session: None,
        })
    }

    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn active_config(&self) -> &ViaConfig {
        &self.active_config
    }

    pub fn results(&self) -> &ViaResults {
        &self.cached_results
    }

    /// Applies `next_config`, rebuilding and rebaking the FDTD grid.
    pub fn rebake(&mut self, next_config: ViaConfig) {
        match build_via_sim(&self.ctx, &next_config) {
            Ok(BuiltVia {
                runner,
                geometry,
                overlay,
            }) => {
                self.cached_results = runner.results();
                self.active_config = next_config.clone();
                self.draft_config = next_config;
                self.runner = runner;
                self.geometry = geometry;
                self.overlay = overlay;
                self.pending_flush_tickets.clear();
                self.needs_final_flush = false;
                self.last_readback_samples = 0;
                self.last_readback_step = 0;
                self.last_error = None;
                self.is_running = true;
                self.grid_replaced = true;
            }
            Err(err) => {
                self.last_error = Some(err);
            }
        }
    }

    fn recorded_samples(&self) -> usize {
        self.runner
            .probes()
            .into_iter()
            .map(|p| p.history().len())
            .max()
            .unwrap_or(0)
    }

    fn has_in_flight_batches(&self) -> bool {
        self.runner
            .probes()
            .into_iter()
            .any(|p| p.in_flight_batches() > 0)
    }

    fn sync_profile_session(&mut self) {
        let active = self.profile_runs
            && (self.is_running
                || self.needs_final_flush
                || !self.pending_flush_tickets.is_empty());
        if !active {
            self.profile_session = None;
        } else if self.profile_session.is_none() {
            let name = self.status().title;
            self.profile_session = Some(gpu_common::profiler::session(name));
        }
    }

    fn flush_probes_nonblocking(&mut self) -> bool {
        match self.runner.flush_probes_nonblocking() {
            Ok(tickets) => {
                for t in tickets {
                    if !t.is_empty() {
                        self.pending_flush_tickets.push(t);
                    }
                }
                self.needs_final_flush = false;
                true
            }
            Err(GpuError::RingFull(_)) => {
                self.runner.sim_mut().flush();
                self.needs_final_flush = true;
                false
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
                self.needs_final_flush = false;
                false
            }
        }
    }

    fn poll_readback(&mut self) -> bool {
        self.ctx.poll_once();

        let mut remaining = Vec::new();
        for mut ticket in self.pending_flush_tickets.drain(..) {
            if let Ok(None) = ticket.try_take() {
                remaining.push(ticket);
            }
        }
        self.pending_flush_tickets = remaining;

        if self.needs_final_flush {
            let _ = self.flush_probes_nonblocking();
        }

        let samples = self.recorded_samples();
        let all_drained = !self.needs_final_flush
            && self.pending_flush_tickets.is_empty()
            && !self.has_in_flight_batches();
        let cur_step = self.runner.sim().current_step();
        let mut updated = false;

        if samples > self.last_readback_samples
            || (all_drained && cur_step > self.last_readback_step)
        {
            self.cached_results = self.runner.results();
            self.last_readback_samples = samples;
            self.last_readback_step = cur_step;
            updated = true;
        }

        updated || !all_drained
    }

    fn build_plots(&self) -> Vec<PlotData> {
        let res = &self.cached_results;
        let mut plots = vec![PlotData {
            title: "Port voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", res.port_voltages.v1_trace()),
                PlotSeries::solid("V2(t)", res.port_voltages.v2_trace()),
            ],
        }];

        // Reflectometer (TDR) from port 1
        let tdr_plot = if let Some(tdr) = &res.tdr {
            let (x_label, main_series, ideal_series, markers) = if self.tdr_x_distance {
                let markers: Vec<(&'static str, f64)> = tdr
                    .transitions
                    .iter()
                    .map(|m| (m.name, m.distance_m * 1e3))
                    .collect();
                (
                    "Distance along path (mm)".to_owned(),
                    tdr.by_distance_mm.clone(),
                    Vec::new(),
                    markers,
                )
            } else {
                let markers: Vec<(&'static str, f64)> = tdr
                    .transitions
                    .iter()
                    .map(|m| (m.name, m.round_trip_s * 1e12))
                    .collect();
                (
                    "Round-trip time (ps)".to_owned(),
                    tdr.by_time_ps.clone(),
                    tdr.ideal_profile.clone(),
                    markers,
                )
            };
            let (z_lo, z_hi) = main_series.iter().fold((40.0f64, 60.0f64), |(lo, hi), p| {
                (lo.min(p[1]), hi.max(p[1]))
            });
            let (z_lo, z_hi) = (z_lo - 2.0, z_hi + 2.0);
            let mut series = vec![PlotSeries::solid("FDTD Z", main_series)];
            if !ideal_series.is_empty() {
                series.push(PlotSeries::dashed("Ideal sections", ideal_series));
            }
            for (name, x) in markers {
                series.push(PlotSeries::dashed(name, vec![[x, z_lo], [x, z_hi]]));
            }
            PlotData {
                title: "Reflectometer (TDR)".to_owned(),
                x_label,
                y_label: "Z (Ω)".to_owned(),
                series,
            }
        } else {
            PlotData {
                title: "Reflectometer (TDR)".to_owned(),
                x_label: "Round-trip time (ps)".to_owned(),
                y_label: "Z (Ω)".to_owned(),
                series: Vec::new(),
            }
        };
        plots.push(tdr_plot);

        // Two-plane core impedance Z0(f), when present
        if let Some(via_z) = &res.via_impedance {
            let flat = |z: f64| {
                via_z
                    .curve_ghz_ohms
                    .iter()
                    .map(|p| [p[0], z])
                    .collect::<Vec<_>>()
            };
            let mut series = vec![PlotSeries::solid(
                "FDTD (two-plane)",
                via_z.curve_ghz_ohms.clone(),
            )];
            if let Some(z2d) = via_z.theory_2d_ohms {
                series.push(PlotSeries::dashed("2D solve", flat(z2d)));
            }
            if let Some(zcf) = via_z.theory_closed_form_ohms {
                series.push(PlotSeries::dashed("Closed form", flat(zcf)));
            }
            plots.push(PlotData {
                title: "Via impedance Z0(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series,
            });
        }

        // S-parameters
        let sp_plot = if let Some(sp) = &res.sparams {
            let cutoff_ghz = res.core_cutoff_hz * 1e-9;
            PlotData {
                title: "S-parameters".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "dB".to_owned(),
                series: vec![
                    PlotSeries::solid("|S11|", sp.s11_db()),
                    PlotSeries::solid("|S21|", sp.s21_db()),
                    PlotSeries::dashed(
                        "Core parallel-plate cutoff",
                        vec![[cutoff_ghz, -40.0], [cutoff_ghz, 0.0]],
                    ),
                ],
            }
        } else {
            PlotData {
                title: "S-parameters".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "dB".to_owned(),
                series: Vec::new(),
            }
        };
        plots.push(sp_plot);

        plots
    }

    fn build_metrics(&self) -> Vec<MetricCheck> {
        let res = &self.cached_results;
        let cfg = &self.active_config;
        let mut metrics = Vec::new();

        if !res.complete {
            metrics.push(MetricCheck {
                name: "Pulse progress".to_owned(),
                measured: format!("{} / {} steps", res.steps_completed, res.total_steps),
                expected: "Complete".to_owned(),
                error: "—".to_owned(),
                status: MetricStatus::Pending,
            });
            return metrics;
        }

        if let Some(via_z) = &res.via_impedance {
            if let (Some(z0), Some(theory)) = (via_z.median_z0_ohms, via_z.theory_2d_ohms) {
                let err = z0 / theory - 1.0;
                let tol = cfg.coax_z0_tolerance();
                metrics.push(MetricCheck {
                    name: "Via Z0 (two-plane)".to_owned(),
                    measured: format!("{z0:.2} Ω"),
                    expected: format!("{theory:.2} Ω (±{:.0}%)", 100.0 * tol),
                    error: format!("{:+.2}%", 100.0 * err),
                    status: if err.abs() <= tol {
                        MetricStatus::Pass
                    } else {
                        MetricStatus::Fail
                    },
                });
            }
        }

        if let Some(tdr) = &res.tdr {
            let ms_target = res.microstrip_z0_ohms.unwrap_or(cfg.port_ohms);
            let ms_tol = cfg.microstrip_tolerance();
            for (label, val) in [
                ("Top microstrip TDR", tdr.top_microstrip_ohms),
                ("Bottom microstrip TDR", tdr.bottom_microstrip_ohms),
            ] {
                if let Some(v) = val {
                    let err = v - ms_target;
                    metrics.push(MetricCheck {
                        name: label.to_owned(),
                        measured: format!("{v:.2} Ω"),
                        expected: format!("{ms_target:.2} Ω (±{:.0}%)", 100.0 * ms_tol),
                        error: format!("{err:+.2} Ω"),
                        status: if err.abs() <= ms_tol * ms_target {
                            MetricStatus::Pass
                        } else {
                            MetricStatus::Fail
                        },
                    });
                }
            }
            if let Some(coax_tdr) = tdr.coax_section_ohms {
                let target_str = res
                    .via_impedance
                    .as_ref()
                    .and_then(|z| z.median_z0_ohms)
                    .map(|z| format!("{z:.2} Ω"))
                    .unwrap_or_else(|| "—".to_owned());
                metrics.push(MetricCheck {
                    name: "Core TDR level".to_owned(),
                    measured: format!("{coax_tdr:.2} Ω"),
                    expected: target_str,
                    error: "—".to_owned(),
                    status: MetricStatus::Pass,
                });
            }
            if let (Some(lo), Some(hi)) = (tdr.z_min_ohms, tdr.z_max_ohms) {
                metrics.push(MetricCheck {
                    name: "TDR range (port 1 → 2)".to_owned(),
                    measured: format!("{lo:.1} – {hi:.1} Ω"),
                    expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                    error: format!("Δ {:.1} Ω", hi - lo),
                    status: MetricStatus::Pass,
                });
            }
        }

        if let Some(sp) = &res.sparams {
            let band_ghz = (0.85 * res.core_cutoff_hz * 1e-9).min(cfg.f_max_hz * 1e-9);
            if let Some(s11) = sp.worst_s11_db_below(band_ghz) {
                metrics.push(MetricCheck {
                    name: format!("Worst |S11| (≤ {band_ghz:.1} GHz)"),
                    measured: format!("{s11:.1} dB"),
                    expected: "< -10 dB".to_owned(),
                    error: "—".to_owned(),
                    status: if s11 < -10.0 {
                        MetricStatus::Pass
                    } else {
                        MetricStatus::Fail
                    },
                });
            }
            if let Some(s21) = sp.worst_s21_db_below(band_ghz) {
                metrics.push(MetricCheck {
                    name: format!("Min |S21| (≤ {band_ghz:.1} GHz)"),
                    measured: format!("{s21:.2} dB"),
                    expected: "> -1.0 dB".to_owned(),
                    error: "—".to_owned(),
                    status: if s21 > -1.0 {
                        MetricStatus::Pass
                    } else {
                        MetricStatus::Fail
                    },
                });
            }
        }

        if let Some(tail) = res.tail_pct_of_peak {
            metrics.push(MetricCheck {
                name: "Board rang down".to_owned(),
                measured: format!("{tail:.2}% of peak"),
                expected: format!("< {RING_DOWN_PCT:.1}%"),
                error: "—".to_owned(),
                status: if tail < RING_DOWN_PCT {
                    MetricStatus::Pass
                } else {
                    MetricStatus::Fail
                },
            });
        }

        metrics
    }
}

impl SimSource for Via3dDriver {
    fn field_data(&self) -> FieldData {
        self.runner.sim().field_data()
    }

    fn status(&self) -> SourceStatus {
        let mode = if self.active_config.stitching.is_some() {
            "Coaxial Via"
        } else {
            "Unstitched Via"
        };
        SourceStatus {
            title: format!("3D {mode} ({})", self.active_config.label()),
            current_step: self.runner.sim().current_step(),
            is_running: self.is_running,
            pml_enabled: self.runner.sim().pml().is_enabled(),
            grid_size: self.runner.sim().size(),
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.runner.core_z_mid()
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        Some(self.geometry.clone())
    }

    fn set_running(&mut self, running: bool) {
        if running {
            self.last_error = None;
            if self.runner.sim().current_step() >= self.runner.total_steps() {
                self.reset();
            }
        }
        self.is_running = running;
        if !running {
            self.needs_final_flush = true;
            let _ = self.flush_probes_nonblocking();
        }
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        self.sync_profile_session();

        let target = self.runner.total_steps();
        let cur = self.runner.sim().current_step();
        if self.is_running && cur >= target {
            self.is_running = false;
            self.needs_final_flush = true;
            let _ = self.flush_probes_nonblocking();
            return;
        }
        let actual_steps = if self.is_running {
            steps.min(target - cur)
        } else {
            steps
        };

        let result = if self.is_running || cfg!(target_arch = "wasm32") {
            self.runner.step_nonblocking(actual_steps).map(|n| {
                if n == 0 {
                    let _ = self.poll_readback();
                }
            })
        } else {
            self.runner.step(actual_steps)
        };

        if let Err(err) = result {
            self.is_running = false;
            self.last_error = Some(err);
            return;
        }

        if self.is_running && self.runner.sim().current_step() >= target {
            self.is_running = false;
            self.needs_final_flush = true;
            let _ = self.flush_probes_nonblocking();
        }
    }

    fn reset(&mut self) {
        self.runner.reset();
        self.pending_flush_tickets.clear();
        self.needs_final_flush = false;
        self.last_readback_samples = 0;
        self.last_readback_step = 0;
        self.cached_results = self.runner.results();
        self.last_error = None;
        self.is_running = true;
    }

    fn poll(&mut self) -> SourceEvents {
        let repaint = self.poll_readback();
        self.sync_profile_session();
        SourceEvents {
            repaint,
            grid_replaced: std::mem::take(&mut self.grid_replaced),
        }
    }
}

impl WorkbenchPage for Via3dDriver {
    fn views(&self) -> Vec<ViewSpec> {
        vec![
            ViewSpec::new(VIA_DESIGN_VIEW, icons::ICON_LAYERS, "Via Designer")
                .hover("Via stackup controls, TDR impedance profile, Z0(f), and S-parameters"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![
            TabSpec::new(CONTROLS_TAB, "Via Stackup", Dock::Left).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(METRICS_TAB, "Impedance Summary", Dock::Right).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(PLOTS_TAB, "Measurements", Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(LIVE_SUMMARY_TAB, "Via Run", Dock::Right),
        ]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        match id {
            CONTROLS_TAB => self.controls_ui(ui),
            METRICS_TAB => self.metrics_ui(ui),
            PLOTS_TAB => self.plots_ui(ui),
            LIVE_SUMMARY_TAB => self.live_summary_ui(ui),
            _ => {}
        }
    }
}

impl Via3dDriver {
    fn playback_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Simulation");
        ui.horizontal(|ui| {
            let label = if self.is_running {
                ui::icon_text(icons::ICON_PAUSE, "Pause")
            } else {
                ui::icon_text(icons::ICON_PLAY_ARROW, "Run")
            };
            if ui.button(label).clicked() {
                self.set_running(!self.is_running);
            }
            if ui
                .button(ui::icon_text(icons::ICON_RESTART_ALT, "Reset"))
                .clicked()
            {
                self.reset();
            }
        });
        let cur = self.runner.sim().current_step();
        let total = self.runner.total_steps().max(1);
        let frac = (cur as f32 / total as f32).clamp(0.0, 1.0);
        ui.add(
            egui::ProgressBar::new(frac)
                .text(format!("{cur} / {total} steps ({:.0}%)", 100.0 * frac)),
        );
        let m = self.runner.mesh_summary();
        ui.small(format!(
            "Grid: {}×{}×{} ({} cells)  |  dt = {:.1} fs",
            m.grid_size[0],
            m.grid_size[1],
            m.grid_size[2],
            m.cells,
            m.dt_s * 1e15
        ));
    }

    fn controls_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("via_3d:controls_scroll")
            .show(ui, |ui| {
                self.playback_ui(ui);
                if ui
                    .checkbox(&mut self.profile_runs, "Profile runs")
                    .on_hover_text("Automatically record profiler sessions while simulating")
                    .changed()
                {
                    self.sync_profile_session();
                }

                ui.separator();
                ui.heading("Presets");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("4-Layer Coax (0.1 mm)").clicked() {
                        self.draft_config = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
                    }
                    if ui.button("4-Layer Coax (0.05 mm)").clicked() {
                        self.draft_config = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[2]);
                    }
                    if ui.button("Unstitched Via").clicked() {
                        let mut cfg = ViaConfig::unstitched_4layer_default();
                        cfg.resolution_m = self.draft_config.resolution_m;
                        self.draft_config = cfg;
                    }
                });

                ui.separator();
                ui.heading("Stackup (4-Layer)");
                egui::Grid::new("via_3d:stackup_grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        mm_field(ui, "Prepreg h (mm)", &mut self.draft_config.prepreg_thickness_m, 0.1..=2.0, 0.01);
                        mm_field(ui, "Core h (mm)", &mut self.draft_config.core_thickness_m, 0.4..=6.0, 0.05);

                        ui.label("Prepreg εr");
                        ui.add(
                            egui::DragValue::new(&mut self.draft_config.prepreg_er)
                                .speed(0.05)
                                .range(1.0..=12.0),
                        );
                        ui.end_row();

                        ui.label("Core εr");
                        ui.add(
                            egui::DragValue::new(&mut self.draft_config.core_er)
                                .speed(0.05)
                                .range(1.0..=12.0),
                        );
                        ui.end_row();
                    });

                ui.separator();
                ui.heading("Via Geometry");
                egui::Grid::new("via_3d:via_grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        mm_field(ui, "Barrel radius (mm)", &mut self.draft_config.barrel_radius_m, 0.05..=1.0, 0.01);
                        mm_field(ui, "Pad diameter (mm)", &mut self.draft_config.pad_diameter_m, 0.2..=2.5, 0.02);
                        mm_field(ui, "Antipad radius (mm)", &mut self.draft_config.antipad_radius_m, 0.15..=2.5, 0.02);
                    });

                let mut has_cage = self.draft_config.stitching.is_some();
                if ui.checkbox(&mut has_cage, "Ground stitching via cage").changed() {
                    self.draft_config.stitching = has_cage.then(StitchingCage::default);
                }
                if let Some(cage) = &mut self.draft_config.stitching {
                    egui::Grid::new("via_3d:cage_grid")
                        .num_columns(2)
                        .show(ui, |ui| {
                            ui.label("Stitching vias");
                            ui.add(egui::DragValue::new(&mut cage.count).range(2..=16));
                            ui.end_row();
                            mm_field(ui, "Cage radius (mm)", &mut cage.cage_radius_m, 0.3..=3.0, 0.02);
                            mm_field(ui, "Rod radius (mm)", &mut cage.rod_radius_m, 0.05..=0.5, 0.01);
                        });
                }

                ui.separator();
                ui.heading("Traces & Mesh");
                egui::Grid::new("via_3d:mesh_grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("Port Z0 (Ω)");
                        ui.add(
                            egui::DragValue::new(&mut self.draft_config.port_ohms)
                                .speed(1.0)
                                .range(10.0..=150.0),
                        );
                        ui.end_row();

                        ui.label("Trace width");
                        ui.horizontal(|ui| {
                            let is_auto = matches!(self.draft_config.trace_width, TraceWidth::AutoTargetOhms(_));
                            if ui.selectable_label(is_auto, "Auto Z0").clicked() && !is_auto {
                                self.draft_config.trace_width =
                                    TraceWidth::AutoTargetOhms(self.draft_config.port_ohms);
                            }
                            if ui.selectable_label(!is_auto, "Fixed").clicked() && is_auto {
                                let w = self.draft_config.resolved_trace_width_m().unwrap_or(0.75e-3);
                                self.draft_config.trace_width = TraceWidth::FixedM(w);
                            }
                        });
                        ui.end_row();

                        match &mut self.draft_config.trace_width {
                            TraceWidth::AutoTargetOhms(z) => {
                                ui.label("Target trace Z0 (Ω)");
                                ui.add(egui::DragValue::new(z).speed(0.5).range(15.0..=150.0));
                                ui.end_row();
                            }
                            TraceWidth::FixedM(w) => {
                                mm_field(ui, "Trace width (mm)", w, 0.05..=4.0, 0.02);
                            }
                        }

                        mm_field(ui, "Resolution (mm)", &mut self.draft_config.resolution_m, 0.025..=0.4, 0.005);
                    });

                // Live analytical preview before rebaking
                ui.separator();
                let validation = self.draft_config.validate();
                match &validation {
                    Ok(()) => {
                        if let Ok(ms) = self.draft_config.microstrip_analytics() {
                            let w_mm = self.draft_config.resolved_trace_width_m().unwrap_or(0.0) * 1e3;
                            ui.small(format!(
                                "Microstrip: W = {w_mm:.3} mm → Z0 = {:.2} Ω (εeff {:.2})",
                                ms.z0_ohms, ms.eps_eff
                            ));
                        }
                        if let Some(Ok(z2d)) = self.draft_config.coax_z0_2d() {
                            ui.small(format!(
                                "Coax cage 2D Z0 = {z2d:.2} Ω  |  Core cutoff = {:.1} GHz",
                                self.draft_config.core_cutoff_hz() * 1e-9
                            ));
                        }
                        ui.small(format!(
                            "Mesh density: {:.1} cells across Ø{:.2} mm barrel",
                            self.draft_config.cells_across_barrel(),
                            2e3 * self.draft_config.barrel_radius_m
                        ));
                    }
                    Err(msg) => {
                        ui.colored_label(ui.visuals().error_fg_color, msg);
                    }
                }

                let dirty = self.draft_config != self.active_config;
                if ui
                    .add_enabled(
                        dirty && validation.is_ok(),
                        egui::Button::new("Apply & Simulate"),
                    )
                    .clicked()
                {
                    let next = self.draft_config.clone();
                    self.rebake(next);
                }
            });
    }

    fn metrics_ui(&mut self, ui: &mut egui::Ui) {
        let metrics = self.build_metrics();
        egui::ScrollArea::vertical()
            .id_salt("via_3d:metrics_scroll")
            .show(ui, |ui| {
                ui::card(ui, None, |ui| {
                    egui::Sides::new().shrink_left().show(
                        ui,
                        |ui| {
                            ui::section_header(ui, "Impedance & S-Parameter Summary");
                        },
                        |ui| {
                            ui::overall_badge(ui, metrics.iter().map(|m| m.status));
                        },
                    );
                    ui.add_space(4.0);
                    ui::metrics_table(
                        ui,
                        "via_3d_metrics",
                        "Metric",
                        metrics.iter().map(MetricRow::from),
                    );
                });
                ui::card(ui, Some("Pipeline Notes"), |ui| {
                    ui.small(
                        "TDR integrates the reflected port-1 pulse into a step impedance Z(t) \
                         along the entire line (port 1 → top microstrip → via → bottom microstrip \
                         → port 2). When a stitching cage is enabled, two (V, I) planes inside \
                         the core independently isolate the coaxial section's Z0(f).",
                    );
                });
            });
    }

    fn plots_ui(&mut self, ui: &mut egui::Ui) {
        let plots = self.build_plots();
        let items: Vec<PlotItem<'_>> = plots.iter().map(PlotItem::Cartesian).collect();

        // Offer a time vs. distance X-axis toggle when viewing the TDR tab.
        if self.selected_plot_index == 1 {
            ui.horizontal(|ui| {
                ui.label("TDR X-axis:");
                ui.selectable_value(&mut self.tdr_x_distance, false, "Round-trip time (ps)");
                ui.selectable_value(&mut self.tdr_x_distance, true, "Distance along path (mm)");
            });
        }

        ui::plot_tabs(
            ui,
            "via_3d_plots",
            &items,
            &mut self.selected_plot_index,
            &mut self.polar_state,
            "Run the simulation to populate measurements.",
        );
    }

    fn live_summary_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("via_3d:live_summary_scroll")
            .show(ui, |ui| {
                self.playback_ui(ui);
                ui.separator();
                let metrics = self.build_metrics();
                ui::metrics_table(
                    ui,
                    "via_3d_live_metrics",
                    "Metric",
                    metrics.iter().map(MetricRow::from),
                );
            });
    }
}

fn mm_field(
    ui: &mut egui::Ui,
    label: &str,
    value_m: &mut f64,
    range_mm: std::ops::RangeInclusive<f64>,
    speed_mm: f64,
) {
    ui.label(label);
    let mut mm = *value_m * 1e3;
    if ui
        .add(egui::DragValue::new(&mut mm).speed(speed_mm).range(range_mm))
        .changed()
    {
        *value_m = mm * 1e-3;
    }
    ui.end_row();
}

/// Host-agnostic 3D Via Designer page wrapping [`VisualiserUi<Via3dDriver>`].
pub struct Via3dPage {
    ui_app: VisualiserUi<Via3dDriver>,
}

impl Via3dPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Result<Self, String> {
        let driver = Via3dDriver::new(render_state.device.clone(), render_state.queue.clone())?;
        let gpu = driver.gpu_context().clone();
        let mut ui_app = VisualiserUi::with_driver(render_state.device.clone(), driver);
        ui_app.set_inspector_gpu(gpu);
        ui_app.on_egui_init(
            &mut render_state.renderer.write(),
            render_state.target_format,
        );
        Ok(Self { ui_app })
    }

    /// Offers the host's profiler as a tab beside the workspace.
    pub fn set_profiler(&mut self, profiler: visualiser_ui::profiler_panel::SharedProfiler) {
        self.ui_app.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        self.ui_app.render_ui(ui);
        if let Some(render_state) = render_state {
            self.ui_app
                .sync_renderer(&mut render_state.renderer.write());
        }
    }
}

#[cfg(test)]
mod tests {
    use gpu_common::tests::get_test_context;

    use super::*;

    #[pollster::test]
    async fn driver_serves_scene_geometry_and_rebakes() {
        let ctx = get_test_context().await;
        let mut driver = Via3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        let first = driver
            .scene_geometry()
            .expect("via driver serves its declared scene");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));

        let mut next = driver.active_config().clone();
        next.stitching = None;
        driver.rebake(next);
        assert_eq!(driver.last_error, None);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }
}
