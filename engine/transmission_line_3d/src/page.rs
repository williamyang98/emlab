//! Interactive 3D Transmission Line Designer page (`TransmissionLine3dDriver` +
//! `TransmissionLine3dPage`), enabled by the `ui` feature.
//!
//! Supports composable microstrip, embedded microstrip, symmetric/offset stripline, single-ended
//! and differential pairs, and coplanar ground/guard traces with periodic stitching vias.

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
    CoplanarGuard, CoupledExcitationMode, DielectricLayer, GuardStitchingVias, LineAnalytics,
    LineResultKind, SignalTopology, StackupKind, TransmissionLineConfig, TransmissionLineResults,
    TransmissionLineSimulation,
};

/// The transmission-line designer's page-specific view.
pub const TRANSMISSION_LINE_VIEW: ViewId = ViewId("tline_3d:view");
/// Composable stackup & trace controls in the left dock of [`TRANSMISSION_LINE_VIEW`].
pub const CONTROLS_TAB: TabId = TabId("tline_3d:controls");
/// Impedance, permittivity, S-parameters, and waveforms in the centre of [`TRANSMISSION_LINE_VIEW`].
pub const PLOTS_TAB: TabId = TabId("tline_3d:plots");
/// Measured vs. analytical impedance summary in the right dock of [`TRANSMISSION_LINE_VIEW`].
pub const METRICS_TAB: TabId = TabId("tline_3d:metrics");
/// Compact playback and impedance readout pinned in [`ViewId::WORKBENCH`]'s right dock.
pub const LIVE_SUMMARY_TAB: TabId = TabId("tline_3d:live_summary");

struct BuiltLine {
    runner: TransmissionLineSimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
}

fn build_line_sim(ctx: &GpuContext, config: &TransmissionLineConfig) -> Result<BuiltLine, String> {
    let stream = ctx.stream(Some("tline_3d_page"));
    let (runner, scene, discrete, report) =
        TransmissionLineSimulation::from_config(stream, config.clone())?;
    let overlay = SceneOverlay::from_simulation(runner.sim());
    let geometry = Arc::new(SceneGeometry {
        scene,
        discrete,
        report,
    });
    Ok(BuiltLine {
        runner,
        geometry,
        overlay,
    })
}

/// Interactive [`WorkbenchPage`] for designing and simulating 3D PCB transmission lines.
pub struct TransmissionLine3dDriver {
    ctx: GpuContext,
    active_config: TransmissionLineConfig,
    draft_config: TransmissionLineConfig,
    runner: TransmissionLineSimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
    is_running: bool,
    last_error: Option<String>,
    pending_flush_tickets: Vec<ProbeTicket<f32>>,
    needs_final_flush: bool,
    last_readback_samples: usize,
    last_readback_step: usize,
    cached_results: TransmissionLineResults,
    selected_plot_index: usize,
    polar_state: PolarPlotState,
    grid_replaced: bool,
    profile_runs: bool,
    profile_session: Option<gpu_common::profiler::ProfileSession>,
}

impl TransmissionLine3dDriver {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        Self::with_config(device, queue, TransmissionLineConfig::microstrip_50ohm_fr4())
    }

    pub fn with_config(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: TransmissionLineConfig,
    ) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let BuiltLine {
            runner,
            geometry,
            overlay,
        } = build_line_sim(&ctx, &config)?;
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
            selected_plot_index: 0,
            polar_state: PolarPlotState::default(),
            grid_replaced: false,
            profile_runs: true,
            profile_session: None,
        })
    }

    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn active_config(&self) -> &TransmissionLineConfig {
        &self.active_config
    }

    pub fn results(&self) -> &TransmissionLineResults {
        &self.cached_results
    }

    pub fn rebake(&mut self, next_config: TransmissionLineConfig) {
        match build_line_sim(&self.ctx, &next_config) {
            Ok(BuiltLine {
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
        match &res.kind {
            LineResultKind::SingleEnded(se) => {
                let flat = |curve: &[[f64; 2]], val: f64| -> Vec<[f64; 2]> {
                    curve.iter().map(|p| [p[0], val]).collect()
                };
                let mut z_series = vec![PlotSeries::solid("FDTD Z0(f)", se.z0_curve.clone())];
                let mut eps_series = vec![PlotSeries::solid("FDTD ε_eff(f)", se.eps_eff_curve.clone())];
                match res.analytics {
                    Some(LineAnalytics::Microstrip(m)) => {
                        z_series.push(PlotSeries::dashed(
                            "Hammerstad-Jensen",
                            flat(&se.z0_curve, m.z0_ohms),
                        ));
                        eps_series.push(PlotSeries::dashed(
                            "Hammerstad-Jensen",
                            flat(&se.eps_eff_curve, m.eps_eff),
                        ));
                    }
                    Some(LineAnalytics::Stripline(s)) => {
                        z_series.push(PlotSeries::dashed("Cohn Stripline", flat(&se.z0_curve, s.z0_ohms)));
                        eps_series.push(PlotSeries::dashed(
                            "Cohn Stripline",
                            flat(&se.eps_eff_curve, s.eps_eff),
                        ));
                    }
                    _ => {}
                }
                let zip = |t: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
                    t.iter().zip(y).map(|(&x, &v)| [x, v]).collect()
                };
                vec![
                    PlotData {
                        title: "Impedance Z0(f)".to_owned(),
                        x_label: "Frequency (GHz)".to_owned(),
                        y_label: "Z0 (Ω)".to_owned(),
                        series: z_series,
                    },
                    PlotData {
                        title: "Effective Permittivity".to_owned(),
                        x_label: "Frequency (GHz)".to_owned(),
                        y_label: "ε_eff".to_owned(),
                        series: eps_series,
                    },
                    PlotData {
                        title: "S-Parameters".to_owned(),
                        x_label: "Frequency (GHz)".to_owned(),
                        y_label: "dB".to_owned(),
                        series: vec![
                            PlotSeries::solid("|S11|", se.s11_db.clone()),
                            PlotSeries::solid("|S21|", se.s21_db.clone()),
                        ],
                    },
                    PlotData {
                        title: "Port Voltages".to_owned(),
                        x_label: "Time (ns)".to_owned(),
                        y_label: "V".to_owned(),
                        series: vec![
                            PlotSeries::solid("V1(t)", zip(&se.time_ns, &se.v1)),
                            PlotSeries::solid("V2(t)", zip(&se.time_ns, &se.v2)),
                        ],
                    },
                ]
            }
            LineResultKind::Coupled(c) => {
                let flat = |curve: &[[f64; 2]], val: f64| -> Vec<[f64; 2]> {
                    curve.iter().map(|p| [p[0], val]).collect()
                };
                let mut z_series = Vec::new();
                if !c.z_diff_curve.is_empty() {
                    z_series.push(PlotSeries::solid("FDTD Z_diff = 2 Z0o", c.z_diff_curve.clone()));
                }
                if !c.z0e_curve.is_empty() {
                    z_series.push(PlotSeries::solid("FDTD Z0e", c.z0e_curve.clone()));
                }
                if !c.z0o_curve.is_empty() {
                    z_series.push(PlotSeries::solid("FDTD Z0o", c.z0o_curve.clone()));
                }
                if !c.z_comm_curve.is_empty() {
                    z_series.push(PlotSeries::solid("FDTD Z_comm = Z0e/2", c.z_comm_curve.clone()));
                }
                let mut eps_series = Vec::new();
                if !c.eps_eff_e_curve.is_empty() {
                    eps_series.push(PlotSeries::solid("FDTD ε_eff (even)", c.eps_eff_e_curve.clone()));
                }
                if !c.eps_eff_o_curve.is_empty() {
                    eps_series.push(PlotSeries::solid("FDTD ε_eff (odd)", c.eps_eff_o_curve.clone()));
                }
                match res.analytics {
                    Some(LineAnalytics::CoupledMicrostrip(m)) => {
                        if !c.z_diff_curve.is_empty() {
                            z_series.push(PlotSeries::dashed(
                                "K-J Z_diff",
                                flat(&c.z_diff_curve, m.z_diff_ohms),
                            ));
                        }
                        if !c.z_comm_curve.is_empty() {
                            z_series.push(PlotSeries::dashed(
                                "K-J Z_comm",
                                flat(&c.z_comm_curve, m.z_common_ohms),
                            ));
                        }
                    }
                    Some(LineAnalytics::CoupledStripline(s)) => {
                        if !c.z_diff_curve.is_empty() {
                            z_series.push(PlotSeries::dashed(
                                "Cohn Z_diff",
                                flat(&c.z_diff_curve, s.z_diff_ohms),
                            ));
                        }
                        if !c.z_comm_curve.is_empty() {
                            z_series.push(PlotSeries::dashed(
                                "Cohn Z_comm",
                                flat(&c.z_comm_curve, s.z_common_ohms),
                            ));
                        }
                    }
                    _ => {}
                }
                let zip = |t: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
                    t.iter().zip(y).map(|(&x, &v)| [x, v]).collect()
                };
                vec![
                    PlotData {
                        title: "Modal Impedances".to_owned(),
                        x_label: "Frequency (GHz)".to_owned(),
                        y_label: "Ω".to_owned(),
                        series: z_series,
                    },
                    PlotData {
                        title: "Modal ε_eff".to_owned(),
                        x_label: "Frequency (GHz)".to_owned(),
                        y_label: "ε_eff".to_owned(),
                        series: eps_series,
                    },
                    PlotData {
                        title: "Port 1 Voltages (A & B)".to_owned(),
                        x_label: "Time (ns)".to_owned(),
                        y_label: "V".to_owned(),
                        series: vec![
                            PlotSeries::solid("V1_A(t)", zip(&c.time_ns, &c.v1_a)),
                            PlotSeries::solid("V1_B(t)", zip(&c.time_ns, &c.v1_b)),
                        ],
                    },
                ]
            }
        }
    }

    fn build_metrics(&self) -> Vec<MetricCheck> {
        let res = &self.cached_results;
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
        match &res.kind {
            LineResultKind::SingleEnded(se) => {
                let (z_ref, eps_ref) = match res.analytics {
                    Some(LineAnalytics::Microstrip(m)) => (Some(m.z0_ohms), Some(m.eps_eff)),
                    Some(LineAnalytics::Stripline(s)) => (Some(s.z0_ohms), Some(s.eps_eff)),
                    _ => (None, None),
                };
                if let Some(z0) = se.median_z0_ohms {
                    let (expected, error, status) = match z_ref {
                        Some(t) => {
                            let rel = z0 / t - 1.0;
                            (
                                format!("{t:.2} Ω (±8%)"),
                                format!("{:+.2}%", 100.0 * rel),
                                if rel.abs() <= 0.08 {
                                    MetricStatus::Pass
                                } else {
                                    MetricStatus::Fail
                                },
                            )
                        }
                        None => ("FDTD".to_owned(), "—".to_owned(), MetricStatus::Pass),
                    };
                    metrics.push(MetricCheck {
                        name: "Characteristic Z0".to_owned(),
                        measured: format!("{z0:.2} Ω"),
                        expected,
                        error,
                        status,
                    });
                }
                if let Some(eps) = se.median_eps_eff {
                    let (expected, error, status) = match eps_ref {
                        Some(t) => {
                            let rel = eps / t - 1.0;
                            (
                                format!("{t:.3} (±8%)"),
                                format!("{:+.2}%", 100.0 * rel),
                                if rel.abs() <= 0.08 {
                                    MetricStatus::Pass
                                } else {
                                    MetricStatus::Fail
                                },
                            )
                        }
                        None => ("FDTD".to_owned(), "—".to_owned(), MetricStatus::Pass),
                    };
                    metrics.push(MetricCheck {
                        name: "Effective ε_eff".to_owned(),
                        measured: format!("{eps:.3}"),
                        expected,
                        error,
                        status,
                    });
                }
                if let Some(s11) = se.max_s11_db {
                    metrics.push(MetricCheck {
                        name: "Max |S11|".to_owned(),
                        measured: format!("{s11:.1} dB"),
                        expected: "< -20 dB".to_owned(),
                        error: "—".to_owned(),
                        status: if s11 < -20.0 {
                            MetricStatus::Pass
                        } else {
                            MetricStatus::Fail
                        },
                    });
                }
                if let Some(s21) = se.min_s21_db {
                    metrics.push(MetricCheck {
                        name: "Min |S21|".to_owned(),
                        measured: format!("{s21:.2} dB"),
                        expected: "> -0.5 dB".to_owned(),
                        error: "—".to_owned(),
                        status: if s21 > -0.5 {
                            MetricStatus::Pass
                        } else {
                            MetricStatus::Fail
                        },
                    });
                }
            }
            LineResultKind::Coupled(c) => {
                let (zd_ref, zc_ref, k_ref) = match res.analytics {
                    Some(LineAnalytics::CoupledMicrostrip(m)) => {
                        (Some(m.z_diff_ohms), Some(m.z_common_ohms), Some(m.coupling_k))
                    }
                    Some(LineAnalytics::CoupledStripline(s)) => {
                        (Some(s.z_diff_ohms), Some(s.z_common_ohms), Some(s.coupling_k))
                    }
                    _ => (None, None, None),
                };
                if let Some(zd) = c.median_z_diff_ohms {
                    let (expected, error, status) = match zd_ref {
                        Some(t) => {
                            let rel = zd / t - 1.0;
                            (
                                format!("{t:.2} Ω (±10%)"),
                                format!("{:+.2}%", 100.0 * rel),
                                if rel.abs() <= 0.10 {
                                    MetricStatus::Pass
                                } else {
                                    MetricStatus::Fail
                                },
                            )
                        }
                        None => ("FDTD".to_owned(), "—".to_owned(), MetricStatus::Pass),
                    };
                    metrics.push(MetricCheck {
                        name: "Differential Z_diff".to_owned(),
                        measured: format!("{zd:.2} Ω"),
                        expected,
                        error,
                        status,
                    });
                }
                if let Some(zc) = c.median_z_comm_ohms {
                    let (expected, error, status) = match zc_ref {
                        Some(t) => {
                            let rel = zc / t - 1.0;
                            (
                                format!("{t:.2} Ω (±10%)"),
                                format!("{:+.2}%", 100.0 * rel),
                                if rel.abs() <= 0.10 {
                                    MetricStatus::Pass
                                } else {
                                    MetricStatus::Fail
                                },
                            )
                        }
                        None => ("FDTD".to_owned(), "—".to_owned(), MetricStatus::Pass),
                    };
                    metrics.push(MetricCheck {
                        name: "Common Z_comm".to_owned(),
                        measured: format!("{zc:.2} Ω"),
                        expected,
                        error,
                        status,
                    });
                }
                if let Some(k) = c.coupling_k {
                    metrics.push(MetricCheck {
                        name: "Coupling k".to_owned(),
                        measured: format!("{k:.3}"),
                        expected: k_ref.map_or("—".to_owned(), |t| format!("{t:.3}")),
                        error: k_ref.map_or("—".to_owned(), |t| format!("{:+.3}", k - t)),
                        status: MetricStatus::Pass,
                    });
                }
                if let Some(skew) = c.modal_velocity_skew {
                    metrics.push(MetricCheck {
                        name: "Modal velocity skew".to_owned(),
                        measured: format!("{:+.2}%", 100.0 * skew),
                        expected: "—".to_owned(),
                        error: "—".to_owned(),
                        status: MetricStatus::Pass,
                    });
                }
            }
        }
        metrics
    }
}

impl SimSource for TransmissionLine3dDriver {
    fn field_data(&self) -> FieldData {
        self.runner.sim().field_data()
    }

    fn status(&self) -> SourceStatus {
        SourceStatus {
            title: self.active_config.label.clone(),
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
        self.runner.handles().trace_z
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

impl WorkbenchPage for TransmissionLine3dDriver {
    fn views(&self) -> Vec<ViewSpec> {
        vec![
            ViewSpec::new(
                TRANSMISSION_LINE_VIEW,
                icons::ICON_LINEAR_SCALE,
                "Transmission Line",
            )
            .hover("Composable microstrip, stripline, differential pair & coplanar guard designer"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![
            TabSpec::new(CONTROLS_TAB, "Line Stackup", Dock::Left).in_view(TRANSMISSION_LINE_VIEW),
            TabSpec::new(METRICS_TAB, "Impedance Summary", Dock::Right)
                .in_view(TRANSMISSION_LINE_VIEW),
            TabSpec::new(PLOTS_TAB, "Measurements", Dock::Center).in_view(TRANSMISSION_LINE_VIEW),
            TabSpec::new(LIVE_SUMMARY_TAB, "Line Run", Dock::Right),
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

impl TransmissionLine3dDriver {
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
        let m = &self.runner.handles().mesh;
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
            .id_salt("tline_3d:controls_scroll")
            .show(ui, |ui| {
                self.playback_ui(ui);
                if ui
                    .checkbox(&mut self.profile_runs, "Profile runs")
                    .changed()
                {
                    self.sync_profile_session();
                }

                ui.separator();
                ui.heading("Presets");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("50 Ω Microstrip").clicked() {
                        self.draft_config = TransmissionLineConfig::microstrip_50ohm_fr4();
                    }
                    if ui.button("100 Ω Diff Microstrip").clicked() {
                        self.draft_config = TransmissionLineConfig::diff_microstrip_100ohm_fr4();
                    }
                    if ui.button("50 Ω Stripline").clicked() {
                        self.draft_config = TransmissionLineConfig::stripline_50ohm_fr4();
                    }
                    if ui.button("100 Ω Diff Stripline").clicked() {
                        self.draft_config = TransmissionLineConfig::diff_stripline_100ohm_fr4();
                    }
                    if ui.button("50 Ω GCPW + Vias").clicked() {
                        self.draft_config = TransmissionLineConfig::gcpw_50ohm_fr4();
                    }
                });

                ui.separator();
                ui.heading("Stackup");
                ui.horizontal(|ui| {
                    let is_ms = matches!(self.draft_config.stackup, StackupKind::Microstrip { .. });
                    if ui.selectable_label(is_ms, "Microstrip").clicked() && !is_ms {
                        self.draft_config.stackup = StackupKind::Microstrip {
                            substrate_height_m: 0.8e-3,
                            epsilon_r: 4.4,
                            coverlay: None,
                        };
                    }
                    if ui.selectable_label(!is_ms, "Stripline").clicked() && is_ms {
                        self.draft_config.stackup = StackupKind::Stripline {
                            height_below_m: 0.8e-3,
                            er_below: 4.4,
                            height_above_m: 0.8e-3,
                            er_above: 4.4,
                        };
                    }
                });

                match &mut self.draft_config.stackup {
                    StackupKind::Microstrip {
                        substrate_height_m,
                        epsilon_r,
                        coverlay,
                    } => {
                        egui::Grid::new("tline_3d:ms_grid")
                            .num_columns(2)
                            .show(ui, |ui| {
                                mm_field(ui, "Substrate h (mm)", substrate_height_m, 0.1..=4.0, 0.02);
                                ui.label("Substrate εr");
                                ui.add(egui::DragValue::new(epsilon_r).speed(0.05).range(1.0..=12.0));
                                ui.end_row();
                            });
                        let mut has_cov = coverlay.is_some();
                        if ui.checkbox(&mut has_cov, "Coverlay / Solder mask").changed() {
                            *coverlay = has_cov.then_some(DielectricLayer {
                                thickness_m: 0.1e-3,
                                epsilon_r: 3.5,
                            });
                        }
                        if let Some(c) = coverlay {
                            egui::Grid::new("tline_3d:cov_grid")
                                .num_columns(2)
                                .show(ui, |ui| {
                                    mm_field(ui, "Coverlay h (mm)", &mut c.thickness_m, 0.02..=2.0, 0.01);
                                    ui.label("Coverlay εr");
                                    ui.add(egui::DragValue::new(&mut c.epsilon_r).speed(0.05).range(1.0..=12.0));
                                    ui.end_row();
                                });
                        }
                    }
                    StackupKind::Stripline {
                        height_below_m,
                        er_below,
                        height_above_m,
                        er_above,
                    } => {
                        egui::Grid::new("tline_3d:sl_grid")
                            .num_columns(2)
                            .show(ui, |ui| {
                                mm_field(ui, "Height below (mm)", height_below_m, 0.1..=4.0, 0.02);
                                ui.label("εr below");
                                ui.add(egui::DragValue::new(er_below).speed(0.05).range(1.0..=12.0));
                                ui.end_row();
                                mm_field(ui, "Height above (mm)", height_above_m, 0.1..=4.0, 0.02);
                                ui.label("εr above");
                                ui.add(egui::DragValue::new(er_above).speed(0.05).range(1.0..=12.0));
                                ui.end_row();
                            });
                    }
                }

                ui.separator();
                ui.heading("Signal Conductors");
                ui.horizontal(|ui| {
                    let is_se = matches!(self.draft_config.topology, SignalTopology::SingleEnded { .. });
                    if ui.selectable_label(is_se, "Single-Ended").clicked() && !is_se {
                        self.draft_config.topology = SignalTopology::SingleEnded { width_m: 1.2e-3 };
                    }
                    if ui.selectable_label(!is_se, "Differential Pair").clicked() && is_se {
                        self.draft_config.topology = SignalTopology::DifferentialPair {
                            width_m: 1.0e-3,
                            gap_m: 0.6e-3,
                            excitation: CoupledExcitationMode::SingleEndedModal,
                        };
                    }
                });

                egui::Grid::new("tline_3d:sig_grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        match &mut self.draft_config.topology {
                            SignalTopology::SingleEnded { width_m } => {
                                mm_field(ui, "Trace width (mm)", width_m, 0.1..=6.0, 0.02);
                            }
                            SignalTopology::DifferentialPair {
                                width_m,
                                gap_m,
                                excitation,
                            } => {
                                mm_field(ui, "Trace width (mm)", width_m, 0.1..=6.0, 0.02);
                                mm_field(ui, "Pair gap (mm)", gap_m, 0.1..=4.0, 0.02);
                                ui.label("Excitation");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(
                                        excitation,
                                        CoupledExcitationMode::SingleEndedModal,
                                        "Modal",
                                    );
                                    ui.selectable_value(
                                        excitation,
                                        CoupledExcitationMode::OddDifferential,
                                        "Odd",
                                    );
                                    ui.selectable_value(
                                        excitation,
                                        CoupledExcitationMode::EvenCommon,
                                        "Even",
                                    );
                                });
                                ui.end_row();
                            }
                        }
                        ui.label("2D PEC sheets");
                        let mut pec = self.draft_config.uses_pec_sheets();
                        if ui.checkbox(&mut pec, "").changed() {
                            self.draft_config.metal_thickness_m = if pec {
                                0.0
                            } else {
                                self.draft_config.resolution_m
                            };
                        }
                        ui.end_row();
                        if !self.draft_config.uses_pec_sheets() {
                            mm_field(
                                ui,
                                "Trace thickness (mm)",
                                &mut self.draft_config.metal_thickness_m,
                                0.02..=1.0,
                                0.01,
                            );
                        }
                        mm_field(
                            ui,
                            "Resolution (mm)",
                            &mut self.draft_config.resolution_m,
                            0.05..=0.5,
                            0.01,
                        );
                    });

                ui.separator();
                let mut has_guard = self.draft_config.coplanar_guard.is_some();
                if ui
                    .checkbox(&mut has_guard, "Coplanar ground / guard traces")
                    .changed()
                {
                    self.draft_config.coplanar_guard = has_guard.then_some(CoplanarGuard {
                        gap_m: 0.45e-3,
                        guard_width_m: None,
                        stitching: Some(GuardStitchingVias {
                            pitch_m: 1.5e-3,
                            via_radius_m: 0.15e-3,
                            inset_from_edge_m: 0.45e-3,
                        }),
                    });
                }
                if let Some(guard) = &mut self.draft_config.coplanar_guard {
                    egui::Grid::new("tline_3d:guard_grid")
                        .num_columns(2)
                        .show(ui, |ui| {
                            mm_field(ui, "Guard gap (mm)", &mut guard.gap_m, 0.1..=3.0, 0.02);
                            ui.label("Flood to edges (GCPW)");
                            let mut flood = guard.guard_width_m.is_none();
                            if ui.checkbox(&mut flood, "").changed() {
                                guard.guard_width_m = (!flood).then_some(1.0e-3);
                            }
                            ui.end_row();
                            if let Some(w) = &mut guard.guard_width_m {
                                mm_field(ui, "Guard width (mm)", w, 0.2..=5.0, 0.05);
                            }
                        });
                    let mut has_vias = guard.stitching.is_some();
                    if ui.checkbox(&mut has_vias, "Ground stitching vias").changed() {
                        guard.stitching = has_vias.then_some(GuardStitchingVias {
                            pitch_m: 1.5e-3,
                            via_radius_m: 0.15e-3,
                            inset_from_edge_m: 0.45e-3,
                        });
                    }
                    if let Some(vias) = &mut guard.stitching {
                        egui::Grid::new("tline_3d:via_grid")
                            .num_columns(2)
                            .show(ui, |ui| {
                                mm_field(ui, "Via pitch (mm)", &mut vias.pitch_m, 0.4..=6.0, 0.05);
                                mm_field(ui, "Via radius (mm)", &mut vias.via_radius_m, 0.05..=0.5, 0.01);
                                mm_field(
                                    ui,
                                    "Edge inset (mm)",
                                    &mut vias.inset_from_edge_m,
                                    0.1..=2.0,
                                    0.02,
                                );
                            });
                    }
                }

                // Live analytical preview
                ui.separator();
                let validation = self.draft_config.validate();
                match &validation {
                    Ok(()) => match self.draft_config.analytics() {
                        Some(Ok(LineAnalytics::Microstrip(m))) => {
                            ui.small(format!(
                                "Hammerstad-Jensen: Z0 = {:.2} Ω, ε_eff = {:.3}",
                                m.z0_ohms, m.eps_eff
                            ));
                        }
                        Some(Ok(LineAnalytics::CoupledMicrostrip(m))) => {
                            ui.small(format!(
                                "Kirschning-Jansen: Z_diff = {:.2} Ω, Z_comm = {:.2} Ω, k = {:.3}",
                                m.z_diff_ohms, m.z_common_ohms, m.coupling_k
                            ));
                        }
                        Some(Ok(LineAnalytics::Stripline(s))) => {
                            ui.small(format!(
                                "Cohn Stripline: Z0 = {:.2} Ω, ε_eff = {:.3}",
                                s.z0_ohms, s.eps_eff
                            ));
                        }
                        Some(Ok(LineAnalytics::CoupledStripline(s))) => {
                            ui.small(format!(
                                "Cohn Coupled Stripline: Z_diff = {:.2} Ω, Z_comm = {:.2} Ω, k = {:.3}",
                                s.z_diff_ohms, s.z_common_ohms, s.coupling_k
                            ));
                        }
                        _ => {
                            ui.small("Analytical model: N/A (full-wave 3D FDTD reference)");
                        }
                    },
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
            .id_salt("tline_3d:metrics_scroll")
            .show(ui, |ui| {
                ui::card(ui, None, |ui| {
                    egui::Sides::new().shrink_left().show(
                        ui,
                        |ui| {
                            ui::section_header(ui, "Extracted Line Parameters");
                        },
                        |ui| {
                            ui::overall_badge(ui, metrics.iter().map(|m| m.status));
                        },
                    );
                    ui.add_space(4.0);
                    ui::metrics_table(
                        ui,
                        "tline_3d_metrics",
                        "Metric",
                        metrics.iter().map(MetricRow::from),
                    );
                });
            });
    }

    fn plots_ui(&mut self, ui: &mut egui::Ui) {
        let plots = self.build_plots();
        let items: Vec<PlotItem<'_>> = plots.iter().map(PlotItem::Cartesian).collect();
        ui::plot_tabs(
            ui,
            "tline_3d_plots",
            &items,
            &mut self.selected_plot_index,
            &mut self.polar_state,
            "Run the simulation to populate measurements.",
        );
    }

    fn live_summary_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("tline_3d:live_summary_scroll")
            .show(ui, |ui| {
                self.playback_ui(ui);
                ui.separator();
                let metrics = self.build_metrics();
                ui::metrics_table(
                    ui,
                    "tline_3d_live_metrics",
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

/// Host-agnostic 3D Transmission Line Designer page wrapping
/// [`VisualiserUi<TransmissionLine3dDriver>`].
pub struct TransmissionLine3dPage {
    ui_app: VisualiserUi<TransmissionLine3dDriver>,
}

impl TransmissionLine3dPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Result<Self, String> {
        let driver =
            TransmissionLine3dDriver::new(render_state.device.clone(), render_state.queue.clone())?;
        let gpu = driver.gpu_context().clone();
        let mut ui_app = VisualiserUi::with_driver(render_state.device.clone(), driver);
        ui_app.set_inspector_gpu(gpu);
        ui_app.on_egui_init(
            &mut render_state.renderer.write(),
            render_state.target_format,
        );
        Ok(Self { ui_app })
    }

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
    async fn driver_serves_scene_geometry_and_rebakes_to_stripline() {
        let ctx = get_test_context().await;
        let mut driver =
            TransmissionLine3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        let first = driver
            .scene_geometry()
            .expect("driver serves declared scene");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));

        driver.rebake(TransmissionLineConfig::stripline_50ohm_fr4());
        assert_eq!(driver.last_error, None);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }
}
