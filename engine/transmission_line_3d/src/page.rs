//! Interactive 3D Transmission Line Designer page (`TransmissionLine3dDriver` +
//! `TransmissionLine3dPage`), enabled by the `ui` feature.
//!
//! Layout inspired by Impedance Lab:
//! - `Calculator` (default): full-width 3-column workspace — **Stackup** (structure/topology +
//!   compact ordered layer list + 2D schematic cross-section diagram), **Parameters** (2-column
//!   symbolic inputs with inline `🔍` goal-seek buttons), and **Impedance** (`Z0 target` + live
//!   key-value readout table + `Calculate`).
//! - `Parameter Search (N)`: convergence graph (FDTD points + analytical baseline + target),
//!   frequency evaluation settings, and saved search-point table (`Inspect` / `Apply`).
//! - `Measurements`: full `Z0(f)`, `ε_eff(f)`, S-parameter, and port voltage plots.
//! - Built-in `Workbench` & `Profiler` views for 3D FDTD / Geometry / Mesh inspection.

use std::sync::Arc;

use ec_fdtd_3d::{grid::FieldData, probes::ProbeTicket};
use egui_extras::{Size, StripBuilder};
use gpu_common::{GpuContext, GpuError, PollMode};
use pcb_stackup::{
    CopperUnit, DielectricPreset, LengthUnit, StackupLayerKind,
    ui::{DiagramGuard, DiagramOverlay, compact_stackup_list_ui, stackup_diagram_ui},
};
use rf_math::C0_SI;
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
    AnalyticalSolveResult, CoplanarGuard, CoupledExcitationMode, FrequencyEval,
    GuardStitchingVias, LineAnalytics, LineResultKind, Monotonicity, ParametricSearchSpec,
    SearchParam, SearchPoint, SearchStatus, SearchTarget, SignalTopology, TransmissionLineConfig,
    TransmissionLineResults, TransmissionLineSimulation, WeightedBinarySearch, build_fdtd_search,
    solve_analytical,
};

/// The transmission-line designer's page-specific view.
pub const TRANSMISSION_LINE_VIEW: ViewId = ViewId("tline_3d:view");
/// Full-width 3-column Stackup + Parameters + Impedance calculator.
pub const CALCULATOR_TAB: TabId = TabId("tline_3d:calculator");
/// Parametric weighted binary search & convergence graph.
pub const SEARCH_TAB: TabId = TabId("tline_3d:search");
/// Impedance, permittivity, S-parameters, and waveforms.
pub const PLOTS_TAB: TabId = TabId("tline_3d:plots");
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

/// UI-editable state for Parametric Search (shared between inline `🔍` buttons and the
/// `Parameter Search` tab).
struct SearchFormState {
    param: SearchParam,
    target: SearchTarget,
    target_value: f64,
    tolerance: f64,
    bound_min: f64,
    bound_max: f64,
    monotonicity: Monotonicity,
    use_single_freq: bool,
    single_freq_ghz: f64,
    band_lo_ghz: f64,
    band_hi_ghz: f64,
    max_iterations: usize,
}

impl SearchFormState {
    fn from_config(config: &TransmissionLineConfig) -> Self {
        let target = if config.is_coupled() {
            SearchTarget::ZDiff
        } else {
            SearchTarget::Z0
        };
        let param = SearchParam::TraceWidth;
        let (bound_min, bound_max) = param.default_bounds(config);
        let monotonicity = param.default_monotonicity(target, config);
        let f_max_ghz = config.f_max_hz * 1e-9;
        Self {
            param,
            target,
            target_value: target.default_target(),
            tolerance: target.default_tolerance(),
            bound_min,
            bound_max,
            monotonicity,
            use_single_freq: false,
            single_freq_ghz: (0.25 * f_max_ghz).max(0.5),
            band_lo_ghz: (0.10 * f_max_ghz).max(0.2),
            band_hi_ghz: (0.55 * f_max_ghz).max(1.0),
            max_iterations: 8,
        }
    }

    fn sync_with_config(&mut self, config: &TransmissionLineConfig) {
        let avail_targets = SearchTarget::available_for(config);
        if !avail_targets.contains(&self.target) {
            self.target = avail_targets[0];
            self.target_value = self.target.default_target();
            self.tolerance = self.target.default_tolerance();
            self.monotonicity = self.param.default_monotonicity(self.target, config);
        }
        let avail_params = SearchParam::available_for(config);
        if !avail_params.contains(&self.param) {
            self.param = avail_params[0];
            let (lo, hi) = self.param.default_bounds(config);
            self.bound_min = lo;
            self.bound_max = hi;
            self.monotonicity = self.param.default_monotonicity(self.target, config);
        }
    }

    fn select_param(&mut self, param: SearchParam, config: &TransmissionLineConfig) {
        self.param = param;
        let (lo, hi) = param.default_bounds(config);
        self.bound_min = lo;
        self.bound_max = hi;
        self.monotonicity = param.default_monotonicity(self.target, config);
    }

    fn freq_eval(&self) -> FrequencyEval {
        if self.use_single_freq {
            FrequencyEval::SingleFrequency {
                freq_ghz: self.single_freq_ghz,
            }
        } else {
            FrequencyEval::BandAverage {
                f_lo_ghz: self.band_lo_ghz,
                f_hi_ghz: self.band_hi_ghz,
            }
        }
    }

    fn to_spec(&self) -> ParametricSearchSpec {
        let min_step = if self.param.is_length() { 5e-6 } else { 1e-3 };
        ParametricSearchSpec {
            param: self.param,
            target: self.target,
            target_value: self.target_value,
            tolerance: self.tolerance,
            bounds: (self.bound_min, self.bound_max),
            monotonicity: self.monotonicity,
            freq_eval: self.freq_eval(),
            max_iterations: self.max_iterations,
            min_param_step: min_step,
        }
    }
}

/// Active non-blocking FDTD parametric search session.
struct ActiveFdtdSearch {
    base_config: TransmissionLineConfig,
    spec: ParametricSearchSpec,
    engine: WeightedBinarySearch,
    current_x: f64,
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

    // Calculator & Stackup UI state
    unit: LengthUnit,
    copper_unit: CopperUnit,
    selected_layer: Option<usize>,
    show_numeric_diagram: bool,
    show_advanced_params: bool,
    auto_sync_solver: bool,

    // Parametric search state
    search_form: SearchFormState,
    active_search: Option<ActiveFdtdSearch>,
    search_points: Vec<SearchPoint>,
    search_status: Option<SearchStatus>,
    search_spec_snapshot: Option<ParametricSearchSpec>,
    analytical_reference: Option<AnalyticalSolveResult>,
    inspected_search_point: Option<usize>,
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
        let search_form = SearchFormState::from_config(&config);
        let selected_layer = Some(config.signal_layer_index);
        Ok(Self {
            ctx,
            active_config: config.clone(),
            draft_config: config,
            runner,
            geometry,
            overlay,
            // Start paused so users can design & preview the stackup before running FDTD.
            is_running: false,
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
            unit: LengthUnit::Mm,
            copper_unit: CopperUnit::Oz,
            selected_layer,
            show_numeric_diagram: false,
            show_advanced_params: false,
            auto_sync_solver: true,
            search_form,
            active_search: None,
            search_points: Vec::new(),
            search_status: None,
            search_spec_snapshot: None,
            analytical_reference: None,
            inspected_search_point: None,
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

    /// Rebuilds the simulation from `next_config` and starts running immediately.
    pub fn rebake(&mut self, next_config: TransmissionLineConfig) {
        self.rebake_with_run_state(next_config, true, true);
    }

    /// Rebuilds the simulation from `next_config` without starting FDTD stepping.
    pub fn rebake_paused(&mut self, next_config: TransmissionLineConfig) {
        self.rebake_with_run_state(next_config, false, true);
    }

    fn rebake_with_run_state(
        &mut self,
        next_config: TransmissionLineConfig,
        start_running: bool,
        sync_draft: bool,
    ) {
        match build_line_sim(&self.ctx, &next_config) {
            Ok(BuiltLine {
                runner,
                geometry,
                overlay,
            }) => {
                self.cached_results = runner.results();
                self.active_config = next_config.clone();
                if sync_draft {
                    self.draft_config = next_config;
                }
                self.runner = runner;
                self.geometry = geometry;
                self.overlay = overlay;
                self.pending_flush_tickets.clear();
                self.needs_final_flush = false;
                self.last_readback_samples = 0;
                self.last_readback_step = 0;
                self.last_error = None;
                self.is_running = start_running;
                self.grid_replaced = true;
            }
            Err(err) => {
                self.last_error = Some(err);
                self.is_running = false;
            }
        }
    }

    /// Analytical-first → FDTD weighted binary search triggered by any inline `🔍` button or the
    /// Search tab.
    fn trigger_param_search(&mut self, param: Option<SearchParam>) {
        if let Some(p) = param {
            self.search_form.select_param(p, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let spec = self.search_form.to_spec();

        // 1. Instant analytical solve first so the user immediately has a theoretical reference
        self.analytical_reference = solve_analytical(&self.draft_config, &spec);

        // 2. Launch non-blocking FDTD weighted binary search (warm-started from analytical solve)
        match build_fdtd_search(&self.draft_config, &spec) {
            Ok(engine) => {
                let Some(first_x) = engine.next_candidate() else {
                    self.last_error = Some("search produced no initial candidate".to_owned());
                    return;
                };
                let base_config = self.draft_config.clone();
                let mut first_cfg = base_config.clone();
                spec.param.set(&mut first_cfg, first_x);
                if self.auto_sync_solver {
                    first_cfg.sync_solver_from_resolution();
                }

                self.search_points.clear();
                self.search_status = Some(SearchStatus::Running);
                self.search_spec_snapshot = Some(spec.clone());
                self.inspected_search_point = None;

                self.rebake_with_run_state(first_cfg, true, false);
                if self.last_error.is_none() {
                    self.active_search = Some(ActiveFdtdSearch {
                        base_config,
                        spec,
                        engine,
                        current_x: first_x,
                    });
                } else {
                    self.search_status = Some(SearchStatus::Failed(
                        self.last_error.clone().unwrap_or_default(),
                    ));
                }
            }
            Err(err) => {
                self.last_error = Some(err.clone());
                self.search_status = Some(SearchStatus::Failed(err));
            }
        }
    }

    fn stop_fdtd_search(&mut self) {
        if let Some(active) = self.active_search.take() {
            self.is_running = false;
            if let Some(best) = active.engine.best_eval_index() {
                self.search_status = Some(SearchStatus::MaxIterationsReached { best_index: best });
            } else {
                self.search_status = None;
            }
        }
    }

    fn advance_search_if_ready(&mut self) {
        let Some(mut active) = self.active_search.take() else {
            return;
        };
        if !self.cached_results.complete {
            self.active_search = Some(active);
            return;
        }

        let measured = active
            .spec
            .target
            .extract_from_results(&self.cached_results, active.spec.freq_eval);
        let Some(measured) = measured else {
            let msg = format!(
                "Could not extract {} from FDTD run",
                active.spec.target.label()
            );
            self.last_error = Some(msg.clone());
            self.search_status = Some(SearchStatus::Failed(msg));
            self.is_running = false;
            return;
        };

        let status = active.engine.record(active.current_x, measured);
        let point = SearchPoint {
            iteration: self.search_points.len() + 1,
            param_value: active.current_x,
            measured_value: measured,
            target_error: measured - active.spec.target_value,
            bracket: active.engine.current_bracket(),
            config: self.active_config.clone(),
            results: Some(self.cached_results.clone()),
        };
        self.search_points.push(point);
        self.search_status = Some(status.clone());

        if !status.is_finished()
            && let Some(next_x) = active.engine.next_candidate()
        {
            let mut next_cfg = active.base_config.clone();
            active.spec.param.set(&mut next_cfg, next_x);
            if self.auto_sync_solver {
                next_cfg.sync_solver_from_resolution();
            }
            active.current_x = next_x;
            self.rebake_with_run_state(next_cfg, true, false);
            if self.last_error.is_none() {
                self.active_search = Some(active);
            } else {
                self.search_status = Some(SearchStatus::Failed(
                    self.last_error.clone().unwrap_or_default(),
                ));
            }
        } else {
            self.is_running = false;
            if let Some(best_idx) = status.best_index()
                && let Some(best_pt) = self.search_points.get(best_idx)
            {
                self.draft_config = best_pt.config.clone();
                self.inspected_search_point = Some(best_idx);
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

        if all_drained && self.active_search.is_some() && self.cached_results.complete {
            self.advance_search_if_ready();
            updated = true;
        }

        updated || !all_drained || self.active_search.is_some()
    }

    fn displayed_results(&self) -> &TransmissionLineResults {
        if let Some(idx) = self.inspected_search_point
            && let Some(pt) = self.search_points.get(idx)
            && let Some(res) = &pt.results
        {
            return res;
        }
        &self.cached_results
    }

    fn build_diagram_overlay(&self) -> DiagramOverlay {
        let cfg = &self.draft_config;
        let (trace_widths_m, pair_gap_m, trace_polarities) = match cfg.topology {
            SignalTopology::SingleEnded { width_m } => (vec![width_m], None, vec![None]),
            SignalTopology::DifferentialPair {
                width_m,
                gap_m,
                excitation,
            } => {
                let pols = match excitation {
                    CoupledExcitationMode::SingleEndedModal => vec![Some('+'), Some('0')],
                    CoupledExcitationMode::OddDifferential => vec![Some('+'), Some('-')],
                    CoupledExcitationMode::EvenCommon => vec![Some('+'), Some('+')],
                };
                (vec![width_m, width_m], Some(gap_m), pols)
            }
        };

        let guard = cfg.coplanar_guard.map(|g| {
            let (has_vias, via_r, via_inset) = match g.stitching {
                Some(v) => (true, v.via_radius_m, v.inset_from_edge_m),
                None => (false, 0.15e-3, 0.45e-3),
            };
            DiagramGuard {
                gap_m: g.gap_m,
                guard_width_m: g.guard_width_m,
                has_stitching_vias: has_vias,
                via_radius_m: via_r,
                via_inset_m: via_inset,
            }
        });

        DiagramOverlay {
            signal_layer: Some(cfg.signal_layer_index),
            trace_widths_m,
            trace_top_widths_m: Vec::new(),
            pair_gap_m,
            trace_polarities,
            guard,
            ref_plane_below: cfg.plane_below_index(),
            ref_plane_above: cfg.plane_above_index(),
            show_numeric_values: self.show_numeric_diagram,
            subtitle: None,
        }
    }

    fn build_plots(&self) -> Vec<PlotData> {
        let res = self.displayed_results();
        match &res.kind {
            LineResultKind::SingleEnded(se) => {
                let flat = |curve: &[[f64; 2]], val: f64| -> Vec<[f64; 2]> {
                    curve.iter().map(|p| [p[0], val]).collect()
                };
                let mut z_series = vec![PlotSeries::solid("FDTD Z0(f)", se.z0_curve.clone())];
                let mut eps_series =
                    vec![PlotSeries::solid("FDTD ε_eff(f)", se.eps_eff_curve.clone())];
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
                        z_series.push(PlotSeries::dashed(
                            "Cohn Stripline",
                            flat(&se.z0_curve, s.z0_ohms),
                        ));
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
                    z_series.push(PlotSeries::solid(
                        "FDTD Z_diff = 2 Z0o",
                        c.z_diff_curve.clone(),
                    ));
                }
                if !c.z0e_curve.is_empty() {
                    z_series.push(PlotSeries::solid("FDTD Z0e", c.z0e_curve.clone()));
                }
                if !c.z0o_curve.is_empty() {
                    z_series.push(PlotSeries::solid("FDTD Z0o", c.z0o_curve.clone()));
                }
                if !c.z_comm_curve.is_empty() {
                    z_series.push(PlotSeries::solid(
                        "FDTD Z_comm = Z0e/2",
                        c.z_comm_curve.clone(),
                    ));
                }
                let mut eps_series = Vec::new();
                if !c.eps_eff_e_curve.is_empty() {
                    eps_series.push(PlotSeries::solid(
                        "FDTD ε_eff (even)",
                        c.eps_eff_e_curve.clone(),
                    ));
                }
                if !c.eps_eff_o_curve.is_empty() {
                    eps_series.push(PlotSeries::solid(
                        "FDTD ε_eff (odd)",
                        c.eps_eff_o_curve.clone(),
                    ));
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

    fn build_search_plot(&self) -> Option<PlotData> {
        let spec = self.search_spec_snapshot.as_ref()?;
        let x_unit = if spec.param.is_length() {
            self.unit.label()
        } else {
            ""
        };
        let to_display_x = |x: f64| -> f64 {
            if spec.param.is_length() {
                self.unit.from_m(x)
            } else {
                x
            }
        };

        let mut pts: Vec<[f64; 2]> = self
            .search_points
            .iter()
            .map(|p| [to_display_x(p.param_value), p.measured_value])
            .collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

        let x_lo = to_display_x(spec.bounds.0);
        let x_hi = to_display_x(spec.bounds.1);

        let mut series = Vec::new();
        if !pts.is_empty() {
            series.push(PlotSeries::solid("FDTD Search", pts));
        }

        let mut analytic_curve = Vec::new();
        let mut probe = self.draft_config.clone();
        let samples = 36usize;
        for i in 0..=samples {
            let t = i as f64 / samples as f64;
            let x = spec.bounds.0 + t * (spec.bounds.1 - spec.bounds.0);
            spec.param.set(&mut probe, x);
            if let Some(Ok(a)) = probe.analytics()
                && let Some(y) = spec.target.extract_analytical(&a)
                && y.is_finite()
            {
                analytic_curve.push([to_display_x(x), y]);
            }
        }
        if analytic_curve.len() >= 2 {
            series.push(PlotSeries::dashed("Approx. (Analytical)", analytic_curve));
        }

        series.push(PlotSeries::dashed(
            format!("Target ({:.2})", spec.target_value),
            vec![[x_lo, spec.target_value], [x_hi, spec.target_value]],
        ));

        let x_label = if x_unit.is_empty() {
            spec.param.label(&self.draft_config)
        } else {
            format!("{} ({x_unit})", spec.param.label(&self.draft_config))
        };
        let y_unit = spec.target.unit();
        let y_label = if y_unit.is_empty() {
            spec.target.label().to_owned()
        } else {
            format!("{} ({y_unit})", spec.target.label())
        };

        Some(PlotData {
            title: format!("Parametric Search: {}", spec.target.label()),
            x_label,
            y_label,
            series,
        })
    }

    fn build_metrics(&self) -> Vec<MetricCheck> {
        let res = self.displayed_results();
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
            }
            LineResultKind::Coupled(c) => {
                if let Some(zd) = c.median_z_diff_ohms {
                    metrics.push(MetricCheck {
                        name: "Differential Z_diff".to_owned(),
                        measured: format!("{zd:.2} Ω"),
                        expected: "FDTD".to_owned(),
                        error: "—".to_owned(),
                        status: MetricStatus::Pass,
                    });
                }
                if let Some(zc) = c.median_z_comm_ohms {
                    metrics.push(MetricCheck {
                        name: "Common Z_comm".to_owned(),
                        measured: format!("{zc:.2} Ω"),
                        expected: "FDTD".to_owned(),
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
            self.active_search = None;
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
            .hover("Multi-layer PCB stackup calculator, 2D diagram, and parametric FDTD search"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        let search_title = if self.search_points.is_empty() {
            "Parameter Search".to_owned()
        } else {
            format!("Parameter Search ({})", self.search_points.len())
        };
        vec![
            TabSpec::new(CALCULATOR_TAB, "Calculator", Dock::Center)
                .in_view(TRANSMISSION_LINE_VIEW),
            TabSpec::new(SEARCH_TAB, search_title, Dock::Center).in_view(TRANSMISSION_LINE_VIEW),
            TabSpec::new(PLOTS_TAB, "Measurements", Dock::Center).in_view(TRANSMISSION_LINE_VIEW),
            TabSpec::new(LIVE_SUMMARY_TAB, "Line Run", Dock::Right),
        ]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        match id {
            CALCULATOR_TAB => self.calculator_ui(ui),
            SEARCH_TAB => self.search_tab_ui(ui),
            PLOTS_TAB => self.plots_ui(ui),
            LIVE_SUMMARY_TAB => self.live_summary_ui(ui),
            _ => {}
        }
    }
}

impl TransmissionLine3dDriver {
    /// Full-width 3-column Calculator layout: Stackup | Parameters | Impedance.
    /// Uses `egui_extras::StripBuilder` with strict clipping so Column 3 never overflows off-screen.
    fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.search_form.sync_with_config(&self.draft_config);

        let mut pending_search_param: Option<SearchParam> = None;
        let mut solver_dirty = false;

        StripBuilder::new(ui)
            .size(Size::relative(0.34).at_least(220.0))
            .size(Size::exact(8.0))
            .size(Size::relative(0.37).at_least(240.0))
            .size(Size::exact(8.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                // =====================================================================
                // COLUMN 1: STACKUP (Topology + Coplanar Guard + Layer List + 2D Diagram)
                // =====================================================================
                strip.cell(|ui| {
                    ui::card(ui, None, |ui| {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui::section_header(ui, "Stackup");
                            },
                            |ui| {
                                let eye = if self.show_numeric_diagram {
                                    icons::ICON_VISIBILITY
                                } else {
                                    icons::ICON_VISIBILITY_OFF
                                };
                                if ui
                                    .button(ui::icon_text(eye, ""))
                                    .on_hover_text(if self.show_numeric_diagram {
                                        "Showing numeric values (click for symbolic H0/W/ER0)"
                                    } else {
                                        "Showing symbolic labels (click for numeric values)"
                                    })
                                    .clicked()
                                {
                                    self.show_numeric_diagram = !self.show_numeric_diagram;
                                }
                            },
                        );
                        ui.add_space(6.0);

                        // Single-Ended / Differential + Coplanar Guard checkbox
                        let mut has_guard = self.draft_config.coplanar_guard.is_some();
                        let mut guard_toggled = false;
                        let mut topo_changed = false;
                        egui::Sides::new().shrink_left().show(
                            ui,
                            |ui| {
                                let is_diff = self.draft_config.is_coupled();
                                let topo_label = if is_diff {
                                    "differential"
                                } else {
                                    "single-ended"
                                };
                                let combo_w = (ui.available_width() - 4.0).clamp(100.0, 170.0);
                                egui::ComboBox::from_id_salt("tline_3d:topo_combo")
                                    .width(combo_w)
                                    .selected_text(topo_label)
                                    .show_ui(ui, |ui| {
                                        if ui.selectable_label(!is_diff, "single-ended").clicked()
                                            && is_diff
                                        {
                                            let w = match self.draft_config.topology {
                                                SignalTopology::DifferentialPair {
                                                    width_m, ..
                                                } => width_m,
                                                SignalTopology::SingleEnded { width_m } => width_m,
                                            };
                                            self.draft_config.topology =
                                                SignalTopology::SingleEnded { width_m: w };
                                            topo_changed = true;
                                        }
                                        if ui.selectable_label(is_diff, "differential").clicked()
                                            && !is_diff
                                        {
                                            let w = match self.draft_config.topology {
                                                SignalTopology::SingleEnded { width_m } => width_m,
                                                SignalTopology::DifferentialPair {
                                                    width_m, ..
                                                } => width_m,
                                            };
                                            self.draft_config.topology =
                                                SignalTopology::DifferentialPair {
                                                    width_m: w,
                                                    gap_m: (0.6 * w).clamp(0.15e-3, 1.5e-3),
                                                    excitation:
                                                        CoupledExcitationMode::SingleEndedModal,
                                                };
                                            topo_changed = true;
                                        }
                                    });
                            },
                            |ui| {
                                if ui.checkbox(&mut has_guard, "Coplanar guard").changed() {
                                    guard_toggled = true;
                                }
                            },
                        );
                        if topo_changed {
                            self.search_form.sync_with_config(&self.draft_config);
                        }
                        if guard_toggled {
                            self.draft_config.coplanar_guard = has_guard.then_some(
                                CoplanarGuard {
                                    gap_m: 0.45e-3,
                                    guard_width_m: None,
                                    stitching: Some(GuardStitchingVias {
                                        pitch_m: 1.5e-3,
                                        via_radius_m: 0.15e-3,
                                        inset_from_edge_m: 0.45e-3,
                                    }),
                                },
                            );
                            solver_dirty = true;
                        }
                        ui.add_space(6.0);

                        // Compact ordered layer list
                        egui::ScrollArea::vertical()
                            .id_salt("tline_3d:compact_layers_scroll")
                            .max_height(175.0)
                            .show(ui, |ui| {
                                let table_resp = compact_stackup_list_ui(
                                    ui,
                                    &mut self.draft_config.stackup,
                                    &mut self.selected_layer,
                                    Some(self.draft_config.signal_layer_index),
                                );
                                if let Some(new_sig) = table_resp.remapped_active_signal {
                                    self.draft_config.signal_layer_index = new_sig;
                                }
                                if table_resp.changed {
                                    solver_dirty = true;
                                }
                            });

                        // Active signal layer selector when multiple signal layers exist
                        let sig_indices = self.draft_config.stackup.signal_layer_indices();
                        if sig_indices.len() > 1 {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.weak("Active signal:");
                                let cur_name = self
                                    .draft_config
                                    .active_signal_layer()
                                    .map_or("(invalid)", |l| l.name.as_str());
                                egui::ComboBox::from_id_salt("tline_3d:calc_active_sig")
                                    .selected_text(cur_name)
                                    .show_ui(ui, |ui| {
                                        for idx in sig_indices {
                                            let name = format!(
                                                "L{idx}: {}",
                                                self.draft_config.stackup.layers[idx].name
                                            );
                                            if ui
                                                .selectable_value(
                                                    &mut self.draft_config.signal_layer_index,
                                                    idx,
                                                    name,
                                                )
                                                .changed()
                                            {
                                                self.selected_layer = Some(idx);
                                                solver_dirty = true;
                                            }
                                        }
                                    });
                            });
                        }

                        ui.add_space(8.0);
                        let overlay = self.build_diagram_overlay();
                        stackup_diagram_ui(
                            ui,
                            &self.draft_config.stackup,
                            self.unit,
                            &overlay,
                            &mut self.selected_layer,
                        );
                    });
                });

                strip.empty();

                // =====================================================================
                // COLUMN 2: PARAMETERS (2-column StripBuilder + Sides-aligned inputs)
                // =====================================================================
                strip.cell(|ui| {
                    ui::card(ui, None, |ui| {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui::section_header(ui, "Parameters");
                            },
                            |ui| {
                                let gear_btn = ui
                                    .selectable_label(
                                        self.show_advanced_params,
                                        ui::icon_text(icons::ICON_SETTINGS, ""),
                                    )
                                    .on_hover_text("Solver & mesh settings");
                                if gear_btn.clicked() {
                                    self.show_advanced_params = !self.show_advanced_params;
                                }
                            },
                        );
                        ui.add_space(6.0);

                        egui::ScrollArea::vertical()
                            .id_salt("tline_3d:params_scroll")
                            .show(ui, |ui| {
                                let is_searching = self.active_search.is_some();
                                let active_search_param = self
                                    .active_search
                                    .as_ref()
                                    .map(|a| a.spec.param)
                                    .or_else(|| {
                                        self.search_spec_snapshot.as_ref().map(|s| s.param)
                                    });

                                ui.columns(2, |cols| {
                                    // --- LEFT SUB-COLUMN: Size Unit, Dielectric Heights (H0..), ER0.. ---
                                    {
                                        let ui = &mut cols[0];
                                        ui.label(
                                            egui::RichText::new("Size Unit").strong(),
                                        );
                                        egui::ComboBox::from_id_salt("tline_3d:size_unit")
                                            .width(ui.available_width())
                                            .selected_text(self.unit.label())
                                            .show_ui(ui, |ui| {
                                                for &u in &LengthUnit::ALL {
                                                    ui.selectable_value(
                                                        &mut self.unit,
                                                        u,
                                                        u.label(),
                                                    );
                                                }
                                            });
                                        ui.add_space(8.0);

                                        let diel_indices: Vec<(usize, usize, String)> = self
                                            .draft_config
                                            .stackup
                                            .layers
                                            .iter()
                                            .enumerate()
                                            .filter_map(|(i, l)| {
                                                let di = self
                                                    .draft_config
                                                    .stackup
                                                    .dielectric_symbol_index(i)?;
                                                Some((i, di, l.name.clone()))
                                            })
                                            .collect();

                                        for (layer_idx, di, name) in &diel_indices {
                                            let title =
                                                format!("{name} Height ({})", self.unit.label());
                                            ui.label(egui::RichText::new(title).strong());
                                            let param = SearchParam::LayerThickness(*layer_idx);
                                            let mut val_m = self.draft_config.stackup.layers
                                                [*layer_idx]
                                                .thickness_m;
                                            let (changed, search_clicked) = param_length_row(
                                                ui,
                                                &format!("H{di}"),
                                                &mut val_m,
                                                self.unit,
                                                0.005e-3..=10.0e-3,
                                                active_search_param == Some(param),
                                                !is_searching,
                                            );
                                            if changed {
                                                self.draft_config.stackup.layers[*layer_idx]
                                                    .thickness_m = val_m;
                                                solver_dirty = true;
                                            }
                                            if search_clicked {
                                                pending_search_param = Some(param);
                                            }
                                            ui.add_space(6.0);
                                        }

                                        if !diel_indices.is_empty() {
                                            ui.label(
                                                egui::RichText::new("Dielectric Constant")
                                                    .strong(),
                                            );
                                            for (layer_idx, di, _) in &diel_indices {
                                                let param = SearchParam::LayerEpsilonR(*layer_idx);
                                                let (mut er, mut mat_name) =
                                                    match &self.draft_config.stackup.layers
                                                        [*layer_idx]
                                                        .kind
                                                    {
                                                        StackupLayerKind::Dielectric {
                                                            epsilon_r,
                                                            material,
                                                            ..
                                                        } => (*epsilon_r, material.clone()),
                                                        _ => continue,
                                                    };
                                                let (changed, search_clicked) =
                                                    param_dielectric_er_row(
                                                        ui,
                                                        &format!("ER{di}"),
                                                        &mut er,
                                                        &mut mat_name,
                                                        active_search_param == Some(param),
                                                        !is_searching,
                                                    );
                                                if changed {
                                                    if let StackupLayerKind::Dielectric {
                                                        epsilon_r,
                                                        material,
                                                        ..
                                                    } = &mut self.draft_config.stackup.layers
                                                        [*layer_idx]
                                                        .kind
                                                    {
                                                        *epsilon_r = er;
                                                        *material = mat_name;
                                                    }
                                                    solver_dirty = true;
                                                }
                                                if search_clicked {
                                                    pending_search_param = Some(param);
                                                }
                                                ui.add_space(4.0);
                                            }
                                        }
                                    }

                                    // --- RIGHT SUB-COLUMN: Copper Unit, W, S, G, Via Pitch, T0 ---
                                    {
                                        let ui = &mut cols[1];
                                        ui.label(
                                            egui::RichText::new("Copper Pour Unit")
                                                .strong(),
                                        );
                                        egui::ComboBox::from_id_salt("tline_3d:copper_unit")
                                            .width(ui.available_width())
                                            .selected_text(self.copper_unit.label())
                                            .show_ui(ui, |ui| {
                                                for &u in &CopperUnit::ALL {
                                                    ui.selectable_value(
                                                        &mut self.copper_unit,
                                                        u,
                                                        u.label(),
                                                    );
                                                }
                                            });
                                        ui.add_space(8.0);

                                        // Trace Width (W)
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Trace Width ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        let mut w_m = match self.draft_config.topology {
                                            SignalTopology::SingleEnded { width_m } => width_m,
                                            SignalTopology::DifferentialPair {
                                                width_m, ..
                                            } => width_m,
                                        };
                                        let (w_changed, w_search) = param_length_row(
                                            ui,
                                            "W",
                                            &mut w_m,
                                            self.unit,
                                            0.05e-3..=8.0e-3,
                                            active_search_param == Some(SearchParam::TraceWidth),
                                            !is_searching,
                                        );
                                        if w_changed {
                                            match &mut self.draft_config.topology {
                                                SignalTopology::SingleEnded { width_m } => {
                                                    *width_m = w_m
                                                }
                                                SignalTopology::DifferentialPair {
                                                    width_m,
                                                    ..
                                                } => *width_m = w_m,
                                            }
                                        }
                                        if w_search {
                                            pending_search_param = Some(SearchParam::TraceWidth);
                                        }
                                        ui.add_space(6.0);

                                        // Pair Spacing (S)
                                        if let SignalTopology::DifferentialPair { gap_m, .. } =
                                            &mut self.draft_config.topology
                                        {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Spacing ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let (_, s_search) = param_length_row(
                                                ui,
                                                "S",
                                                gap_m,
                                                self.unit,
                                                0.05e-3..=5.0e-3,
                                                active_search_param == Some(SearchParam::PairGap),
                                                !is_searching,
                                            );
                                            if s_search {
                                                pending_search_param = Some(SearchParam::PairGap);
                                            }
                                            ui.add_space(6.0);
                                        }

                                        // Coplanar Guard Gap (G) & Via Spacing when enabled
                                        if let Some(guard) = &mut self.draft_config.coplanar_guard {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Guard Gap ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let (_, g_search) = param_length_row(
                                                ui,
                                                "G",
                                                &mut guard.gap_m,
                                                self.unit,
                                                0.05e-3..=4.0e-3,
                                                active_search_param == Some(SearchParam::GuardGap),
                                                !is_searching,
                                            );
                                            if g_search {
                                                pending_search_param = Some(SearchParam::GuardGap);
                                            }
                                            ui.add_space(6.0);

                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Via Spacing ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let mut has_vias = guard.stitching.is_some();
                                            let mut vias_toggled = false;
                                            let mut new_pitch_m = guard.stitching.map(|v| v.pitch_m);
                                            egui::Sides::new().shrink_left().show(
                                                ui,
                                                |ui| {
                                                    ui.add_sized(
                                                        [36.0, 22.0],
                                                        egui::Label::new(
                                                            egui::RichText::new("VP")
                                                                .weak(),
                                                        ),
                                                    );
                                                    let input_w = ui.available_width().max(54.0);
                                                    if let Some(pitch_m) = &mut new_pitch_m {
                                                        let mut pitch = self.unit.from_m(*pitch_m);
                                                        if ui
                                                            .add_sized(
                                                                [input_w, 22.0],
                                                                egui::DragValue::new(&mut pitch)
                                                                    .speed(
                                                                        self.unit
                                                                            .drag_speed_in_unit(),
                                                                    )
                                                                    .range(
                                                                        self.unit.from_m(0.3e-3)
                                                                            ..=self
                                                                                .unit
                                                                                .from_m(8.0e-3),
                                                                    ),
                                                            )
                                                            .changed()
                                                        {
                                                            *pitch_m = self.unit.to_m(pitch);
                                                        }
                                                    } else {
                                                        ui.add_sized(
                                                            [input_w, 22.0],
                                                            egui::Label::new(
                                                                egui::RichText::new("disabled")
                                                                    .weak(),
                                                            ),
                                                        );
                                                    }
                                                },
                                                |ui| {
                                                    if ui.checkbox(&mut has_vias, "Vias").changed()
                                                    {
                                                        vias_toggled = true;
                                                    }
                                                },
                                            );
                                            if vias_toggled {
                                                guard.stitching = has_vias.then_some(
                                                    GuardStitchingVias {
                                                        pitch_m: 1.5e-3,
                                                        via_radius_m: 0.15e-3,
                                                        inset_from_edge_m: 0.45e-3,
                                                    },
                                                );
                                            } else if let (Some(vias), Some(p)) =
                                                (&mut guard.stitching, new_pitch_m)
                                            {
                                                vias.pitch_m = p;
                                            }
                                            ui.add_space(6.0);
                                        }

                                        // Trace Height (T0) with Sides alignment
                                        let sig_idx = self.draft_config.signal_layer_index;
                                        let si = self
                                            .draft_config
                                            .stackup
                                            .signal_symbol_index(sig_idx)
                                            .unwrap_or(0);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Trace Height ({})",
                                                self.copper_unit.label()
                                            ))
                                            .strong(),
                                        );
                                        if let Some(cur_t_m) = self
                                            .draft_config
                                            .stackup
                                            .layers
                                            .get(sig_idx)
                                            .map(|l| l.thickness_m)
                                        {
                                            let mut drag_t: Option<f64> = None;
                                            let mut pec_t: Option<f64> = None;
                                            let mut pec = self.draft_config.uses_pec_sheets();
                                            egui::Sides::new().shrink_left().show(
                                                ui,
                                                |ui| {
                                                    ui.add_sized(
                                                        [36.0, 22.0],
                                                        egui::Label::new(
                                                            egui::RichText::new(format!("T{si}"))
                                                                .weak(),
                                                        ),
                                                    );
                                                    let mut val = self.copper_unit.from_m(cur_t_m);
                                                    let input_w = ui.available_width().max(54.0);
                                                    if ui
                                                        .add_sized(
                                                            [input_w, 22.0],
                                                            egui::DragValue::new(&mut val)
                                                                .speed(
                                                                    self.copper_unit
                                                                        .drag_speed_in_unit(),
                                                                )
                                                                .range(
                                                                    0.0..=self
                                                                        .copper_unit
                                                                        .from_m(1.0e-3),
                                                                ),
                                                        )
                                                        .changed()
                                                    {
                                                        drag_t =
                                                            Some(self.copper_unit.to_m(val).max(0.0));
                                                    }
                                                },
                                                |ui| {
                                                    if ui
                                                        .checkbox(&mut pec, "PEC")
                                                        .on_hover_text(
                                                            "Use zero-thickness 2D PEC sheets",
                                                        )
                                                        .changed()
                                                    {
                                                        pec_t =
                                                            Some(if pec { 0.0 } else { 0.035e-3 });
                                                    }
                                                },
                                            );
                                            if let Some(t_m) = pec_t.or(drag_t) {
                                                self.draft_config
                                                    .stackup
                                                    .set_all_copper_thickness_m(t_m);
                                            }
                                        }
                                    }
                                });

                                // Collapsible Advanced Solver Settings (gear icon in header)
                                if self.show_advanced_params {
                                    ui.add_space(8.0);
                                    ui.separator();
                                    ui.strong("Solver & Mesh Options");
                                    ui.add_space(4.0);

                                    egui::Grid::new("tline_3d:adv_grid")
                                        .num_columns(2)
                                        .spacing([10.0, 4.0])
                                        .show(ui, |ui| {
                                            ui.label("Mesh resolution");
                                            let mut res =
                                                self.unit.from_m(self.draft_config.resolution_m);
                                            if ui
                                                .add(
                                                    egui::DragValue::new(&mut res)
                                                        .speed(self.unit.drag_speed_in_unit())
                                                        .range(
                                                            self.unit.from_m(0.04e-3)
                                                                ..=self.unit.from_m(0.5e-3),
                                                        )
                                                        .suffix(format!(" {}", self.unit.label())),
                                                )
                                                .changed()
                                            {
                                                self.draft_config.resolution_m =
                                                    self.unit.to_m(res);
                                                solver_dirty = true;
                                            }
                                            ui.end_row();

                                            ui.label("Auto-scale f_max & margins");
                                            if ui
                                                .checkbox(&mut self.auto_sync_solver, "")
                                                .changed()
                                                && self.auto_sync_solver
                                            {
                                                solver_dirty = true;
                                            }
                                            ui.end_row();

                                            ui.label("Pulse f_max (GHz)");
                                            let mut f_ghz = self.draft_config.f_max_hz * 1e-9;
                                            if ui
                                                .add_enabled(
                                                    !self.auto_sync_solver,
                                                    egui::DragValue::new(&mut f_ghz)
                                                        .speed(0.5)
                                                        .range(1.0..=200.0),
                                                )
                                                .changed()
                                            {
                                                self.draft_config.f_max_hz = f_ghz * 1e9;
                                            }
                                            ui.end_row();

                                            if let SignalTopology::DifferentialPair {
                                                excitation,
                                                ..
                                            } = &mut self.draft_config.topology
                                            {
                                                ui.label("Coupled excitation");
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

                                            ui.label("Profile runs");
                                            if ui.checkbox(&mut self.profile_runs, "").changed() {
                                                self.sync_profile_session();
                                            }
                                            ui.end_row();
                                        });
                                }
                            });
                    });
                });

                strip.empty();

                // =====================================================================
                // COLUMN 3: IMPEDANCE (Z0 target + Key-Value Readout + Calculate)
                // =====================================================================
                strip.cell(|ui| {
                    self.impedance_card_ui(ui);
                });
            });

        if solver_dirty && self.auto_sync_solver {
            self.draft_config.sync_solver_from_resolution();
        }
        if let Some(param) = pending_search_param {
            self.trigger_param_search(Some(param));
        }
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui) {
        let is_searching = self.active_search.is_some();
        let validation = self.draft_config.validate();

        ui::card(ui, None, |ui| {
            // Header + source status badge
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Impedance");
                },
                |ui| {
                    let badge = if is_searching {
                        "Searching (FDTD)"
                    } else if self.is_running {
                        "Simulating..."
                    } else if self.cached_results.complete
                        && self.draft_config == self.active_config
                    {
                        "3D FDTD"
                    } else if self.draft_config.analytics().is_some() {
                        "Approx. (Analytical)"
                    } else {
                        "FDTD Required"
                    };
                    ui::chip(ui, badge);
                },
            );
            ui.add_space(6.0);

            // Z0 target input (drives every inline 🔍 button!)
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Z0 target").weak());
                ui.add_sized(
                    [ui.available_width(), 24.0],
                    egui::DragValue::new(&mut self.search_form.target_value)
                        .speed(0.5)
                        .range(5.0..=300.0)
                        .suffix(" Ω"),
                );
            });
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            // Key-value impedance & transmission-line parameter table
            let rows = self.build_impedance_readout_rows();
            egui::ScrollArea::vertical()
                .id_salt("tline_3d:impedance_rows")
                .auto_shrink([false, true])
                .max_height((ui.available_height() - 96.0).max(120.0))
                .show(ui, |ui| {
                    for (label, value) in rows {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui.label(egui::RichText::new(label).strong());
                            },
                            |ui| {
                                ui.label(egui::RichText::new(value));
                            },
                        );
                        ui.add_space(4.0);
                    }
                });

            if let Some(ref_solve) = self.analytical_reference
                && let Some(spec) = &self.search_spec_snapshot
            {
                ui.separator();
                ui.weak(format!(
                    "Approx. warm-start: {} = {} → {:.2} {}",
                    spec.param.label(&self.draft_config),
                    format_param_val(spec.param, ref_solve.param_value, self.unit),
                    ref_solve.target_value,
                    spec.target.unit()
                ));
            }

            if let Err(msg) = &validation {
                ui.add_space(4.0);
                ui.colored_label(ui.visuals().error_fg_color, msg);
            }

            // Progress bar while simulating or searching
            if self.is_running || is_searching {
                ui.add_space(6.0);
                let cur = self.runner.sim().current_step();
                let tot = self.runner.total_steps().max(1);
                let frac = (cur as f32 / tot as f32).clamp(0.0, 1.0);
                let text = if let Some(active) = &self.active_search {
                    format!(
                        "Search #{}/{} — {cur}/{tot} steps",
                        self.search_points.len() + 1,
                        active.spec.max_iterations
                    )
                } else {
                    format!("{cur} / {tot} steps ({:.0}%)", 100.0 * frac)
                };
                ui.add(egui::ProgressBar::new(frac).text(text));
            }

            ui.add_space(8.0);
            // Bottom action bar: Preview 3D | Calculate / Stop
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if self.is_running || is_searching {
                    if ui
                        .button(ui::icon_text(icons::ICON_STOP, "Stop"))
                        .clicked()
                    {
                        self.stop_fdtd_search();
                        self.set_running(false);
                    }
                } else if ui
                    .add_enabled(
                        validation.is_ok(),
                        egui::Button::new(ui::icon_text(icons::ICON_PLAY_ARROW, "Calculate")),
                    )
                    .clicked()
                {
                    self.inspected_search_point = None;
                    let next = self.draft_config.clone();
                    self.rebake(next);
                }

                let dirty = self.draft_config != self.active_config;
                if ui
                    .add_enabled(
                        dirty && validation.is_ok() && !is_searching,
                        egui::Button::new("Preview 3D"),
                    )
                    .on_hover_text("Bake into the 3D Workbench without starting FDTD")
                    .clicked()
                {
                    let next = self.draft_config.clone();
                    self.rebake_paused(next);
                }
            });
        });
    }

    /// Builds the clean key-value impedance & derived RLGC/delay rows (preferring completed FDTD
    /// values when matching the draft, otherwise live analytical values).
    fn build_impedance_readout_rows(&self) -> Vec<(String, String)> {
        let mut rows = Vec::new();
        let is_diff = self.draft_config.is_coupled();
        rows.push((
            "Type".to_owned(),
            if is_diff {
                "Differential".to_owned()
            } else {
                "Single-Ended".to_owned()
            },
        ));

        let use_fdtd = self.cached_results.complete && self.draft_config == self.active_config;
        let analytics = self.draft_config.analytics().and_then(Result::ok);

        let delay_ps_cm = |eps: f64| -> f64 { (eps.max(1.0).sqrt() / C0_SI) * 1e10 };
        let ind_nh_cm = |z: f64, eps: f64| -> f64 { (z * eps.max(1.0).sqrt() / C0_SI) * 1e7 };
        let cap_pf_cm = |z: f64, eps: f64| -> f64 { (eps.max(1.0).sqrt() / (z * C0_SI)) * 1e10 };

        if !is_diff {
            let (z0, eps, s11, s21) = if use_fdtd
                && let LineResultKind::SingleEnded(se) = &self.cached_results.kind
            {
                (
                    se.median_z0_ohms,
                    se.median_eps_eff,
                    se.max_s11_db,
                    se.min_s21_db,
                )
            } else {
                match analytics {
                    Some(LineAnalytics::Microstrip(m)) => {
                        (Some(m.z0_ohms), Some(m.eps_eff), None, None)
                    }
                    Some(LineAnalytics::Stripline(s)) => {
                        (Some(s.z0_ohms), Some(s.eps_eff), None, None)
                    }
                    _ => (None, None, None, None),
                }
            };

            let z0_label = if use_fdtd {
                "Impedance (Z0)"
            } else if z0.is_some() {
                "Approx. Z0 (Analytical)"
            } else {
                "Impedance (Z0)"
            };
            rows.push((
                z0_label.to_owned(),
                z0.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            if use_fdtd
                && let Some(a_z0) = analytics.map(|a| a.nominal_z0_ohms())
            {
                rows.push(("Approx. Z0 (Analytical)".to_owned(), format!("{a_z0:.2} Ω")));
            }
            rows.push((
                "Propagation Delay".to_owned(),
                eps.map_or("—".to_owned(), |e| format!("{:.2} ps/cm", delay_ps_cm(e))),
            ));
            rows.push((
                "Inductance".to_owned(),
                match (z0, eps) {
                    (Some(z), Some(e)) => format!("{:.3} nH/cm", ind_nh_cm(z, e)),
                    _ => "—".to_owned(),
                },
            ));
            rows.push((
                "Capacitance".to_owned(),
                match (z0, eps) {
                    (Some(z), Some(e)) => format!("{:.3} pF/cm", cap_pf_cm(z, e)),
                    _ => "—".to_owned(),
                },
            ));
            rows.push((
                "Effective Dielectric Constant".to_owned(),
                eps.map_or("—".to_owned(), |e| format!("{e:.4}")),
            ));
            if let Some(v) = s11 {
                rows.push(("Max |S11|".to_owned(), format!("{v:.1} dB")));
            }
            if let Some(v) = s21 {
                rows.push(("Min |S21|".to_owned(), format!("{v:.2} dB")));
            }
        } else {
            let (z_diff, z_comm, z0o, z0e, k, eps_o, eps_e) = if use_fdtd
                && let LineResultKind::Coupled(c) = &self.cached_results.kind
            {
                (
                    c.median_z_diff_ohms,
                    c.median_z_comm_ohms,
                    c.median_z0o_ohms,
                    c.median_z0e_ohms,
                    c.coupling_k,
                    c.median_eps_eff_o,
                    c.median_eps_eff_e,
                )
            } else {
                match analytics {
                    Some(LineAnalytics::CoupledMicrostrip(m)) => (
                        Some(m.z_diff_ohms),
                        Some(m.z_common_ohms),
                        Some(m.z0_odd_ohms),
                        Some(m.z0_even_ohms),
                        Some(m.coupling_k),
                        Some(m.eps_eff_odd),
                        Some(m.eps_eff_even),
                    ),
                    Some(LineAnalytics::CoupledStripline(s)) => (
                        Some(s.z_diff_ohms),
                        Some(s.z_common_ohms),
                        Some(s.z0_odd_ohms),
                        Some(s.z0_even_ohms),
                        Some(s.coupling_k),
                        Some(s.eps_eff),
                        Some(s.eps_eff),
                    ),
                    _ => (None, None, None, None, None, None, None),
                }
            };

            let z_diff_label = if use_fdtd {
                "Diff Impedance"
            } else if z_diff.is_some() {
                "Approx. Z_diff (Analytical)"
            } else {
                "Diff Impedance"
            };
            rows.push((
                z_diff_label.to_owned(),
                z_diff.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Coupling Coefficient".to_owned(),
                k.map_or("—".to_owned(), |v| format!("{:.2} %", 100.0 * v)),
            ));
            rows.push((
                "Odd Mode Impedance".to_owned(),
                z0o.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Even Mode Impedance".to_owned(),
                z0e.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Common Mode Impedance".to_owned(),
                z_comm.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Odd Mode Propagation Delay".to_owned(),
                eps_o.map_or("—".to_owned(), |e| format!("{:.2} ps/cm", delay_ps_cm(e))),
            ));
            rows.push((
                "Even Mode Propagation Delay".to_owned(),
                eps_e.map_or("—".to_owned(), |e| format!("{:.2} ps/cm", delay_ps_cm(e))),
            ));
            rows.push((
                "Odd Mode Inductance".to_owned(),
                match (z0o, eps_o) {
                    (Some(z), Some(e)) => format!("{:.3} nH/cm", ind_nh_cm(z, e)),
                    _ => "—".to_owned(),
                },
            ));
            rows.push((
                "Odd Mode Capacitance".to_owned(),
                match (z0o, eps_o) {
                    (Some(z), Some(e)) => format!("{:.3} pF/cm", cap_pf_cm(z, e)),
                    _ => "—".to_owned(),
                },
            ));
            rows.push((
                "Effective Dielectric Constant".to_owned(),
                eps_o
                    .or(eps_e)
                    .map_or("—".to_owned(), |e| format!("{e:.4}")),
            ));
        }

        rows
    }

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        self.search_form.sync_with_config(&self.draft_config);
        let is_searching = self.active_search.is_some();

        egui::ScrollArea::vertical()
            .id_salt("tline_3d:search_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Weighted Binary Parametric Search"), |ui| {
                    ui.add_enabled_ui(!is_searching, |ui| {
                        egui::Grid::new("tline_3d:search_form")
                            .num_columns(4)
                            .spacing([12.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Target metric");
                                let targets = SearchTarget::available_for(&self.draft_config);
                                egui::ComboBox::from_id_salt("tline_3d:search_target")
                                    .selected_text(self.search_form.target.label())
                                    .show_ui(ui, |ui| {
                                        for t in targets {
                                            if ui
                                                .selectable_value(
                                                    &mut self.search_form.target,
                                                    t,
                                                    t.label(),
                                                )
                                                .changed()
                                            {
                                                self.search_form.target_value = t.default_target();
                                                self.search_form.tolerance = t.default_tolerance();
                                                self.search_form.monotonicity = self
                                                    .search_form
                                                    .param
                                                    .default_monotonicity(t, &self.draft_config);
                                            }
                                        }
                                    });

                                ui.label("Target value");
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.target_value)
                                            .speed(0.5)
                                            .suffix(format!(" {}", self.search_form.target.unit())),
                                    );
                                    ui.label("±");
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.tolerance)
                                            .speed(0.05)
                                            .range(0.001..=20.0)
                                            .suffix(format!(" {}", self.search_form.target.unit())),
                                    );
                                });
                                ui.end_row();

                                ui.label("Search parameter");
                                let params = SearchParam::available_for(&self.draft_config);
                                let cur_param_label =
                                    self.search_form.param.label(&self.draft_config);
                                egui::ComboBox::from_id_salt("tline_3d:search_param")
                                    .selected_text(cur_param_label)
                                    .show_ui(ui, |ui| {
                                        for p in params {
                                            let lbl = p.label(&self.draft_config);
                                            if ui
                                                .selectable_value(
                                                    &mut self.search_form.param,
                                                    p,
                                                    lbl,
                                                )
                                                .changed()
                                            {
                                                self.search_form
                                                    .select_param(p, &self.draft_config);
                                            }
                                        }
                                    });

                                ui.label("Monotonicity");
                                egui::ComboBox::from_id_salt("tline_3d:search_mono")
                                    .selected_text(self.search_form.monotonicity.label())
                                    .show_ui(ui, |ui| {
                                        for m in [
                                            Monotonicity::Increasing,
                                            Monotonicity::Decreasing,
                                            Monotonicity::AutoDetect,
                                        ] {
                                            ui.selectable_value(
                                                &mut self.search_form.monotonicity,
                                                m,
                                                m.label(),
                                            );
                                        }
                                    });
                                ui.end_row();

                                ui.label("Search bounds");
                                ui.horizontal(|ui| {
                                    if self.search_form.param.is_length() {
                                        let mut lo = self.unit.from_m(self.search_form.bound_min);
                                        let mut hi = self.unit.from_m(self.search_form.bound_max);
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut lo)
                                                    .speed(self.unit.drag_speed_in_unit())
                                                    .range(0.01..=1000.0)
                                                    .suffix(format!(" {}", self.unit.label())),
                                            )
                                            .changed()
                                        {
                                            self.search_form.bound_min = self.unit.to_m(lo);
                                        }
                                        ui.label("to");
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut hi)
                                                    .speed(self.unit.drag_speed_in_unit())
                                                    .range(0.01..=1000.0)
                                                    .suffix(format!(" {}", self.unit.label())),
                                            )
                                            .changed()
                                        {
                                            self.search_form.bound_max = self.unit.to_m(hi);
                                        }
                                    } else {
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.bound_min)
                                                .speed(0.05)
                                                .range(1.0..=20.0),
                                        );
                                        ui.label("to");
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.bound_max)
                                                .speed(0.05)
                                                .range(1.0..=20.0),
                                        );
                                    }
                                });

                                ui.label("Max FDTD runs");
                                ui.add(
                                    egui::DragValue::new(&mut self.search_form.max_iterations)
                                        .range(2..=20),
                                );
                                ui.end_row();

                                ui.label("Frequency eval");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(
                                        &mut self.search_form.use_single_freq,
                                        false,
                                        "Band Average",
                                    );
                                    ui.selectable_value(
                                        &mut self.search_form.use_single_freq,
                                        true,
                                        "Single Freq",
                                    );
                                });

                                if self.search_form.use_single_freq {
                                    ui.label("Frequency (GHz)");
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.single_freq_ghz)
                                            .speed(0.1)
                                            .range(0.1..=200.0)
                                            .suffix(" GHz"),
                                    );
                                } else {
                                    ui.label("Band (GHz)");
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.band_lo_ghz)
                                                .speed(0.1)
                                                .range(0.1..=200.0),
                                        );
                                        ui.label("–");
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.band_hi_ghz)
                                                .speed(0.1)
                                                .range(0.1..=200.0)
                                                .suffix(" GHz"),
                                        );
                                    });
                                }
                                ui.end_row();
                            });
                    });

                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        if is_searching {
                            if ui
                                .button(ui::icon_text(icons::ICON_STOP, "Stop Search"))
                                .clicked()
                            {
                                self.stop_fdtd_search();
                            }
                            if let Some(active) = &self.active_search {
                                let x_str = format_param_val(
                                    active.spec.param,
                                    active.current_x,
                                    self.unit,
                                );
                                let cur = self.runner.sim().current_step();
                                let tot = self.runner.total_steps();
                                ui.weak(format!(
                                    "Running #{}/{} ({x_str}) — step {cur}/{tot}",
                                    self.search_points.len() + 1,
                                    active.spec.max_iterations,
                                ));
                            }
                        } else {
                            let valid = self.draft_config.validate().is_ok();
                            if ui
                                .add_enabled(
                                    valid,
                                    egui::Button::new(ui::icon_text(
                                        icons::ICON_SEARCH,
                                        "Search (Theory + FDTD)",
                                    )),
                                )
                                .clicked()
                            {
                                self.trigger_param_search(None);
                            }
                        }
                    });

                    if let Some(ref_solve) = self.analytical_reference
                        && let Some(spec) = &self.search_spec_snapshot
                    {
                        ui.weak(format!(
                            "Approx. warm-start: {} = {} → {:.2} {}",
                            spec.param.label(&self.draft_config),
                            format_param_val(spec.param, ref_solve.param_value, self.unit),
                            ref_solve.target_value,
                            spec.target.unit()
                        ));
                    }
                    if let Some(status) = &self.search_status {
                        match status {
                            SearchStatus::Running => {}
                            SearchStatus::Converged { best_index } => {
                                if let Some(pt) = self.search_points.get(*best_index)
                                    && let Some(spec) = &self.search_spec_snapshot
                                {
                                    ui.colored_label(
                                        ui::Tone::Pass.in_ui(ui),
                                        format!(
                                            "Converged at #{}: {} = {} → {:.2} {} (Δ {:+.2})",
                                            pt.iteration,
                                            spec.param.label(&pt.config),
                                            format_param_val(spec.param, pt.param_value, self.unit),
                                            pt.measured_value,
                                            spec.target.unit(),
                                            pt.target_error
                                        ),
                                    );
                                }
                            }
                            SearchStatus::MaxIterationsReached { best_index } => {
                                if let Some(pt) = self.search_points.get(*best_index)
                                    && let Some(spec) = &self.search_spec_snapshot
                                {
                                    ui.colored_label(
                                        ui::Tone::Warn.in_ui(ui),
                                        format!(
                                            "Stopped at budget — best #{}: {} = {} → {:.2} {} (Δ {:+.2})",
                                            pt.iteration,
                                            spec.param.label(&pt.config),
                                            format_param_val(spec.param, pt.param_value, self.unit),
                                            pt.measured_value,
                                            spec.target.unit(),
                                            pt.target_error
                                        ),
                                    );
                                }
                            }
                            SearchStatus::OutOfBounds { message, .. } => {
                                ui.colored_label(ui::Tone::Warn.in_ui(ui), message);
                            }
                            SearchStatus::Failed(err) => {
                                ui.colored_label(ui::Tone::Fail.in_ui(ui), err);
                            }
                        }
                    }
                });

                ui.add_space(6.0);

                if let Some(plot) = self.build_search_plot() {
                    ui::card(ui, Some("Search Results Graph"), |ui| {
                        ui.allocate_ui_with_layout(
                            egui::Vec2::new(ui.available_width(), 240.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui::cartesian_plot(ui, "tline_3d_search_plot", &plot);
                            },
                        );
                    });
                    ui.add_space(6.0);
                }

                if !self.search_points.is_empty()
                    && let Some(spec) = self.search_spec_snapshot.clone()
                {
                    let mut apply_idx: Option<usize> = None;
                    let mut inspect_idx: Option<usize> = None;
                    ui::card(ui, Some("Evaluated Search Points (Saved Configs)"), |ui| {
                        egui::Grid::new("tline_3d:search_points_table")
                            .striped(true)
                            .num_columns(6)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.strong("#");
                                ui.strong(spec.param.label(&self.draft_config));
                                ui.strong(spec.target.label());
                                ui.strong("Δ Target");
                                ui.strong("Bracket");
                                ui.strong("Actions");
                                ui.end_row();

                                for (i, pt) in self.search_points.iter().enumerate() {
                                    let is_inspected = self.inspected_search_point == Some(i);
                                    if ui
                                        .selectable_label(is_inspected, format!("#{}", pt.iteration))
                                        .clicked()
                                    {
                                        inspect_idx = Some(i);
                                    }
                                    ui.label(format_param_val(
                                        spec.param,
                                        pt.param_value,
                                        self.unit,
                                    ));
                                    ui.label(format!(
                                        "{:.2} {}",
                                        pt.measured_value,
                                        spec.target.unit()
                                    ));
                                    ui.label(format!("{:+.2}", pt.target_error));
                                    ui.weak(format!(
                                        "[{} .. {}]",
                                        format_param_val(spec.param, pt.bracket.0, self.unit),
                                        format_param_val(spec.param, pt.bracket.1, self.unit)
                                    ));
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Inspect").clicked() {
                                            inspect_idx = Some(i);
                                        }
                                        if ui.small_button("Apply").clicked() {
                                            apply_idx = Some(i);
                                        }
                                    });
                                    ui.end_row();
                                }
                            });
                    });

                    if let Some(i) = inspect_idx {
                        self.inspected_search_point = Some(i);
                    }
                    if let Some(i) = apply_idx
                        && let Some(pt) = self.search_points.get(i)
                    {
                        self.draft_config = pt.config.clone();
                        self.selected_layer = Some(self.draft_config.signal_layer_index);
                    }

                    if let Some(i) = self.inspected_search_point
                        && let Some(pt) = self.search_points.get(i)
                    {
                        ui.add_space(6.0);
                        ui::card(
                            ui,
                            Some(&format!("Saved Config — Search Point #{}", pt.iteration)),
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.weak(format!(
                                        "{} = {}  |  {} = {:.2} {}  |  Grid: {}×{}×{}",
                                        spec.param.label(&pt.config),
                                        format_param_val(spec.param, pt.param_value, self.unit),
                                        spec.target.label(),
                                        pt.measured_value,
                                        spec.target.unit(),
                                        pt.results
                                            .as_ref()
                                            .map_or(0, |r| r.mesh.grid_size[0]),
                                        pt.results
                                            .as_ref()
                                            .map_or(0, |r| r.mesh.grid_size[1]),
                                        pt.results
                                            .as_ref()
                                            .map_or(0, |r| r.mesh.grid_size[2]),
                                    ));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("Clear Inspection").clicked() {
                                                self.inspected_search_point = None;
                                            }
                                        },
                                    );
                                });
                                ui.weak(
                                    "Switch to the Measurements tab to inspect this point's full Z(f), ε_eff(f), and waveforms.",
                                );
                            },
                        );
                    }
                }
            });
    }

    fn plots_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(idx) = self.inspected_search_point
            && let Some(pt) = self.search_points.get(idx)
        {
            ui.horizontal(|ui| {
                ui::chip(ui, format!("Inspecting Search Point #{}", pt.iteration));
                if ui.small_button("Return to Live Run").clicked() {
                    self.inspected_search_point = None;
                }
            });
            ui.add_space(4.0);
        }
        let plots = self.build_plots();
        let items: Vec<PlotItem<'_>> = plots.iter().map(PlotItem::Cartesian).collect();
        ui::plot_tabs(
            ui,
            "tline_3d_plots",
            &items,
            &mut self.selected_plot_index,
            &mut self.polar_state,
            "Click Calculate in the Calculator tab to populate measurements.",
        );
    }

    fn live_summary_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("tline_3d:live_summary_scroll")
            .show(ui, |ui| {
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
                        self.stop_fdtd_search();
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
                ui.weak(format!(
                    "Grid: {}×{}×{} ({} cells)  |  dt = {:.1} fs",
                    m.grid_size[0],
                    m.grid_size[1],
                    m.grid_size[2],
                    m.cells,
                    m.dt_s * 1e15
                ));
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

/// Symbolic parameter input row for length dimensions with `egui::Sides` alignment and an
/// inline `🔍` search button anchored flush right.
fn param_length_row(
    ui: &mut egui::Ui,
    symbol: &str,
    value_m: &mut f64,
    unit: LengthUnit,
    range_m: std::ops::RangeInclusive<f64>,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut search_clicked = false;
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized(
                [36.0, 22.0],
                egui::Label::new(egui::RichText::new(symbol).weak()),
            );
            let mut display = unit.from_m(*value_m);
            let lo = unit.from_m(*range_m.start());
            let hi = unit.from_m(*range_m.end());
            let input_w = ui.available_width().max(54.0);
            if ui
                .add_sized(
                    [input_w, 22.0],
                    egui::DragValue::new(&mut display)
                        .speed(unit.drag_speed_in_unit())
                        .range(lo..=hi),
                )
                .changed()
            {
                *value_m = unit.to_m(display);
                changed = true;
            }
        },
        |ui| {
            let btn = if is_active_search {
                egui::Button::new(ui::icon_text(icons::ICON_SEARCH, ""))
                    .fill(ui.visuals().selection.bg_fill)
            } else {
                egui::Button::new(ui::icon_text(icons::ICON_SEARCH, ""))
            };
            if ui
                .add_enabled(search_enabled, btn)
                .on_hover_text(format!(
                    "Solve {symbol} for Z0 target (analytical reference + FDTD weighted binary search)"
                ))
                .clicked()
            {
                search_clicked = true;
            }
        },
    );
    (changed, search_clicked)
}

/// Symbolic dielectric constant row (`ER0`, `ER1`, ...) combining a custom numeric input,
/// an inline preset material picker (`▾`), and a flush-right `🔍` search button.
fn param_dielectric_er_row(
    ui: &mut egui::Ui,
    symbol: &str,
    epsilon_r: &mut f32,
    material_name: &mut String,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut search_clicked = false;
    let mut picked_preset: Option<DielectricPreset> = None;
    let cur_mat_hover = material_name.clone();

    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized(
                [36.0, 22.0],
                egui::Label::new(egui::RichText::new(symbol).weak()),
            );
            let input_w = ui.available_width().max(54.0);
            if ui
                .add_sized(
                    [input_w, 22.0],
                    egui::DragValue::new(epsilon_r)
                        .speed(0.05)
                        .range(1.0..=20.0),
                )
                .on_hover_text(format!(
                    "Material: {cur_mat_hover} (drag/type custom εr or pick a preset from ▾)"
                ))
                .changed()
            {
                *material_name = "Custom".to_owned();
                changed = true;
            }
        },
        |ui| {
            let btn = if is_active_search {
                egui::Button::new(icons::ICON_SEARCH)
                    .fill(ui.visuals().selection.bg_fill)
            } else {
                egui::Button::new(icons::ICON_SEARCH)
            };
            if ui
                .add_enabled(search_enabled, btn)
                .on_hover_text(format!(
                    "Solve {symbol} for Z0 target (analytical reference + FDTD weighted binary search)"
                ))
                .clicked()
            {
                search_clicked = true;
            }
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.menu_button(icons::ICON_ARROW_DROP_DOWN, |ui| {
                ui.label(egui::RichText::new("Common PCB Dielectrics").strong());
                ui.separator();
                for &p in &DielectricPreset::ALL {
                    let lbl = format!("{} (εr = {:.2})", p.name(), p.epsilon_r());
                    if ui.button(lbl).clicked() {
                        picked_preset = Some(p);
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text(format!("Select dielectric preset (current: {cur_mat_hover})"));
        },
    );

    if let Some(p) = picked_preset {
        *epsilon_r = p.epsilon_r();
        *material_name = p.name().to_owned();
        changed = true;
    }

    (changed, search_clicked)
}

fn format_param_val(param: SearchParam, value: f64, unit: LengthUnit) -> String {
    if param.is_length() {
        unit.format(value)
    } else {
        format!("{value:.3}")
    }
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
    async fn driver_starts_paused_serves_scene_geometry_and_rebakes_to_stripline() {
        let ctx = get_test_context().await;
        let mut driver =
            TransmissionLine3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        assert!(
            !driver.status().is_running,
            "driver should start paused in design/preview mode"
        );

        let first = driver
            .scene_geometry()
            .expect("driver serves declared scene");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));

        driver.rebake(TransmissionLineConfig::stripline_50ohm_fr4());
        assert_eq!(driver.last_error, None);
        assert!(driver.status().is_running);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }

    #[pollster::test]
    async fn calculator_and_search_tabs_render_and_bind_to_draft_config() {
        use egui_kittest::{Harness, kittest::Queryable as _};
        use visualiser_ui::ui::theme;

        let ctx = get_test_context().await;
        let driver = TransmissionLine3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        let mut h = Harness::builder()
            .with_size([1280.0, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, (drv, tab): &mut (TransmissionLine3dDriver, TabId)| {
                    let mut actions = Actions::default();
                    egui::CentralPanel::default().show(ui, |ui| drv.tab_ui(*tab, ui, &mut actions));
                },
                (driver, CALCULATOR_TAB),
            );
        h.run();
        assert!(!h.state().0.is_running, "must stay paused on mount");

        // Toggle coplanar guard checkbox
        h.get_by_label("Coplanar guard").click();
        h.run();
        assert!(h.state().0.draft_config.coplanar_guard.is_some());
        h.state()
            .0
            .draft_config
            .validate()
            .expect("GCPW 3D config valid");

        // Add top soldermask via stackup editor and verify signal_layer_index remapping
        h.get_by_label("+ Top Mask").click();
        h.run();
        assert!(matches!(
            h.state().0.draft_config.stackup.layers[0].kind,
            pcb_stackup::StackupLayerKind::Dielectric {
                kind: pcb_stackup::DielectricKind::SolderMask,
                ..
            }
        ));
        assert_eq!(h.state().0.draft_config.signal_layer_index, 1);
        h.state()
            .0
            .draft_config
            .validate()
            .expect("masked 3D config valid");

        // Smoke-render Parameter Search and Measurements tabs
        h.state_mut().1 = SEARCH_TAB;
        h.run();
        h.state_mut().1 = PLOTS_TAB;
        h.run();
    }
}
