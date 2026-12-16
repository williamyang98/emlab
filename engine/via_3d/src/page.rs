//! Interactive 3D Via Designer page (`Via3dDriver` + `Via3dPage`), enabled by the `ui` feature.
//!
//! Layout mirrors `transmission_line_3d`:
//! - `Calculator` (default, starts paused): 3-column workspace (`Via Stackup` with Top `X–Y` +
//!   Side `X–Z` 2D schematic views | `Parameters` with `egui::Sides`-aligned inputs, inline `▾`
//!   dielectric preset pickers, and inline `🔍` goal-seek buttons | `Impedance` with `Z0 target`,
//!   live 2D coax / FDTD readout table, `Preview 3D`, and `Calculate`).
//! - `Parameter Search (N)`: convergence graph (FDTD + 2D coax theoretical curve + target),
//!   frequency evaluation settings, and saved per-point configs/results for inspection.
//! - `Optimiser (N)`: joint TDR fit of the microstrips and the whole via body, with the parameter
//!   ranges, a before/after TDR overlay and every run saved for inspection.
//! - `Measurements`: Port voltages, TDR (time or distance), Via `Z0(f)`, and S-parameters.
//! - Built-in `Workbench` & `Profiler` views for 3D FDTD / Geometry / Mesh inspection.

mod optimiser_tab;

use std::sync::Arc;

use ec_fdtd_3d::{grid::FieldData, probes::ProbeTicket};
use egui_extras::{Size, StripBuilder};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoint, PlotPoints};
use gpu_common::{GpuContext, GpuError, PollMode};
use pcb_stackup::LengthUnit;
use visualiser_ui::{
    app::VisualiserUi,
    driver::{SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    plot_panel::PolarPlotState,
    report::{MetricCheck, MetricStatus, PlotData, PlotSeries},
    ui::{
        self, Action, Actions, Dock, MetricRow, Palette, PlotItem, TabId, TabSpec, ViewId, ViewSpec,
        ViewportPalette, icons, theme,
    },
};

use crate::{
    FrequencyEval, Monotonicity, SearchStatus, StitchingCage, TdrRegionStats, TdrResult,
    TraceWidth, ViaAnalyticalSolve, ViaConfig, ViaResults, ViaSearchParam, ViaSearchPoint,
    ViaSearchSpec, ViaSearchTarget, ViaSimulation, ViaTopology, WeightedBinarySearch,
    build_via_fdtd_search,
    diagram::{via_side_diagram_ui, via_top_diagram_ui},
    solve_via_analytical,
};
use optimiser_tab::OptimiserState;

/// The via designer's page-specific view.
pub const VIA_DESIGN_VIEW: ViewId = ViewId("via_3d:view");
/// Full-width 3-column Via Stackup + Parameters + Impedance calculator.
pub const CALCULATOR_TAB: TabId = TabId("via_3d:calculator");
/// Parametric weighted binary search & convergence graph.
pub const SEARCH_TAB: TabId = TabId("via_3d:search");
/// Joint TDR optimiser over the microstrips and the via body.
pub const OPTIMISER_TAB: TabId = TabId("via_3d:optimiser");
/// Port voltages, TDR, `Z0(f)` and S-parameters.
pub const PLOTS_TAB: TabId = TabId("via_3d:plots");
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

struct ViaSearchFormState {
    param: ViaSearchParam,
    target: ViaSearchTarget,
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

impl ViaSearchFormState {
    fn from_config(config: &ViaConfig) -> Self {
        let target = if config.stitching.is_some() {
            ViaSearchTarget::CoaxViaZ0
        } else {
            ViaSearchTarget::TdrCoaxZ
        };
        let param = if config.stitching.is_some() {
            ViaSearchParam::CageRadius
        } else {
            ViaSearchParam::AntipadRadius
        };
        let (bound_min, bound_max) = param.default_bounds(config);
        let monotonicity = param.default_monotonicity(target);
        let cutoff_ghz = (config.core_cutoff_hz() * 1e-9).max(2.0);
        Self {
            param,
            target,
            target_value: config.port_ohms,
            tolerance: target.default_tolerance(),
            bound_min,
            bound_max,
            monotonicity,
            use_single_freq: false,
            single_freq_ghz: (0.4 * cutoff_ghz).max(1.0),
            band_lo_ghz: (0.15 * cutoff_ghz).max(0.5),
            band_hi_ghz: (0.75 * cutoff_ghz).max(1.5),
            max_iterations: 8,
        }
    }

    fn sync_with_config(&mut self, config: &ViaConfig) {
        let avail_targets = ViaSearchTarget::available_for(config);
        if !avail_targets.contains(&self.target) {
            self.target = avail_targets[0];
            self.tolerance = self.target.default_tolerance();
            self.monotonicity = self.param.default_monotonicity(self.target);
        }
        let avail_params = ViaSearchParam::available_for(config);
        if !avail_params.contains(&self.param) {
            self.param = avail_params[0];
            let (lo, hi) = self.param.default_bounds(config);
            self.bound_min = lo;
            self.bound_max = hi;
            self.monotonicity = self.param.default_monotonicity(self.target);
        }
    }

    fn select_param(&mut self, param: ViaSearchParam, config: &ViaConfig) {
        self.param = param;
        let (lo, hi) = param.default_bounds(config);
        self.bound_min = lo;
        self.bound_max = hi;
        self.monotonicity = param.default_monotonicity(self.target);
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

    fn to_spec(&self) -> ViaSearchSpec {
        let min_step = if self.param.is_length() { 5e-6 } else { 1e-3 };
        ViaSearchSpec {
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

struct ActiveViaSearch {
    base_config: ViaConfig,
    spec: ViaSearchSpec,
    engine: WeightedBinarySearch,
    current_x: f64,
}

#[derive(Clone)]
enum CachedVia2dEstimate {
    SingleEnded(Option<f64>),
    Differential(Option<rf_math::DiffCoaxAnalytics>),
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
    tdr_hovered_region: Option<usize>,
    selected_plot_index: usize,
    polar_state: PolarPlotState,
    grid_replaced: bool,
    profile_runs: bool,
    profile_session: Option<gpu_common::profiler::ProfileSession>,

    // Calculator UI state
    unit: LengthUnit,
    selected_layer: Option<usize>,
    show_numeric_diagrams: bool,
    show_advanced_params: bool,
    cached_2d_estimate: Option<(ViaConfig, CachedVia2dEstimate)>,

    // Parametric search state
    search_form: ViaSearchFormState,
    active_search: Option<ActiveViaSearch>,
    search_points: Vec<ViaSearchPoint>,
    search_status: Option<SearchStatus>,
    search_spec_snapshot: Option<ViaSearchSpec>,
    analytical_reference: Option<ViaAnalyticalSolve>,
    search_analytical_curve: Vec<[f64; 2]>,
    inspected_search_point: Option<usize>,

    optimiser: OptimiserState,
}

impl Via3dDriver {
    /// Creates a new driver initialized with the 0.1 mm 4-layer coaxial via preset, starting
    /// paused in design/preview mode.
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
        let search_form = ViaSearchFormState::from_config(&config);
        Ok(Self {
            ctx,
            active_config: config.clone(),
            draft_config: config,
            runner,
            geometry,
            overlay,
            // Start paused so users can design & inspect top/side diagrams before running FDTD.
            is_running: false,
            last_error: None,
            pending_flush_tickets: Vec::new(),
            needs_final_flush: false,
            last_readback_samples: 0,
            last_readback_step: 0,
            cached_results,
            tdr_x_distance: false,
            tdr_hovered_region: None,
            selected_plot_index: 1, // Start on Reflectometer (TDR)
            polar_state: PolarPlotState::default(),
            grid_replaced: false,
            profile_runs: true,
            profile_session: None,
            unit: LengthUnit::Mm,
            selected_layer: Some(0),
            show_numeric_diagrams: false,
            show_advanced_params: false,
            cached_2d_estimate: None,
            search_form,
            active_search: None,
            search_points: Vec::new(),
            search_status: None,
            search_spec_snapshot: None,
            analytical_reference: None,
            search_analytical_curve: Vec::new(),
            inspected_search_point: None,
            optimiser: OptimiserState::default(),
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

    /// Applies `next_config`, rebuilding and rebaking the FDTD grid and starting simulation.
    pub fn rebake(&mut self, next_config: ViaConfig) {
        self.rebake_with_run_state(next_config, true, true);
    }

    /// Rebuilds the simulation from `next_config` without starting FDTD stepping.
    pub fn rebake_paused(&mut self, next_config: ViaConfig) {
        self.rebake_with_run_state(next_config, false, true);
    }

    fn rebake_with_run_state(
        &mut self,
        next_config: ViaConfig,
        start_running: bool,
        sync_draft: bool,
    ) {
        match build_via_sim(&self.ctx, &next_config) {
            Ok(BuiltVia {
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

    /// Analytical-first (2D coax solve) → non-blocking 3D FDTD weighted binary search.
    fn trigger_param_search(&mut self, param: Option<ViaSearchParam>) {
        if let Some(p) = param {
            self.search_form.select_param(p, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let spec = self.search_form.to_spec();

        // 1. Instant 2D quasi-static coax solve + cached analytical curve for the search plot
        self.analytical_reference = solve_via_analytical(&self.draft_config, &spec);
        self.search_analytical_curve.clear();
        if matches!(
            spec.param,
            ViaSearchParam::CageRadius
                | ViaSearchParam::BarrelRadius
                | ViaSearchParam::RodRadius
                | ViaSearchParam::LayerEpsilonR(_)
        ) {
            let mut probe = self.draft_config.clone();
            let samples = 24usize;
            for i in 0..=samples {
                let t = i as f64 / samples as f64;
                let x = spec.bounds.0 + t * (spec.bounds.1 - spec.bounds.0);
                spec.param.set(&mut probe, x);
                if let Some(y) = spec.target.extract_analytical(&probe)
                    && y.is_finite()
                {
                    self.search_analytical_curve.push([x, y]);
                }
            }
        }

        // 2. Launch non-blocking 3D FDTD weighted binary search
        match build_via_fdtd_search(&self.draft_config, &spec) {
            Ok(engine) => {
                let Some(first_x) = engine.next_candidate() else {
                    self.last_error = Some("search produced no initial candidate".to_owned());
                    return;
                };
                let base_config = self.draft_config.clone();
                let mut first_cfg = base_config.clone();
                spec.param.set(&mut first_cfg, first_x);

                self.search_points.clear();
                self.search_status = Some(SearchStatus::Running);
                self.search_spec_snapshot = Some(spec.clone());
                self.clear_inspection();

                self.rebake_with_run_state(first_cfg, true, false);
                if self.last_error.is_none() {
                    self.active_search = Some(ActiveViaSearch {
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

    /// Whether a parametric search or the optimiser is driving the simulation.
    fn is_searching(&self) -> bool {
        self.active_search.is_some() || self.optimiser.is_running()
    }

    /// Shows the live run again instead of a saved search or optimiser run.
    fn clear_inspection(&mut self) {
        self.inspected_search_point = None;
        self.optimiser.inspected = None;
    }

    /// Sets the impedance target everywhere it applies: ports, automatic trace width, searches.
    fn set_target_ohms(&mut self, target: f64) {
        self.search_form.target_value = target;
        self.draft_config.port_ohms = target;
        if let TraceWidth::AutoTargetOhms(z) = &mut self.draft_config.trace_width {
            *z = target;
        }
    }

    fn stop_fdtd_search(&mut self) {
        if self.optimiser.is_running() {
            self.optimiser.stop();
            self.is_running = false;
        }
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
                "Could not extract {} from via FDTD run",
                active.spec.target.label()
            );
            self.last_error = Some(msg.clone());
            self.search_status = Some(SearchStatus::Failed(msg));
            self.is_running = false;
            return;
        };

        let status = active.engine.record(active.current_x, measured);
        let point = ViaSearchPoint {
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

        if all_drained && self.is_searching() && self.cached_results.complete {
            if self.optimiser.is_running() {
                self.advance_optimiser();
            } else {
                self.advance_search_if_ready();
            }
            updated = true;
        }

        updated || !all_drained || self.is_searching()
    }

    fn displayed_results(&self) -> &ViaResults {
        if let Some(point) = self.optimiser.inspected_point() {
            return &point.results;
        }
        if let Some(idx) = self.inspected_search_point
            && let Some(pt) = self.search_points.get(idx)
            && let Some(res) = &pt.results
        {
            return res;
        }
        &self.cached_results
    }

    fn build_plots(&self) -> Vec<PlotData> {
        let res = self.displayed_results();
        let mut plots = vec![PlotData {
            title: "Port voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", res.port_voltages.v1_trace()),
                PlotSeries::solid("V2(t)", res.port_voltages.v2_trace()),
            ],
        }];

        let tdr_plot = if let Some(tdr) = &res.tdr {
            let (x_label, main_series, ideal_series) = if self.tdr_x_distance {
                (
                    "Distance along path (mm)".to_owned(),
                    tdr.by_distance_mm.clone(),
                    tdr.ideal_profile_distance_mm.clone(),
                )
            } else {
                (
                    "Round-trip time (ps)".to_owned(),
                    tdr.by_time_ps.clone(),
                    tdr.ideal_profile.clone(),
                )
            };
            let mut series = vec![PlotSeries::solid("FDTD Z", main_series)];
            if !ideal_series.is_empty() {
                series.push(PlotSeries::dashed("Ideal sections", ideal_series));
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
                series.push(PlotSeries::dashed("Approx. (2D BEM)", flat(z2d)));
            }
            if let Some(zcf) = via_z.theory_closed_form_ohms {
                series.push(PlotSeries::dashed("Approx. (Closed form)", flat(zcf)));
            }
            plots.push(PlotData {
                title: "Via impedance Z0(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series,
            });
        }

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

        // Cached 2D coax analytical curve across bounds (computed once when search starts)
        if self.search_analytical_curve.len() >= 2 {
            let analytic_curve: Vec<[f64; 2]> = self
                .search_analytical_curve
                .iter()
                .map(|&[x, y]| [to_display_x(x), y])
                .collect();
            series.push(PlotSeries::dashed("Approx. (2D BEM)", analytic_curve));
        }

        series.push(PlotSeries::dashed(
            format!("Target ({:.2} Ω)", spec.target_value),
            vec![[x_lo, spec.target_value], [x_hi, spec.target_value]],
        ));

        let param_lbl = spec.param.label(&self.draft_config);
        let x_label = if x_unit.is_empty() {
            param_lbl
        } else {
            format!("{param_lbl} ({x_unit})")
        };

        Some(PlotData {
            title: format!("Parametric Search: {}", spec.target.label()),
            x_label,
            y_label: format!("{} (Ω)", spec.target.label()),
            series,
        })
    }

    fn build_metrics(&self) -> Vec<MetricCheck> {
        let res = self.displayed_results();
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

        if let Some(via_z) = &res.via_impedance
            && let (Some(z0), Some(theory)) = (via_z.median_z0_ohms, via_z.theory_2d_ohms)
        {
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

        if let Some(tdr) = &res.tdr {
            if let Some(coax_tdr) = tdr.coax_section_ohms {
                metrics.push(MetricCheck {
                    name: "Core TDR level".to_owned(),
                    measured: format!("{coax_tdr:.2} Ω"),
                    expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                    error: "—".to_owned(),
                    status: MetricStatus::Pass,
                });
            }
            if let (Some(lo), Some(hi)) = (tdr.z_min_ohms, tdr.z_max_ohms) {
                metrics.push(MetricCheck {
                    name: "TDR range".to_owned(),
                    measured: format!("{lo:.1} – {hi:.1} Ω"),
                    expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                    error: format!("Δ {:.1} Ω", hi - lo),
                    status: MetricStatus::Pass,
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
            self.active_search = None;
            self.optimiser.fail(&err);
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
                .hover("3D via stackup calculator, top/side 2D diagrams, and parametric FDTD search"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        let search_title = if self.search_points.is_empty() {
            "Parameter Search".to_owned()
        } else {
            format!("Parameter Search ({})", self.search_points.len())
        };
        vec![
            TabSpec::new(CALCULATOR_TAB, "Calculator", Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(SEARCH_TAB, search_title, Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(OPTIMISER_TAB, self.optimiser.tab_title(), Dock::Center)
                .in_view(VIA_DESIGN_VIEW),
            TabSpec::new(PLOTS_TAB, "Measurements", Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(LIVE_SUMMARY_TAB, "Via Run", Dock::Right),
        ]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, actions: &mut Actions) {
        match id {
            CALCULATOR_TAB => self.calculator_ui(ui, actions),
            SEARCH_TAB => self.search_tab_ui(ui),
            OPTIMISER_TAB => self.optimiser_tab_ui(ui),
            PLOTS_TAB => self.plots_ui(ui),
            LIVE_SUMMARY_TAB => self.live_summary_ui(ui),
            _ => {}
        }
    }
}

impl Via3dDriver {
    /// Full-width 3-column Calculator layout: Via Stackup (Top + Side 2D views) | Parameters | Impedance.
    fn calculator_ui(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
        self.search_form.sync_with_config(&self.draft_config);
        let mut pending_search_param: Option<ViaSearchParam> = None;

        StripBuilder::new(ui)
            .size(Size::relative(0.35).at_least(220.0))
            .size(Size::exact(8.0))
            .size(Size::relative(0.37).at_least(240.0))
            .size(Size::exact(8.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                // =====================================================================
                // COLUMN 1: VIA STACKUP (Top X–Y Diagram on top + Side X–Z Diagram below)
                // =====================================================================
                strip.cell(|ui| {
                    ui::card(ui, None, |ui| {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui::section_header(ui, "Stackup");
                            },
                            |ui| {
                                let eye = if self.show_numeric_diagrams {
                                    icons::ICON_VISIBILITY
                                } else {
                                    icons::ICON_VISIBILITY_OFF
                                };
                                if ui
                                    .button(ui::icon_text(eye, ""))
                                    .on_hover_text(if self.show_numeric_diagrams {
                                        "Showing numeric values (click for symbolic labels)"
                                    } else {
                                        "Showing symbolic labels (click for numeric values)"
                                    })
                                    .clicked()
                                {
                                    self.show_numeric_diagrams = !self.show_numeric_diagrams;
                                }
                            },
                        );
                        ui.add_space(4.0);

                        // Single-ended / Differential selector + Stitching cage toggle
                        let was_diff = self.draft_config.is_differential();
                        let mut want_diff = was_diff;
                        egui::ComboBox::from_id_salt("via_3d:topology")
                            .width(ui.available_width())
                            .selected_text(if want_diff {
                                "differential"
                            } else {
                                "single-ended"
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut want_diff, false, "single-ended");
                                ui.selectable_value(&mut want_diff, true, "differential");
                            });
                        if want_diff != was_diff {
                            let res = self.draft_config.resolution_m;
                            if want_diff {
                                let mut next = ViaConfig::diff_coax_4layer(res);
                                next.stackup = self.draft_config.stackup.clone();
                                next.barrel_radius_m = self.draft_config.barrel_radius_m;
                                if self.draft_config.stitching.is_none() {
                                    next.stitching = None;
                                }
                                self.draft_config = next;
                                self.search_form.target_value = 100.0;
                            } else {
                                let mut next = ViaConfig::coax_4layer(res);
                                next.stackup = self.draft_config.stackup.clone();
                                next.barrel_radius_m = self.draft_config.barrel_radius_m;
                                if self.draft_config.stitching.is_none() {
                                    next.stitching = None;
                                }
                                self.draft_config = next;
                                self.search_form.target_value = 50.0;
                            }
                            self.search_form.sync_with_config(&self.draft_config);
                        }
                        ui.add_space(4.0);

                        let mut has_cage = self.draft_config.stitching.is_some();
                        let cage_label = if self.draft_config.is_differential() {
                            "Two-arc ground stitching cage"
                        } else {
                            "Ground stitching via cage"
                        };
                        if ui
                            .checkbox(&mut has_cage, cage_label)
                            .on_hover_text(if self.draft_config.is_differential() {
                                "Surrounds the differential via pair with two outer cylindrical arcs of ground stitching vias (N vias per arc)"
                            } else {
                                "Surrounds the signal via barrel with a circular ring of ground stitching vias"
                            })
                            .changed()
                        {
                            self.draft_config.stitching = has_cage.then(|| {
                                if self.draft_config.is_differential() {
                                    StitchingCage {
                                        count: 4,
                                        cage_radius_m: 1.05e-3,
                                        rod_radius_m: 0.15e-3,
                                        angle_offset_rad: 0.0,
                                    }
                                } else {
                                    StitchingCage::default()
                                }
                            });
                            self.search_form.sync_with_config(&self.draft_config);
                        }
                        ui.add_space(6.0);

                        // Shared compact stackup editor + Top & Side diagrams
                        egui::ScrollArea::vertical()
                            .id_salt("via_3d:diagrams_scroll")
                            .show(ui, |ui| {
                                let table_resp = pcb_stackup::ui::compact_stackup_list_ui(
                                    ui,
                                    &mut self.draft_config.stackup,
                                    &mut self.selected_layer,
                                    None,
                                );
                                if table_resp.changed {
                                    self.search_form.sync_with_config(&self.draft_config);
                                }
                                ui.add_space(6.0);
                                via_top_diagram_ui(
                                    ui,
                                    &self.draft_config,
                                    self.unit,
                                    self.show_numeric_diagrams,
                                );
                                ui.add_space(8.0);
                                via_side_diagram_ui(
                                    ui,
                                    &self.draft_config,
                                    self.unit,
                                    self.show_numeric_diagrams,
                                );
                            });
                    });
                });

                strip.empty();

                // =====================================================================
                // COLUMN 2: PARAMETERS (2-column aligned grid + inline 🔍)
                // =====================================================================
                strip.cell(|ui| {
                    ui::card(ui, None, |ui| {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui::section_header(ui, "Parameters");
                            },
                            |ui| {
                                if ui
                                    .selectable_label(
                                        self.show_advanced_params,
                                        ui::icon_text(icons::ICON_SETTINGS, ""),
                                    )
                                    .on_hover_text("Mesh resolution & simulation settings")
                                    .clicked()
                                {
                                    self.show_advanced_params = !self.show_advanced_params;
                                }
                            },
                        );
                        ui.add_space(6.0);

                        egui::ScrollArea::vertical()
                            .id_salt("via_3d:params_scroll")
                            .show(ui, |ui| {
                                let is_searching = self.is_searching();
                                let active_search_param = self
                                    .active_search
                                    .as_ref()
                                    .map(|a| a.spec.param)
                                    .or_else(|| {
                                        self.search_spec_snapshot.as_ref().map(|s| s.param)
                                    });

                                ui.columns(2, |cols| {
                                    // --- LEFT SUB-COLUMN: Unit, Stackup Heights, Dielectrics, Feed Trace ---
                                    {
                                        let ui = &mut cols[0];
                                        ui.label(egui::RichText::new("Size Unit").strong());
                                        egui::ComboBox::from_id_salt("via_3d:size_unit")
                                            .width(ui.available_width())
                                            .selected_text(self.unit.label())
                                            .show_ui(ui, |ui| {
                                                for &u in &LengthUnit::ALL {
                                                    ui.selectable_value(&mut self.unit, u, u.label());
                                                }
                                            });
                                        ui.add_space(8.0);

                                        let diel_rows: Vec<(usize, usize, String)> = self
                                            .draft_config
                                            .stackup
                                            .layers
                                            .iter()
                                            .enumerate()
                                            .filter_map(|(idx, l)| {
                                                let di = self
                                                    .draft_config
                                                    .stackup
                                                    .dielectric_symbol_index(idx)?;
                                                Some((idx, di, l.name.clone()))
                                            })
                                            .collect();

                                        for (layer_idx, di, name) in &diel_rows {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{name} Height ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let param = ViaSearchParam::LayerThickness(*layer_idx);
                                            let (_, h_search) = param_length_row(
                                                ui,
                                                &format!("H{di}"),
                                                &mut self.draft_config.stackup.layers[*layer_idx]
                                                    .thickness_m,
                                                self.unit,
                                                0.01e-3..=6.0e-3,
                                                active_search_param == Some(param),
                                                !is_searching,
                                            );
                                            if h_search {
                                                pending_search_param = Some(param);
                                            }
                                            ui.add_space(6.0);
                                        }

                                        if !diel_rows.is_empty() {
                                            ui.label(
                                                egui::RichText::new("Dielectric Constant").strong(),
                                            );
                                            for (layer_idx, di, _) in &diel_rows {
                                                let param = ViaSearchParam::LayerEpsilonR(*layer_idx);
                                                let (mut er, mut mat_name) = match &self
                                                    .draft_config
                                                    .stackup
                                                    .layers[*layer_idx]
                                                    .kind
                                                {
                                                    pcb_stackup::StackupLayerKind::Dielectric {
                                                        epsilon_r,
                                                        material,
                                                        ..
                                                    } => (*epsilon_r, material.clone()),
                                                    _ => continue,
                                                };
                                                let (changed, er_search) = param_dielectric_er_row(
                                                    ui,
                                                    &format!("ER{di}"),
                                                    &mut er,
                                                    &mut mat_name,
                                                    active_search_param == Some(param),
                                                    !is_searching,
                                                );
                                                if changed
                                                    && let pcb_stackup::StackupLayerKind::Dielectric {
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
                                                if er_search {
                                                    pending_search_param = Some(param);
                                                }
                                                ui.add_space(4.0);
                                            }
                                        }
                                        ui.add_space(4.0);

                                        // Feed microstrip trace width (Auto Z0 or Fixed)
                                        ui.label(
                                            egui::RichText::new("Feed Trace Width")
                                                .strong(),
                                        );
                                        let was_auto = matches!(
                                            self.draft_config.trace_width,
                                            TraceWidth::AutoTargetOhms(_)
                                        );
                                        let mut is_auto = was_auto;
                                        let mut toggled = false;
                                        let mut fixed_w = self
                                            .draft_config
                                            .resolved_trace_width_m()
                                            .unwrap_or(0.75e-3);
                                        let mut fixed_changed = false;
                                        egui::Sides::new().shrink_left().show(
                                            ui,
                                            |ui| {
                                                ui.add_sized(
                                                    [36.0, 22.0],
                                                    egui::Label::new(
                                                        egui::RichText::new("W")
                                                            .weak(),
                                                    ),
                                                );
                                                let input_w = ui.available_width().max(54.0);
                                                if was_auto {
                                                    ui.add_sized(
                                                        [input_w, 22.0],
                                                        egui::Label::new(
                                                            egui::RichText::new(
                                                                self.unit.format(fixed_w),
                                                            ),
                                                        ),
                                                    );
                                                } else {
                                                    let mut d = self.unit.from_m(fixed_w);
                                                    if ui
                                                        .add_sized(
                                                            [input_w, 22.0],
                                                            egui::DragValue::new(&mut d)
                                                                .speed(
                                                                    self.unit.drag_speed_in_unit(),
                                                                )
                                                                .range(
                                                                    self.unit.from_m(0.05e-3)
                                                                        ..=self
                                                                            .unit
                                                                            .from_m(4.0e-3),
                                                                ),
                                                        )
                                                        .changed()
                                                    {
                                                        fixed_w = self.unit.to_m(d);
                                                        fixed_changed = true;
                                                    }
                                                }
                                            },
                                            |ui| {
                                                if ui
                                                    .checkbox(&mut is_auto, "Auto")
                                                    .on_hover_text(
                                                        "Solve microstrip width automatically for Z0 target",
                                                    )
                                                    .changed()
                                                {
                                                    toggled = true;
                                                }
                                            },
                                        );
                                        if toggled {
                                            self.draft_config.trace_width = if is_auto {
                                                TraceWidth::AutoTargetOhms(
                                                    self.draft_config.port_ohms,
                                                )
                                            } else {
                                                TraceWidth::FixedM(fixed_w)
                                            };
                                        } else if fixed_changed {
                                            self.draft_config.trace_width =
                                                TraceWidth::FixedM(fixed_w);
                                        }

                                        // Differential Trace Gap S (with 45° dogbone fanout)
                                        if let ViaTopology::Differential { trace_gap_m, .. } =
                                            &mut self.draft_config.topology
                                        {
                                            ui.add_space(6.0);
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Trace Gap ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            )
                                            .on_hover_text(
                                                "Edge-to-edge gap between the parallel entry/exit differential microstrips (45° dogbone fanout connects to the via pads)",
                                            );
                                            let (_, gap_search) = param_length_row(
                                                ui,
                                                "S",
                                                trace_gap_m,
                                                self.unit,
                                                0.05e-3..=2.0e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::TraceGap),
                                                !is_searching,
                                            );
                                            if gap_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::TraceGap);
                                            }
                                        }
                                    }

                                    // --- RIGHT SUB-COLUMN: Via Pitch (diff), Barrel, Pad, Antipad, Stitching Cage ---
                                    {
                                        let ui = &mut cols[1];
                                        if let ViaTopology::Differential { via_pitch_m, .. } =
                                            &mut self.draft_config.topology
                                        {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Via Pitch ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            )
                                            .on_hover_text(
                                                "Centre-to-centre spacing between the + and − differential via barrels",
                                            );
                                            let (_, p_search) = param_length_row(
                                                ui,
                                                "P",
                                                via_pitch_m,
                                                self.unit,
                                                0.4e-3..=3.5e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::ViaPitch),
                                                !is_searching,
                                            );
                                            if p_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::ViaPitch);
                                            }
                                            ui.add_space(6.0);
                                        }

                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Barrel Radius ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        let (_, rb_search) = param_length_row(
                                            ui,
                                            "Rb",
                                            &mut self.draft_config.barrel_radius_m,
                                            self.unit,
                                            0.05e-3..=1.0e-3,
                                            active_search_param
                                                == Some(ViaSearchParam::BarrelRadius),
                                            !is_searching,
                                        );
                                        if rb_search {
                                            pending_search_param =
                                                Some(ViaSearchParam::BarrelRadius);
                                        }
                                        ui.add_space(6.0);

                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Pad Diameter ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        egui::Sides::new().shrink_left().show(
                                            ui,
                                            |ui| {
                                                ui.add_sized(
                                                    [36.0, 22.0],
                                                    egui::Label::new(
                                                        egui::RichText::new("Dp")
                                                            .weak(),
                                                    ),
                                                );
                                                let mut d = self
                                                    .unit
                                                    .from_m(self.draft_config.pad_diameter_m);
                                                let input_w = ui.available_width().max(54.0);
                                                if ui
                                                    .add_sized(
                                                        [input_w, 22.0],
                                                        egui::DragValue::new(&mut d)
                                                            .speed(self.unit.drag_speed_in_unit())
                                                            .range(
                                                                self.unit.from_m(0.2e-3)
                                                                    ..=self.unit.from_m(2.5e-3),
                                                            ),
                                                    )
                                                    .changed()
                                                {
                                                    self.draft_config.pad_diameter_m =
                                                        self.unit.to_m(d);
                                                }
                                            },
                                            |_| {},
                                        );
                                        ui.add_space(6.0);

                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Antipad Radius ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        let (_, ra_search) = param_length_row(
                                            ui,
                                            "Ra",
                                            &mut self.draft_config.antipad_radius_m,
                                            self.unit,
                                            0.15e-3..=2.5e-3,
                                            active_search_param
                                                == Some(ViaSearchParam::AntipadRadius),
                                            !is_searching,
                                        );
                                        if ra_search {
                                            pending_search_param =
                                                Some(ViaSearchParam::AntipadRadius);
                                        }
                                        ui.add_space(6.0);

                                        let is_diff_cage = self.draft_config.is_differential();
                                        if let Some(cage) = &mut self.draft_config.stitching {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Cage Radius ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let (_, rc_search) = param_length_row(
                                                ui,
                                                "Rc",
                                                &mut cage.cage_radius_m,
                                                self.unit,
                                                0.3e-3..=3.0e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::CageRadius),
                                                !is_searching,
                                            );
                                            if rc_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::CageRadius);
                                            }
                                            ui.add_space(6.0);

                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Rod Radius ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let (_, rr_search) = param_length_row(
                                                ui,
                                                "Rr",
                                                &mut cage.rod_radius_m,
                                                self.unit,
                                                0.05e-3..=0.5e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::RodRadius),
                                                !is_searching,
                                            );
                                            if rr_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::RodRadius);
                                            }
                                            ui.add_space(6.0);

                                            ui.label(
                                                egui::RichText::new(if is_diff_cage {
                                                    "Stitching Vias / Arc (N)"
                                                } else {
                                                    "Stitching Vias (N)"
                                                })
                                                .strong(),
                                            )
                                            .on_hover_text(if is_diff_cage {
                                                "Number of ground stitching vias per outer cylindrical arc (total ground vias = 2 × N)"
                                            } else {
                                                "Number of evenly-spaced ground stitching vias around the circular ring"
                                            });
                                            let count_range = if is_diff_cage { 1..=12 } else { 2..=16 };
                                            let total_rods = if is_diff_cage {
                                                cage.count * 2
                                            } else {
                                                cage.count
                                            };
                                            egui::Sides::new().shrink_left().show(
                                                ui,
                                                |ui| {
                                                    ui.add_sized(
                                                        [36.0, 22.0],
                                                        egui::Label::new(
                                                            egui::RichText::new(if is_diff_cage {
                                                                "N/arc"
                                                            } else {
                                                                "N"
                                                            })
                                                            .weak(),
                                                        ),
                                                    );
                                                    let input_w = ui.available_width().max(54.0);
                                                    ui.add_sized(
                                                        [input_w, 22.0],
                                                        egui::DragValue::new(&mut cage.count)
                                                            .range(count_range),
                                                    )
                                                    .on_hover_text(if is_diff_cage {
                                                        "Vias along each of the two outer arcs (2 × N total)"
                                                    } else {
                                                        "Total stitching vias in the ring"
                                                    });
                                                },
                                                |ui| {
                                                    if is_diff_cage {
                                                        ui.label(
                                                            egui::RichText::new(format!(
                                                                "({total_rods} tot)"
                                                            ))
                                                            .weak(),
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                    }
                                });

                                // Collapsible Mesh & Solver Settings (gear button)
                                if self.show_advanced_params {
                                    ui.add_space(8.0);
                                    ui.separator();
                                    ui.strong("Mesh & Solver Settings");
                                    ui.add_space(4.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.weak("Quick resolution:");
                                        for &r in &ViaConfig::SWEEP_M {
                                            let selected =
                                                (self.draft_config.resolution_m - r).abs() < 1e-9;
                                            if ui
                                                .selectable_label(selected, self.unit.format(r))
                                                .clicked()
                                            {
                                                self.draft_config.resolution_m = r;
                                            }
                                        }
                                    });
                                    ui.add_space(4.0);
                                    egui::Grid::new("via_3d:adv_grid")
                                        .num_columns(2)
                                        .spacing([10.0, 4.0])
                                        .show(ui, |ui| {
                                            ui.label("Resolution");
                                            let mut res =
                                                self.unit.from_m(self.draft_config.resolution_m);
                                            if ui
                                                .add(
                                                    egui::DragValue::new(&mut res)
                                                        .speed(self.unit.drag_speed_in_unit() * 0.5)
                                                        .range(
                                                            self.unit.from_m(0.025e-3)
                                                                ..=self.unit.from_m(0.4e-3),
                                                        )
                                                        .suffix(format!(" {}", self.unit.label())),
                                                )
                                                .changed()
                                            {
                                                self.draft_config.resolution_m =
                                                    self.unit.to_m(res);
                                            }
                                            ui.end_row();

                                            ui.label("Pulse f_max (GHz)");
                                            let mut f_ghz = self.draft_config.f_max_hz * 1e-9;
                                            if ui
                                                .add(
                                                    egui::DragValue::new(&mut f_ghz)
                                                        .speed(1.0)
                                                        .range(5.0..=100.0),
                                                )
                                                .changed()
                                            {
                                                self.draft_config.f_max_hz = f_ghz * 1e9;
                                            }
                                            ui.end_row();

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
                    self.impedance_card_ui(ui, actions);
                });
            });

        if let Some(param) = pending_search_param {
            self.trigger_param_search(Some(param));
        }
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
        let is_searching = self.is_searching();
        let validation = self.draft_config.validate();

        ui::card(ui, None, |ui| {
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
                    } else if self.draft_config.is_differential()
                        || self.draft_config.stitching.is_some()
                    {
                        "Approx. (2D BEM)"
                    } else {
                        "FDTD Required"
                    };
                    ui::chip(ui, badge);
                },
            );
            ui.add_space(6.0);

            // Z0 / Zdiff target input (syncs port_ohms, Auto feed width, and inline 🔍 buttons!)
            ui.horizontal(|ui| {
                let target_lbl = if self.draft_config.is_differential() {
                    "Zdiff target"
                } else {
                    "Z0 target"
                };
                ui.label(egui::RichText::new(target_lbl).weak());
                let mut target = self.search_form.target_value;
                if ui
                    .add_sized(
                        [ui.available_width(), 24.0],
                        egui::DragValue::new(&mut target)
                            .speed(0.5)
                            .range(10.0..=200.0)
                            .suffix(" Ω"),
                    )
                    .changed()
                {
                    self.set_target_ohms(target);
                }
            });
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            let rows = self.build_impedance_readout_rows();
            egui::ScrollArea::vertical()
                .id_salt("via_3d:impedance_rows")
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
                    "Approx. warm-start (2D BEM): {} = {} → {:.2} Ω",
                    spec.param.label(&self.draft_config),
                    format_param_val(spec.param, ref_solve.param_value, self.unit),
                    ref_solve.target_value,
                ));
            }

            if let Err(msg) = &validation {
                ui.add_space(4.0);
                ui.colored_label(ui.visuals().error_fg_color, msg);
            }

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
                } else if let Some(run) = self.optimiser.progress_label() {
                    format!("{run} — {cur}/{tot} steps")
                } else {
                    format!("{cur} / {tot} steps ({:.0}%)", 100.0 * frac)
                };
                ui.add(egui::ProgressBar::new(frac).text(text));
            }

            ui.add_space(8.0);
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
                    self.clear_inspection();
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
            ui.add_space(4.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if ui
                    .add_enabled(
                        validation.is_ok() && !self.is_running && !is_searching,
                        egui::Button::new(ui::icon_text(
                            icons::ICON_SEARCH,
                            "Optimise Traces + Via",
                        )),
                    )
                    .on_hover_text("Tune the traces and the whole via body against the TDR curve")
                    .clicked()
                {
                    self.start_optimiser();
                    actions.push(Action::FocusTab(OPTIMISER_TAB));
                }
            });
        });
    }

    fn draft_2d_estimate(&mut self) -> CachedVia2dEstimate {
        let needs_recompute = self
            .cached_2d_estimate
            .as_ref()
            .is_none_or(|(cfg, _)| cfg != &self.draft_config);
        if needs_recompute {
            let est = if self.draft_config.is_differential() {
                CachedVia2dEstimate::Differential(
                    self.draft_config.diff_coax_2d().and_then(Result::ok),
                )
            } else {
                CachedVia2dEstimate::SingleEnded(
                    self.draft_config.coax_z0_2d().and_then(Result::ok),
                )
            };
            self.cached_2d_estimate = Some((self.draft_config.clone(), est));
        }
        self.cached_2d_estimate.as_ref().unwrap().1.clone()
    }

    fn build_impedance_readout_rows(&mut self) -> Vec<(String, String)> {
        let estimate_2d = self.draft_2d_estimate();
        let mut rows = Vec::new();
        let cfg = &self.draft_config;
        let is_diff = cfg.is_differential();
        let use_fdtd = self.cached_results.complete && self.draft_config == self.active_config;

        rows.push((
            "Via Type".to_owned(),
            match (is_diff, cfg.stitching.is_some()) {
                (false, true) => "Single-Ended Coax".to_owned(),
                (false, false) => "Single-Ended Unstitched".to_owned(),
                (true, true) => "Differential (Two-Arc Cage)".to_owned(),
                (true, false) => "Differential (Unstitched)".to_owned(),
            },
        ));

        match estimate_2d {
            CachedVia2dEstimate::Differential(Some(d)) => {
                rows.push((
                    "Approx. Via Zdiff (2D BEM)".to_owned(),
                    format!("{:.2} Ω", d.z_diff_ohms),
                ));
                if let Some(z0e) = d.z0_even_ohms {
                    rows.push((
                        "Approx. Odd / Even Z0".to_owned(),
                        format!("{:.2} / {:.2} Ω", d.z0_odd_ohms, z0e),
                    ));
                } else {
                    rows.push((
                        "Approx. Odd Mode Z0".to_owned(),
                        format!("{:.2} Ω", d.z0_odd_ohms),
                    ));
                }
                if let Some(zc) = d.z_common_ohms {
                    rows.push(("Approx. Common Mode Z".to_owned(), format!("{zc:.2} Ω")));
                }
                if let Some(k) = d.coupling_k {
                    rows.push(("Approx. Coupling k".to_owned(), format!("{:.1} %", 100.0 * k)));
                }
            }
            CachedVia2dEstimate::SingleEnded(Some(z2d)) => {
                rows.push(("Approx. Coax Z0 (2D BEM)".to_owned(), format!("{z2d:.2} Ω")));
            }
            _ => {}
        }

        if use_fdtd {
            if let Some(vz) = &self.cached_results.via_impedance
                && let Some(z0) = vz.median_z0_ohms
            {
                let lbl = if is_diff { "FDTD Via Zdiff" } else { "FDTD Via Z0" };
                rows.push((lbl.to_owned(), format!("{z0:.2} Ω")));
            }
            if let Some(tdr) = &self.cached_results.tdr {
                if let Some(c) = tdr.coax_section_ohms {
                    let lbl = if is_diff { "TDR Core Zdiff" } else { "TDR Core Z" };
                    rows.push((lbl.to_owned(), format!("{c:.2} Ω")));
                }
                if let (Some(lo), Some(hi)) = (tdr.z_min_ohms, tdr.z_max_ohms) {
                    rows.push(("TDR Min / Max".to_owned(), format!("{lo:.1} / {hi:.1} Ω")));
                }
            }
            if let Some(sp) = &self.cached_results.sparams {
                let band_ghz = (0.85 * cfg.core_cutoff_hz() * 1e-9).min(cfg.f_max_hz * 1e-9);
                let (s11_name, s21_name) = if is_diff {
                    ("Sdd11", "Sdd21")
                } else {
                    ("S11", "S21")
                };
                if let Some(s11) = sp.worst_s11_db_below(band_ghz) {
                    rows.push((
                        format!("Worst |{s11_name}| (≤{band_ghz:.0}G)"),
                        format!("{s11:.1} dB"),
                    ));
                }
                if let Some(s21) = sp.worst_s21_db_below(band_ghz) {
                    rows.push((
                        format!("Min |{s21_name}| (≤{band_ghz:.0}G)"),
                        format!("{s21:.2} dB"),
                    ));
                }
            }
            if let Some(tail) = self.cached_results.tail_pct_of_peak {
                rows.push(("Ring-Down Tail".to_owned(), format!("{tail:.2} %")));
            }
        }

        if is_diff {
            if let Some(Ok(cm)) = cfg.coupled_microstrip_analytics() {
                rows.push((
                    "Approx. Feed Pair Zdiff".to_owned(),
                    format!("{:.2} Ω", cm.z_diff_ohms),
                ));
            }
            if let Ok(dx) = cfg.dogbone_dx_m() {
                rows.push((
                    "Dogbone Fanout".to_owned(),
                    if dx > 1e-9 {
                        format!("45° ({})", self.unit.format(dx))
                    } else {
                        "Straight".to_owned()
                    },
                ));
            }
        } else if let Ok(ms) = cfg.microstrip_analytics() {
            rows.push((
                "Approx. Feed Microstrip Z0".to_owned(),
                format!("{:.2} Ω", ms.z0_ohms),
            ));
        }
        if let Ok(w) = cfg.resolved_trace_width_m() {
            rows.push(("Feed Trace Width".to_owned(), self.unit.format(w)));
        }
        rows.push((
            "Core Cavity Cutoff".to_owned(),
            format!("{:.1} GHz", cfg.core_cutoff_hz() * 1e-9),
        ));
        rows.push((
            "Mesh Density".to_owned(),
            format!("{:.1} cells / Ø", cfg.cells_across_barrel()),
        ));

        rows
    }

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        self.search_form.sync_with_config(&self.draft_config);
        let is_searching = self.is_searching();

        egui::ScrollArea::vertical()
            .id_salt("via_3d:search_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Weighted Binary Parametric Search"), |ui| {
                    ui.add_enabled_ui(!is_searching, |ui| {
                        egui::Grid::new("via_3d:search_form")
                            .num_columns(4)
                            .spacing([12.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Target metric");
                                let targets = ViaSearchTarget::available_for(&self.draft_config);
                                egui::ComboBox::from_id_salt("via_3d:search_target")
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
                                                self.search_form.tolerance = t.default_tolerance();
                                                self.search_form.monotonicity =
                                                    self.search_form.param.default_monotonicity(t);
                                            }
                                        }
                                    });

                                ui.label("Target value");
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.target_value)
                                            .speed(0.5)
                                            .suffix(" Ω"),
                                    );
                                    ui.label("±");
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.tolerance)
                                            .speed(0.05)
                                            .range(0.05..=20.0)
                                            .suffix(" Ω"),
                                    );
                                });
                                ui.end_row();

                                ui.label("Search parameter");
                                let params = ViaSearchParam::available_for(&self.draft_config);
                                egui::ComboBox::from_id_salt("via_3d:search_param")
                                    .selected_text(self.search_form.param.label(&self.draft_config))
                                    .show_ui(ui, |ui| {
                                        for p in params {
                                            if ui
                                                .selectable_value(
                                                    &mut self.search_form.param,
                                                    p,
                                                    p.label(&self.draft_config),
                                                )
                                                .changed()
                                            {
                                                self.search_form
                                                    .select_param(p, &self.draft_config);
                                            }
                                        }
                                    });

                                ui.label("Monotonicity");
                                egui::ComboBox::from_id_salt("via_3d:search_mono")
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
                                            .speed(0.2)
                                            .range(0.1..=100.0)
                                            .suffix(" GHz"),
                                    );
                                } else {
                                    ui.label("Band (GHz)");
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.band_lo_ghz)
                                                .speed(0.2)
                                                .range(0.1..=100.0),
                                        );
                                        ui.label("–");
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.band_hi_ghz)
                                                .speed(0.2)
                                                .range(0.1..=100.0)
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
                                        "Search (2D + FDTD)",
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
                            "Approx. warm-start (2D BEM): {} = {} → {:.2} Ω",
                            spec.param.label(&self.draft_config),
                            format_param_val(spec.param, ref_solve.param_value, self.unit),
                            ref_solve.target_value,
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
                                            "Converged at #{}: {} = {} → {:.2} Ω (Δ {:+.2})",
                                            pt.iteration,
                                            spec.param.label(&self.draft_config),
                                            format_param_val(spec.param, pt.param_value, self.unit),
                                            pt.measured_value,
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
                                            "Stopped at budget — best #{}: {} = {} → {:.2} Ω (Δ {:+.2})",
                                            pt.iteration,
                                            spec.param.label(&self.draft_config),
                                            format_param_val(spec.param, pt.param_value, self.unit),
                                            pt.measured_value,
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
                                ui::cartesian_plot(ui, "via_3d_search_plot", &plot);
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
                        egui::Grid::new("via_3d:search_points_table")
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
                                    ui.label(format!("{:.2} Ω", pt.measured_value));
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
                        self.clear_inspection();
                        self.inspected_search_point = Some(i);
                    }
                    if let Some(i) = apply_idx
                        && let Some(pt) = self.search_points.get(i)
                    {
                        self.draft_config = pt.config.clone();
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
                                        "{} = {}  |  {} = {:.2} Ω  |  Resolution: {}",
                                        spec.param.label(&self.draft_config),
                                        format_param_val(spec.param, pt.param_value, self.unit),
                                        spec.target.label(),
                                        pt.measured_value,
                                        self.unit.format(pt.config.resolution_m),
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
                                    "Switch to the Measurements tab to inspect this point's full TDR, Via Z0(f), and S-parameters.",
                                );
                            },
                        );
                    }
                }
            });
    }

    fn plots_ui(&mut self, ui: &mut egui::Ui) {
        let inspecting = match (self.optimiser.inspected, self.inspected_search_point) {
            (Some(i), _) if self.optimiser.inspected_point().is_some() => {
                Some(format!("Inspecting Optimiser Run {}", i + 1))
            }
            (_, Some(i)) => self
                .search_points
                .get(i)
                .map(|pt| format!("Inspecting Search Point #{}", pt.iteration)),
            _ => None,
        };
        if let Some(label) = inspecting {
            ui.horizontal(|ui| {
                ui::chip(ui, label);
                if ui.small_button("Return to Live Run").clicked() {
                    self.clear_inspection();
                }
            });
            ui.add_space(4.0);
        }

        let plots = self.build_plots();
        let items: Vec<PlotItem<'_>> = plots.iter().map(PlotItem::Cartesian).collect();
        if self.selected_plot_index >= items.len() {
            self.selected_plot_index = 0;
        }

        ui::tab_bar(ui, |ui| {
            ui::tab_strip(
                ui,
                ("via_3d_plots", "tab_strip"),
                items.iter().map(PlotItem::title),
                &mut self.selected_plot_index,
                true,
            );
        });

        if self.selected_plot_index == 1 {
            let tdr = self.displayed_results().tdr.clone();
            self.tdr_view_ui(ui, tdr.as_ref());
        } else {
            ui::plot_view(
                ui,
                "via_3d_plots",
                items[self.selected_plot_index],
                &mut self.polar_state,
            );
        }
    }

    fn tdr_view_ui(&mut self, ui: &mut egui::Ui, tdr: Option<&TdrResult>) {
        ui.horizontal(|ui| {
            ui.label("TDR X-axis:");
            ui.selectable_value(&mut self.tdr_x_distance, false, "Round-trip time (ps)");
            ui.selectable_value(&mut self.tdr_x_distance, true, "Distance along path (mm)");
        });
        ui.add_space(4.0);

        let Some(tdr) = tdr else {
            ui.centered_and_justified(|ui| {
                ui.weak("Click Calculate in the Calculator tab to populate measurements.");
            });
            return;
        };

        let by_distance = self.tdr_x_distance;
        let (x_label, main_series, ideal_series) = if by_distance {
            (
                "Distance along path (mm)",
                &tdr.by_distance_mm,
                &tdr.ideal_profile_distance_mm,
            )
        } else {
            (
                "Round-trip time (ps)",
                &tdr.by_time_ps,
                &tdr.ideal_profile,
            )
        };

        let dark = ui.visuals().dark_mode;
        let pal = Palette::of_ui(ui);
        let vp = ViewportPalette::of_ui(ui);
        let prev_table_hover = self.tdr_hovered_region;
        let mut plot_hovered_region: Option<usize> = None;
        let mut table_hovered_region: Option<usize> = None;

        StripBuilder::new(ui)
            .size(Size::remainder().at_least(300.0))
            .size(Size::exact(8.0))
            .size(Size::exact(410.0))
            .clip(true)
            .horizontal(|mut strip| {
                // Left: TDR plot with shaded physical regions
                strip.cell(|ui| {
                    let plot_resp = Plot::new(("via_3d_plots", "Reflectometer (TDR)", by_distance))
                        .legend(Legend::default())
                        .x_axis_label(x_label)
                        .y_axis_label("Z (Ω)")
                        .height(ui.available_height().max(160.0))
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new("FDTD Z", PlotPoints::from(main_series.clone()))
                                    .width(1.9)
                                    .color(theme::series(0, dark)),
                            );
                            if !ideal_series.is_empty() {
                                plot_ui.line(
                                    Line::new(
                                        "Ideal sections",
                                        PlotPoints::from(ideal_series.clone()),
                                    )
                                    .width(1.6)
                                    .style(LineStyle::dashed_dense())
                                    .color(theme::series(1, dark)),
                                );
                            }
                            plot_ui.pointer_coordinate()
                        });

                    if let Some(ptr) = plot_resp.inner {
                        for (idx, reg) in tdr.regions.iter().enumerate() {
                            let (x0, x1) = reg.x_range(by_distance);
                            if ptr.x >= x0 && ptr.x <= x1 {
                                plot_hovered_region = Some(idx);
                                break;
                            }
                        }
                    }

                    let active_region = plot_hovered_region.or(prev_table_hover);
                    let transform = plot_resp.transform;
                    let frame = *transform.frame();
                    let painter = ui.painter_at(frame);
                    let label_font = egui::FontId::proportional(10.5);

                    for (idx, reg) in tdr.regions.iter().enumerate() {
                        let (x0, x1) = reg.x_range(by_distance);
                        let sx0 = transform.position_from_point(&PlotPoint::new(x0, 0.0)).x;
                        let sx1 = transform.position_from_point(&PlotPoint::new(x1, 0.0)).x;
                        let left = sx0.min(sx1).max(frame.left());
                        let right = sx0.max(sx1).min(frame.right());
                        if right <= left {
                            continue;
                        }

                        let base_col = tdr_region_color(idx, dark);
                        let is_active = active_region == Some(idx);
                        let fill_alpha = match (is_active, dark) {
                            (true, true) => 68,
                            (true, false) => 56,
                            (false, true) => 26,
                            (false, false) => 22,
                        };
                        let band = egui::Rect::from_min_max(
                            egui::pos2(left, frame.top()),
                            egui::pos2(right, frame.bottom()),
                        );
                        painter.rect_filled(band, 0.0, ui::with_alpha(base_col, fill_alpha));

                        // Subtle boundary hairlines
                        let border_alpha = if is_active { 150 } else { 65 };
                        let border_stroke =
                            egui::Stroke::new(1.0, ui::with_alpha(base_col, border_alpha));
                        if sx0 >= frame.left() && sx0 <= frame.right() {
                            painter.line_segment(
                                [egui::pos2(sx0, frame.top()), egui::pos2(sx0, frame.bottom())],
                                border_stroke,
                            );
                        }
                        if sx1 >= frame.left() && sx1 <= frame.right() {
                            painter.line_segment(
                                [egui::pos2(sx1, frame.top()), egui::pos2(sx1, frame.bottom())],
                                border_stroke,
                            );
                        }

                        // Highlight top accent bar when active
                        if is_active {
                            let bar = egui::Rect::from_min_max(
                                egui::pos2(left, frame.top()),
                                egui::pos2(right, frame.top() + 3.0),
                            );
                            painter.rect_filled(bar, 0.0, ui::with_alpha(base_col, 220));
                        }

                        // Section label near top of shaded band
                        let width_px = right - left;
                        if width_px >= 34.0 {
                            let label = if width_px >= 98.0 {
                                reg.name
                            } else {
                                tdr_region_short_name(idx)
                            };
                            let text_col = if is_active {
                                vp.text
                            } else {
                                vp.text_muted
                            };
                            painter.text(
                                egui::pos2(0.5 * (left + right), frame.top() + 8.0),
                                egui::Align2::CENTER_TOP,
                                label,
                                label_font.clone(),
                                text_col,
                            );
                        }
                    }

                    // Floating stats callout when hovering a region on the plot
                    if let Some(idx) = plot_hovered_region
                        && let Some(reg) = tdr.regions.get(idx)
                    {
                        paint_tdr_region_callout(
                            &painter,
                            frame,
                            reg,
                            tdr_region_color(idx, dark),
                            by_distance,
                            vp,
                        );
                    }
                });

                strip.empty();

                // Right: Adjacent per-region impedance statistics table
                strip.cell(|ui| {
                    ui::card(ui, Some("Section Impedance (Ω)"), |ui| {
                        let active_region = plot_hovered_region.or(prev_table_hover);
                        egui::ScrollArea::vertical()
                            .id_salt("via_3d:tdr_regions_table")
                            .show(ui, |ui| {
                                tdr_stats_header_row(ui, by_distance);
                                ui.separator();
                                for (idx, reg) in tdr.regions.iter().enumerate() {
                                    let is_active = active_region == Some(idx);
                                    let hovered = tdr_stats_row(
                                        ui,
                                        reg,
                                        by_distance,
                                        Some(tdr_region_color(idx, dark)),
                                        is_active,
                                        idx % 2 == 1,
                                        pal,
                                    );
                                    if hovered {
                                        table_hovered_region = Some(idx);
                                    }
                                }
                                if let Some(overall) = &tdr.overall_stats {
                                    ui.add_space(4.0);
                                    ui.separator();
                                    ui.add_space(2.0);
                                    tdr_stats_row(
                                        ui,
                                        overall,
                                        by_distance,
                                        None,
                                        false,
                                        false,
                                        pal,
                                    );
                                }
                                ui.add_space(6.0);
                                ui.weak("Hover a section or row to highlight its TDR window.");
                            });
                    });
                });
            });

        if table_hovered_region != prev_table_hover {
            self.tdr_hovered_region = table_hovered_region;
            ui.ctx().request_repaint();
        }
    }

    fn live_summary_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("via_3d:live_summary_scroll")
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
                let m = self.runner.mesh_summary();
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
                    "via_3d_live_metrics",
                    "Metric",
                    metrics.iter().map(MetricRow::from),
                );
            });
    }
}

fn param_length_row(
    ui: &mut egui::Ui,
    symbol: &str,
    value_m: &mut f64,
    unit: LengthUnit,
    range_m: std::ops::RangeInclusive<f64>,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    pcb_stackup::ui::param_length_row(
        ui,
        symbol,
        value_m,
        unit,
        range_m,
        is_active_search,
        search_enabled,
        None,
    )
}

fn param_dielectric_er_row(
    ui: &mut egui::Ui,
    symbol: &str,
    epsilon_r: &mut f32,
    material_name: &mut String,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    pcb_stackup::ui::param_dielectric_er_row(
        ui,
        symbol,
        epsilon_r,
        material_name,
        is_active_search,
        search_enabled,
        None,
    )
}

fn format_param_val(param: ViaSearchParam, value: f64, unit: LengthUnit) -> String {
    if param.is_length() {
        unit.format(value)
    } else {
        format!("{value:.3}")
    }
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

/// Theme-aware colour for each of the 5 physical TDR sections:
/// 0: Entry microstrip, 1: Top transition, 2: Via core, 3: Bottom transition, 4: Exit microstrip.
fn tdr_region_color(idx: usize, dark: bool) -> egui::Color32 {
    if dark {
        match idx {
            0 => egui::Color32::from_rgb(96, 165, 250),  // sky blue (entry microstrip)
            1 => egui::Color32::from_rgb(251, 191, 36),  // amber (top transition)
            2 => egui::Color32::from_rgb(52, 211, 153),  // emerald (via core)
            3 => egui::Color32::from_rgb(244, 114, 182), // rose/pink (bottom transition)
            _ => egui::Color32::from_rgb(167, 139, 250), // violet (exit microstrip)
        }
    } else {
        match idx {
            0 => egui::Color32::from_rgb(37, 99, 235),   // blue
            1 => egui::Color32::from_rgb(217, 119, 6),   // amber
            2 => egui::Color32::from_rgb(5, 150, 105),   // emerald
            3 => egui::Color32::from_rgb(219, 39, 119),  // pink
            _ => egui::Color32::from_rgb(124, 58, 237),  // violet
        }
    }
}

fn tdr_region_short_name(idx: usize) -> &'static str {
    match idx {
        0 => "Entry",
        1 => "Top",
        2 => "Core",
        3 => "Bot",
        _ => "Exit",
    }
}

fn paint_tdr_region_callout(
    painter: &egui::Painter,
    frame: egui::Rect,
    reg: &TdrRegionStats,
    color: egui::Color32,
    by_distance: bool,
    vp: &ViewportPalette,
) {
    if frame.width() < 210.0 || frame.height() < 90.0 {
        return;
    }
    let plate_w = 212.0;
    let plate_h = 62.0;
    let plate_rect = egui::Rect::from_min_size(
        egui::pos2(frame.right() - plate_w - 8.0, frame.bottom() - plate_h - 8.0),
        egui::vec2(plate_w, plate_h),
    );
    painter.rect_filled(plate_rect, 6.0, vp.plate);
    painter.rect_stroke(
        plate_rect,
        6.0,
        egui::Stroke::new(1.0, vp.plate_border),
        egui::StrokeKind::Inside,
    );

    let title_font = egui::FontId::proportional(11.0);
    let body_font = egui::FontId::monospace(10.0);

    // Colour dot + region name
    let dot_center = egui::pos2(plate_rect.left() + 12.0, plate_rect.top() + 13.0);
    painter.circle_filled(dot_center, 4.0, color);
    painter.text(
        egui::pos2(plate_rect.left() + 21.0, plate_rect.top() + 7.0),
        egui::Align2::LEFT_TOP,
        reg.name,
        title_font,
        vp.text,
    );

    // Span label (right-aligned on title row)
    let span = if by_distance {
        format!("{:.2}–{:.2} mm", reg.d_start_mm, reg.d_end_mm)
    } else {
        format!("{:.0}–{:.0} ps", reg.t_start_ps, reg.t_end_ps)
    };
    painter.text(
        egui::pos2(plate_rect.right() - 8.0, plate_rect.top() + 8.0),
        egui::Align2::RIGHT_TOP,
        span,
        body_font.clone(),
        vp.text_muted,
    );

    // Min / Mean / Max / Std readout
    let line1 = format!("Min {:>5.1} Ω   Max {:>5.1} Ω", reg.min_ohms, reg.max_ohms);
    let line2 = format!("Mean {:>4.1} Ω   Std {:>5.2} Ω", reg.mean_ohms, reg.std_ohms);
    painter.text(
        egui::pos2(plate_rect.left() + 10.0, plate_rect.top() + 26.0),
        egui::Align2::LEFT_TOP,
        line1,
        body_font.clone(),
        vp.text,
    );
    painter.text(
        egui::pos2(plate_rect.left() + 10.0, plate_rect.top() + 42.0),
        egui::Align2::LEFT_TOP,
        line2,
        body_font,
        vp.text,
    );
}

const TDR_COL_NAME: f32 = 118.0;
const TDR_COL_SPAN: f32 = 58.0;
const TDR_COL_NUM: f32 = 44.0;
const TDR_ROW_HEIGHT: f32 = 16.0;

fn tdr_stats_header_row(ui: &mut egui::Ui, by_distance: bool) {
    let span_header = if by_distance { "Len (mm)" } else { "Δt (ps)" };
    egui::Frame::new()
        .inner_margin(egui::Margin::symmetric(4, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.allocate_ui_with_layout(
                    egui::vec2(TDR_COL_NAME, TDR_ROW_HEIGHT),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_width(TDR_COL_NAME);
                        ui.strong("Section");
                    },
                );
                for (width, col) in [
                    (TDR_COL_SPAN, span_header),
                    (TDR_COL_NUM, "Min"),
                    (TDR_COL_NUM, "Mean"),
                    (TDR_COL_NUM, "Max"),
                    (TDR_COL_NUM, "Std"),
                ] {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, TDR_ROW_HEIGHT),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_width(width);
                            ui.strong(col);
                        },
                    );
                }
            });
        });
}

fn tdr_stats_row(
    ui: &mut egui::Ui,
    reg: &TdrRegionStats,
    by_distance: bool,
    swatch: Option<egui::Color32>,
    highlighted: bool,
    striped: bool,
    pal: &Palette,
) -> bool {
    let fill = if highlighted {
        pal.selection
    } else if striped {
        pal.stripe
    } else {
        egui::Color32::TRANSPARENT
    };
    let span_val = if by_distance {
        format!("{:.2}", (reg.d_end_mm - reg.d_start_mm).max(0.0))
    } else {
        format!("{:.1}", (reg.t_end_ps - reg.t_start_ps).max(0.0))
    };
    let resp = egui::Frame::new()
        .fill(fill)
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(4, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.allocate_ui_with_layout(
                    egui::vec2(TDR_COL_NAME, TDR_ROW_HEIGHT),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_width(TDR_COL_NAME);
                        if let Some(col) = swatch {
                            let (r, _) =
                                ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                            ui.painter().rect_filled(r, 2.0, col);
                        }
                        let text = if swatch.is_none() {
                            egui::RichText::new(reg.name).strong()
                        } else {
                            egui::RichText::new(reg.name)
                        };
                        ui.add(egui::Label::new(text).truncate());
                    },
                );
                let cells = [
                    (TDR_COL_SPAN, span_val),
                    (TDR_COL_NUM, format!("{:.1}", reg.min_ohms)),
                    (TDR_COL_NUM, format!("{:.1}", reg.mean_ohms)),
                    (TDR_COL_NUM, format!("{:.1}", reg.max_ohms)),
                    (TDR_COL_NUM, format!("{:.2}", reg.std_ohms)),
                ];
                for (width, val) in cells {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, TDR_ROW_HEIGHT),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_width(width);
                            ui.label(egui::RichText::new(val).monospace().size(11.0));
                        },
                    );
                }
            });
        })
        .response;
    resp.hovered() || ui.rect_contains_pointer(resp.rect)
}

#[cfg(test)]
mod tests {
    use gpu_common::tests::get_test_context;

    use super::*;

    #[pollster::test]
    async fn driver_starts_paused_serves_scene_geometry_and_rebakes() {
        let ctx = get_test_context().await;
        let mut driver = Via3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        assert!(
            !driver.status().is_running,
            "via driver should start paused in design/preview mode"
        );

        let first = driver
            .scene_geometry()
            .expect("via driver serves its declared scene");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));

        let mut next = driver.active_config().clone();
        next.stitching = None;
        driver.rebake(next);
        assert_eq!(driver.last_error, None);
        assert!(driver.status().is_running);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }

    #[pollster::test]
    async fn calculator_and_search_tabs_render_cache_2d_bem_and_bind_to_draft_config() {
        use egui_kittest::{Harness, kittest::Queryable as _};
        use visualiser_ui::ui::theme;

        let ctx = get_test_context().await;
        let driver = Via3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        let mut h = Harness::builder()
            .with_size([1280.0, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, (drv, tab): &mut (Via3dDriver, TabId)| {
                    let mut actions = Actions::default();
                    egui::CentralPanel::default().show(ui, |ui| drv.tab_ui(*tab, ui, &mut actions));
                },
                (driver, CALCULATOR_TAB),
            );
        h.run();
        assert!(!h.state().0.is_running, "must stay paused on mount");
        assert!(
            h.state().0.cached_2d_estimate.is_some(),
            "2D BEM estimate should be cached after first Calculator render"
        );

        // Toggle ground stitching cage off via checkbox
        h.get_by_label("Ground stitching via cage").click();
        h.run();
        assert!(h.state().0.draft_config.stitching.is_none());
        h.state()
            .0
            .draft_config
            .validate()
            .expect("unstitched via 3D config valid");

        // Smoke-render Parameter Search and Measurements tabs
        h.state_mut().1 = SEARCH_TAB;
        h.run();
        h.state_mut().1 = OPTIMISER_TAB;
        h.run();
        h.state_mut().1 = PLOTS_TAB;
        h.run();
    }

    #[pollster::test]
    async fn optimiser_drives_the_live_simulation_and_adopts_the_best_design() {
        let ctx = get_test_context().await;
        // Coarsest mesh, short record, no cage (so no 2D core solves, slow in debug builds) and
        // four runs: this checks the run loop, not the fit.
        let config = ViaConfig {
            duration_s: 0.4e-9,
            stitching: None,
            ..ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0])
        };
        let mut driver =
            Via3dDriver::with_config(ctx.device.clone(), ctx.queue.clone(), config.clone())
                .unwrap();
        driver.optimiser.confirm = false;
        driver.optimiser.max_runs = 4;
        driver.start_optimiser();
        assert!(driver.is_searching() && driver.is_running);
        assert_eq!(driver.draft_config, config, "the draft waits for the result");

        let started = std::time::Instant::now();
        while driver.optimiser.is_running() {
            assert!(started.elapsed().as_secs() < 600, "optimiser did not finish");
            if driver.is_running {
                driver.step(1000);
            }
            driver.poll();
        }
        assert_eq!(driver.last_error, None);
        assert!(!driver.is_running);
        let points = driver.optimiser.points();
        assert_eq!(points.len(), 4);
        let best = driver.optimiser.inspected_point().expect("best is inspected");
        assert!(best.metrics.score_ohms < points[0].metrics.score_ohms);
        assert_eq!(driver.draft_config, best.config);
        assert_eq!(*driver.displayed_results(), best.results);

        driver.start_optimiser();
        driver.stop_fdtd_search();
        assert!(!driver.is_searching() && !driver.is_running);
    }
}
