//! Interactive validation-scenario driver with one-click "Run All Tests" suite execution,
//! pass/fail overview dashboard, live `egui_plot` charts, error metrics, setup inspection,
//! and parameter editing (desktop and WASM compatible).

use std::sync::Arc;

use cgmath::Vector3;
use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket,
    cpml::{PmlConfig, PmlFaceThickness},
    grid::FieldData,
    probes::ProbeTicket,
};
use ec_fdtd_scenarios::{
    BuiltScenario, LoadTerminationKind, ScenarioConfig, ScenarioId,
    cases::{
        coupled_microstrip::{CoupledExcitationMode, CoupledMicrostripSpec},
        cpml_line::{CpmlLinePulse, CpmlLineSpec},
        lumped_circuits::{LumpedLcSpec, LumpedRcSpec},
        lumped_load::LumpedLoadSpec,
        microstrip_z0::MicrostripSpec,
        patch_antenna::PatchAntennaSpec,
        slot_antenna::SlotAntennaSpec,
        phased_array::{ArrayTaper, PhasedArraySpec},
        planar_phased_array::PlanarPhasedArraySpec,
        stepped_sparams::SteppedMicrostripSpec,
        terminated_line::{LineMeshKind, MeshConvergencePoint, TerminatedLineSpec},
    },
    report::{MetricStatus, PolarPlotData, RadiationPattern3D, ScenarioReport},
    setups::{DifferentialPairConfig, DipoleConfig, MicrostripBoard, SingleEndedPairConfig},
};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

use crate::mesh_comparison::{self, MeshChart, MeshRow};
use gpu_common::{GpuContext, PollMode, primitives::Axis3D};

use visualiser_ui::{
    driver::{DriverStatus, SimulationDriver},
    geometry_inspector::SceneGeometry,
    lobe_viewer::RadiationPattern3DData,
    overlays::{OverlayVisibility, SceneOverlay, render_overlays_widget},
    plot_panel::{PolarPlotState, UiPolarPlotData, UiPolarSeries, render_polar_plot},
};

const SUITE_MIN_STEPS_PER_FRAME: usize = 64;
/// Minimum FDTD step before live periodic NTFF lobe/polar refreshes begin.
const LIVE_NTFF_MIN_STEP: usize = 64;
/// Re-evaluate NTFF radiation patterns at least every N FDTD steps during interactive playback.
const LIVE_NTFF_STEP_INTERVAL: usize = 64;
/// Throttle live NTFF re-evaluations to at most once every N UI frames so fast grids stay smooth.
const LIVE_NTFF_FRAME_INTERVAL: usize = 12;

/// Execution state for one scenario inside the validation suite dashboard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ScenarioRunState {
    #[default]
    NotRun,
    Queued,
    Running {
        current_step: usize,
        target_steps: usize,
    },
    Passed,
    Failed,
    Error(String),
}

/// Cached run status and latest evaluated [`ScenarioReport`] for one built-in scenario.
#[derive(Clone, Debug)]
pub struct ScenarioRunRecord {
    pub id: ScenarioId,
    pub state: ScenarioRunState,
    pub steps_completed: usize,
    pub target_steps: usize,
    pub report: Option<ScenarioReport>,
    pub polar_plots: Vec<PolarPlotData>,
    pub radiation_pattern: Option<RadiationPattern3D>,
    /// What a mesh-convergence scenario measured, for comparing meshes.
    pub mesh_convergence: Option<MeshConvergencePoint>,
}

impl ScenarioRunRecord {
    fn new(id: ScenarioId) -> Self {
        Self {
            id,
            state: ScenarioRunState::NotRun,
            steps_completed: 0,
            target_steps: 0,
            report: None,
            polar_plots: Vec::new(),
            radiation_pattern: None,
            mesh_convergence: None,
        }
    }

    pub fn passed_metrics(&self) -> usize {
        self.report.as_ref().map_or(0, |r| {
            r.metrics
                .iter()
                .filter(|m| m.status == MetricStatus::Pass)
                .count()
        })
    }

    pub fn total_metrics(&self) -> usize {
        self.report.as_ref().map_or(0, |r| r.metrics.len())
    }
}

/// Aggregate pass/fail counts across all scenarios in [`ScenarioId::ALL`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuiteSummary {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub running: usize,
    pub queued: usize,
    pub not_run: usize,
}

impl SuiteSummary {
    pub fn completed(&self) -> usize {
        self.passed + self.failed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelViewMode {
    SuiteOverview,
    FocusedTest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuiteFilter {
    All,
    Failed,
    Passed,
    NotRun,
}

struct SuiteRunner {
    queue: Vec<ScenarioId>,
    current_pos: usize,
    awaiting_final_readback: bool,
}

impl SuiteRunner {
    fn current_id(&self) -> Option<ScenarioId> {
        self.queue.get(self.current_pos).copied()
    }
}

fn scenario_index(id: ScenarioId) -> usize {
    ScenarioId::ALL
        .iter()
        .position(|&candidate| candidate == id)
        .expect("ScenarioId must exist in ScenarioId::ALL")
}

/// Built-in validation workbench driver running any [`ec_fdtd_scenarios::ScenarioId`] — or the
/// entire suite in one click — with live 3D/2D field visualization, non-blocking probe readback,
/// `egui_plot` waveforms/RF plots, setup info, editable parameters, and pass/fail summaries.
pub struct ScenarioDriver {
    ctx: GpuContext,
    selected_id: ScenarioId,
    draft_config: ScenarioConfig,
    active_config: ScenarioConfig,
    built: BuiltScenario,
    is_running: bool,
    auto_stop_at_target: bool,
    last_error: Option<String>,
    pending_flush_tickets: Vec<ProbeTicket<f32>>,
    pending_ntff_tickets: Vec<Option<FarFieldTicket>>,
    pending_ntff_results: Vec<Option<FarFieldResult>>,
    needs_final_flush: bool,
    last_report: ScenarioReport,
    last_polar_plots: Vec<PolarPlotData>,
    last_radiation_pattern: Option<RadiationPattern3D>,
    polar_plot_state: PolarPlotState,
    last_readback_step: usize,
    last_readback_samples: usize,
    last_ntff_eval_step: usize,
    live_ntff_frame_counter: usize,
    selected_plot_idx: usize,
    /// The bottom panel shows the mesh comparison instead of a plot (mesh scenarios only).
    mesh_tab: bool,
    mesh_chart: MeshChart,
    grid_rebind_needed: bool,
    records: Vec<ScenarioRunRecord>,
    suite_runner: Option<SuiteRunner>,
    panel_mode: PanelViewMode,
    suite_filter: SuiteFilter,
    overlay: SceneOverlay,
    overlay_visibility: OverlayVisibility,
    /// The active config's declared scene, compiled on first request.
    scene_geometry: Option<(ScenarioConfig, Option<Arc<SceneGeometry>>)>,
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
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let built = config.build(ctx.clone())?;
        let target_steps = built.target_steps();
        let last_report = built.evaluate();
        let last_polar_plots = built.polar_plots();
        let last_radiation_pattern = built.radiation_pattern_3d();
        let overlay = SceneOverlay::from_simulation(&built.sim);
        let mut records: Vec<ScenarioRunRecord> = ScenarioId::ALL
            .iter()
            .map(|&id| ScenarioRunRecord::new(id))
            .collect();
        records[scenario_index(scenario_id)].target_steps = target_steps;

        Ok(Self {
            ctx,
            selected_id: scenario_id,
            draft_config: config.clone(),
            active_config: config,
            built,
            is_running: false,
            auto_stop_at_target: true,
            last_error: None,
            pending_flush_tickets: Vec::new(),
            pending_ntff_tickets: Vec::new(),
            pending_ntff_results: Vec::new(),
            needs_final_flush: false,
            last_report,
            last_polar_plots,
            last_radiation_pattern,
            polar_plot_state: PolarPlotState::default(),
            last_readback_step: 0,
            last_readback_samples: 0,
            last_ntff_eval_step: 0,
            live_ntff_frame_counter: 0,
            selected_plot_idx: 0,
            mesh_tab: false,
            mesh_chart: MeshChart::default(),
            grid_rebind_needed: false,
            records,
            suite_runner: None,
            panel_mode: PanelViewMode::SuiteOverview,
            suite_filter: SuiteFilter::All,
            overlay,
            overlay_visibility: OverlayVisibility::default(),
            scene_geometry: None,
        })
    }

    pub fn selected_id(&self) -> ScenarioId {
        self.selected_id
    }

    /// The GPU context the scenarios run on.
    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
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

    pub fn records(&self) -> &[ScenarioRunRecord] {
        &self.records
    }

    pub fn record_for(&self, id: ScenarioId) -> &ScenarioRunRecord {
        &self.records[scenario_index(id)]
    }

    pub fn panel_mode(&self) -> PanelViewMode {
        self.panel_mode
    }

    pub fn set_panel_mode(&mut self, mode: PanelViewMode) {
        self.panel_mode = mode;
    }

    pub fn is_suite_running(&self) -> bool {
        self.suite_runner.is_some()
    }

    pub fn suite_progress(&self) -> Option<(usize, usize, ScenarioId)> {
        let runner = self.suite_runner.as_ref()?;
        let id = runner.current_id()?;
        Some((runner.current_pos + 1, runner.queue.len(), id))
    }

    pub fn suite_summary(&self) -> SuiteSummary {
        let mut s = SuiteSummary {
            total: self.records.len(),
            ..Default::default()
        };
        for rec in &self.records {
            match rec.state {
                ScenarioRunState::Passed => s.passed += 1,
                ScenarioRunState::Failed | ScenarioRunState::Error(_) => s.failed += 1,
                ScenarioRunState::Running { .. } => s.running += 1,
                ScenarioRunState::Queued => s.queued += 1,
                ScenarioRunState::NotRun => s.not_run += 1,
            }
        }
        s
    }

    pub fn auto_stop_at_target(&self) -> bool {
        self.auto_stop_at_target
    }

    pub fn set_auto_stop_at_target(&mut self, auto_stop: bool) {
        self.auto_stop_at_target = auto_stop;
    }

    /// Starts a non-blocking sequential run across all built-in scenarios in [`ScenarioId::ALL`].
    pub fn start_run_all(&mut self) {
        self.start_suite_queue(ScenarioId::ALL.to_vec(), true);
    }

    /// Runs every mesh of the terminated line and shows their comparison.
    pub fn start_mesh_comparison(&mut self) {
        self.start_suite_queue(mesh_comparison::mesh_scenarios(), false);
        self.mesh_tab = true;
    }

    /// What every mesh-convergence scenario has measured so far, in catalogue order.
    pub fn mesh_convergence_points(&self) -> Vec<MeshConvergencePoint> {
        self.records
            .iter()
            .filter_map(|r| r.mesh_convergence.clone())
            .collect()
    }

    /// Picks the chart the mesh comparison shows.
    pub fn set_mesh_chart(&mut self, chart: MeshChart) {
        self.mesh_chart = chart;
    }

    /// Whether the bottom panel shows the mesh comparison.
    pub fn shows_mesh_comparison(&self) -> bool {
        self.mesh_tab && mesh_comparison::is_mesh_scenario(self.selected_id)
    }

    /// Starts a non-blocking sequential run over scenarios that previously failed or errored.
    pub fn start_rerun_failed(&mut self) {
        let failed: Vec<ScenarioId> = self
            .records
            .iter()
            .filter(|r| matches!(r.state, ScenarioRunState::Failed | ScenarioRunState::Error(_)))
            .map(|r| r.id)
            .collect();
        if !failed.is_empty() {
            self.start_suite_queue(failed, false);
        }
    }

    /// Cancels an active multi-test suite run without losing results already collected.
    pub fn stop_suite(&mut self) {
        self.suite_runner = None;
        self.is_running = false;
        for rec in &mut self.records {
            if matches!(rec.state, ScenarioRunState::Queued | ScenarioRunState::Running { .. }) {
                rec.state = if let Some(rep) = &rec.report {
                    if rep.all_passed() {
                        ScenarioRunState::Passed
                    } else if rep.metrics.iter().any(|m| m.status == MetricStatus::Fail) {
                        ScenarioRunState::Failed
                    } else {
                        ScenarioRunState::NotRun
                    }
                } else {
                    ScenarioRunState::NotRun
                };
            }
        }
    }

    fn start_suite_queue(&mut self, queue: Vec<ScenarioId>, reset_all_records: bool) {
        if queue.is_empty() {
            return;
        }
        if reset_all_records {
            for rec in &mut self.records {
                rec.state = ScenarioRunState::Queued;
                rec.steps_completed = 0;
                rec.report = None;
                rec.mesh_convergence = None;
            }
        } else {
            for &id in &queue {
                let rec = &mut self.records[scenario_index(id)];
                rec.state = ScenarioRunState::Queued;
                rec.steps_completed = 0;
                rec.report = None;
                rec.mesh_convergence = None;
            }
        }

        self.suite_runner = Some(SuiteRunner {
            queue,
            current_pos: 0,
            awaiting_final_readback: false,
        });
        self.panel_mode = PanelViewMode::SuiteOverview;
        self.auto_stop_at_target = true;
        self.last_error = None;
        self.launch_current_suite_item();
    }

    fn launch_current_suite_item(&mut self) {
        while let Some(id) = self.suite_runner.as_ref().and_then(SuiteRunner::current_id) {
            let cfg = id.default_config();
            match self.load_scenario_internal(id, cfg, false) {
                Ok(()) => {
                    let target = self.built.target_steps();
                    let rec = &mut self.records[scenario_index(id)];
                    rec.target_steps = target;
                    rec.steps_completed = 0;
                    rec.state = ScenarioRunState::Running {
                        current_step: 0,
                        target_steps: target,
                    };
                    self.auto_stop_at_target = true;
                    self.is_running = true;
                    if let Some(runner) = self.suite_runner.as_mut() {
                        runner.awaiting_final_readback = false;
                    }
                    return;
                }
                Err(err) => {
                    let rec = &mut self.records[scenario_index(id)];
                    rec.state = ScenarioRunState::Error(err);
                    if let Some(runner) = self.suite_runner.as_mut() {
                        runner.current_pos += 1;
                    }
                }
            }
        }

        // Queue exhausted.
        self.suite_runner = None;
        self.is_running = false;
    }

    /// Switches to `scenario_id` using its default configuration and rebuilds the GPU simulation.
    /// Restores any previously cached report so plots and pass/fail metrics remain visible until
    /// new samples are recorded.
    pub fn select_scenario(&mut self, scenario_id: ScenarioId) -> Result<(), String> {
        self.stop_suite();
        let cfg = scenario_id.default_config();
        self.load_scenario_internal(scenario_id, cfg, true)
    }

    /// Focuses `scenario_id` in the detail view (and loads it if it isn't already active).
    pub fn focus_scenario(&mut self, scenario_id: ScenarioId) -> Result<(), String> {
        self.panel_mode = PanelViewMode::FocusedTest;
        if self.selected_id != scenario_id || self.suite_runner.is_some() {
            self.select_scenario(scenario_id)?;
        }
        Ok(())
    }

    /// Focuses `scenario_id` and immediately starts running it to its target step count.
    pub fn focus_and_run_scenario(&mut self, scenario_id: ScenarioId) -> Result<(), String> {
        self.stop_suite();
        self.panel_mode = PanelViewMode::FocusedTest;
        if self.selected_id != scenario_id {
            let cfg = scenario_id.default_config();
            self.load_scenario_internal(scenario_id, cfg, false)?;
        } else {
            self.reset();
        }
        self.auto_stop_at_target = true;
        self.is_running = true;
        self.last_error = None;
        let target = self.built.target_steps();
        let rec = &mut self.records[scenario_index(scenario_id)];
        rec.target_steps = target;
        rec.state = ScenarioRunState::Running {
            current_step: 0,
            target_steps: target,
        };
        Ok(())
    }

    /// Builds and activates `config`, resetting playback, probes, and report state.
    pub fn load_config(&mut self, config: ScenarioConfig) -> Result<(), String> {
        self.stop_suite();
        self.load_scenario_internal(self.selected_id, config, false)
    }

    fn load_scenario_internal(
        &mut self,
        scenario_id: ScenarioId,
        config: ScenarioConfig,
        restore_cached_report: bool,
    ) -> Result<(), String> {
        let built = match config.build(self.ctx.clone()) {
            Ok(built) => built,
            Err(err) => {
                log::error!("Failed to build scenario {scenario_id:?}: {err}");
                self.is_running = false;
                self.last_error = Some(err.clone());
                return Err(err);
            }
        };
        let target = built.target_steps();
        let (cached_report, cached_polar, cached_3d) = if restore_cached_report {
            let rec = &self.records[scenario_index(scenario_id)];
            (
                rec.report.clone(),
                rec.polar_plots.clone(),
                rec.radiation_pattern.clone(),
            )
        } else {
            (None, Vec::new(), None)
        };
        self.last_report = match cached_report {
            Some(report) => report,
            None => built.evaluate(),
        };
        self.last_polar_plots = if !cached_polar.is_empty() {
            cached_polar
        } else {
            built.polar_plots()
        };
        self.last_radiation_pattern = cached_3d.or_else(|| built.radiation_pattern_3d());
        self.selected_id = scenario_id;
        self.draft_config = config.clone();
        self.active_config = config;
        self.overlay = SceneOverlay::from_simulation(&built.sim);
        self.overlay_visibility.highlighted = None;
        self.built = built;
        self.is_running = false;
        self.last_error = None;
        self.pending_flush_tickets.clear();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        self.needs_final_flush = false;
        self.last_readback_step = 0;
        self.last_readback_samples = 0;
        self.last_ntff_eval_step = 0;
        self.live_ntff_frame_counter = 0;
        self.selected_plot_idx = 0;
        self.grid_rebind_needed = true;
        self.records[scenario_index(scenario_id)].target_steps = target;
        Ok(())
    }

    fn recorded_samples(&self) -> usize {
        self.built
            .scenario
            .probes()
            .into_iter()
            .map(|p| p.history().len())
            .max()
            .unwrap_or(0)
    }

    fn has_in_flight_batches(&self) -> bool {
        self.built
            .scenario
            .probes()
            .into_iter()
            .any(|p| p.in_flight_batches() > 0)
    }

    /// Asynchronously flushes and reads GPU probes, refreshing [`ScenarioReport`].
    pub async fn refresh_report(&mut self) -> &ScenarioReport {
        self.pending_flush_tickets.clear();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        let report = self.built.flush_and_evaluate().await;
        self.apply_evaluated_report(report, true);
        &self.last_report
    }

    fn apply_evaluated_report(&mut self, report: ScenarioReport, allow_finalize: bool) {
        let samples = self.recorded_samples();
        let cur_step = self.built.sim.current_step();
        self.last_readback_samples = samples;
        self.last_readback_step = cur_step;
        self.last_report = report;
        self.last_polar_plots = self.built.polar_plots();
        self.last_radiation_pattern = self.built.radiation_pattern_3d();
        let total_plots = self.last_report.plots.len() + self.last_polar_plots.len();
        if self.selected_plot_idx >= total_plots {
            self.selected_plot_idx = 0;
        }

        let target = self.built.target_steps();
        let mesh_point = self.built.mesh_convergence();
        let rec = &mut self.records[scenario_index(self.selected_id)];
        rec.steps_completed = cur_step;
        rec.target_steps = target;
        rec.report = Some(self.last_report.clone());
        rec.mesh_convergence = mesh_point;
        rec.polar_plots = self.last_polar_plots.clone();
        rec.radiation_pattern = self.last_radiation_pattern.clone();

        let reached_target = cur_step >= target;
        let all_evaluated = !self.last_report.metrics.is_empty()
            && self
                .last_report
                .metrics
                .iter()
                .all(|m| m.status != MetricStatus::Pending);

        if allow_finalize && (reached_target || (!self.is_running && all_evaluated)) {
            rec.state = if self.last_report.all_passed() {
                ScenarioRunState::Passed
            } else {
                ScenarioRunState::Failed
            };
        } else if self.is_running {
            rec.state = ScenarioRunState::Running {
                current_step: cur_step,
                target_steps: target,
            };
        }
    }

    fn flush_probes_nonblocking(&mut self) -> bool {
        let probes: Vec<_> = self.built.scenario.probes().into_iter().cloned().collect();
        let refs: Vec<_> = probes.iter().collect();
        if refs.is_empty() {
            self.needs_final_flush = false;
            return true;
        }
        match self.built.sim.flush_probes(&refs) {
            Ok(tickets) => {
                for t in tickets {
                    if !t.is_empty() {
                        self.pending_flush_tickets.push(t);
                    }
                }
                if self.pending_ntff_tickets.is_empty() {
                    let ntff_tickets = self
                        .built
                        .scenario
                        .enqueue_ntff_eval(&mut self.built.sim);
                    if !ntff_tickets.is_empty() {
                        self.pending_ntff_results = (0..ntff_tickets.len()).map(|_| None).collect();
                        self.pending_ntff_tickets = ntff_tickets.into_iter().map(Some).collect();
                    }
                }
                self.built.sim.flush();
                self.needs_final_flush = false;
                true
            }
            Err(gpu_common::GpuError::RingFull(_)) => {
                // On wasm32, browser mapAsync resolves on the next microtask/frame; flush any
                // pending work and retry on the next poll_readback() without losing samples.
                self.built.sim.flush();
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

        let mut ntff_completed = false;
        if !self.pending_ntff_tickets.is_empty() {
            let mut any_pending = false;
            for (slot, res_slot) in self
                .pending_ntff_tickets
                .iter_mut()
                .zip(self.pending_ntff_results.iter_mut())
            {
                if let Some(ticket) = slot.as_mut() {
                    match ticket.try_take() {
                        Ok(Some(res)) => {
                            *res_slot = Some(res);
                            *slot = None;
                        }
                        Ok(None) => {
                            any_pending = true;
                        }
                        Err(err) => {
                            self.last_error = Some(err.to_string());
                            *slot = None;
                        }
                    }
                }
            }
            if !any_pending {
                let results: Vec<FarFieldResult> = self
                    .pending_ntff_results
                    .drain(..)
                    .flatten()
                    .collect();
                self.pending_ntff_tickets.clear();
                self.built.scenario.on_ntff_eval_ready(results);
                ntff_completed = true;
            }
        }

        if self.needs_final_flush {
            let _ = self.flush_probes_nonblocking();
        }

        let samples = self.recorded_samples();
        let all_drained = !self.needs_final_flush
            && self.pending_flush_tickets.is_empty()
            && self.pending_ntff_tickets.is_empty()
            && !self.has_in_flight_batches();
        let cur_step = self.built.sim.current_step();
        let mut updated = false;

        if ntff_completed
            || samples > self.last_readback_samples
            || (all_drained && cur_step > self.last_readback_step)
        {
            let report = self.built.evaluate();
            self.apply_evaluated_report(report, all_drained);
            updated = true;
        }

        if all_drained
            && self
                .suite_runner
                .as_ref()
                .is_some_and(|r| r.awaiting_final_readback)
        {
            if !updated {
                let report = self.built.evaluate();
                self.apply_evaluated_report(report, true);
            }
            if let Some(runner) = self.suite_runner.as_mut() {
                runner.current_pos += 1;
                runner.awaiting_final_readback = false;
            }
            self.launch_current_suite_item();
            return true;
        }

        updated || !all_drained
    }
}

impl SimulationDriver for ScenarioDriver {
    fn field_data(&self) -> FieldData {
        self.built.sim.field_data()
    }

    fn status(&self) -> DriverStatus {
        let title = if let Some((idx, total, _)) = self.suite_progress() {
            format!("[Suite {idx}/{total}] {}", self.built.scenario.title())
        } else {
            self.built.scenario.title()
        };
        DriverStatus {
            title,
            current_step: self.built.sim.current_step(),
            is_running: self.is_running,
            pml_enabled: self.built.sim.pml().is_enabled(),
            grid_size: self.built.sim.size(),
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.built
            .scenario
            .suggested_z_slice()
            .min(self.built.sim.size().z.saturating_sub(1))
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn overlay_visibility(&self) -> Option<OverlayVisibility> {
        Some(self.overlay_visibility)
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        if let Some((config, geometry)) = &self.scene_geometry
            && *config == self.active_config
        {
            return geometry.clone();
        }
        let geometry = match self.active_config.compile_scene() {
            Some(Ok((scene, discrete, report))) => Some(Arc::new(SceneGeometry {
                scene,
                discrete,
                report,
            })),
            Some(Err(err)) => {
                log::warn!("Failed to compile the scene for the geometry inspector: {err}");
                None
            }
            None => None,
        };
        self.scene_geometry = Some((self.active_config.clone(), geometry.clone()));
        geometry
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3DData> {
        self.last_radiation_pattern.as_ref().map(|p| RadiationPattern3DData {
            title: p.title.clone(),
            freq_hz: p.freq_hz,
            n_theta: p.n_theta,
            n_phi: p.n_phi,
            theta_rad: p.theta_rad.clone(),
            phi_rad: p.phi_rad.clone(),
            directivity_dbi: p.directivity_dbi.clone(),
            radiated_power_w: p.radiated_power_w,
            origin: p.origin,
        })
    }

    fn set_running(&mut self, running: bool) {
        if !running && self.suite_runner.is_some() {
            self.stop_suite();
            self.needs_final_flush = true;
            let _ = self.flush_probes_nonblocking();
            return;
        }
        if running {
            self.last_error = None;
            let target = self.built.target_steps();
            if self.auto_stop_at_target && self.built.sim.current_step() >= target {
                self.auto_stop_at_target = false;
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

        // In suite mode, wait cleanly for the final readback of the current scenario before
        // advancing to the next scenario.
        if let Some(runner) = self.suite_runner.as_ref()
            && runner.awaiting_final_readback
        {
            let _ = self.poll_readback();
            return;
        }

        let in_suite = self.suite_runner.is_some();
        let effective_steps = if in_suite {
            steps.max(SUITE_MIN_STEPS_PER_FRAME)
        } else {
            steps
        };

        let target = self.built.target_steps();
        let cur = self.built.sim.current_step();
        let actual_steps = if self.is_running && (self.auto_stop_at_target || in_suite) {
            if cur >= target {
                if let Some(runner) = self.suite_runner.as_mut() {
                    runner.awaiting_final_readback = true;
                } else {
                    self.is_running = false;
                }
                self.needs_final_flush = true;
                let _ = self.flush_probes_nonblocking();
                return;
            }
            effective_steps.min(target - cur)
        } else {
            effective_steps
        };

        // Backpressure-aware step during interactive playback (and always on wasm32): if all
        // circular probe ring slots are currently in flight, yield cleanly this frame and let
        // `mapAsync` drain a slot. When paused on native (e.g. a synchronous `driver.step(N)`
        // call in tests), execute all requested steps directly.
        if self.is_running || cfg!(target_arch = "wasm32") {
            let stepped = self.built.step_nonblocking(actual_steps);
            if stepped == 0 {
                let _ = self.poll_readback();
                return;
            }
        } else {
            self.built.step(actual_steps);
        }

        let new_step = self.built.sim.current_step();
        let hit_target = self.is_running && (self.auto_stop_at_target || in_suite) && new_step >= target;
        {
            let rec = &mut self.records[scenario_index(self.selected_id)];
            rec.steps_completed = new_step;
            rec.target_steps = target;
            if self.is_running {
                rec.state = ScenarioRunState::Running {
                    current_step: new_step,
                    target_steps: target,
                };
            }
        }

        if hit_target {
            if let Some(runner) = self.suite_runner.as_mut() {
                runner.awaiting_final_readback = true;
            } else {
                self.is_running = false;
            }
            self.needs_final_flush = true;
            let _ = self.flush_probes_nonblocking();
        } else {
            if !self.is_running {
                self.needs_final_flush = true;
                let _ = self.flush_probes_nonblocking();
            } else if !in_suite {
                self.live_ntff_frame_counter += 1;
                if self.pending_ntff_tickets.is_empty()
                    && new_step >= LIVE_NTFF_MIN_STEP
                    && new_step >= self.last_ntff_eval_step + LIVE_NTFF_STEP_INTERVAL
                    && self.live_ntff_frame_counter >= LIVE_NTFF_FRAME_INTERVAL
                {
                    let ntff_tickets = self
                        .built
                        .scenario
                        .enqueue_ntff_eval(&mut self.built.sim);
                    if !ntff_tickets.is_empty() {
                        self.pending_ntff_results =
                            (0..ntff_tickets.len()).map(|_| None).collect();
                        self.pending_ntff_tickets =
                            ntff_tickets.into_iter().map(Some).collect();
                        self.last_ntff_eval_step = new_step;
                        self.live_ntff_frame_counter = 0;
                        self.built.sim.flush();
                    }
                }
            }
            let _ = self.poll_readback();
        }
    }

    fn reset(&mut self) {
        self.stop_suite();
        self.is_running = false;
        self.last_error = None;
        self.pending_flush_tickets.clear();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        self.needs_final_flush = false;
        self.last_readback_step = 0;
        self.last_readback_samples = 0;
        self.last_ntff_eval_step = 0;
        self.live_ntff_frame_counter = 0;
        self.built.reset();
        self.overlay = SceneOverlay::from_simulation(&self.built.sim);
        self.last_report = self.built.evaluate();
        self.last_polar_plots = self.built.polar_plots();
        self.last_radiation_pattern = self.built.radiation_pattern_3d();
    }

    fn poll_async(&mut self) -> bool {
        let updated = self.poll_readback();
        if self
            .suite_runner
            .as_ref()
            .is_some_and(|r| r.awaiting_final_readback)
        {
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
            if self.is_suite_running() {
                if ui.button("⏹ Stop Running Suite").clicked() {
                    self.stop_suite();
                    ui.close();
                }
            } else if ui
                .button(format!("▶ Run All {} Tests", ScenarioId::ALL.len()))
                .clicked()
            {
                self.start_run_all();
                *show_side_panel = true;
                ui.close();
            }
            if ui.button("Show Suite Overview").clicked() {
                self.panel_mode = PanelViewMode::SuiteOverview;
                *show_side_panel = true;
                ui.close();
            }
            ui.separator();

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
                let badge = match self.record_for(id).state {
                    ScenarioRunState::Passed => "[PASS] ",
                    ScenarioRunState::Failed | ScenarioRunState::Error(_) => "[FAIL] ",
                    ScenarioRunState::Running { .. } => "[RUN] ",
                    _ => "",
                };
                if ui
                    .selectable_label(self.selected_id == id, format!("{badge}{}", id.label()))
                    .clicked()
                {
                    let _ = self.focus_scenario(id);
                    *show_side_panel = true;
                    ui.close();
                }
            }
            ui.separator();
            ui.checkbox(show_side_panel, "Show Validation Panel");
        });

        ui.menu_button("Overlays", |ui| {
            ui.checkbox(&mut self.overlay_visibility.probes, "Field Probes");
            ui.checkbox(&mut self.overlay_visibility.sources, "Current Sources");
            ui.checkbox(&mut self.overlay_visibility.pec_sheets, "PEC Sheets");
            ui.checkbox(&mut self.overlay_visibility.lumped_elements, "Lumped RLC");
            ui.checkbox(&mut self.overlay_visibility.pml_bounds, "CPML Inner Bounds");
            ui.separator();
            ui.checkbox(&mut self.overlay_visibility.labels, "Overlay Labels");
        });
    }

    fn render_toolbar_actions(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        ui.separator();
        if let Some((idx, total, _)) = self.suite_progress() {
            if ui
                .button(
                    egui::RichText::new(format!("⏹ Stop Suite ({idx}/{total})"))
                        .color(egui::Color32::from_rgb(240, 120, 80))
                        .strong(),
                )
                .clicked()
            {
                self.stop_suite();
            }
        } else if ui
            .button(
                egui::RichText::new("▶ Run All Tests")
                    .color(egui::Color32::from_rgb(80, 210, 115))
                    .strong(),
            )
            .on_hover_text("Run all 16 built-in RF & physics validation scenarios sequentially")
            .clicked()
        {
            self.start_run_all();
            *show_side_panel = true;
            ui.ctx().request_repaint();
        }

        let summary = self.suite_summary();
        let (pill_text, pill_color) = if summary.failed > 0 {
            (
                format!("Suite: {} PASS · {} FAIL", summary.passed, summary.failed),
                egui::Color32::from_rgb(235, 85, 85),
            )
        } else if summary.passed == summary.total {
            (
                format!("Suite: {}/{} PASS", summary.passed, summary.total),
                egui::Color32::from_rgb(65, 200, 95),
            )
        } else if summary.passed > 0 || summary.running > 0 {
            (
                format!("Suite: {}/{} PASS", summary.passed, summary.total),
                egui::Color32::from_rgb(220, 175, 55),
            )
        } else {
            (
                format!("Suite: 0/{} run", summary.total),
                egui::Color32::GRAY,
            )
        };
        if ui
            .add(egui::Button::new(egui::RichText::new(pill_text).color(pill_color)))
            .on_hover_text("Open the Suite Overview summary of all tests")
            .clicked()
        {
            self.panel_mode = PanelViewMode::SuiteOverview;
            *show_side_panel = true;
        }
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.panel_mode,
                PanelViewMode::SuiteOverview,
                "Suite Overview",
            );
            ui.selectable_value(
                &mut self.panel_mode,
                PanelViewMode::FocusedTest,
                "Focused Test",
            );
        });
        ui.separator();

        match self.panel_mode {
            PanelViewMode::SuiteOverview => self.render_suite_overview(ui),
            PanelViewMode::FocusedTest => self.render_focused_test(ui),
        }
    }

    fn render_bottom_panel(&mut self, ui: &mut egui::Ui) {
        let n_cartesian = self.last_report.plots.len();
        let total_plots = n_cartesian + self.last_polar_plots.len();
        if self.selected_plot_idx >= total_plots {
            self.selected_plot_idx = 0;
        }

        ui.horizontal(|ui| {
            ui.strong(format!("Live Plots — {}", self.selected_id.label()));
            ui.separator();
            let mesh_tab = self.shows_mesh_comparison();
            let titles = self.last_report.plots.iter().map(|p| &p.title);
            let polar_titles = self.last_polar_plots.iter().map(|p| &p.title);
            for (idx, title) in titles.chain(polar_titles).enumerate() {
                if ui
                    .selectable_label(!mesh_tab && self.selected_plot_idx == idx, title)
                    .clicked()
                {
                    self.selected_plot_idx = idx;
                    self.mesh_tab = false;
                }
            }
            if mesh_comparison::is_mesh_scenario(self.selected_id)
                && ui
                    .selectable_label(mesh_tab, "📊 Mesh comparison")
                    .on_hover_text("This line on every mesh: table, checks and charts")
                    .clicked()
            {
                self.mesh_tab = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                render_overall_badge(ui, &self.last_report);
                ui.weak(format!("{} samples", self.recorded_samples()));
            });
        });
        ui.separator();

        if self.shows_mesh_comparison() {
            let rows: Vec<MeshRow<'_>> = self
                .records
                .iter()
                .filter(|r| mesh_comparison::is_mesh_scenario(r.id))
                .map(|r| MeshRow::new(r.id, &r.state, r.mesh_convergence.as_ref()))
                .collect();
            let focus = mesh_comparison::render_comparison(
                ui,
                &rows,
                self.selected_id,
                &mut self.mesh_chart,
            );
            if let Some(id) = focus
                && id != self.selected_id
                && self.focus_scenario(id).is_ok()
            {
                self.mesh_tab = true;
                ui.ctx().request_repaint();
            }
        } else if let Some(plot_data) = self.last_report.plots.get(self.selected_plot_idx) {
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
        } else if let Some(polar_data) = self
            .selected_plot_idx
            .checked_sub(n_cartesian)
            .and_then(|i| self.last_polar_plots.get(i))
        {
            let ui_polar = UiPolarPlotData {
                title: polar_data.title.clone(),
                unit_label: polar_data.unit_label.clone(),
                floor_db: polar_data.floor_db,
                ceil_db: polar_data.ceil_db,
                series: polar_data
                    .series
                    .iter()
                    .map(|s| UiPolarSeries {
                        name: s.name.clone(),
                        points_deg_dbi: s.points_deg_dbi.clone(),
                        dashed: s.dashed,
                    })
                    .collect(),
            };
            render_polar_plot(ui, &ui_polar, &mut self.polar_plot_state);
        } else {
            ui.centered_and_justified(|ui| {
                ui.weak(
                    "No plots available yet — press Run All Tests or Start to record probe data.",
                );
            });
        }
    }
}

impl ScenarioDriver {
    fn render_suite_overview(&mut self, ui: &mut egui::Ui) -> bool {
        let mut grid_changed = false;
        let summary = self.suite_summary();

        ui.horizontal(|ui| {
            if self.is_suite_running() {
                if ui
                    .button(
                        egui::RichText::new("⏹ Stop Suite")
                            .color(egui::Color32::from_rgb(240, 120, 80))
                            .strong(),
                    )
                    .clicked()
                {
                    self.stop_suite();
                }
            } else if ui
                .button(
                    egui::RichText::new(format!("▶ Run All {} Tests", summary.total))
                        .color(egui::Color32::from_rgb(80, 210, 115))
                        .strong(),
                )
                .clicked()
            {
                self.start_run_all();
                grid_changed = true;
                ui.ctx().request_repaint();
            }

            let can_rerun_failed = !self.is_suite_running() && summary.failed > 0;
            if ui
                .add_enabled(
                    can_rerun_failed,
                    egui::Button::new(format!("↻ Re-run Failed ({})", summary.failed)),
                )
                .clicked()
            {
                self.start_rerun_failed();
                grid_changed = true;
                ui.ctx().request_repaint();
            }
        });

        ui.add_space(4.0);

        // Overall suite summary strip & progress bar
        let frac = if let Some((idx, total, active_id)) = self.suite_progress() {
            let rec = self.record_for(active_id);
            let sub = if rec.target_steps > 0 {
                (rec.steps_completed as f32 / rec.target_steps as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ((idx.saturating_sub(1) as f32 + sub) / total.max(1) as f32).clamp(0.0, 1.0)
        } else {
            (summary.completed() as f32 / summary.total.max(1) as f32).clamp(0.0, 1.0)
        };

        let bar_text = if let Some((idx, total, active_id)) = self.suite_progress() {
            let rec = self.record_for(active_id);
            format!(
                "Running {idx}/{total}: {} ({}/{})",
                active_id.label(),
                rec.steps_completed,
                rec.target_steps
            )
        } else if summary.completed() == 0 {
            format!("0 / {} tests run", summary.total)
        } else if summary.failed == 0 && summary.passed == summary.total {
            format!("All {} / {} tests PASSED", summary.passed, summary.total)
        } else {
            format!(
                "{} / {} completed ({} pass, {} fail)",
                summary.completed(),
                summary.total,
                summary.passed,
                summary.failed
            )
        };
        ui.add(
            egui::ProgressBar::new(frac)
                .text(bar_text)
                .animate(self.is_suite_running()),
        );

        ui.horizontal(|ui| {
            ui.colored_label(
                egui::Color32::from_rgb(65, 200, 95),
                format!("PASS: {}", summary.passed),
            );
            ui.separator();
            ui.colored_label(
                if summary.failed > 0 {
                    egui::Color32::from_rgb(235, 80, 80)
                } else {
                    egui::Color32::GRAY
                },
                format!("FAIL: {}", summary.failed),
            );
            ui.separator();
            ui.weak(format!(
                "PENDING: {}",
                summary.not_run + summary.queued + summary.running
            ));
        });

        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.suite_filter, SuiteFilter::All, "All");
            ui.selectable_value(
                &mut self.suite_filter,
                SuiteFilter::Failed,
                format!("Failed ({})", summary.failed),
            );
            ui.selectable_value(
                &mut self.suite_filter,
                SuiteFilter::Passed,
                format!("Passed ({})", summary.passed),
            );
            ui.selectable_value(
                &mut self.suite_filter,
                SuiteFilter::NotRun,
                format!("Not Run ({})", summary.not_run + summary.queued),
            );
        });
        ui.separator();

        // Collect actions to execute after immutable iteration over records.
        let mut focus_request: Option<ScenarioId> = None;
        let mut run_one_request: Option<ScenarioId> = None;
        let mut compare_meshes_request = false;

        egui::ScrollArea::vertical()
            .id_salt("scenario_driver:suite_overview_scroll")
            .show(ui, |ui| {
                let mut last_category = "";
                for rec in &self.records {
                    let visible = match self.suite_filter {
                        SuiteFilter::All => true,
                        SuiteFilter::Failed => {
                            matches!(rec.state, ScenarioRunState::Failed | ScenarioRunState::Error(_))
                        }
                        SuiteFilter::Passed => matches!(rec.state, ScenarioRunState::Passed),
                        SuiteFilter::NotRun => matches!(
                            rec.state,
                            ScenarioRunState::NotRun
                                | ScenarioRunState::Queued
                                | ScenarioRunState::Running { .. }
                        ),
                    };
                    if !visible {
                        continue;
                    }

                    let cat = rec.id.category();
                    if cat != last_category {
                        if !last_category.is_empty() {
                            ui.add_space(4.0);
                        }
                        if cat == mesh_comparison::CATEGORY {
                            ui.horizontal(|ui| {
                                ui.strong(cat);
                                if ui
                                    .small_button("▶ Run & compare")
                                    .on_hover_text("Run every mesh and show the comparison table and charts")
                                    .clicked()
                                {
                                    compare_meshes_request = true;
                                }
                            });
                        } else {
                            ui.strong(cat);
                        }
                        last_category = cat;
                    }

                    let is_active = rec.id == self.selected_id;
                    let mut frame = egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(6));
                    if is_active {
                        frame = frame.stroke(egui::Stroke::new(
                            1.2,
                            egui::Color32::from_rgb(100, 170, 255),
                        ));
                    }

                    frame.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            render_run_state_badge(ui, &rec.state);
                            if ui
                                .add(
                                    egui::Button::new(egui::RichText::new(rec.id.label()).strong())
                                        .frame(false),
                                )
                                .on_hover_text("Focus this scenario to view full plots, metrics, and parameters")
                                .clicked()
                            {
                                focus_request = Some(rec.id);
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .small_button("Focus →")
                                    .on_hover_text("Inspect plots, error metrics, and parameters")
                                    .clicked()
                                {
                                    focus_request = Some(rec.id);
                                }
                                if ui
                                    .small_button("▶")
                                    .on_hover_text("Focus and run this test")
                                    .clicked()
                                {
                                    run_one_request = Some(rec.id);
                                }
                                if rec.total_metrics() > 0 {
                                    let ratio = format!(
                                        "{}/{}",
                                        rec.passed_metrics(),
                                        rec.total_metrics()
                                    );
                                    let color = if rec.passed_metrics() == rec.total_metrics() {
                                        egui::Color32::from_rgb(65, 200, 95)
                                    } else if matches!(rec.state, ScenarioRunState::Failed) {
                                        egui::Color32::from_rgb(235, 80, 80)
                                    } else {
                                        egui::Color32::GRAY
                                    };
                                    ui.colored_label(color, ratio);
                                }
                            });
                        });

                        // Compact per-test summary & key metrics before clicking in
                        match &rec.state {
                            ScenarioRunState::Running {
                                current_step,
                                target_steps,
                            } => {
                                let p = (*current_step as f32 / (*target_steps).max(1) as f32)
                                    .clamp(0.0, 1.0);
                                ui.add(
                                    egui::ProgressBar::new(p)
                                        .desired_height(12.0)
                                        .text(format!("step {current_step} / {target_steps}")),
                                );
                            }
                            ScenarioRunState::Error(err) => {
                                ui.colored_label(
                                    egui::Color32::from_rgb(235, 80, 80),
                                    format!("Build error: {err}"),
                                );
                            }
                            _ => {}
                        }

                        if let Some(rep) = &rec.report {
                            if !rep.summary.is_empty() {
                                ui.small(&rep.summary);
                            }
                            // Surface any failed metrics prominently; otherwise show concise key metrics.
                            let failed: Vec<_> = rep
                                .metrics
                                .iter()
                                .filter(|m| m.status == MetricStatus::Fail)
                                .collect();
                            if !failed.is_empty() {
                                for m in failed.iter().take(2) {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(235, 95, 95),
                                        format!(
                                            "✗ {}: {} (exp {}, {})",
                                            m.name, m.measured, m.expected, m.error
                                        ),
                                    );
                                }
                            } else if !rep.metrics.is_empty() {
                                let snippet: Vec<String> = rep
                                    .metrics
                                    .iter()
                                    .take(3)
                                    .map(|m| format!("{}: {} ({})", m.name, m.measured, m.error))
                                    .collect();
                                ui.weak(snippet.join("  ·  "));
                            }
                        } else if matches!(
                            rec.state,
                            ScenarioRunState::NotRun | ScenarioRunState::Queued
                        ) {
                            ui.weak(scenario_brief_hint(rec.id));
                        }
                    });
                }
            });

        if compare_meshes_request {
            self.start_mesh_comparison();
            grid_changed = true;
            ui.ctx().request_repaint();
        } else if let Some(id) = run_one_request {
            if self.focus_and_run_scenario(id).is_ok() {
                grid_changed = true;
                ui.ctx().request_repaint();
            }
        } else if let Some(id) = focus_request
            && self.focus_scenario(id).is_ok()
        {
            grid_changed = true;
            ui.ctx().request_repaint();
        }

        grid_changed
    }

    fn render_focused_test(&mut self, ui: &mut egui::Ui) -> bool {
        let mut grid_changed = false;
        let mut compare_meshes = false;

        ui.horizontal(|ui| {
            if ui.button("← Suite Overview").clicked() {
                self.panel_mode = PanelViewMode::SuiteOverview;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let s = self.suite_summary();
                if s.completed() > 0 {
                    ui.weak(format!("Suite: {}/{} pass", s.passed, s.total));
                }
            });
        });
        ui.add_space(2.0);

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
                    let badge = match self.record_for(id).state {
                        ScenarioRunState::Passed => "[PASS] ",
                        ScenarioRunState::Failed | ScenarioRunState::Error(_) => "[FAIL] ",
                        _ => "",
                    };
                    ui.selectable_value(&mut picked, id, format!("{badge}{}", id.label()));
                }
            });
        if picked != self.selected_id && self.select_scenario(picked).is_ok() {
            grid_changed = true;
        }

        ui.small(self.built.scenario.description());
        ui.add_space(4.0);

        let cur = self.built.sim.current_step();
        let dt = self.built.sim.dt();
        let target = self.built.target_steps().max(1);
        let frac = (cur as f32 / target as f32).clamp(0.0, 1.0);
        ui.add(
            egui::ProgressBar::new(frac)
                .text(format!("Step {cur} / {target} (target)"))
                .animate(self.is_running),
        );
        ui.small(format!(
            "Target: {target} steps ({:.3} ns, dt={:.2} ps)",
            (target as f64) * dt * 1e9,
            dt * 1e12,
        ));

        ui.horizontal(|ui| {
            if ui.button("Run to Target").clicked() {
                self.stop_suite();
                if cur >= target {
                    self.reset();
                }
                self.auto_stop_at_target = true;
                self.is_running = true;
                self.last_error = None;
                ui.ctx().request_repaint();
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

                if mesh_comparison::is_mesh_scenario(self.selected_id) {
                    egui::CollapsingHeader::new("Mesh Comparison")
                        .id_salt("scenario_driver:mesh_comparison")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui
                                    .button("▶ Run all meshes")
                                    .on_hover_text("Run every mesh of this line in turn")
                                    .clicked()
                                {
                                    compare_meshes = true;
                                }
                                if ui
                                    .button("📊 Show comparison")
                                    .on_hover_text("Table and charts in the bottom panel")
                                    .clicked()
                                {
                                    self.mesh_tab = true;
                                }
                            });
                            let rows: Vec<MeshRow<'_>> = self
                                .records
                                .iter()
                                .filter(|r| mesh_comparison::is_mesh_scenario(r.id))
                                .map(|r| MeshRow::new(r.id, &r.state, r.mesh_convergence.as_ref()))
                                .collect();
                            mesh_comparison::render_checks(ui, &rows);
                        });
                    ui.add_space(4.0);
                }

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

                // 3. 3D / 2D Overlays & Elements (Probes, Sources, PEC Sheets, Lumped RLC)
                egui::CollapsingHeader::new(format!(
                    "3D / 2D Overlays ({} probes · {} src · {} PEC · {} RLC)",
                    self.overlay.probes.len(),
                    self.overlay.sources.len(),
                    self.overlay.pec_sheets.len(),
                    self.overlay.lumped_elements.len(),
                ))
                .id_salt("scenario_driver:overlays")
                .default_open(true)
                .show(ui, |ui| {
                    render_overlays_widget(
                        ui,
                        "scenario_driver",
                        &self.overlay,
                        &mut self.overlay_visibility,
                    );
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

        if compare_meshes {
            self.start_mesh_comparison();
            grid_changed = true;
            ui.ctx().request_repaint();
        }

        grid_changed
    }
}

fn scenario_brief_hint(id: ScenarioId) -> &'static str {
    match id {
        ScenarioId::Dipole => "3D dipole radiation & full interior CPML energy absorption",
        ScenarioId::SingleEndedMicrostrip => "Guided wave confinement under copper trace",
        ScenarioId::DifferentialPair => "Anti-symmetric +/- pair & midplane virtual ground",
        ScenarioId::CpmlLineX => "FR-4 microstrip into ±X CPML: verifies full E/H decay & zero rebound",
        ScenarioId::CpmlLineY => "FR-4 microstrip into ±Y CPML: verifies full E/H decay & zero rebound",
        ScenarioId::CpmlLineZ => "FR-4 microstrip into ±Z CPML: verifies full E/H decay & zero rebound",
        ScenarioId::Microstrip50OhmFr4 => "Volumetric 50 Ω FR-4 line: Z0, eps_eff & matched S-params (900 steps)",
        ScenarioId::Microstrip33OhmFr4 => "Wide low-Z (~33 Ω) FR-4 line vs Hammerstad-Jensen (900 steps)",
        ScenarioId::Microstrip80OhmFr4 => "Narrow high-Z (~80 Ω) FR-4 line vs Hammerstad-Jensen (900 steps)",
        ScenarioId::MicrostripRogers50Ohm => "Fine-scale Rogers 50 Ω line (eps_r=3.48) vs HJ (900 steps)",
        ScenarioId::MicrostripAir => "Coarse-scale air microstrip (eps_r=1.0) vs HJ (900 steps)",
        ScenarioId::PecSheet50OhmFr4 => "Zero-thickness 2D PEC 50 Ω FR-4 trace vs HJ t=0 (1400 steps)",
        ScenarioId::PecSheet85OhmFr4 => "Zero-thickness 2D PEC 85 Ω FR-4 trace vs HJ t=0 (1400 steps)",
        ScenarioId::DiffPair100OhmFr4 => "100 Ω FR-4 coupled pair: Z0e/Z0o, Zdiff, k & skew vs Kirschning-Jansen (1100 steps)",
        ScenarioId::DiffPair85OhmTightFr4 => "Tightly coupled ~85 Ω FR-4 pair: strong coupling k & Z0e/Z0o split (1100 steps)",
        ScenarioId::DiffPair120OhmLooseFr4 => "Loosely coupled ~120 Ω FR-4 pair: weak coupling k & Z0e≈Z0o (1100 steps)",
        ScenarioId::DiffPair100OhmOddMode => "Pure odd-mode (+I/-I) 100 Ω pair: Zdiff, eps_eff_o & mode balance (1100 steps)",
        ScenarioId::SteppedImpedanceSParams => "Stepped-impedance |S11|/|S21| vs analytical ABCD (2000 steps)",
        ScenarioId::LumpedLoad50Ohm => "50 Ω lumped matched load on 50 Ω PEC line: |Γ| < 0.15 (1600 steps)",
        ScenarioId::LumpedLoad150Ohm => "150 Ω lumped mismatched load: |Γ| ≈ 0.50 (1600 steps)",
        ScenarioId::LumpedLoadPecShort => "PEC short termination: |Γ| > 0.90 (1600 steps)",
        ScenarioId::LumpedRcStep => "Lumped RC step response: Ohm's law & tau=RC (400 steps)",
        ScenarioId::LumpedLcResonator => "Lossless parallel LC oscillator: f0 = 1/(2π√LC) (800 steps)",
        ScenarioId::PhasedArrayBroadside => "4-element broadside ULA (d=λ/2, β=0°): main 0°, HPBW ~26.3°",
        ScenarioId::PhasedArraySteered30 => "4-element steered ULA (d=λ/2, θ₀=+30°): beam scan + broadening",
        ScenarioId::PhasedArrayEndFire => "4-element ordinary end-fire ULA (d=λ/4, θ₀=+90°): FBR >= 15 dB",
        ScenarioId::PhasedArrayBinomial => "4-element binomial array ([1,3,3,1]): zero sidelobes, HPBW ~34.9°",
        ScenarioId::PhasedArrayGratingLobe => "3-element sparse array (d=λ, θ₀=+20°): grating lobe at -41.1°",
        ScenarioId::PlanarArrayBroadside => "4×4 horizontal microstrip patch array on Rogers RO4350B + ground plane: broadside +Z pencil beam",
        ScenarioId::PlanarArraySteered30x45 => "4×4 horizontal microstrip patch array on Rogers RO4350B + ground plane: 2D steered (θ₀=30°, φ₀=45°)",
        ScenarioId::PatchAntenna10Ghz => "10 GHz inset-fed patch (εr=2.2): S11 <= -10 dB & GPU NTFF directivity ~7.5 dBi",
        ScenarioId::SlotAntenna10Ghz => "10 GHz half-wave slot (Babinet dual): Booker Z_in ~485 Ω, bidirectional ±Z NTFF",
        ScenarioId::MeshConvergenceGraded => "The scenarios' graded mesh: 50 Ω-terminated line, Z0 vs Hammerstad-Jensen (±5%)",
        ScenarioId::MeshConvergenceFiner => "Graded at 0.1 mm: Z0 within 2.5% of Hammerstad-Jensen",
        ScenarioId::MeshConvergenceCoarser => "Graded at 0.4 mm, two cells across the substrate: Z0 within 10%",
        ScenarioId::MeshConvergenceAggressive => "Ratio-2 grading, 10 cells/λ: same Z0 as the scenarios' mesh with fewer cells",
        ScenarioId::MeshConvergenceUniform => "Uniform 0.2 mm: same Z0 as the scenarios' mesh",
    }
}

fn render_run_state_badge(ui: &mut egui::Ui, state: &ScenarioRunState) {
    let (text, color) = match state {
        ScenarioRunState::Passed => ("● PASS", egui::Color32::from_rgb(65, 200, 95)),
        ScenarioRunState::Failed => ("● FAIL", egui::Color32::from_rgb(235, 80, 80)),
        ScenarioRunState::Error(_) => ("● ERR", egui::Color32::from_rgb(235, 80, 80)),
        ScenarioRunState::Running { .. } => ("▶ RUN", egui::Color32::from_rgb(80, 175, 255)),
        ScenarioRunState::Queued => ("○ QUEUE", egui::Color32::from_rgb(215, 170, 55)),
        ScenarioRunState::NotRun => ("— IDLE", egui::Color32::GRAY),
    };
    ui.colored_label(color, egui::RichText::new(text).strong());
}

pub(crate) fn render_overall_badge(ui: &mut egui::Ui, report: &ScenarioReport) {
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

pub(crate) fn render_metrics_table(ui: &mut egui::Ui, report: &ScenarioReport) {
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
        ScenarioConfig::CpmlLine(c) => render_cpml_line_editor(ui, c),
        ScenarioConfig::MicrostripZ0(c) => render_microstrip_spec_editor(ui, c),
        ScenarioConfig::CoupledMicrostrip(c) => render_coupled_microstrip_editor(ui, c),
        ScenarioConfig::SteppedImpedance(c) => render_stepped_spec_editor(ui, c),
        ScenarioConfig::LumpedLoad(c) => render_lumped_load_editor(ui, c),
        ScenarioConfig::LumpedRc(c) => render_lumped_rc_editor(ui, c),
        ScenarioConfig::LumpedLc(c) => render_lumped_lc_editor(ui, c),
        ScenarioConfig::PhasedArray(c) => render_phased_array_editor(ui, c),
        ScenarioConfig::PlanarPhasedArray(c) => render_planar_phased_array_editor(ui, c),
        ScenarioConfig::PatchAntenna(c) => render_patch_antenna_editor(ui, c),
        ScenarioConfig::SlotAntenna(c) => render_slot_antenna_editor(ui, c),
        ScenarioConfig::TerminatedLine(c) => render_terminated_line_editor(ui, c),
    }
}

fn render_terminated_line_editor(ui: &mut egui::Ui, spec: &mut TerminatedLineSpec) {
    egui::Grid::new("cfg:terminated_line")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Mesh");
            egui::ComboBox::from_id_salt("cfg:terminated_line:mesh")
                .selected_text(spec.mesh.label())
                .show_ui(ui, |ui| {
                    for kind in LineMeshKind::ALL {
                        ui.selectable_value(&mut spec.mesh, kind, kind.label());
                    }
                });
            ui.end_row();

            ui.label("Resolution (mm)");
            let mut r_mm = spec.resolution_m * 1e3;
            if ui
                .add(egui::DragValue::new(&mut r_mm).speed(0.01).range(0.05..=0.8))
                .changed()
            {
                spec.resolution_m = r_mm * 1e-3;
            }
            ui.end_row();
        });
    ui.weak(format!(
        "FR-4 line, {:.1} mm trace on {:.1} mm substrate, 50 Ω at both ends. Allowed Z0 error at this resolution: ±{:.1}%.",
        TerminatedLineSpec::TRACE_WIDTH_M * 1e3,
        TerminatedLineSpec::SUBSTRATE_HEIGHT_M * 1e3,
        100.0 * spec.z0_tolerance()
    ));
}

fn render_slot_antenna_editor(ui: &mut egui::Ui, cfg: &mut SlotAntennaSpec) {
    egui::Grid::new("cfg:slot_antenna")
        .num_columns(2)
        .show(ui, |ui| {
            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.1).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Slot Length (mm)", &mut cfg.slot_length_m, 5.0..=32.0);
            mm(ui, "Slot Width (mm)", &mut cfg.slot_width_m, 0.1..=3.0);
            mm(ui, "Plate Margin X (mm)", &mut cfg.plate_margin_x_m, 2.0..=16.0);
            mm(ui, "Plate Margin Y (mm)", &mut cfg.plate_margin_y_m, 2.0..=16.0);
            mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.1..=1.0);

            ui.label("Feed Z_ref (Ω)");
            ui.add(
                egui::DragValue::new(&mut cfg.z_ref_ohms)
                    .speed(10.0)
                    .range(50.0..=1000.0),
            );
            ui.end_row();

            ui.label("Target Steps");
            ui.add(
                egui::DragValue::new(&mut cfg.recommended_steps)
                    .speed(50)
                    .range(400..=4000),
            );
            ui.end_row();
        });
}

fn render_patch_antenna_editor(ui: &mut egui::Ui, cfg: &mut PatchAntennaSpec) {
    egui::Grid::new("cfg:patch_antenna")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Substrate εr");
            ui.add(
                egui::DragValue::new(&mut cfg.epsilon_r)
                    .speed(0.05)
                    .range(1.0..=12.0),
            );
            ui.end_row();

            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Patch Length (mm)", &mut cfg.patch_length_m, 3.0..=20.0);
            mm(ui, "Patch Width (mm)", &mut cfg.patch_width_m, 3.0..=25.0);
            mm(ui, "Inset Depth (mm)", &mut cfg.inset_length_m, 0.0..=6.0);
            mm(ui, "Substrate Height (mm)", &mut cfg.substrate_height_m, 0.2..=3.0);
            mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.1..=1.0);

            ui.label("Target Steps");
            ui.add(
                egui::DragValue::new(&mut cfg.recommended_steps)
                    .speed(50)
                    .range(400..=6000),
            );
            ui.end_row();
        });
}

fn render_phased_array_editor(ui: &mut egui::Ui, cfg: &mut PhasedArraySpec) {
    egui::Grid::new("cfg:phased_array")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Elements (N)");
            ui.add(egui::DragValue::new(&mut cfg.num_elements).range(2..=12));
            ui.end_row();

            ui.label("Spacing (d / λ)");
            ui.add(
                egui::DragValue::new(&mut cfg.spacing_wavelengths)
                    .speed(0.05)
                    .range(0.15..=1.5),
            );
            ui.end_row();

            ui.label("Steer Angle θ₀ (deg)");
            if ui
                .add(
                    egui::DragValue::new(&mut cfg.steer_deg)
                        .speed(1.0)
                        .range(-90.0..=90.0),
                )
                .changed()
            {
                cfg.expected_main_deg = cfg.steer_deg;
            }
            ui.end_row();

            ui.label("Amplitude Taper");
            egui::ComboBox::from_id_salt("cfg:phased_array:taper")
                .selected_text(match cfg.taper {
                    ArrayTaper::Uniform => "Uniform",
                    ArrayTaper::Binomial => "Binomial",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut cfg.taper, ArrayTaper::Uniform, "Uniform");
                    ui.selectable_value(&mut cfg.taper, ArrayTaper::Binomial, "Binomial");
                });
            ui.end_row();

            ui.label("Cells / λ");
            ui.add(egui::DragValue::new(&mut cfg.cells_per_lambda).range(10..=30));
            ui.end_row();

            ui.label("Arc Radius (cells)");
            ui.add(egui::DragValue::new(&mut cfg.arc_radius_cells).range(32..=96));
            ui.end_row();
        });
}

fn render_cpml_line_editor(ui: &mut egui::Ui, cfg: &mut CpmlLineSpec) {
    egui::Grid::new("cfg:cpml_line")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Propagation Axis");
            egui::ComboBox::from_id_salt("cfg:cpml_line:axis")
                .selected_text(format!("{:?}", cfg.axis))
                .show_ui(ui, |ui| {
                    for axis in Axis3D::ALL {
                        ui.selectable_value(&mut cfg.axis, axis, format!("{axis:?}"));
                    }
                });
            ui.end_row();

            ui.label("Excitation Pulse");
            egui::ComboBox::from_id_salt("cfg:cpml_line:pulse")
                .selected_text(cfg.pulse.label())
                .show_ui(ui, |ui| {
                    for pulse in [CpmlLinePulse::GaussianDc, CpmlLinePulse::BipolarZeroDc] {
                        ui.selectable_value(&mut cfg.pulse, pulse, pulse.label());
                    }
                });
            ui.end_row();

            ui.label("CPML Thickness (cells)");
            ui.add(egui::DragValue::new(&mut cfg.pml_cells).range(2..=10));
            ui.end_row();

            ui.label("CPML alpha_factor");
            ui.add(
                egui::DragValue::new(&mut cfg.alpha_factor)
                    .speed(0.0001)
                    .fixed_decimals(4)
                    .range(0.0..=0.1),
            );
            ui.end_row();

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut cfg.epsilon_r)
                    .speed(0.1)
                    .range(1.0..=16.0),
            );
            ui.end_row();

            ui.label("Stop Reflections");
            ui.add(
                egui::DragValue::new(&mut cfg.max_reflections)
                    .speed(0.25)
                    .range(0.5..=20.0),
            );
            ui.end_row();

            ui.label("Energy Spatial Stride");
            ui.add(egui::DragValue::new(&mut cfg.probe_spatial_stride).range(1..=4));
            ui.end_row();

            ui.label("Energy Sample Stride");
            ui.add(egui::DragValue::new(&mut cfg.probe_sample_stride).range(1..=32));
            ui.end_row();
        });
}

fn render_coupled_microstrip_editor(ui: &mut egui::Ui, cfg: &mut CoupledMicrostripSpec) {
    egui::Grid::new("cfg:coupled_microstrip")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Excitation Mode");
            egui::ComboBox::from_id_salt("cfg:coupled:mode")
                .selected_text(cfg.excitation_mode.label())
                .show_ui(ui, |ui| {
                    for mode in [
                        CoupledExcitationMode::SingleEndedModal,
                        CoupledExcitationMode::OddDifferential,
                        CoupledExcitationMode::EvenCommon,
                    ] {
                        ui.selectable_value(&mut cfg.excitation_mode, mode, mode.label());
                    }
                });
            ui.end_row();

            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.01).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Trace Width (mm)", &mut cfg.trace_width_m, 0.05..=5.0);
            mm(ui, "Trace Gap S (mm)", &mut cfg.trace_gap_m, 0.05..=5.0);
            mm(ui, "Substrate Height h (mm)", &mut cfg.substrate_height_m, 0.05..=5.0);
            mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.02..=2.0);

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut cfg.epsilon_r)
                    .speed(0.05)
                    .range(1.0..=16.0),
            );
            ui.end_row();

            ui.label("2D PEC Sheets (t = 0)");
            let mut pec = cfg.uses_pec_sheets();
            if ui.checkbox(&mut pec, "").changed() {
                cfg.set_pec_sheets(pec);
            }
            ui.end_row();

            ui.label("Stop Reflections");
            ui.add(
                egui::DragValue::new(&mut cfg.max_reflections)
                    .speed(0.1)
                    .range(0.5..=20.0),
            );
            ui.end_row();
        });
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
    egui::Grid::new("cfg:se").num_columns(2).show(ui, |ui| {
        mm_row(ui, "Trace width (mm)", &mut cfg.trace_width_m, 0.05..=10.0);
        render_board_rows(ui, &mut cfg.board);
    });
}

fn render_differential_editor(ui: &mut egui::Ui, cfg: &mut DifferentialPairConfig) {
    egui::Grid::new("cfg:diff").num_columns(2).show(ui, |ui| {
        mm_row(ui, "Trace width (mm)", &mut cfg.trace_width_m, 0.05..=10.0);
        mm_row(ui, "Trace gap (mm)", &mut cfg.trace_gap_m, 0.05..=10.0);
        render_board_rows(ui, &mut cfg.board);
    });
}

/// A grid row editing a length in metres as millimetres.
fn mm_row(ui: &mut egui::Ui, label: &str, m: &mut f64, range: std::ops::RangeInclusive<f64>) {
    ui.label(label);
    let mut v = *m * 1e3;
    if ui
        .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
        .changed()
    {
        *m = v * 1e-3;
    }
    ui.end_row();
}

fn render_board_rows(ui: &mut egui::Ui, board: &mut MicrostripBoard) {
    mm_row(ui, "Substrate height (mm)", &mut board.substrate_height_m, 0.05..=5.0);
    mm_row(ui, "Metal thickness (mm)", &mut board.metal_thickness_m, 0.01..=1.0);
    mm_row(ui, "Board length (mm)", &mut board.length_m, 2.0..=100.0);
    mm_row(ui, "Board width (mm)", &mut board.width_m, 1.0..=50.0);
    mm_row(ui, "Resolution (mm)", &mut board.resolution_m, 0.02..=2.0);

    ui.label("Substrate eps_r");
    ui.add(
        egui::DragValue::new(&mut board.substrate_epsilon_r)
            .speed(0.1)
            .range(1.0..=50.0),
    );
    ui.end_row();

    ui.label("PML cells (x, y, z)");
    ui.horizontal(|ui| {
        for n in &mut board.pml_cells {
            ui.add(egui::DragValue::new(n).range(0..=32));
        }
    });
    ui.end_row();
}

fn render_microstrip_spec_editor(ui: &mut egui::Ui, spec: &mut MicrostripSpec) {
    egui::Grid::new("cfg:microstrip")
        .num_columns(2)
        .show(ui, |ui| {
            let mm = |ui: &mut egui::Ui, label: &str, metres: &mut f64, max_mm: f64| {
                ui.label(label);
                let mut v = *metres * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.01).range(0.02..=max_mm))
                    .changed()
                {
                    *metres = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Trace width (mm)", &mut spec.trace_width_m, 20.0);
            mm(ui, "Sub height (mm)", &mut spec.substrate_height_m, 10.0);
            mm(ui, "Resolution (mm)", &mut spec.resolution_m, 5.0);

            ui.label("f_max (GHz)");
            let mut ghz = spec.f_max_hz * 1e-9;
            if ui
                .add(egui::DragValue::new(&mut ghz).speed(0.5).range(1.0..=200.0))
                .changed()
            {
                spec.f_max_hz = ghz * 1e9;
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
            let mut sheets = spec.uses_pec_sheets();
            if ui.checkbox(&mut sheets, "").changed() {
                spec.set_pec_sheets(sheets);
            }
            ui.end_row();

            mm(ui, "Port spacing (mm)", &mut spec.port_separation_m, 40.0);
        });
}

fn render_stepped_spec_editor(ui: &mut egui::Ui, spec: &mut SteppedMicrostripSpec) {
    egui::Grid::new("cfg:stepped").num_columns(2).show(ui, |ui| {
        let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
            ui.label(label);
            let mut v = *m * 1e3;
            if ui
                .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
                .changed()
            {
                *m = v * 1e-3;
            }
            ui.end_row();
        };
        mm(ui, "Feed width (mm)", &mut spec.feed_width_m, 0.2..=5.0);
        mm(ui, "Section width (mm)", &mut spec.section_width_m, 0.2..=8.0);
        mm(ui, "Section length (mm)", &mut spec.section_length_m, 1.0..=20.0);
        mm(ui, "Sub height (mm)", &mut spec.substrate_height_m, 0.2..=4.0);
        mm(ui, "Resolution (mm)", &mut spec.resolution_m, 0.05..=1.0);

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

            ui.label("Trace width (mm)");
            let mut w_mm = spec.trace_width_m * 1e3;
            if ui
                .add(egui::DragValue::new(&mut w_mm).speed(0.05).range(0.4..=4.8))
                .changed()
            {
                spec.trace_width_m = w_mm * 1e-3;
            }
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

fn render_planar_phased_array_editor(ui: &mut egui::Ui, spec: &mut PlanarPhasedArraySpec) {
    egui::Grid::new("cfg:planar_array")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Array (Nx × Ny)");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut spec.nx_elements).range(2..=6).prefix("x:"));
                ui.add(egui::DragValue::new(&mut spec.ny_elements).range(2..=6).prefix("y:"));
            });
            ui.end_row();

            ui.label("Steer θ₀ (deg)");
            ui.add(egui::Slider::new(&mut spec.steer_theta_deg, 0.0..=55.0).fixed_decimals(1));
            ui.end_row();

            ui.label("Steer φ₀ (deg)");
            ui.add(egui::Slider::new(&mut spec.steer_phi_deg, -180.0..=180.0).fixed_decimals(1));
            ui.end_row();

            ui.label("Pitch d (λ)");
            ui.add(
                egui::DragValue::new(&mut spec.spacing_wavelengths)
                    .speed(0.05)
                    .range(0.35..=1.0),
            );
            ui.end_row();

            ui.label("Dielectric ε_r");
            ui.add(
                egui::DragValue::new(&mut spec.epsilon_r)
                    .speed(0.05)
                    .range(1.0..=12.0),
            );
            ui.end_row();

            ui.label("Taper");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut spec.taper, ArrayTaper::Uniform, "Uniform");
                ui.selectable_value(&mut spec.taper, ArrayTaper::Binomial, "Binomial");
            });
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
                        .add(
                            egui::DragValue::new(&mut x)
                                .speed(0.01)
                                .range(0.01..=50.0)
                                .prefix("x:"),
                        )
                        .changed()
                    {
                        spacing.x = x * 1e-3;
                    }
                    if ui
                        .add(
                            egui::DragValue::new(&mut y)
                                .speed(0.01)
                                .range(0.01..=50.0)
                                .prefix("y:"),
                        )
                        .changed()
                    {
                        spacing.y = y * 1e-3;
                    }
                    if ui
                        .add(
                            egui::DragValue::new(&mut z)
                                .speed(0.01)
                                .range(0.01..=50.0)
                                .prefix("z:"),
                        )
                        .changed()
                    {
                        spacing.z = z * 1e-3;
                    }
                });
            } else {
                ui.label("Spacing (m)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut spacing.x)
                            .speed(0.05)
                            .range(1e-3..=50.0)
                            .prefix("x:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut spacing.y)
                            .speed(0.05)
                            .range(1e-3..=50.0)
                            .prefix("y:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut spacing.z)
                            .speed(0.05)
                            .range(1e-3..=50.0)
                            .prefix("z:"),
                    );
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
                    if ui
                        .add(egui::DragValue::new(&mut px).range(0..=32).prefix("x:"))
                        .changed()
                    {
                        pml.thickness.x = PmlFaceThickness::uniform(px);
                    }
                    if ui
                        .add(egui::DragValue::new(&mut py).range(0..=32).prefix("y:"))
                        .changed()
                    {
                        pml.thickness.y = PmlFaceThickness::uniform(py);
                    }
                    if ui
                        .add(egui::DragValue::new(&mut pz).range(0..=32).prefix("z:"))
                        .changed()
                    {
                        pml.thickness.z = PmlFaceThickness::uniform(pz);
                    }
                });
                ui.end_row();
            });
    }
}
