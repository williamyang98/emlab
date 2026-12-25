//! Interactive validation-scenario driver with one-click "Run All Tests" suite execution,
//! pass/fail overview dashboard, live `egui_plot` charts, error metrics, setup inspection,
//! and parameter editing (desktop and WASM compatible).

mod focused_view;
mod page;
mod readback;
mod records;
mod source;
mod suite;
mod suite_view;

use std::sync::Arc;

use ec_fdtd_3d::{FarFieldResult, FarFieldTicket};
use ec_fdtd_scenarios::{
    BuiltScenario, RunToStop, ScenarioConfig, ScenarioId,
    report::{PolarPlotData, RadiationPattern3D, Report},
};
use gpu_common::{GpuContext, PollMode};
use visualiser_ui::{
    driver::SimSource, geometry_inspector::SceneGeometry, overlays::SceneOverlay,
    plot_panel::PolarPlotState,
    probe_readback::ProbeReadback,
    ui::{TabId, ViewId},
};

use crate::mesh_comparison::MeshChart;

pub use records::{ScenarioRunRecord, ScenarioRunState, SuiteSummary};

/// Everything about the tests: the suite, the focused test, its plots and its family's tab.
pub const SCENARIOS_VIEW: ViewId = ViewId("tests:scenarios");
/// Every scenario with its run state, in the left dock.
pub const SUITE_TAB: TabId = TabId("tests:suite");
/// The selected scenario's metrics, setup, overlays and parameters, in the right dock.
pub const FOCUSED_TAB: TabId = TabId("tests:focused");
/// The selected scenario's live plots, in the middle.
pub const PLOTS_TAB: TabId = TabId("tests:plots");
/// The terminated line on every mesh, in the middle (mesh scenarios only).
pub const MESH_TAB: TabId = TabId("tests:mesh_comparison");
/// The selected scenario family's own tab, in the middle (families that declare one).
pub const FAMILY_TAB: TabId = TabId("tests:family");

const SUITE_MIN_STEPS_PER_FRAME: usize = 64;
/// The viewers let go of a simulation when they are next drawn, and the GPU once it has drawn that.
const FRAMES_TO_FREE_MEMORY: usize = 2;
/// Minimum FDTD step before live periodic NTFF lobe/polar refreshes begin.
const LIVE_NTFF_MIN_STEP: usize = 64;
/// Re-evaluate NTFF radiation patterns at least every N FDTD steps during interactive playback.
const LIVE_NTFF_STEP_INTERVAL: usize = 64;
/// Throttle live NTFF re-evaluations to at most once every N UI frames so fast grids stay smooth.
const LIVE_NTFF_FRAME_INTERVAL: usize = 12;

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
    /// Frames to wait before the current scenario is built, for the memory of the last one to be freed.
    frames_until_launch: usize,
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

/// The overlay of what the scenario declares, without the probe that only tells when to stop.
fn scene_overlay(built: &BuiltScenario, run: &RunToStop) -> SceneOverlay {
    let mut overlay = SceneOverlay::from_simulation(&built.sim);
    overlay.probes.retain(|probe| !run.owns_probe(probe.id));
    overlay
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
    /// Where the run of `built` stops, the same as in its headless test.
    run: RunToStop,
    /// Whether `built` is only there in place of the selected scenario, whose memory was freed.
    is_unloaded: bool,
    is_running: bool,
    auto_stop_at_target: bool,
    last_error: Option<String>,
    readback: ProbeReadback,
    pending_ntff_tickets: Vec<Option<FarFieldTicket>>,
    pending_ntff_results: Vec<Option<FarFieldResult>>,
    last_report: Report,
    last_polar_plots: Vec<PolarPlotData>,
    last_radiation_pattern: Option<RadiationPattern3D>,
    polar_plot_state: PolarPlotState,
    last_ntff_eval_step: usize,
    live_ntff_frame_counter: usize,
    selected_plot_idx: usize,
    selected_mesh_tab_index: usize,
    mesh_chart: MeshChart,
    grid_rebind_needed: bool,
    records: Vec<ScenarioRunRecord>,
    suite_runner: Option<SuiteRunner>,
    /// Tabs to bring forward, reported by the next `poll`.
    pending_focus: Vec<TabId>,
    suite_filter: SuiteFilter,
    overlay: SceneOverlay,
    /// The active config's declared scene, compiled on first request.
    scene_geometry: Option<(ScenarioConfig, Option<Arc<SceneGeometry>>)>,
    /// Whether to automatically open a profiler session while a scenario is running.
    profile_runs: bool,
    /// The profiler session marking the current run, and the scenario it is for.
    profile_session: Option<(ScenarioId, gpu_common::profiler::ProfileSession)>,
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
        let mut built = config.build(ctx.clone())?;
        let run = built.start(built.stop_rule);
        let target_steps = run.expected_end(0);
        let last_report = built.evaluate();
        let last_polar_plots = built.polar_plots();
        let last_radiation_pattern = built.radiation_pattern_3d();
        let overlay = scene_overlay(&built, &run);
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
            run,
            is_unloaded: false,
            is_running: false,
            auto_stop_at_target: true,
            last_error: None,
            readback: ProbeReadback::default(),
            pending_ntff_tickets: Vec::new(),
            pending_ntff_results: Vec::new(),
            last_report,
            last_polar_plots,
            last_radiation_pattern,
            polar_plot_state: PolarPlotState::default(),
            last_ntff_eval_step: 0,
            live_ntff_frame_counter: 0,
            selected_plot_idx: 0,
            selected_mesh_tab_index: 0,
            mesh_chart: MeshChart::default(),
            grid_rebind_needed: false,
            records,
            suite_runner: None,
            pending_focus: Vec::new(),
            suite_filter: SuiteFilter::All,
            overlay,
            scene_geometry: None,
            profile_runs: true,
            profile_session: None,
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

    pub fn built(&self) -> &BuiltScenario {
        &self.built
    }

    /// The step the run stops at, or a guess while that depends on the energy that is left.
    pub fn target_steps(&self) -> usize {
        self.run.expected_end(self.built.sim.current_step())
    }

    /// Whether the run has gone as far as its headless test.
    pub(crate) fn is_done(&self) -> bool {
        self.run.is_done(self.built.sim.current_step())
    }

    pub fn report(&self) -> &Report {
        &self.last_report
    }

    pub fn records(&self) -> &[ScenarioRunRecord] {
        &self.records
    }

    pub fn record_for(&self, id: ScenarioId) -> &ScenarioRunRecord {
        &self.records[scenario_index(id)]
    }

    pub fn auto_stop_at_target(&self) -> bool {
        self.auto_stop_at_target
    }

    pub fn profile_runs(&self) -> bool {
        self.profile_runs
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
        self.pending_focus.push(FOCUSED_TAB);
        if self.selected_id != scenario_id || self.suite_runner.is_some() {
            self.select_scenario(scenario_id)?;
        }
        Ok(())
    }

    /// Takes over how `id` did in a run elsewhere, unless it is running here. Its fields and radiation pattern need a
    /// run here.
    pub fn set_result(&mut self, id: ScenarioId, report: &Report, steps: usize, has_passed: bool) {
        let rec = &mut self.records[scenario_index(id)];
        if matches!(rec.state, ScenarioRunState::Running { .. } | ScenarioRunState::Queued) {
            return;
        }
        rec.state = if has_passed { ScenarioRunState::Passed } else { ScenarioRunState::Failed };
        rec.steps_completed = steps;
        rec.target_steps = steps;
        rec.report = Some(report.clone());
        rec.is_as_declared = true;
        if id == self.selected_id && !self.is_running && self.built.sim.current_step() == 0 {
            self.last_report = report.clone();
        }
    }

    /// The report of the last complete run of `id` as its headless test has it, and whether it passed.
    pub fn result(&self, id: ScenarioId) -> Option<(&Report, bool)> {
        let rec = self.record_for(id);
        let has_passed = match rec.state {
            ScenarioRunState::Passed => true,
            ScenarioRunState::Failed => false,
            _ => return None,
        };
        rec.report.as_ref().filter(|_| rec.is_as_declared).map(|report| (report, has_passed))
    }

    /// Focuses `scenario_id` and immediately starts running it to where its headless test stops.
    pub fn focus_and_run_scenario(&mut self, scenario_id: ScenarioId) -> Result<(), String> {
        self.stop_suite();
        self.pending_focus.push(FOCUSED_TAB);
        if self.selected_id != scenario_id {
            let cfg = scenario_id.default_config();
            self.load_scenario_internal(scenario_id, cfg, false)?;
        } else {
            self.reset();
        }
        self.auto_stop_at_target = true;
        self.is_running = true;
        self.last_error = None;
        let target = self.target_steps();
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
        let mut built = match config.build(self.ctx.clone()) {
            Ok(built) => built,
            Err(err) => {
                log::error!("Failed to build scenario {scenario_id:?}: {err}");
                self.is_running = false;
                self.last_error = Some(err.clone());
                return Err(err);
            }
        };
        let run = built.start(built.stop_rule);
        let target = run.expected_end(0);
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
        self.overlay = scene_overlay(&built, &run);
        self.scene_geometry = None;
        self.built = built;
        self.run = run;
        self.is_unloaded = false;
        self.is_running = false;
        self.last_error = None;
        self.readback = ProbeReadback::default();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        self.last_ntff_eval_step = 0;
        self.live_ntff_frame_counter = 0;
        self.selected_plot_idx = 0;
        self.grid_rebind_needed = true;
        self.records[scenario_index(scenario_id)].target_steps = target;
        Ok(())
    }
}
