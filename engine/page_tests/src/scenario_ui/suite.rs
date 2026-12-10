//! Running scenarios one after another: the whole suite, the failed ones, or every mesh.

use ec_fdtd_scenarios::{
    ScenarioId, cases::terminated_line::MeshConvergencePoint, report::MetricStatus,
};

use super::{
    MESH_TAB, SUITE_TAB, ScenarioDriver, ScenarioRunState, SuiteRunner, SuiteSummary,
    scenario_index,
};
use crate::mesh_comparison::{self, MeshChart};

impl ScenarioDriver {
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

    /// Starts a non-blocking sequential run across all built-in scenarios in [`ScenarioId::ALL`].
    pub fn start_run_all(&mut self) {
        self.start_suite_queue(ScenarioId::ALL.to_vec(), true);
    }

    /// Runs every mesh of the terminated line and shows their comparison.
    pub fn start_mesh_comparison(&mut self) {
        self.start_suite_queue(mesh_comparison::mesh_scenarios(), false);
        self.pending_focus.push(MESH_TAB);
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

    /// Starts a non-blocking sequential run over scenarios that previously failed or errored.
    pub fn start_rerun_failed(&mut self) {
        let failed: Vec<ScenarioId> = self
            .records
            .iter()
            .filter(|r| {
                matches!(
                    r.state,
                    ScenarioRunState::Failed | ScenarioRunState::Error(_)
                )
            })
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
            if matches!(
                rec.state,
                ScenarioRunState::Queued | ScenarioRunState::Running { .. }
            ) {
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

    pub(super) fn start_suite_queue(&mut self, queue: Vec<ScenarioId>, reset_all_records: bool) {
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
        self.pending_focus.push(SUITE_TAB);
        self.auto_stop_at_target = true;
        self.last_error = None;
        self.launch_current_suite_item();
    }

    pub(super) fn launch_current_suite_item(&mut self) {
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
}
