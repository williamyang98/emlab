//! Each scenario's run state in the suite, and the suite's totals.

use ec_fdtd_scenarios::{
    ScenarioId,
    cases::terminated_line::MeshConvergencePoint,
    report::{MetricStatus, PolarPlotData, RadiationPattern3D, Report},
};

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

/// Cached run status and latest evaluated [`Report`] for one built-in scenario.
#[derive(Clone, Debug)]
pub struct ScenarioRunRecord {
    pub id: ScenarioId,
    pub state: ScenarioRunState,
    pub steps_completed: usize,
    pub target_steps: usize,
    pub report: Option<Report>,
    pub polar_plots: Vec<PolarPlotData>,
    pub radiation_pattern: Option<RadiationPattern3D>,
    /// Whether `report` is of the scenario as its headless test has it, not of an edited one.
    pub is_as_declared: bool,
    /// What a mesh-convergence scenario measured, for comparing meshes.
    pub mesh_convergence: Option<MeshConvergencePoint>,
}

impl ScenarioRunRecord {
    pub(super) fn new(id: ScenarioId) -> Self {
        Self {
            id,
            state: ScenarioRunState::NotRun,
            steps_completed: 0,
            target_steps: 0,
            report: None,
            polar_plots: Vec::new(),
            radiation_pattern: None,
            is_as_declared: false,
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
