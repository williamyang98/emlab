//! Validation scenarios for [`electrothermal_25d`]: how warm a trace gets, against the charts of IPC-2152 and a 3D solver,
//! and whether both ways to solve the equations find the same.
//!
//! [`ScenarioId`] lists them, and `test_catalog` runs them with all others, for `cargo test`, `bench_scenarios` and the
//! app. How close they are is in `web_app/docs/validation/power.md`.
//!
//! A scenario has several boards, each of which is a job for the pool. [`ScenarioId::start`] returns something to poll, so
//! nothing here waits or draws.

mod board;
pub mod brooks_adam;
mod checks;
pub mod ipc_2152;
mod methods;
pub mod multilayer;

use job_pool::JobHandle;
use sim_report::{ComparedWith, Report, Tier};

use board::{HeatTrace, Rise};
use brooks_adam::Group;
use ipc_2152::Chart;
use multilayer::Reference;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioId {
    /// Traces of several widths and currents.
    Ipc2152Chart(Chart),
    /// Boards of other materials and thicknesses than those of the charts.
    Ipc2152Boards,
    /// Against a 3D solver.
    BrooksAdam(Group),
    /// Boards of four layers.
    Multilayer(Reference),
    /// The same meshes, solved in two ways.
    Methods,
}

impl ScenarioId {
    /// In the order to show them.
    pub const ALL: [Self; 11] = [
        Self::Ipc2152Chart(Chart::Outer2Oz),
        Self::Ipc2152Chart(Chart::Outer3Oz),
        Self::Ipc2152Chart(Chart::Inner2Oz),
        Self::Ipc2152Boards,
        Self::BrooksAdam(Group::SingleTrace),
        Self::BrooksAdam(Group::CopperNearby),
        Self::BrooksAdam(Group::TestBoard),
        Self::Multilayer(Reference::Ipc2152),
        Self::Multilayer(Reference::Adam),
        Self::Multilayer(Reference::Formula),
        Self::Methods,
    ];

    /// `<namespace>/<case>`.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Ipc2152Chart(Chart::Outer2Oz) => "ipc_2152/outer_2oz",
            Self::Ipc2152Chart(Chart::Outer3Oz) => "ipc_2152/outer_3oz",
            Self::Ipc2152Chart(Chart::Inner2Oz) => "ipc_2152/inner_2oz",
            Self::Ipc2152Boards => "ipc_2152/other_boards",
            Self::BrooksAdam(Group::SingleTrace) => "trace_heat_3d/single",
            Self::BrooksAdam(Group::CopperNearby) => "trace_heat_3d/copper_nearby",
            Self::BrooksAdam(Group::TestBoard) => "trace_heat_3d/test_board",
            Self::Multilayer(Reference::Ipc2152) => "four_layers/ipc_2152",
            Self::Multilayer(Reference::Adam) => "four_layers/trace_over_planes",
            Self::Multilayer(Reference::Formula) => "four_layers/trace_between_planes",
            Self::Methods => "heat_solvers/direct_and_multigrid",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Ipc2152Chart(Chart::Outer2Oz) => "IPC-2152: trace on a board, 2 oz",
            Self::Ipc2152Chart(Chart::Outer3Oz) => "IPC-2152: trace on a board, 3 oz",
            Self::Ipc2152Chart(Chart::Inner2Oz) => "IPC-2152: trace inside a board, 2 oz",
            Self::Ipc2152Boards => "IPC-2152: thinner boards and FR-4",
            Self::BrooksAdam(Group::SingleTrace) => "Warm trace, in TRM's 3D too",
            Self::BrooksAdam(Group::CopperNearby) => "Warm trace near copper, in TRM's 3D",
            Self::BrooksAdam(Group::TestBoard) => "IPC-2152: test board in TRM's 3D",
            Self::Multilayer(Reference::Ipc2152) => "4 layers: IPC-2152 with planes",
            Self::Multilayer(Reference::Adam) => "4 layers: trace over planes, in 3D",
            Self::Multilayer(Reference::Formula) => "4 layers: trace between planes",
            Self::Methods => "Warm traces: direct or multigrid",
        }
    }

    pub fn category(self) -> &'static str {
        "Warm traces"
    }

    pub fn tier(self) -> Tier {
        Tier::Standard
    }

    pub fn compared_with(self) -> ComparedWith {
        match self {
            Self::Ipc2152Chart(_) | Self::Ipc2152Boards => ComparedWith::Measurement,
            Self::BrooksAdam(_) | Self::Multilayer(Reference::Adam) => ComparedWith::OtherProgram,
            // The correction for planes, which may be calculated
            Self::Multilayer(Reference::Ipc2152 | Reference::Formula) => ComparedWith::Formula,
            Self::Methods => ComparedWith::OtherSolver,
        }
    }

    fn cases(self) -> Vec<Case> {
        match self {
            Self::Ipc2152Chart(chart) => chart.cases(),
            Self::Ipc2152Boards => ipc_2152::board_cases(),
            Self::BrooksAdam(group) => group.cases(),
            Self::Multilayer(reference) => reference.cases(),
            Self::Methods => methods::cases(),
        }
    }

    /// `rises` has one entry for each of [`Self::cases`].
    fn report(self, rises: &[Vec<Rise>]) -> Report {
        match self {
            Self::Ipc2152Chart(chart) => chart.report(rises),
            Self::Ipc2152Boards => ipc_2152::board_report(rises),
            Self::BrooksAdam(group) => group.report(rises),
            Self::Multilayer(reference) => reference.report(rises),
            Self::Methods => methods::report(rises),
        }
    }

    /// Hands the boards to the job pool. `on_progress` is called when it is worth polling again, on any thread.
    pub fn start(self, on_progress: impl Fn() + Clone + Send + 'static) -> RunningScenario {
        let start = |case: Case| Solving::Running(job_pool::submit(case).on_done(on_progress.clone()));
        RunningScenario { id: self, boards: self.cases().into_iter().map(start).collect() }
    }
}

/// A board, and what is done to it.
type Case = HeatTrace;

enum Solving {
    Running(JobHandle<HeatTrace>),
    Done(Vec<Rise>),
}

/// A scenario that was started with [`ScenarioId::start`]. Dropping it stops it.
pub struct RunningScenario {
    id: ScenarioId,
    /// Empty once the report was given away.
    boards: Vec<Solving>,
}

impl RunningScenario {
    /// The part of the boards that are solved, from 0 to 1.
    pub fn progress(&self) -> f32 {
        let done = self.boards.iter().filter(|board| matches!(board, Solving::Done(_))).count();
        done as f32 / self.boards.len().max(1) as f32
    }

    /// The report once it is there, and `None` before and after that. Never blocks.
    pub fn poll(&mut self) -> Option<Result<Report, String>> {
        for board in &mut self.boards {
            let Solving::Running(job) = board else { continue };
            match job.try_take() {
                Some(Ok(rises)) => *board = Solving::Done(rises),
                Some(Err(why)) => {
                    self.boards.clear();
                    return Some(Err(why.to_string()));
                }
                None => {}
            }
        }
        let rises = self.boards.iter().map(|board| match board {
            Solving::Done(rises) => Some(rises.clone()),
            Solving::Running(_) => None,
        });
        let rises: Vec<_> = rises.collect::<Option<_>>()?;
        if rises.is_empty() {
            return None;
        }
        self.boards.clear();
        Some(Ok(self.id.report(&rises)))
    }
}

/// Lets Web Workers solve the boards.
pub fn register_jobs() {
    job_pool::register::<HeatTrace>();
}
