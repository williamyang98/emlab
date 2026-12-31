//! The jobs that make and solve a [`TracePlan`] on the [`job_pool`], one for each thing that can be done on its own, and
//! the one that finds what a current does to a board.
//!
//! The board and the plan are [`Shared`], so that a Web Worker gets each of them once. A cut is meshed in its job.
//!
//! @design(trace_impedance)
//! @design(web_workers)
//! @design(board_power)

use job_pool::{Job, JobContext, JobError, Shared, SharedData};
use serde::{Deserialize, Serialize};

use crate::{
    PcbImportError, SolvedLumped, TracePlan, TraceSegment,
    board::PcbBoard,
    power::{self, PowerConfig, PowerError, PowerResults},
    slicer::{CachedSliceImpedance, CrossSectionConfig, SliceCache},
};

impl SharedData for PcbBoard {
    const NAME: &'static str = "board";
}

impl SharedData for TracePlan {
    const NAME: &'static str = "trace plan";
}

/// Finds the path of a net or of the two of a pair, and splits it into places to solve.
#[derive(Serialize, Deserialize)]
pub struct PlanTrace {
    pub board: Shared<PcbBoard>,
    pub nets: Vec<String>,
    pub config: CrossSectionConfig,
}

/// One of the cross-sections in [`TracePlan::segments`].
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveCut {
    pub plan: Shared<TracePlan>,
    pub segment: usize,
}

/// [`SolvedVia::pair_coupling_f`](crate::SolvedVia::pair_coupling_f) of one of the vias in [`TracePlan::segments`]. The
/// fields of a via are jobs of [`via_25d`].
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveViaCoupling {
    pub plan: Shared<TracePlan>,
    pub segment: usize,
}

/// One of [`TracePlan::lumped`].
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveLumped {
    pub plan: Shared<TracePlan>,
    pub lumped: usize,
    /// The cuts of the whole path. Pads don't need them.
    pub cuts: SliceCache,
}

/// [`power::analyze`].
#[derive(Serialize, Deserialize)]
pub struct AnalyzePower {
    pub board: Shared<PcbBoard>,
    pub config: PowerConfig,
}

/// Lets Web Workers run them, and those of the vias.
pub fn register_jobs() {
    via_25d::register_jobs();
    job_pool::register_shared::<PcbBoard>();
    job_pool::register_shared::<TracePlan>();
    job_pool::register::<PlanTrace>();
    job_pool::register::<SolveCut>();
    job_pool::register::<SolveViaCoupling>();
    job_pool::register::<SolveLumped>();
    job_pool::register::<AnalyzePower>();
}

impl Job for PlanTrace {
    const NAME: &'static str = "plan a trace";
    type Output = TracePlan;
    type Error = PcbImportError;

    fn run(self, _: &JobContext) -> Result<TracePlan, JobError<PcbImportError>> {
        let Self { board, nets, config } = self;
        let plan = match &nets[..] {
            [net] => TracePlan::single_ended(board, net, &config),
            [pos, neg] => TracePlan::differential(board, pos, neg, &config),
            _ => Err(PcbImportError::PathNotFound(format!("a trace has one net or two, not {}", nets.len()))),
        };
        plan.map_err(JobError::Failed)
    }
}

impl Job for AnalyzePower {
    const NAME: &'static str = "find what a current does to a board";
    type Output = PowerResults;
    type Error = PowerError;

    fn run(self, _: &JobContext) -> Result<PowerResults, JobError<PowerError>> {
        power::analyze(&self.board, &self.config).map_err(JobError::Failed)
    }
}

fn wrong_piece<E>() -> JobError<E> {
    JobError::Crashed("the plan has something else there".to_owned())
}

impl Job for SolveCut {
    const NAME: &'static str = "solve a cut";
    type Output = CachedSliceImpedance;
    type Error = PcbImportError;

    fn run(self, _: &JobContext) -> Result<CachedSliceImpedance, JobError<PcbImportError>> {
        let Some(TraceSegment::CrossSection(cut)) = self.plan.segments.get(self.segment) else {
            return Err(wrong_piece());
        };
        self.plan.solve_cut(cut, &mut SliceCache::new()).map_err(JobError::Failed)
    }
}

impl Job for SolveViaCoupling {
    const NAME: &'static str = "solve the coupling at a via";
    type Output = [f64; 2];
    type Error = PcbImportError;

    fn run(self, _: &JobContext) -> Result<[f64; 2], JobError<PcbImportError>> {
        let Some(TraceSegment::ViaJump(via)) = self.plan.segments.get(self.segment) else {
            return Err(wrong_piece());
        };
        Ok(self.plan.via_coupling_f(via))
    }
}

impl Job for SolveLumped {
    const NAME: &'static str = "solve a pad, branch or gap";
    type Output = SolvedLumped;
    type Error = PcbImportError;

    fn run(mut self, _: &JobContext) -> Result<SolvedLumped, JobError<PcbImportError>> {
        let lumped = self.plan.lumped.get(self.lumped).ok_or_else(wrong_piece)?;
        self.plan.solve_lumped(lumped, &mut self.cuts).map_err(JobError::Failed)
    }
}
