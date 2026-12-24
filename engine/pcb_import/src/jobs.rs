//! The jobs that make and solve a [`TracePlan`] on the [`job_pool`], one for each thing that can be done on its own.
//!
//! The board and the plan are [`Shared`], so that a Web Worker gets each of them once. A cut is meshed in its job.
//!
//! @design(trace_impedance)
//! @design(web_workers)

use job_pool::{Job, JobContext, JobError, Shared, SharedData};
use serde::{Deserialize, Serialize};

use crate::{
    PcbImportError, SolvedLumped, SolvedVia, TracePlan, TraceSegment,
    board::PcbBoard,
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

/// One of the vias in [`TracePlan::segments`].
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveVia {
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

/// Lets Web Workers run them.
pub fn register_jobs() {
    job_pool::register_shared::<PcbBoard>();
    job_pool::register_shared::<TracePlan>();
    job_pool::register::<PlanTrace>();
    job_pool::register::<SolveCut>();
    job_pool::register::<SolveVia>();
    job_pool::register::<SolveLumped>();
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

impl Job for SolveVia {
    const NAME: &'static str = "solve a via";
    type Output = Box<SolvedVia>;
    type Error = PcbImportError;

    fn run(self, _: &JobContext) -> Result<Box<SolvedVia>, JobError<PcbImportError>> {
        let Some(TraceSegment::ViaJump(via)) = self.plan.segments.get(self.segment) else {
            return Err(wrong_piece());
        };
        self.plan.solve_via(via, &via.model).map(Box::new).map_err(JobError::Failed)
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
