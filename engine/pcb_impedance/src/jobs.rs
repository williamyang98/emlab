//! The jobs that make and solve a [`TracePlan`] on the [`job_pool`], one for each thing that can be done on its own.
//!
//! The board and the plan are [`Shared`], so that a Web Worker gets each of them once. A cut is meshed in its job.
//!
//! @design(trace_impedance)
//! @design(web_workers)

use job_pool::{Job, JobContext, JobError, Shared};
use serde::{Deserialize, Serialize};

use pcb_features::FeatureError;
use pcb_import::PcbBoard;

use crate::{
    config::ProfileConfig,
    cross_section::{CachedSliceImpedance, SliceCache},
    error::ImpedanceError,
    plan::{TracePlan, TraceSegment},
    score::CutScore,
    solved::SolvedLumped,
};

/// Finds the path of a net or of the two of a pair, and splits it into places to solve.
#[derive(Serialize, Deserialize)]
pub struct PlanTrace {
    pub board: Shared<PcbBoard>,
    pub nets: Vec<String>,
    pub config: ProfileConfig,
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

/// [`TracePlan::score_cut`] of one of the cross-sections in [`TracePlan::segments`].
#[derive(Serialize, Deserialize)]
pub(crate) struct ScoreCut {
    pub plan: Shared<TracePlan>,
    pub segment: usize,
}

/// Lets Web Workers run them, and those of the vias.
pub fn register_jobs() {
    via_25d::register_jobs();
    job_pool::register_shared::<PcbBoard>();
    job_pool::register_shared::<TracePlan>();
    job_pool::register::<PlanTrace>();
    job_pool::register::<ScoreCut>();
    job_pool::register::<SolveCut>();
    job_pool::register::<SolveViaCoupling>();
    job_pool::register::<SolveLumped>();
}

impl Job for PlanTrace {
    const NAME: &'static str = "plan a trace";
    type Output = TracePlan;
    type Error = ImpedanceError;

    fn run(self, _: &JobContext) -> Result<TracePlan, JobError<ImpedanceError>> {
        let Self { board, nets, config } = self;
        let plan = match &nets[..] {
            [net] => TracePlan::single_ended(board, net, &config),
            [pos, neg] => TracePlan::differential(board, pos, neg, &config),
            _ => Err(FeatureError::PathNotFound(format!("a trace has one net or two, not {}", nets.len())).into()),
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
    type Error = ImpedanceError;

    fn run(self, _: &JobContext) -> Result<CachedSliceImpedance, JobError<ImpedanceError>> {
        let Some(TraceSegment::CrossSection(cut)) = self.plan.segments.get(self.segment) else {
            return Err(wrong_piece());
        };
        self.plan.solve_cut(cut, &mut SliceCache::new()).map_err(JobError::Failed)
    }
}

impl Job for ScoreCut {
    const NAME: &'static str = "score the copper in a cut";
    type Output = CutScore;
    type Error = ImpedanceError;

    fn run(self, _: &JobContext) -> Result<CutScore, JobError<ImpedanceError>> {
        let Some(TraceSegment::CrossSection(cut)) = self.plan.segments.get(self.segment) else {
            return Err(wrong_piece());
        };
        self.plan.score_cut(cut).map_err(JobError::Failed)
    }
}

impl Job for SolveViaCoupling {
    const NAME: &'static str = "solve the coupling at a via";
    type Output = [f64; 2];
    type Error = ImpedanceError;

    fn run(self, _: &JobContext) -> Result<[f64; 2], JobError<ImpedanceError>> {
        let Some(TraceSegment::ViaJump(via)) = self.plan.segments.get(self.segment) else {
            return Err(wrong_piece());
        };
        Ok(self.plan.via_coupling_f(via))
    }
}

impl Job for SolveLumped {
    const NAME: &'static str = "solve a pad, branch or gap";
    type Output = SolvedLumped;
    type Error = ImpedanceError;

    fn run(mut self, _: &JobContext) -> Result<SolvedLumped, JobError<ImpedanceError>> {
        let lumped = self.plan.lumped.get(self.lumped).ok_or_else(wrong_piece)?;
        self.plan.solve_lumped(lumped, &mut self.cuts).map_err(JobError::Failed)
    }
}
