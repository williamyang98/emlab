//! The analysis as a job, so that a page can go on meanwhile.
//!
//! @design(web_workers)

use job_pool::{Job, JobContext, JobError, Shared};
use pcb_import::PcbBoard;
use serde::{Deserialize, Serialize};

use crate::{PowerConfig, PowerError, PowerMesh, PowerResults, analyze, mesh::mesh};

/// [`analyze`].
#[derive(Serialize, Deserialize)]
pub struct AnalyzePower {
    pub board: Shared<PcbBoard>,
    pub config: PowerConfig,
}

impl Job for AnalyzePower {
    const NAME: &'static str = "find what a current does to a board";
    type Output = PowerResults;
    type Error = PowerError;

    fn run(self, _: &JobContext) -> Result<PowerResults, JobError<PowerError>> {
        analyze(&self.board, &self.config).map_err(JobError::Failed)
    }
}

/// Makes the [`PowerMesh`] of a board.
#[derive(Serialize, Deserialize)]
pub struct MeshPower {
    pub board: Shared<PcbBoard>,
    pub config: PowerConfig,
}

impl Job for MeshPower {
    const NAME: &'static str = "split the copper of a board into cells";
    type Output = PowerMesh;
    type Error = PowerError;

    fn run(self, _: &JobContext) -> Result<PowerMesh, JobError<PowerError>> {
        mesh(&self.board, &self.config).map_err(JobError::Failed)
    }
}

/// Lets Web Workers run them.
pub fn register_jobs() {
    job_pool::register_shared::<PcbBoard>();
    job_pool::register::<AnalyzePower>();
    job_pool::register::<MeshPower>();
}
