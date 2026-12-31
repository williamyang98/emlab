//! The analysis as a job, so that a page can go on meanwhile.
//!
//! @design(web_workers)

use job_pool::{Job, JobContext, JobError, Shared};
use pcb_import::PcbBoard;
use serde::{Deserialize, Serialize};

use crate::{PowerConfig, PowerError, PowerResults, analyze};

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

/// Lets Web Workers run it.
pub fn register_jobs() {
    job_pool::register_shared::<PcbBoard>();
    job_pool::register::<AnalyzePower>();
}
