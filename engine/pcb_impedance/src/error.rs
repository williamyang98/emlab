//! Why the impedance of a trace can't be found.

use job_pool::JobError;
use pcb_features::FeatureError;
use pcb_import::PcbImportError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum ImpedanceError {
    /// The board or the trace, before anything is solved.
    #[error(transparent)]
    Features(#[from] FeatureError),

    #[error("2D cross-section solver error: {0}")]
    Electrostatic(String),

    #[error("2.5D via solver error: {0}")]
    Via25d(String),

    /// Solved pieces that don't belong to the plan that they are joined for.
    #[error("wrong pieces for this trace: {0}")]
    WrongPieces(String),

    /// A job was stopped or crashed.
    #[error("the calculation didn't finish: {0}")]
    Job(String),
}

impl From<PcbImportError> for ImpedanceError {
    fn from(error: PcbImportError) -> Self {
        Self::Features(error.into())
    }
}

impl From<JobError<Self>> for ImpedanceError {
    fn from(error: JobError<Self>) -> Self {
        match error {
            JobError::Failed(error) => error,
            other => Self::Job(other.to_string()),
        }
    }
}
