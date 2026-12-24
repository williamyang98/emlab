//! Error types for PCB board import, validation, path tracing, and cross-section solving.

use job_pool::JobError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by [`crate::PcbBoard`] validation, manifest I/O, path tracing, and solving.
#[derive(Clone, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum PcbImportError {
    #[error("invalid board: {0}")]
    InvalidBoard(String),

    /// A file or folder that can't be read. [`Self::in_file`] adds the name of the file.
    #[error("{0}")]
    Unreadable(String),

    #[error("{file}: {reason}")]
    File { file: String, reason: String },

    #[error("unreadable JSON: {0}")]
    Manifest(String),

    #[error("trace path error: {0}")]
    PathNotFound(String),

    #[error("2D cross-section solver error: {0}")]
    Electrostatic(String),

    #[error("2.5D via solver error: {0}")]
    Via25d(String),

    /// Solved pieces that don't belong to the plan that they are joined for.
    #[error("wrong pieces for this trace: {0}")]
    WrongPieces(String),

    #[error("3D FDTD scene error: {0}")]
    Fdtd3d(String),

    /// A job was stopped or crashed.
    #[error("the calculation didn't finish: {0}")]
    Job(String),
}

impl From<serde_json::Error> for PcbImportError {
    fn from(error: serde_json::Error) -> Self {
        Self::Manifest(error.to_string())
    }
}

impl From<JobError<Self>> for PcbImportError {
    fn from(error: JobError<Self>) -> Self {
        match error {
            JobError::Failed(error) => error,
            other => Self::Job(other.to_string()),
        }
    }
}

impl PcbImportError {
    /// Names the file that this error is about.
    pub fn in_file(self, file: &str) -> Self {
        Self::File {
            file: file.to_owned(),
            reason: self.to_string(),
        }
    }
}

/// Far larger than any board, so a coordinate beyond it was misread.
const MAX_LENGTH_M: f64 = 10.0;

/// `value_m`, unless it can't be a position or size on a board.
pub(crate) fn checked_length(value_m: f64, text: &str) -> Result<f64, PcbImportError> {
    if value_m.abs() <= MAX_LENGTH_M {
        Ok(value_m)
    } else {
        Err(PcbImportError::Unreadable(format!("'{text}' is too large for a board")))
    }
}
