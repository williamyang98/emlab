//! Why a board or a file of it can't be used.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Why files don't make a board, or why a [`PcbBoard`](crate::PcbBoard) is invalid.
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
}

impl From<serde_json::Error> for PcbImportError {
    fn from(error: serde_json::Error) -> Self {
        Self::Manifest(error.to_string())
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
