//! Why a trace can't be found or measured.

use pcb_import::PcbImportError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum FeatureError {
    /// The board itself is wrong, or lacks something that was asked for.
    #[error(transparent)]
    Board(#[from] PcbImportError),

    #[error("trace path error: {0}")]
    PathNotFound(String),

    /// No port fits where it is asked for, or nowhere.
    #[error("{0}")]
    NoPort(String),

    /// A cut that doesn't go through the trace.
    #[error("{0}")]
    MissedTrace(String),
}
