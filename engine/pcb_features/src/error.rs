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

    /// [`TraceConfig::tolerance`](crate::TraceConfig::tolerance) can't be that.
    #[error("what is ignored can change the impedance by 0 to {} %, not by {} %", largest * 100.0, given * 100.0)]
    Tolerance { given: f64, largest: f64 },

    /// A cut that doesn't go through the trace.
    #[error("{0}")]
    MissedTrace(String),
}
