//! Error types for PCB board import, validation, path tracing, and cross-section solving.

use thiserror::Error;

/// Errors returned by [`crate::PcbBoard`] validation, manifest I/O, path tracing, and solving.
#[derive(Debug, Error)]
pub enum PcbImportError {
    #[error("invalid board: {0}")]
    InvalidBoard(String),

    #[error("manifest serialisation error: {0}")]
    Manifest(#[from] serde_json::Error),

    #[error("trace path error: {0}")]
    PathNotFound(String),

    #[error("2D cross-section solver error: {0}")]
    Electrostatic(String),

    #[error("2.5D via solver error: {0}")]
    Via25d(String),

    #[error("3D FDTD scene error: {0}")]
    Fdtd3d(String),
}
