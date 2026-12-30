//! Why a trace or a piece of a board can't be simulated.

use pcb_features::FeatureError;
use pcb_import::PcbImportError;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error)]
pub enum Pcb3dError {
    /// The board or the trace, before anything is built.
    #[error(transparent)]
    Features(#[from] FeatureError),

    #[error("3D FDTD scene error: {0}")]
    Simulation(String),
}

impl From<PcbImportError> for Pcb3dError {
    fn from(error: PcbImportError) -> Self {
        Self::Features(error.into())
    }
}
