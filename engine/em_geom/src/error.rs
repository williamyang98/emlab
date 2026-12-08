use thiserror::Error;

/// Errors returned by `em_geom` during geometry validation, meshing, or rasterisation.
///
/// Solver-specific failures belong in each adapter's own error type, which wraps this one.
#[derive(Debug, Error)]
pub enum GeomError {
    #[error("Invalid material: {0}")]
    InvalidMaterial(String),
    #[error("Invalid primitive: {0}")]
    InvalidPrimitive(String),
    #[error("Invalid scene: {0}")]
    InvalidScene(String),
    #[error("Invalid mesh configuration: {0}")]
    InvalidMeshConfig(String),
    #[error("Meshing failed on axis {axis}: {message}")]
    MeshingFailed { axis: &'static str, message: String },
    #[error("Grid index error: {0}")]
    Index(String),
    #[error("Rasterisation error: {0}")]
    Rasterise(String),
}

pub type GeomResult<T> = Result<T, GeomError>;
