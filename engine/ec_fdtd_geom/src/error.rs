use thiserror::Error;

/// Errors returned by `ec_fdtd_geom` during geometry validation, meshing, or rasterisation.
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
    #[error("Rasterisation error: {0}")]
    Rasterise(String),
    #[error("FDTD setup error: {0}")]
    Fdtd(#[from] ec_fdtd_3d::FdtdError),
}

pub type GeomResult<T> = Result<T, GeomError>;
