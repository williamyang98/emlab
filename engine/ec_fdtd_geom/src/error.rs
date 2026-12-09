use thiserror::Error;

/// Errors returned by the FDTD adapter: either a solver-neutral geometry error from `em_geom`,
/// or an `ec_fdtd_3d` setup validation error raised while lowering into a `DiscreteScene`.
#[derive(Debug, Error)]
pub enum FdtdGeomError {
    #[error(transparent)]
    Geom(#[from] em_geom::GeomError),
    #[error("FDTD setup error: {0}")]
    Fdtd(#[from] ec_fdtd_3d::FdtdError),
    #[error("GPU readback error: {0}")]
    Gpu(gpu_common::GpuError),
}

pub type FdtdGeomResult<T> = Result<T, FdtdGeomError>;
