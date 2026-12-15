//! Structured error type ([`FdtdError`]) for `ec_fdtd_3d`.
//!
//! All fallible setup, baking, source, probe, runtime I/O, streaming, and rendering operations
//! return [`FdtdResult<T>`] instead of panicking or returning untyped `String` errors so Rust,
//! Python (`PyValueError` / `PyMemoryError` / `PyRuntimeError`), and WASM callers receive
//! structured, actionable diagnostics.

use gpu_common::GpuError;
use thiserror::Error;

use crate::field_component::FieldTarget;

/// Convenience alias for `Result<T, FdtdError>`.
pub type FdtdResult<T> = Result<T, FdtdError>;

/// Structured error type for `ec_fdtd_3d`.
#[derive(Debug, Clone, Error)]
pub enum FdtdError {
    /// Invalid grid dimensions, cell spacing, Courant number, or timestep `dt`.
    #[error("Invalid grid configuration: {0}")]
    InvalidGrid(String),

    /// Invalid CPML thickness or absorber parameters.
    #[error("Invalid CPML configuration: {0}")]
    InvalidPml(String),

    /// Non-finite or unphysical material array values (`epsilon_r`, `sigma_k`, `mu_r`).
    #[error("Invalid material specification: {0}")]
    InvalidMaterial(String),

    /// Invalid PEC sheet, lumped RLC element, or geometry index overflow.
    #[error("Invalid geometry/lumped element: {0}")]
    InvalidGeometry(String),

    /// Invalid [`ContinuousScene`](crate::ContinuousScene) shape, region or value.
    #[error("Invalid scene: {0}")]
    InvalidScene(String),

    /// Invalid [`Mesher`](crate::Mesher) settings, or a scene the mesher cannot discretise.
    #[error("Meshing failed: {0}")]
    Meshing(String),

    /// Invalid current source specification.
    #[error("Invalid source specification: {0}")]
    InvalidSource(String),

    /// Source handle does not refer to a source registered on this simulation.
    #[error("SourceHandle({index}) out of bounds (num_sources={num_sources})")]
    InvalidSourceHandle { index: usize, num_sources: usize },

    /// Invalid scalar/vector probe specification or probe handle mismatch.
    #[error("Invalid probe specification: {0}")]
    InvalidProbe(String),

    /// Invalid microstrip/planar port specification.
    #[error("Invalid port specification: {0}")]
    InvalidPort(String),

    /// Out-of-bounds offset/size/stride or duplicate stream channel.
    #[error("Invalid field range or channel: {0}")]
    InvalidRange(String),

    /// Caller attempted to mutate a read-only [`FieldTarget`] via `write_data`.
    #[error("FieldTarget {0:?} is read-only and cannot be mutated via write_data")]
    ReadOnlyField(FieldTarget),

    /// Input array shape does not match the target [`crate::render::WriteSpec`] or grid shape.
    #[error("Shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    /// Requested GPU buffer size exceeds the active device's `max_buffer_size` limit.
    #[error(
        "Requested GPU buffer ({requested_bytes} bytes) exceeds device max_buffer_size ({max_bytes} bytes)"
    )]
    BufferTooLarge {
        requested_bytes: u64,
        max_bytes: u64,
    },

    /// Render target or custom shader error.
    #[error("Render error: {0}")]
    Render(String),

    /// Underlying WebGPU / stream / staging / readback error from `gpu_common`.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

impl From<FdtdError> for String {
    fn from(err: FdtdError) -> Self {
        err.to_string()
    }
}
