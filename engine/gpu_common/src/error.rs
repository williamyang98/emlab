use thiserror::Error;

/// Marker trait equal to `Send` on native targets and unconstrained on `wasm32` (where WebGPU
/// JS handles are `!Send`).
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Send> MaybeSend for T {}

#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}

#[cfg(target_arch = "wasm32")]
impl<T> MaybeSend for T {}

/// Marker trait equal to `Sync` on native targets and unconstrained on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSync: Sync {}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Sync> MaybeSync for T {}

#[cfg(target_arch = "wasm32")]
pub trait MaybeSync {}

#[cfg(target_arch = "wasm32")]
impl<T> MaybeSync for T {}

/// Structured error type for asynchronous GPU execution, staging, and readback operations.
#[derive(Debug, Clone, Error)]
pub enum GpuError {
    /// Failed to create an adapter or device.
    #[error("GPU initialization error: {0}")]
    Init(String),
    /// `wgpu::BufferSlice::map_async` failed.
    #[error("GPU buffer map_async error: {0}")]
    BufferAsync(String),
    /// Failed to obtain a mapped byte range after `map_async` succeeded.
    #[error("GPU get_mapped_range error: {0}")]
    MapRange(String),
    /// `wgpu::Device::poll` returned an error.
    #[error("GPU device poll error: {0}")]
    Poll(String),
    /// Caller attempted to wait on an event or readback whose originating `GpuStream` has not been
    /// submitted yet.
    #[error("GPU event/readback has not been submitted yet; call stream.flush() first")]
    NotSubmitted,
    /// Originating `GpuStream` was aborted before submission, or the handle was cancelled.
    #[error("GPU operation was cancelled before completion")]
    Cancelled,
    /// `GpuReadback` was already consumed by an earlier `try_take`, `.await`, or `wait_blocking`.
    #[error("GPU readback has already been consumed")]
    AlreadyConsumed,
    /// Invalid buffer size, offset alignment, or decoder shape mismatch.
    #[error("GPU validation error: {0}")]
    Validation(String),
    /// A bounded circular GPU-to-CPU readback ring is full and overwrite is disabled (e.g. WASM).
    #[error("GPU readback ring full: {0}")]
    RingFull(String),
}

impl From<wgpu::BufferAsyncError> for GpuError {
    fn from(err: wgpu::BufferAsyncError) -> Self {
        Self::BufferAsync(err.to_string())
    }
}

impl From<wgpu::PollError> for GpuError {
    fn from(err: wgpu::PollError) -> Self {
        Self::Poll(err.to_string())
    }
}
