use std::fmt;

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
#[derive(Debug, Clone)]
pub enum GpuError {
    /// Failed to create an adapter or device.
    Init(String),
    /// `wgpu::BufferSlice::map_async` failed.
    BufferAsync(String),
    /// Failed to obtain a mapped byte range after `map_async` succeeded.
    MapRange(String),
    /// `wgpu::Device::poll` returned an error.
    Poll(String),
    /// Caller attempted to wait on an event or readback whose originating `GpuStream` has not been
    /// submitted yet.
    NotSubmitted,
    /// Originating `GpuStream` was aborted before submission, or the handle was cancelled.
    Cancelled,
    /// `GpuReadback` was already consumed by an earlier `try_take`, `.await`, or `wait_blocking`.
    AlreadyConsumed,
    /// Invalid buffer size, offset alignment, or decoder shape mismatch.
    Validation(String),
    /// A bounded circular GPU-to-CPU readback ring is full and overwrite is disabled (e.g. WASM).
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

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Init(msg) => write!(f, "GPU initialization error: {msg}"),
            Self::BufferAsync(msg) => write!(f, "GPU buffer map_async error: {msg}"),
            Self::MapRange(msg) => write!(f, "GPU get_mapped_range error: {msg}"),
            Self::Poll(msg) => write!(f, "GPU device poll error: {msg}"),
            Self::NotSubmitted => write!(
                f,
                "GPU event/readback has not been submitted yet; call stream.submit() first"
            ),
            Self::Cancelled => write!(f, "GPU operation was cancelled before completion"),
            Self::AlreadyConsumed => write!(f, "GPU readback has already been consumed"),
            Self::Validation(msg) => write!(f, "GPU validation error: {msg}"),
            Self::RingFull(msg) => write!(f, "GPU readback ring full: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}
