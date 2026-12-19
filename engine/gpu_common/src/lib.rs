//! Shared WebGPU plumbing for the solver, the visualiser and the Python bindings.
//!
//! - **Async execution**: `GpuContext` owns the device and queue; `GpuStream` orders work on it
//!   like a CUDA stream, `GpuEvent` marks a point in a stream, and `GpuReadback<T>` copies a
//!   buffer back to the CPU without stalling.
//! - **Buffers**: `StagingPool` and `UploadArenaPool` recycle upload and readback buffers;
//!   `NdGpuArray` is an n-dimensional array in VRAM, bound through `GpuBufferBinding`.
//! - **Memory**: `memory` lists live GPU memory by the scope and source line that allocated it; create
//!   buffers and textures through its `TrackedDevice`. Its `MemorySnapshot` adds CPU memory.
//! - **Polling**: `PollMode::Background` (native) polls the device on a parked background
//!   thread, so Rust `async` and Python `asyncio` wake without spinning; `PollMode::Manual`
//!   (always on `wasm32`, where the browser resolves completions) leaves it to
//!   `GpuContext::poll_once` or a blocking wait.
//! - **Profiling**: `profiler` records CPU scopes (`profile_scope!`) and GPU pass timestamps
//!   (`profiler::begin_compute_pass`), and places both on one CPU clock.
//! - **Other**: `Camera2D`, and with the `tests` feature a shared test device
//!   (`tests::get_test_context`).

pub mod bindings;
pub mod camera_2d;
pub mod context;
pub mod error;
pub mod memory;
pub mod mesh;
pub mod ndgpuarray;
pub mod poller;
pub mod primitives;
pub mod profiler;
pub mod staging;
pub mod stream;

pub use context::GpuContext;
pub use error::{GpuError, MaybeSend, MaybeSync};
pub use poller::PollMode;
pub use staging::{StagingPool, StagingPoolStats, UploadArenaPool, UploadPoolStats};
pub use stream::{
    BytesDecoder, FnDecoder, GpuEvent, GpuReadback, GpuStream, PodVecDecoder, ReadbackDecoder,
    StreamScope,
};

#[cfg(feature = "tests")]
pub mod tests;
