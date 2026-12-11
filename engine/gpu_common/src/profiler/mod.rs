//! CPU scopes and GPU pass timestamps on one timeline.
//!
//! - **CPU scopes**: [`crate::profile_scope!`] records a named span on the calling thread.
//! - **GPU passes**: [`begin_compute_pass`], called on the encoder a
//!   [`crate::GpuStream::with_encoder`] closure receives, times the pass with timestamp queries.
//!   This needs `wgpu::Features::TIMESTAMP_QUERY`, which [`crate::GpuContext::new`] requests when
//!   the adapter has it; elsewhere the pass is simply untimed.
//! - **Submissions**: while profiling is on, every stream flush records its CPU submit time and
//!   the CPU time its completion callback ran.
//! - **Clock offset**: GPU timestamps are on the GPU's own clock. Each submission bounds the
//!   offset to the CPU clock (the GPU cannot start before `queue.submit`, or finish after the
//!   completion callback), and [`ClockSync`] intersects those bounds per device.
//!
//! Profiling is off until [`set_enabled`]`(true)`. Call [`collect`] regularly (e.g. once per UI
//! frame) to take everything recorded since the last call; each buffer is bounded and drops its
//! oldest entries if nobody collects. GPU results arrive once the device has been polled, which
//! the background poller does on native and the browser does on `wasm32`; with
//! [`crate::PollMode::Manual`] the host's `poll_once` calls drive it.

mod clock;
mod cpu;
mod gpu;
mod summary;
mod sync;

use std::sync::atomic::{AtomicBool, Ordering};

pub use clock::now_ns;
pub use cpu::{CpuLaneInfo, CpuScope, CpuScopeRecord};
pub(crate) use gpu::{ActiveStreamGuard, DeviceProfiler, StreamTimings};
pub use gpu::{ClockStatus, GpuScopeRecord, SubmissionRecord, begin_compute_pass};
pub use summary::{ProfileSummary, ScopeStats, SubmissionStats};
pub use sync::{ClockSync, OffsetEstimate};

/// Device features the profiler uses. [`crate::GpuContext::new`] requests whichever of these the
/// adapter supports; a host creating its own device (e.g. `eframe`) should do the same.
pub const OPTIONAL_FEATURES: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Turns recording on or off for the whole process.
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Records that were lost because a buffer filled up or a readback failed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DroppedCounts {
    /// CPU scopes dropped because a thread recorded more than its buffer holds between collects.
    pub cpu_scopes: u64,
    /// Passes left untimed because one submission used up its query budget.
    pub gpu_passes: u64,
    /// Submissions dropped because too many were waiting to be collected.
    pub submissions: u64,
    /// Timestamp readbacks that failed or were cancelled.
    pub failed_readbacks: u64,
}

/// Everything recorded since the previous [`collect`].
#[derive(Clone, Debug, Default)]
pub struct ProfileBatch {
    /// Every thread that has recorded scopes and is still running, or had scopes to report.
    pub cpu_lanes: Vec<CpuLaneInfo>,
    pub cpu_scopes: Vec<CpuScopeRecord>,
    pub gpu_scopes: Vec<GpuScopeRecord>,
    pub submissions: Vec<SubmissionRecord>,
    /// One entry per live device.
    pub clocks: Vec<ClockStatus>,
    pub dropped: DroppedCounts,
}

impl ProfileBatch {
    /// Appends a later batch, keeping its lanes and clock status as the current ones.
    pub fn append(&mut self, later: ProfileBatch) {
        self.cpu_lanes = later.cpu_lanes;
        self.clocks = later.clocks;
        self.cpu_scopes.extend(later.cpu_scopes);
        self.gpu_scopes.extend(later.gpu_scopes);
        self.submissions.extend(later.submissions);
        self.dropped.cpu_scopes += later.dropped.cpu_scopes;
        self.dropped.gpu_passes += later.dropped.gpu_passes;
        self.dropped.submissions += later.dropped.submissions;
        self.dropped.failed_readbacks += later.dropped.failed_readbacks;
    }

    /// Per-scope statistics over this batch; `Display` prints them as text tables.
    pub fn summary(&self) -> ProfileSummary {
        ProfileSummary::from_batch(self)
    }
}

/// Takes every CPU scope recorded, and every submission whose GPU timestamps and completion
/// time have both come back, since the previous call.
///
/// Submissions still in flight stay queued for a later call.
pub fn collect() -> ProfileBatch {
    let _scope = CpuScope::new("profiler::collect");
    let mut batch = ProfileBatch::default();
    for profiler in gpu::live_profilers() {
        profiler.collect_into(&mut batch);
    }
    cpu::drain_into(&mut batch);
    batch
}

/// Records a CPU scope named `$name` (a `&'static str`) from here to the end of the enclosing
/// block, while profiling is on.
#[macro_export]
macro_rules! profile_scope {
    ($name:expr) => {
        let _gpu_common_profile_scope = $crate::profiler::CpuScope::new($name);
    };
}
