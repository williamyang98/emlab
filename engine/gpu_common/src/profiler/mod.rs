//! CPU scopes and GPU pass timestamps on one timeline.
//!
//! - **CPU scopes**: [`crate::profile_scope!`] records a named span on the calling thread. `scope::scope!` does the
//!   same in crates without this one, and the [`job_pool`] opens one for each job.
//! - **GPU passes**: [`begin_compute_pass`], called on the encoder a
//!   [`crate::GpuStream::with_encoder`] closure receives, times the pass with timestamp queries.
//!   This needs `wgpu::Features::TIMESTAMP_QUERY`, which [`crate::GpuContext::new`] requests when
//!   the adapter has it; elsewhere the pass is simply untimed.
//! - **Submissions**: while profiling is on, every stream flush records its CPU submit time and
//!   the CPU time its completion callback ran.
//! - **Clock offset**: GPU timestamps are on the GPU's own clock. Each submission bounds the
//!   offset to the CPU clock (the GPU cannot start before `queue.submit`, or finish after the
//!   completion callback), and [`ClockSync`] intersects those bounds per device.
//! - **Waits**: blocking waits and awaited readbacks or events record how long the CPU waited
//!   and which submission it waited on, so [`Utilisation`] can tell a GPU idle because the CPU
//!   was blocked from one idle for lack of work.
//!
//! - **Sessions**: [`session`] marks a named stretch of work, such as one test run, and with
//!   [`set_sessions_only`] limits recording to open sessions.
//!
//! Profiling is off until [`set_enabled`]`(true)`. Call [`collect`] regularly (e.g. once per UI
//! frame) to take everything recorded since the last call; each buffer is bounded and drops its
//! oldest entries if nobody collects. A [`Recorder`] does that for one whole run. GPU results arrive once the device has been polled, which
//! the background poller does on native and the browser does on `wasm32`; with
//! [`crate::PollMode::Manual`] the host's `poll_once` calls drive it.

mod cpu;
mod export;
mod gpu;
#[cfg(not(target_arch = "wasm32"))]
mod recorder;
mod summary;
mod sync;
mod utilisation;

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

pub use scope::timing::now_ns;
pub(crate) use cpu::record_wait;
pub use cpu::{CpuLaneInfo, CpuScope, CpuScopeRecord, WaitRecord};
pub use export::{chrome_trace, write_chrome_trace};
pub(crate) use gpu::{ActiveStreamGuard, DeviceProfiler, StreamTimings};
pub(crate) use gpu::live_devices;
pub use gpu::{
    ClockStatus, GpuScopeRecord, SubmissionRecord, begin_compute_pass, begin_render_pass,
};
#[cfg(not(target_arch = "wasm32"))]
pub use recorder::Recorder;
pub use summary::{ProfileSummary, ScopeStats, SubmissionStats};
pub use sync::{ClockSync, OffsetEstimate};
pub use utilisation::{
    DeviceUtilisation, GpuIdleGap, IdleCause, LaneUtilisation, Utilisation, WaitContext,
};

/// Device features the profiler uses. [`crate::GpuContext::new`] requests whichever of these the
/// adapter supports; a host creating its own device (e.g. `eframe`) should do the same.
pub const OPTIONAL_FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

static REQUESTED: AtomicBool = AtomicBool::new(false);
static SESSIONS_ONLY: AtomicBool = AtomicBool::new(false);
static OPEN_SESSIONS: AtomicUsize = AtomicUsize::new(0);
/// Serialises updates of [`is_enabled`] from the three values above.
static GATE: Mutex<()> = Mutex::new(());

fn refresh_enabled() {
    let _gate = GATE.lock().unwrap_or_else(|e| e.into_inner());
    let on = REQUESTED.load(Ordering::Relaxed)
        && (!SESSIONS_ONLY.load(Ordering::Relaxed) || OPEN_SESSIONS.load(Ordering::Relaxed) > 0);
    scope::timing::set_enabled(on);
}

/// Turns recording on or off for the whole process.
pub fn set_enabled(enabled: bool) {
    REQUESTED.store(enabled, Ordering::Relaxed);
    refresh_enabled();
}

/// What [`set_enabled`] last asked for, even if [`set_sessions_only`] is holding recording back.
pub fn is_requested() -> bool {
    REQUESTED.load(Ordering::Relaxed)
}

/// Whether anything is being recorded right now: what [`set_enabled`] asked for, gated by sessions when
/// [`set_sessions_only`] is on.
pub fn is_enabled() -> bool {
    scope::timing::is_enabled()
}

/// With `true`, recording (once [`set_enabled`]) happens only while a [`ProfileSession`] is
/// open, so a capture holds just the runs and not whatever the process does between them.
pub fn set_sessions_only(on: bool) {
    SESSIONS_ONLY.store(on, Ordering::Relaxed);
    refresh_enabled();
}

/// Whether a session begins or ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionEdge {
    Begin,
    End,
}

/// A [`ProfileSession`] beginning or ending.
#[derive(Clone, Debug, PartialEq)]
pub struct SessionEvent {
    /// Unique for the process; a session's two events share it.
    pub id: u64,
    pub name: Arc<str>,
    pub edge: SessionEdge,
    /// CPU time, from [`now_ns`]. A session's records start after its begin time.
    pub at_ns: u64,
}

/// Session events kept, if nobody collects, before the oldest are dropped.
const SESSION_EVENT_CAPACITY: usize = 1024;
static NEXT_SESSION: AtomicU64 = AtomicU64::new(0);
static SESSION_EVENTS: Mutex<Vec<SessionEvent>> = Mutex::new(Vec::new());

fn push_session_event(event: SessionEvent) {
    if !REQUESTED.load(Ordering::Relaxed) {
        return;
    }
    let mut events = SESSION_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if events.len() >= SESSION_EVENT_CAPACITY {
        events.remove(0);
    }
    events.push(event);
}

/// A named stretch of work, such as one test run, marked in the profile from [`session`] until
/// this guard drops. While [`set_sessions_only`] is on, recording happens only while one is open.
#[must_use = "the session ends when this guard is dropped"]
pub struct ProfileSession {
    id: u64,
    name: Arc<str>,
}

impl ProfileSession {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The same as in its [`SessionEvent`]s.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// Begins a session named `name`.
pub fn session(name: impl Into<Arc<str>>) -> ProfileSession {
    let session = ProfileSession {
        id: NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
        name: name.into(),
    };
    // Stamped before recording can start, so every record of the session comes after it.
    push_session_event(SessionEvent {
        id: session.id,
        name: Arc::clone(&session.name),
        edge: SessionEdge::Begin,
        at_ns: now_ns(),
    });
    OPEN_SESSIONS.fetch_add(1, Ordering::Relaxed);
    refresh_enabled();
    session
}

impl Drop for ProfileSession {
    fn drop(&mut self) {
        push_session_event(SessionEvent {
            id: self.id,
            name: Arc::clone(&self.name),
            edge: SessionEdge::End,
            at_ns: now_ns(),
        });
        OPEN_SESSIONS.fetch_sub(1, Ordering::Relaxed);
        refresh_enabled();
    }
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
    /// Times CPU threads waited for the GPU, blocking or awaiting.
    pub waits: Vec<WaitRecord>,
    /// Sessions that began or ended, in order.
    pub sessions: Vec<SessionEvent>,
    /// Periodic CPU and GPU memory totals sampled while recording.
    pub memory_samples: Vec<crate::memory::MemorySample>,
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
        self.waits.extend(later.waits);
        self.sessions.extend(later.sessions);
        self.memory_samples.extend(later.memory_samples);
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
    collect_from(&gpu::live_profilers())
}

fn collect_from(devices: &[Arc<DeviceProfiler>]) -> ProfileBatch {
    let _scope = CpuScope::enter("profiler::collect");
    let mut batch = ProfileBatch::default();
    for profiler in devices {
        profiler.collect_into(&mut batch);
    }
    cpu::drain_into(&mut batch);
    batch.sessions = std::mem::take(&mut *SESSION_EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    batch
}

/// Records a CPU scope named `$name` (a `&'static str`) from here to the end of the enclosing
/// block, while profiling is on. It opens a `scope::Scope`, so memory is always attributed to it.
#[macro_export]
macro_rules! profile_scope {
    ($name:expr) => {
        let _gpu_common_profile_scope = $crate::profiler::CpuScope::enter($name);
    };
}
