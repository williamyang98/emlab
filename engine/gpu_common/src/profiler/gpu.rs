//! GPU pass timestamps, per-submission CPU anchors, and their conversion to the CPU clock.

use crate::memory::TrackedDevice as _;
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
};

use super::{ProfileBatch, is_enabled, sync::ClockSync, sync::OffsetEstimate};
use crate::{staging::StagingPool, stream::ReadbackState};

/// Queries per pooled query set: a begin/end pair for 256 passes.
const QUERY_CHUNK: u32 = 512;
/// Query sets one submission may use (4096 passes) before further passes go untimed.
const MAX_CHUNKS_PER_SUBMISSION: usize = 8;
/// Unread submissions kept per device before the oldest are dropped.
const MAX_PENDING_SUBMISSIONS: usize = 1024;
/// Idle query sets kept per device.
const MAX_CACHED_CHUNKS: usize = 32;
/// Distinct pass labels kept per stream before the table is cleared.
const MAX_INTERNED_LABELS: usize = 4096;

/// One timed compute pass, with its GPU timestamps and their place on the CPU clock.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuScopeRecord {
    /// The device it ran on: see [`ClockStatus`].
    pub device: u32,
    pub stream: Arc<str>,
    /// The [`SubmissionRecord::id`] it was submitted in.
    pub submission: u64,
    pub label: Arc<str>,
    /// Nanoseconds on the GPU clock, relative to the first timestamp seen on this device.
    pub gpu_begin_ns: f64,
    pub gpu_end_ns: f64,
    /// The same instants on the CPU clock of [`super::now_ns`], from the clock offset estimate
    /// when the pass was read back. `None` until the device has a usable estimate.
    pub cpu_begin_ns: Option<f64>,
    pub cpu_end_ns: Option<f64>,
}

/// One `queue.submit` from a [`crate::GpuStream`] while profiling was on.
#[derive(Clone, Debug, PartialEq)]
pub struct SubmissionRecord {
    pub device: u32,
    pub stream: Arc<str>,
    /// Increasing per device.
    pub id: u64,
    /// CPU time just before `queue.submit`.
    pub cpu_submit_ns: u64,
    /// CPU time `queue.submit` returned. wgpu records the commands inside the call, so it can
    /// take milliseconds; the GPU starts near its end.
    pub cpu_submitted_ns: u64,
    /// CPU time the completion callback ran. Later than the GPU finishing by however long it
    /// took something to poll the device.
    pub cpu_done_ns: u64,
    /// First pass start and last pass end on the GPU clock, if any pass was timed.
    pub gpu_begin_ns: Option<f64>,
    pub gpu_end_ns: Option<f64>,
    /// When the GPU started and finished the whole command buffer, on the GPU clock: copies,
    /// render passes and barriers included. Needs `TIMESTAMP_QUERY_INSIDE_ENCODERS`, so it is
    /// `None` on the web and on devices without it.
    pub gpu_cb_begin_ns: Option<f64>,
    pub gpu_cb_end_ns: Option<f64>,
    /// Timed passes in this submission.
    pub timed_passes: usize,
}

impl SubmissionRecord {
    /// The GPU span of the submission's work: the whole command buffer where it was timed,
    /// otherwise its first pass start to last pass end.
    pub fn gpu_span_ns(&self) -> Option<(f64, f64)> {
        match (self.gpu_cb_begin_ns, self.gpu_cb_end_ns) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => Some((self.gpu_begin_ns?, self.gpu_end_ns?)),
        }
    }
}

/// A device's timestamp support and clock offset estimate.
#[derive(Clone, Debug, PartialEq)]
pub struct ClockStatus {
    pub device: u32,
    pub timestamps_supported: bool,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period_ns: f64,
    pub estimate: Option<OffsetEstimate>,
    pub samples: usize,
    pub resets: u64,
    pub rejected: u64,
}

#[derive(Clone)]
struct QueryChunk {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
}

#[derive(Clone)]
struct TimedPass {
    label: Arc<str>,
    /// Index of the begin query across the submission's chunks (`chunk * QUERY_CHUNK + local`);
    /// the end query follows it.
    begin_query: u32,
}

/// Per-stream query allocation for passes encoded since the stream's last flush.
pub(crate) struct StreamTimings {
    stream: Arc<str>,
    chunks: Vec<QueryChunk>,
    used_in_last: u32,
    passes: Vec<TimedPass>,
    labels: HashMap<Box<str>, Arc<str>>,
    /// Queries for the command buffer's first and last timestamps, across the chunks.
    cb_begin: Option<u32>,
    cb_end: Option<u32>,
}

impl StreamTimings {
    pub(crate) fn new(stream: Option<&str>) -> Self {
        Self {
            stream: Arc::from(stream.unwrap_or("stream")),
            chunks: Vec::new(),
            used_in_last: 0,
            passes: Vec::new(),
            labels: HashMap::new(),
            cb_begin: None,
            cb_end: None,
        }
    }

    /// Reserves `count` adjacent queries, returning the query set, the first index inside it,
    /// and the first index across the submission's chunks.
    fn reserve(
        &mut self,
        profiler: &DeviceProfiler,
        count: u32,
    ) -> Option<(wgpu::QuerySet, u32, u32)> {
        if self.chunks.is_empty() || self.used_in_last + count > QUERY_CHUNK {
            if self.chunks.len() >= MAX_CHUNKS_PER_SUBMISSION {
                profiler.dropped_passes.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            self.chunks.push(profiler.acquire_chunk());
            self.used_in_last = 0;
        }
        let chunk = self.chunks.len() - 1;
        let local = self.used_in_last;
        self.used_in_last += count;
        Some((
            self.chunks[chunk].query_set.clone(),
            local,
            chunk as u32 * QUERY_CHUNK + local,
        ))
    }

    /// Reserves the query for a new command buffer's first timestamp.
    pub(crate) fn begin_command_buffer(
        &mut self,
        profiler: &DeviceProfiler,
    ) -> Option<(wgpu::QuerySet, u32)> {
        let (query_set, local, flat) = self.reserve(profiler, 1)?;
        self.cb_begin = Some(flat);
        Some((query_set, local))
    }

    /// Reserves the query for the command buffer's last timestamp, if its first was written.
    pub(crate) fn end_command_buffer(
        &mut self,
        profiler: &DeviceProfiler,
    ) -> Option<(wgpu::QuerySet, u32)> {
        self.cb_begin?;
        let (query_set, local, flat) = self.reserve(profiler, 1)?;
        self.cb_end = Some(flat);
        Some((query_set, local))
    }

    fn intern(&mut self, label: &str) -> Arc<str> {
        if let Some(found) = self.labels.get(label) {
            return Arc::clone(found);
        }
        if self.labels.len() >= MAX_INTERNED_LABELS {
            self.labels.clear();
        }
        let interned: Arc<str> = Arc::from(label);
        self.labels.insert(Box::from(label), Arc::clone(&interned));
        interned
    }

    /// Reserves a begin/end query pair, returning the query set and the begin index inside it.
    fn allocate(
        &mut self,
        profiler: &DeviceProfiler,
        label: Option<&str>,
    ) -> Option<(wgpu::QuerySet, u32)> {
        let (query_set, local, flat) = self.reserve(profiler, 2)?;
        let label = self.intern(label.unwrap_or("compute pass"));
        self.passes.push(TimedPass {
            label,
            begin_query: flat,
        });
        Some((query_set, local))
    }

    /// Takes this batch's queries, leaving the stream ready for the next batch.
    pub(crate) fn take(&mut self) -> TakenTimings {
        let cb = self.cb_begin.take().zip(self.cb_end.take());
        TakenTimings {
            chunks: std::mem::take(&mut self.chunks),
            used_in_last: std::mem::replace(&mut self.used_in_last, 0),
            passes: std::mem::take(&mut self.passes),
            cb,
        }
    }

    pub(crate) fn stream(&self) -> &Arc<str> {
        &self.stream
    }
}

pub(crate) struct TakenTimings {
    chunks: Vec<QueryChunk>,
    used_in_last: u32,
    passes: Vec<TimedPass>,
    /// The command buffer's first and last timestamp queries, when both were written.
    cb: Option<(u32, u32)>,
}

impl TakenTimings {
    pub(crate) fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

enum Ticks {
    /// Being copied back to the CPU.
    InFlight(Arc<ReadbackState>),
    /// Read back; waiting only for the submission's completion time.
    Read(Vec<u64>),
}

/// Timestamps of one submission, on their way back to the CPU.
pub(crate) struct PendingTimestamps {
    ticks: Ticks,
    passes: Vec<TimedPass>,
    cb: Option<(u32, u32)>,
}

impl PendingTimestamps {
    /// The readback the stream must start after `queue.submit`, while it is in flight.
    pub(crate) fn readback(&self) -> Option<&Arc<ReadbackState>> {
        match &self.ticks {
            Ticks::InFlight(readback) => Some(readback),
            Ticks::Read(_) => None,
        }
    }

    /// Moves read-back timestamps out of the staging buffer. `Ok(false)` while in flight.
    fn poll(&mut self) -> Result<bool, crate::GpuError> {
        let Ticks::InFlight(readback) = &self.ticks else {
            return Ok(true);
        };
        if readback.poll_ready()?.is_none() {
            return Ok(false);
        }
        let ticks = readback.read_mapped(|bytes| {
            let (words, _) = bytes.as_chunks::<8>();
            words
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect::<Vec<u64>>()
        })?;
        self.ticks = Ticks::Read(ticks);
        Ok(true)
    }

    fn cancel(self) {
        if let Ticks::InFlight(readback) = self.ticks {
            readback.cancel_from_drop();
        }
    }
}

struct PendingSubmission {
    id: u64,
    stream: Arc<str>,
    cpu_submit_ns: u64,
    cpu_submitted_ns: u64,
    /// `0` until the completion callback stores its CPU time.
    cpu_done_ns: Arc<AtomicU64>,
    timestamps: Option<PendingTimestamps>,
}

struct DeviceState {
    pending: VecDeque<PendingSubmission>,
    clock: ClockSync,
    /// First timestamp seen; GPU times are reported relative to it so `f64` keeps nanoseconds.
    base_tick: Option<u64>,
}

/// Timestamp profiling state for one `wgpu::Device`, shared by every [`crate::GpuContext`]
/// built on it so contexts created per frame keep one clock estimate.
pub(crate) struct DeviceProfiler {
    id: u32,
    device: wgpu::Device,
    supported: bool,
    /// The device can write timestamps between passes, so whole command buffers are timed.
    inside_encoders: bool,
    period_ns: f64,
    pool: Mutex<Vec<QueryChunk>>,
    state: Mutex<DeviceState>,
    next_submission: AtomicU64,
    dropped_passes: AtomicU64,
    dropped_submissions: AtomicU64,
    failed_readbacks: AtomicU64,
}

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(0);

#[cfg(not(target_arch = "wasm32"))]
static DEVICES: Mutex<Vec<Weak<DeviceProfiler>>> = Mutex::new(Vec::new());

#[cfg(target_arch = "wasm32")]
thread_local! {
    static DEVICES: RefCell<Vec<Weak<DeviceProfiler>>> = const { RefCell::new(Vec::new()) };
}

fn with_devices<R>(f: impl FnOnce(&mut Vec<Weak<DeviceProfiler>>) -> R) -> R {
    #[cfg(not(target_arch = "wasm32"))]
    {
        f(&mut DEVICES.lock().unwrap_or_else(|e| e.into_inner()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        DEVICES.with(|devices| f(&mut devices.borrow_mut()))
    }
}

/// Whether `a` and `b` are handles to one device.
///
/// `==` is not enough on native: it compares ids that restart for each `wgpu::Instance`, so the
/// first devices of two contexts are "equal", and using one's query sets on the other panics
/// (@pitfall(PIT-011)).
fn same_device(a: &wgpu::Device, b: &wgpu::Device) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        a == b && hal_address(a) == hal_address(b)
    }
    #[cfg(target_arch = "wasm32")]
    {
        a == b
    }
}

/// The address of the backend's device, unique while the device is alive.
#[cfg(not(target_arch = "wasm32"))]
fn hal_address(device: &wgpu::Device) -> Option<usize> {
    fn address<A: wgpu::hal::Api>(device: &wgpu::Device) -> Option<usize> {
        // SAFETY: only the address is used; the backend's device is neither called nor destroyed.
        unsafe { device.as_hal::<A>() }.map(|hal| std::ptr::from_ref::<A::Device>(&hal).addr())
    }
    let found = None;
    #[cfg(not(target_vendor = "apple"))]
    let found = found
        .or_else(|| address::<wgpu::hal::api::Vulkan>(device))
        .or_else(|| address::<wgpu::hal::api::Gles>(device));
    #[cfg(windows)]
    let found = found.or_else(|| address::<wgpu::hal::api::Dx12>(device));
    #[cfg(target_vendor = "apple")]
    let found = found.or_else(|| address::<wgpu::hal::api::Metal>(device));
    found
}

pub(super) fn live_profilers() -> Vec<Arc<DeviceProfiler>> {
    with_devices(|devices| {
        devices.retain(|weak| weak.strong_count() > 0);
        devices.iter().filter_map(Weak::upgrade).collect()
    })
}

/// Every device that a live [`crate::GpuContext`] uses.
pub(crate) fn live_devices() -> Vec<wgpu::Device> {
    live_profilers().iter().map(|p| p.device.clone()).collect()
}

impl DeviceProfiler {
    /// Returns the profiler for `device`, creating it on first use.
    pub(crate) fn for_device(device: &wgpu::Device, queue: &wgpu::Queue) -> Arc<Self> {
        with_devices(|devices| {
            devices.retain(|weak| weak.strong_count() > 0);
            if let Some(found) = devices
                .iter()
                .filter_map(Weak::upgrade)
                .find(|p| same_device(&p.device, device))
            {
                return found;
            }
            let period_ns = f64::from(queue.get_timestamp_period());
            let profiler = Arc::new(Self {
                id: NEXT_DEVICE.fetch_add(1, Ordering::Relaxed),
                device: device.clone(),
                supported: device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
                    && period_ns > 0.0,
                inside_encoders: device.features().contains(
                    wgpu::Features::TIMESTAMP_QUERY
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
                ) && period_ns > 0.0,
                period_ns,
                pool: Mutex::new(Vec::new()),
                state: Mutex::new(DeviceState {
                    pending: VecDeque::new(),
                    clock: ClockSync::default(),
                    base_tick: None,
                }),
                next_submission: AtomicU64::new(0),
                dropped_passes: AtomicU64::new(0),
                dropped_submissions: AtomicU64::new(0),
                failed_readbacks: AtomicU64::new(0),
            });
            devices.push(Arc::downgrade(&profiler));
            profiler
        })
    }

    pub(crate) fn supported(&self) -> bool {
        self.supported
    }

    /// Whether passes encoded now should be timed.
    pub(crate) fn timing_active(&self) -> bool {
        self.supported && is_enabled()
    }

    /// Whether new command buffers should start with a timestamp.
    pub(crate) fn encoder_timing_active(&self) -> bool {
        self.inside_encoders && is_enabled()
    }

    pub(crate) fn id(&self) -> u32 {
        self.id
    }

    /// The id the next submission's record will have.
    pub(crate) fn next_submission_id(&self) -> u64 {
        self.next_submission.fetch_add(1, Ordering::Relaxed)
    }

    fn acquire_chunk(&self) -> QueryChunk {
        if let Some(chunk) = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return chunk;
        }
        QueryChunk {
            query_set: self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gpu_common:profiler:timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERY_CHUNK,
            }),
            resolve: self.device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu_common:profiler:resolve"),
                size: u64::from(QUERY_CHUNK) * u64::from(wgpu::QUERY_SIZE),
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        }
    }

    /// Returns the query sets of a batch that was never submitted.
    pub(crate) fn discard(&self, taken: TakenTimings) {
        self.release_chunks(taken.chunks);
    }

    fn release_chunks(&self, chunks: Vec<QueryChunk>) {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        for chunk in chunks {
            if pool.len() < MAX_CACHED_CHUNKS {
                pool.push(chunk);
            }
        }
    }

    /// Resolves a batch's queries into one staging buffer at the end of `encoder`, and returns
    /// its query sets to the pool. Reusing them at once is safe: each submission writes,
    /// resolves and copies its own queries, and the queue runs submissions in order.
    pub(crate) fn encode_resolve(
        &self,
        taken: TakenTimings,
        encoder: &mut wgpu::CommandEncoder,
        staging: &Arc<StagingPool>,
    ) -> Option<PendingTimestamps> {
        let TakenTimings {
            chunks,
            used_in_last,
            passes,
            cb,
        } = taken;
        if passes.is_empty() && cb.is_none() {
            self.release_chunks(chunks);
            return None;
        }
        let query_bytes = u64::from(wgpu::QUERY_SIZE);
        let last = chunks.len() - 1;
        let total_queries = last as u64 * u64::from(QUERY_CHUNK) + u64::from(used_in_last);
        let byte_len = total_queries * query_bytes;
        let lease = staging.acquire(byte_len);
        for (k, chunk) in chunks.iter().enumerate() {
            let used = if k == last { used_in_last } else { QUERY_CHUNK };
            encoder.resolve_query_set(&chunk.query_set, 0..used, &chunk.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &chunk.resolve,
                0,
                lease.buffer(),
                k as u64 * u64::from(QUERY_CHUNK) * query_bytes,
                u64::from(used) * query_bytes,
            );
        }
        self.release_chunks(chunks);
        Some(PendingTimestamps {
            ticks: Ticks::InFlight(ReadbackState::new(Some(lease), byte_len)),
            passes,
            cb,
        })
    }

    /// Records a submission made while profiling was on. Call right after `queue.submit`;
    /// `cpu_done_ns` is set by an `on_submitted_work_done` callback.
    pub(crate) fn push_submission(
        &self,
        id: u64,
        stream: Arc<str>,
        cpu_submit_ns: u64,
        cpu_submitted_ns: u64,
        cpu_done_ns: Arc<AtomicU64>,
        timestamps: Option<PendingTimestamps>,
    ) {
        let submission = PendingSubmission {
            id,
            stream,
            cpu_submit_ns,
            cpu_submitted_ns,
            cpu_done_ns,
            timestamps,
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.pending.len() >= MAX_PENDING_SUBMISSIONS
            && let Some(oldest) = state.pending.pop_front()
        {
            if let Some(ts) = oldest.timestamps {
                ts.cancel();
            }
            self.dropped_submissions.fetch_add(1, Ordering::Relaxed);
        }
        state.pending.push_back(submission);
    }

    /// Submissions [`Self::collect_into`] has yet to report.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn pending(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.pending.len()
    }

    /// Runs the callbacks of finished work, for a device whose own poller may be gone.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn poll(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// Moves every submission whose completion time and timestamps are both back into `batch`.
    pub(super) fn collect_into(&self, batch: &mut ProfileBatch) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waiting = VecDeque::with_capacity(state.pending.len());
        while let Some(mut sub) = state.pending.pop_front() {
            let read = match sub.timestamps.as_mut().map(PendingTimestamps::poll) {
                None | Some(Ok(true)) => true,
                Some(Ok(false)) => false,
                Some(Err(_)) => {
                    self.failed_readbacks.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            };
            let cpu_done_ns = sub.cpu_done_ns.load(Ordering::Acquire);
            if !read || cpu_done_ns == 0 {
                waiting.push_back(sub);
                continue;
            }
            self.finish_submission(&mut state, sub, cpu_done_ns, batch);
        }
        state.pending = waiting;
        drop(state);

        batch.dropped.gpu_passes += self.dropped_passes.swap(0, Ordering::Relaxed);
        batch.dropped.submissions += self.dropped_submissions.swap(0, Ordering::Relaxed);
        batch.dropped.failed_readbacks += self.failed_readbacks.swap(0, Ordering::Relaxed);
        batch.clocks.push(self.clock_status());
    }

    fn finish_submission(
        &self,
        state: &mut DeviceState,
        sub: PendingSubmission,
        cpu_done_ns: u64,
        batch: &mut ProfileBatch,
    ) {
        let (ticks, passes, cb) = match sub.timestamps {
            Some(PendingTimestamps {
                ticks: Ticks::Read(ticks),
                passes,
                cb,
            }) => (ticks, passes, cb),
            _ => (Vec::new(), Vec::new(), None),
        };
        let pair = |begin: u32, end: u32| match (ticks.get(begin as usize), ticks.get(end as usize))
        {
            (Some(&b), Some(&e)) if b != 0 || e != 0 => Some((b, e)),
            _ => None,
        };
        let cb_ticks = cb.and_then(|(b, e)| pair(b, e));

        // (label, begin, end) on the GPU clock, relative to the device's first timestamp.
        let mut spans = Vec::with_capacity(passes.len());
        let mut base = state.base_tick;
        let mut to_ns = |tick: u64| {
            let base = *base.get_or_insert(tick);
            (i128::from(tick) - i128::from(base)) as f64 * self.period_ns
        };
        // Timestamps are not guaranteed monotonic; never report a negative duration.
        let cb_span = cb_ticks.map(|(b, e)| (to_ns(b), to_ns(e.max(b))));
        for pass in passes {
            let Some((begin, end)) = pair(pass.begin_query, pass.begin_query + 1) else {
                continue;
            };
            spans.push((pass.label, to_ns(begin), to_ns(end.max(begin))));
        }
        state.base_tick = base;

        let gpu_begin_ns = spans.iter().map(|s| s.1).reduce(f64::min);
        let gpu_end_ns = spans.iter().map(|s| s.2).reduce(f64::max);
        // The command buffer's own timestamps bracket the GPU's work more tightly than the
        // first and last pass, so they make the better clock sample.
        let sample = cb_span.or(gpu_begin_ns.zip(gpu_end_ns));
        if let Some((begin, end)) = sample {
            state.clock.add_sample(
                sub.cpu_submit_ns,
                sub.cpu_submitted_ns,
                begin,
                end,
                cpu_done_ns,
            );
        }
        let estimate = state.clock.estimate();

        batch.submissions.push(SubmissionRecord {
            device: self.id,
            stream: Arc::clone(&sub.stream),
            id: sub.id,
            cpu_submit_ns: sub.cpu_submit_ns,
            cpu_submitted_ns: sub.cpu_submitted_ns,
            cpu_done_ns,
            gpu_begin_ns,
            gpu_end_ns,
            gpu_cb_begin_ns: cb_span.map(|s| s.0),
            gpu_cb_end_ns: cb_span.map(|s| s.1),
            timed_passes: spans.len(),
        });
        for (label, begin, end) in spans {
            batch.gpu_scopes.push(GpuScopeRecord {
                device: self.id,
                stream: Arc::clone(&sub.stream),
                submission: sub.id,
                label,
                gpu_begin_ns: begin,
                gpu_end_ns: end,
                cpu_begin_ns: estimate.map(|e| e.gpu_to_cpu_ns(begin)),
                cpu_end_ns: estimate.map(|e| e.gpu_to_cpu_ns(end)),
            });
        }
    }

    fn clock_status(&self) -> ClockStatus {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        ClockStatus {
            device: self.id,
            timestamps_supported: self.supported,
            timestamp_period_ns: self.period_ns,
            estimate: state.clock.estimate(),
            samples: state.clock.samples(),
            resets: state.clock.resets(),
            rejected: state.clock.rejected(),
        }
    }
}

/// The stream whose `with_encoder` closure is running on this thread, if its passes are timed.
struct ActiveStream {
    profiler: Arc<DeviceProfiler>,
    timings: Arc<Mutex<StreamTimings>>,
}

thread_local! {
    static ACTIVE: RefCell<Option<ActiveStream>> = const { RefCell::new(None) };
}

/// Marks a stream as the one [`begin_compute_pass`] times on this thread, until dropped.
pub(crate) struct ActiveStreamGuard {
    previous: Option<ActiveStream>,
    entered: bool,
}

impl ActiveStreamGuard {
    pub(crate) fn enter(
        profiler: &Arc<DeviceProfiler>,
        timings: &Arc<Mutex<StreamTimings>>,
    ) -> Self {
        if !profiler.timing_active() {
            return Self {
                previous: None,
                entered: false,
            };
        }
        let active = ActiveStream {
            profiler: Arc::clone(profiler),
            timings: Arc::clone(timings),
        };
        let previous = ACTIVE
            .try_with(|slot| slot.borrow_mut().replace(active))
            .ok()
            .flatten();
        Self {
            previous,
            entered: true,
        }
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        if self.entered {
            let previous = self.previous.take();
            let _ = ACTIVE.try_with(|slot| *slot.borrow_mut() = previous);
        }
    }
}

/// Begins a compute pass, timing it with GPU timestamps when profiling is on, the device
/// supports `TIMESTAMP_QUERY`, and `encoder` is the one a [`crate::GpuStream::with_encoder`]
/// closure was given. Otherwise it is a plain `begin_compute_pass`.
///
/// The pass shows up under `label` (or `"compute pass"`) in [`super::collect`].
pub fn begin_compute_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: Option<&str>,
) -> wgpu::ComputePass<'e> {
    let timed = ACTIVE
        .try_with(|slot| {
            let slot = slot.borrow();
            let active = slot.as_ref()?;
            let mut timings = active.timings.lock().unwrap_or_else(|e| e.into_inner());
            timings.allocate(&active.profiler, label)
        })
        .ok()
        .flatten();
    let timestamp_writes =
        timed
            .as_ref()
            .map(|(query_set, begin)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(*begin),
                end_of_pass_write_index: Some(*begin + 1),
            });
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label,
        timestamp_writes,
    })
}

/// Begins a render pass, timing it with GPU timestamps when profiling is on, the device
/// supports `TIMESTAMP_QUERY`, `desc.timestamp_writes` is `None`, and `encoder` is the one a
/// [`crate::GpuStream::with_encoder`] closure was given. Otherwise it is a plain
/// `begin_render_pass`.
///
/// The pass shows up under `desc.label` (or `"compute pass"` fallback) in [`super::collect`].
pub fn begin_render_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    desc: wgpu::RenderPassDescriptor<'_>,
) -> wgpu::RenderPass<'e> {
    let timed = if desc.timestamp_writes.is_none() {
        ACTIVE
            .try_with(|slot| {
                let slot = slot.borrow();
                let active = slot.as_ref()?;
                let mut timings = active.timings.lock().unwrap_or_else(|e| e.into_inner());
                timings.allocate(&active.profiler, desc.label)
            })
            .ok()
            .flatten()
    } else {
        None
    };
    let timestamp_writes =
        timed
            .as_ref()
            .map(|(query_set, begin)| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(*begin),
                end_of_pass_write_index: Some(*begin + 1),
            });
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: desc.label,
        color_attachments: desc.color_attachments,
        depth_stencil_attachment: desc.depth_stencil_attachment,
        timestamp_writes: timestamp_writes.or(desc.timestamp_writes),
        occlusion_query_set: desc.occlusion_query_set,
        multiview_mask: desc.multiview_mask,
    })
}
