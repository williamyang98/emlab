use std::{
    future::Future,
    marker::PhantomData,
    pin::Pin,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
};

use crate::{
    context::GpuContext,
    error::{GpuError, MaybeSend},
    poller::CompletionSlot,
    profiler::{self, ActiveStreamGuard, StreamTimings},
    staging::{StagingLease, UploadSlab},
};

/// Decodes raw bytes directly from a mapped `MAP_READ` staging buffer into a typed host output.
///
/// Implementations run while the staging buffer is mapped; [`GpuReadback`] automatically unmaps
/// the buffer and returns it to [`crate::staging::StagingPool`] immediately after `decode` returns.
pub trait ReadbackDecoder: MaybeSend + 'static {
    type Output: MaybeSend + 'static;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError>;
}

/// Decoder returning a raw `Vec<u8>` copy of the mapped staging bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct BytesDecoder;

impl ReadbackDecoder for BytesDecoder {
    type Output = Vec<u8>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        Ok(mapped.to_vec())
    }
}

/// Decoder returning a `Vec<T>` for any `bytemuck::Pod` element type.
#[derive(Clone, Copy, Debug)]
pub struct PodVecDecoder<T> {
    _marker: PhantomData<fn() -> T>,
}

impl<T> Default for PodVecDecoder<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PodVecDecoder<T> {
    pub const fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<T: bytemuck::Pod + MaybeSend + 'static> ReadbackDecoder for PodVecDecoder<T> {
    type Output = Vec<T>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 || !mapped.len().is_multiple_of(elem_size) {
            return Err(GpuError::Validation(format!(
                "Mapped byte length {} is not a multiple of element size {elem_size}",
                mapped.len()
            )));
        }
        let slice: &[T] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("Failed to cast mapped slice: {err}")))?;
        Ok(slice.to_vec())
    }
}

/// Closure-backed [`ReadbackDecoder`] for ergonomic inline decoding.
pub struct FnDecoder<F, T> {
    func: F,
    _marker: PhantomData<fn() -> T>,
}

impl<F, T> FnDecoder<F, T>
where
    F: FnOnce(&[u8]) -> Result<T, GpuError> + MaybeSend + 'static,
    T: MaybeSend + 'static,
{
    pub fn new(func: F) -> Self {
        Self {
            func,
            _marker: PhantomData,
        }
    }
}

impl<F, T> ReadbackDecoder for FnDecoder<F, T>
where
    F: FnOnce(&[u8]) -> Result<T, GpuError> + MaybeSend + 'static,
    T: MaybeSend + 'static,
{
    type Output = T;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        (self.func)(mapped)
    }
}

/// Lightweight GPU stream completion marker (analogous to `cudaEvent_t`).
///
/// Supports non-blocking polling ([`Self::is_ready`]), zero-spin `Future` awaiting (native and
/// `wasm32`), completion callbacks ([`Self::on_ready`]), and native `SubmissionIndex`-scoped
/// blocking waits ([`Self::wait_blocking`]).
///
/// To prevent deadlocks when callers forget to flush a [`GpuStream`] before awaiting or waiting,
/// querying, polling, registering callbacks, or waiting on an unsubmitted event automatically
/// flushes its originating stream.
#[derive(Clone)]
pub struct GpuEvent {
    ctx: GpuContext,
    slot: Arc<CompletionSlot>,
    stream: Weak<StreamShared>,
}

impl GpuEvent {
    pub(crate) fn new(
        ctx: GpuContext,
        slot: Arc<CompletionSlot>,
        stream: Weak<StreamShared>,
    ) -> Self {
        Self { ctx, slot, stream }
    }

    fn ensure_flushed(&self) {
        if self.slot.is_encoded()
            && let Some(shared) = self.stream.upgrade()
        {
            shared.flush();
        }
    }

    /// Non-blockingly queries whether the GPU has reached this event (`cudaEventQuery`).
    pub fn is_ready(&self) -> Result<bool, GpuError> {
        self.ensure_flushed();
        self.ctx.poll_once();
        Ok(self.slot.query()?.is_some())
    }

    /// Registers a one-shot callback invoked when the event completes (or immediately if already
    /// complete). Used by Python `asyncio` (`loop.call_soon_threadsafe`) and custom host hooks.
    ///
    /// Contract: `f` must not call back into `wgpu`.
    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        self.ensure_flushed();
        self.slot.on_ready(Box::new(f));
    }

    /// Blocks the current thread until *this specific submission* completes (native only).
    ///
    /// Unlike `device.poll(Wait { submission_index: None })`, later submissions enqueued after this
    /// event do not delay wakeup. Automatically flushes the originating stream if not yet submitted.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(&self) -> Result<(), GpuError> {
        self.wait_blocking_as("GpuEvent::wait_blocking")
    }

    /// [`Self::wait_blocking`], recorded for the profiler as a wait in `what`.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait_blocking_as(&self, what: &'static str) -> Result<(), GpuError> {
        self.ensure_flushed();
        profiled_wait(&self.ctx, &self.slot, what, || {
            self.slot.wait_blocking(self.ctx.poller())
        })
    }
}

impl Future for GpuEvent {
    type Output = Result<(), GpuError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.ensure_flushed();
        match self.slot.poll_waker(cx.waker()) {
            Ok(Some(())) => {
                finish_await(&self.ctx, &self.slot, "await GpuEvent");
                Poll::Ready(Ok(()))
            }
            Ok(None) => {
                self.slot.note_await_pending();
                Poll::Pending
            }
            Err(err) => Poll::Ready(Err(err)),
        }
    }
}

/// Runs a blocking `wait` on `slot` and, while profiling, records it as a CPU wait on the
/// submission the slot completes with.
#[cfg(not(target_arch = "wasm32"))]
fn profiled_wait<R>(
    ctx: &GpuContext,
    slot: &CompletionSlot,
    what: &'static str,
    wait: impl FnOnce() -> R,
) -> R {
    if !profiler::is_enabled() {
        return wait();
    }
    let start_ns = profiler::now_ns();
    let out = wait();
    profiler::record_wait(
        what,
        true,
        Some(ctx.profiler().id()),
        slot.profile_submission(),
        start_ns,
    );
    out
}

/// Records an awaited `slot` as a CPU wait, if a poll found it pending while profiling.
fn finish_await(ctx: &GpuContext, slot: &CompletionSlot, what: &'static str) {
    if let Some(start_ns) = slot.take_await_start() {
        profiler::record_wait(
            what,
            false,
            Some(ctx.profiler().id()),
            slot.profile_submission(),
            start_ns,
        );
    }
}

struct LeaseState {
    lease: Option<StagingLease>,
    submitted: bool,
    mapped: bool,
    cancelled: bool,
}

/// Shared state linking a [`GpuReadback`] handle, the originating [`GpuStream`]'s deferred
/// `map_async` submission, and the `map_async` completion callback.
///
/// Lock discipline: `lease_state` and `slot` are NEVER held simultaneously, and neither is ever
/// held while calling `StreamShared::flush()`.
pub(crate) struct ReadbackState {
    slot: Arc<CompletionSlot>,
    lease_state: Mutex<LeaseState>,
    byte_len: u64,
}

impl ReadbackState {
    pub(crate) fn new(lease: Option<StagingLease>, byte_len: u64) -> Arc<Self> {
        Arc::new(Self {
            slot: CompletionSlot::new_encoded(),
            lease_state: Mutex::new(LeaseState {
                lease,
                submitted: false,
                mapped: false,
                cancelled: false,
            }),
            byte_len,
        })
    }

    /// Called by `StreamShared::flush()` strictly AFTER `queue.submit(...)` returns `sub_idx`.
    fn start_map_async(self: &Arc<Self>, sub_idx: wgpu::SubmissionIndex) -> bool {
        let buffer_to_map = {
            let mut guard = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.cancelled {
                // Drop lease without returning to pool: `encoder` copied into it, so `wgpu` will
                // release the underlying GPU buffer once `sub_idx` retires.
                let _ = guard.lease.take();
                self.slot.mark_consumed();
                return false;
            }
            guard.submitted = true;
            guard.lease.as_ref().map(|l| l.buffer().clone())
        };

        if self.byte_len == 0 {
            self.slot.mark_submitted(sub_idx);
            self.slot.complete(Ok(()));
            return false;
        }

        let Some(buffer) = buffer_to_map else {
            self.slot.complete(Err(GpuError::Cancelled));
            return false;
        };

        if !self.slot.mark_submitted(sub_idx) {
            return false;
        }

        let state_cb = Arc::clone(self);
        buffer
            .slice(0..self.byte_len)
            .map_async(wgpu::MapMode::Read, move |res| {
                state_cb.complete_map(res);
            });
        true
    }

    /// Called inside `wgpu`'s `map_async` callback. Performs ZERO `wgpu` calls.
    fn complete_map(&self, res: Result<(), wgpu::BufferAsyncError>) {
        let deferred_lease = {
            let mut guard = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.cancelled {
                let lease = guard.lease.take();
                (true, lease)
            } else {
                guard.mapped = res.is_ok();
                (false, None)
            }
        };

        if deferred_lease.0 {
            if let Some(lease) = deferred_lease.1 {
                if res.is_ok() {
                    // Never call `buffer.unmap()` inside a `map_async` callback!
                    lease.defer_reclaim_mapped();
                } else {
                    lease.return_unmapped();
                }
            }
            self.slot.mark_consumed();
            return;
        }

        self.slot.complete(res.map_err(GpuError::from));
    }

    /// Called by `StreamShared::abort()` when unsubmitted commands are discarded.
    fn abort_before_submit(&self) {
        let lease = {
            let mut guard = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            guard.cancelled = true;
            guard.lease.take()
        };
        if let Some(lease) = lease {
            lease.return_unmapped();
        }
        self.slot.complete(Err(GpuError::Cancelled));
    }

    /// Called by `GpuReadback::drop()` if the handle is dropped before consumption.
    pub(crate) fn cancel_from_drop(&self) {
        let reclaim_now = {
            let mut guard = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            guard.cancelled = true;
            if guard.mapped {
                guard.mapped = false;
                guard.lease.take()
            } else {
                None
            }
        };
        if let Some(lease) = reclaim_now {
            lease.unmap_and_return();
            self.slot.mark_consumed();
        }
    }

    /// Takes the mapped lease once `slot` is `Ready(Ok(()))`.
    fn take_mapped_lease(&self) -> Option<StagingLease> {
        let mut guard = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
        guard.mapped = false;
        guard.lease.take()
    }

    /// Non-blocking: `Ok(Some(()))` once the staging buffer is mapped and ready to read.
    pub(crate) fn poll_ready(&self) -> Result<Option<()>, GpuError> {
        self.slot.query()
    }

    /// Reads the mapped bytes with `f`, then unmaps the staging buffer and returns it to the
    /// pool. Call only after [`Self::poll_ready`] returned `Ok(Some(()))`, and never from inside
    /// a `wgpu` callback.
    pub(crate) fn read_mapped<T>(&self, f: impl FnOnce(&[u8]) -> T) -> Result<T, GpuError> {
        let lease = self.take_mapped_lease().ok_or(GpuError::AlreadyConsumed)?;
        self.slot.mark_consumed();
        let out = {
            let mapped = lease
                .buffer()
                .get_mapped_range(0..self.byte_len)
                .map_err(|err| GpuError::MapRange(err.to_string()))?;
            f(&mapped)
        };
        lease.unmap_and_return();
        Ok(out)
    }
}

#[cfg(not(target_arch = "wasm32"))]
type BoxedDecoder<T> = Box<dyn FnOnce(&[u8]) -> Result<T, GpuError> + Send + 'static>;

#[cfg(target_arch = "wasm32")]
type BoxedDecoder<T> = Box<dyn FnOnce(&[u8]) -> Result<T, GpuError> + 'static>;

/// Standalone, `'static` handle to an in-flight GPU-to-CPU readback backed by
/// [`crate::staging::StagingPool`].
///
/// Holds no borrow of `GpuStream` or `Simulation`, making it safe to await across Python
/// `asyncio` coroutines and native/WASM Rust tasks simultaneously.
///
/// Querying, polling, registering callbacks, or waiting on an unsubmitted readback automatically
/// flushes its originating [`GpuStream`] so callers can never accidentally deadlock.
pub struct GpuReadback<T: MaybeSend + 'static> {
    ctx: GpuContext,
    state: Arc<ReadbackState>,
    stream: Weak<StreamShared>,
    decoder: Mutex<Option<BoxedDecoder<T>>>,
}

impl<T: MaybeSend + 'static> GpuReadback<T> {
    pub(crate) fn new<D: ReadbackDecoder<Output = T>>(
        ctx: GpuContext,
        state: Arc<ReadbackState>,
        stream: Weak<StreamShared>,
        decoder: D,
    ) -> Self {
        Self {
            ctx,
            state,
            stream,
            decoder: Mutex::new(Some(Box::new(move |bytes| decoder.decode(bytes)))),
        }
    }

    fn ensure_flushed(&self) {
        if self.state.slot.is_encoded()
            && let Some(shared) = self.stream.upgrade()
        {
            shared.flush();
        }
    }

    /// Returns `true` if this readback has already been consumed.
    pub fn is_consumed(&self) -> bool {
        self.decoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
    }

    /// Returns `true` if the originating stream has not flushed this readback yet.
    pub fn is_encoded(&self) -> bool {
        self.state.slot.is_encoded()
    }

    /// Non-blockingly polls the GPU and decodes the result once ready, or returns `Ok(None)` if
    /// still in flight. Automatically flushes the originating stream if not yet submitted.
    pub fn try_take(&mut self) -> Result<Option<T>, GpuError> {
        if self.is_consumed() {
            return Err(GpuError::AlreadyConsumed);
        }
        self.ensure_flushed();
        self.ctx.poll_once();
        match self.state.slot.query()? {
            None => Ok(None),
            Some(()) => self.decode_ready().map(Some),
        }
    }

    /// Non-blockingly polls ONLY if already submitted, without triggering an auto-flush.
    /// Useful for internal background draining of ring slots while building a new batch.
    pub fn try_take_if_submitted(&mut self) -> Result<Option<T>, GpuError> {
        if self.is_consumed() {
            return Err(GpuError::AlreadyConsumed);
        }
        if self.state.slot.is_encoded() {
            return Ok(None);
        }
        self.ctx.poll_once();
        match self.state.slot.query()? {
            None => Ok(None),
            Some(()) => self.decode_ready().map(Some),
        }
    }

    /// Registers a one-shot wakeup callback invoked when the GPU readback finishes (or immediately
    /// if already ready). Automatically flushes the originating stream if not yet submitted.
    /// Contract: `f` must not call back into `wgpu`.
    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        self.ensure_flushed();
        self.state.slot.on_ready(Box::new(f));
    }

    /// Transforms the decoded output lazily when the readback completes.
    pub fn map<U, F>(self, f: F) -> GpuReadback<U>
    where
        U: MaybeSend + 'static,
        F: FnOnce(T) -> U + MaybeSend + 'static,
    {
        let prev = self
            .decoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let next_decoder: Option<BoxedDecoder<U>> = prev.map(|dec| {
            let mapped: BoxedDecoder<U> = Box::new(move |bytes| dec(bytes).map(f));
            mapped
        });
        GpuReadback {
            ctx: self.ctx.clone(),
            state: Arc::clone(&self.state),
            stream: Weak::clone(&self.stream),
            decoder: Mutex::new(next_decoder),
        }
    }

    /// Explicitly blocks the current thread until *this specific readback* completes (native only).
    /// Automatically flushes the originating stream if not yet submitted.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(mut self) -> Result<T, GpuError> {
        if self.is_consumed() {
            return Err(GpuError::AlreadyConsumed);
        }
        self.ensure_flushed();
        profiled_wait(
            &self.ctx,
            &self.state.slot,
            "GpuReadback::wait_blocking",
            || self.state.slot.wait_blocking(self.ctx.poller()),
        )?;
        self.decode_ready()
    }

    fn decode_ready(&mut self) -> Result<T, GpuError> {
        let decoder = self
            .decoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or(GpuError::AlreadyConsumed)?;
        let byte_len = self.state.byte_len;
        if byte_len == 0 {
            self.state.slot.mark_consumed();
            return decoder(&[]);
        }

        let lease = self
            .state
            .take_mapped_lease()
            .ok_or(GpuError::AlreadyConsumed)?;
        self.state.slot.mark_consumed();

        let result = {
            let mapped = lease
                .buffer()
                .get_mapped_range(0..byte_len)
                .map_err(|err| GpuError::MapRange(err.to_string()))?;
            let decoded = decoder(&mapped);
            drop(mapped);
            decoded
        };
        lease.unmap_and_return();
        result
    }
}

impl<T: MaybeSend + 'static> Future for GpuReadback<T> {
    type Output = Result<T, GpuError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.is_consumed() {
            return Poll::Ready(Err(GpuError::AlreadyConsumed));
        }
        this.ensure_flushed();
        match this.state.slot.poll_waker(cx.waker()) {
            Ok(Some(())) => {
                finish_await(&this.ctx, &this.state.slot, "await GpuReadback");
                Poll::Ready(this.decode_ready())
            }
            Ok(None) => {
                this.state.slot.note_await_pending();
                Poll::Pending
            }
            Err(err) => {
                let _ = this.decoder.lock().unwrap_or_else(|e| e.into_inner()).take();
                Poll::Ready(Err(err))
            }
        }
    }
}

impl<T: MaybeSend + 'static> Drop for GpuReadback<T> {
    fn drop(&mut self) {
        if !self.is_consumed() {
            self.state.cancel_from_drop();
        }
    }
}

struct StreamState {
    encoder: Option<wgpu::CommandEncoder>,
    upload_slabs: Vec<UploadSlab>,
    pending_maps: Vec<Arc<ReadbackState>>,
    pending_events: Vec<Arc<CompletionSlot>>,
    pending_ops: usize,
    auto_flush_threshold: Option<usize>,
}

impl StreamState {
    fn is_empty(&self) -> bool {
        self.encoder.is_none()
            && self.upload_slabs.is_empty()
            && self.pending_maps.is_empty()
            && self.pending_events.is_empty()
    }

    fn ensure_encoder<'a>(
        &'a mut self,
        device: &wgpu::Device,
        label: Option<&str>,
    ) -> &'a mut wgpu::CommandEncoder {
        if self.encoder.is_none() {
            self.encoder = Some(device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor { label },
            ));
        }
        self.encoder.as_mut().unwrap()
    }
}

pub(crate) struct StreamShared {
    ctx: GpuContext,
    label: Option<String>,
    state: Mutex<StreamState>,
    /// Timestamp queries for passes timed since the last flush. Locked inside `state` (by
    /// `profiler::begin_compute_pass` within `with_encoder`), never the other way round.
    timings: Arc<Mutex<StreamTimings>>,
}

impl StreamShared {
    /// The stream's command encoder, created on first use. While GPU timing is on and the
    /// device can write timestamps between passes, a new encoder starts with one, so the
    /// profiler sees when the GPU began this command buffer and not just its timed passes.
    fn encoder<'a>(&self, state: &'a mut StreamState) -> &'a mut wgpu::CommandEncoder {
        let created = state.encoder.is_none();
        let encoder = state.ensure_encoder(&self.ctx.device, self.label.as_deref());
        if created && self.ctx.profiler().encoder_timing_active() {
            let mut timings = self.timings.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((query_set, index)) = timings.begin_command_buffer(self.ctx.profiler()) {
                encoder.write_timestamp(&query_set, index);
            }
        }
        encoder
    }

    fn flush(&self) {
        crate::profile_scope!("GpuStream::flush");
        let (slabs, encoder, mut pending_maps, events) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                return;
            }
            guard.pending_ops = 0;
            (
                std::mem::take(&mut guard.upload_slabs),
                guard.encoder.take(),
                std::mem::take(&mut guard.pending_maps),
                std::mem::take(&mut guard.pending_events),
            )
        };

        // 1. Flush upload slabs via `queue.write_buffer` BEFORE `queue.submit`, so all
        //    `copy_buffer_to_buffer` commands inside `encoder` see the exact staged bytes.
        for slab in &slabs {
            if !slab.cpu.is_empty() {
                self.ctx.queue.write_buffer(&slab.gpu, 0, &slab.cpu);
            }
        }

        // 2. Submit command buffer (or an empty command buffer if only events were recorded).
        let mut encoder = encoder.unwrap_or_else(|| {
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: self.label.as_deref(),
                })
        });

        // Close the command buffer's own timestamp span, then resolve this batch's timestamps at
        // the end of the same command buffer. Its readback starts with the others in step 3.
        let (stream_name, taken) = {
            let mut timings = self.timings.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((query_set, index)) = timings.end_command_buffer(self.ctx.profiler()) {
                encoder.write_timestamp(&query_set, index);
            }
            (Arc::clone(timings.stream()), timings.take())
        };
        let profiling = !taken.is_empty() || profiler::is_enabled();
        // Link the events and readbacks of this submission to its profiler record, so a CPU
        // wait on one of them names the submission it waited for.
        let profile_id = profiling.then(|| self.ctx.profiler().next_submission_id());
        if let Some(id) = profile_id {
            for rb in &pending_maps {
                rb.slot.set_profile_submission(id);
            }
            for ev in &events {
                ev.set_profile_submission(id);
            }
        }
        let timestamps =
            self.ctx
                .profiler()
                .encode_resolve(taken, &mut encoder, self.ctx.staging_pool());
        if let Some(readback) = timestamps.as_ref().and_then(|ts| ts.readback()) {
            pending_maps.push(Arc::clone(readback));
        }

        let cpu_submit_ns = profiler::now_ns();
        let sub_idx = {
            crate::profile_scope!("queue.submit");
            self.ctx.queue.submit([encoder.finish()])
        };
        let cpu_submitted_ns = profiler::now_ns();

        // WebGPU orders future `queue.write_buffer` calls strictly after `sub_idx`, so upload
        // slabs can be recycled immediately without waiting for GPU completion.
        for slab in slabs {
            self.ctx.upload_pool().recycle(slab);
        }

        // 3. Initiate deferred `map_async` calls strictly AFTER `queue.submit`.
        let mut needs_poll = false;
        for rb in pending_maps {
            if rb.start_map_async(sub_idx.clone()) {
                needs_poll = true;
            }
        }

        // 4. Attach a single `on_submitted_work_done` callback to complete all events for this
        //    submission in one shot.
        if !events.is_empty() {
            let mut active = Vec::with_capacity(events.len());
            for ev in events {
                if ev.mark_submitted(sub_idx.clone()) {
                    active.push(ev);
                }
            }
            if !active.is_empty() {
                needs_poll = true;
                self.ctx.queue.on_submitted_work_done(move || {
                    for ev in active {
                        ev.complete(Ok(()));
                    }
                });
            }
        }

        // 5. While profiling, record when this submission went in and when it came back.
        if let Some(id) = profile_id {
            let cpu_done_ns = Arc::new(AtomicU64::new(0));
            let done = Arc::clone(&cpu_done_ns);
            self.ctx.queue.on_submitted_work_done(move || {
                // `0` means "not yet", so never store it.
                done.store(profiler::now_ns().max(1), Ordering::Release);
            });
            self.ctx.profiler().push_submission(
                id,
                stream_name,
                cpu_submit_ns,
                cpu_submitted_ns,
                cpu_done_ns,
                timestamps,
            );
            needs_poll = true;
        }

        // 6. Wake the native background poller (no-op on Manual / wasm32).
        if needs_poll {
            self.ctx.poller().register_submission(sub_idx);
        }
    }

    fn abort(&self) {
        let (slabs, pending_maps, events) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.encoder = None;
            guard.pending_ops = 0;
            (
                std::mem::take(&mut guard.upload_slabs),
                std::mem::take(&mut guard.pending_maps),
                std::mem::take(&mut guard.pending_events),
            )
        };
        let taken = self
            .timings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.ctx.profiler().discard(taken);
        for slab in slabs {
            self.ctx.upload_pool().recycle(slab);
        }
        for rb in pending_maps {
            rb.abort_before_submit();
        }
        for ev in events {
            ev.complete(Err(GpuError::Cancelled));
        }
    }
}

impl Drop for StreamShared {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Persistent, cheaply cloneable ordered GPU command stream handle (analogous to `cudaStream_t`
/// over WebGPU's `wgpu::Queue`).
///
/// All clones of a `GpuStream` share the same underlying command encoder and upload slabs, so
/// independent subsystems (`Simulation`, `FieldRenderShader` renderers, `FieldStreamer`, custom shaders)
/// synchronize simply by recording commands onto clones of the same stream in call order.
///
/// Commands are submitted explicitly via [`Self::flush`], automatically when a [`StreamScope`]
/// exits, automatically when [`Self::record_op`] crosses `auto_flush_threshold`, lazily whenever
/// a caller awaits/waits on a [`GpuReadback`] or [`GpuEvent`] (preventing deadlocks), or when the
/// last clone of the stream is dropped.
#[derive(Clone)]
pub struct GpuStream {
    inner: Arc<StreamShared>,
}

impl GpuStream {
    pub(crate) fn new(ctx: GpuContext, label: Option<&str>) -> Self {
        Self {
            inner: Arc::new(StreamShared {
                ctx,
                label: label.map(str::to_owned),
                state: Mutex::new(StreamState {
                    encoder: None,
                    upload_slabs: Vec::new(),
                    pending_maps: Vec::new(),
                    pending_events: Vec::new(),
                    pending_ops: 0,
                    auto_flush_threshold: None,
                }),
                timings: Arc::new(Mutex::new(StreamTimings::new(label))),
            }),
        }
    }

    pub fn context(&self) -> &GpuContext {
        &self.inner.ctx
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.inner.ctx.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.inner.ctx.queue
    }

    pub fn label(&self) -> Option<&str> {
        self.inner.label.as_deref()
    }

    /// Returns `true` if no unsubmitted commands, staged uploads, readbacks, or events are queued.
    pub fn is_empty(&self) -> bool {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_empty()
    }

    /// Configures an automatic flush threshold on [`Self::record_op`] calls (e.g., `Some(64)` FDTD
    /// steps per GPU submission). Pass `None` for purely manual / readback-triggered flushing.
    pub fn set_auto_flush_threshold(&self, threshold: Option<usize>) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.auto_flush_threshold = threshold.map(|n| n.max(1));
    }

    pub fn auto_flush_threshold(&self) -> Option<usize> {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.auto_flush_threshold
    }

    /// Records completion of one logical operation (such as one FDTD step) and automatically
    /// flushes if `pending_ops` reaches `auto_flush_threshold`.
    pub fn record_op(&self) {
        let should_flush = {
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.pending_ops += 1;
            guard
                .auto_flush_threshold
                .is_some_and(|limit| guard.pending_ops >= limit)
        };
        if should_flush {
            self.flush();
        }
    }

    /// Executes `f` with exclusive mutable access to the active `wgpu::CommandEncoder` (creating
    /// it lazily on first use).
    ///
    /// While profiling is on, compute passes `f` begins with
    /// [`profiler::begin_compute_pass`] are timed on the GPU.
    pub fn with_encoder<R>(&self, f: impl FnOnce(&mut wgpu::CommandEncoder) -> R) -> R {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let encoder = self.inner.encoder(&mut guard);
        let _timing = ActiveStreamGuard::enter(self.inner.ctx.profiler(), &self.inner.timings);
        f(encoder)
    }

    /// Enqueues a **stream-ordered** host-to-device write into `dst` at `dst_offset`.
    ///
    /// Unlike `queue.write_buffer` (which executes before the entire `CommandEncoder`), bytes are
    /// staged into a pooled upload slab and copied via `encoder.copy_buffer_to_buffer(...)` at the
    /// exact point in the stream where `stage_write` is called. Multiple updates to the same
    /// uniform or storage buffer inside one batch never clobber earlier passes.
    pub fn stage_write(
        &self,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let len = bytes.len() as u64;
        if !dst_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::Validation(format!(
                "stage_write dst_offset ({dst_offset}) must be a multiple of {}",
                wgpu::COPY_BUFFER_ALIGNMENT
            )));
        }
        if !len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::Validation(format!(
                "stage_write byte length ({len}) must be a multiple of {}",
                wgpu::COPY_BUFFER_ALIGNMENT
            )));
        }
        if dst_offset + len > dst.size() {
            return Err(GpuError::Validation(format!(
                "stage_write range {dst_offset}..{} exceeds destination buffer size {}",
                dst_offset + len,
                dst.size()
            )));
        }

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let needs_new_slab = guard
            .upload_slabs
            .last()
            .is_none_or(|slab| slab.remaining() < len);
        if needs_new_slab {
            let slab = self.inner.ctx.upload_pool().acquire(len);
            guard.upload_slabs.push(slab);
        }

        let (slab_buf, src_offset) = {
            let slab = guard.upload_slabs.last_mut().unwrap();
            let offset = slab.append_aligned(bytes);
            (slab.gpu.clone(), offset)
        };
        let encoder = self.inner.encoder(&mut guard);
        encoder.copy_buffer_to_buffer(&slab_buf, src_offset, dst, dst_offset, len);
        Ok(())
    }

    /// Convenience wrapper over [`Self::stage_write`] for any `bytemuck::Pod` struct or scalar.
    pub fn stage_pod<T: bytemuck::Pod>(
        &self,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        value: &T,
    ) -> Result<(), GpuError> {
        self.stage_write(dst, dst_offset, bytemuck::bytes_of(value))
    }

    /// Enqueues a pooled GPU-to-CPU buffer copy and returns a standalone [`GpuReadback`].
    ///
    /// The returned handle can be held across `.await` points without borrowing `self`; `map_async`
    /// is deferred automatically until [`Self::flush`] runs (and awaiting/waiting on the handle
    /// will automatically flush this stream if needed).
    pub fn read_buffer<D: ReadbackDecoder>(
        &self,
        src: &wgpu::Buffer,
        src_offset: u64,
        byte_len: u64,
        decoder: D,
    ) -> Result<GpuReadback<D::Output>, GpuError> {
        if !src_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::Validation(format!(
                "read_buffer src_offset ({src_offset}) must be a multiple of {}",
                wgpu::COPY_BUFFER_ALIGNMENT
            )));
        }
        if !byte_len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::Validation(format!(
                "read_buffer byte_len ({byte_len}) must be a multiple of {}",
                wgpu::COPY_BUFFER_ALIGNMENT
            )));
        }
        if src_offset + byte_len > src.size() {
            return Err(GpuError::Validation(format!(
                "read_buffer range {src_offset}..{} exceeds source buffer size {}",
                src_offset + byte_len,
                src.size()
            )));
        }

        let weak = Arc::downgrade(&self.inner);
        if byte_len == 0 {
            let state = ReadbackState::new(None, 0);
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.pending_maps.push(Arc::clone(&state));
            return Ok(GpuReadback::new(self.inner.ctx.clone(), state, weak, decoder));
        }

        let lease = self.inner.ctx.staging_pool().acquire(byte_len);
        let staging_buf = lease.buffer().clone();
        let state = ReadbackState::new(Some(lease), byte_len);

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let encoder = self.inner.encoder(&mut guard);
        encoder.copy_buffer_to_buffer(src, src_offset, &staging_buf, 0, byte_len);
        guard.pending_maps.push(Arc::clone(&state));

        Ok(GpuReadback::new(self.inner.ctx.clone(), state, weak, decoder))
    }

    /// Enqueues a pooled 2D texture-to-CPU readback and returns a standalone [`GpuReadback`].
    pub fn read_texture_2d<D: ReadbackDecoder>(
        &self,
        src: &wgpu::Texture,
        width: u32,
        height: u32,
        padded_bytes_per_row: u32,
        decoder: D,
    ) -> Result<GpuReadback<D::Output>, GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::Validation(format!(
                "read_texture_2d dimensions must be > 0 (got {width}x{height})"
            )));
        }
        if !padded_bytes_per_row.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) {
            return Err(GpuError::Validation(format!(
                "padded_bytes_per_row ({padded_bytes_per_row}) must be a multiple of {}",
                wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
            )));
        }

        let byte_len = (padded_bytes_per_row as u64) * (height as u64);
        let lease = self.inner.ctx.staging_pool().acquire(byte_len);
        let staging_buf = lease.buffer().clone();
        let state = ReadbackState::new(Some(lease), byte_len);
        let weak = Arc::downgrade(&self.inner);

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let encoder = self.inner.encoder(&mut guard);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        guard.pending_maps.push(Arc::clone(&state));

        Ok(GpuReadback::new(self.inner.ctx.clone(), state, weak, decoder))
    }

    /// Records a [`GpuEvent`] that resolves when the current batch finishes on the GPU.
    pub fn record_event(&self) -> GpuEvent {
        let slot = CompletionSlot::new_encoded();
        let weak = Arc::downgrade(&self.inner);
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.pending_events.push(Arc::clone(&slot));
        GpuEvent::new(self.inner.ctx.clone(), slot, weak)
    }

    /// Submits all currently recorded commands, flushes staged upload slabs, and initiates all
    /// deferred `map_async` readbacks and recorded [`GpuEvent`]s without consuming the stream.
    pub fn flush(&self) {
        self.inner.flush();
    }

    /// Records a completion [`GpuEvent`] and immediately flushes the stream.
    pub fn flush_with_event(&self) -> GpuEvent {
        let done_event = self.record_event();
        self.flush();
        done_event
    }

    /// Flushes all pending commands and blocks until the GPU completes them (native only; on
    /// `wasm32`, flushes without blocking).
    pub fn sync(&self) -> Result<(), GpuError> {
        let ev = self.flush_with_event();
        #[cfg(not(target_arch = "wasm32"))]
        {
            ev.wait_blocking_as("GpuStream::sync")
        }
        #[cfg(target_arch = "wasm32")]
        {
            drop(ev);
            Ok(())
        }
    }

    /// Discards all currently unsubmitted commands and marks their pending events/readbacks as
    /// [`GpuError::Cancelled`]. The stream remains usable for subsequent commands.
    pub fn abort(&self) {
        self.inner.abort();
    }

    /// Returns an RAII [`StreamScope`] guard that automatically calls [`Self::flush`] when dropped.
    pub fn scoped(&self) -> StreamScope {
        StreamScope {
            stream: self.clone(),
        }
    }
}

/// RAII scope guard created by [`GpuStream::scoped`] that flushes the stream on `Drop`.
pub struct StreamScope {
    stream: GpuStream,
}

impl StreamScope {
    pub fn stream(&self) -> &GpuStream {
        &self.stream
    }
}

impl Drop for StreamScope {
    fn drop(&mut self) {
        self.stream.flush();
    }
}
