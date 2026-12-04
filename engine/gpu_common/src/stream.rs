use std::{
    future::Future,
    marker::PhantomData,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};

use crate::{
    context::GpuContext,
    error::{GpuError, MaybeSend},
    poller::CompletionSlot,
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
#[derive(Clone)]
pub struct GpuEvent {
    ctx: GpuContext,
    slot: Arc<CompletionSlot>,
}

impl GpuEvent {
    pub(crate) fn new(ctx: GpuContext, slot: Arc<CompletionSlot>) -> Self {
        Self { ctx, slot }
    }

    /// Non-blockingly queries whether the GPU has reached this event (`cudaEventQuery`).
    pub fn is_ready(&self) -> Result<bool, GpuError> {
        self.ctx.poll_once();
        Ok(self.slot.query()?.is_some())
    }

    /// Registers a one-shot callback invoked when the event completes (or immediately if already
    /// complete). Used by Python `asyncio` (`loop.call_soon_threadsafe`) and custom host hooks.
    ///
    /// Contract: `f` must not call back into `wgpu`.
    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        self.slot.on_ready(Box::new(f));
    }

    /// Blocks the current thread until *this specific submission* completes (native only).
    ///
    /// Unlike `device.poll(Wait { submission_index: None })`, later submissions enqueued after this
    /// event do not delay wakeup.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(&self) -> Result<(), GpuError> {
        self.slot.wait_blocking(self.ctx.poller())
    }
}

impl Future for GpuEvent {
    type Output = Result<(), GpuError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.slot.poll_waker(cx.waker()) {
            Ok(Some(())) => Poll::Ready(Ok(())),
            Ok(None) => Poll::Pending,
            Err(err) => Poll::Ready(Err(err)),
        }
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
/// Lock discipline: `lease_state` and `slot` are NEVER held simultaneously.
pub(crate) struct ReadbackState {
    slot: Arc<CompletionSlot>,
    lease_state: Mutex<LeaseState>,
    byte_len: u64,
}

impl ReadbackState {
    fn new(lease: Option<StagingLease>, byte_len: u64) -> Arc<Self> {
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

    /// Called by `GpuStream::submit()` strictly AFTER `queue.submit(...)` returns `sub_idx`.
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

    /// Called by `GpuStream::abort()` when the stream is discarded before submission.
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
    fn cancel_from_drop(&self) {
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
}

#[cfg(not(target_arch = "wasm32"))]
type BoxedDecoder<T> = Box<dyn FnOnce(&[u8]) -> Result<T, GpuError> + Send + 'static>;

#[cfg(target_arch = "wasm32")]
type BoxedDecoder<T> = Box<dyn FnOnce(&[u8]) -> Result<T, GpuError> + 'static>;

/// Standalone, `'static` handle to an in-flight GPU-to-CPU readback backed by
/// [`crate::staging::StagingPool`].
///
/// Holds no borrow of `GpuStream` or `Simulation`, making it safe to await across browser WASM
/// `Promise` boundaries, Python `asyncio` coroutines, and native Rust tasks simultaneously.
pub struct GpuReadback<T: MaybeSend + 'static> {
    ctx: GpuContext,
    state: Arc<ReadbackState>,
    decoder: Mutex<Option<BoxedDecoder<T>>>,
}

impl<T: MaybeSend + 'static> GpuReadback<T> {
    pub(crate) fn new<D: ReadbackDecoder<Output = T>>(
        ctx: GpuContext,
        state: Arc<ReadbackState>,
        decoder: D,
    ) -> Self {
        Self {
            ctx,
            state,
            decoder: Mutex::new(Some(Box::new(move |bytes| decoder.decode(bytes)))),
        }
    }

    /// Returns `true` if this readback has already been consumed.
    pub fn is_consumed(&self) -> bool {
        self.decoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
    }

    /// Non-blockingly polls the GPU and decodes the result once ready, or returns `Ok(None)` if
    /// still in flight.
    pub fn try_take(&mut self) -> Result<Option<T>, GpuError> {
        if self.is_consumed() {
            return Err(GpuError::AlreadyConsumed);
        }
        self.ctx.poll_once();
        match self.state.slot.query()? {
            None => Ok(None),
            Some(()) => self.decode_ready().map(Some),
        }
    }

    /// Registers a one-shot wakeup callback invoked when the GPU readback finishes (or immediately
    /// if already ready). Contract: `f` must not call back into `wgpu`.
    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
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
            decoder: Mutex::new(next_decoder),
        }
    }

    /// Explicitly blocks the current thread until *this specific readback* completes (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(mut self) -> Result<T, GpuError> {
        if self.is_consumed() {
            return Err(GpuError::AlreadyConsumed);
        }
        self.state.slot.wait_blocking(self.ctx.poller())?;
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
        match this.state.slot.poll_waker(cx.waker()) {
            Ok(Some(())) => Poll::Ready(this.decode_ready()),
            Ok(None) => Poll::Pending,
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

/// Ordered GPU command recording stream (analogous to `cudaStream_t` over WebGPU's `wgpu::Queue`).
///
/// Packs compute passes, render passes, stream-ordered inline uploads ([`Self::stage_write`]),
/// pooled readbacks ([`Self::read_buffer`], [`Self::read_texture_2d`]), and completion events
/// ([`Self::record_event`]) into one `wgpu::CommandEncoder` and one `queue.submit(...)`.
///
/// Dropping a non-empty `GpuStream` automatically submits it unless [`Self::abort`] was called.
pub struct GpuStream {
    ctx: GpuContext,
    label: Option<String>,
    encoder: Option<wgpu::CommandEncoder>,
    upload_slabs: Vec<UploadSlab>,
    pending_maps: Vec<Arc<ReadbackState>>,
    pending_events: Vec<Arc<CompletionSlot>>,
    submitted_or_aborted: bool,
}

impl GpuStream {
    pub(crate) fn new(ctx: GpuContext, label: Option<&str>) -> Self {
        Self {
            ctx,
            label: label.map(str::to_owned),
            encoder: None,
            upload_slabs: Vec::new(),
            pending_maps: Vec::new(),
            pending_events: Vec::new(),
            submitted_or_aborted: false,
        }
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.ctx.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.ctx.queue
    }

    /// Returns `true` if no commands, staged uploads, readbacks, or events have been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.encoder.is_none()
            && self.upload_slabs.is_empty()
            && self.pending_maps.is_empty()
            && self.pending_events.is_empty()
    }

    /// Returns mutable access to the active `wgpu::CommandEncoder`, lazily creating it on first use.
    pub fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        if self.encoder.is_none() {
            self.encoder = Some(self.ctx.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: self.label.as_deref(),
                },
            ));
        }
        self.encoder.as_mut().unwrap()
    }

    /// Enqueues a **stream-ordered** host-to-device write into `dst` at `dst_offset`.
    ///
    /// Unlike `queue.write_buffer` (which executes before the entire `CommandEncoder`), bytes are
    /// staged into a pooled upload slab and copied via `encoder.copy_buffer_to_buffer(...)` at the
    /// exact point in the stream where `stage_write` is called. Multiple updates to the same
    /// uniform or storage buffer inside one `GpuStream` never clobber earlier passes.
    pub fn stage_write(
        &mut self,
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

        let needs_new_slab = self
            .upload_slabs
            .last()
            .is_none_or(|slab| slab.remaining() < len);
        if needs_new_slab {
            let slab = self.ctx.upload_pool().acquire(len);
            self.upload_slabs.push(slab);
        }

        // Write into the active slab and record a GPU-to-GPU copy at this exact encoder position.
        let (slab_buf, src_offset) = {
            let slab = self.upload_slabs.last_mut().unwrap();
            let offset = slab.append_aligned(bytes);
            (slab.gpu.clone(), offset)
        };
        self.encoder()
            .copy_buffer_to_buffer(&slab_buf, src_offset, dst, dst_offset, len);
        Ok(())
    }

    /// Convenience wrapper over [`Self::stage_write`] for any `bytemuck::Pod` struct or scalar.
    pub fn stage_pod<T: bytemuck::Pod>(
        &mut self,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        value: &T,
    ) -> Result<(), GpuError> {
        self.stage_write(dst, dst_offset, bytemuck::bytes_of(value))
    }

    /// Enqueues a pooled GPU-to-CPU buffer copy and returns a standalone [`GpuReadback`].
    ///
    /// The returned handle can be held across `.await` points without borrowing `self`; `map_async`
    /// is deferred automatically until [`Self::submit`] runs.
    pub fn read_buffer<D: ReadbackDecoder>(
        &mut self,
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

        if byte_len == 0 {
            let state = ReadbackState::new(None, 0);
            self.pending_maps.push(Arc::clone(&state));
            return Ok(GpuReadback::new(self.ctx.clone(), state, decoder));
        }

        let lease = self.ctx.staging_pool().acquire(byte_len);
        let staging_buf = lease.buffer().clone();
        self.encoder()
            .copy_buffer_to_buffer(src, src_offset, &staging_buf, 0, byte_len);

        let state = ReadbackState::new(Some(lease), byte_len);
        self.pending_maps.push(Arc::clone(&state));
        Ok(GpuReadback::new(self.ctx.clone(), state, decoder))
    }

    /// Enqueues a pooled 2D texture-to-CPU readback and returns a standalone [`GpuReadback`].
    pub fn read_texture_2d<D: ReadbackDecoder>(
        &mut self,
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
        let lease = self.ctx.staging_pool().acquire(byte_len);
        let staging_buf = lease.buffer().clone();

        self.encoder().copy_texture_to_buffer(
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

        let state = ReadbackState::new(Some(lease), byte_len);
        self.pending_maps.push(Arc::clone(&state));
        Ok(GpuReadback::new(self.ctx.clone(), state, decoder))
    }

    /// Records a [`GpuEvent`] that resolves when this stream's submission finishes on the GPU.
    pub fn record_event(&mut self) -> GpuEvent {
        let slot = CompletionSlot::new_encoded();
        self.pending_events.push(Arc::clone(&slot));
        GpuEvent::new(self.ctx.clone(), slot)
    }

    /// Submits all recorded commands, flushes staged upload slabs, and initiates all deferred
    /// `map_async` readbacks and recorded [`GpuEvent`]s.
    pub fn submit(mut self) {
        self.submit_internal();
    }

    /// Records a completion [`GpuEvent`] and submits all recorded commands in one call.
    pub fn submit_with_event(mut self) -> GpuEvent {
        let done_event = self.record_event();
        self.submit_internal();
        done_event
    }

    /// Discards all recorded commands and marks pending events/readbacks as [`GpuError::Cancelled`].
    pub fn abort(mut self) {
        self.submitted_or_aborted = true;
        self.encoder = None;
        for slab in self.upload_slabs.drain(..) {
            self.ctx.upload_pool().recycle(slab);
        }
        for rb in self.pending_maps.drain(..) {
            rb.abort_before_submit();
        }
        for ev in self.pending_events.drain(..) {
            ev.complete(Err(GpuError::Cancelled));
        }
    }

    fn submit_internal(&mut self) {
        if self.submitted_or_aborted {
            return;
        }
        self.submitted_or_aborted = true;

        // 1. Flush upload slabs via `queue.write_buffer` BEFORE `queue.submit`, so all
        //    `copy_buffer_to_buffer` commands inside `encoder` see the exact staged bytes.
        let slabs = std::mem::take(&mut self.upload_slabs);
        for slab in &slabs {
            if !slab.cpu.is_empty() {
                self.ctx.queue.write_buffer(&slab.gpu, 0, &slab.cpu);
            }
        }

        // 2. Submit command buffer (or an empty command buffer if only events were recorded).
        let encoder = self.encoder.take().unwrap_or_else(|| {
            self.ctx.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: self.label.as_deref(),
                },
            )
        });
        let sub_idx = self.ctx.queue.submit([encoder.finish()]);

        // WebGPU orders future `queue.write_buffer` calls strictly after `sub_idx`, so upload
        // slabs can be recycled immediately without waiting for GPU completion.
        for slab in slabs {
            self.ctx.upload_pool().recycle(slab);
        }

        // 3. Initiate deferred `map_async` calls strictly AFTER `queue.submit`.
        let mut needs_poll = false;
        for rb in self.pending_maps.drain(..) {
            if rb.start_map_async(sub_idx.clone()) {
                needs_poll = true;
            }
        }

        // 4. Attach a single `on_submitted_work_done` callback to complete all events for this
        //    submission in one shot.
        let events = std::mem::take(&mut self.pending_events);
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

        // 5. Wake the native background poller (no-op on Manual / wasm32).
        if needs_poll {
            self.ctx.poller().register_submission(sub_idx);
        }
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        if !self.submitted_or_aborted && !self.is_empty() {
            self.submit_internal();
        }
    }
}
