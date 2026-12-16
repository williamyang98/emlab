use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    task::Waker,
};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::VecDeque,
    sync::{Condvar, OnceLock},
    thread::{self, JoinHandle},
};

use crate::{error::GpuError, staging::StagingPool};

/// Controls how `wgpu::Device::poll` is driven for asynchronous completions (`GpuEvent`,
/// `GpuReadback`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollMode {
    /// No background poller thread.
    ///
    /// - Always used on `wasm32`, where browser WebGPU resolves `mapAsync` / `onSubmittedWorkDone`
    ///   automatically on the JS microtask queue.
    /// - Optional on native render loops (`winit` / `eframe`) that already pump `ctx.poll_once()`
    ///   each frame or call explicit `wait_blocking()`.
    Manual,
    /// Native-only: lazily spawns one lightweight background poller thread per `GpuContext`.
    ///
    /// Parks on a `Condvar` (0% CPU) when no submissions are in flight, and waits specifically on
    /// the oldest pending `wgpu::SubmissionIndex` so earlier readbacks wake immediately without
    /// waiting for later GPU batches. Required for zero-spin Rust `async` and Python `asyncio`.
    #[cfg(not(target_arch = "wasm32"))]
    Background,
}

impl PollMode {
    /// Recommended default for the current target (`Background` on native, `Manual` on `wasm32`).
    pub const fn default_for_target() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::Background
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::Manual
        }
    }
}

impl Default for PollMode {
    fn default() -> Self {
        Self::default_for_target()
    }
}

type ReadyCallback = Box<dyn FnOnce() + Send + 'static>;

#[derive(Debug)]
pub(crate) enum SlotLifecycle {
    /// Recorded onto a `GpuStream`, but `stream.submit()` has not run yet.
    Encoded,
    /// Submitted under `sub_idx`; awaiting GPU completion callback.
    InFlight {
        #[cfg(not(target_arch = "wasm32"))]
        sub_idx: wgpu::SubmissionIndex,
    },
    /// GPU callback has completed with `Ok(())` or an error.
    Ready(Result<(), GpuError>),
    /// Consumed by caller or cancelled.
    Consumed,
}

struct SlotInner {
    lifecycle: SlotLifecycle,
    wakers: Vec<Waker>,
    callbacks: Vec<ReadyCallback>,
}

/// Shared completion state backing both [`crate::stream::GpuEvent`] and
/// [`crate::stream::GpuReadback`].
///
/// Supports all three CUDA-style synchronization patterns without callback re-entrancy hazards:
/// - Non-blocking query (`poll_status`)
/// - Async / callback notification (`register_waker`, `on_ready`)
/// - Native `SubmissionIndex`-scoped blocking wait (`wait_blocking`)
pub(crate) struct CompletionSlot {
    inner: Mutex<SlotInner>,
    /// The profiler's id for the submission this slot completes with, plus one; `0` if none.
    profile_submission: AtomicU64,
    /// CPU time an awaiting task first found this slot pending, while profiling; `0` if not.
    await_start_ns: AtomicU64,
    #[cfg(not(target_arch = "wasm32"))]
    cvar: Condvar,
}

impl CompletionSlot {
    pub(crate) fn new_encoded() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(SlotInner {
                lifecycle: SlotLifecycle::Encoded,
                wakers: Vec::new(),
                callbacks: Vec::new(),
            }),
            profile_submission: AtomicU64::new(0),
            await_start_ns: AtomicU64::new(0),
            #[cfg(not(target_arch = "wasm32"))]
            cvar: Condvar::new(),
        })
    }

    /// Links this slot to the profiler's record of the submission it completes with.
    pub(crate) fn set_profile_submission(&self, id: u64) {
        self.profile_submission.store(id + 1, Ordering::Relaxed);
    }

    pub(crate) fn profile_submission(&self) -> Option<u64> {
        self.profile_submission
            .load(Ordering::Relaxed)
            .checked_sub(1)
    }

    /// Notes when an awaiting task first found the slot pending, while profiling is on.
    pub(crate) fn note_await_pending(&self) {
        if crate::profiler::is_enabled() {
            let _ = self.await_start_ns.compare_exchange(
                0,
                crate::profiler::now_ns().max(1),
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    /// Takes the time [`Self::note_await_pending`] stored, if any.
    pub(crate) fn take_await_start(&self) -> Option<u64> {
        match self.await_start_ns.swap(0, Ordering::Relaxed) {
            0 => None,
            t => Some(t),
        }
    }

    /// Returns `true` if the slot is still `Encoded` (its originating `GpuStream` has not flushed yet).
    pub(crate) fn is_encoded(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        matches!(guard.lifecycle, SlotLifecycle::Encoded)
    }

    /// Transitions `Encoded -> InFlight { sub_idx }`. Returns `false` if the slot was already
    /// cancelled/consumed before submission.
    pub(crate) fn mark_submitted(&self, sub_idx: wgpu::SubmissionIndex) -> bool {
        #[cfg(target_arch = "wasm32")]
        let _ = sub_idx;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(guard.lifecycle, SlotLifecycle::Encoded) {
            guard.lifecycle = SlotLifecycle::InFlight {
                #[cfg(not(target_arch = "wasm32"))]
                sub_idx,
            };
            true
        } else {
            false
        }
    }

    /// Completes the slot and notifies all registered wakers, callbacks, and blocking waiters.
    ///
    /// Drops the internal mutex *before* invoking wakers or callbacks so listeners can safely
    /// inspect the slot without deadlocking. Callbacks MUST NOT call back into `wgpu`.
    pub(crate) fn complete(&self, result: Result<(), GpuError>) {
        let (wakers, callbacks) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(
                guard.lifecycle,
                SlotLifecycle::Ready(_) | SlotLifecycle::Consumed
            ) {
                return;
            }
            guard.lifecycle = SlotLifecycle::Ready(result);
            #[cfg(not(target_arch = "wasm32"))]
            self.cvar.notify_all();
            (
                std::mem::take(&mut guard.wakers),
                std::mem::take(&mut guard.callbacks),
            )
        };

        for waker in wakers {
            waker.wake();
        }
        for cb in callbacks {
            cb();
        }
    }

    /// Marks an already-ready slot as consumed.
    pub(crate) fn mark_consumed(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.lifecycle = SlotLifecycle::Consumed;
        guard.wakers.clear();
        guard.callbacks.clear();
    }

    /// Queries the current completion state without blocking.
    ///
    /// Returns:
    /// - `Ok(None)` if `Encoded` or `InFlight`
    /// - `Ok(Some(()))` if `Ready(Ok(()))`
    /// - `Err(err)` if `Ready(Err(err))` or `Consumed`
    pub(crate) fn query(&self) -> Result<Option<()>, GpuError> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &guard.lifecycle {
            SlotLifecycle::Encoded | SlotLifecycle::InFlight { .. } => Ok(None),
            SlotLifecycle::Ready(Ok(())) => Ok(Some(())),
            SlotLifecycle::Ready(Err(err)) => Err(err.clone()),
            SlotLifecycle::Consumed => Err(GpuError::AlreadyConsumed),
        }
    }

    /// Registers a `Waker` if still pending, or returns the resolved status immediately.
    pub(crate) fn poll_waker(&self, waker: &Waker) -> Result<Option<()>, GpuError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &guard.lifecycle {
            SlotLifecycle::Encoded | SlotLifecycle::InFlight { .. } => {
                if !guard.wakers.iter().any(|w| w.will_wake(waker)) {
                    guard.wakers.push(waker.clone());
                }
                Ok(None)
            }
            SlotLifecycle::Ready(Ok(())) => Ok(Some(())),
            SlotLifecycle::Ready(Err(err)) => Err(err.clone()),
            SlotLifecycle::Consumed => Err(GpuError::AlreadyConsumed),
        }
    }

    /// Registers a one-shot completion callback (e.g. Python `loop.call_soon_threadsafe`).
    /// If the slot is already resolved, invokes `cb` immediately (outside the lock).
    pub(crate) fn on_ready(&self, cb: ReadyCallback) {
        let immediate = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &guard.lifecycle {
                SlotLifecycle::Encoded | SlotLifecycle::InFlight { .. } => {
                    guard.callbacks.push(cb);
                    None
                }
                SlotLifecycle::Ready(_) | SlotLifecycle::Consumed => Some(cb),
            }
        };
        if let Some(cb) = immediate {
            cb();
        }
    }

    /// Blocks the current thread until this specific slot resolves (native only).
    ///
    /// - In `PollMode::Background`: waits on `self.cvar` while the single poller thread drives
    ///   `device.poll(Wait { submission_index: Some(earliest), .. })`.
    /// - In `PollMode::Manual`: drives `device.poll(Wait { submission_index: Some(sub_idx), .. })`
    ///   directly for *only* this slot's submission.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn wait_blocking(&self, poller: &PollDriver) -> Result<(), GpuError> {
        match poller.mode() {
            PollMode::Background => {
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    match &guard.lifecycle {
                        SlotLifecycle::Encoded => return Err(GpuError::NotSubmitted),
                        SlotLifecycle::InFlight { .. } => {
                            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        SlotLifecycle::Ready(res) => return res.clone(),
                        SlotLifecycle::Consumed => return Err(GpuError::AlreadyConsumed),
                    }
                }
            }
            PollMode::Manual => {
                loop {
                    let sub_idx = {
                        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                        match &guard.lifecycle {
                            SlotLifecycle::Encoded => return Err(GpuError::NotSubmitted),
                            SlotLifecycle::InFlight { sub_idx } => sub_idx.clone(),
                            SlotLifecycle::Ready(res) => return res.clone(),
                            SlotLifecycle::Consumed => return Err(GpuError::AlreadyConsumed),
                        }
                    };
                    poller.poll_wait_submission(&sub_idx)?;
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct BackgroundState {
    pending: VecDeque<wgpu::SubmissionIndex>,
    shutdown: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct BackgroundHandle {
    state: Arc<(Mutex<BackgroundState>, Condvar)>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for BackgroundHandle {
    fn drop(&mut self) {
        {
            let mut guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.state.1.notify_all();
        }
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

/// Cross-platform `wgpu::Device::poll` driver owned by [`crate::context::GpuContext`].
pub(crate) struct PollDriver {
    #[cfg(not(target_arch = "wasm32"))]
    device: wgpu::Device,
    staging_pool: Arc<StagingPool>,
    mode: PollMode,
    #[cfg(not(target_arch = "wasm32"))]
    background: OnceLock<BackgroundHandle>,
}

impl PollDriver {
    pub(crate) fn new(
        device: wgpu::Device,
        staging_pool: Arc<StagingPool>,
        mode: PollMode,
    ) -> Arc<Self> {
        #[cfg(target_arch = "wasm32")]
        let _ = device;
        Arc::new(Self {
            #[cfg(not(target_arch = "wasm32"))]
            device,
            staging_pool,
            mode,
            #[cfg(not(target_arch = "wasm32"))]
            background: OnceLock::new(),
        })
    }

    pub(crate) fn mode(&self) -> PollMode {
        self.mode
    }

    /// Non-blockingly polls the device once and reclaims any cancelled staging buffers.
    pub(crate) fn poll_once(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
        self.staging_pool.reclaim_cancelled();
    }

    /// Registers a submission that has attached `map_async` or `on_submitted_work_done` callbacks.
    ///
    /// On native `PollMode::Background`, lazily starts the background poller thread and wakes it.
    /// On `PollMode::Manual` and `wasm32`, this is a no-op.
    pub(crate) fn register_submission(&self, sub_idx: wgpu::SubmissionIndex) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.mode == PollMode::Background {
            let bg = self.ensure_background();
            let mut guard = bg.state.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.pending.push_back(sub_idx);
            bg.state.1.notify_one();
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = sub_idx;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn poll_wait_submission(
        &self,
        sub_idx: &wgpu::SubmissionIndex,
    ) -> Result<(), GpuError> {
        match self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(sub_idx.clone()),
            timeout: None,
        }) {
            Ok(_) => {}
            Err(wgpu::PollError::WrongSubmissionIndex(_, _)) => {
                // Submission already retired; run a non-blocking poll to flush any newly
                // registered `map_async` / `on_submitted_work_done` callbacks.
                let _ = self.device.poll(wgpu::PollType::Poll);
            }
            Err(err) => return Err(GpuError::from(err)),
        }
        self.staging_pool.reclaim_cancelled();
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_background(&self) -> &BackgroundHandle {
        self.background.get_or_init(|| {
            let state = Arc::new((
                Mutex::new(BackgroundState {
                    pending: VecDeque::new(),
                    shutdown: false,
                }),
                Condvar::new(),
            ));
            let thread_state = Arc::clone(&state);
            let device = self.device.clone();
            let staging_pool = Arc::clone(&self.staging_pool);

            let handle = thread::Builder::new()
                .name("gpu_common_poller".to_owned())
                .spawn(move || {
                    loop {
                        let next_sub = {
                            let mut guard =
                                thread_state.0.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.pending.is_empty() && !guard.shutdown {
                                guard = thread_state
                                    .1
                                    .wait(guard)
                                    .unwrap_or_else(|e| e.into_inner());
                            }
                            if guard.shutdown {
                                break;
                            }
                            guard.pending.front().cloned()
                        };

                        let Some(target) = next_sub else {
                            continue;
                        };

                        // @pitfall(PIT-012): no timeout, or a slow GPU can make `wgpu` panic here.
                        // Shutting down then waits for this submission, as dropping the queue does.
                        match device.poll(wgpu::PollType::Wait {
                            submission_index: Some(target),
                            timeout: None,
                        }) {
                            Ok(
                                wgpu::PollStatus::QueueEmpty
                                | wgpu::PollStatus::WaitSucceeded
                                | wgpu::PollStatus::Poll,
                            ) => {
                                // Only pop the submission we waited on so any newer submission
                                // registered concurrently while `device.poll` ran is never dropped.
                                let mut guard =
                                    thread_state.0.lock().unwrap_or_else(|e| e.into_inner());
                                guard.pending.pop_front();
                            }
                            Err(wgpu::PollError::Timeout) => {
                                // Not expected without a timeout; the loop waits again.
                            }
                            Err(wgpu::PollError::WrongSubmissionIndex(_, _)) => {
                                // Already completed earlier; pump once to fire any late callbacks.
                                let _ = device.poll(wgpu::PollType::Poll);
                                let mut guard =
                                    thread_state.0.lock().unwrap_or_else(|e| e.into_inner());
                                guard.pending.pop_front();
                            }
                        }

                        staging_pool.reclaim_cancelled();
                    }
                })
                .expect("Failed to spawn gpu_common_poller thread");

            BackgroundHandle {
                state,
                thread: Mutex::new(Some(handle)),
            }
        })
    }
}
