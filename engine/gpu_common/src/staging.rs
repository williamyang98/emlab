use crate::memory::TrackedDevice as _;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// Default upper bound (in bytes) of idle `MAP_READ` staging buffers retained by [`StagingPool`].
pub const DEFAULT_STAGING_POOL_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
/// Default upper bound (in bytes) of idle upload slabs retained by [`UploadArenaPool`].
pub const DEFAULT_UPLOAD_POOL_BUDGET_BYTES: u64 = 32 * 1024 * 1024;
/// Default slab size for inline stream-ordered uploads (`GpuStream::stage_write`).
pub const DEFAULT_UPLOAD_SLAB_BYTES: u64 = 256 * 1024;

const MIN_BUCKET_BYTES: u64 = 256;
const POW2_CUTOFF_BYTES: u64 = 4 * 1024 * 1024;
const LARGE_GRANULARITY_BYTES: u64 = 1024 * 1024;

/// Rounds `requested` up to a reusable size class (aligned to `wgpu::COPY_BUFFER_ALIGNMENT`).
///
/// - `<= 4 MiB`: power-of-2 buckets (minimum 256 B) for high reuse across probes, slices, and tiles.
/// - `> 4 MiB`: 1 MiB multiples to avoid 2× memory bloat on full 3D field readbacks.
pub(crate) fn staging_size_class(requested: u64) -> u64 {
    let clamped = requested.max(MIN_BUCKET_BYTES);
    if clamped <= POW2_CUTOFF_BYTES {
        clamped.next_power_of_two()
    } else {
        clamped.div_ceil(LARGE_GRANULARITY_BYTES) * LARGE_GRANULARITY_BYTES
    }
}

/// Rounds `n` up to a multiple of `wgpu::COPY_BUFFER_ALIGNMENT` (4 bytes).
pub(crate) const fn align_copy_size(n: u64) -> u64 {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    n.div_ceil(align) * align
}

/// Diagnostic snapshot of a [`StagingPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagingPoolStats {
    pub cached_buffers: usize,
    pub cached_bytes: u64,
    pub total_allocations: u64,
    pub pool_hits: u64,
    pub pending_reclaim: usize,
}

struct StagingPoolInner {
    buckets: BTreeMap<u64, Vec<wgpu::Buffer>>,
    cached_bytes: u64,
    max_cached_bytes: u64,
    total_allocations: u64,
    pool_hits: u64,
}

/// Size-bucketed pool of `COPY_DST | MAP_READ` staging buffers shared across an entire
/// [`crate::context::GpuContext`].
///
/// Also maintains a lock-only `reclaim_mapped` queue so cancelled in-flight readbacks can defer
/// `buffer.unmap()` until *outside* any `wgpu` `map_async` callback (preventing `wgpu-core`
/// callback re-entrancy deadlocks).
pub struct StagingPool {
    device: wgpu::Device,
    inner: Mutex<StagingPoolInner>,
    /// Buffers that finished `map_async` after their `GpuReadback` was dropped early.
    /// Drained and unmapped outside callbacks via [`Self::reclaim_cancelled`].
    reclaim_mapped: Mutex<Vec<wgpu::Buffer>>,
}

impl StagingPool {
    pub fn new(device: wgpu::Device, max_cached_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            device,
            inner: Mutex::new(StagingPoolInner {
                buckets: BTreeMap::new(),
                cached_bytes: 0,
                max_cached_bytes,
                total_allocations: 0,
                pool_hits: 0,
            }),
            reclaim_mapped: Mutex::new(Vec::new()),
        })
    }

    /// Acquires an unmapped `COPY_DST | MAP_READ` buffer with capacity `>= min_bytes`.
    pub(crate) fn acquire(self: &Arc<Self>, min_bytes: u64) -> StagingLease {
        // Reclaim any previously cancelled mapped buffers safely outside callbacks.
        self.reclaim_cancelled();

        let bucket_size = staging_size_class(min_bytes);
        let maybe_cached = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let buf = inner
                .buckets
                .get_mut(&bucket_size)
                .and_then(Vec::pop);
            if let Some(b) = buf {
                inner.cached_bytes = inner.cached_bytes.saturating_sub(b.size());
                inner.pool_hits += 1;
                Some(b)
            } else {
                inner.total_allocations += 1;
                None
            }
        };

        let buffer = maybe_cached.unwrap_or_else(|| {
            self.device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu_common:staging_readback"),
                size: bucket_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });

        StagingLease {
            buffer: Some(buffer),
            pool: Arc::clone(self),
        }
    }

    /// Updates the maximum idle cache budget (in bytes) retained by this pool.
    ///
    /// Useful when pipelining large readbacks (e.g. 4K frames) so staging buffers reuse cleanly
    /// instead of being dropped and reallocated each frame.
    pub fn set_max_cached_bytes(&self, max_cached_bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.max_cached_bytes = max_cached_bytes;
        while inner.cached_bytes > inner.max_cached_bytes {
            let (evicted, remove_key) = {
                let Some((&size, bufs)) = inner.buckets.iter_mut().next_back() else {
                    break;
                };
                let evicted = bufs.pop().map(|b| b.size()).unwrap_or(0);
                (evicted, bufs.is_empty().then_some(size))
            };
            inner.cached_bytes = inner.cached_bytes.saturating_sub(evicted);
            if let Some(size) = remove_key {
                inner.buckets.remove(&size);
            }
        }
    }

    /// Returns an already-unmapped staging buffer to the pool (or drops it if over budget).
    pub(crate) fn return_unmapped(&self, buffer: wgpu::Buffer) {
        let size = buffer.size();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.cached_bytes + size <= inner.max_cached_bytes {
            inner.cached_bytes += size;
            inner.buckets.entry(size).or_default().push(buffer);
        }
    }

    /// Queues a mapped buffer for deferred `unmap()` + pool return.
    ///
    /// Safe to call *inside* a `wgpu` `map_async` callback because it makes zero `wgpu` calls.
    pub(crate) fn defer_reclaim_mapped(&self, buffer: wgpu::Buffer) {
        let mut q = self.reclaim_mapped.lock().unwrap_or_else(|e| e.into_inner());
        q.push(buffer);
    }

    /// Unmaps all cancelled mapped buffers outside any `wgpu` callback and returns them to the pool.
    pub fn reclaim_cancelled(&self) {
        let to_reclaim = {
            let mut q = self.reclaim_mapped.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                return;
            }
            std::mem::take(&mut *q)
        };
        for buffer in to_reclaim {
            buffer.unmap();
            self.return_unmapped(buffer);
        }
    }

    /// Drops all currently cached idle buffers (reclaiming any cancelled buffers first).
    pub fn clear(&self) {
        self.reclaim_cancelled();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.buckets.clear();
        inner.cached_bytes = 0;
    }

    pub fn stats(&self) -> StagingPoolStats {
        let pending_reclaim = self
            .reclaim_mapped
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cached_buffers = inner.buckets.values().map(Vec::len).sum();
        StagingPoolStats {
            cached_buffers,
            cached_bytes: inner.cached_bytes,
            total_allocations: inner.total_allocations,
            pool_hits: inner.pool_hits,
            pending_reclaim,
        }
    }
}

/// RAII handle to a pooled `COPY_DST | MAP_READ` staging buffer.
///
/// Must be explicitly returned via [`Self::unmap_and_return`], [`Self::return_unmapped`], or
/// [`Self::defer_reclaim_mapped`]; if dropped without returning (e.g. a readback cancelled before
/// `submit()` whose encoder still holds a GPU copy into it), the `wgpu::Buffer` is simply dropped
/// without re-entering the free pool.
pub(crate) struct StagingLease {
    buffer: Option<wgpu::Buffer>,
    pool: Arc<StagingPool>,
}

impl StagingLease {
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        self.buffer
            .as_ref()
            .expect("StagingLease buffer must be present before release")
    }

    pub(crate) fn unmap_and_return(mut self) {
        if let Some(buf) = self.buffer.take() {
            buf.unmap();
            self.pool.return_unmapped(buf);
        }
    }

    pub(crate) fn return_unmapped(mut self) {
        if let Some(buf) = self.buffer.take() {
            self.pool.return_unmapped(buf);
        }
    }

    pub(crate) fn defer_reclaim_mapped(mut self) {
        if let Some(buf) = self.buffer.take() {
            self.pool.defer_reclaim_mapped(buf);
        }
    }
}

/// Diagnostic snapshot of an [`UploadArenaPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadPoolStats {
    pub cached_slabs: usize,
    pub cached_bytes: u64,
    pub total_allocations: u64,
    pub pool_hits: u64,
}

/// Reusable `COPY_SRC | COPY_DST` GPU slab paired with a reusable CPU shadow byte buffer for
/// stream-ordered inline uploads (`GpuStream::stage_write`).
pub(crate) struct UploadSlab {
    pub(crate) gpu: wgpu::Buffer,
    pub(crate) cpu: Vec<u8>,
}

impl UploadSlab {
    pub(crate) fn capacity(&self) -> u64 {
        self.gpu.size()
    }

    pub(crate) fn remaining(&self) -> u64 {
        self.capacity().saturating_sub(self.cpu.len() as u64)
    }

    /// Appends `bytes` (padded to 4-byte `COPY_BUFFER_ALIGNMENT`) and returns its byte offset.
    pub(crate) fn append_aligned(&mut self, bytes: &[u8]) -> u64 {
        let offset = self.cpu.len() as u64;
        debug_assert!(offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT));
        self.cpu.extend_from_slice(bytes);
        let padded = align_copy_size(self.cpu.len() as u64) as usize;
        if padded > self.cpu.len() {
            self.cpu.resize(padded, 0);
        }
        offset
    }
}

struct UploadPoolInner {
    buckets: BTreeMap<u64, Vec<UploadSlab>>,
    cached_bytes: u64,
    max_cached_bytes: u64,
    total_allocations: u64,
    pool_hits: u64,
}

/// Pool of reusable upload slabs backing stream-ordered inline writes on [`crate::stream::GpuStream`].
///
/// Because WebGPU orders `queue.write_buffer` strictly before subsequent `queue.submit` commands,
/// an upload slab can be recycled immediately after `GpuStream::submit` returns.
pub struct UploadArenaPool {
    device: wgpu::Device,
    inner: Mutex<UploadPoolInner>,
}

impl UploadArenaPool {
    pub fn new(device: wgpu::Device, max_cached_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            device,
            inner: Mutex::new(UploadPoolInner {
                buckets: BTreeMap::new(),
                cached_bytes: 0,
                max_cached_bytes,
                total_allocations: 0,
                pool_hits: 0,
            }),
        })
    }

    pub(crate) fn acquire(&self, min_bytes: u64) -> UploadSlab {
        let size = staging_size_class(min_bytes.max(DEFAULT_UPLOAD_SLAB_BYTES));
        let maybe_cached = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let slab = inner.buckets.get_mut(&size).and_then(Vec::pop);
            if let Some(mut s) = slab {
                inner.cached_bytes = inner.cached_bytes.saturating_sub(s.capacity());
                inner.pool_hits += 1;
                s.cpu.clear();
                Some(s)
            } else {
                inner.total_allocations += 1;
                None
            }
        };

        maybe_cached.unwrap_or_else(|| {
            let gpu = self.device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu_common:upload_slab"),
                size,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            UploadSlab {
                gpu,
                cpu: Vec::with_capacity((size as usize).min(DEFAULT_UPLOAD_SLAB_BYTES as usize)),
            }
        })
    }

    pub(crate) fn recycle(&self, mut slab: UploadSlab) {
        let size = slab.capacity();
        slab.cpu.clear();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.cached_bytes + size <= inner.max_cached_bytes {
            inner.cached_bytes += size;
            inner.buckets.entry(size).or_default().push(slab);
        }
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.buckets.clear();
        inner.cached_bytes = 0;
    }

    pub fn stats(&self) -> UploadPoolStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cached_slabs = inner.buckets.values().map(Vec::len).sum();
        UploadPoolStats {
            cached_slabs,
            cached_bytes: inner.cached_bytes,
            total_allocations: inner.total_allocations,
            pool_hits: inner.pool_hits,
        }
    }
}
