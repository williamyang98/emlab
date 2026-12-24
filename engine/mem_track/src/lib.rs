//! Counts CPU memory by the [`scope`] that allocated it.
//!
//! A program opts in by making [`TrackingAllocator`] its global allocator, in `main.rs` or the
//! crate of a `cdylib`, as there can be only one:
//!
//! ```
//! #[global_allocator]
//! static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();
//! # fn main() {
//! let held = {
//!     scope::scope!("load");
//!     vec![0u8; 1 << 20]
//! };
//! let usage = mem_track::snapshot();
//! let load = usage.iter().find(|u| scope::path(u.scope) == "load").unwrap();
//! assert!(load.live_bytes >= held.len() as u64);
//! # }
//! ```
//!
//! Each allocation carries a small header naming its scope, so freeing it credits that scope
//! whenever and on whichever thread it happens. A reallocation stays with the scope that first
//! allocated. Sizes are what the program asked for, without the header or the system allocator's
//! own overhead. Only Rust allocations are seen: not those of GPU drivers, Python or NumPy.
//!
//! On native, [`capture`] can also tell which source lines hold the memory.

pub mod capture;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ptr::NonNull,
    sync::atomic::{
        AtomicI64, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    },
};

use scope::{MAX_SCOPES, ScopeId};

/// Sets of counters that threads are spread over, so that they rarely write to the same one.
/// `wasm32` has one thread, and would pay for the rest in linear memory.
const SHARDS: usize = if cfg!(target_family = "wasm") { 1 } else { 16 };

/// Bytes a shard's scope may gain or lose before the shared totals, and so the peaks, hear of it.
const FLUSH_BYTES: i64 = if SHARDS == 1 { 1 } else { 64 << 10 };

/// One scope's counters in one shard. A block may be freed in another shard than it was allocated
/// in, so only sums over all shards mean anything.
struct Counter {
    allocated_bytes: AtomicU64,
    freed_bytes: AtomicU64,
    allocations: AtomicU64,
    frees: AtomicU64,
    /// Change in live bytes not yet in [`SCOPE_LEVELS`] and [`TOTAL_LEVEL`].
    unflushed: AtomicI64,
}

impl Counter {
    const fn new() -> Self {
        Self {
            allocated_bytes: AtomicU64::new(0),
            freed_bytes: AtomicU64::new(0),
            allocations: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            unflushed: AtomicI64::new(0),
        }
    }
}

/// Live bytes as last flushed, and the most they have been.
struct Level {
    live: AtomicI64,
    peak: AtomicI64,
}

impl Level {
    const fn new() -> Self {
        Self {
            live: AtomicI64::new(0),
            peak: AtomicI64::new(0),
        }
    }

    fn add(&self, change: i64) {
        let live = self.live.fetch_add(change, Relaxed) + change;
        if live > self.peak.load(Relaxed) {
            self.peak.fetch_max(live, Relaxed);
        }
    }

    fn reset_peak(&self) {
        self.peak.store(self.live.load(Relaxed), Relaxed);
    }
}

static COUNTERS: [[Counter; MAX_SCOPES]; SHARDS] =
    [const { [const { Counter::new() }; MAX_SCOPES] }; SHARDS];
static SCOPE_LEVELS: [Level; MAX_SCOPES] = [const { Level::new() }; MAX_SCOPES];
static TOTAL_LEVEL: Level = Level::new();

/// This thread's counters. Must not allocate: the allocator calls it.
#[inline]
fn shard() -> &'static [Counter; MAX_SCOPES] {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: Cell<usize> = const { Cell::new(usize::MAX) };
    }
    let index = SHARD
        .try_with(|shard| {
            if shard.get() == usize::MAX {
                shard.set(NEXT.fetch_add(1, Relaxed) % COUNTERS.len());
            }
            shard.get()
        })
        .unwrap_or(0);
    &COUNTERS[index]
}

/// Adds `change` live bytes to `scope`.
#[inline]
fn count_bytes(counter: &Counter, scope: usize, change: i64) {
    if change >= 0 {
        counter.allocated_bytes.fetch_add(change as u64, Relaxed);
    } else {
        // `Release`, with the `Acquire` in `snapshot`: whoever sees a free also sees its allocation.
        counter
            .freed_bytes
            .fetch_add(change.unsigned_abs(), Release);
    }
    let unflushed = counter.unflushed.fetch_add(change, Relaxed) + change;
    if unflushed.abs() >= FLUSH_BYTES {
        let change = counter.unflushed.swap(0, Relaxed);
        SCOPE_LEVELS[scope].add(change);
        TOTAL_LEVEL.add(change);
    }
}

/// What precedes every block, right before the address the program gets.
#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    scope: u32,
    /// See [`capture::site_for`].
    site: u32,
}

/// Bytes before the block that hold its [`Header`]: enough to keep the block as aligned as the
/// system allocator would make it.
#[inline]
fn offset(layout: Layout) -> usize {
    layout.align().max(2 * size_of::<usize>())
}

/// `layout` with room for the header, or `None` if that is too large.
#[inline]
fn with_header(layout: Layout) -> Option<Layout> {
    let size = layout.size().checked_add(offset(layout))?;
    Layout::from_size_align(size, layout.align().max(align_of::<Header>())).ok()
}

/// The system allocator, counting. See the [crate docs](crate).
#[derive(Debug, Default)]
pub struct TrackingAllocator(());

impl TrackingAllocator {
    pub const fn new() -> Self {
        Self(())
    }

    /// Counts a new block for the current scope, and returns the address the program gets.
    ///
    /// # Safety
    /// `base` is null, or a block of [`with_header`]`(layout)`.
    #[inline]
    unsafe fn start(base: *mut u8, layout: Layout) -> *mut u8 {
        if base.is_null() {
            return base;
        }
        let scope = scope::current().index();
        let counter = &shard()[scope];
        counter.allocations.fetch_add(1, Relaxed);
        count_bytes(counter, scope, layout.size() as i64);
        // SAFETY: the block starts with `offset` bytes for the header, which are at least its size
        // and leave `block` aligned to `layout.align()` and the header to its own alignment.
        unsafe {
            let block = base.add(offset(layout));
            block.cast::<Header>().sub(1).write(Header {
                scope: scope as u32,
                site: capture::site_for(scope, layout.size()),
            });
            block
        }
    }

    /// # Safety
    /// `block` came from [`Self::start`].
    #[inline]
    unsafe fn header(block: *mut u8) -> Header {
        // SAFETY: `start` wrote a header there.
        unsafe { block.cast::<Header>().sub(1).read() }
    }
}

// SAFETY: blocks come from `System` with room for a header in front, and go back to it with the
// same address and layout. Nothing here allocates or panics: scope indices are below `MAX_SCOPES`.
unsafe impl GlobalAlloc for TrackingAllocator {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(full) = with_header(layout) else {
            return std::ptr::null_mut();
        };
        unsafe { Self::start(System.alloc(full), layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some(full) = with_header(layout) else {
            return std::ptr::null_mut();
        };
        unsafe { Self::start(System.alloc_zeroed(full), layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: `alloc` made the block from this same layout, so `with_header` succeeded then.
        unsafe {
            let Header { scope, site } = Self::header(block);
            capture::release(site, layout.size());
            let scope = scope as usize;
            let counter = &shard()[scope];
            count_bytes(counter, scope, -(layout.size() as i64));
            counter.frees.fetch_add(1, Release);
            let full = with_header(layout).unwrap_unchecked();
            System.dealloc(block.sub(offset(layout)), full);
        }
    }

    #[inline]
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = Layout::from_size_align(new_size, layout.align());
        let Some(new_full) = new.ok().and_then(with_header) else {
            return std::ptr::null_mut();
        };
        // SAFETY: as for `dealloc`. The alignment is the same, so the header keeps its place and
        // moves with the contents.
        unsafe {
            let offset = offset(layout);
            let full = with_header(layout).unwrap_unchecked();
            let base = System.realloc(block.sub(offset), full, new_full.size());
            let Some(base) = NonNull::new(base) else {
                return std::ptr::null_mut();
            };
            let block = base.as_ptr().add(offset);
            let Header { scope, site } = Self::header(block);
            capture::release(site, layout.size());
            let site = capture::site_for(scope as usize, new_size);
            block
                .cast::<Header>()
                .sub(1)
                .write(Header { scope, site });
            let scope = scope as usize;
            count_bytes(
                &shard()[scope],
                scope,
                new_size as i64 - layout.size() as i64,
            );
            block
        }
    }
}

/// What one scope has allocated, not counting the scopes inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeUsage {
    pub scope: ScopeId,
    pub live_bytes: u64,
    pub live_allocations: u64,
    /// The most live bytes since the start or [`reset_peaks`]. Growth that stays under 64 KiB per
    /// group of threads may be missing.
    pub peak_bytes: u64,
    /// Everything ever allocated, including what was freed.
    pub total_bytes: u64,
    pub total_allocations: u64,
}

/// Every scope that has allocated, in the order the scopes were first opened. Empty if
/// [`TrackingAllocator`] is not the global allocator. What this allocates itself counts for a scope
/// of its own, not for the caller's.
pub fn snapshot() -> Vec<ScopeUsage> {
    let _scope = scope::Scope::enter_untimed("mem_track::snapshot");
    (0..scope::count())
        .filter_map(|i| {
            let sum = |count: fn(&Counter) -> &AtomicU64| -> u64 {
                COUNTERS.iter().map(|s| count(&s[i]).load(Acquire)).sum()
            };
            // Frees first, so that one that happens meanwhile can't outnumber the allocations.
            let frees = sum(|c| &c.frees);
            let freed_bytes = sum(|c| &c.freed_bytes);
            let total_allocations = sum(|c| &c.allocations);
            let total_bytes = sum(|c| &c.allocated_bytes);
            let live_bytes = total_bytes.saturating_sub(freed_bytes);
            (total_allocations > 0).then(|| ScopeUsage {
                scope: ScopeId::from_index(i).expect("below the scope count"),
                live_bytes,
                live_allocations: total_allocations.saturating_sub(frees),
                peak_bytes: peak(&SCOPE_LEVELS[i]).max(live_bytes),
                total_bytes,
                total_allocations,
            })
        })
        .collect()
}

fn peak(level: &Level) -> u64 {
    level.peak.load(Relaxed).max(0) as u64
}

/// Bytes live now in the whole program. Cheaper than adding up a [`snapshot`], but off by up to
/// 64 KiB for each scope and group of threads.
pub fn live_bytes() -> u64 {
    TOTAL_LEVEL.live.load(Relaxed).max(0) as u64
}

/// The most bytes live at once in the whole program, since the start or [`reset_peaks`]. May miss
/// up to 64 KiB for each scope and group of threads.
pub fn peak_bytes() -> u64 {
    peak(&TOTAL_LEVEL)
}

/// Restarts every peak from what is live now, for example before a run to measure.
pub fn reset_peaks() {
    TOTAL_LEVEL.reset_peak();
    SCOPE_LEVELS.iter().for_each(Level::reset_peak);
}

/// Size of the WebAssembly memory, which never shrinks: at least what was live at the peak, plus
/// the stack, static data and free space.
#[cfg(target_arch = "wasm32")]
pub fn wasm_heap_bytes() -> u64 {
    const PAGE_BYTES: u64 = 64 << 10;
    core::arch::wasm32::memory_size::<0>() as u64 * PAGE_BYTES
}
