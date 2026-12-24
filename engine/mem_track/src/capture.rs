//! Which source lines hold CPU memory, from call stacks captured as it is allocated.
//!
//! Walking a stack takes microseconds, so this is off until [`set_capturing`], and then takes only
//! every block of at least [`SAMPLE_BYTES`] and a random choice of smaller ones: one of `n` bytes is
//! taken with a chance of `n / SAMPLE_BYTES`, and then counts as `SAMPLE_BYTES`. So what a line
//! holds in large blocks is exact, and what it holds in small ones is right on average.
//!
//! Blocks allocated while this is off are never counted, and those captured count until they are
//! freed, even once it is off again. Growing a block counts as allocating it anew.
//!
//! Names and lines come from the debug info: build with the `profiling` profile instead of
//! `release`, which has only names, at best.

use scope::ScopeId;

/// Blocks of at least this size are all captured.
pub const SAMPLE_BYTES: usize = 64 << 10;

/// Whether call stacks can be captured here. Not in the browser.
pub const CAN_CAPTURE: bool = cfg!(not(target_family = "wasm"));

/// What one call stack in one scope still holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackUsage {
    pub scope: ScopeId,
    /// Estimated, unless all its blocks are large: see the [module docs](self).
    pub live_bytes: u64,
    /// Estimated likewise.
    pub live_allocations: u64,
    /// Return addresses, innermost first, for [`resolve`].
    pub stack: Vec<usize>,
}

/// One function of a resolved call stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub function: String,
    /// The file as the compiler saw it, and the line. `None` without debug info.
    pub location: Option<(String, u32)>,
}

impl Frame {
    /// Whether this is code of the program rather than of the standard library, a dependency from
    /// a registry, or this crate. Without a location it goes by the name, and takes dependencies
    /// for the program's own.
    pub fn is_program(&self) -> bool {
        // `#[global_allocator]` makes functions such as `__rust_alloc` at its own line.
        if self.function.contains("__rust_") {
            return false;
        }
        let Some((file, _)) = &self.location else {
            let name = self.function.trim_start_matches('<');
            let libraries = [
                "alloc::",
                "core::",
                "std::",
                "backtrace::",
                "mem_track::",
                "hashbrown::",
            ];
            return !name.is_empty() && !libraries.iter().any(|path| name.starts_with(path));
        };
        let file = file.replace('\\', "/");
        !["/rustc/", "/.rustup/", "/registry/src/", "/git/checkouts/"]
            .iter()
            .any(|dir| file.contains(dir))
            && !file.starts_with("library/")
            && !file.ends_with("mem_track/src/lib.rs")
            && !file.ends_with("mem_track/src/capture.rs")
    }
}

#[cfg(not(target_family = "wasm"))]
pub use native::{captured, is_capturing, lost_stacks, resolve, set_capturing};
#[cfg(not(target_family = "wasm"))]
pub(crate) use native::{release, site_for};

#[cfg(target_family = "wasm")]
mod none {
    use std::sync::Arc;

    use super::{Frame, StackUsage};

    /// Does nothing here.
    pub fn set_capturing(_on: bool) {}

    pub fn is_capturing() -> bool {
        false
    }

    /// Always empty here.
    pub fn captured() -> Vec<StackUsage> {
        Vec::new()
    }

    pub fn lost_stacks() -> u64 {
        0
    }

    /// Always empty here.
    pub fn resolve(_address: usize) -> Arc<[Frame]> {
        Arc::new([])
    }

    #[inline(always)]
    pub(crate) fn site_for(_scope: usize, _size: usize) -> u32 {
        0
    }

    #[inline(always)]
    pub(crate) fn release(_site: u32, _size: usize) {}
}
#[cfg(target_family = "wasm")]
pub use none::{captured, is_capturing, lost_stacks, resolve, set_capturing};
#[cfg(target_family = "wasm")]
pub(crate) use none::{release, site_for};

#[cfg(not(target_family = "wasm"))]
mod native {
    use std::{
        cell::Cell,
        collections::HashMap,
        sync::{
            Arc, Mutex,
            atomic::{
                AtomicBool, AtomicI64, AtomicU64, AtomicUsize,
                Ordering::{Acquire, Relaxed, Release},
            },
        },
    };

    use scope::ScopeId;

    use super::{Frame, SAMPLE_BYTES, StackUsage};

    /// Innermost frames kept of a stack. Unoptimised code has around 15 of the standard library's
    /// before the first of the program's.
    const FRAMES: usize = 40;
    /// Distinct stacks kept; the blocks of later ones are not counted.
    const SITES: usize = 8192;

    /// A distinct stack in a distinct scope. Slots fill up and are never reused.
    struct Site {
        /// Hash of the stack and scope, or 0 while the slot is free.
        hash: AtomicU64,
        /// Set once `scope`, `frames` and `depth` are written.
        ready: AtomicBool,
        scope: AtomicUsize,
        depth: AtomicUsize,
        frames: [AtomicUsize; FRAMES],
        live_bytes: AtomicI64,
        live_allocations: AtomicI64,
    }

    static TABLE: [Site; SITES] = [const {
        Site {
            hash: AtomicU64::new(0),
            ready: AtomicBool::new(false),
            scope: AtomicUsize::new(0),
            depth: AtomicUsize::new(0),
            frames: [const { AtomicUsize::new(0) }; FRAMES],
            live_bytes: AtomicI64::new(0),
            live_allocations: AtomicI64::new(0),
        }
    }; SITES];
    static CAPTURING: AtomicBool = AtomicBool::new(false);
    static LOST: AtomicU64 = AtomicU64::new(0);

    /// Turns the capture of call stacks on or off for the whole program.
    pub fn set_capturing(on: bool) {
        CAPTURING.store(on, Relaxed);
    }

    #[inline(always)]
    pub fn is_capturing() -> bool {
        CAPTURING.load(Relaxed)
    }

    /// Blocks not counted because there were too many distinct stacks.
    pub fn lost_stacks() -> u64 {
        LOST.load(Relaxed)
    }

    /// The bytes and allocations that a captured block of `size` stands for.
    fn weight(size: usize) -> (i64, i64) {
        if size >= SAMPLE_BYTES {
            (size as i64, 1)
        } else {
            (SAMPLE_BYTES as i64, (SAMPLE_BYTES / size.max(1)) as i64)
        }
    }

    /// Whether to capture a block of `size`.
    fn chosen(size: usize) -> bool {
        thread_local! {
            static RANDOM: Cell<u64> = const { Cell::new(0) };
        }
        size >= SAMPLE_BYTES
            || RANDOM
                .try_with(|random| {
                    // Xorshift, seeded with an address that differs between threads.
                    let mut x = random.get();
                    if x == 0 {
                        x = (std::ptr::from_ref(random) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            | 1;
                    }
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    random.set(x);
                    ((x >> 32) as usize) % SAMPLE_BYTES < size
                })
                .unwrap_or(false)
    }

    /// Counts a new block of `size`, and returns its site for [`release`]: 0 if it was not captured.
    /// Must not allocate: the allocator calls it.
    #[inline(always)]
    pub(crate) fn site_for(scope: usize, size: usize) -> u32 {
        if is_capturing() {
            capture(scope, size)
        } else {
            0
        }
    }

    #[cold]
    #[inline(never)]
    fn capture(scope: usize, size: usize) -> u32 {
        thread_local! {
            static BUSY: Cell<bool> = const { Cell::new(false) };
        }
        if !chosen(size) || BUSY.try_with(|busy| busy.replace(true)).unwrap_or(true) {
            return 0;
        }
        let mut stack = [0usize; FRAMES];
        let mut depth = 0;
        // SAFETY: not synchronising matters only to the walkers that use `dbghelp`, those of 32-bit
        // Windows, for which this program is not built.
        unsafe {
            backtrace::trace_unsynchronized(|frame| {
                stack[depth] = frame.ip() as usize;
                depth += 1;
                depth < FRAMES
            });
        }
        let site = find_or_add(scope, &stack[..depth]);
        let _ = BUSY.try_with(|busy| busy.set(false));
        let Some(index) = site else {
            LOST.fetch_add(1, Relaxed);
            return 0;
        };
        let (bytes, allocations) = weight(size);
        TABLE[index].live_bytes.fetch_add(bytes, Relaxed);
        TABLE[index]
            .live_allocations
            .fetch_add(allocations, Relaxed);
        index as u32 + 1
    }

    /// The index of the slot for `stack`, or `None` if the table is full.
    fn find_or_add(scope: usize, stack: &[usize]) -> Option<usize> {
        // FNV-1a over whole words, then mixed. Two stacks with one 64-bit hash would be taken for one.
        let hash = stack
            .iter()
            .fold(0xcbf2_9ce4_8422_2325 ^ scope as u64, |h, &ip| {
                (h ^ ip as u64)
                    .wrapping_mul(0x0100_0000_01b3)
                    .rotate_left(23)
            });
        let hash = (hash ^ (hash >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for step in 0..SITES {
            let index = ((hash >> 40) as usize + step) % SITES;
            let site = &TABLE[index];
            let found = site.hash.load(Relaxed);
            if found == hash {
                return Some(index);
            }
            if found != 0 {
                continue;
            }
            match site.hash.compare_exchange(0, hash, Relaxed, Relaxed) {
                Ok(_) => {
                    for (slot, &ip) in site.frames.iter().zip(stack) {
                        slot.store(ip, Relaxed);
                    }
                    site.scope.store(scope, Relaxed);
                    site.depth.store(stack.len(), Relaxed);
                    site.ready.store(true, Release);
                    return Some(index);
                }
                Err(other) if other == hash => return Some(index),
                Err(_) => {}
            }
        }
        None
    }

    /// Counts the end of a block of `size` that [`site_for`] gave `site`.
    #[inline(always)]
    pub(crate) fn release(site: u32, size: usize) {
        if site != 0 {
            release_captured(site, size);
        }
    }

    #[cold]
    #[inline(never)]
    fn release_captured(site: u32, size: usize) {
        let (bytes, allocations) = weight(size);
        let site = &TABLE[site as usize - 1];
        site.live_bytes.fetch_sub(bytes, Relaxed);
        site.live_allocations.fetch_sub(allocations, Relaxed);
    }

    /// Every call stack that still holds captured memory, in no particular order.
    pub fn captured() -> Vec<StackUsage> {
        let _scope = scope::Scope::enter_untimed("mem_track::captured");
        TABLE
            .iter()
            .filter(|site| site.ready.load(Acquire))
            .filter_map(|site| {
                let live_bytes = u64::try_from(site.live_bytes.load(Relaxed)).ok()?;
                let depth = site.depth.load(Relaxed);
                (live_bytes > 0).then(|| StackUsage {
                    scope: ScopeId::from_index(site.scope.load(Relaxed)).unwrap_or(ScopeId::ROOT),
                    live_bytes,
                    live_allocations: site.live_allocations.load(Relaxed).max(0) as u64,
                    stack: site.frames[..depth]
                        .iter()
                        .map(|ip| ip.load(Relaxed))
                        .collect(),
                })
            })
            .collect()
    }

    /// The functions at a return address of a [`StackUsage`]: several if some were inlined,
    /// innermost first, and none if there is no debug info. Each address is looked up once; the
    /// first lookup loads the debug info, which can take a second.
    pub fn resolve(address: usize) -> Arc<[Frame]> {
        static KNOWN: Mutex<Option<HashMap<usize, Arc<[Frame]>>>> = Mutex::new(None);
        let _scope = scope::Scope::enter_untimed("mem_track::resolve");
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        let known = known.get_or_insert_default();
        let frames = known.entry(address).or_insert_with(|| {
            let mut frames = Vec::new();
            backtrace::resolve(address as *mut _, |symbol| {
                let file = symbol.filename().map(|f| f.to_string_lossy().into_owned());
                frames.push(Frame {
                    // `{:#}` leaves out the hash.
                    function: symbol.name().map_or_else(String::new, |n| format!("{n:#}")),
                    location: file.zip(symbol.lineno()),
                });
            });
            frames.into()
        });
        Arc::clone(frames)
    }
}
