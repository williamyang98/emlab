//! When each scope began and ended, per thread, while recording is on.
//!
//! `gpu_common::profiler` turns this on and collects it. It is here so that every [`Scope`] is timed, also in crates
//! that know nothing of the profiler.

use std::{
    cell::RefCell,
    collections::{BTreeSet, VecDeque},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
};

use crate::Scope;

/// Scopes a lane keeps before the oldest are dropped, if nothing calls [`collect`].
const LANE_CAPACITY: usize = 1 << 16;

/// One finished scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeRecord {
    /// The thread it ran on: see [`LaneInfo`].
    pub lane: u32,
    pub name: &'static str,
    /// Number of timed scopes open on the same thread when this one began.
    pub depth: u16,
    pub start_ns: u64,
    pub end_ns: u64,
}

/// A thread or Web Worker that has recorded scopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneInfo {
    pub lane: u32,
    pub name: Arc<str>,
}

/// Everything recorded since the previous [`collect`].
#[derive(Clone, Debug, Default)]
pub struct Collected {
    /// Every thread that has recorded scopes and is still running, or had scopes to report.
    pub lanes: Vec<LaneInfo>,
    pub scopes: Vec<ScopeRecord>,
    /// Scopes dropped because a lane was full.
    pub dropped: u64,
}

struct Lane {
    id: u32,
    name: Arc<str>,
    records: Mutex<VecDeque<ScopeRecord>>,
    dropped: AtomicU64,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static LANES: Mutex<Vec<Arc<Lane>>> = Mutex::new(Vec::new());
/// Those of [`record_elsewhere`], which no thread here holds on to.
static LANES_ELSEWHERE: Mutex<Vec<Arc<Lane>>> = Mutex::new(Vec::new());

thread_local! {
    static LANE: RefCell<Option<Arc<Lane>>> = const { RefCell::new(None) };
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Turns recording on or off for the whole process.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Nanoseconds on a monotonic CPU clock shared by every thread in the process.
///
/// Native: time since the first call, from `std::time::Instant`. `wasm32`: `performance.now()`,
/// i.e. time since the page or worker started. Only differences between values mean anything.
#[cfg(not(target_arch = "wasm32"))]
pub fn now_ns() -> u64 {
    use std::{sync::OnceLock, time::Instant};

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Nanoseconds on a monotonic CPU clock shared by every thread in the process.
///
/// Native: time since the first call, from `std::time::Instant`. `wasm32`: `performance.now()`,
/// i.e. time since the page or worker started. Only differences between values mean anything.
#[cfg(target_arch = "wasm32")]
pub fn now_ns() -> u64 {
    (performance_now_ms() * 1.0e6) as u64
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    // `performance` exists in both window and worker scopes.
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn performance_now_ms() -> f64;
}

impl Lane {
    /// Without a name, it gets its number.
    fn new(name: Option<&str>) -> Arc<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let lane = Arc::new(Self {
            id,
            name: name.map_or_else(|| format!("thread {id}").into(), Arc::from),
            records: Mutex::new(VecDeque::new()),
            dropped: AtomicU64::new(0),
        });
        lock(&LANES).push(Arc::clone(&lane));
        lane
    }

    fn of_this_thread<T>(f: impl FnOnce(&Self) -> T) -> Option<T> {
        // `try_with`: a scope can end while the thread's locals are being torn down.
        let lane = LANE.try_with(|slot| {
            Arc::clone(slot.borrow_mut().get_or_insert_with(|| Self::new(std::thread::current().name())))
        });
        lane.ok().map(|lane| f(&lane))
    }

    fn record(&self, scopes: impl Iterator<Item = ScopeRecord>) {
        let mut records = lock(&self.records);
        for record in scopes {
            if records.len() >= LANE_CAPACITY {
                records.pop_front();
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            // The buffer is the profiler's memory, not that of the scope that fills it.
            let _own = (records.len() == records.capacity()).then(|| Scope::enter_untimed("profiler buffer"));
            records.push_back(record);
        }
    }
}

/// The lane of this thread, to say where something else happened. `None` while the thread ends.
pub fn current_lane() -> Option<u32> {
    Lane::of_this_thread(|lane| lane.id)
}

pub(crate) fn record(name: &'static str, depth: u16, start_ns: u64) {
    let end_ns = now_ns();
    Lane::of_this_thread(|lane| {
        lane.record(std::iter::once(ScopeRecord { lane: lane.id, name, depth, start_ns, end_ns }));
    });
}

/// Records scopes of a Web Worker, on a lane of the name `lane`. Their times are on the clock of [`now_ns`] here, and
/// their [`ScopeRecord::lane`] doesn't matter. Records them even if recording was turned off meanwhile.
pub fn record_elsewhere(lane: &str, scopes: impl IntoIterator<Item = ScopeRecord>) {
    let mut lanes = lock(&LANES_ELSEWHERE);
    let known = lanes.iter().find(|l| &*l.name == lane).cloned();
    let lane = known.unwrap_or_else(|| {
        let lane = Lane::new(Some(lane));
        lanes.push(Arc::clone(&lane));
        lane
    });
    drop(lanes);
    lane.record(scopes.into_iter().map(|scope| ScopeRecord { lane: lane.id, ..scope }));
}

/// `name` for a [`ScopeRecord`] that comes from elsewhere. Each different name is kept forever, so there must not be
/// many.
pub fn static_name(name: &str) -> &'static str {
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut names = lock(&NAMES);
    if let Some(known) = names.get(name) {
        return known;
    }
    let name: &'static str = String::leak(name.to_owned());
    names.insert(name);
    name
}

/// Takes what every thread has recorded, and forgets threads that have exited.
pub fn collect() -> Collected {
    let mut all = Collected::default();
    let mut lanes = lock(&LANES);
    for lane in lanes.iter() {
        all.scopes.extend(lock(&lane.records).drain(..));
        all.dropped += lane.dropped.swap(0, Ordering::Relaxed);
        all.lanes.push(LaneInfo { lane: lane.id, name: Arc::clone(&lane.name) });
    }
    // Only the registry holds a lane once its thread has exited, and it was just drained.
    lanes.retain(|lane| Arc::strong_count(lane) > 1);
    all
}
