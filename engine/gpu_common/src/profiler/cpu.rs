//! CPU scopes, recorded per thread.

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
};

use super::{ProfileBatch, clock::now_ns, is_enabled};

/// Scopes a thread keeps before the oldest are dropped, if nothing calls [`super::collect`].
const LANE_CAPACITY: usize = 1 << 16;

/// One finished CPU scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuScopeRecord {
    /// The thread it ran on: see [`CpuLaneInfo`].
    pub lane: u32,
    pub name: &'static str,
    /// Number of scopes open on the same thread when this one began.
    pub depth: u16,
    pub start_ns: u64,
    pub end_ns: u64,
}

/// A thread that has recorded CPU scopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuLaneInfo {
    pub lane: u32,
    pub name: Arc<str>,
}

struct Lane {
    id: u32,
    name: Arc<str>,
    records: Mutex<VecDeque<CpuScopeRecord>>,
    dropped: AtomicU64,
}

static LANES: Mutex<Vec<Arc<Lane>>> = Mutex::new(Vec::new());
static NEXT_LANE: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static LANE: RefCell<Option<Arc<Lane>>> = const { RefCell::new(None) };
    static DEPTH: Cell<u16> = const { Cell::new(0) };
}

fn register_lane() -> Arc<Lane> {
    let id = NEXT_LANE.fetch_add(1, Ordering::Relaxed);
    let thread = std::thread::current();
    let name: Arc<str> = match thread.name() {
        Some(name) => Arc::from(name),
        None => Arc::from(format!("thread {id}")),
    };
    let lane = Arc::new(Lane {
        id,
        name,
        records: Mutex::new(VecDeque::new()),
        dropped: AtomicU64::new(0),
    });
    LANES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::clone(&lane));
    lane
}

/// Guard that records a CPU scope from its creation until it is dropped. Create it with
/// [`crate::profile_scope!`]. Costs one atomic load while profiling is off.
#[must_use = "the scope ends when this guard is dropped"]
pub struct CpuScope {
    name: &'static str,
    start_ns: u64,
    depth: u16,
    active: bool,
}

impl CpuScope {
    #[inline]
    pub fn new(name: &'static str) -> Self {
        if !is_enabled() {
            return Self {
                name,
                start_ns: 0,
                depth: 0,
                active: false,
            };
        }
        let depth = DEPTH
            .try_with(|d| {
                let depth = d.get();
                d.set(depth.saturating_add(1));
                depth
            })
            .unwrap_or(0);
        Self {
            name,
            start_ns: now_ns(),
            depth,
            active: true,
        }
    }
}

impl Drop for CpuScope {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let end_ns = now_ns();
        let _ = DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
        // `try_with`: a scope can end while the thread's locals are being torn down.
        let _ = LANE.try_with(|slot| {
            let mut slot = slot.borrow_mut();
            let lane = slot.get_or_insert_with(register_lane);
            let mut records = lane.records.lock().unwrap_or_else(|e| e.into_inner());
            if records.len() >= LANE_CAPACITY {
                records.pop_front();
                lane.dropped.fetch_add(1, Ordering::Relaxed);
            }
            records.push_back(CpuScopeRecord {
                lane: lane.id,
                name: self.name,
                depth: self.depth,
                start_ns: self.start_ns,
                end_ns,
            });
        });
    }
}

/// Moves every recorded CPU scope into `batch`, and forgets threads that have exited.
pub(super) fn drain_into(batch: &mut ProfileBatch) {
    let mut lanes = LANES.lock().unwrap_or_else(|e| e.into_inner());
    for lane in lanes.iter() {
        let mut records = lane.records.lock().unwrap_or_else(|e| e.into_inner());
        batch.cpu_scopes.extend(records.drain(..));
        batch.dropped.cpu_scopes += lane.dropped.swap(0, Ordering::Relaxed);
        batch.cpu_lanes.push(CpuLaneInfo {
            lane: lane.id,
            name: Arc::clone(&lane.name),
        });
    }
    // Only the registry holds a lane once its thread has exited, and it was just drained.
    lanes.retain(|lane| Arc::strong_count(lane) > 1);
}
