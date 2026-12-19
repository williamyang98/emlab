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
static EXTERNAL_LANES: Mutex<Vec<Arc<Lane>>> = Mutex::new(Vec::new());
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

/// One stretch of time a CPU thread spent waiting for the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitRecord {
    /// The thread that waited: see [`CpuLaneInfo`].
    pub lane: u32,
    /// What it waited in, e.g. `"GpuReadback::wait_blocking"` or `"await GpuReadback"`.
    pub what: &'static str,
    /// `true` for a blocking call; `false` for an awaited future, where the executor may have
    /// run other tasks on the thread meanwhile.
    pub blocking: bool,
    /// The device and [`super::SubmissionRecord::id`] it waited on, when the submission was
    /// made while profiling was on.
    pub device: Option<u32>,
    pub submission: Option<u64>,
    pub start_ns: u64,
    pub end_ns: u64,
}

/// Waits kept before the oldest are dropped, if nothing calls [`super::collect`].
const WAIT_CAPACITY: usize = 1 << 14;

static WAITS: Mutex<VecDeque<WaitRecord>> = Mutex::new(VecDeque::new());

fn current_lane() -> Option<u32> {
    LANE.try_with(|slot| slot.borrow_mut().get_or_insert_with(register_lane).id)
        .ok()
}

/// Records that this thread waited for the GPU from `start_ns` until now.
pub(crate) fn record_wait(
    what: &'static str,
    blocking: bool,
    device: Option<u32>,
    submission: Option<u64>,
    start_ns: u64,
) {
    let end_ns = now_ns();
    let Some(lane) = current_lane() else {
        return;
    };
    let mut waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if waits.len() >= WAIT_CAPACITY {
        waits.pop_front();
    }
    waits.push_back(WaitRecord {
        lane,
        what,
        blocking,
        device,
        submission,
        start_ns,
        end_ns,
    });
}

/// Guard that records a CPU scope from its creation until it is dropped. Create it with
/// [`crate::profile_scope!`].
///
/// It also opens a [`scope::Scope`], profiling or not, so memory is always attributed to it.
#[must_use = "the scope ends when this guard is dropped"]
pub struct CpuScope {
    name: &'static str,
    start_ns: u64,
    depth: u16,
    active: bool,
    _scope: scope::Scope,
}

impl CpuScope {
    #[track_caller]
    pub fn new(name: &'static str) -> Self {
        let scope = scope::Scope::enter(name);
        if !is_enabled() {
            return Self {
                name,
                start_ns: 0,
                depth: 0,
                active: false,
                _scope: scope,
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
            _scope: scope,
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
            // The buffer is the profiler's memory, not that of the scope that fills it.
            let _own = (records.len() == records.capacity())
                .then(|| scope::Scope::enter("profiler buffer"));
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

/// Records pre-timed CPU scopes (for example from a background worker thread or a browser
/// Dedicated Web Worker) onto a persistent named profiler lane.
///
/// Each tuple is `(name, depth, start_ns, end_ns)` in the host [`now_ns`] clock domain.
pub fn record_external_spans(lane_name: &'static str, spans: &[(&'static str, u16, u64, u64)]) {
    if !is_enabled() || spans.is_empty() {
        return;
    }
    let lane = {
        let mut ext = EXTERNAL_LANES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = ext.iter().find(|l| l.name.as_ref() == lane_name) {
            Arc::clone(existing)
        } else {
            let id = NEXT_LANE.fetch_add(1, Ordering::Relaxed);
            let lane = Arc::new(Lane {
                id,
                name: Arc::from(lane_name),
                records: Mutex::new(VecDeque::new()),
                dropped: AtomicU64::new(0),
            });
            LANES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Arc::clone(&lane));
            ext.push(Arc::clone(&lane));
            lane
        }
    };

    let mut records = lane.records.lock().unwrap_or_else(|e| e.into_inner());
    for &(name, depth, start_ns, end_ns) in spans {
        if records.len() >= LANE_CAPACITY {
            records.pop_front();
            lane.dropped.fetch_add(1, Ordering::Relaxed);
        }
        records.push_back(CpuScopeRecord {
            lane: lane.id,
            name,
            depth,
            start_ns,
            end_ns: end_ns.max(start_ns),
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
    drop(lanes);
    batch
        .waits
        .extend(WAITS.lock().unwrap_or_else(|e| e.into_inner()).drain(..));
}
