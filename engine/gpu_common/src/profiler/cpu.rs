//! CPU scopes, which [`scope::timing`] records per thread, and waits for the GPU.

use std::{collections::VecDeque, sync::Mutex};

pub use scope::{
    Scope as CpuScope,
    timing::{LaneInfo as CpuLaneInfo, ScopeRecord as CpuScopeRecord},
};
use scope::timing::{self, current_lane};

use super::{ProfileBatch, now_ns};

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

/// Moves every recorded CPU scope into `batch`, and forgets threads that have exited.
pub(super) fn drain_into(batch: &mut ProfileBatch) {
    let recorded = timing::collect();
    batch.cpu_scopes.extend(recorded.scopes);
    batch.cpu_lanes.extend(recorded.lanes);
    batch.dropped.cpu_scopes += recorded.dropped;
    batch
        .waits
        .extend(WAITS.lock().unwrap_or_else(|e| e.into_inner()).drain(..));
}
