//! What the pool is doing, for a profiler or a test.
//!
//! @design(web_workers#watching-the-workers)

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoolStatus {
    pub workers: Vec<WorkerStatus>,
    /// The most there can be at once.
    pub max_workers: usize,
    /// Jobs that no worker has started yet.
    pub waiting: usize,
    /// Jobs that crashed since the start.
    pub crashed: u64,
    /// Workers that were ended because their job crashed or didn't stop. Always 0 on native.
    pub replaced: u64,
    /// Why jobs run on the page's own thread, if they do.
    pub trouble: Option<String>,
    /// What was done since the start, for each kind of job.
    pub jobs: Vec<JobStats>,
}

/// All jobs of one kind that ran to their end.
#[derive(Clone, Debug, PartialEq)]
pub struct JobStats {
    /// [`crate::Job::NAME`]
    pub name: &'static str,
    pub done: u64,
    /// How long all of them together waited for a worker (seconds).
    pub waited_s: f64,
    /// How long all of them together ran (seconds).
    pub ran_s: f64,
    pub longest_s: f64,
}

impl JobStats {
    pub(crate) fn add(all: &mut Vec<Self>, name: &'static str, waited_s: f64, ran_s: f64) {
        let at = all.iter().position(|stats| stats.name == name).unwrap_or_else(|| {
            all.push(Self { name, done: 0, waited_s: 0.0, ran_s: 0.0, longest_s: 0.0 });
            all.len() - 1
        });
        let stats = &mut all[at];
        stats.done += 1;
        stats.waited_s += waited_s;
        stats.ran_s += ran_s;
        stats.longest_s = stats.longest_s.max(ran_s);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorkerStatus {
    /// Counts up from 1, also for those that take the place of another.
    pub id: u64,
    pub state: WorkerState,
    /// How long it has been in that state (seconds).
    pub since_s: f64,
    pub jobs_done: u64,
    /// The heap of a Web Worker after its last job. `None` before that, and on native, where all share one.
    pub memory: Option<WorkerMemory>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerState {
    Starting,
    Idle,
    /// The [`crate::Job::NAME`] of its job.
    Running(&'static str),
}

/// Memory of a Web Worker, which the page can't see into.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerMemory {
    /// Size of its WebAssembly memory, which never shrinks.
    pub heap_bytes: u64,
    /// The most that was allocated at once during its last job.
    pub peak_bytes: u64,
    pub scopes: Vec<ScopeMemory>,
}

/// What one scope of a Web Worker has allocated, not counting the scopes inside it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeMemory {
    pub path: String,
    pub live_bytes: u64,
    pub peak_bytes: u64,
}

#[cfg(target_arch = "wasm32")]
impl WorkerMemory {
    pub(crate) fn now() -> Self {
        let scopes = mem_track::snapshot().into_iter().filter(|u| u.peak_bytes > 0);
        Self {
            peak_bytes: mem_track::peak_bytes(),
            heap_bytes: mem_track::wasm_heap_bytes(),
            scopes: scopes
                .map(|u| ScopeMemory {
                    path: scope::path(u.scope),
                    live_bytes: u.live_bytes,
                    peak_bytes: u.peak_bytes,
                })
                .collect(),
        }
    }
}
