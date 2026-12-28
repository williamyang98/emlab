//! Runs heavy work away from the thread that draws the app: on threads, or in Web Workers in the browser.
//!
//! A [`Job`] is plain data that says what to do. [`submit`] returns a [`JobHandle`] at once, which gives the result as
//! a value whatever happens to the job: see [`JobError`]. It knows nothing of who uses it.
//!
//! Each job is a [`scope`] of its [`Job::NAME`], so the profiler shows when it ran, and its steps if they are scopes.
//!
//! In the browser, [`register`] every kind of job at the start of the program, in the page and in the workers.
//!
//! @design(web_workers)

mod handle;
mod polled;
mod shared;
mod status;
#[cfg(not(target_arch = "wasm32"))]
mod threads;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod times;
#[cfg(target_arch = "wasm32")]
mod web;
mod wire;

use std::{
    fmt::{Debug, Display},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

pub use handle::JobHandle;
pub use polled::Polled;
pub use shared::{Shared, SharedData, register_shared};
pub use status::{JobStats, PoolStatus, ScopeMemory, WorkerMemory, WorkerState, WorkerStatus};
#[cfg(not(target_arch = "wasm32"))]
pub use threads::JobPool;
#[cfg(target_arch = "wasm32")]
pub use web::start_worker;
pub use wire::{copy_through_bytes, register, registered};

/// Work for the pool, as data. A Web Worker shares no memory with the page, so the job and its result are sent as
/// bytes there. On native they stay as they are.
///
/// A job must not submit or wait for other jobs: if every worker did, none would be left for them.
pub trait Job: Serialize + DeserializeOwned + Send + 'static {
    /// Unique among all jobs.
    const NAME: &'static str;
    type Output: Serialize + DeserializeOwned + Send + 'static;
    type Error: Serialize + DeserializeOwned + Send + Debug + Display + 'static;

    fn run(self, context: &JobContext) -> Result<Self::Output, JobError<Self::Error>>;
}

/// Why a job has no output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum JobError<E> {
    /// The work itself returned an error.
    #[error("{0}")]
    Failed(E),
    #[error("it was stopped")]
    Stopped,
    /// It panicked, or its worker was lost.
    #[error("it crashed: {0}")]
    Crashed(String),
    /// The result was given away before.
    #[error("its result was taken before")]
    Taken,
}

/// Somebody called [`JobHandle::stop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped;

impl<E> From<Stopped> for JobError<E> {
    fn from(_: Stopped) -> Self {
        Self::Stopped
    }
}

/// What a running job can ask the pool.
#[derive(Clone, Debug, Default)]
pub struct JobContext {
    stop: Arc<AtomicBool>,
}

impl JobContext {
    /// An error once the job has been stopped. Work with a loop calls this in each round. In the browser it never
    /// fails, as a worker is ended from outside.
    pub fn check_stop(&self) -> Result<(), Stopped> {
        if self.stop.load(Ordering::Relaxed) { Err(Stopped) } else { Ok(()) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    /// Somebody is waiting for this one, such as a place that was clicked. It goes before the rest.
    First,
    #[default]
    Normal,
}

/// Hands `job` to the pool of the program.
pub fn submit<J: Job>(job: J) -> JobHandle<J> {
    submit_with(Priority::Normal, job)
}

pub fn submit_with<J: Job>(priority: Priority, job: J) -> JobHandle<J> {
    #[cfg(not(target_arch = "wasm32"))]
    return threads::global().submit_with(priority, job);
    #[cfg(target_arch = "wasm32")]
    web::submit(priority, job)
}

/// The workers of the program's pool, and what they do now.
pub fn status() -> PoolStatus {
    #[cfg(not(target_arch = "wasm32"))]
    return threads::global().status();
    #[cfg(target_arch = "wasm32")]
    web::status()
}
