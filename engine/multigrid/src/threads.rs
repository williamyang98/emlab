use std::{sync::OnceLock, thread::available_parallelism};

use rayon::{ThreadPool, ThreadPoolBuilder};

/// Runs something on the threads that all solves share. They are half of those that the computer has: more only wait for the
/// memory, and the user interface needs some too.
///
/// @design(web_workers#threads-within-a-job)
pub(crate) fn on_threads<T: Send>(run: impl FnOnce() -> T + Send) -> T {
    static THREADS: OnceLock<Option<ThreadPool>> = OnceLock::new();
    let threads = THREADS.get_or_init(|| {
        let count = available_parallelism().map_or(1, |count| count.get().div_ceil(2));
        let name = |k| format!("multigrid {k}");
        ThreadPoolBuilder::new().num_threads(count).thread_name(name).build().ok()
    });
    match threads {
        Some(threads) if rayon::current_thread_index().is_none() => threads.install(run),
        // In a pool of the caller, or in a browser, which has no threads: there, rayon does all on this one
        _ => run(),
    }
}
