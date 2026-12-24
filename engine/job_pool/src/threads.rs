//! The pool on native: a fixed number of threads that take jobs from one queue.

use std::{
    any::Any,
    cell::Cell,
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock},
    time::Instant,
};

use crate::{
    Job, JobContext, JobError, JobHandle, JobStats, PoolStatus, Priority, WorkerState, WorkerStatus, handle::Completer,
};

struct Task {
    id: u64,
    name: &'static str,
    submitted: Instant,
    /// Whether it crashed.
    run: Box<dyn FnOnce() -> bool + Send>,
}

struct Worker {
    state: WorkerState,
    since: Instant,
    jobs_done: u64,
}

#[derive(Default)]
struct Queue {
    first: VecDeque<Task>,
    normal: VecDeque<Task>,
    workers: Vec<Worker>,
    next_id: u64,
    crashed: u64,
    jobs: Vec<JobStats>,
    trouble: Option<String>,
    is_closed: bool,
}

struct Inner {
    queue: Mutex<Queue>,
    has_work: Condvar,
    max_workers: usize,
}

/// Threads that run jobs. The program has one, which [`crate::submit`] uses. Dropping one stops the jobs that wait.
pub struct JobPool(Arc<Inner>);

thread_local! {
    static IS_WORKER: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn is_worker() -> bool {
    IS_WORKER.get()
}

pub(crate) fn global() -> &'static JobPool {
    static POOL: OnceLock<JobPool> = OnceLock::new();
    // One is left for the user interface
    POOL.get_or_init(|| JobPool::new(std::thread::available_parallelism().map_or(1, |n| n.get() - 1)))
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs a job on this thread, with the queue free meanwhile.
    fn run(&self, task: Task) -> MutexGuard<'_, Queue> {
        let started = Instant::now();
        let has_crashed = (task.run)();
        let ran_s = started.elapsed().as_secs_f64();
        let mut queue = self.lock();
        queue.crashed += u64::from(has_crashed);
        JobStats::add(&mut queue.jobs, task.name, (started - task.submitted).as_secs_f64(), ran_s);
        queue
    }

    fn work(&self, index: usize) {
        IS_WORKER.set(true);
        let mut queue = self.lock();
        while !queue.is_closed {
            let Some(task) = queue.first.pop_front().or_else(|| queue.normal.pop_front()) else {
                queue = self.has_work.wait(queue).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            queue.workers[index].enter(WorkerState::Running(task.name));
            drop(queue);
            queue = self.run(task);
            queue.workers[index].jobs_done += 1;
            queue.workers[index].enter(WorkerState::Idle);
        }
    }
}

impl Worker {
    fn enter(&mut self, state: WorkerState) {
        (self.state, self.since) = (state, Instant::now());
    }
}

impl JobPool {
    /// Threads start when there is something to do, up to `max_workers`.
    pub fn new(max_workers: usize) -> Self {
        let max_workers = max_workers.max(1);
        Self(Arc::new(Inner { queue: Mutex::default(), has_work: Condvar::new(), max_workers }))
    }

    pub fn submit<J: Job>(&self, job: J) -> JobHandle<J> {
        self.submit_with(Priority::Normal, job)
    }

    pub fn submit_with<J: Job>(&self, priority: Priority, job: J) -> JobHandle<J> {
        let mut queue = self.0.lock();
        queue.next_id += 1;
        let id = queue.next_id;
        let inner = Arc::downgrade(&self.0);
        let cancel = move || {
            let Some(inner) = inner.upgrade() else { return };
            let mut queue = inner.lock();
            let is_it = |task: &Task| task.id == id;
            // Its data is dropped after the lock is free
            let _task = if let Some(at) = queue.first.iter().position(is_it) {
                queue.first.remove(at)
            } else {
                queue.normal.iter().position(is_it).and_then(|at| queue.normal.remove(at))
            };
            drop(queue);
        };
        let (handle, completer) = JobHandle::new(JobContext::default(), cancel);
        let task = Task { id, name: J::NAME, submitted: Instant::now(), run: Box::new(move || run(job, completer)) };
        match priority {
            Priority::First => queue.first.push_back(task),
            Priority::Normal => queue.normal.push_back(task),
        }
        let n_idle = queue.workers.iter().filter(|worker| worker.state == WorkerState::Idle).count();
        if n_idle < queue.first.len() + queue.normal.len() && queue.workers.len() < self.0.max_workers {
            self.start_worker(&mut queue);
        }
        // Without any thread, it has to run here
        let task = if queue.workers.is_empty() { queue.first.pop_front().or_else(|| queue.normal.pop_front()) } else { None };
        drop(queue);
        self.0.has_work.notify_one();
        if let Some(task) = task {
            drop(self.0.run(task));
        }
        handle
    }

    fn start_worker(&self, queue: &mut Queue) {
        let (index, inner) = (queue.workers.len(), self.0.clone());
        let started = std::thread::Builder::new().name(format!("job_pool_{}", index + 1)).spawn(move || inner.work(index));
        match started {
            Ok(_) => queue.workers.push(Worker { state: WorkerState::Idle, since: Instant::now(), jobs_done: 0 }),
            Err(why) => queue.trouble = Some(format!("a thread didn't start: {why}")),
        }
    }

    pub fn status(&self) -> PoolStatus {
        let queue = self.0.lock();
        let workers = queue.workers.iter().zip(1..).map(|(worker, id)| WorkerStatus {
            id,
            state: worker.state,
            since_s: worker.since.elapsed().as_secs_f64(),
            jobs_done: worker.jobs_done,
            memory: None,
        });
        PoolStatus {
            workers: workers.collect(),
            max_workers: self.0.max_workers,
            waiting: queue.first.len() + queue.normal.len(),
            crashed: queue.crashed,
            replaced: 0,
            trouble: queue.trouble.clone(),
            jobs: queue.jobs.clone(),
        }
    }
}

impl Drop for JobPool {
    fn drop(&mut self) {
        let mut queue = self.0.lock();
        queue.is_closed = true;
        let waiting = (std::mem::take(&mut queue.first), std::mem::take(&mut queue.normal));
        drop(queue);
        self.0.has_work.notify_all();
        drop(waiting);
    }
}

fn run<J: Job>(job: J, completer: Completer<J>) -> bool {
    if completer.context().check_stop().is_err() {
        return false;
    }
    // The scope ends before the result is there, so that whoever waits for that finds it in the profiler
    let result = catch_unwind(AssertUnwindSafe(|| {
        scope::scope!(J::NAME);
        job.run(completer.context())
    }));
    let result = result.unwrap_or_else(|panic| Err(JobError::Crashed(panic_message(&*panic))));
    let has_crashed = matches!(result, Err(JobError::Crashed(_)));
    completer.complete(result);
    has_crashed
}

fn panic_message(panic: &(dyn Any + Send)) -> String {
    let message = panic.downcast_ref::<&str>().map(|text| (*text).to_owned());
    message.or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_else(|| "it panicked".to_owned())
}
