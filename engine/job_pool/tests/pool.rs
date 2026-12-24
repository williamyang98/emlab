//! The native pool, and what a caller sees of it.
#![cfg(not(target_arch = "wasm32"))]

use std::{
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::channel,
    },
    time::{Duration, Instant},
};

use job_pool::{Job, JobContext, JobError, JobPool, Priority, WorkerState};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
enum Do {
    Square(u64),
    Fail,
    Panic,
    /// Until it is stopped, but no longer than 10 s.
    Loop,
    Sleep { ms: u64 },
    WaitForAnother,
    Note(u64),
}

static NOTES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

impl Job for Do {
    const NAME: &'static str = "do";
    type Output = u64;
    type Error = String;

    fn run(self, context: &JobContext) -> Result<u64, JobError<String>> {
        match self {
            Self::Square(x) => Ok(x * x),
            Self::Fail => Err(JobError::Failed("no".to_owned())),
            Self::Panic => panic!("oh no"),
            Self::Loop => {
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(10) {
                    context.check_stop()?;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(0)
            }
            Self::Sleep { ms } => {
                std::thread::sleep(Duration::from_millis(ms));
                Ok(ms)
            }
            Self::WaitForAnother => job_pool::submit(Self::Square(2)).wait(),
            Self::Note(x) => {
                NOTES.lock().unwrap().push(x);
                Ok(x)
            }
        }
    }
}

fn until(mut is_true: impl FnMut() -> bool) {
    let start = Instant::now();
    while !is_true() {
        assert!(start.elapsed() < Duration::from_secs(5), "it never happened");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn every_way_to_get_a_result_gives_it_once() {
    let pool = JobPool::new(2);
    assert_eq!(pool.submit(Do::Square(3)).wait(), Ok(9));
    assert_eq!(pollster::block_on(pool.submit(Do::Square(4))), Ok(16));
    let mut handle = pool.submit(Do::Square(5));
    until(|| handle.is_done());
    assert_eq!(handle.try_take(), Some(Ok(25)));
    assert_eq!(handle.try_take(), None);
    assert_eq!(handle.wait(), Err(JobError::Taken));
}

#[test]
fn what_goes_wrong_is_a_result() {
    let pool = JobPool::new(1);
    let crashed = pool.submit(Do::Panic);
    let after = pool.submit(Do::Square(2));
    assert_eq!(crashed.wait(), Err(JobError::Crashed("oh no".to_owned())));
    assert_eq!(after.wait(), Ok(4), "the thread goes on");
    assert_eq!(pool.submit(Do::Fail).wait(), Err(JobError::Failed("no".to_owned())));
    assert!(matches!(pool.submit(Do::WaitForAnother).wait(), Err(JobError::Crashed(_))));
    until(|| pool.status().workers[0].jobs_done == 4);
    assert_eq!(pool.status().crashed, 2);

    let running = pool.submit(Do::Sleep { ms: 50 });
    let waiting = pool.submit(Do::Square(2));
    until(|| pool.status().waiting == 1);
    drop(pool);
    assert_eq!(running.wait(), Ok(50));
    assert!(waiting.wait().is_err(), "nobody waits forever");
}

#[test]
fn a_job_can_be_stopped() {
    let pool = JobPool::new(1);
    let mut running = pool.submit(Do::Loop);
    until(|| pool.status().workers[0].state == WorkerState::Running("do"));
    let mut waiting = pool.submit(Do::Square(2));
    assert_eq!(pool.status().waiting, 1);
    waiting.stop();
    assert_eq!(pool.status().waiting, 0);
    assert_eq!(waiting.wait(), Err(JobError::Stopped));
    running.stop();
    assert_eq!(running.try_take(), Some(Err(JobError::Stopped)), "at once");
    until(|| pool.status().workers[0].state == WorkerState::Idle);

    let dropped = pool.submit(Do::Loop);
    until(|| pool.status().workers[0].state == WorkerState::Running("do"));
    drop(dropped);
    until(|| pool.status().workers[0].state == WorkerState::Idle);

    let mut done = pool.submit(Do::Square(6));
    until(|| done.is_done());
    done.stop();
    assert_eq!(done.wait(), Ok(36), "it was done before");
}

#[test]
fn jobs_run_in_order_and_urgent_ones_first() {
    let pool = JobPool::new(1);
    let first = pool.submit(Do::Sleep { ms: 50 });
    let normal: Vec<_> = (1..4).map(|i| pool.submit(Do::Note(i))).collect();
    let urgent = pool.submit_with(Priority::First, Do::Note(0));
    for handle in normal.into_iter().chain([first, urgent]) {
        handle.wait().unwrap();
    }
    assert_eq!(*NOTES.lock().unwrap(), [0, 1, 2, 3]);
}

#[test]
fn threads_are_reused_and_limited() {
    static DONE: AtomicUsize = AtomicUsize::new(0);
    let pool = JobPool::new(4);
    let (sender, receiver) = channel();
    let handles: Vec<_> = (0..200)
        .map(|i| {
            let sender = sender.clone();
            pool.submit(Do::Square(i)).on_done(move || {
                DONE.fetch_add(1, Ordering::Relaxed);
                sender.send(()).unwrap();
            })
        })
        .collect();
    receiver.iter().take(200).for_each(drop);
    assert_eq!(DONE.load(Ordering::Relaxed), 200);
    let results: Vec<u64> = handles.into_iter().map(|handle| handle.wait().unwrap()).collect();
    assert_eq!(results, (0..200).map(|i| i * i).collect::<Vec<_>>());
    let workers = pool.status().workers;
    assert!((1..=4).contains(&workers.len()), "{workers:?}");

    // A callback for something that is done already
    let handle = pool.submit(Do::Square(1));
    until(|| handle.is_done());
    let handle = handle.on_done(move || sender.send(()).unwrap());
    receiver.recv_timeout(Duration::from_secs(1)).unwrap();
    drop(handle);
}

#[test]
fn the_status_has_totals_for_each_kind_of_job() {
    let pool = JobPool::new(1);
    let jobs = [30, 10].map(|ms| pool.submit(Do::Sleep { ms }));
    for job in jobs {
        job.wait().unwrap();
    }
    until(|| pool.status().jobs.first().is_some_and(|stats| stats.done == 2));
    let [stats] = <[_; 1]>::try_from(pool.status().jobs).unwrap();
    assert_eq!(stats.name, "do");
    assert!(stats.waited_s >= 0.03, "the second one waits for the first: {stats:?}");
    assert!(stats.ran_s >= 0.04 && stats.longest_s >= 0.03 && stats.longest_s < stats.ran_s, "{stats:?}");
}
