//! Records a whole run on a background thread.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use super::{DeviceProfiler, ProfileBatch, collect_from, gpu};

/// How often the background thread collects, so a long run never overflows the buffers.
const COLLECT_EVERY: Duration = Duration::from_millis(25);
/// How long [`Recorder::finish`] waits for submissions still on the GPU.
const FINISH_LIMIT: Duration = Duration::from_secs(5);

/// Collects everything recorded from [`Recorder::start`] to [`Recorder::finish`] into one
/// [`ProfileBatch`], however long the run. It does not turn recording on: see
/// [`super::set_enabled`] and [`super::session`].
///
/// Nothing else should call [`super::collect`] meanwhile, as each record goes to whoever collects
/// it first. A device freed during the run keeps its records, and stays alive until `finish`.
pub struct Recorder {
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<Recorded>>,
}

#[derive(Default)]
struct Recorded {
    batch: ProfileBatch,
    devices: Vec<Arc<DeviceProfiler>>,
}

impl Recorded {
    fn collect(&mut self) {
        for device in gpu::live_profilers() {
            if self.devices.iter().all(|d| d.id() != device.id()) {
                self.devices.push(device);
            }
        }
        let later = collect_from(&self.devices);
        // `append` keeps only the later batch's threads; keep the names of those that exited.
        let mut lanes = std::mem::take(&mut self.batch.cpu_lanes);
        self.batch.append(later);
        lanes.retain(|l| self.batch.cpu_lanes.iter().all(|n| n.lane != l.lane));
        self.batch.cpu_lanes.extend(lanes);
        self.batch
            .memory_samples
            .push(crate::memory::MemorySample::now());
    }
}

impl Recorder {
    /// Discards whatever was recorded before, and starts collecting.
    pub fn start() -> Self {
        let _ = super::collect();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = thread::Builder::new()
            .name("profiler collector".into())
            .spawn(move || {
                let _scope = scope::Scope::enter_untimed("profiler::Recorder");
                let mut recorded = Recorded::default();
                while !flag.load(Ordering::Relaxed) {
                    recorded.collect();
                    thread::park_timeout(COLLECT_EVERY);
                }
                recorded
            })
            .expect("spawn the profiler recorder");
        Self {
            stop,
            thread: Some(thread),
        }
    }

    /// Waits for the GPU to finish what was submitted (up to 5 s) and returns everything
    /// recorded. End the session, or turn recording off, first.
    pub fn finish(mut self) -> ProfileBatch {
        let _scope = scope::Scope::enter_untimed("profiler::Recorder");
        let mut recorded = self.stop_thread().unwrap_or_default();
        let deadline = Instant::now() + FINISH_LIMIT;
        loop {
            for device in &recorded.devices {
                device.poll();
            }
            recorded.collect();
            if recorded.devices.iter().all(|d| d.pending() == 0) || Instant::now() >= deadline {
                return recorded.batch;
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    fn stop_thread(&mut self) -> Option<Recorded> {
        self.stop.store(true, Ordering::Relaxed);
        let thread = self.thread.take()?;
        thread.thread().unpark();
        thread.join().ok()
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop_thread();
    }
}
