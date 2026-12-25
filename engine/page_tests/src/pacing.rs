//! How many steps of a 3D test to give the GPU in a frame. Nothing here draws anything.
//!
//! The GPU should always have some, so that the time of a test is that of the GPU and not that of the frames. But the
//! page is drawn by the same GPU, so it must not have so many that drawing has to wait for long.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Steps in the first batch of a test. The largest one takes about 0.1 s for it.
const FIRST_STEPS: usize = 32;
const MAX_STEPS: usize = 4096;
/// A batch that takes longer than the second is followed by a smaller one. If it takes less than the first and the GPU
/// had nothing to do, the next one is larger.
const BATCH_NS: [u64; 2] = [18_000_000, 35_000_000];
/// How many batches the GPU has at most.
const MAX_PENDING: usize = 2;
/// Frames that are so many times as long as a batch are slow for another reason, such as a window that is hidden. Then
/// a batch may take longer.
const SLOW_FRAME: u64 = 4;

/// When the GPU was done with a batch, or 0.
pub(crate) type DoneNs = Arc<AtomicU64>;

pub(crate) struct Pacer {
    steps: usize,
    pending: VecDeque<(u64, DoneNs)>,
    /// When the last batch was done, as the next one can't start before.
    last_done_ns: u64,
    last_batch_ns: u64,
    last_frame_ns: u64,
}

impl Pacer {
    pub fn new() -> Self {
        Self { steps: FIRST_STEPS, pending: VecDeque::new(), last_done_ns: 0, last_batch_ns: 0, last_frame_ns: 0 }
    }

    /// The steps for a frame at `now_ns`. 0 if the GPU has enough to do.
    pub fn steps(&mut self, now_ns: u64) -> usize {
        let frame_ns = now_ns.saturating_sub(self.last_frame_ns);
        self.last_frame_ns = now_ns;
        let mut is_too_long = false;
        let mut n_done = 0;
        while let Some((start_ns, done)) = self.pending.front() {
            let done_ns = done.load(Ordering::Acquire);
            if done_ns == 0 {
                break;
            }
            self.last_batch_ns = done_ns.saturating_sub((*start_ns).max(self.last_done_ns));
            self.last_done_ns = done_ns;
            is_too_long |= self.last_batch_ns > BATCH_NS[1];
            n_done += 1;
            self.pending.pop_front();
        }
        if n_done > 0 {
            let is_slow_frame = frame_ns > SLOW_FRAME * self.last_batch_ns;
            if is_too_long && !is_slow_frame {
                self.steps = (self.steps / 2).max(1);
            } else if self.pending.is_empty() && (self.last_batch_ns < BATCH_NS[0] || is_slow_frame) {
                self.steps = (2 * self.steps).min(MAX_STEPS);
            }
        }
        if self.pending.len() < MAX_PENDING { self.steps } else { 0 }
    }

    /// Call it after the steps of a frame, if there were any, and store the time in the result once the GPU is done.
    pub fn follow(&mut self, now_ns: u64) -> DoneNs {
        let done = DoneNs::default();
        self.pending.push_back((now_ns, done.clone()));
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// Runs frames of `frame_ns` with a GPU that takes `step_ns` for a step. Returns how much of the time the GPU was
    /// busy in the last half, and the longest that drawing had to wait for it then.
    fn run(frame_ns: u64, step_ns: u64) -> (f64, u64) {
        let mut pacer = Pacer::new();
        let mut queued: Vec<(u64, DoneNs)> = Vec::new();
        let (mut free_ns, mut busy_ns, mut longest_wait) = (0, 0, 0);
        let n_frames = 200;
        let mut start_ns = 0;
        for frame in 0..n_frames {
            // A frame can't be shorter than what the GPU has to do before it
            let now = (frame + 1) * frame_ns;
            for (done_ns, done) in &queued {
                if *done_ns <= now {
                    done.store(*done_ns, Ordering::Release);
                }
            }
            let steps = pacer.steps(now);
            if frame == n_frames / 2 {
                (start_ns, busy_ns) = (now, 0);
            }
            if steps > 0 {
                let work_ns = steps as u64 * step_ns;
                free_ns = free_ns.max(now) + work_ns;
                queued.push((free_ns, pacer.follow(now)));
                busy_ns += work_ns;
            }
            if frame > n_frames / 2 {
                longest_wait = longest_wait.max(free_ns.saturating_sub(now));
            }
        }
        (busy_ns as f64 / (n_frames * frame_ns - start_ns) as f64, longest_wait)
    }

    #[test]
    fn the_gpu_stays_busy_and_drawing_does_not_wait_for_long() {
        for step_us in [20, 100, 400, 3000] {
            let (busy, wait_ns) = run(16 * MS, step_us * 1000);
            assert!(busy > 0.9, "{step_us} µs per step: {busy}");
            assert!(wait_ns < 100 * MS, "{step_us} µs per step: {} ms", wait_ns / MS);
        }
    }

    #[test]
    fn slow_frames_do_not_make_a_test_crawl() {
        // As in a hidden browser tab. 1 step for each would be 0.0002 of the time
        let (busy, _) = run(500 * MS, 100_000);
        assert!(busy > 0.2, "{busy}");
    }
}
