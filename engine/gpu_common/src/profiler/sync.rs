//! Estimating the offset between a GPU's timestamp clock and the CPU clock.

use std::collections::VecDeque;

/// The current estimate of `offset_ns` in `cpu_ns = gpu_ns + offset_ns`.
///
/// `lower_ns` and `upper_ns` are hard bounds: the GPU cannot start a submission before
/// `queue.submit` is called, or finish it after its completion callback runs.
///
/// `offset_ns` assumes, in addition, that the GPU does not start before `queue.submit` returns.
/// A submit call can take milliseconds (wgpu records the commands inside it), and the GPU only
/// starts near its end, so the call's start is a loose bound and its return a tight one. The
/// estimate is the tightest such bound, clamped to `lower_ns..=upper_ns`. When the hard bounds
/// cross (only ever by less than the tolerance), the estimate is their midpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetEstimate {
    pub offset_ns: f64,
    pub lower_ns: f64,
    pub upper_ns: f64,
}

impl OffsetEstimate {
    /// How much later the true offset may be than `offset_ns`, i.e. how early GPU times placed
    /// on the CPU clock may be.
    pub fn uncertainty_ns(&self) -> f64 {
        (self.upper_ns - self.offset_ns).max(0.0)
    }

    /// Converts a GPU time to the CPU clock of [`super::now_ns`].
    pub fn gpu_to_cpu_ns(&self, gpu_ns: f64) -> f64 {
        gpu_ns + self.offset_ns
    }
}

#[derive(Clone, Copy, Debug)]
struct Bound {
    cpu_submit_ns: u64,
    lower_ns: f64,
    /// Lower bound from the time `queue.submit` returned.
    likely_lower_ns: f64,
    upper_ns: f64,
}

/// Bounds the GPU-to-CPU clock offset from submissions whose CPU submit times, GPU start and end
/// timestamps, and CPU completion time are all known.
///
/// A submission cannot start on the GPU before `queue.submit` is called, and its completion
/// callback cannot run before the GPU finishes it, so
///
/// ```text
/// cpu_submit - gpu_begin <= offset <= cpu_done - gpu_end
/// ```
///
/// Intersecting these intervals over a sliding window tightens them. If they stop overlapping by
/// more than the tolerance, the GPU clock jumped (some drivers reset it on a power-state change)
/// or drifted, so the window restarts from the newest sample. The estimate itself uses the time
/// `queue.submit` returned instead of when it was called: see [`OffsetEstimate`].
#[derive(Clone, Debug)]
pub struct ClockSync {
    bounds: VecDeque<Bound>,
    window_ns: u64,
    max_samples: usize,
    tolerance_ns: f64,
    resets: u64,
    rejected: u64,
    estimate: Option<OffsetEstimate>,
}

impl Default for ClockSync {
    fn default() -> Self {
        Self::new(
            Self::DEFAULT_WINDOW_NS,
            Self::DEFAULT_MAX_SAMPLES,
            Self::DEFAULT_TOLERANCE_NS,
        )
    }
}

impl ClockSync {
    /// Samples older than this (by CPU submit time) leave the window.
    pub const DEFAULT_WINDOW_NS: u64 = 2_000_000_000;
    pub const DEFAULT_MAX_SAMPLES: usize = 256;
    /// How far bounds may cross before they count as a clock jump. Browsers round timestamps
    /// (Chrome to 100 µs by default), so the browser allowance is larger.
    #[cfg(not(target_arch = "wasm32"))]
    pub const DEFAULT_TOLERANCE_NS: f64 = 20_000.0;
    /// How far bounds may cross before they count as a clock jump. Browsers round timestamps
    /// (Chrome to 100 µs by default), so the browser allowance is larger.
    #[cfg(target_arch = "wasm32")]
    pub const DEFAULT_TOLERANCE_NS: f64 = 250_000.0;

    pub fn new(window_ns: u64, max_samples: usize, tolerance_ns: f64) -> Self {
        Self {
            bounds: VecDeque::new(),
            window_ns,
            max_samples: max_samples.max(1),
            tolerance_ns: tolerance_ns.max(0.0),
            resets: 0,
            rejected: 0,
            estimate: None,
        }
    }

    /// Adds one submission: the CPU times `queue.submit` was called and returned, the first pass
    /// start and last pass end on the GPU clock, and the CPU time the completion callback ran.
    /// CPU times come from [`super::now_ns`]. Returns `false` if the sample cannot be right and
    /// was ignored: its times are out of order, or its GPU span is longer than the CPU span
    /// around it.
    pub fn add_sample(
        &mut self,
        cpu_submit_ns: u64,
        cpu_submitted_ns: u64,
        gpu_begin_ns: f64,
        gpu_end_ns: f64,
        cpu_done_ns: u64,
    ) -> bool {
        let valid_spans = gpu_begin_ns.is_finite()
            && gpu_end_ns.is_finite()
            && gpu_end_ns >= gpu_begin_ns
            && cpu_submitted_ns >= cpu_submit_ns
            && cpu_done_ns >= cpu_submit_ns;
        let bound = Bound {
            cpu_submit_ns,
            lower_ns: cpu_submit_ns as f64 - gpu_begin_ns,
            likely_lower_ns: cpu_submitted_ns as f64 - gpu_begin_ns,
            upper_ns: cpu_done_ns as f64 - gpu_end_ns,
        };
        if !valid_spans || bound.lower_ns - bound.upper_ns > self.tolerance_ns {
            self.rejected += 1;
            return false;
        }

        while let Some(front) = self.bounds.front() {
            let too_old = cpu_submit_ns.saturating_sub(front.cpu_submit_ns) > self.window_ns;
            if too_old || self.bounds.len() >= self.max_samples {
                self.bounds.pop_front();
            } else {
                break;
            }
        }

        let (lower, upper) = Self::intersect(self.bounds.iter().chain(std::iter::once(&bound)));
        if lower - upper > self.tolerance_ns {
            self.bounds.clear();
            self.resets += 1;
        }
        self.bounds.push_back(bound);

        let (lower_ns, upper_ns) = Self::intersect(self.bounds.iter());
        let offset_ns = if lower_ns <= upper_ns {
            let likely = self
                .bounds
                .iter()
                .map(|b| b.likely_lower_ns)
                .fold(f64::NEG_INFINITY, f64::max);
            likely.clamp(lower_ns, upper_ns)
        } else {
            0.5 * (lower_ns + upper_ns)
        };
        self.estimate = Some(OffsetEstimate {
            offset_ns,
            lower_ns,
            upper_ns,
        });
        true
    }

    fn intersect<'a>(bounds: impl Iterator<Item = &'a Bound>) -> (f64, f64) {
        bounds.fold((f64::NEG_INFINITY, f64::INFINITY), |(lo, hi), b| {
            (lo.max(b.lower_ns), hi.min(b.upper_ns))
        })
    }

    pub fn estimate(&self) -> Option<OffsetEstimate> {
        self.estimate
    }

    /// Samples in the current window.
    pub fn samples(&self) -> usize {
        self.bounds.len()
    }

    /// Times the window restarted because the bounds stopped overlapping.
    pub fn resets(&self) -> u64 {
        self.resets
    }

    /// Samples ignored because they could not be right.
    pub fn rejected(&self) -> u64 {
        self.rejected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRUE_OFFSET: f64 = 5_000_000.0;

    /// One submission on an idle GPU with an instant submit call: it starts `start_delay` after
    /// submit, runs `work`, and the completion callback runs `callback_delay` after the GPU ends.
    fn submission(
        sync: &mut ClockSync,
        cpu_submit: u64,
        start_delay: u64,
        work: u64,
        callback_delay: u64,
    ) -> bool {
        slow_submission(sync, cpu_submit, 0, start_delay, work, callback_delay)
    }

    /// As [`submission`], but `queue.submit` takes `call` and the GPU starts `start_delay` after
    /// it returns.
    fn slow_submission(
        sync: &mut ClockSync,
        cpu_submit: u64,
        call: u64,
        start_delay: u64,
        work: u64,
        callback_delay: u64,
    ) -> bool {
        let cpu_begin = cpu_submit + call + start_delay;
        let cpu_end = cpu_begin + work;
        sync.add_sample(
            cpu_submit,
            cpu_submit + call,
            cpu_begin as f64 - TRUE_OFFSET,
            cpu_end as f64 - TRUE_OFFSET,
            cpu_end + callback_delay,
        )
    }

    #[test]
    fn single_sample_brackets_true_offset() {
        let mut sync = ClockSync::default();
        assert!(submission(&mut sync, 10_000_000, 30_000, 1_000_000, 2_000_000));
        let est = sync.estimate().unwrap();
        assert!(est.lower_ns <= TRUE_OFFSET && TRUE_OFFSET <= est.upper_ns);
        assert!((est.offset_ns - TRUE_OFFSET).abs() <= 30_000.0);
    }

    #[test]
    fn slow_submit_call_does_not_bias_estimate() {
        // Measured on Vulkan: a 5.5 ms submit call, with the GPU starting near its end.
        let mut sync = ClockSync::default();
        assert!(slow_submission(&mut sync, 10_000_000, 5_500_000, 20_000, 4_500_000, 400_000));
        let est = sync.estimate().unwrap();
        assert!((est.offset_ns - TRUE_OFFSET).abs() <= 20_000.0);
        assert!(est.lower_ns <= TRUE_OFFSET - 5_500_000.0);
        assert!(est.uncertainty_ns() <= 420_000.0);
    }

    #[test]
    fn window_tightens_to_smallest_latencies() {
        let mut sync = ClockSync::default();
        let delays = [(80_000, 5_000_000), (10_000, 9_000_000), (50_000, 300_000)];
        for (i, (start, callback)) in delays.into_iter().enumerate() {
            let t = 10_000_000 + i as u64 * 20_000_000;
            assert!(submission(&mut sync, t, start, 2_000_000, callback));
        }
        let est = sync.estimate().unwrap();
        assert_eq!(sync.samples(), 3);
        assert!((est.offset_ns - TRUE_OFFSET).abs() <= 10_000.0);
        assert!(est.uncertainty_ns() <= 310_000.0);
    }

    #[test]
    fn clock_jump_restarts_window() {
        let mut sync = ClockSync::default();
        assert!(submission(&mut sync, 10_000_000, 10_000, 1_000_000, 100_000));
        // The GPU clock jumps back 1 s: the new sample's bounds sit 1 s above the old ones.
        assert!(sync.add_sample(
            30_000_000,
            30_000_000,
            30_010_000.0 - TRUE_OFFSET - 1.0e9,
            31_010_000.0 - TRUE_OFFSET - 1.0e9,
            31_110_000,
        ));
        assert_eq!(sync.resets(), 1);
        assert_eq!(sync.samples(), 1);
        let est = sync.estimate().unwrap();
        assert!((est.offset_ns - (TRUE_OFFSET + 1.0e9)).abs() <= 10_000.0);
    }

    #[test]
    fn old_samples_leave_window() {
        let mut sync = ClockSync::new(1_000_000_000, 64, 0.0);
        assert!(submission(&mut sync, 0, 10_000, 1_000, 10_000));
        assert!(submission(&mut sync, 2_000_000_000, 500_000, 1_000, 10_000));
        assert_eq!(sync.samples(), 1);
        // Only the late, slow-starting sample is left, so the estimate assumes a 500 µs start.
        let est = sync.estimate().unwrap();
        assert!((est.offset_ns - (TRUE_OFFSET - 500_000.0)).abs() < 1.0);
    }

    #[test]
    fn impossible_samples_are_rejected() {
        let mut sync = ClockSync::new(1_000_000_000, 64, 0.0);
        // GPU span (2 ms) longer than the CPU span around it (1 ms).
        assert!(!sync.add_sample(0, 0, 0.0, 2_000_000.0, 1_000_000));
        // End before begin.
        assert!(!sync.add_sample(0, 0, 10.0, 5.0, 1_000_000));
        // Submit returned before it was called.
        assert!(!sync.add_sample(100, 50, 0.0, 10.0, 1_000_000));
        assert_eq!(sync.rejected(), 3);
        assert!(sync.estimate().is_none());
    }
}
