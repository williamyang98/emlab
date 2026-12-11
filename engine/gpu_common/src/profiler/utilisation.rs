//! How busy each GPU was, why it sat idle, and how long CPU threads waited for it.
//!
//! Each device's busy time is the union of its submissions' GPU spans: the whole command buffer
//! where the device can write timestamps inside encoders, otherwise first pass start to last
//! pass end. Every idle stretch between two of them gets an [`IdleCause`]:
//!
//! - [`IdleCause::SyncStall`]: a CPU thread was already waiting for the GPU when it ran out of
//!   work, so the next commands came only after the wait. Queueing them before waiting would
//!   have kept the GPU busy.
//! - [`IdleCause::Queued`]: the next commands were already submitted. The GPU was doing work the
//!   profiler cannot see (another queue user, such as the UI renderer, or uploads) or starting it.
//! - [`IdleCause::Starved`]: nothing was queued and no thread was waiting: the CPU was busy with
//!   something else, or pacing itself (for example to the display).
//!
//! Only work submitted through a [`crate::GpuStream`] while profiling was on is seen.

use std::{collections::HashMap, sync::Arc};

use super::{CpuScopeRecord, ProfileBatch, WaitRecord};

/// Gaps shorter than this are timestamp noise, not idle time.
const MIN_GAP_NS: f64 = 1_000.0;
/// Scopes searched backwards from a wait for the ones enclosing it.
const MAX_CONTEXT_SCAN: usize = 20_000;

/// Why a GPU sat idle between two submissions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IdleCause {
    /// A CPU thread was waiting on the GPU when it ran dry.
    SyncStall,
    /// The next submission was already queued.
    Queued,
    /// Nothing was queued and nothing was waiting.
    Starved,
}

impl IdleCause {
    pub const ALL: [IdleCause; 3] = [IdleCause::SyncStall, IdleCause::Queued, IdleCause::Starved];

    pub fn label(self) -> &'static str {
        match self {
            IdleCause::SyncStall => "CPU waiting (sync stall)",
            IdleCause::Queued => "work queued (untimed or launch)",
            IdleCause::Starved => "no work queued",
        }
    }
}

/// The CPU wait an idle gap is blamed on, and where in the program it happened.
#[derive(Clone, Debug, PartialEq)]
pub struct WaitContext {
    pub wait: WaitRecord,
    pub lane_name: Arc<str>,
    /// The CPU scopes on the waiting thread that enclose the wait, outermost first.
    pub scopes: Vec<&'static str>,
}

/// One stretch of time a GPU had no work, on the CPU clock.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuIdleGap {
    pub device: u32,
    pub start_ns: f64,
    pub end_ns: f64,
    pub cause: IdleCause,
    /// The submission whose work ended the busy stretch before the gap, and the one that
    /// started the busy stretch after it.
    pub before: u64,
    pub after: u64,
    pub wait: Option<WaitContext>,
}

impl GpuIdleGap {
    pub fn duration_ns(&self) -> f64 {
        self.end_ns - self.start_ns
    }
}

/// One device's busy and idle time, on the CPU clock.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceUtilisation {
    pub device: u32,
    /// First GPU work start to last end, clipped to the range analysed.
    pub start_ns: f64,
    pub end_ns: f64,
    /// Time with a submission's work on the GPU.
    pub busy_ns: f64,
    /// Time inside timed passes; the rest of `busy_ns` went to barriers, copies and untimed
    /// passes.
    pub pass_ns: f64,
    /// Whether busy time came from whole-command-buffer timestamps. If not, a submission's
    /// copies before its first pass and after its last one count as idle.
    pub whole_command_buffers: bool,
    /// In time order.
    pub gaps: Vec<GpuIdleGap>,
    /// Busy stretches in time order, for drawing.
    pub busy: Vec<(f64, f64)>,
}

/// Total, count and longest idle time for one cause.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IdleTotals {
    pub total_ns: f64,
    pub count: usize,
    pub max_ns: f64,
}

impl DeviceUtilisation {
    pub fn measured_ns(&self) -> f64 {
        (self.end_ns - self.start_ns).max(0.0)
    }

    pub fn busy_fraction(&self) -> f64 {
        let measured = self.measured_ns();
        if measured > 0.0 {
            (self.busy_ns / measured).min(1.0)
        } else {
            0.0
        }
    }

    pub fn idle(&self, cause: IdleCause) -> IdleTotals {
        let mut totals = IdleTotals::default();
        for gap in self.gaps.iter().filter(|g| g.cause == cause) {
            let d = gap.duration_ns();
            totals.total_ns += d;
            totals.count += 1;
            totals.max_ns = totals.max_ns.max(d);
        }
        totals
    }
}

/// One CPU thread's instrumented and waiting time.
#[derive(Clone, Debug, PartialEq)]
pub struct LaneUtilisation {
    pub lane: u32,
    pub name: Arc<str>,
    /// Time inside top-level profile scopes.
    pub scoped_ns: f64,
    /// Time blocked in waits for the GPU. Overlapping waits count once.
    pub blocked_ns: f64,
    /// Time awaiting GPU results; the executor may have run other tasks on the thread.
    /// Overlapping waits, such as a join of several readbacks, count once.
    pub awaiting_ns: f64,
    /// Separate stretches of waiting: overlapping waits are one.
    pub waits: usize,
}

/// GPU busy and idle time per device, and CPU waiting time per thread.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Utilisation {
    /// The CPU-clock range analysed, if one was given.
    pub range: Option<(f64, f64)>,
    pub devices: Vec<DeviceUtilisation>,
    /// Threads that recorded scopes or waits, by lane id.
    pub lanes: Vec<LaneUtilisation>,
}

impl Utilisation {
    /// Analyses `batch`, clipped to `range` (CPU clock, nanoseconds) if given. GPU times are
    /// placed on the CPU clock with each device's latest offset estimate in `batch.clocks`;
    /// devices without one are left out.
    pub fn from_batch(batch: &ProfileBatch, range: Option<(f64, f64)>) -> Self {
        let lane_names: HashMap<u32, Arc<str>> = batch
            .cpu_lanes
            .iter()
            .map(|l| (l.lane, Arc::clone(&l.name)))
            .collect();
        let lane_name = |lane: u32| {
            lane_names
                .get(&lane)
                .cloned()
                .unwrap_or_else(|| Arc::from(format!("thread {lane}")))
        };
        let mut scopes_by_lane: HashMap<u32, Vec<&CpuScopeRecord>> = HashMap::new();
        for s in &batch.cpu_scopes {
            scopes_by_lane.entry(s.lane).or_default().push(s);
        }
        for scopes in scopes_by_lane.values_mut() {
            scopes.sort_by_key(|s| (s.start_ns, s.depth));
        }

        let mut devices: Vec<u32> = batch.submissions.iter().map(|s| s.device).collect();
        devices.sort_unstable();
        devices.dedup();
        let devices = devices
            .into_iter()
            .filter_map(|device| {
                let offset = batch
                    .clocks
                    .iter()
                    .rev()
                    .find(|c| c.device == device)
                    .and_then(|c| c.estimate)?
                    .offset_ns;
                Some(analyse_device(batch, device, offset, range, &|w| {
                    WaitContext {
                        wait: *w,
                        lane_name: lane_name(w.lane),
                        scopes: enclosing_scopes(scopes_by_lane.get(&w.lane), w),
                    }
                }))
            })
            .filter(|d| d.measured_ns() > 0.0)
            .collect();

        let clip = |a: f64, b: f64| match range {
            Some((lo, hi)) => (b.min(hi) - a.max(lo)).max(0.0),
            None => (b - a).max(0.0),
        };
        let mut lanes: HashMap<u32, LaneUtilisation> = HashMap::new();
        fn lane_entry(
            lanes: &mut HashMap<u32, LaneUtilisation>,
            lane: u32,
            name: impl FnOnce() -> Arc<str>,
        ) -> &mut LaneUtilisation {
            lanes.entry(lane).or_insert_with(|| LaneUtilisation {
                lane,
                name: name(),
                scoped_ns: 0.0,
                blocked_ns: 0.0,
                awaiting_ns: 0.0,
                waits: 0,
            })
        }
        for s in batch.cpu_scopes.iter().filter(|s| s.depth == 0) {
            lane_entry(&mut lanes, s.lane, || lane_name(s.lane)).scoped_ns +=
                clip(s.start_ns as f64, s.end_ns as f64);
        }
        // Waits overlapping on one thread (an awaited join of several readbacks, such as a vector
        // probe's three) are one stretch of waiting for that thread.
        let mut spans: HashMap<(u32, bool), Vec<(f64, f64)>> = HashMap::new();
        for w in &batch.waits {
            if range.is_some() && clip(w.start_ns as f64, w.end_ns as f64) <= 0.0 {
                continue;
            }
            spans
                .entry((w.lane, w.blocking))
                .or_default()
                .push((w.start_ns as f64, w.end_ns as f64));
        }
        for ((lane, blocking), spans) in spans {
            let merged = union(spans);
            let total: f64 = merged.iter().map(|&(a, b)| clip(a, b)).sum();
            let entry = lane_entry(&mut lanes, lane, || lane_name(lane));
            entry.waits += merged.len();
            if blocking {
                entry.blocked_ns += total;
            } else {
                entry.awaiting_ns += total;
            }
        }
        let mut lanes: Vec<LaneUtilisation> = lanes.into_values().collect();
        lanes.sort_by_key(|l| l.lane);

        Self {
            range,
            devices,
            lanes,
        }
    }

    /// Every device's gaps, longest first.
    pub fn worst_gaps(&self) -> Vec<&GpuIdleGap> {
        let mut gaps: Vec<&GpuIdleGap> = self.devices.iter().flat_map(|d| &d.gaps).collect();
        gaps.sort_by(|a, b| b.duration_ns().total_cmp(&a.duration_ns()));
        gaps
    }
}

/// A busy stretch: merged submission spans.
struct Busy {
    start: f64,
    end: f64,
    /// The submission that started it, and the one whose work ended last.
    first: u64,
    last: u64,
}

/// Sorts and merges intervals, returning the merged ones.
fn union(mut spans: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

fn clipped_total(spans: &[(f64, f64)], lo: f64, hi: f64) -> f64 {
    spans
        .iter()
        .map(|&(a, b)| (b.min(hi) - a.max(lo)).max(0.0))
        .sum()
}

fn analyse_device(
    batch: &ProfileBatch,
    device: u32,
    offset: f64,
    range: Option<(f64, f64)>,
    context: &dyn Fn(&WaitRecord) -> WaitContext,
) -> DeviceUtilisation {
    let subs: Vec<_> = batch
        .submissions
        .iter()
        .filter(|s| s.device == device)
        .collect();
    let whole_command_buffers = subs.iter().any(|s| s.gpu_cb_begin_ns.is_some());
    let mut spans: Vec<(f64, f64, &super::SubmissionRecord)> = subs
        .iter()
        .filter_map(|s| {
            let (a, b) = s.gpu_span_ns()?;
            Some((a + offset, b + offset, *s))
        })
        .collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut busy: Vec<Busy> = Vec::new();
    for &(a, b, sub) in &spans {
        match busy.last_mut() {
            Some(last) if a <= last.end => {
                if b > last.end {
                    last.end = b;
                    last.last = sub.id;
                }
            }
            _ => busy.push(Busy {
                start: a,
                end: b,
                first: sub.id,
                last: sub.id,
            }),
        }
    }

    let (mut start_ns, mut end_ns) = match (busy.first(), busy.last()) {
        (Some(f), Some(l)) => (f.start, l.end),
        _ => (0.0, 0.0),
    };
    if let Some((lo, hi)) = range {
        start_ns = start_ns.max(lo);
        end_ns = end_ns.min(hi);
    }
    let busy_spans: Vec<(f64, f64)> = busy.iter().map(|b| (b.start, b.end)).collect();
    let busy_ns = clipped_total(&busy_spans, start_ns, end_ns);
    let passes = union(
        batch
            .gpu_scopes
            .iter()
            .filter(|p| p.device == device)
            .map(|p| (p.gpu_begin_ns + offset, p.gpu_end_ns + offset))
            .collect(),
    );
    let pass_ns = clipped_total(&passes, start_ns, end_ns);

    let submitted: HashMap<u64, u64> = subs.iter().map(|s| (s.id, s.cpu_submitted_ns)).collect();
    let waits: Vec<&WaitRecord> = batch
        .waits
        .iter()
        .filter(|w| w.device.is_none_or(|d| d == device))
        .collect();

    let mut gaps = Vec::new();
    for pair in busy.windows(2) {
        let (prev, next) = (&pair[0], &pair[1]);
        let (a, b) = (prev.end.max(start_ns), next.start.min(end_ns));
        if b - a < MIN_GAP_NS {
            continue;
        }
        let queued = submitted
            .get(&next.first)
            .is_some_and(|&t| (t as f64) <= prev.end);
        // A wait that began before the GPU ran dry and was still going when it did. Prefer one
        // on the submission that just finished; otherwise the one covering most of the gap.
        let wait = if queued {
            None
        } else {
            waits
                .iter()
                .filter(|w| (w.start_ns as f64) <= prev.end && (w.end_ns as f64) >= prev.end)
                .max_by(|x, y| {
                    let score = |w: &WaitRecord| {
                        let linked = w.submission == Some(prev.last);
                        let overlap = (w.end_ns as f64).min(next.start) - prev.end;
                        (linked, overlap)
                    };
                    let (lx, ox) = score(x);
                    let (ly, oy) = score(y);
                    lx.cmp(&ly).then(ox.total_cmp(&oy))
                })
                .map(|w| context(w))
        };
        let cause = if queued {
            IdleCause::Queued
        } else if wait.is_some() {
            IdleCause::SyncStall
        } else {
            IdleCause::Starved
        };
        gaps.push(GpuIdleGap {
            device,
            start_ns: a,
            end_ns: b,
            cause,
            before: prev.last,
            after: next.first,
            wait,
        });
    }

    DeviceUtilisation {
        device,
        start_ns,
        end_ns,
        busy_ns,
        pass_ns,
        whole_command_buffers,
        gaps,
        busy: busy_spans,
    }
}

/// Names of the scopes on `scopes` (one thread's, sorted by start) that enclose `wait`,
/// outermost first.
fn enclosing_scopes(scopes: Option<&Vec<&CpuScopeRecord>>, wait: &WaitRecord) -> Vec<&'static str> {
    let Some(scopes) = scopes else {
        return Vec::new();
    };
    let end = scopes.partition_point(|s| s.start_ns <= wait.start_ns);
    let mut found: Vec<&CpuScopeRecord> = Vec::new();
    let mut shallowest = u16::MAX;
    for s in scopes[..end].iter().rev().take(MAX_CONTEXT_SCAN) {
        if s.depth < shallowest && s.end_ns >= wait.end_ns {
            found.push(s);
            shallowest = s.depth;
        }
        if s.depth == 0 {
            // Top-level scopes follow one another, so none before this one encloses the wait.
            break;
        }
    }
    found.iter().rev().map(|s| s.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiler::{ClockStatus, OffsetEstimate, SubmissionRecord};

    fn sub(id: u64, submitted: u64, gpu: (f64, f64)) -> SubmissionRecord {
        SubmissionRecord {
            device: 0,
            stream: Arc::from("s"),
            id,
            cpu_submit_ns: submitted.saturating_sub(100),
            cpu_submitted_ns: submitted,
            cpu_done_ns: gpu.1 as u64 + 1_000,
            gpu_begin_ns: Some(gpu.0),
            gpu_end_ns: Some(gpu.1),
            gpu_cb_begin_ns: None,
            gpu_cb_end_ns: None,
            timed_passes: 1,
        }
    }

    fn wait(lane: u32, submission: Option<u64>, start: u64, end: u64) -> WaitRecord {
        WaitRecord {
            lane,
            what: "GpuReadback::wait_blocking",
            blocking: true,
            device: Some(0),
            submission,
            start_ns: start,
            end_ns: end,
        }
    }

    fn batch(submissions: Vec<SubmissionRecord>, waits: Vec<WaitRecord>) -> ProfileBatch {
        ProfileBatch {
            submissions,
            waits,
            clocks: vec![ClockStatus {
                device: 0,
                timestamps_supported: true,
                timestamp_period_ns: 1.0,
                // GPU time 0 is CPU time 0, to keep the numbers readable.
                estimate: Some(OffsetEstimate {
                    offset_ns: 0.0,
                    lower_ns: 0.0,
                    upper_ns: 0.0,
                }),
                samples: 1,
                resets: 0,
                rejected: 0,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn waiting_on_the_last_work_is_a_sync_stall() {
        // Submission 0 runs 0..100 µs. The CPU waits on it from 10 µs to 105 µs, then submits
        // submission 1, which runs from 150 µs.
        let b = batch(
            vec![
                sub(0, 0, (0.0, 100_000.0)),
                sub(1, 150_000, (150_000.0, 250_000.0)),
            ],
            vec![wait(0, Some(0), 10_000, 105_000)],
        );
        let u = Utilisation::from_batch(&b, None);
        let d = &u.devices[0];
        assert_eq!(d.gaps.len(), 1);
        let gap = &d.gaps[0];
        assert_eq!(gap.cause, IdleCause::SyncStall);
        assert_eq!((gap.start_ns, gap.end_ns), (100_000.0, 150_000.0));
        assert_eq!(gap.wait.as_ref().unwrap().wait.submission, Some(0));
        assert_eq!(d.busy_ns, 200_000.0);
        assert!((d.busy_fraction() - 0.8).abs() < 1e-9);
        assert_eq!(u.lanes[0].blocked_ns, 95_000.0);
    }

    #[test]
    fn gaps_without_a_wait_are_starved_or_queued() {
        let b = batch(
            vec![
                sub(0, 0, (0.0, 100_000.0)),
                // Submitted after the GPU ran dry, nobody waiting: starved.
                sub(1, 140_000, (150_000.0, 200_000.0)),
                // Submitted while submission 1 still ran, yet started late: queued.
                sub(2, 190_000, (230_000.0, 260_000.0)),
            ],
            // A wait that began after the GPU ran dry does not explain the gap.
            vec![wait(0, Some(0), 120_000, 125_000)],
        );
        let u = Utilisation::from_batch(&b, None);
        let causes: Vec<_> = u.devices[0].gaps.iter().map(|g| g.cause).collect();
        assert_eq!(causes, [IdleCause::Starved, IdleCause::Queued]);
    }

    #[test]
    fn overlapping_submissions_merge_and_range_clips() {
        let b = batch(
            vec![
                sub(0, 0, (0.0, 100_000.0)),
                sub(1, 10, (50_000.0, 120_000.0)),
                sub(2, 200_000, (200_000.0, 300_000.0)),
            ],
            Vec::new(),
        );
        let u = Utilisation::from_batch(&b, Some((60_000.0, 250_000.0)));
        let d = &u.devices[0];
        assert_eq!((d.start_ns, d.end_ns), (60_000.0, 250_000.0));
        assert_eq!(d.busy_ns, 60_000.0 + 50_000.0);
        assert_eq!(d.gaps.len(), 1);
        assert_eq!((d.gaps[0].before, d.gaps[0].after), (1, 2));
    }

    #[test]
    fn overlapping_waits_count_once_per_thread() {
        let awaited = |start, end| WaitRecord {
            blocking: false,
            what: "await GpuReadback",
            ..wait(0, Some(0), start, end)
        };
        // Three readbacks awaited together, then one more.
        let b = batch(
            vec![sub(0, 0, (0.0, 100_000.0))],
            vec![
                awaited(10_000, 100_000),
                awaited(10_000, 100_000),
                awaited(10_500, 101_000),
                awaited(200_000, 210_000),
            ],
        );
        let lane = &Utilisation::from_batch(&b, None).lanes[0];
        assert_eq!(lane.waits, 2);
        assert_eq!(lane.awaiting_ns, 91_000.0 + 10_000.0);
    }

    #[test]
    fn wait_context_lists_enclosing_scopes() {
        let scope = |name, depth, start, end| CpuScopeRecord {
            lane: 0,
            name,
            depth,
            start_ns: start,
            end_ns: end,
        };
        let mut b = batch(
            vec![
                sub(0, 0, (0.0, 100_000.0)),
                sub(1, 150_000, (150_000.0, 200_000.0)),
            ],
            vec![wait(0, Some(0), 10_000, 105_000)],
        );
        b.cpu_scopes = vec![
            scope("frame", 0, 0, 1),
            scope("run", 0, 5, 300_000),
            scope("encode", 1, 6, 9_000),
            scope("Simulation::sync", 1, 9_500, 106_000),
        ];
        let u = Utilisation::from_batch(&b, None);
        let ctx = u.devices[0].gaps[0].wait.as_ref().unwrap();
        assert_eq!(ctx.scopes, ["run", "Simulation::sync"]);
    }
}
