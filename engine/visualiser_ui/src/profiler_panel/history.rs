//! A rolling window of profiler records, with GPU times placed on the CPU clock.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::Arc,
};

use gpu_common::profiler::{
    ClockStatus, CpuScopeRecord, DroppedCounts, GpuScopeRecord, ProfileBatch, SubmissionRecord,
};

/// Records older than this (behind the newest one) are forgotten.
pub const DEFAULT_RETENTION_NS: u64 = 10_000_000_000;
/// At most this many scopes of each kind are kept, whatever their age.
const MAX_RECORDS: usize = 400_000;

/// What the panel has collected: CPU scopes per thread, GPU passes and submissions per stream,
/// and the newest clock status per device.
#[derive(Default)]
pub struct ProfileHistory {
    pub cpu: VecDeque<CpuScopeRecord>,
    pub gpu: VecDeque<GpuScopeRecord>,
    pub submissions: VecDeque<SubmissionRecord>,
    pub lane_names: BTreeMap<u32, Arc<str>>,
    pub clocks: HashMap<u32, ClockStatus>,
    pub dropped: DroppedCounts,
    retention_ns: u64,
    latest_ns: Option<f64>,
}

impl ProfileHistory {
    pub fn new(retention_ns: u64) -> Self {
        Self {
            retention_ns,
            ..Default::default()
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.retention_ns);
    }

    pub fn is_empty(&self) -> bool {
        self.cpu.is_empty() && self.gpu.is_empty() && self.submissions.is_empty()
    }

    pub fn append(&mut self, batch: ProfileBatch) {
        for lane in batch.cpu_lanes {
            self.lane_names.insert(lane.lane, lane.name);
        }
        for clock in batch.clocks {
            self.clocks.insert(clock.device, clock);
        }
        for t in batch.cpu_scopes.iter().map(|s| s.end_ns as f64).chain(
            batch.submissions.iter().map(|s| s.cpu_done_ns as f64),
        ) {
            self.latest_ns = max_opt(self.latest_ns, t);
        }
        self.cpu.extend(batch.cpu_scopes);
        self.gpu.extend(batch.gpu_scopes);
        self.submissions.extend(batch.submissions);
        let d = &mut self.dropped;
        d.cpu_scopes += batch.dropped.cpu_scopes;
        d.gpu_passes += batch.dropped.gpu_passes;
        d.submissions += batch.dropped.submissions;
        d.failed_readbacks += batch.dropped.failed_readbacks;
        self.trim();
    }

    /// Drops records that ended more than the retention before the newest record.
    fn trim(&mut self) {
        let Some(latest) = self.latest_ns() else {
            return;
        };
        let cutoff = latest - self.retention_ns as f64;
        // CPU scopes arrive as they end, so the oldest ends are at the front.
        while self.cpu.front().is_some_and(|s| (s.end_ns as f64) < cutoff)
            || self.cpu.len() > MAX_RECORDS
        {
            self.cpu.pop_front();
        }
        while self
            .submissions
            .front()
            .is_some_and(|s| (s.cpu_done_ns as f64) < cutoff)
        {
            self.submissions.pop_front();
        }
        while let Some(front) = self.gpu.front() {
            let old = self.gpu_span(front).is_some_and(|(_, end)| end < cutoff);
            if old || self.gpu.len() > MAX_RECORDS {
                self.gpu.pop_front();
            } else {
                break;
            }
        }
    }

    /// The device's newest clock offset, `cpu_ns = gpu_ns + offset`.
    pub fn offset_ns(&self, device: u32) -> Option<f64> {
        self.clocks
            .get(&device)
            .and_then(|c| c.estimate)
            .map(|e| e.offset_ns)
    }

    /// A GPU pass on the CPU clock, with the device's newest offset so every pass shares one
    /// estimate.
    pub fn gpu_span(&self, s: &GpuScopeRecord) -> Option<(f64, f64)> {
        let offset = self.offset_ns(s.device)?;
        Some((s.gpu_begin_ns + offset, s.gpu_end_ns + offset))
    }

    /// When a submission's first pass started on the GPU, on the CPU clock.
    pub fn gpu_start(&self, s: &SubmissionRecord) -> Option<f64> {
        Some(s.gpu_begin_ns? + self.offset_ns(s.device)?)
    }

    /// The newest time anything was recorded, on the CPU clock.
    pub fn latest_ns(&self) -> Option<f64> {
        self.latest_ns
    }

    /// The oldest time still recorded, on the CPU clock.
    pub fn earliest_ns(&self) -> Option<f64> {
        let cpu = self.cpu.iter().map(|s| s.start_ns as f64).fold(None, min_opt);
        let subs = self
            .submissions
            .front()
            .map(|s| s.cpu_submit_ns as f64);
        [cpu, subs].into_iter().fold(None, |a, b| min_opt(a, b?))
    }

    /// `(device, stream)` of every GPU lane, in a stable order.
    pub fn gpu_lanes(&self) -> Vec<(u32, Arc<str>)> {
        let mut lanes: Vec<(u32, Arc<str>)> = Vec::new();
        for s in &self.submissions {
            if !lanes.iter().any(|(d, n)| *d == s.device && *n == s.stream) {
                lanes.push((s.device, Arc::clone(&s.stream)));
            }
        }
        lanes.sort();
        lanes
    }

    /// The records that overlap `range` (CPU-clock nanoseconds), as one batch.
    pub fn window(&self, range: (f64, f64)) -> ProfileBatch {
        let (t0, t1) = range;
        let overlaps = |a: f64, b: f64| b >= t0 && a <= t1;
        ProfileBatch {
            cpu_lanes: Vec::new(),
            cpu_scopes: self
                .cpu
                .iter()
                .filter(|s| overlaps(s.start_ns as f64, s.end_ns as f64))
                .copied()
                .collect(),
            gpu_scopes: self
                .gpu
                .iter()
                .filter(|s| self.gpu_span(s).is_some_and(|(a, b)| overlaps(a, b)))
                .cloned()
                .collect(),
            submissions: self
                .submissions
                .iter()
                .filter(|s| overlaps(s.cpu_submit_ns as f64, s.cpu_done_ns as f64))
                .cloned()
                .collect(),
            clocks: self.clocks.values().cloned().collect(),
            dropped: self.dropped,
        }
    }
}

fn max_opt(a: Option<f64>, b: f64) -> Option<f64> {
    Some(a.map_or(b, |a| a.max(b)))
}

fn min_opt(a: Option<f64>, b: f64) -> Option<f64> {
    Some(a.map_or(b, |a| a.min(b)))
}

/// One CPU scope placed in its thread's call tree: its index in the slice and its parents' names.
pub struct NestedScope<'a> {
    pub scope: &'a CpuScopeRecord,
    /// Names from the outermost scope down to this one's parent.
    pub parents: Vec<&'static str>,
}

/// Rebuilds each thread's call tree from scopes' start and end times. Scopes are nested when
/// one lies inside another on the same thread; `depth` is not trusted, as guards can be moved.
pub fn nest(scopes: &[CpuScopeRecord]) -> Vec<NestedScope<'_>> {
    let mut by_lane: BTreeMap<u32, Vec<&CpuScopeRecord>> = BTreeMap::new();
    for s in scopes {
        by_lane.entry(s.lane).or_default().push(s);
    }
    let mut out = Vec::with_capacity(scopes.len());
    for (_, mut lane) in by_lane {
        // Outer scopes first: earlier start, then longer.
        lane.sort_by(|a, b| a.start_ns.cmp(&b.start_ns).then(b.end_ns.cmp(&a.end_ns)));
        let mut stack: Vec<&CpuScopeRecord> = Vec::new();
        for s in lane {
            while stack.last().is_some_and(|top| top.end_ns < s.end_ns || top.end_ns <= s.start_ns) {
                stack.pop();
            }
            out.push(NestedScope {
                scope: s,
                parents: stack.iter().map(|p| p.name).collect(),
            });
            stack.push(s);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(lane: u32, name: &'static str, start: u64, end: u64) -> CpuScopeRecord {
        CpuScopeRecord {
            lane,
            name,
            depth: 0,
            start_ns: start,
            end_ns: end,
        }
    }

    #[test]
    fn nest_rebuilds_call_trees_per_thread() {
        let scopes = [
            cpu(0, "inner", 20, 30),
            cpu(0, "outer", 10, 100),
            cpu(0, "second", 40, 60),
            cpu(0, "leaf", 45, 50),
            cpu(0, "after", 120, 130),
            cpu(1, "other", 15, 25),
        ];
        let nested = nest(&scopes);
        let parents = |name: &str| {
            nested
                .iter()
                .find(|n| n.scope.name == name)
                .unwrap()
                .parents
                .clone()
        };
        assert_eq!(parents("outer"), Vec::<&str>::new());
        assert_eq!(parents("inner"), vec!["outer"]);
        assert_eq!(parents("second"), vec!["outer"]);
        assert_eq!(parents("leaf"), vec!["outer", "second"]);
        assert_eq!(parents("after"), Vec::<&str>::new());
        assert_eq!(parents("other"), Vec::<&str>::new());
    }

    #[test]
    fn old_records_are_trimmed() {
        let mut history = ProfileHistory::new(1_000);
        history.append(ProfileBatch {
            cpu_scopes: vec![cpu(0, "old", 0, 100), cpu(0, "new", 900, 2_000)],
            ..Default::default()
        });
        let names: Vec<_> = history.cpu.iter().map(|s| s.name).collect();
        assert_eq!(names, ["new"]);
        assert_eq!(history.latest_ns(), Some(2_000.0));
    }
}
