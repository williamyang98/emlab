//! When a job ran in a Web Worker, and what it did when: the worker's side of the profiler.
//!
//! @design(web_workers#profiling-the-jobs)

use scope::timing::{self, ScopeRecord};
use serde::{Deserialize, Serialize};

/// Sent with the result of a job. All times are on the worker's clock.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct JobTimes {
    /// When that clock was at 0, on a clock that is the same for the page and all workers (milliseconds).
    pub origin_ms: f64,
    pub start_ns: u64,
    pub end_ns: u64,
    /// If the page was recording.
    scopes: Vec<TimedScope>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TimedScope {
    name: String,
    depth: u16,
    start_ns: u64,
    end_ns: u64,
}

impl JobTimes {
    /// Runs `job`, and records its scopes if `is_recording`.
    pub fn of<T>(origin_ms: f64, is_recording: bool, job: impl FnOnce() -> T) -> (T, Self) {
        timing::set_enabled(is_recording);
        let start_ns = timing::now_ns();
        let result = job();
        let end_ns = timing::now_ns();
        timing::set_enabled(false);
        let scope = |s: ScopeRecord| TimedScope {
            name: s.name.to_owned(),
            depth: s.depth,
            start_ns: s.start_ns,
            end_ns: s.end_ns,
        };
        // Recording is on for all threads, but only this one ran the job
        let lane = timing::current_lane();
        let own = timing::collect().scopes.into_iter().filter(|s| Some(s.lane) == lane);
        let scopes = own.map(scope).collect();
        (result, Self { origin_ms, start_ns, end_ns, scopes })
    }

    /// Records the scopes on a lane of the name `lane`, on the page's clock. `origin_ms` is that of the page, and
    /// `between_ns` when it sent the job and got the result.
    pub fn record(&self, lane: &str, origin_ms: f64, between_ns: [u64; 2]) {
        let offset = self.offset_ns(origin_ms, between_ns);
        let there = |ns: u64| u64::try_from(ns as i64 + offset).unwrap_or(0);
        let scopes = self.scopes.iter().map(|s| ScopeRecord {
            lane: 0,
            name: timing::static_name(&s.name),
            depth: s.depth,
            start_ns: there(s.start_ns),
            end_ns: there(s.end_ns),
        });
        timing::record_elsewhere(lane, scopes);
    }

    /// From the worker's clock to the page's. The clocks can be a little apart, as each origin is rounded or the
    /// computer's time was set in between, but a job ran after it was sent and before its result came.
    fn offset_ns(&self, origin_ms: f64, [sent, received]: [u64; 2]) -> i64 {
        let offset = (1e6 * (self.origin_ms - origin_ms)) as i64;
        let earliest = sent as i64 - self.start_ns as i64;
        let latest = received as i64 - self.end_ns as i64;
        offset.min(latest).max(earliest)
    }

    pub fn ran_s(&self) -> f64 {
        1e-9 * self.end_ns.saturating_sub(self.start_ns) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(origin_ms: f64, start_ns: u64, end_ns: u64) -> JobTimes {
        JobTimes { origin_ms, start_ns, end_ns, scopes: Vec::new() }
    }

    #[test]
    fn a_job_is_placed_between_sending_it_and_its_result() {
        // The worker's clock started 2 ms after the page's
        let job = at(1002.0, 1_000_000, 4_000_000);
        assert_eq!(job.offset_ns(1000.0, [2_500_000, 7_000_000]), 2_000_000);
        // That would be before it was sent, or after its result came
        assert_eq!(job.offset_ns(1000.0, [3_500_000, 7_000_000]), 2_500_000);
        assert_eq!(job.offset_ns(1000.0, [2_000_000, 5_500_000]), 1_500_000);
    }

    /// The only test here that records, as that is on or off for the whole program.
    #[test]
    fn scopes_get_to_the_page_with_their_steps() {
        let ((), times) = JobTimes::of(5.0, true, || {
            scope::scope!("a job");
            scope::scope!("a step of it");
        });
        let sent = crate::copy_through_bytes(&times).unwrap();
        assert_eq!(sent, times);
        sent.record("worker of this test", 5.0, [0, u64::MAX >> 1]);

        let page = timing::collect();
        let lane = page.lanes.iter().find(|l| &*l.name == "worker of this test").unwrap().lane;
        let scopes: Vec<_> = page.scopes.iter().filter(|s| s.lane == lane).collect();
        let steps: Vec<_> = scopes.iter().map(|s| (s.name, s.depth)).collect();
        assert_eq!(steps, [("a step of it", 1), ("a job", 0)]);
        assert!(scopes.iter().all(|s| s.start_ns >= times.start_ns && s.end_ns <= times.end_ns));

        let ((), times) = JobTimes::of(5.0, false, || {
            scope::scope!("not recorded");
        });
        assert_eq!(times.scopes, []);
    }
}
