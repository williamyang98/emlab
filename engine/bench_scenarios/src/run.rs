//! Running one scenario: optional warm-up runs, then timed repetitions, each checked against the
//! scenario's report and profiled as one session.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use ec_fdtd_scenarios::{ScenarioId, StopRule};
use gpu_common::{
    GpuContext,
    profiler::{self, ProfileBatch},
};
use sim_report::{MetricCheck, MetricStatus};

/// How often the collector drains the profiler while a run goes, so long runs never overflow its
/// buffers.
const COLLECT_EVERY: Duration = Duration::from_millis(25);
/// After a run, how long to keep collecting for timestamps still coming back.
const SETTLE_FOR: Duration = Duration::from_millis(150);
const SETTLE_LIMIT: Duration = Duration::from_secs(5);

/// What one repetition did.
#[derive(Clone, Debug)]
pub struct Rep {
    pub build_s: f64,
    pub run_s: f64,
    pub steps: usize,
    pub sim_time_s: f64,
    /// `false` if an energy-decay run gave up before the energy decayed.
    pub converged: bool,
    pub metrics: Vec<MetricCheck>,
}

impl Rep {
    pub fn passed(&self) -> bool {
        self.converged
            && !self.metrics.is_empty()
            && self.metrics.iter().all(|m| m.status == MetricStatus::Pass)
    }
}

/// One scenario's repetitions and the profile of its median one.
pub struct ScenarioRun {
    pub id: ScenarioId,
    pub stop: StopRule,
    /// Grid cells.
    pub cells: Option<[usize; 3]>,
    pub reps: Vec<Rep>,
    /// A build or run that panicked, with its message.
    pub error: Option<String>,
    /// The median repetition's profile (by run time), if profiling was on.
    pub profile: Option<ProfileBatch>,
}

impl ScenarioRun {
    pub fn passed(&self) -> bool {
        self.error.is_none() && !self.reps.is_empty() && self.reps.iter().all(Rep::passed)
    }

    /// Index of the median repetition by run time.
    pub fn median_index(&self) -> Option<usize> {
        let mut order: Vec<usize> = (0..self.reps.len()).collect();
        order.sort_by(|&a, &b| self.reps[a].run_s.total_cmp(&self.reps[b].run_s));
        order.get(order.len() / 2).copied()
    }

    pub fn median(&self) -> Option<&Rep> {
        self.median_index().map(|i| &self.reps[i])
    }
}

/// How to run each scenario.
#[derive(Clone, Copy, Debug)]
pub struct RunOptions {
    pub warmup: usize,
    pub reps: usize,
    /// Overrides every scenario's stop rule.
    pub stop: Option<StopRule>,
    pub profile: bool,
}

/// Drains the profiler on a background thread until stopped.
struct Collector {
    stop: Arc<AtomicBool>,
    handle: thread::JoinHandle<ProfileBatch>,
}

impl Collector {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("profiler collector".into())
            .spawn(move || {
                let mut batch = ProfileBatch::default();
                while !flag.load(Ordering::Relaxed) {
                    thread::sleep(COLLECT_EVERY);
                    append(&mut batch, profiler::collect());
                }
                batch
            })
            .expect("spawn the profiler collector");
        Self { stop, handle }
    }

    /// Stops collecting once no new GPU results have arrived for a while, and returns everything.
    fn finish(self, ctx: &GpuContext) -> ProfileBatch {
        self.stop.store(true, Ordering::Relaxed);
        let mut batch = self.handle.join().unwrap_or_default();
        let deadline = Instant::now() + SETTLE_LIMIT;
        let mut quiet_since = Instant::now();
        while Instant::now() < deadline && quiet_since.elapsed() < SETTLE_FOR {
            ctx.poll_once();
            thread::sleep(Duration::from_millis(5));
            let next = profiler::collect();
            if !next.submissions.is_empty() || !next.gpu_scopes.is_empty() {
                quiet_since = Instant::now();
            }
            append(&mut batch, next);
        }
        batch
    }
}

/// [`ProfileBatch::append`], keeping the names of threads that have since exited (such as an
/// earlier collector), which a later batch no longer lists.
fn append(batch: &mut ProfileBatch, later: ProfileBatch) {
    let mut lanes = std::mem::take(&mut batch.cpu_lanes);
    batch.append(later);
    lanes.retain(|l| batch.cpu_lanes.iter().all(|n| n.lane != l.lane));
    batch.cpu_lanes.extend(lanes);
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panicked".to_owned())
}

/// Builds and runs `id` once. With `profile`, the run (not the build) is one profiler session,
/// and the returned batch holds it.
fn run_once(
    ctx: &GpuContext,
    id: ScenarioId,
    stop: Option<StopRule>,
    profile: bool,
) -> Result<(Rep, StopRule, [usize; 3], Option<ProfileBatch>), String> {
    let build_start = Instant::now();
    let mut built = id
        .default_config()
        .build(ctx.clone())
        .map_err(|e| format!("build failed: {e}"))?;
    let build_s = build_start.elapsed().as_secs_f64();
    let rule = stop.unwrap_or(built.stop_rule);
    let size = built.sim.size();

    let collector = profile.then(|| {
        let _ = profiler::collect();
        Collector::start()
    });
    let session = profile.then(|| profiler::session(id.slug()));
    let run_start = Instant::now();
    let outcome = pollster::block_on(built.run(rule));
    built
        .sim
        .sync()
        .map_err(|e| format!("GPU sync failed: {e}"))?;
    let run_s = run_start.elapsed().as_secs_f64();
    drop(session);
    let batch = collector.map(|c| c.finish(ctx));

    let report = built.evaluate();
    let rep = Rep {
        build_s,
        run_s,
        steps: outcome.steps_run,
        sim_time_s: outcome.time_s,
        converged: outcome.converged(),
        metrics: report.metrics,
    };
    Ok((rep, rule, [size.x, size.y, size.z], batch))
}

/// Runs `id` as `options` say. A panic in a build or run ends the scenario with an error, not
/// the whole bench.
pub fn run_scenario(ctx: &GpuContext, id: ScenarioId, options: RunOptions) -> ScenarioRun {
    let mut out = ScenarioRun {
        id,
        stop: options
            .stop
            .unwrap_or_else(|| id.default_config().stop_rule()),
        cells: None,
        reps: Vec::new(),
        error: None,
        profile: None,
    };
    let mut profiles = Vec::new();
    for i in 0..options.warmup + options.reps.max(1) {
        let timed = i >= options.warmup;
        let profile = timed && options.profile;
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_once(ctx, id, options.stop, profile)
        }))
        .unwrap_or_else(|payload| Err(panic_message(payload.as_ref())));
        match result {
            Ok((rep, rule, cells, batch)) => {
                out.stop = rule;
                out.cells = Some(cells);
                if timed {
                    out.reps.push(rep);
                    profiles.push(batch);
                }
            }
            Err(e) => {
                out.error = Some(e);
                break;
            }
        }
    }
    if let Some(i) = out.median_index() {
        out.profile = profiles.swap_remove(i);
    }
    out
}
