//! Running one scenario: optional warm-up runs, then timed repetitions, each checked against the
//! scenario's report and profiled as one session.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    time::Instant,
};

use ec_fdtd_scenarios::{ScenarioId, StopRule};
use gpu_common::{
    GpuContext,
    memory::MemorySnapshot,
    profiler::{self, ProfileBatch, Recorder},
};
use sim_report::{MetricCheck, MetricStatus};

/// The memory of one repetition, not counting what the program held before it.
#[derive(Clone, Debug)]
pub struct RepMemory {
    /// The most CPU memory at once while building.
    pub build_peak_bytes: u64,
    /// The most CPU memory at once while running. Includes the profiler's records, if it was on.
    pub run_peak_bytes: u64,
    /// CPU memory still held by the simulation at the end of the run.
    pub cpu_bytes: u64,
    /// Everything at the end of the run, before the simulation is dropped. The peaks by scope are
    /// those of the run.
    pub end: MemorySnapshot,
}

/// What one repetition did.
#[derive(Clone, Debug)]
pub struct Rep {
    pub build_s: f64,
    pub run_s: f64,
    pub steps: usize,
    pub sim_time_s: f64,
    /// `false` if an energy-decay run gave up before the energy decayed.
    pub converged: bool,
    pub memory: RepMemory,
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
    mem_track::reset_peaks();
    let before = mem_track::live_bytes();
    let build_start = Instant::now();
    let mut built = id
        .default_config()
        .build(ctx.clone())
        .map_err(|e| format!("build failed: {e}"))?;
    let build_s = build_start.elapsed().as_secs_f64();
    let rule = stop.unwrap_or(built.stop_rule);
    let size = built.sim.size();
    let build_peak = mem_track::peak_bytes();
    mem_track::reset_peaks();

    let recorder = profile.then(Recorder::start);
    let session = profile.then(|| profiler::session(id.slug()));
    let run_start = Instant::now();
    let outcome = pollster::block_on(built.run(rule));
    built
        .sim
        .sync()
        .map_err(|e| format!("GPU sync failed: {e}"))?;
    let run_s = run_start.elapsed().as_secs_f64();
    drop(session);
    let end = MemorySnapshot::take();
    let memory = RepMemory {
        build_peak_bytes: build_peak.saturating_sub(before),
        run_peak_bytes: end.cpu_peak_bytes.saturating_sub(before),
        cpu_bytes: end.cpu_bytes.saturating_sub(before),
        end,
    };
    let batch = recorder.map(Recorder::finish);

    let report = built.evaluate();
    let rep = Rep {
        build_s,
        run_s,
        steps: outcome.steps_run,
        sim_time_s: outcome.time_s,
        converged: outcome.converged(),
        memory,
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
