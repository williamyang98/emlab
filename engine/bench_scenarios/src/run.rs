//! Running one scenario: optional warm-up runs, then timed repetitions, each checked against the
//! scenario's report and profiled as one session. A scenario of the job pool also runs on one thread, to compare.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    time::Instant,
};

use bench_common::parallel::Timeline;
pub use bench_common::memory::{PhaseChurn, ScopeChurn, is_overhead_scope, phase_churn};
use board_scenarios::BoardScenarioId;
use ec_fdtd_scenarios::{ScenarioId, StopRule};
use electrostatic_2d_scenarios::Scenario2dId;
use gpu_common::{
    GpuContext,
    memory::{MemoryKind, MemorySample, MemorySnapshot},
    profiler::{self, ProfileBatch, Recorder},
};
use sim_report::{MetricCheck, MetricStatus};
use test_catalog::{TestId, pool::PoolScenarioId};

/// The memory of one repetition, not counting what the program held before it.
#[derive(Clone, Debug)]
pub struct RepMemory {
    /// The most CPU memory at once while building.
    pub build_peak_bytes: u64,
    /// The most CPU memory at once while running. Includes the profiler's records, if it was on.
    pub run_peak_bytes: u64,
    /// CPU memory still held by the simulation at the end of the run.
    pub cpu_bytes: u64,
    /// Live CPU bytes held by profiler/tracking scopes at the end of the run.
    pub profiler_cpu_bytes: u64,
    /// Peak CPU bytes held by profiler/tracking scopes during the run.
    pub profiler_cpu_peak_bytes: u64,
    /// Snapshot right after `build()`, before run peaks are reset.
    pub build_end: MemorySnapshot,
    /// Highest GPU memory seen while building (if that is timed apart), in the profiler's samples of the run and at its
    /// end. `None` if that would miss what the run frees again.
    pub gpu_peak_bytes: Option<u64>,
    /// Cumulative solver CPU allocation churn during `build()`.
    pub build_churn: PhaseChurn,
    /// Cumulative solver CPU allocation churn during `run()`.
    pub run_churn: PhaseChurn,
    /// Everything at the end of the run, before the simulation is dropped. The peaks by scope are
    /// those of the run.
    pub end: MemorySnapshot,
}

/// Memory retained across timed repetitions (last rep's pre-build level minus first rep's).
#[derive(Clone, Copy, Debug)]
pub struct RepRetention {
    pub reps: usize,
    pub cpu_delta_bytes: i64,
    pub gpu_delta_bytes: i64,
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

/// A scenario of the job pool on one thread.
#[derive(Clone, Debug)]
pub struct AloneRun {
    pub run_s: f64,
    /// If profiling was on.
    pub timeline: Option<Timeline>,
}

/// One scenario's repetitions and the profile of its median one.
pub struct ScenarioRun {
    pub target: TestId,
    pub stop: Option<StopRule>,
    /// Grid cells (`[nx, ny, nz]` for 3D, `[nx, ny, 1]` for 2D).
    pub cells: Option<[usize; 3]>,
    /// Grid nodes / degrees of freedom (for 2D electrostatic scenarios).
    pub nodes: Option<usize>,
    pub reps: Vec<Rep>,
    /// Memory retained across timed repetitions, when `reps.len() >= 2`.
    pub retention: Option<RepRetention>,
    /// A build or run that panicked, with its message.
    pub error: Option<String>,
    /// The median repetition's run profile (by run time), if profiling was on.
    pub profile: Option<ProfileBatch>,
    /// The median repetition's build profile, if `--profile-build` was on.
    pub build_profile: Option<ProfileBatch>,
    /// Only of a scenario of the job pool.
    pub alone: Option<AloneRun>,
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
    pub profile_build: bool,
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panicked".to_owned())
}

struct Once {
    rep: Rep,
    stop: Option<StopRule>,
    cells: Option<[usize; 3]>,
    nodes: Option<usize>,
    before_cpu_bytes: u64,
    before_gpu_bytes: u64,
    batch: Option<ProfileBatch>,
    build_batch: Option<ProfileBatch>,
}

/// Builds and runs `id` once. With `profile`, the run (not the build) is one profiler session,
/// and the returned batch holds it. With `profile_build`, the build gets its own session too.
fn run_once(
    ctx: &GpuContext,
    id: ScenarioId,
    stop: Option<StopRule>,
    profile: bool,
    profile_build: bool,
) -> Result<Once, String> {
    ctx.poll_once();
    mem_track::reset_peaks();
    let before_cpu = mem_track::snapshot();
    // Exclude profiler/tracking scopes (such as earlier reps' ProfileBatches kept by
    // `run_scenario`) so cross-rep retention measures only solver/program memory.
    let before_cpu_bytes: u64 = before_cpu
        .iter()
        .filter(|u| !is_overhead_scope(&scope::path(u.scope)))
        .map(|u| u.live_bytes)
        .sum();
    let before_gpu_bytes = MemorySample::now().gpu_bytes;
    let before = mem_track::live_bytes();

    let build_recorder = (profile && profile_build).then(Recorder::start);
    let build_session = (profile && profile_build).then(|| profiler::session("build"));
    let build_start = Instant::now();
    let mut built = id
        .default_config()
        .build(ctx.clone())
        .map_err(|e| format!("build failed: {e}"))?;
    let build_s = build_start.elapsed().as_secs_f64();
    drop(build_session);
    let build_batch = build_recorder.map(Recorder::finish);

    let rule = stop.unwrap_or(built.stop_rule);
    let size = built.sim.size();
    let build_peak = mem_track::peak_bytes();
    let after_build_cpu = mem_track::snapshot();
    let build_churn = phase_churn(&before_cpu, &after_build_cpu);
    let build_end = MemorySnapshot::take();
    mem_track::reset_peaks();
    let before_run_cpu = mem_track::snapshot();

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
    let after_run_cpu = mem_track::snapshot();
    let batch = recorder.map(Recorder::finish);
    let run_churn = phase_churn(&before_run_cpu, &after_run_cpu);
    let (profiler_cpu_bytes, profiler_cpu_peak_bytes) = end
        .rows
        .iter()
        .filter(|r| r.kind == MemoryKind::Cpu && is_overhead_scope(&r.scope))
        .fold((0u64, 0u64), |(live, peak), r| {
            (live + r.bytes, peak + r.peak_bytes.unwrap_or(r.bytes))
        });
    let gpu_peak_bytes = [build_end.gpu_bytes, end.gpu_bytes, sampled_gpu_peak(batch.as_ref())]
        .into_iter()
        .flatten()
        .max();
    let memory = RepMemory {
        build_peak_bytes: build_peak.saturating_sub(before),
        run_peak_bytes: end.cpu_peak_bytes.saturating_sub(before),
        cpu_bytes: end.cpu_bytes.saturating_sub(before),
        profiler_cpu_bytes,
        profiler_cpu_peak_bytes,
        build_end,
        gpu_peak_bytes,
        build_churn,
        run_churn,
        end,
    };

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
    Ok(Once {
        rep,
        stop: Some(rule),
        cells: Some([size.x, size.y, size.z]),
        nodes: None,
        before_cpu_bytes,
        before_gpu_bytes,
        batch,
        build_batch,
    })
}

/// Runs `once` as often as `options` say, with whether to profile it. A panic in a build or run ends the scenario
/// with an error, not the whole bench.
fn repeat(
    target: TestId,
    stop: Option<StopRule>,
    options: RunOptions,
    mut once: impl FnMut(bool) -> Result<Once, String>,
) -> ScenarioRun {
    let mut out = ScenarioRun {
        target,
        stop,
        cells: None,
        nodes: None,
        reps: Vec::new(),
        retention: None,
        error: None,
        profile: None,
        build_profile: None,
        alone: None,
    };
    let mut profiles = Vec::new();
    let mut build_profiles = Vec::new();
    let mut timed_before: Vec<(u64, u64)> = Vec::new();
    for i in 0..options.warmup + options.reps.max(1) {
        let timed = i >= options.warmup;
        let result = catch_unwind(AssertUnwindSafe(|| once(timed && options.profile)))
            .unwrap_or_else(|payload| Err(panic_message(payload.as_ref())));
        match result {
            Ok(once) => {
                out.stop = once.stop;
                out.cells = once.cells;
                out.nodes = once.nodes;
                if timed {
                    timed_before.push((once.before_cpu_bytes, once.before_gpu_bytes));
                    out.reps.push(once.rep);
                    profiles.push(once.batch);
                    build_profiles.push(once.build_batch);
                }
            }
            Err(e) => {
                out.error = Some(e);
                break;
            }
        }
    }
    if timed_before.len() >= 2 {
        let first = timed_before[0];
        let last = timed_before[timed_before.len() - 1];
        out.retention = Some(RepRetention {
            reps: timed_before.len(),
            cpu_delta_bytes: last.0 as i64 - first.0 as i64,
            gpu_delta_bytes: last.1 as i64 - first.1 as i64,
        });
    }
    if let Some(i) = out.median_index() {
        out.profile = profiles.swap_remove(i);
        out.build_profile = build_profiles.swap_remove(i);
    }
    out
}

/// Runs `id` as `options` say.
pub fn run_scenario(ctx: &GpuContext, id: ScenarioId, options: RunOptions) -> ScenarioRun {
    let stop = options
        .stop
        .unwrap_or_else(|| id.default_config().stop_rule());
    repeat(TestId::Fdtd3d(id), Some(stop), options, |profile| {
        run_once(ctx, id, options.stop, profile, options.profile_build)
    })
}

/// `None` without the profiler, or if the run didn't use the GPU.
fn sampled_gpu_peak(batch: Option<&ProfileBatch>) -> Option<u64> {
    batch?.memory_samples.iter().map(|s| s.gpu_bytes).max().filter(|&bytes| bytes > 0)
}

/// Builds and runs something once that makes its own simulation, or needs no GPU. [`Once::rep`] has no metrics yet.
fn measure_on_cpu<B, O>(
    slug: &str,
    profile: bool,
    profile_build: bool,
    build: impl FnOnce() -> Result<B, String>,
    run: impl FnOnce(B) -> Result<O, String>,
) -> Result<(O, Once), String> {
    mem_track::reset_peaks();
    let before_cpu = mem_track::snapshot();
    let before_cpu_bytes: u64 = before_cpu
        .iter()
        .filter(|u| !is_overhead_scope(&scope::path(u.scope)))
        .map(|u| u.live_bytes)
        .sum();
    let before = mem_track::live_bytes();

    let build_recorder = (profile && profile_build).then(Recorder::start);
    let build_session = (profile && profile_build).then(|| profiler::session("build"));
    let build_start = Instant::now();
    let built = build().map_err(|e| format!("build failed: {e}"))?;
    let build_s = build_start.elapsed().as_secs_f64();
    drop(build_session);
    let build_batch = build_recorder.map(Recorder::finish);

    let build_peak = mem_track::peak_bytes();
    let after_build_cpu = mem_track::snapshot();
    let build_churn = phase_churn(&before_cpu, &after_build_cpu);
    let build_end = MemorySnapshot::take();
    mem_track::reset_peaks();
    let before_run_cpu = mem_track::snapshot();

    let recorder = profile.then(Recorder::start);
    let session = profile.then(|| profiler::session(slug));
    let run_start = Instant::now();
    let outcome = run(built).map_err(|e| format!("solve failed: {e}"))?;
    let run_s = run_start.elapsed().as_secs_f64();
    drop(session);
    let end = MemorySnapshot::take();
    let after_run_cpu = mem_track::snapshot();
    let batch = recorder.map(Recorder::finish);
    let run_churn = phase_churn(&before_run_cpu, &after_run_cpu);
    let (profiler_cpu_bytes, profiler_cpu_peak_bytes) = end
        .rows
        .iter()
        .filter(|r| r.kind == MemoryKind::Cpu && is_overhead_scope(&r.scope))
        .fold((0u64, 0u64), |(live, peak), r| {
            (live + r.bytes, peak + r.peak_bytes.unwrap_or(r.bytes))
        });
    // A via or a trace on a board frees its 3D simulation before the run ends, so only the samples have it
    let gpu_peak_bytes = sampled_gpu_peak(batch.as_ref()).map(|peak| peak.max(end.gpu_bytes.unwrap_or(0)));
    let memory = RepMemory {
        build_peak_bytes: build_peak.saturating_sub(before),
        run_peak_bytes: end.cpu_peak_bytes.saturating_sub(before),
        cpu_bytes: end.cpu_bytes.saturating_sub(before),
        profiler_cpu_bytes,
        profiler_cpu_peak_bytes,
        build_end,
        gpu_peak_bytes,
        build_churn,
        run_churn,
        end,
    };

    let rep = Rep {
        build_s,
        run_s,
        steps: 1,
        sim_time_s: 0.0,
        converged: true,
        memory,
        metrics: Vec::new(),
    };
    let once = Once {
        rep,
        stop: None,
        cells: None,
        nodes: None,
        before_cpu_bytes,
        before_gpu_bytes: 0,
        batch,
        build_batch,
    };
    Ok((outcome, once))
}

/// Runs a 2D electrostatic scenario (CPU-only, no GPU required).
pub fn run_scenario_2d(id: Scenario2dId, options: RunOptions) -> ScenarioRun {
    repeat(TestId::Electrostatic2d(id), None, options, |profile| {
        let ((dims, nodes, outcome), mut once) = measure_on_cpu(
            id.slug(),
            profile,
            options.profile_build,
            || id.build(),
            |built| Ok((built.grid_dims(), built.num_nodes(), built.run_sync()?)),
        )?;
        once.cells = Some([dims[0], dims[1], 1]);
        once.nodes = Some(nodes);
        once.rep.metrics = outcome.report.metrics;
        Ok(once)
    })
}

/// Runs a via or a trace on a board. It builds what it needs as it goes, so building counts as running in the profile
/// and the memory, but not in the times.
pub fn run_scenario_board(ctx: Option<&GpuContext>, id: BoardScenarioId, options: RunOptions) -> ScenarioRun {
    let target = TestId::Board(id);
    repeat(target, None, options, |profile| {
        via_design::forget_solutions();
        let (result, mut once) =
            measure_on_cpu(id.slug(), profile, options.profile_build, || Ok(()), |()| target.run(ctx))?;
        once.cells = result.cells;
        once.rep.build_s = result.build_s;
        once.rep.run_s = result.run_s;
        once.rep.steps = result.steps.unwrap_or(1);
        once.rep.metrics = result.report.metrics;
        Ok(once)
    })
}

/// Runs a scenario on the job pool, and before that on this thread alone, to compare. It passes if both have the same
/// result.
pub fn run_scenario_pool(id: PoolScenarioId, options: RunOptions) -> ScenarioRun {
    /// Runs on one thread are repeated up to this long, so that the last one doesn't count what only the first does.
    const ALONE_S: f64 = 1.0;
    let target = TestId::Pool(id);
    let run_alone = || {
        let built = id.build()?;
        let started = Instant::now();
        loop {
            id.forget();
            let recorder = options.profile.then(Recorder::start);
            let session = options.profile.then(|| profiler::session(id.slug()));
            let start = Instant::now();
            let result = built.run_here()?;
            let run_s = start.elapsed().as_secs_f64();
            drop(session);
            let timeline = recorder.map(|recorder| Timeline::from_batch(&recorder.finish()));
            if started.elapsed().as_secs_f64() > ALONE_S {
                return Ok((result, AloneRun { run_s, timeline }));
            }
        }
    };
    let alone = catch_unwind(AssertUnwindSafe(run_alone)).unwrap_or_else(|payload| Err(panic_message(payload.as_ref())));
    let (expected, alone) = match alone {
        Ok((expected, alone)) => (expected, alone),
        Err(e) => {
            let mut out = repeat(target, None, options, |_| Err("not run".to_owned()));
            out.error = Some(format!("on one thread: {e}"));
            return out;
        }
    };
    let mut out = repeat(target, None, options, |profile| {
        id.forget();
        let ((result, _), mut once) = measure_on_cpu(
            id.slug(),
            profile,
            options.profile_build,
            || id.build(),
            // Dropping the board isn't part of the run
            |built| Ok((built.run_in_pool()?, built)),
        )?;
        once.rep.metrics = vec![result.compare(&expected)];
        Ok(once)
    });
    out.alone = Some(alone);
    out
}
