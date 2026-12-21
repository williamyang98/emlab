//! Running one scenario: optional warm-up runs, then timed repetitions, each checked against the
//! scenario's report and profiled as one session.

use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    time::Instant,
};

use ec_fdtd_scenarios::{ScenarioId, StopRule};
use electrostatic_2d_scenarios::Scenario2dId;
use gpu_common::{
    GpuContext,
    memory::{MemoryKind, MemorySample, MemorySnapshot},
    profiler::{self, ProfileBatch, Recorder},
};
use mem_track::ScopeUsage;
use sim_report::{MetricCheck, MetricStatus};

/// Cumulative CPU allocations made by one scope during a phase (including freed blocks).
#[derive(Clone, Debug, Default)]
pub struct ScopeChurn {
    pub scope: String,
    pub location: Option<String>,
    pub bytes: u64,
    pub allocations: u64,
}

/// Cumulative CPU allocation churn during one phase (excluding profiler/memory-tracking overhead).
#[derive(Clone, Debug, Default)]
pub struct PhaseChurn {
    pub bytes: u64,
    pub allocations: u64,
    /// Per-scope churn, largest `bytes` first.
    pub by_scope: Vec<ScopeChurn>,
}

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
    /// Highest GPU memory observed across build, sampled run timeline, and end of run.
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

/// Whether `scope_path` belongs to the profiler or memory tracker itself rather than the solver.
pub fn is_overhead_scope(scope_path: &str) -> bool {
    scope_path.starts_with("profiler::")
        || scope_path.starts_with("mem_track::")
        || scope_path.starts_with("MemorySnapshot::")
}

fn source_line(file: &str, line: u32) -> String {
    let file = file.replace('\\', "/");
    let file = file
        .strip_prefix("engine/")
        .or_else(|| Some(file.rsplit_once("/engine/")?.1))
        .unwrap_or(&file);
    format!("{file}:{line}")
}

/// Diffs two `mem_track::snapshot()` readings to measure cumulative allocations made in between,
/// excluding profiler and memory-tracking overhead scopes.
fn phase_churn(before: &[ScopeUsage], after: &[ScopeUsage]) -> PhaseChurn {
    let prev: HashMap<scope::ScopeId, (u64, u64)> = before
        .iter()
        .map(|u| (u.scope, (u.total_bytes, u.total_allocations)))
        .collect();
    let mut total_bytes = 0u64;
    let mut total_allocations = 0u64;
    let mut by_scope = Vec::new();
    for u in after {
        let (b0, a0) = prev.get(&u.scope).copied().unwrap_or((0, 0));
        let bytes = u.total_bytes.saturating_sub(b0);
        let allocations = u.total_allocations.saturating_sub(a0);
        if bytes == 0 && allocations == 0 {
            continue;
        }
        let path = scope::path(u.scope);
        if is_overhead_scope(&path) {
            continue;
        }
        total_bytes += bytes;
        total_allocations += allocations;
        by_scope.push(ScopeChurn {
            scope: path,
            location: scope::info(u.scope)
                .location
                .map(|l| source_line(l.file(), l.line())),
            bytes,
            allocations,
        });
    }
    by_scope.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(b.allocations.cmp(&a.allocations)));
    PhaseChurn {
        bytes: total_bytes,
        allocations: total_allocations,
        by_scope,
    }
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

/// Which solver scenario a benchmark run targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchTarget {
    Fdtd3d(ScenarioId),
    Electrostatic2d(Scenario2dId),
}

impl BenchTarget {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.slug(),
            Self::Electrostatic2d(id) => id.slug(),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.label(),
            Self::Electrostatic2d(id) => id.title(),
        }
    }

    pub fn namespace(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.namespace(),
            Self::Electrostatic2d(id) => id.category().slug(),
        }
    }

    pub fn solver(self) -> &'static str {
        match self {
            Self::Fdtd3d(_) => "ec_fdtd_3d",
            Self::Electrostatic2d(_) => "electrostatic_2d",
        }
    }

    pub fn is_2d(self) -> bool {
        matches!(self, Self::Electrostatic2d(_))
    }
}

/// One scenario's repetitions and the profile of its median one.
pub struct ScenarioRun {
    pub target: BenchTarget,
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

struct OnceResult {
    rep: Rep,
    rule: StopRule,
    cells: [usize; 3],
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
) -> Result<OnceResult, String> {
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
    let sampled_gpu_peak = batch
        .as_ref()
        .and_then(|b| b.memory_samples.iter().map(|s| s.gpu_bytes).max());
    let gpu_peak_bytes = [build_end.gpu_bytes, end.gpu_bytes, sampled_gpu_peak]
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
    Ok(OnceResult {
        rep,
        rule,
        cells: [size.x, size.y, size.z],
        before_cpu_bytes,
        before_gpu_bytes,
        batch,
        build_batch,
    })
}

/// Runs `id` as `options` say. A panic in a build or run ends the scenario with an error, not
/// the whole bench.
pub fn run_scenario(ctx: &GpuContext, id: ScenarioId, options: RunOptions) -> ScenarioRun {
    let mut out = ScenarioRun {
        target: BenchTarget::Fdtd3d(id),
        stop: Some(
            options
                .stop
                .unwrap_or_else(|| id.default_config().stop_rule()),
        ),
        cells: None,
        nodes: None,
        reps: Vec::new(),
        retention: None,
        error: None,
        profile: None,
        build_profile: None,
    };
    let mut profiles = Vec::new();
    let mut build_profiles = Vec::new();
    let mut timed_before: Vec<(u64, u64)> = Vec::new();
    for i in 0..options.warmup + options.reps.max(1) {
        let timed = i >= options.warmup;
        let profile = timed && options.profile;
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_once(ctx, id, options.stop, profile, options.profile_build)
        }))
        .unwrap_or_else(|payload| Err(panic_message(payload.as_ref())));
        match result {
            Ok(once) => {
                out.stop = Some(once.rule);
                out.cells = Some(once.cells);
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

struct OnceResult2d {
    rep: Rep,
    cells: [usize; 3],
    nodes: usize,
    before_cpu_bytes: u64,
    batch: Option<ProfileBatch>,
    build_batch: Option<ProfileBatch>,
}

fn run_once_2d(
    id: Scenario2dId,
    profile: bool,
    profile_build: bool,
) -> Result<OnceResult2d, String> {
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
    let built = id.build().map_err(|e| format!("build failed: {e}"))?;
    let build_s = build_start.elapsed().as_secs_f64();
    drop(build_session);
    let build_batch = build_recorder.map(Recorder::finish);

    let [nx, ny] = built.grid_dims();
    let nodes = built.num_nodes();
    let build_peak = mem_track::peak_bytes();
    let after_build_cpu = mem_track::snapshot();
    let build_churn = phase_churn(&before_cpu, &after_build_cpu);
    let build_end = MemorySnapshot::take();
    mem_track::reset_peaks();
    let before_run_cpu = mem_track::snapshot();

    let recorder = profile.then(Recorder::start);
    let session = profile.then(|| profiler::session(id.slug()));
    let run_start = Instant::now();
    let outcome = built.run_sync().map_err(|e| format!("solve failed: {e}"))?;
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
    let memory = RepMemory {
        build_peak_bytes: build_peak.saturating_sub(before),
        run_peak_bytes: end.cpu_peak_bytes.saturating_sub(before),
        cpu_bytes: end.cpu_bytes.saturating_sub(before),
        profiler_cpu_bytes,
        profiler_cpu_peak_bytes,
        build_end,
        gpu_peak_bytes: None,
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
        metrics: outcome.report.metrics,
    };
    Ok(OnceResult2d {
        rep,
        cells: [nx, ny, 1],
        nodes,
        before_cpu_bytes,
        batch,
        build_batch,
    })
}

/// Runs a 2D electrostatic scenario (CPU-only, no GPU required).
pub fn run_scenario_2d(id: Scenario2dId, options: RunOptions) -> ScenarioRun {
    let mut out = ScenarioRun {
        target: BenchTarget::Electrostatic2d(id),
        stop: None,
        cells: None,
        nodes: None,
        reps: Vec::new(),
        retention: None,
        error: None,
        profile: None,
        build_profile: None,
    };
    let mut profiles = Vec::new();
    let mut build_profiles = Vec::new();
    let mut timed_before: Vec<u64> = Vec::new();
    for i in 0..options.warmup + options.reps.max(1) {
        let timed = i >= options.warmup;
        let profile = timed && options.profile;
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_once_2d(id, profile, options.profile_build)
        }))
        .unwrap_or_else(|payload| Err(panic_message(payload.as_ref())));
        match result {
            Ok(once) => {
                out.cells = Some(once.cells);
                out.nodes = Some(once.nodes);
                if timed {
                    timed_before.push(once.before_cpu_bytes);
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
            cpu_delta_bytes: last as i64 - first as i64,
            gpu_delta_bytes: 0,
        });
    }
    if let Some(i) = out.median_index() {
        out.profile = profiles.swap_remove(i);
        out.build_profile = build_profiles.swap_remove(i);
    }
    out
}
