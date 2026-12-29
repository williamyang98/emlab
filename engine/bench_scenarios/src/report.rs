//! Results as JSON (for scripts, diffs and baselines) and as a Markdown digest rendered from that
//! JSON (for people and agents), so a saved baseline reads back exactly as a fresh run does.
//!
//! The digest does the arithmetic so a reader doesn't have to: times per step (runs of one
//! scenario can stop after different step counts), a bottleneck verdict per scenario, baseline /
//! now / change side by side, changes inside the run-to-run noise marked `~`, and CPU scopes as a
//! call tree with self times, so nested scopes are not counted once per level.

use std::fmt::Write as _;

use ec_fdtd_scenarios::StopRule;
use gpu_common::{
    memory::{MemoryKind, byte_change_label, byte_label},
    profiler::{IdleCause, ProfileBatch, ProfileSummary, ScopeStats},
};
use serde_json::{Value, json};
use sim_report::MetricStatus;
use test_catalog::TestId;

use crate::{
    parallel::{self, Alone, Timeline, parallel_json, parallel_markdown},
    run::{RepMemory, RepRetention, ScenarioRun, is_overhead_scope},
    tree::{cpu_tree, cpu_tree_by, tree_json},
};

pub use bench_common::fmt::fmt_s;
pub use bench_common::history::SCHEMA;
/// Name of all threads of the job pool together, in the call tree.
const WORKERS: &str = "workers";
/// Longest sync stalls listed per device.
const STALLS: usize = 3;
/// Largest holders of memory listed per scenario.
const MEMORY_ROWS: usize = 12;
/// Largest build-peak and run-churn scopes listed per scenario.
const PHASE_MEMORY_ROWS: usize = 8;
/// CPU call paths under this share of the run are folded into "(n other scopes)".
const TREE_MIN_SHARE: f64 = 0.01;
/// Timed passes at least this share of the run make a scenario GPU-bound.
const GPU_BOUND: f64 = 0.85;
/// Changes smaller than this are noise: with repetitions, or a single run.
const NOISE_REPEATED: f64 = 0.03;
/// The same for memory: the profiler's records make the peak of a run vary by a few percent.
const NOISE_MEMORY: f64 = 0.05;
/// What the voltages and currents of a cell need. With less than that at the end, the run has freed its simulation.
const FIELD_BYTES_PER_CELL: f64 = 24.0;
/// Minimum cross-repetition memory growth flagged as a retention warning.
const RETENTION_WARN_BYTES: i64 = 64 << 10;
/// The matrix library keeps a buffer of this size on each thread that has factorised a large matrix, so the memory
/// grows until every worker of the job pool has one.
const WORKER_BUFFER_BYTES: i64 = 4 << 20;
/// Single runs of short, submit-bound scenarios vary by up to about this much from run to run
/// with the same code (measured on the microstrip lines), so only larger changes are flagged.
const NOISE_SINGLE: f64 = 0.25;

fn stop_json(stop: StopRule) -> Value {
    match stop {
        StopRule::RecommendedSteps => json!({"kind": "recommended_steps"}),
        StopRule::Steps(steps) => json!({"kind": "steps", "steps": steps}),
        StopRule::EnergyDecay {
            decay_db,
            max_time_s,
        } => json!({"kind": "energy_decay", "decay_db": decay_db, "max_time_s": max_time_s}),
    }
}

fn stop_text(stop: &Value) -> String {
    match stop["kind"].as_str() {
        Some("steps") => format!("{} steps", stop["steps"]),
        Some("energy_decay") => format!(
            "energy {} dB below peak (max {})",
            stop["decay_db"],
            fmt_s(stop["max_time_s"].as_f64().unwrap_or(0.0))
        ),
        _ => "recommended steps".to_owned(),
    }
}

fn status(s: MetricStatus) -> &'static str {
    match s {
        MetricStatus::Pass => "pass",
        MetricStatus::Fail => "fail",
        MetricStatus::Pending => "pending",
    }
}

fn cause_key(c: IdleCause) -> &'static str {
    match c {
        IdleCause::SyncStall => "sync_stall",
        IdleCause::Queued => "queued",
        IdleCause::Starved => "starved",
    }
}

/// A pass label without the `:compute_pass` suffix every kernel pass carries.
fn pass_name(label: &str) -> String {
    label.replace(":compute_pass", "")
}

fn passes_json(passes: &[ScopeStats], steps: usize) -> Value {
    let total: f64 = passes.iter().map(|s| s.total_ns).sum();
    passes
        .iter()
        .map(|s| {
            json!({
                "stream": s.stream,
                "name": pass_name(&s.name),
                "count": s.count,
                "per_step": s.count as f64 / steps.max(1) as f64,
                "total_s": s.total_ns * 1e-9,
                "share": if total > 0.0 { s.total_ns / total } else { 0.0 },
                "mean_us": s.mean_ns * 1e-3,
                "p95_us": s.p95_ns * 1e-3,
            })
        })
        .collect()
}

fn profile_json(
    summary: &ProfileSummary,
    batch: &ProfileBatch,
    wall_ns: f64,
    steps: usize,
    trace: Option<&str>,
    parallel: Value,
) -> Value {
    let gpu: Vec<Value> = summary
        .utilisation
        .devices
        .iter()
        .map(|d| {
            let measured = d.measured_ns();
            let share = |ns: f64| if measured > 0.0 { ns / measured } else { 0.0 };
            let idle: serde_json::Map<String, Value> = IdleCause::ALL
                .iter()
                .map(|&c| {
                    let t = d.idle(c);
                    let v = json!({
                        "total_s": t.total_ns * 1e-9,
                        "share": share(t.total_ns),
                        "count": t.count,
                        "max_s": t.max_ns * 1e-9,
                    });
                    (cause_key(c).to_owned(), v)
                })
                .collect();
            let mut stalls: Vec<_> = d
                .gaps
                .iter()
                .filter(|g| g.cause == IdleCause::SyncStall)
                .collect();
            stalls.sort_by(|a, b| b.duration_ns().total_cmp(&a.duration_ns()));
            let stalls: Vec<Value> = stalls
                .into_iter()
                .take(STALLS)
                .map(|g| {
                    let w = g.wait.as_ref();
                    json!({
                        "duration_s": g.duration_ns() * 1e-9,
                        "waited_in": w.map(|w| w.wait.what),
                        "thread": w.map(|w| w.lane_name.to_string()),
                        "call_path": w.map(|w| w.scopes.join(" > ")),
                    })
                })
                .collect();
            json!({
                "device": d.device,
                "measured_s": measured * 1e-9,
                "busy_share": d.busy_fraction(),
                "in_passes_share_of_busy": if d.busy_ns > 0.0 { d.pass_ns / d.busy_ns } else { 0.0 },
                "in_passes_share": share(d.pass_ns),
                "between_passes_share": share((d.busy_ns - d.pass_ns).max(0.0)),
                "whole_command_buffers": d.whole_command_buffers,
                "idle": idle,
                "longest_sync_stalls": stalls,
            })
        })
        .collect();
    let is_worker = |name: &str| parallel.is_object() && parallel::is_worker(name);
    let tree = if parallel.is_object() {
        // All workers as one, relative to what they did together
        let nodes = cpu_tree_by(batch, |name| if is_worker(name) { WORKERS.to_owned() } else { name.to_owned() });
        let (workers, others): (Vec<_>, Vec<_>) = nodes.into_iter().partition(|node| node.lane == WORKERS);
        let work_ns = parallel["work_s"].as_f64().unwrap_or(0.0) * 1e9;
        let trees = [tree_json(&others, wall_ns, TREE_MIN_SHARE), tree_json(&workers, work_ns, TREE_MIN_SHARE)];
        trees.iter().filter_map(Value::as_array).flatten().cloned().collect()
    } else {
        tree_json(&cpu_tree(batch), wall_ns, TREE_MIN_SHARE)
    };
    let threads: Vec<Value> = summary
        .utilisation
        .lanes
        .iter()
        .filter(|l| !is_worker(&l.name))
        .map(|l| {
            json!({
                "name": l.name.to_string(),
                "scoped_s": l.scoped_ns * 1e-9,
                "blocked_s": l.blocked_ns * 1e-9,
                "awaiting_s": l.awaiting_ns * 1e-9,
                "wait_stretches": l.waits,
            })
        })
        .collect();
    let p50 = |s: &Option<ScopeStats>| s.as_ref().map(|s| s.p50_ns * 1e-3);
    let subs = &summary.submissions;
    let d = summary.dropped;
    json!({
        "gpu": gpu,
        "cpu_threads": threads,
        "gpu_passes": passes_json(&summary.gpu, steps),
        "cpu_tree": tree,
        "parallel": parallel,
        "submissions": {
            "count": subs.count,
            "per_1000_steps": subs.count as f64 * 1000.0 / steps.max(1) as f64,
            "submit_call_p50_us": p50(&subs.submit_call),
            "queue_wait_p50_us": p50(&subs.queue_wait),
            "gpu_span_p50_us": p50(&subs.gpu_span),
            "completion_latency_p50_us": p50(&subs.completion_latency),
        },
        "dropped": {
            "cpu_scopes": d.cpu_scopes,
            "gpu_passes": d.gpu_passes,
            "submissions": d.submissions,
            "failed_readbacks": d.failed_readbacks,
        },
        "trace": trace,
    })
}

/// What limits a run, from its first GPU's time: GPU-bound if timed passes fill most of it,
/// otherwise the biggest loss. Shares are of the measured run.
fn verdict(gpu: &Value) -> Value {
    let get = |v: &Value| v.as_f64().unwrap_or(0.0);
    let passes = get(&gpu["in_passes_share"]);
    if passes >= GPU_BOUND {
        return json!({
            "kind": "gpu",
            "share": passes,
            "text": format!(
                "GPU-bound: timed passes fill {} of the run, so faster kernels are what's left",
                pct(Some(passes))
            ),
        });
    }
    let losses = [
        (
            "sync",
            get(&gpu["idle"]["sync_stall"]["share"]),
            "sync-bound: the GPU sat idle {} of the run while the CPU waited on it; queue the next work before waiting",
        ),
        (
            "pass_gaps",
            get(&gpu["between_passes_share"]),
            "pass-gap-bound: {} of the run is GPU time between passes inside command buffers (barriers and dispatch overhead); fewer or fused passes would help",
        ),
        (
            "submit",
            get(&gpu["idle"]["starved"]["share"]),
            "submit-bound: the GPU sat idle {} of the run with nothing queued and nothing waiting; the CPU isn't feeding it fast enough",
        ),
        (
            "queue",
            get(&gpu["idle"]["queued"]["share"]),
            "queue-bound: the GPU sat idle {} of the run with work already queued (untimed work or launch latency)",
        ),
    ];
    let (kind, share, text) = losses
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("four losses");
    json!({"kind": kind, "share": share, "text": text.replace("{}", &pct(Some(share)))})
}

/// What the GPU holds at the end, and the peak if that is clearly more.
fn gpu_memory(m: &Value) -> Option<String> {
    let end = m["gpu_bytes"].as_u64();
    let peak = m["gpu_peak_bytes"].as_u64();
    let peak = peak.filter(|&peak| peak as f64 > (1.0 + NOISE_MEMORY) * end.unwrap_or(0) as f64);
    match (end, peak) {
        (Some(end), Some(peak)) => Some(format!("{} (peak {})", byte_label(end), byte_label(peak))),
        (None, Some(peak)) => Some(format!("peak {}", byte_label(peak))),
        (end, None) => end.map(byte_label),
    }
}

fn memory_json(
    m: &RepMemory,
    retention: Option<RepRetention>,
    cells: usize,
    steps: usize,
) -> Value {
    let lines = m.end.by_line().rows;
    let lines = lines.iter().filter(|r| r.kind == MemoryKind::Cpu);
    let cpu_lines = lines.take(MEMORY_ROWS).map(|r| {
        json!({
            "scope": r.scope,
            "function": r.label,
            "location": r.location,
            "stack": r.stack.as_deref().map(|s| s.lines().collect::<Vec<_>>()),
            "bytes": r.bytes,
        })
    });
    let mut build_cpu: Vec<_> = m
        .build_end
        .rows
        .iter()
        .filter(|r| r.kind == MemoryKind::Cpu && !is_overhead_scope(&r.scope))
        .collect();
    build_cpu.sort_by_key(|r| std::cmp::Reverse(r.peak_bytes.unwrap_or(r.bytes)));
    let build_largest: Vec<Value> = build_cpu
        .into_iter()
        .take(PHASE_MEMORY_ROWS)
        .map(|r| {
            json!({
                "scope": r.scope,
                "location": r.location,
                "peak_bytes": r.peak_bytes.unwrap_or(r.bytes),
                "live_bytes": r.bytes,
                "allocations": r.allocations,
            })
        })
        .collect();
    let steps_f = steps.max(1) as f64;
    let run_churn_top: Vec<Value> = m
        .run_churn
        .by_scope
        .iter()
        .take(PHASE_MEMORY_ROWS)
        .map(|c| {
            json!({
                "scope": c.scope,
                "location": c.location,
                "bytes": c.bytes,
                "allocations": c.allocations,
                "bytes_per_step": c.bytes as f64 / steps_f,
                "allocations_per_step": c.allocations as f64 / steps_f,
            })
        })
        .collect();
    let gpu_bytes_per_cell = (cells > 0)
        .then(|| m.end.gpu_bytes.map(|b| b as f64 / cells as f64))
        .flatten()
        .filter(|&bytes| bytes >= FIELD_BYTES_PER_CELL);
    json!({
        "cpu_lines": (!m.end.cpu_lines.is_empty()).then(|| cpu_lines.collect::<Vec<_>>()),
        "cpu_build_peak_bytes": m.build_peak_bytes,
        "cpu_run_peak_bytes": m.run_peak_bytes,
        "cpu_bytes": m.cpu_bytes,
        "profiler_cpu_bytes": m.profiler_cpu_bytes,
        "profiler_cpu_peak_bytes": m.profiler_cpu_peak_bytes,
        "gpu_build_bytes": m.build_end.gpu_bytes,
        "gpu_peak_bytes": m.gpu_peak_bytes,
        "gpu_bytes": m.end.gpu_bytes,
        "gpu_reserved_bytes": m.end.gpu_reserved_bytes,
        "gpu_bytes_per_cell": gpu_bytes_per_cell,
        "retention": retention.map(|r| json!({
            "reps": r.reps,
            "cpu_delta_bytes": r.cpu_delta_bytes,
            "gpu_delta_bytes": r.gpu_delta_bytes,
        })),
        "largest": m.end.rows.iter().take(MEMORY_ROWS).map(|r| json!({
            "kind": r.kind.as_str().to_lowercase(),
            "scope": r.scope,
            "label": r.label,
            "location": r.location,
            "bytes": r.bytes,
            "allocations": r.allocations,
            "run_peak_bytes": r.peak_bytes,
        })).collect::<Vec<_>>(),
        "build_largest": build_largest,
        "build_churn": {
            "bytes": m.build_churn.bytes,
            "allocations": m.build_churn.allocations,
        },
        "run_churn": {
            "bytes": m.run_churn.bytes,
            "allocations": m.run_churn.allocations,
            "bytes_per_step": m.run_churn.bytes as f64 / steps_f,
            "allocations_per_step": m.run_churn.allocations as f64 / steps_f,
            "top": run_churn_top,
        },
    })
}

/// One scenario's result. `batch` is the median repetition's run profile, `trace` the file it was
/// written to; `build_batch` and `build_trace` are the build phase's, when `--profile-build` was on.
pub fn scenario_json(
    run: &ScenarioRun,
    batch: Option<&ProfileBatch>,
    trace: Option<&str>,
    build_batch: Option<&ProfileBatch>,
    build_trace: Option<&str>,
) -> Value {
    let target = run.target;
    let mut v = json!({
        "slug": target.slug(),
        "label": target.title(),
        "namespace": target.namespace(),
        "solver": target.solver().name(),
        "passed": run.passed(),
        "error": run.error,
        "stop": run.stop.map(stop_json),
        "grid": run.cells,
        "nodes": run.nodes,
    });
    let Some(median) = run.median() else {
        return v;
    };
    let cells = run.cells.map_or(0, |[x, y, z]| x * y * z);
    let runs: Vec<f64> = run.reps.iter().map(|r| r.run_s).collect();
    let min = runs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = runs.iter().copied().fold(0.0, f64::max);
    let steps_per_s = median.steps as f64 / median.run_s.max(1e-12);
    let profile = batch.map(|b| {
        let summary = b.summary();
        let parallel = match (target, &run.alone) {
            (TestId::Pool(_), Some(alone)) => {
                let alone = Alone { run_s: alone.run_s, timeline: alone.timeline.as_ref() };
                let workers = job_pool::status().max_workers;
                parallel_json(&Timeline::from_batch(b), Some(alone), workers, num_cpus::get_physical())
            }
            _ => Value::Null,
        };
        profile_json(&summary, b, median.run_s * 1e9, median.steps, trace, parallel)
    });
    let build_profile = build_batch.map(|b| {
        let summary = b.summary();
        profile_json(&summary, b, median.build_s * 1e9, 1, build_trace, Value::Null)
    });
    let verdict = profile
        .as_ref()
        .and_then(|p| match &p["parallel"]["verdict"] {
            Value::Null => p["gpu"].as_array()?.first().map(verdict),
            parallel => Some(parallel.clone()),
        });
    let kdof_per_s = run
        .nodes
        .map(|n| (n as f64 * 1e-3) / median.run_s.max(1e-12));
    let fields = json!({
        "cells": cells,
        "steps": median.steps,
        "sim_time_s": median.sim_time_s,
        "converged": run.reps.iter().all(|r| r.converged),
        "build_s": median.build_s,
        "run_s": {"median": median.run_s, "min": min, "max": max, "reps": runs},
        "us_per_step": median.run_s * 1e6 / median.steps.max(1) as f64,
        "steps_per_s": steps_per_s,
        "mcell_updates_per_s": steps_per_s * cells as f64 * 1e-6,
        "kdof_per_s": kdof_per_s,
        "workers": matches!(target, TestId::Pool(_)).then(|| job_pool::status().max_workers),
        "alone_s": run.alone.as_ref().map(|alone| alone.run_s),
        "verdict": verdict,
        "memory": memory_json(&median.memory, run.retention, cells, median.steps),
        "metrics": median.metrics.iter().map(|m| json!({
            "name": m.name,
            "measured": m.measured,
            "expected": m.expected,
            "error": m.error,
            "status": status(m.status),
        })).collect::<Vec<_>>(),
        "profile": profile,
        "build_profile": build_profile,
    });
    if let (Value::Object(v), Value::Object(f)) = (&mut v, fields) {
        v.extend(f);
    }
    v
}

fn pct(x: Option<f64>) -> String {
    x.map_or_else(|| "–".to_owned(), |x| format!("{:.1}%", x * 100.0))
}

fn f(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn dash() -> String {
    "–".to_owned()
}

/// The baseline's entry for `slug`.
fn baseline_entry<'a>(baseline: Option<&'a Value>, slug: &str) -> Option<&'a Value> {
    baseline?["scenarios"]
        .as_array()?
        .iter()
        .find(|s| s["slug"] == slug)
}

/// Run time per step; older results only have the run time and steps.
fn us_per_step(s: &Value) -> Option<f64> {
    f(&s["us_per_step"]).or_else(|| {
        let steps = s["steps"].as_u64().filter(|&n| n > 0)? as f64;
        Some(f(&s["run_s"]["median"])? * 1e6 / steps)
    })
}

/// How far apart a scenario's repetitions were, relative to their median; `None` for one run.
fn spread(s: &Value) -> Option<f64> {
    let r = &s["run_s"];
    if r["reps"].as_array()?.len() < 2 {
        return None;
    }
    Some((f(&r["max"])? - f(&r["min"])?) / f(&r["median"])?)
}

/// The change from `base` to `now` that counts as more than noise.
fn noise(now: &Value, base: &Value) -> f64 {
    match (spread(now), spread(base)) {
        (Some(a), Some(b)) => a.max(b).max(NOISE_REPEATED),
        (Some(a), None) | (None, Some(a)) => a.max(NOISE_SINGLE),
        (None, None) => NOISE_SINGLE,
    }
}

/// `then → now` as a relative change, `~`-prefixed if it is under `noise`.
fn change(now: f64, then: f64, noise: f64) -> String {
    if then == 0.0 {
        return dash();
    }
    let rel = now / then - 1.0;
    let text = format!("{:+.1}%", rel * 100.0);
    if rel.abs() < noise {
        format!("~{text}")
    } else {
        text
    }
}

/// A change in a share (of the run), in percentage points.
fn change_points(now: Option<f64>, then: Option<f64>) -> String {
    match (now, then) {
        (Some(n), Some(t)) => format!("{:+.1} pt", (n - t) * 100.0),
        _ => dash(),
    }
}

/// Time-per-step change against the baseline, noting changes that make runs incomparable.
fn vs_baseline(s: &Value, base: Option<&Value>) -> String {
    let Some(base) = base else {
        return dash();
    };
    let (Some(now), Some(then)) = (us_per_step(s), us_per_step(base)) else {
        return dash();
    };
    let mut out = change(now, then, noise(s, base));
    if s["steps"] != base["steps"] {
        let _ = write!(out, " (steps {} → {})", base["steps"], s["steps"]);
    }
    if s["passed"] != base["passed"] {
        out.push_str(if s["passed"] == true {
            " (now passes)"
        } else {
            " (now fails)"
        });
    }
    out
}

fn first_gpu(s: &Value) -> Option<&Value> {
    s["profile"]["gpu"].as_array()?.first()
}

fn verdict_short(s: &Value) -> String {
    let v = &s["verdict"];
    match (v["kind"].as_str(), f(&v["share"])) {
        (Some("gpu"), Some(x)) => format!("GPU {}", pct(Some(x))),
        (Some("sync"), Some(x)) => format!("sync stalls {}", pct(Some(x))),
        (Some("pass_gaps"), Some(x)) => format!("pass gaps {}", pct(Some(x))),
        (Some("submit"), Some(x)) => format!("submit {}", pct(Some(x))),
        (Some("queue"), Some(x)) => format!("queued {}", pct(Some(x))),
        (Some("chain"), Some(x)) => format!("long jobs {}", pct(Some(x))),
        (Some("work"), Some(x)) => format!("work {}", pct(Some(x))),
        (Some("caller"), Some(x)) => format!("no jobs {}", pct(Some(x))),
        (Some("later_jobs"), Some(x)) => format!("jobs wait {}", pct(Some(x))),
        (Some("nothing_left"), Some(x)) => format!("last jobs {}", pct(Some(x))),
        _ => dash(),
    }
}

/// The digest: a header, a table of every scenario, the failures, then each scenario's profile
/// unless `brief`.
pub fn markdown(results: &Value, baseline: Option<&Value>, brief: bool) -> String {
    let mut out = String::new();
    let scenarios = results["scenarios"].as_array().cloned().unwrap_or_default();
    let _ = writeln!(
        out,
        "# bench_scenarios: {}/{} passed\n",
        results["passed"],
        scenarios.len()
    );
    let a = &results["adapter"];
    let o = &results["options"];
    let git = &results["git"];
    let adapter_str = if a.is_null() {
        "CPU-only (no GPU)".to_owned()
    } else {
        format!(
            "{} ({}, {})",
            a["name"].as_str().unwrap_or("unknown adapter"),
            a["backend"].as_str().unwrap_or("?"),
            a["driver"]
                .as_str()
                .filter(|d| !d.is_empty())
                .unwrap_or("unknown driver"),
        )
    };
    let _ = writeln!(
        out,
        "Run {}{} · {}\n\n{} build · {} · commit {}{} · {} timed rep(s), {} warm-up · GPU timestamps {}",
        results["run"]["id"].as_str().unwrap_or("?"),
        results["run"]["description"]
            .as_str()
            .map_or(String::new(), |d| format!(": {d}")),
        results["run"]["started"].as_str().unwrap_or("?"),
        results["build"].as_str().unwrap_or("?"),
        adapter_str,
        git["commit"].as_str().unwrap_or("?"),
        git["changes"]
            .as_str()
            .map_or(String::new(), |c| format!(" + uncommitted changes {c}")),
        o["reps"],
        o["warmup"],
        if results["gpu_timestamps"] == true {
            "on"
        } else {
            "off"
        },
    );
    if let Some(steps) = o["steps"].as_u64() {
        let _ = writeln!(
            out,
            "\nEvery scenario ran exactly {steps} steps instead of its stop rule."
        );
    }
    if let Some(b) = baseline {
        baseline_header(&mut out, b);
        let _ = writeln!(
            out,
            "Changes compare time per step; `~` marks a change inside the noise ({:.0}% for single runs, else the spread of the repetitions, at least {:.0}%).",
            NOISE_SINGLE * 100.0,
            NOISE_REPEATED * 100.0,
        );
    }
    let of = |solver: &str| -> Vec<&Value> { scenarios.iter().filter(|s| s["solver"] == solver).collect() };
    let (scenarios_2d, scenarios_pool) = (of("electrostatic_2d"), of("job_pool"));
    // Older results don't say
    let is_3d = |s: &&Value| !["electrostatic_2d", "job_pool"].iter().any(|solver| s["solver"] == *solver);
    let scenarios_3d: Vec<&Value> = scenarios.iter().filter(is_3d).collect();

    if !scenarios_3d.is_empty() {
        let _ = writeln!(
            out,
            "\nShares are of each scenario's run time. Bottleneck: what limits the run (GPU = timed passes fill it; otherwise its biggest loss: sync stalls, gaps between passes, submit = nothing queued, or queued but idle)."
        );
        let _ = writeln!(
            out,
            "\n| scenario | result | steps | run (median) | µs/step | Mcell/s | GPU busy | GPU mem | CPU peak | bottleneck | vs baseline |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"
        );
        for s in &scenarios_3d {
            let slug = s["slug"].as_str().unwrap_or("?");
            let result = if s["passed"] == true {
                "PASS"
            } else if s["error"].is_string() {
                "ERROR"
            } else {
                "FAIL"
            };
            let gpu_mem = gpu_memory(&s["memory"]).unwrap_or_else(dash);
            let cpu_peak = [
                s["memory"]["cpu_build_peak_bytes"].as_u64(),
                s["memory"]["cpu_run_peak_bytes"].as_u64(),
            ]
            .into_iter()
            .flatten()
            .max()
            .map_or_else(dash, byte_label);
            let _ = writeln!(
                out,
                "| {slug} | {result} | {} | {} | {} | {} | {} | {gpu_mem} | {cpu_peak} | {} | {} |",
                s["steps"].as_u64().map_or_else(dash, |n| n.to_string()),
                f(&s["run_s"]["median"]).map_or_else(dash, fmt_s),
                us_per_step(s).map_or_else(dash, |v| format!("{v:.1}")),
                f(&s["mcell_updates_per_s"]).map_or_else(dash, |v| format!("{v:.0}")),
                pct(first_gpu(s).and_then(|g| f(&g["busy_share"]))),
                verdict_short(s),
                vs_baseline(s, baseline_entry(baseline, slug)),
            );
        }
    }

    if !scenarios_2d.is_empty() {
        let _ = writeln!(
            out,
            "\n| scenario (2D) | result | nodes | build | solve (median) | kDOF/s | CPU peak | vs baseline |\n|---|---|---:|---:|---:|---:|---:|---|"
        );
        for s in &scenarios_2d {
            let slug = s["slug"].as_str().unwrap_or("?");
            let result = if s["passed"] == true {
                "PASS"
            } else if s["error"].is_string() {
                "ERROR"
            } else {
                "FAIL"
            };
            let cpu_peak = [
                s["memory"]["cpu_build_peak_bytes"].as_u64(),
                s["memory"]["cpu_run_peak_bytes"].as_u64(),
            ]
            .into_iter()
            .flatten()
            .max()
            .map_or_else(dash, byte_label);
            let _ = writeln!(
                out,
                "| {slug} | {result} | {} | {} | {} | {} | {cpu_peak} | {} |",
                s["nodes"].as_u64().map_or_else(dash, |n| n.to_string()),
                f(&s["build_s"]).map_or_else(dash, fmt_s),
                f(&s["run_s"]["median"]).map_or_else(dash, fmt_s),
                f(&s["kdof_per_s"]).map_or_else(dash, |v| format!("{v:.1}")),
                vs_baseline(s, baseline_entry(baseline, slug)),
            );
        }
    }

    if !scenarios_pool.is_empty() {
        let _ = writeln!(
            out,
            "\nLimited by: long jobs = jobs that wait for each other take most of the run; work = the workers are busy; otherwise the biggest reason for idle workers, and how much of their time it is."
        );
        let _ = writeln!(
            out,
            "\n| scenario (job pool) | result | jobs | run (median) | one thread | speedup | workers busy | limited by | vs baseline |\n|---|---|---:|---:|---:|---:|---:|---|---|"
        );
        for s in &scenarios_pool {
            let slug = s["slug"].as_str().unwrap_or("?");
            let result = if s["passed"] == true {
                "PASS"
            } else if s["error"].is_string() {
                "ERROR"
            } else {
                "FAIL"
            };
            let p = &s["profile"]["parallel"];
            let (run, alone) = (f(&s["run_s"]["median"]), f(&s["alone_s"]));
            let _ = writeln!(
                out,
                "| {slug} | {result} | {} | {} | {} | {} | {} | {} | {} |",
                p["jobs"].as_u64().map_or_else(dash, |n| n.to_string()),
                run.map_or_else(dash, fmt_s),
                alone.map_or_else(dash, fmt_s),
                run.zip(alone).map_or_else(dash, |(run, alone)| format!("{:.1}x", alone / run)),
                f(&p["busy"]).map_or_else(dash, |busy| format!("{busy:.1} of {}", p["workers"])),
                verdict_short(s),
                vs_baseline(s, baseline_entry(baseline, slug)),
            );
        }
    }

    let failures: Vec<&Value> = scenarios.iter().filter(|s| s["passed"] != true).collect();
    if !failures.is_empty() {
        let _ = writeln!(out, "\n## Failures\n");
        for s in failures {
            let _ = write!(out, "- **{}**:", s["slug"].as_str().unwrap_or("?"));
            if let Some(e) = s["error"].as_str() {
                let _ = write!(out, " {e}");
            }
            if s["converged"] == false {
                let _ = write!(out, " did not decay before its time limit;");
            }
            for m in s["metrics"].as_array().into_iter().flatten() {
                if m["status"] != "pass" {
                    let _ = write!(
                        out,
                        " {} {} = {} (expected {}, error {});",
                        m["name"].as_str().unwrap_or("?"),
                        m["status"].as_str().unwrap_or("?"),
                        m["measured"].as_str().unwrap_or("?"),
                        m["expected"].as_str().unwrap_or("?"),
                        m["error"].as_str().unwrap_or("?"),
                    );
                }
            }
            out.push('\n');
        }
    }

    if !brief {
        for s in &scenarios {
            let slug = s["slug"].as_str().unwrap_or("?");
            scenario_markdown(&mut out, s, baseline_entry(baseline, slug));
        }
    }
    out
}

/// A run, for naming it: its id, description and commit.
fn run_text(r: &Value) -> String {
    let mut t = format!("run {}", r["id"].as_str().unwrap_or("?"));
    if let Some(d) = r["description"].as_str() {
        let _ = write!(t, " (\"{d}\")");
    }
    if let Some(c) = r["changes"].as_str() {
        let _ = write!(t, ", uncommitted changes {c}");
    }
    t
}

/// Which runs the baseline came from, and anything that makes it not comparable.
fn baseline_header(out: &mut String, b: &Value) {
    let runs = b["runs"].as_array().cloned().unwrap_or_default();
    let count = |id: &Value| {
        b["scenarios"].as_array().map_or(0, |s| {
            s.iter().filter(|s| s["baseline_run"]["id"] == *id).count()
        })
    };
    if b["mode"] == "last" {
        let _ = writeln!(
            out,
            "\nBaseline: each scenario's newest earlier compatible run that passed it (same schema, build, GPU, driver, step override and profiling):"
        );
        for r in &runs {
            let _ = writeln!(out, "- {}: {} scenario(s)", run_text(r), count(&r["id"]));
        }
    } else if let Some(r) = runs.first() {
        let _ = writeln!(out, "\nBaseline: {}.", run_text(r));
    }
    let mismatches: Vec<&str> = b["mismatches"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if !mismatches.is_empty() {
        let _ = writeln!(
            out,
            "\n**Warning: the baseline is not comparable**, it differs in {}. Treat its changes as indicative only.",
            mismatches.join(", ")
        );
    }
    out.push('\n');
}

/// Baseline / now / change rows for the numbers that say where time went.
fn comparison_table(out: &mut String, s: &Value, base: &Value) {
    let n = noise(s, base);
    let r = &base["baseline_run"];
    if !r.is_null() {
        let _ = writeln!(out, "\nCompared with {}.", run_text(r));
    }
    let _ = writeln!(
        out,
        "\n| vs baseline | baseline | now | change |\n|---|---:|---:|---:|"
    );
    if let (Some(now), Some(then)) = (us_per_step(s), us_per_step(base)) {
        let _ = writeln!(
            out,
            "| µs per step | {then:.1} | {now:.1} | {} |",
            change(now, then, n)
        );
    }
    let _ = writeln!(
        out,
        "| steps | {} | {} | {} |",
        base["steps"],
        s["steps"],
        if base["steps"] == s["steps"] {
            "same"
        } else {
            "differs"
        }
    );
    for (label, key) in [
        ("CPU memory peak, building", "cpu_build_peak_bytes"),
        ("CPU memory peak, running", "cpu_run_peak_bytes"),
        ("CPU memory, held at end", "cpu_bytes"),
        ("GPU memory, peak", "gpu_peak_bytes"),
        ("GPU memory, held at end", "gpu_bytes"),
    ] {
        let of = |v: &Value| v["memory"][key].as_u64();
        if let (Some(now), Some(then)) = (of(s), of(base)) {
            let _ = writeln!(
                out,
                "| {label} | {} | {} | {} |",
                byte_label(then),
                byte_label(now),
                change(now as f64, then as f64, NOISE_MEMORY)
            );
        }
    }
    if let (Some(now), Some(then)) = (
        f(&s["memory"]["run_churn"]["allocations_per_step"]),
        f(&base["memory"]["run_churn"]["allocations_per_step"]),
    ) {
        let _ = writeln!(
            out,
            "| CPU allocs per step | {then:.1} | {now:.1} | {} |",
            change(now, then, NOISE_MEMORY)
        );
    }
    let (p, bp) = (&s["profile"]["parallel"], &base["profile"]["parallel"]);
    for (label, value) in [
        ("speedup over one thread", &(|p: &Value| f(&p["speedup"])) as &dyn Fn(&Value) -> Option<f64>),
        ("workers busy", &|p| f(&p["busy"])),
        ("steps slower than alone", &|p| f(&p["slowdown"]["ratio"])),
    ] {
        if let (Some(now), Some(then)) = (value(p), value(bp)) {
            let _ = writeln!(out, "| {label} | {then:.1} | {now:.1} | {} |", change(now, then, n));
        }
    }
    let kinds = |p: &Value| p["kinds"].as_array().cloned().unwrap_or_default();
    for kind in kinds(p) {
        let before = kinds(bp).into_iter().find(|before| before["name"] == kind["name"]);
        if let (Some(now), Some(then)) = (f(&kind["total_s"]), before.and_then(|before| f(&before["total_s"]))) {
            let name = kind["name"].as_str().unwrap_or("?");
            let _ = writeln!(out, "| all of \"{name}\" | {} | {} | {} |", fmt_s(then), fmt_s(now), change(now, then, n));
        }
    }
    let (g, bg) = (first_gpu(s), first_gpu(base));
    let share_row = |out: &mut String, label: &str, key: &dyn Fn(&Value) -> Option<f64>| {
        let (now, then) = (g.and_then(key), bg.and_then(key));
        if now.is_some() || then.is_some() {
            let _ = writeln!(
                out,
                "| {label} | {} | {} | {} |",
                pct(then),
                pct(now),
                change_points(now, then)
            );
        }
    };
    share_row(out, "GPU busy", &|g| f(&g["busy_share"]));
    share_row(out, "in timed passes", &|g| {
        f(&g["in_passes_share"])
            .or_else(|| Some(f(&g["busy_share"])? * f(&g["in_passes_share_of_busy"])?))
    });
    share_row(out, "between passes", &|g| {
        f(&g["between_passes_share"])
            .or_else(|| Some(f(&g["busy_share"])? * (1.0 - f(&g["in_passes_share_of_busy"])?)))
    });
    share_row(out, "sync stalls", &|g| {
        f(&g["idle"]["sync_stall"]["share"])
    });
    share_row(out, "nothing queued", &|g| {
        f(&g["idle"]["starved"]["share"])
    });
    share_row(out, "queued, idle", &|g| f(&g["idle"]["queued"]["share"]));
    let per_k = |v: &Value| {
        let p = &v["profile"]["submissions"];
        f(&p["per_1000_steps"]).or_else(|| {
            Some(p["count"].as_f64()? * 1000.0 / v["steps"].as_f64().filter(|&n| n > 0.0)?)
        })
    };
    if let (Some(now), Some(then)) = (per_k(s), per_k(base)) {
        let _ = writeln!(
            out,
            "| submissions per 1000 steps | {then:.1} | {now:.1} | {} |",
            change(now, then, 0.0)
        );
    }
}

fn passes_table(out: &mut String, s: &Value, base: Option<&Value>) {
    let passes = s["profile"]["gpu_passes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if passes.is_empty() {
        return;
    }
    let base_passes = base
        .and_then(|b| b["profile"]["gpu_passes"].as_array())
        .cloned()
        .unwrap_or_default();
    let n = base.map_or(NOISE_SINGLE, |b| noise(s, b));
    let _ = writeln!(
        out,
        "\n| GPU pass | per step | mean | p95 | share of pass time | mean vs baseline |\n|---|---:|---:|---:|---:|---:|"
    );
    for p in &passes {
        let name = p["name"].as_str().unwrap_or("?");
        let then = base_passes
            .iter()
            .find(|b| {
                b["stream"] == p["stream"]
                    && b["name"].as_str().map(pass_name).as_deref() == Some(name)
            })
            .and_then(|b| f(&b["mean_us"]));
        let per_step = f(&p["per_step"]).unwrap_or(0.0);
        let _ = writeln!(
            out,
            "| {name} | {} | {} | {} | {} | {} |",
            if per_step < 0.1 {
                format!("{} in all", p["count"])
            } else if (per_step - per_step.round()).abs() < 0.005 {
                format!("{per_step:.0}")
            } else {
                format!("{per_step:.2}")
            },
            fmt_s(f(&p["mean_us"]).unwrap_or(0.0) * 1e-6),
            fmt_s(f(&p["p95_us"]).unwrap_or(0.0) * 1e-6),
            pct(f(&p["share"])),
            match (f(&p["mean_us"]), then) {
                (Some(now), Some(then)) => change(now, then, n),
                _ => dash(),
            },
        );
    }
}

fn cpu_tree_block(out: &mut String, p: &Value, title: &str) {
    let nodes = p["cpu_tree"].as_array().cloned().unwrap_or_default();
    if nodes.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "\n{title}, per thread (share | total | self | calls), paths under {:.0}% folded:\n\n```text",
        TREE_MIN_SHARE * 100.0
    );
    let mut thread = "";
    for n in &nodes {
        let t = n["thread"].as_str().unwrap_or("?");
        if t != thread {
            thread = t;
            let _ = writeln!(out, "{t}");
        }
        let depth = n["depth"].as_u64().unwrap_or(0) as usize;
        let _ = writeln!(
            out,
            "[{:>6} | {:>9} | {:>9} | {:>6}] {}{}",
            pct(f(&n["share_of_run"])),
            fmt_s(f(&n["total_s"]).unwrap_or(0.0)),
            f(&n["self_s"]).map_or_else(dash, fmt_s),
            n["count"].as_u64().unwrap_or(0),
            "  ".repeat(depth),
            n["name"].as_str().unwrap_or("?"),
        );
    }
    let _ = writeln!(out, "```");
}

fn holder_key(r: &Value) -> (&str, &str, &str, &str) {
    let kind = r["kind"].as_str().unwrap_or("");
    let scope = r["scope"].as_str().unwrap_or("");
    let loc = r["location"].as_str().unwrap_or("");
    // Same rule as `MemoryRow::key`: only untracked rows (no location) are distinguished by label.
    let label = if loc.is_empty() {
        r["label"].as_str().unwrap_or("")
    } else {
        ""
    };
    (kind, scope, loc, label)
}

fn holder_name(r: &Value) -> String {
    let scope = r["scope"].as_str().unwrap_or("");
    let label = r["label"].as_str().unwrap_or("");
    match (scope.is_empty(), label.is_empty()) {
        (true, true) => "untracked".to_owned(),
        (true, false) => label.to_owned(),
        (false, true) => scope.to_owned(),
        (false, false) => format!("{scope} ({label})"),
    }
}

fn memory_tables(out: &mut String, s: &Value, base: Option<&Value>) {
    let m = &s["memory"];
    if !m.is_object() {
        return;
    }
    let largest = m["largest"].as_array().cloned().unwrap_or_default();
    if !largest.is_empty() {
        let base_largest = base
            .and_then(|b| b["memory"]["largest"].as_array())
            .cloned()
            .unwrap_or_default();
        if base.is_some() {
            let _ = writeln!(
                out,
                "\n| memory holder (end) | kind | live | run peak | allocs | location | vs baseline |\n|---|---|---:|---:|---:|---|---:|"
            );
        } else {
            let _ = writeln!(
                out,
                "\n| memory holder (end) | kind | live | run peak | allocs | location |\n|---|---|---:|---:|---:|---|"
            );
        }
        for r in &largest {
            let bytes = r["bytes"].as_u64().unwrap_or(0);
            let peak = r["run_peak_bytes"].as_u64().map_or_else(dash, byte_label);
            let loc = r["location"].as_str().unwrap_or("–");
            let kind = r["kind"].as_str().unwrap_or("?").to_uppercase();
            if base.is_some() {
                let key = holder_key(r);
                let then = base_largest
                    .iter()
                    .find(|b| holder_key(b) == key)
                    .and_then(|b| b["bytes"].as_u64());
                let diff = match then {
                    Some(t) => change(bytes as f64, t as f64, NOISE_MEMORY),
                    None => "new".to_owned(),
                };
                let _ = writeln!(
                    out,
                    "| {} | {kind} | {} | {peak} | {} | {loc} | {diff} |",
                    holder_name(r),
                    byte_label(bytes),
                    r["allocations"],
                );
            } else {
                let _ = writeln!(
                    out,
                    "| {} | {kind} | {} | {peak} | {} | {loc} |",
                    holder_name(r),
                    byte_label(bytes),
                    r["allocations"],
                );
            }
        }
    }

    let build_largest = m["build_largest"].as_array().cloned().unwrap_or_default();
    if !build_largest.is_empty() {
        let _ = writeln!(
            out,
            "\n| CPU build peak scope | build peak | live after build | allocs | location |\n|---|---:|---:|---:|---|"
        );
        for r in &build_largest {
            let scope = r["scope"].as_str().filter(|s| !s.is_empty()).unwrap_or("unscoped");
            let loc = r["location"].as_str().unwrap_or("–");
            let _ = writeln!(
                out,
                "| {scope} | {} | {} | {} | {loc} |",
                r["peak_bytes"].as_u64().map_or_else(dash, byte_label),
                r["live_bytes"].as_u64().map_or_else(dash, byte_label),
                r["allocations"],
            );
        }
    }

    let churn_top = m["run_churn"]["top"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if !churn_top.is_empty() && m["run_churn"]["bytes"].as_u64().unwrap_or(0) > 0 {
        let _ = writeln!(
            out,
            "\n| CPU run churn scope | allocated | bytes/step | allocs | allocs/step | location |\n|---|---:|---:|---:|---:|---|"
        );
        for r in &churn_top {
            let scope = r["scope"].as_str().filter(|s| !s.is_empty()).unwrap_or("unscoped");
            let loc = r["location"].as_str().unwrap_or("–");
            let _ = writeln!(
                out,
                "| {scope} | {} | {} | {} | {:.1} | {loc} |",
                r["bytes"].as_u64().map_or_else(dash, byte_label),
                f(&r["bytes_per_step"]).map_or_else(dash, |b| byte_label(b.round() as u64)),
                r["allocations"],
                f(&r["allocations_per_step"]).unwrap_or(0.0),
            );
        }
    }
}

fn scenario_markdown(out: &mut String, s: &Value, base: Option<&Value>) {
    let _ = writeln!(
        out,
        "\n## {}: {}\n",
        s["slug"].as_str().unwrap_or("?"),
        if s["passed"] == true { "PASS" } else { "FAIL" }
    );
    let is_2d = s["solver"].as_str() == Some("electrostatic_2d");
    let grid = s["grid"]
        .as_array()
        .map(|g| {
            let dims = if is_2d && g.len() >= 2 { &g[..2] } else { g.as_slice() };
            dims.iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("×")
        })
        .unwrap_or_else(|| "?".to_owned());
    let is_pool = s["solver"] == "job_pool";
    if is_pool {
        let _ = writeln!(out, "{}", s["label"].as_str().unwrap_or(""));
    } else if is_2d {
        let _ = writeln!(
            out,
            "{} · grid {grid} ({} nodes) · solver: electrostatic_2d",
            s["label"].as_str().unwrap_or(""),
            s["nodes"].as_u64().map_or_else(dash, |n| n.to_string()),
        );
    } else {
        let _ = writeln!(
            out,
            "{} · grid {grid} · stop: {}",
            s["label"].as_str().unwrap_or(""),
            stop_text(&s["stop"])
        );
    }
    let Some(median) = f(&s["run_s"]["median"]) else {
        return;
    };
    if let Some(text) = s["verdict"]["text"].as_str() {
        let _ = writeln!(out, "\n**Bottleneck:** {text}.");
    }
    let reps = s["run_s"]["reps"].as_array().map_or(0, Vec::len);
    let spread = if reps > 1 {
        format!(
            " (min {}, max {}, {reps} reps)",
            fmt_s(f(&s["run_s"]["min"]).unwrap_or(0.0)),
            fmt_s(f(&s["run_s"]["max"]).unwrap_or(0.0))
        )
    } else {
        String::new()
    };
    if is_pool {
        let _ = writeln!(
            out,
            "\n- run: {}{spread}, on one thread {}; build {}",
            fmt_s(median),
            f(&s["alone_s"]).map_or_else(dash, fmt_s),
            fmt_s(f(&s["build_s"]).unwrap_or(0.0)),
        );
    } else if is_2d {
        let _ = writeln!(
            out,
            "\n- solve: {}{spread} ({:.1} kDOF/s); build {}",
            fmt_s(median),
            f(&s["kdof_per_s"]).unwrap_or(0.0),
            fmt_s(f(&s["build_s"]).unwrap_or(0.0)),
        );
    } else {
        let _ = writeln!(
            out,
            "\n- run: {} steps ({} simulated) in {}{spread}, {:.1} µs per step; build {}",
            s["steps"],
            fmt_s(f(&s["sim_time_s"]).unwrap_or(0.0)),
            fmt_s(median),
            us_per_step(s).unwrap_or(0.0),
            fmt_s(f(&s["build_s"]).unwrap_or(0.0)),
        );
    }
    let m = &s["memory"];
    let bytes = |key: &str| m[key].as_u64().map_or_else(dash, byte_label);
    // Older results have no memory.
    if m.is_object() {
        let profiler_note = m["profiler_cpu_peak_bytes"]
            .as_u64()
            .filter(|&b| b > 0)
            .map_or(String::new(), |b| format!(" (profiler {})", byte_label(b)));
        let per_cell = f(&m["gpu_bytes_per_cell"]).map_or(String::new(), |b| {
            format!(", {}/cell", byte_label(b.round() as u64))
        });
        let _ = writeln!(
            out,
            "- memory: CPU peak {} building, {} running{profiler_note}, {} held at the end; GPU {} ({} reserved{per_cell})",
            bytes("cpu_build_peak_bytes"),
            bytes("cpu_run_peak_bytes"),
            bytes("cpu_bytes"),
            gpu_memory(m).unwrap_or_else(dash),
            bytes("gpu_reserved_bytes"),
        );
        if m["retention"].is_object() {
            let cpu_d = m["retention"]["cpu_delta_bytes"].as_i64().unwrap_or(0);
            let gpu_d = m["retention"]["gpu_delta_bytes"].as_i64().unwrap_or(0);
            let buffers = s["workers"].as_i64().unwrap_or(0) * WORKER_BUFFER_BYTES;
            if cpu_d >= RETENTION_WARN_BYTES + buffers || gpu_d >= RETENTION_WARN_BYTES {
                let _ = writeln!(
                    out,
                    "- **retention warning** (across {} reps): CPU {}, GPU {}",
                    m["retention"]["reps"],
                    byte_change_label(cpu_d),
                    byte_change_label(gpu_d),
                );
            }
        }
        if m["run_churn"].is_object() {
            let run_b = m["run_churn"]["bytes"].as_u64().unwrap_or(0);
            let run_a = m["run_churn"]["allocations"].as_u64().unwrap_or(0);
            let b_per_step = f(&m["run_churn"]["bytes_per_step"]).unwrap_or(0.0);
            let a_per_step = f(&m["run_churn"]["allocations_per_step"]).unwrap_or(0.0);
            let build_part = if m["build_churn"].is_object() {
                format!(
                    "; build {} in {} allocs",
                    byte_label(m["build_churn"]["bytes"].as_u64().unwrap_or(0)),
                    m["build_churn"]["allocations"].as_u64().unwrap_or(0),
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "- allocations: run {} in {run_a} allocs ({}/step, {a_per_step:.1} allocs/step){build_part}",
                byte_label(run_b),
                byte_label(b_per_step.round() as u64),
            );
        }
        if let Some(lines) = m["cpu_lines"].as_array() {
            let has_loc = lines.iter().any(|l| l["location"].is_string());
            for line in lines {
                let _ = writeln!(
                    out,
                    "  - {} {} {}",
                    line["bytes"].as_u64().map_or_else(dash, byte_label),
                    line["function"].as_str().unwrap_or("?"),
                    line["location"].as_str().unwrap_or(""),
                );
            }
            if !lines.is_empty() && !has_loc {
                let _ = writeln!(
                    out,
                    "  - *(no source line numbers — rebuild with `--profile profiling` for line numbers)*"
                );
            }
        }
    }
    let metrics: Vec<String> = s["metrics"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| {
            format!(
                "{} {} (exp {}){}",
                m["name"].as_str().unwrap_or("?"),
                m["measured"].as_str().unwrap_or("?"),
                m["expected"].as_str().unwrap_or("?"),
                if m["status"] == "pass" { "" } else { " FAIL" }
            )
        })
        .collect();
    if !metrics.is_empty() {
        let _ = writeln!(out, "- metrics: {}", metrics.join("; "));
    }
    let p = &s["profile"];
    if p.is_null() {
        if let Some(b) = base {
            comparison_table(out, s, b);
        }
        memory_tables(out, s, base);
        return;
    }
    for g in p["gpu"].as_array().into_iter().flatten() {
        let idle = |k: &str| {
            let i = &g["idle"][k];
            format!(
                "{} ({} gaps, longest {})",
                pct(f(&i["share"])),
                i["count"],
                fmt_s(f(&i["max_s"]).unwrap_or(0.0))
            )
        };
        let _ = writeln!(
            out,
            "- GPU {}: busy {} = timed passes {} + between passes {}{}; idle: sync stalls {}, nothing queued {}, queued {}",
            g["device"],
            pct(f(&g["busy_share"])),
            pct(f(&g["in_passes_share"])),
            pct(f(&g["between_passes_share"])),
            if g["whole_command_buffers"] == true {
                ""
            } else {
                " (busy measured from first to last pass)"
            },
            idle("sync_stall"),
            idle("starved"),
            idle("queued"),
        );
        for st in g["longest_sync_stalls"].as_array().into_iter().flatten() {
            let _ = writeln!(
                out,
                "  - stall {}: {} waited in {} at {}",
                fmt_s(f(&st["duration_s"]).unwrap_or(0.0)),
                st["thread"].as_str().unwrap_or("?"),
                st["waited_in"].as_str().unwrap_or("?"),
                st["call_path"]
                    .as_str()
                    .filter(|c| !c.is_empty())
                    .unwrap_or("(no enclosing scope)"),
            );
        }
    }
    for t in p["cpu_threads"].as_array().into_iter().flatten() {
        let _ = writeln!(
            out,
            "- CPU {}: {} in scopes, blocked {}, awaiting {} in {} stretches",
            t["name"].as_str().unwrap_or("?"),
            fmt_s(f(&t["scoped_s"]).unwrap_or(0.0)),
            fmt_s(f(&t["blocked_s"]).unwrap_or(0.0)),
            fmt_s(f(&t["awaiting_s"]).unwrap_or(0.0)),
            t["wait_stretches"],
        );
    }
    let sub = &p["submissions"];
    if sub["count"].as_u64().unwrap_or(0) > 0 {
        let us = |k: &str| fmt_s(f(&sub[k]).unwrap_or(0.0) * 1e-6);
        let _ = writeln!(
            out,
            "- {} submissions ({:.1} per 1000 steps), median: submit call {}, queued {}, on GPU {}, completion seen {} later",
            sub["count"],
            f(&sub["per_1000_steps"]).unwrap_or(0.0),
            us("submit_call_p50_us"),
            us("queue_wait_p50_us"),
            us("gpu_span_p50_us"),
            us("completion_latency_p50_us"),
        );
    }
    let d = &p["dropped"];
    let dropped: u64 = [
        "cpu_scopes",
        "gpu_passes",
        "submissions",
        "failed_readbacks",
    ]
    .iter()
    .filter_map(|k| d[*k].as_u64())
    .sum();
    if dropped > 0 {
        let _ = writeln!(out, "- profiler dropped records: {d}");
    }
    if let Some(t) = p["trace"].as_str() {
        let _ = writeln!(out, "- trace: {t}");
    }
    if is_pool {
        let slug = s["slug"].as_str().unwrap_or("?");
        let _ = writeln!(out, "- what each thread did, and when: `timeline {slug} --from 0 --to 100` (milliseconds)");
    }
    if let Some(b) = base {
        comparison_table(out, s, b);
    }
    if p["parallel"].is_object() {
        parallel_markdown(out, &p["parallel"]);
    }
    passes_table(out, s, base);
    let title = if is_pool { "CPU call tree (that of the workers relative to all of their work)" } else { "CPU call tree" };
    cpu_tree_block(out, p, title);
    let bp = &s["build_profile"];
    if bp.is_object() {
        if let Some(t) = bp["trace"].as_str() {
            let _ = writeln!(out, "\n- build trace: {t}");
        }
        cpu_tree_block(out, bp, "Build CPU call tree");
    }
    memory_tables(out, s, base);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scenario(slug: &str, run_s: f64, steps: u64, passed: bool) -> Value {
        json!({
            "slug": slug, "label": slug, "passed": passed, "error": null,
            "stop": {"kind": "recommended_steps"}, "grid": [10, 10, 10],
            "steps": steps, "sim_time_s": 1e-9, "converged": true, "build_s": 0.1,
            "run_s": {"median": run_s, "min": run_s, "max": run_s, "reps": [run_s]},
            "us_per_step": run_s * 1e6 / steps as f64,
            "steps_per_s": steps as f64 / run_s, "mcell_updates_per_s": 1.0,
            "verdict": {"kind": "sync", "share": 0.2, "text": "sync-bound: 20.0%"},
            "memory": {"cpu_build_peak_bytes": (run_s * 1e8) as u64, "cpu_run_peak_bytes": 2_000_000,
                       "cpu_bytes": 1_000_000, "profiler_cpu_peak_bytes": 500_000,
                       "gpu_bytes": 376_400_000, "gpu_reserved_bytes": null,
                       "gpu_bytes_per_cell": 376_400.0,
                       "largest": [
                           {"kind": "gpu", "scope": "Grid::new", "label": "voltage_x",
                            "location": "ec_fdtd_3d/src/grid.rs:231", "bytes": (run_s * 1e8) as u64,
                            "allocations": 3, "run_peak_bytes": null}
                       ],
                       "build_largest": [
                           {"scope": "Mesher::rasterise", "location": "ec_fdtd_3d/src/mesher/rasterise.rs:55",
                            "peak_bytes": (run_s * 1e8) as u64, "live_bytes": 0, "allocations": 12}
                       ],
                       "build_churn": {"bytes": 120_000_000, "allocations": 1000},
                       "run_churn": {"bytes": 500_000, "allocations": 200,
                                     "bytes_per_step": 500_000.0 / steps as f64,
                                     "allocations_per_step": 200.0 / steps as f64,
                                     "top": [{"scope": "Simulation::flush", "location": null,
                                              "bytes": 500_000, "allocations": 200,
                                              "bytes_per_step": 500_000.0 / steps as f64,
                                              "allocations_per_step": 200.0 / steps as f64}]}},
            "metrics": [{"name": "Z0", "measured": "49 Ω", "expected": "50 Ω", "error": "2%",
                         "status": if passed { "pass" } else { "fail" }}],
            "profile": {
                "gpu": [{"device": 0, "busy_share": 0.7, "in_passes_share": 0.5,
                         "between_passes_share": 0.2, "whole_command_buffers": true,
                         "idle": {"sync_stall": {"share": 0.2, "count": 4, "max_s": 0.01},
                                  "starved": {"share": 0.1, "count": 1, "max_s": 0.01},
                                  "queued": {"share": 0.0, "count": 0, "max_s": 0.0}},
                         "longest_sync_stalls": []}],
                "cpu_threads": [],
                "gpu_passes": [{"stream": "sim", "name": "update_e", "count": steps,
                                "per_step": 1.0, "share": 1.0, "mean_us": run_s * 1e3,
                                "p95_us": run_s * 1e3}],
                "cpu_tree": [
                    {"thread": "main", "depth": 0, "name": "step", "count": steps,
                     "total_s": run_s, "self_s": run_s / 2.0, "share_of_run": 0.9},
                    {"thread": "main", "depth": 1, "name": "(2 other scopes)", "count": 2,
                     "total_s": run_s / 2.0, "self_s": null, "share_of_run": 0.004}],
                "submissions": {"count": 10, "per_1000_steps": 100.0},
                "dropped": {},
            },
        })
    }

    #[test]
    fn a_peak_shows_what_a_run_has_freed_by_its_end() {
        let gpu = |end: Option<u64>, peak: Option<u64>| gpu_memory(&json!({"gpu_bytes": end, "gpu_peak_bytes": peak}));
        assert_eq!(gpu(Some(1_000_000), Some(158_000_000)).unwrap(), "1.0 MB (peak 158.0 MB)");
        assert_eq!(gpu(Some(100_000_000), Some(101_000_000)).unwrap(), "100.0 MB");
        assert_eq!(gpu(Some(100_000_000), None).unwrap(), "100.0 MB");
        assert_eq!(gpu(None, Some(158_000_000)).unwrap(), "peak 158.0 MB");
        assert_eq!(gpu(None, None), None);
    }

    #[test]
    fn digest_compares_per_step_with_the_baseline_and_marks_noise() {
        let results = json!({
            "passed": 1, "build": "release", "adapter": {"name": "Test GPU", "backend": "Vulkan"},
            "run": {"id": "r2", "started": "2026-12-12T00:00:00Z", "description": "after"},
            "git": {"commit": "abc1234", "dirty": false}, "gpu_timestamps": true,
            "options": {"reps": 1, "warmup": 0, "steps": null},
            "scenarios": [
                scenario("a/fast", 0.7, 100, true),
                scenario("a/broken", 1.2, 120, false),
                scenario("a/same", 1.05, 100, true),
            ],
        });
        let baseline = json!({
            "mode": "named", "runs": [{"id": "r1", "description": "before"}],
            "mismatches": ["build debug → release"],
            "scenarios": [
                scenario("a/fast", 1.0, 100, true),
                scenario("a/broken", 1.0, 100, true),
                scenario("a/same", 1.0, 100, true),
            ],
        });
        let md = markdown(&results, Some(&baseline), false);
        assert!(md.starts_with("# bench_scenarios: 1/3 passed"), "{md}");
        assert!(md.contains("Run r2: after · 2026-12-12T00:00:00Z"), "{md}");
        assert!(md.contains("Baseline: run r1 (\"before\")."), "{md}");
        assert!(md.contains("it differs in build debug → release."), "{md}");
        assert!(
            md.contains("| a/fast | PASS | 100 | 700.0 ms | 7000.0 | 1 | 70.0% | 376.4 MB | 70.0 MB | sync stalls 20.0% | -30.0% |"),
            "{md}"
        );
        // Same time per step despite more steps; 5% on a single run is noise.
        assert!(
            md.contains("| ~+0.0% (steps 100 → 120) (now fails) |"),
            "{md}"
        );
        assert!(md.contains("| ~+5.0% |"), "{md}");
        assert!(
            md.contains("- **a/broken**: Z0 fail = 49 Ω (expected 50 Ω, error 2%);"),
            "{md}"
        );
        assert!(md.contains("**Bottleneck:** sync-bound: 20.0%."), "{md}");
        assert!(
            md.contains(
                "- memory: CPU peak 70.0 MB building, 2.0 MB running (profiler 500.0 kB), 1.0 MB held at the end; GPU 376.4 MB (– reserved, 376.4 kB/cell)"
            ),
            "{md}"
        );
        assert!(
            md.contains("- allocations: run 500.0 kB in 200 allocs (5.0 kB/step, 2.0 allocs/step); build 120.0 MB in 1000 allocs"),
            "{md}"
        );
        assert!(
            md.contains("| CPU memory peak, building | 100.0 MB | 70.0 MB | -30.0% |"),
            "{md}"
        );
        assert!(
            md.contains("| Grid::new (voltage_x) | GPU | 70.0 MB | – | 3 | ec_fdtd_3d/src/grid.rs:231 | -30.0% |"),
            "{md}"
        );
        assert!(
            md.contains("| Mesher::rasterise | 70.0 MB | 0 B | 12 | ec_fdtd_3d/src/mesher/rasterise.rs:55 |"),
            "{md}"
        );
        assert!(
            md.contains("| Simulation::flush | 500.0 kB | 5.0 kB | 200 | 2.0 | – |"),
            "{md}"
        );
        assert!(
            md.contains("| µs per step | 10000.0 | 7000.0 | -30.0% |"),
            "{md}"
        );
        assert!(
            md.contains("| sync stalls | 20.0% | 20.0% | +0.0 pt |"),
            "{md}"
        );
        assert!(
            md.contains("| update_e | 1 | 700.0 µs | 700.0 µs | 100.0% | -30.0% |"),
            "{md}"
        );
        assert!(
            md.contains("[ 90.0% |  700.0 ms |  350.0 ms |    100] step\n"),
            "{md}"
        );
        assert!(
            md.contains("[  0.4% |  350.0 ms |         – |      2]   (2 other scopes)\n"),
            "{md}"
        );
        assert!(!markdown(&results, None, true).contains("## a/fast"));
    }

    #[test]
    fn the_job_pool_has_its_own_table_and_comparison() {
        let of = |run_s: f64, busy: f64| {
            let mut s = scenario("pool_trace/pair", run_s, 1, true);
            s["solver"] = json!("job_pool");
            s["alone_s"] = json!(4.0);
            s["verdict"] = json!({"kind": "chain", "share": 0.99, "text": "one long job"});
            s["profile"]["gpu"] = json!([]);
            s["profile"]["parallel"] = json!({
                "jobs": 24, "workers": 15, "cores": 8, "busy": busy, "run_s": run_s, "alone_s": 4.0,
                "speedup": 4.0 / run_s, "idle": {},
                "kinds": [{"name": "solve a via", "count": 1, "total_s": run_s, "share": 1.0, "longest_s": run_s,
                           "unnamed_share": 0.0, "is_mostly_unnamed": false}],
            });
            s
        };
        let results = json!({"passed": 1, "options": {}, "run": {}, "scenarios": [of(0.5, 9.0)]});
        let baseline = json!({"mode": "named", "runs": [], "scenarios": [of(1.0, 6.0)]});
        let md = markdown(&results, Some(&baseline), false);
        assert!(
            md.contains("| pool_trace/pair | PASS | 24 | 500.0 ms | 4.00 s | 8.0x | 9.0 of 15 | long jobs 99.0% | -50.0% |"),
            "{md}"
        );
        assert!(!md.contains("| scenario | result | steps"), "no table of 3D scenarios: {md}");
        assert!(md.contains("| workers busy | 6.0 | 9.0 | +50.0% |"), "{md}");
        assert!(md.contains("| all of \"solve a via\" | 1.00 s | 500.0 ms | -50.0% |"), "{md}");
        assert!(md.contains("### Parallelism") && md.contains("`timeline pool_trace/pair"), "{md}");
    }

    #[test]
    fn verdict_names_the_biggest_loss_unless_passes_fill_the_run() {
        let gpu = |passes: f64, gaps: f64, sync: f64, starved: f64| {
            json!({"in_passes_share": passes, "between_passes_share": gaps,
                   "idle": {"sync_stall": {"share": sync}, "starved": {"share": starved},
                            "queued": {"share": 0.0}}})
        };
        assert_eq!(verdict(&gpu(0.9, 0.05, 0.03, 0.0))["kind"], "gpu");
        assert_eq!(verdict(&gpu(0.5, 0.1, 0.3, 0.1))["kind"], "sync");
        assert_eq!(verdict(&gpu(0.45, 0.45, 0.05, 0.05))["kind"], "pass_gaps");
        assert_eq!(verdict(&gpu(0.3, 0.1, 0.0, 0.6))["kind"], "submit");
    }
}
