//! Results as JSON (for scripts, diffs and baselines) and as a Markdown digest rendered from that
//! JSON (for people and agents), so a saved baseline reads back exactly as a fresh run does.

use std::fmt::Write as _;

use ec_fdtd_scenarios::StopRule;
use gpu_common::profiler::{IdleCause, ProfileSummary, ScopeStats};
use serde_json::{Value, json};
use sim_report::MetricStatus;

use crate::run::ScenarioRun;

/// Bump when a field changes meaning; added fields keep it.
pub const SCHEMA: u32 = 1;
/// Passes and scopes listed per scenario.
const TOP: usize = 8;
/// Longest sync stalls listed per device.
const STALLS: usize = 3;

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

fn scopes_json(scopes: &[ScopeStats]) -> Value {
    let total: f64 = scopes.iter().map(|s| s.total_ns).sum();
    scopes
        .iter()
        .take(TOP)
        .map(|s| {
            json!({
                "stream": s.stream,
                "name": s.name,
                "count": s.count,
                "total_s": s.total_ns * 1e-9,
                "share": if total > 0.0 { s.total_ns / total } else { 0.0 },
                "mean_us": s.mean_ns * 1e-3,
                "p95_us": s.p95_ns * 1e-3,
            })
        })
        .collect()
}

fn profile_json(summary: &ProfileSummary, trace: Option<&str>) -> Value {
    let gpu: Vec<Value> = summary
        .utilisation
        .devices
        .iter()
        .map(|d| {
            let measured = d.measured_ns();
            let idle: serde_json::Map<String, Value> = IdleCause::ALL
                .iter()
                .map(|&c| {
                    let t = d.idle(c);
                    let v = json!({
                        "total_s": t.total_ns * 1e-9,
                        "share": if measured > 0.0 { t.total_ns / measured } else { 0.0 },
                        "count": t.count,
                        "max_s": t.max_ns * 1e-9,
                    });
                    (cause_key(c).to_owned(), v)
                })
                .collect();
            let mut stalls: Vec<_> =
                d.gaps.iter().filter(|g| g.cause == IdleCause::SyncStall).collect();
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
                "whole_command_buffers": d.whole_command_buffers,
                "idle": idle,
                "longest_sync_stalls": stalls,
            })
        })
        .collect();
    let threads: Vec<Value> = summary
        .utilisation
        .lanes
        .iter()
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
        "gpu_passes": scopes_json(&summary.gpu),
        "cpu_scopes": scopes_json(&summary.cpu),
        "submissions": {
            "count": subs.count,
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

/// One scenario's result. `summary` is the median repetition's profile, `trace` the file it was
/// written to.
pub fn scenario_json(
    run: &ScenarioRun,
    summary: Option<&ProfileSummary>,
    trace: Option<&str>,
) -> Value {
    let id = run.id;
    let mut v = json!({
        "slug": id.slug(),
        "label": id.label(),
        "namespace": id.namespace(),
        "passed": run.passed(),
        "error": run.error,
        "stop": stop_json(run.stop),
        "grid": run.cells,
    });
    let Some(median) = run.median() else {
        return v;
    };
    let cells = run.cells.map_or(0, |[x, y, z]| x * y * z);
    let runs: Vec<f64> = run.reps.iter().map(|r| r.run_s).collect();
    let min = runs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = runs.iter().copied().fold(0.0, f64::max);
    let steps_per_s = median.steps as f64 / median.run_s.max(1e-12);
    let fields = json!({
        "cells": cells,
        "steps": median.steps,
        "sim_time_s": median.sim_time_s,
        "converged": run.reps.iter().all(|r| r.converged),
        "build_s": median.build_s,
        "run_s": {"median": median.run_s, "min": min, "max": max, "reps": runs},
        "steps_per_s": steps_per_s,
        "mcell_updates_per_s": steps_per_s * cells as f64 * 1e-6,
        "metrics": median.metrics.iter().map(|m| json!({
            "name": m.name,
            "measured": m.measured,
            "expected": m.expected,
            "error": m.error,
            "status": status(m.status),
        })).collect::<Vec<_>>(),
        "profile": summary.map(|s| profile_json(s, trace)),
    });
    if let (Value::Object(v), Value::Object(f)) = (&mut v, fields) {
        v.extend(f);
    }
    v
}

pub fn fmt_s(s: f64) -> String {
    let a = s.abs();
    if a == 0.0 {
        "0 s".to_owned()
    } else if a < 1e-6 {
        format!("{:.0} ns", s * 1e9)
    } else if a < 1e-3 {
        format!("{:.1} µs", s * 1e6)
    } else if a < 1.0 {
        format!("{:.1} ms", s * 1e3)
    } else {
        format!("{s:.2} s")
    }
}

fn pct(x: Option<f64>) -> String {
    x.map_or_else(|| "–".to_owned(), |x| format!("{:.1}%", x * 100.0))
}

fn f(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// The baseline's entry for `slug`.
fn baseline_entry<'a>(baseline: Option<&'a Value>, slug: &str) -> Option<&'a Value> {
    baseline?["scenarios"]
        .as_array()?
        .iter()
        .find(|s| s["slug"] == slug)
}

/// Run-time change against the baseline, as text; notes a different step count, which makes
/// the times incomparable.
fn vs_baseline(s: &Value, base: Option<&Value>) -> String {
    let Some(base) = base else {
        return "–".to_owned();
    };
    let (Some(now), Some(then)) = (f(&s["run_s"]["median"]), f(&base["run_s"]["median"])) else {
        return "–".to_owned();
    };
    let mut out = format!("{:+.1}%", (now / then - 1.0) * 100.0);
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

/// The digest: a header, a table of every scenario, the failures, then a short profile of each
/// scenario unless `brief`.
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
    let _ = writeln!(
        out,
        "{} build · {} ({}, {}) · commit {}{} · {} timed rep(s), {} warm-up · GPU timestamps {}",
        results["build"].as_str().unwrap_or("?"),
        a["name"].as_str().unwrap_or("unknown adapter"),
        a["backend"].as_str().unwrap_or("?"),
        a["driver"]
            .as_str()
            .filter(|d| !d.is_empty())
            .unwrap_or("unknown driver"),
        git["commit"].as_str().unwrap_or("?"),
        if git["dirty"] == true {
            " (uncommitted changes)"
        } else {
            ""
        },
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
        let _ = writeln!(
            out,
            "\nBaseline: commit {} ({}).",
            b["git"]["commit"].as_str().unwrap_or("?"),
            b["source"].as_str().unwrap_or("saved results")
        );
    }

    let _ = writeln!(
        out,
        "\n| scenario | result | steps | run (median) | steps/s | Mcell/s | GPU busy | sync stall | vs baseline |\n|---|---|---:|---:|---:|---:|---:|---:|---|"
    );
    for s in &scenarios {
        let slug = s["slug"].as_str().unwrap_or("?");
        let result = if s["passed"] == true {
            "PASS"
        } else if s["error"].is_string() {
            "ERROR"
        } else {
            "FAIL"
        };
        let gpu = first_gpu(s);
        let _ = writeln!(
            out,
            "| {slug} | {result} | {} | {} | {} | {} | {} | {} | {} |",
            s["steps"]
                .as_u64()
                .map_or("–".to_owned(), |n| n.to_string()),
            f(&s["run_s"]["median"]).map_or("–".to_owned(), fmt_s),
            f(&s["steps_per_s"]).map_or("–".to_owned(), |v| format!("{v:.0}")),
            f(&s["mcell_updates_per_s"]).map_or("–".to_owned(), |v| format!("{v:.0}")),
            pct(gpu.and_then(|g| f(&g["busy_share"]))),
            pct(gpu.and_then(|g| f(&g["idle"]["sync_stall"]["share"]))),
            vs_baseline(s, baseline_entry(baseline, slug)),
        );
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
            scenario_markdown(&mut out, s);
        }
    }
    out
}

fn scenario_markdown(out: &mut String, s: &Value) {
    let _ = writeln!(
        out,
        "\n## {}: {}\n",
        s["slug"].as_str().unwrap_or("?"),
        if s["passed"] == true { "PASS" } else { "FAIL" }
    );
    let grid = s["grid"]
        .as_array()
        .map(|g| {
            g.iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("×")
        })
        .unwrap_or_else(|| "?".to_owned());
    let _ = writeln!(
        out,
        "{} · grid {grid} · stop: {}",
        s["label"].as_str().unwrap_or(""),
        stop_text(&s["stop"])
    );
    let Some(median) = f(&s["run_s"]["median"]) else {
        return;
    };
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
    let _ = writeln!(
        out,
        "- {} steps ({} simulated) in {}{spread}; build {}; {:.0} steps/s",
        s["steps"],
        fmt_s(f(&s["sim_time_s"]).unwrap_or(0.0)),
        fmt_s(median),
        fmt_s(f(&s["build_s"]).unwrap_or(0.0)),
        f(&s["steps_per_s"]).unwrap_or(0.0),
    );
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
        return;
    }
    for g in p["gpu"].as_array().into_iter().flatten() {
        let idle = |k: &str| {
            let i = &g["idle"][k];
            format!(
                "{} {} ({} gaps, longest {})",
                k.replace('_', " "),
                pct(f(&i["share"])),
                i["count"],
                fmt_s(f(&i["max_s"]).unwrap_or(0.0))
            )
        };
        let _ = writeln!(
            out,
            "- GPU {}: busy {} of the run, {} of that inside timed passes{}; idle: {}, {}, {}",
            g["device"],
            pct(f(&g["busy_share"])),
            pct(f(&g["in_passes_share_of_busy"])),
            if g["whole_command_buffers"] == true {
                ""
            } else {
                " (busy measured from first to last pass)"
            },
            idle("sync_stall"),
            idle("queued"),
            idle("starved"),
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
    let list = |key: &str| -> String {
        p[key]
            .as_array()
            .into_iter()
            .flatten()
            .map(|x| {
                format!(
                    "{} {} ×{} mean {}",
                    x["name"].as_str().unwrap_or("?"),
                    pct(f(&x["share"])),
                    x["count"],
                    fmt_s(f(&x["mean_us"]).unwrap_or(0.0) * 1e-6),
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let passes = list("gpu_passes");
    if !passes.is_empty() {
        let _ = writeln!(out, "- GPU passes by time: {passes}");
    }
    let scopes = list("cpu_scopes");
    if !scopes.is_empty() {
        let _ = writeln!(out, "- CPU scopes by time: {scopes}");
    }
    let sub = &p["submissions"];
    if sub["count"].as_u64().unwrap_or(0) > 0 {
        let us = |k: &str| fmt_s(f(&sub[k]).unwrap_or(0.0) * 1e-6);
        let _ = writeln!(
            out,
            "- {} submissions, median: submit call {}, queued {}, on GPU {}, completion seen {} later",
            sub["count"],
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
            "steps_per_s": steps as f64 / run_s, "mcell_updates_per_s": 1.0,
            "metrics": [{"name": "Z0", "measured": "49 Ω", "expected": "50 Ω", "error": "2%",
                         "status": if passed { "pass" } else { "fail" }}],
            "profile": null,
        })
    }

    #[test]
    fn digest_compares_with_the_baseline_and_lists_failures() {
        let results = json!({
            "passed": 1, "build": "release", "adapter": {"name": "Test GPU", "backend": "Vulkan"},
            "git": {"commit": "abc1234", "dirty": false}, "gpu_timestamps": true,
            "options": {"reps": 1, "warmup": 0, "steps": null},
            "scenarios": [scenario("a/fast", 0.9, 100, true), scenario("a/broken", 1.0, 120, false)],
        });
        let baseline = json!({
            "git": {"commit": "0ld0001"}, "source": "latest.json",
            "scenarios": [scenario("a/fast", 1.0, 100, true), scenario("a/broken", 1.0, 100, true)],
        });
        let md = markdown(&results, Some(&baseline), false);
        assert!(md.starts_with("# bench_scenarios: 1/2 passed"), "{md}");
        assert!(md.contains("| a/fast | PASS | 100 | 900.0 ms |"), "{md}");
        assert!(md.contains("-10.0%"), "{md}");
        assert!(md.contains("+0.0% (steps 100 → 120) (now fails)"), "{md}");
        assert!(
            md.contains("- **a/broken**: Z0 fail = 49 Ω (expected 50 Ω, error 2%);"),
            "{md}"
        );
        assert!(md.contains("## a/fast: PASS"), "{md}");
        assert!(!markdown(&results, None, true).contains("## a/fast"));
    }
}
