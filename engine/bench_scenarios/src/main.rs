//! Runs the RF validation scenarios, checks that each passes, and reports how long it took and
//! where its GPU time went.
//!
//! With no selection it runs every scenario once, each exactly as its validation test does (the
//! registry's stop rule), as a regression and timing sweep. Naming one scenario is the
//! optimisation loop: a warm-up run, then several timed repetitions, compared against the
//! previous run's results.
//!
//! Every run writes `results.json`, `summary.md` and, with `--trace`, one Chrome trace per
//! scenario (open in ui.perfetto.dev) to its own folder under `target/bench`, and prints the
//! summary. Build with `--release`: debug timings mean little.
//!
//! ```text
//! cargo run -p bench_scenarios --release                         # every scenario
//! cargo run -p bench_scenarios --release -- -n microstrip coax_via
//! cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz --trace
//! cargo run -p bench_scenarios --release -- --list
//! ```

mod report;
mod run;

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    time::{SystemTime, UNIX_EPOCH},
};

use clap::{Parser, ValueEnum, builder::PossibleValuesParser};
use ec_fdtd_scenarios::{ScenarioId, StopRule};
use gpu_common::{GpuContext, profiler};
use serde_json::{Value, json};

use crate::run::{RunOptions, run_scenario};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Format {
    /// The Markdown digest.
    Md,
    /// The full results as JSON.
    Json,
    /// Nothing; the files are still written.
    None,
}

fn namespaces() -> Vec<&'static str> {
    let mut seen = Vec::new();
    for id in ScenarioId::ALL {
        if !seen.contains(&id.namespace()) {
            seen.push(id.namespace());
        }
    }
    seen
}

#[derive(Parser, Debug)]
#[command(about = "Runs the RF validation scenarios and reports pass/fail, timing and GPU profile")]
struct Args {
    /// Run every scenario in these namespaces (the part of a slug before '/'). See --list.
    #[arg(short, long, num_args = 1.., value_parser = PossibleValuesParser::new(namespaces()))]
    namespace: Vec<String>,

    /// Run these scenarios, by slug such as `microstrip/fr4_50ohm`. A trailing `*` matches a
    /// prefix: `coax_via/cells_*`.
    #[arg(short, long, num_args = 1..)]
    scenario: Vec<String>,

    /// List the scenarios by namespace, with their stop rules, and exit.
    #[arg(long)]
    list: bool,

    /// Timed repetitions per scenario [default: 1, or 3 for a single scenario].
    #[arg(long)]
    reps: Option<usize>,

    /// Untimed runs before the timed ones [default: 0, or 1 for a single scenario].
    #[arg(long)]
    warmup: Option<usize>,

    /// Run exactly this many steps instead of each scenario's stop rule, so every repetition and
    /// every compared run does the same work. Pass/fail is still reported but may not mean much.
    #[arg(long)]
    steps: Option<usize>,

    /// Also write each scenario's median repetition as a Chrome trace (ui.perfetto.dev).
    #[arg(long)]
    trace: bool,

    /// Time without the profiler: no GPU breakdown, no traces.
    #[arg(long)]
    no_profile: bool,

    /// Results to compare against: a `results.json`, or `last` for the previous run.
    #[arg(long, default_value = "last")]
    baseline: String,

    /// Don't compare against a baseline.
    #[arg(long)]
    no_baseline: bool,

    /// Folder for this run's files [default: target/bench/<unix time>].
    #[arg(long)]
    out: Option<PathBuf>,

    /// What to print on stdout.
    #[arg(long, value_enum, default_value_t = Format::Md)]
    format: Format,

    /// Only the table and failures, without each scenario's profile.
    #[arg(long)]
    brief: bool,
}

/// The scenarios `args` selects, in registry order; all of them if it selects none.
fn select(args: &Args) -> Result<Vec<ScenarioId>, String> {
    if args.namespace.is_empty() && args.scenario.is_empty() {
        return Ok(ScenarioId::ALL.to_vec());
    }
    let mut chosen = BTreeSet::new();
    for ns in &args.namespace {
        chosen.extend(
            ScenarioId::ALL
                .iter()
                .enumerate()
                .filter(|(_, id)| id.namespace() == ns)
                .map(|(i, _)| i),
        );
    }
    for pattern in &args.scenario {
        let matches: Vec<usize> = ScenarioId::ALL
            .iter()
            .enumerate()
            .filter(|(_, id)| match pattern.strip_suffix('*') {
                Some(prefix) => id.slug().starts_with(prefix),
                None => id.slug() == pattern,
            })
            .map(|(i, _)| i)
            .collect();
        if matches.is_empty() {
            return Err(format!(
                "no scenario matches `{pattern}`; run with --list to see them"
            ));
        }
        chosen.extend(matches);
    }
    Ok(chosen.into_iter().map(|i| ScenarioId::ALL[i]).collect())
}

fn stop_rule_text(rule: StopRule) -> String {
    match rule {
        StopRule::RecommendedSteps => "recommended steps".to_owned(),
        StopRule::Steps(n) => format!("{n} steps"),
        StopRule::EnergyDecay {
            decay_db,
            max_time_s,
        } => format!(
            "energy decay to {decay_db} dB (max {:.1} ns)",
            max_time_s * 1e9
        ),
    }
}

fn list() {
    let mut ns = "";
    for id in ScenarioId::ALL {
        if id.namespace() != ns {
            ns = id.namespace();
            println!("\n{ns}  ({})", id.category());
        }
        println!(
            "  {:<36} {:<48} {}",
            id.slug(),
            id.label(),
            stop_rule_text(id.default_config().stop_rule())
        );
    }
}

/// `<workspace>/target`, or `CARGO_TARGET_DIR`.
fn target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
            let workspace = crate_dir.ancestors().nth(2).unwrap_or(crate_dir);
            workspace.join("target")
        })
}

fn git_info() -> Value {
    let dir = env!("CARGO_MANIFEST_DIR");
    let run = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
    };
    json!({
        "commit": run(&["rev-parse", "--short", "HEAD"]),
        "branch": run(&["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": run(&["status", "--porcelain"]).map(|s| !s.is_empty()),
    })
}

fn load_baseline(args: &Args, latest: &Path) -> Option<Value> {
    if args.no_baseline {
        return None;
    }
    let path = if args.baseline == "last" {
        latest.to_path_buf()
    } else {
        PathBuf::from(&args.baseline)
    };
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            if args.baseline != "last" {
                eprintln!("warning: can't read baseline {}: {e}", path.display());
            }
            return None;
        }
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(mut v) => {
            v["source"] = json!(path.display().to_string());
            Some(v)
        }
        Err(e) => {
            eprintln!("warning: baseline {} isn't valid JSON: {e}", path.display());
            None
        }
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    if args.list {
        list();
        return ExitCode::SUCCESS;
    }
    let ids = match select(&args) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let focused = ids.len() == 1;
    let options = RunOptions {
        warmup: args.warmup.unwrap_or(if focused { 1 } else { 0 }),
        reps: args.reps.unwrap_or(if focused { 3 } else { 1 }).max(1),
        stop: args.steps.map(StopRule::Steps),
        profile: !args.no_profile,
    };

    let bench_dir = target_dir().join("bench");
    let latest = bench_dir.join("latest.json");
    let baseline = load_baseline(&args, &latest);
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let out_dir = args
        .out
        .clone()
        .unwrap_or_else(|| bench_dir.join(started.to_string()));
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("error: can't create {}: {e}", out_dir.display());
        return ExitCode::from(2);
    }

    let ctx = match pollster::block_on(GpuContext::new(None, Some("bench_scenarios"))) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("error: no GPU: {e}");
            return ExitCode::from(2);
        }
    };
    if options.profile {
        profiler::set_sessions_only(true);
        profiler::set_enabled(true);
    }
    let adapter = ctx.adapter_info().map_or(Value::Null, |a| {
        json!({
            "name": a.name,
            "backend": format!("{:?}", a.backend),
            "device_type": format!("{:?}", a.device_type),
            "driver": a.driver,
            "driver_info": a.driver_info,
        })
    });

    let mut scenarios = Vec::new();
    let mut passed = 0;
    for (i, &id) in ids.iter().enumerate() {
        eprint!("[{}/{}] {} ... ", i + 1, ids.len(), id.slug());
        let run = run_scenario(&ctx, id, options);
        let summary = run.profile.as_ref().map(|b| b.summary());
        let trace = match (&run.profile, args.trace) {
            (Some(batch), true) => {
                let path = out_dir.join(format!("{}.trace.json", id.slug().replace('/', "__")));
                match fs::write(&path, profiler::chrome_trace(batch)) {
                    Ok(()) => Some(path.display().to_string()),
                    Err(e) => {
                        eprintln!("warning: can't write {}: {e}", path.display());
                        None
                    }
                }
            }
            _ => None,
        };
        let entry = report::scenario_json(&run, summary.as_ref(), trace.as_deref());
        if run.passed() {
            passed += 1;
        }
        eprintln!(
            "{} in {}",
            if run.passed() { "pass" } else { "FAIL" },
            run.median()
                .map_or("–".to_owned(), |r| report::fmt_s(r.run_s))
        );
        // Drop the profile before the next scenario: one scenario's records can be large.
        drop(run);
        scenarios.push(entry);
    }

    let results = json!({
        "tool": "bench_scenarios",
        "schema": report::SCHEMA,
        "started_unix_s": started,
        "build": if cfg!(debug_assertions) { "debug" } else { "release" },
        "git": git_info(),
        "adapter": adapter,
        "gpu_timestamps": ctx.supports_gpu_timestamps(),
        "options": {
            "warmup": options.warmup,
            "reps": options.reps,
            "steps": args.steps,
            "profile": options.profile,
        },
        "passed": passed,
        "failed": ids.len() - passed,
        "scenarios": scenarios,
    });
    let digest = report::markdown(&results, baseline.as_ref(), args.brief);
    let json_text = serde_json::to_string_pretty(&results).unwrap_or_default();
    for (name, text) in [("results.json", &json_text), ("summary.md", &digest)] {
        if let Err(e) = fs::write(out_dir.join(name), text) {
            eprintln!("warning: can't write {name}: {e}");
        }
    }
    // The next run's default baseline. Partial runs only replace the scenarios they ran.
    let merged = merge_latest(&latest, &results);
    if let Err(e) = fs::write(
        &latest,
        serde_json::to_string_pretty(&merged).unwrap_or_default(),
    ) {
        eprintln!("warning: can't write {}: {e}", latest.display());
    }

    match args.format {
        Format::Md => print!("{digest}"),
        Format::Json => println!("{json_text}"),
        Format::None => {}
    }
    eprintln!("wrote {}", out_dir.display());
    if passed == ids.len() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `results` over the previous `latest` results: scenarios this run didn't select keep their
/// older entries, so `--baseline last` still finds them.
fn merge_latest(latest: &Path, results: &Value) -> Value {
    let Some(old) = fs::read_to_string(latest)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(|v| v["schema"] == results["schema"])
    else {
        return results.clone();
    };
    let fresh = results["scenarios"].as_array().cloned().unwrap_or_default();
    let mut merged: Vec<Value> = old["scenarios"].as_array().cloned().unwrap_or_default();
    for s in fresh {
        match merged.iter_mut().find(|m| m["slug"] == s["slug"]) {
            Some(m) => *m = s,
            None => merged.push(s),
        }
    }
    let mut out = results.clone();
    let passed = merged.iter().filter(|s| s["passed"] == true).count();
    out["passed"] = json!(passed);
    out["failed"] = json!(merged.len() - passed);
    out["scenarios"] = Value::Array(merged);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(cli: &[&str]) -> Args {
        Args::try_parse_from(std::iter::once("bench_scenarios").chain(cli.iter().copied()))
            .expect("valid arguments")
    }

    #[test]
    fn selects_all_by_namespace_by_slug_and_by_prefix_in_registry_order() {
        assert_eq!(select(&args(&[])).unwrap().len(), ScenarioId::ALL.len());
        assert_eq!(
            select(&args(&["-n", "antenna"])).unwrap(),
            [ScenarioId::PatchAntenna10Ghz, ScenarioId::SlotAntenna10Ghz]
        );
        assert_eq!(
            select(&args(&["-s", "coax_via/cells_*", "core/dipole"])).unwrap(),
            [
                ScenarioId::Dipole,
                ScenarioId::CoaxVia200um,
                ScenarioId::CoaxVia100um,
                ScenarioId::CoaxVia50um,
                ScenarioId::CoaxVia25um,
            ]
        );
        assert!(select(&args(&["-s", "no/such"])).is_err());
        assert!(Args::try_parse_from(["bench_scenarios", "-n", "nonsense"]).is_err());
    }

    #[test]
    fn latest_keeps_scenarios_a_partial_run_skipped() {
        let dir = std::env::temp_dir().join(format!("bench_scenarios_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let latest = dir.join("latest.json");
        let old = json!({"schema": report::SCHEMA, "scenarios": [
            {"slug": "a", "passed": true}, {"slug": "b", "passed": true}]});
        fs::write(&latest, old.to_string()).unwrap();
        let fresh =
            json!({"schema": report::SCHEMA, "scenarios": [{"slug": "b", "passed": false}]});
        let merged = merge_latest(&latest, &fresh);
        assert_eq!(merged["scenarios"][0]["slug"], "a");
        assert_eq!(merged["scenarios"][1]["passed"], false);
        assert_eq!(merged["passed"], 1);
        assert_eq!(merged["failed"], 1);
        let _ = fs::remove_dir_all(dir);
    }
}
