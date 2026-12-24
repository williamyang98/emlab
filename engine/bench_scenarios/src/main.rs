//! Runs the RF validation scenarios, checks that each passes, and reports how long it took and
//! where its GPU time went.
//!
//! With no selection it runs every scenario once, each exactly as its validation test does (the
//! registry's stop rule), as a regression and timing sweep. Naming one scenario is the
//! optimisation loop: a warm-up run, then several timed repetitions, compared against the
//! newest earlier compatible run of each scenario.
//!
//! Every run writes `results.json`, `summary.md` and, with `--trace`, one Chrome trace per
//! scenario (open in ui.perfetto.dev) to its own folder, named by its date and commit, and is
//! added to an index of runs (see [`history`]); it prints the summary. Build with `--release`:
//! debug timings mean little. The workflow is described in `web_app/docs/guide/benchmark.md`.
//!
//! ```text
//! cargo run -p bench_scenarios --release                         # every scenario
//! cargo run -p bench_scenarios --release -- -n microstrip coax_via
//! cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz --trace
//! cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz -m "fused kernels" --tag fused
//! cargo run -p bench_scenarios --release -- --list
//! cargo run -p bench_scenarios --release -- runs
//! cargo run -p bench_scenarios --release -- timeline pool_trace/two_layer_pair --from 200 --to 500
//! cargo run -p bench_scenarios --release -- diff before-fusion fused   # two saved runs, no GPU
//! ```
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
    time::{SystemTime, UNIX_EPOCH},
};

use bench_scenarios::run::{BenchTarget, RunOptions, run_scenario, run_scenario_2d, run_scenario_pool};
use bench_scenarios::{history, parallel::{Timeline, timeline_text}, pool::PoolScenarioId, report};
use clap::{Parser, Subcommand, ValueEnum, builder::PossibleValuesParser};
use ec_fdtd_scenarios::{ScenarioId, StopRule, Tier};
use electrostatic_2d_scenarios::Scenario2dId;
use gpu_common::{GpuContext, profiler};
use serde_json::{Value, json};

/// Counts memory by the scope that allocated it, for `mem_track::snapshot`.
#[global_allocator]
static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Format {
    /// The Markdown digest.
    Md,
    /// The full results as JSON.
    Json,
    /// Nothing; the files are still written.
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SolverFilter {
    /// Everything.
    All,
    /// Only 3D EC-FDTD scenarios (GPU).
    #[value(name = "3d", alias = "ec_fdtd_3d")]
    Fdtd3d,
    /// Only 2D electrostatic scenarios (CPU-only, no GPU needed).
    #[value(name = "2d", alias = "electrostatic_2d")]
    Electrostatic2d,
    /// Only what the app runs on its job pool, and how well it uses the threads (CPU-only).
    #[value(name = "pool", alias = "job_pool")]
    Pool,
}

fn all_targets() -> Vec<BenchTarget> {
    ScenarioId::ALL
        .iter()
        .copied()
        .map(BenchTarget::Fdtd3d)
        .chain(
            Scenario2dId::ALL
                .iter()
                .copied()
                .map(BenchTarget::Electrostatic2d),
        )
        .chain(PoolScenarioId::ALL.map(BenchTarget::Pool))
        .collect()
}

fn namespaces() -> Vec<&'static str> {
    let mut seen = Vec::new();
    for t in all_targets() {
        let ns = t.namespace();
        if !seen.contains(&ns) {
            seen.push(ns);
        }
    }
    seen
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// List recorded runs, newest last.
    Runs {
        /// How many of the newest runs to show.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// `tag NAME RUN` names a run (a run id, a prefix of one, or another tag); `tag NAME --remove`
    /// removes the name. A tagged run can be a --baseline and survives `prune`. Tagging another
    /// run with the same name moves it.
    Tag {
        name: String,
        #[arg(required_unless_present = "remove")]
        run: Option<String>,
        /// Remove the tag instead.
        #[arg(long)]
        remove: bool,
    },
    /// Delete old runs' folders, keeping the newest and every tagged run.
    Prune {
        /// How many of the newest runs to keep.
        #[arg(long, default_value_t = 20)]
        keep: usize,
        /// Only delete their traces, keeping their results and summaries.
        #[arg(long)]
        traces_only: bool,
        /// List what would be deleted, and delete nothing.
        #[arg(long)]
        dry_run: bool,
    },
    /// Show what every thread did between two times of a saved run: a chart, and each thread's jobs with their longest
    /// steps. Runs nothing.
    Timeline {
        /// A scenario's slug, or a `.trace.json` file.
        scenario: String,
        /// A tag, a run id or a unique prefix of one [default: the newest with a trace of the scenario].
        #[arg(long)]
        run: Option<String>,
        /// Milliseconds since the start of the run.
        #[arg(long)]
        from: Option<f64>,
        #[arg(long)]
        to: Option<f64>,
    },
    /// Compare two saved runs without running anything: the summary of NEW against BASE. Each is
    /// a tag, a run id or a unique prefix of one, or a `results.json` path.
    Diff {
        base: String,
        new: String,
        /// Only these namespaces.
        #[arg(short, long, num_args = 1.., value_parser = PossibleValuesParser::new(namespaces()))]
        namespace: Vec<String>,
        /// Only these scenarios, by slug; a trailing `*` matches a prefix.
        #[arg(short, long, num_args = 1..)]
        scenario: Vec<String>,
        /// Only the table and failures, without each scenario's profile.
        #[arg(long)]
        brief: bool,
        /// What to print: the summary, or NEW's results with BASE's matching scenario under
        /// each one's `"baseline"`.
        #[arg(long, value_enum, default_value_t = Format::Md)]
        format: Format,
    },
}

#[derive(Parser, Debug)]
#[command(about = "Runs the RF validation scenarios and reports pass/fail, timing and GPU profile")]
struct Args {
    #[command(subcommand)]
    command: Option<Cmd>,

    /// Where runs are kept [default: $BENCH_DIR, else target/bench].
    #[arg(long, global = true)]
    dir: Option<PathBuf>,

    /// Restrict to one solver (`3d`, `2d` or `pool`).
    #[arg(long, value_enum, default_value_t = SolverFilter::All)]
    solver: SolverFilter,

    /// Run every scenario in these namespaces (the part of a slug before '/'). See --list.
    #[arg(short, long, num_args = 1.., value_parser = PossibleValuesParser::new(namespaces()))]
    namespace: Vec<String>,

    /// Run these scenarios, by slug such as `microstrip/fr4_50ohm`. A trailing `*` matches a
    /// prefix: `coax_via/cells_*`.
    #[arg(short, long, num_args = 1..)]
    scenario: Vec<String>,

    /// List the scenarios by namespace, with their stop rules and tiers, and exit.
    #[arg(long)]
    list: bool,

    /// Leave out scenarios declared slower than this tier.
    #[arg(long, value_parser = PossibleValuesParser::new(Tier::ALL.map(Tier::name)))]
    max_tier: Option<String>,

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

    /// Also write each scenario's median repetition as a Chrome trace (ui.perfetto.dev). Scenarios of the job pool
    /// always do, as theirs are small.
    #[arg(long)]
    trace: bool,

    /// Time without the profiler: no GPU breakdown, no traces.
    #[arg(long)]
    no_profile: bool,

    /// Also profile the build phase (CPU call tree and GPU passes during setup/meshing/baking).
    #[arg(long)]
    profile_build: bool,

    /// Also list the source lines that hold CPU memory at the end of each run. Slows allocations
    /// down a little. Build with `--profile profiling` for the line numbers.
    #[arg(long)]
    memory_lines: bool,

    /// What to compare against: `last` (each scenario's newest earlier compatible run that
    /// passed it), a tag, a run id or a prefix of one, or a `results.json` file.
    #[arg(long, default_value = "last")]
    baseline: String,

    /// Don't compare against a baseline.
    #[arg(long)]
    no_baseline: bool,

    /// A description of this run, kept with it and shown in its summary and in `runs`.
    #[arg(short, long)]
    message: Option<String>,

    /// Tag this run (see the `tag` command).
    #[arg(long)]
    tag: Option<String>,

    /// Folder for this run's files [default: <bench dir>/<run id>].
    #[arg(long)]
    out: Option<PathBuf>,

    /// What to print on stdout.
    #[arg(long, value_enum, default_value_t = Format::Md)]
    format: Format,

    /// Only the table and failures, without each scenario's profile.
    #[arg(long)]
    brief: bool,
}

/// The scenarios `args` selects, in registry order (all of them if it names none), without
/// those slower than `--max-tier`.
fn select(args: &Args) -> Result<Vec<BenchTarget>, String> {
    let max_tier = args
        .max_tier
        .as_deref()
        .and_then(|name| Tier::ALL.into_iter().find(|t| t.name() == name))
        .unwrap_or(Tier::Long);
    Ok(select_by_name(args)?
        .into_iter()
        .filter(|t| match t {
            BenchTarget::Fdtd3d(id) => id.bench().tier <= max_tier,
            BenchTarget::Electrostatic2d(_) | BenchTarget::Pool(_) => true,
        })
        .collect())
}

fn select_by_name(args: &Args) -> Result<Vec<BenchTarget>, String> {
    let pool: Vec<BenchTarget> = all_targets()
        .into_iter()
        .filter(|t| match args.solver {
            SolverFilter::All => true,
            SolverFilter::Fdtd3d => matches!(t, BenchTarget::Fdtd3d(_)),
            SolverFilter::Electrostatic2d => matches!(t, BenchTarget::Electrostatic2d(_)),
            SolverFilter::Pool => matches!(t, BenchTarget::Pool(_)),
        })
        .collect();
    if args.namespace.is_empty() && args.scenario.is_empty() {
        return Ok(pool);
    }
    let mut chosen = BTreeSet::new();
    for ns in &args.namespace {
        chosen.extend(
            pool.iter()
                .enumerate()
                .filter(|(_, t)| t.namespace() == ns)
                .map(|(i, _)| i),
        );
    }
    for pattern in &args.scenario {
        let matches: Vec<usize> = pool
            .iter()
            .enumerate()
            .filter(|(_, t)| slug_matches(t.slug(), pattern))
            .map(|(i, _)| i)
            .collect();
        if matches.is_empty() {
            return Err(format!(
                "no scenario matches `{pattern}`; run with --list to see them"
            ));
        }
        chosen.extend(matches);
    }
    Ok(chosen.into_iter().map(|i| pool[i]).collect())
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

fn list(solver: SolverFilter) {
    if matches!(solver, SolverFilter::All | SolverFilter::Fdtd3d) {
        let mut ns = "";
        for id in ScenarioId::ALL {
            if id.namespace() != ns {
                ns = id.namespace();
                println!("\n{ns}  ({} · ec_fdtd_3d)", id.category());
            }
            println!(
                "  {:<36} {:<48} {:<9} {}",
                id.slug(),
                id.label(),
                id.bench().tier.name(),
                stop_rule_text(id.default_config().stop_rule())
            );
        }
    }
    if matches!(solver, SolverFilter::All | SolverFilter::Electrostatic2d) {
        let mut ns = "";
        for &id in Scenario2dId::ALL {
            let cur_ns = id.category().slug();
            if cur_ns != ns {
                ns = cur_ns;
                println!("\n{ns}  ({} · electrostatic_2d)", id.category().label());
            }
            println!("  {:<36} {:<48} cpu", id.slug(), id.title());
        }
    }
    if matches!(solver, SolverFilter::All | SolverFilter::Pool) {
        let mut ns = "";
        for id in PoolScenarioId::ALL {
            if id.namespace() != ns {
                ns = id.namespace();
                println!("\n{ns}  (job_pool)");
            }
            println!("  {:<36} {:<48} cpu", id.slug(), id.title());
        }
    }
}

/// `--dir`, else `BENCH_DIR`, else `<workspace>/target/bench` (or `CARGO_TARGET_DIR/bench`).
fn bench_dir(args: &Args) -> PathBuf {
    if let Some(dir) = &args.dir {
        return dir.clone();
    }
    if let Some(dir) = std::env::var_os("BENCH_DIR") {
        return PathBuf::from(dir);
    }
    std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_dir().join("target"))
        .join("bench")
}

fn workspace_dir() -> PathBuf {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    crate_dir
        .ancestors()
        .nth(2)
        .unwrap_or(crate_dir)
        .to_path_buf()
}

fn show(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// `bench_scenarios runs`: the newest `limit` runs, oldest first.
fn list_runs(dir: &Path, limit: usize) -> ExitCode {
    let index = history::read_index(dir);
    if index.is_empty() {
        println!("no runs recorded in {}", dir.display());
        return ExitCode::SUCCESS;
    }
    let tags = history::read_tags(dir);
    println!("| run | passed | build | description | tags |\n|---|---:|---|---|---|");
    for e in &index[index.len().saturating_sub(limit)..] {
        let id = show(&e["id"]);
        let tagged: Vec<&str> = tags
            .iter()
            .filter(|(_, run)| **run == id)
            .map(|(name, _)| name.as_str())
            .collect();
        let changes = e["git"]["changes"]
            .as_str()
            .map_or(String::new(), |c| format!(" (changes {c})"));
        println!(
            "| {id}{changes} | {}/{} | {}{}{}{} | {} | {} |",
            show(&e["passed"]),
            show(&e["scenarios"]),
            show(&e["compat"]["build"]),
            e["compat"]["steps"]
                .as_u64()
                .map_or(String::new(), |n| format!(", {n} steps")),
            if e["compat"]["profile"] == false {
                ", no profile"
            } else {
                ""
            },
            if e["compat"]["memory_lines"] == true {
                ", memory lines"
            } else {
                ""
            },
            show(&e["description"]),
            tagged.join(", "),
        );
    }
    println!("\n{} run(s) in {}", index.len(), dir.display());
    ExitCode::SUCCESS
}

/// `bench_scenarios tag`.
fn tag(dir: &Path, run: &str, name: &str, remove: bool) -> ExitCode {
    let mut tags = history::read_tags(dir);
    if remove {
        if tags.remove(name).is_none() {
            eprintln!("error: no tag `{name}`");
            return ExitCode::from(2);
        }
    } else {
        let index = history::read_index(dir);
        let id = match history::find_run(dir, &index, run) {
            Ok(e) => show(&e["id"]),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        println!("{name} → {id}");
        tags.insert(name.to_owned(), id);
    }
    match history::write_tags(dir, &tags) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: can't write tags: {e}");
            ExitCode::from(2)
        }
    }
}

fn trace_name(slug: &str) -> String {
    format!("{}.trace.json", slug.replace('/', "__"))
}

/// The trace of `scenario` in the run of that name, or in the newest run that has one.
fn find_trace(dir: &Path, scenario: &str, run: Option<&str>) -> Result<PathBuf, String> {
    if scenario.ends_with(".trace.json") {
        return Ok(PathBuf::from(scenario));
    }
    let index = history::read_index(dir);
    let runs: Vec<&Value> = match run {
        Some(name) => vec![history::find_run(dir, &index, name)?],
        None => index.iter().rev().collect(),
    };
    let traces = runs.iter().filter_map(|run| Some(dir.join(run["folder"].as_str()?).join(trace_name(scenario))));
    traces.into_iter().find(|path| path.exists()).ok_or_else(|| {
        format!("no trace of `{scenario}` there; run `-s {scenario} --trace` first, and see --list for the names")
    })
}

/// `bench_scenarios timeline`.
fn timeline(dir: &Path, scenario: &str, run: Option<&str>, window_ms: [Option<f64>; 2]) -> ExitCode {
    let text = find_trace(dir, scenario, run).and_then(|path| {
        let trace = fs::read_to_string(&path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
        let text = timeline_text(&Timeline::from_chrome_trace(&trace)?, window_ms.map(|ms| ms.map(|ms| ms * 1e-3)))?;
        Ok(format!("{}\n{text}", path.display()))
    });
    match text {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

/// `bench_scenarios prune`.
fn prune(dir: &Path, keep: usize, traces_only: bool, dry_run: bool) -> ExitCode {
    let index = history::read_index(dir);
    let doomed = history::prune_candidates(&index, &history::read_tags(dir), keep);
    if doomed.is_empty() {
        println!(
            "nothing to prune: {} run(s), keeping {keep} and every tagged run",
            index.len()
        );
        return ExitCode::SUCCESS;
    }
    let folder = |id: &str| {
        index
            .iter()
            .find(|e| e["id"] == id)
            .and_then(|e| e["folder"].as_str())
            .map(|f| dir.join(f))
    };
    let mut failed = false;
    for id in &doomed {
        let Some(path) = folder(id) else { continue };
        if traces_only {
            let traces: Vec<PathBuf> = fs::read_dir(&path)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.to_string_lossy().ends_with(".trace.json"))
                .collect();
            for t in traces {
                println!(
                    "{} {}",
                    if dry_run { "would delete" } else { "delete" },
                    t.display()
                );
                if !dry_run && let Err(e) = fs::remove_file(&t) {
                    eprintln!("warning: {}: {e}", t.display());
                    failed = true;
                }
            }
        } else {
            println!(
                "{} {}",
                if dry_run { "would delete" } else { "delete" },
                path.display()
            );
            if !dry_run
                && path.exists()
                && let Err(e) = fs::remove_dir_all(&path)
            {
                eprintln!("warning: {}: {e}", path.display());
                failed = true;
            }
        }
    }
    if !traces_only && !dry_run {
        let kept: Vec<Value> = index
            .into_iter()
            .filter(|e| !doomed.iter().any(|id| e["id"] == id.as_str()))
            .collect();
        if let Err(e) = history::write_index(dir, &kept) {
            eprintln!("error: can't rewrite the run index: {e}");
            return ExitCode::from(2);
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Whether `slug` is `pattern`, or starts with it when it ends in `*`.
fn slug_matches(slug: &str, pattern: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => slug.starts_with(prefix),
        None => slug == pattern,
    }
}

/// `new`'s results cut to the scenarios selected by namespace and slug (all if neither is
/// given).
fn filter_scenarios(results: &mut Value, namespaces: &[String], patterns: &[String]) {
    if namespaces.is_empty() && patterns.is_empty() {
        return;
    }
    let keep = |s: &Value| {
        let slug = s["slug"].as_str().unwrap_or_default();
        let ns = slug.split_once('/').map_or(slug, |(ns, _)| ns);
        namespaces.iter().any(|n| n == ns) || patterns.iter().any(|p| slug_matches(slug, p))
    };
    let kept: Vec<Value> = results["scenarios"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| keep(s))
        .cloned()
        .collect();
    let passed = kept.iter().filter(|s| s["passed"] == true).count();
    results["passed"] = json!(passed);
    results["failed"] = json!(kept.len() - passed);
    results["scenarios"] = Value::Array(kept);
}

/// `bench_scenarios diff`: `new` summarised against `base`, from their saved results.
fn diff(
    dir: &Path,
    base: &str,
    new: &str,
    namespaces: &[String],
    patterns: &[String],
    brief: bool,
    format: Format,
) -> ExitCode {
    let index = history::read_index(dir);
    let load = |name: &str| history::load_named(dir, &index, name);
    let (base, mut new) = match (load(base), load(new)) {
        (Ok(b), Ok(n)) => (b, n),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let all = slugs(&new);
    filter_scenarios(&mut new, namespaces, patterns);
    if new["scenarios"].as_array().is_none_or(Vec::is_empty) {
        eprintln!(
            "error: no scenarios selected; the run has: {}",
            all.join(", ")
        );
        return ExitCode::from(2);
    }
    let baseline = history::diff_baseline(&base, &new);
    match format {
        Format::Md => print!("{}", report::markdown(&new, Some(&baseline), brief)),
        Format::Json => {
            let mut out = new.clone();
            for s in out["scenarios"].as_array_mut().into_iter().flatten() {
                s["baseline"] = baseline["scenarios"]
                    .as_array()
                    .and_then(|b| b.iter().find(|b| b["slug"] == s["slug"]))
                    .cloned()
                    .unwrap_or(Value::Null);
            }
            out["baseline_mismatches"] = baseline["mismatches"].clone();
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        }
        Format::None => {}
    }
    ExitCode::SUCCESS
}

fn slugs(results: &Value) -> Vec<String> {
    results["scenarios"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s["slug"].as_str().map(str::to_owned))
        .collect()
}

fn main() -> ExitCode {
    let args = Args::parse();
    let dir = bench_dir(&args);
    match &args.command {
        Some(Cmd::Runs { limit }) => return list_runs(&dir, *limit),
        Some(Cmd::Tag { name, run, remove }) => {
            return tag(&dir, run.as_deref().unwrap_or_default(), name, *remove);
        }
        Some(Cmd::Prune {
            keep,
            traces_only,
            dry_run,
        }) => return prune(&dir, *keep, *traces_only, *dry_run),
        Some(Cmd::Timeline { scenario, run, from, to }) => {
            return timeline(&dir, scenario, run.as_deref(), [*from, *to]);
        }
        Some(Cmd::Diff {
            base,
            new,
            namespace,
            scenario,
            brief,
            format,
        }) => return diff(&dir, base, new, namespace, scenario, *brief, *format),
        None => {}
    }
    if args.list {
        list(args.solver);
        return ExitCode::SUCCESS;
    }
    let ids = match select(&args) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let needs_gpu = ids.iter().any(|t| t.needs_gpu());
    let focused = ids.len() == 1 || !needs_gpu;
    let options = RunOptions {
        warmup: args.warmup.unwrap_or(if focused { 1 } else { 0 }),
        reps: args.reps.unwrap_or(if focused { 3 } else { 1 }).max(1),
        stop: args.steps.map(StopRule::Steps),
        profile: !args.no_profile,
        profile_build: args.profile_build,
    };
    mem_track::capture::set_capturing(args.memory_lines);

    let ctx = if needs_gpu {
        match pollster::block_on(GpuContext::new(None, Some("bench_scenarios"))) {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                eprintln!("error: no GPU: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        None
    };
    let adapter = ctx
        .as_ref()
        .and_then(|c| c.adapter_info())
        .map_or(Value::Null, |a| {
            json!({
                "name": a.name,
                "backend": format!("{:?}", a.backend),
                "device_type": format!("{:?}", a.device_type),
                "driver": a.driver,
                "driver_info": a.driver_info,
            })
        });
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let git = history::git_info(&workspace_dir());
    let run_id = history::run_id(started, &git);
    let mut results = json!({
        "tool": "bench_scenarios",
        "schema": report::SCHEMA,
        "run": {
            "id": run_id,
            "started": history::iso_utc(started),
            "started_unix_s": started,
            "description": args.message,
            "command": std::env::args().skip(1).collect::<Vec<_>>(),
        },
        "build": if cfg!(debug_assertions) { "debug" } else { "release" },
        "git": git,
        "adapter": adapter,
        "gpu_timestamps": ctx.as_ref().is_some_and(|c| c.supports_gpu_timestamps()),
        "options": {
            "warmup": options.warmup,
            "reps": options.reps,
            "steps": args.steps,
            "profile": options.profile,
            "memory_lines": args.memory_lines,
        },
    });

    // Resolve the baseline before running, so a bad name fails fast.
    let baseline = if args.no_baseline {
        None
    } else {
        let slugs: Vec<&str> = ids.iter().map(|id| id.slug()).collect();
        match history::resolve_baseline(&dir, &args.baseline, &results, &slugs) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    };
    let out_dir = args.out.clone().unwrap_or_else(|| dir.join(&run_id));
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("error: can't create {}: {e}", out_dir.display());
        return ExitCode::from(2);
    }
    if options.profile {
        profiler::set_sessions_only(true);
        profiler::set_enabled(true);
    }

    let mut scenarios = Vec::new();
    let mut passed = 0;
    for (i, &target) in ids.iter().enumerate() {
        eprint!("[{}/{}] {} ... ", i + 1, ids.len(), target.slug());
        let run = match target {
            BenchTarget::Fdtd3d(id) => {
                run_scenario(ctx.as_ref().expect("GPU context initialized for 3D"), id, options)
            }
            BenchTarget::Electrostatic2d(id) => run_scenario_2d(id, options),
            BenchTarget::Pool(id) => run_scenario_pool(id, options),
        };
        let trace = match (&run.profile, args.trace || matches!(target, BenchTarget::Pool(_))) {
            (Some(batch), true) => {
                let path = out_dir.join(trace_name(target.slug()));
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
        let build_trace = match (&run.build_profile, args.trace) {
            (Some(batch), true) => {
                let path = out_dir.join(format!(
                    "{}.build.trace.json",
                    target.slug().replace('/', "__")
                ));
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
        let entry = report::scenario_json(
            &run,
            run.profile.as_ref(),
            trace.as_deref(),
            run.build_profile.as_ref(),
            build_trace.as_deref(),
        );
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
    results["passed"] = json!(passed);
    results["failed"] = json!(ids.len() - passed);
    results["scenarios"] = Value::Array(scenarios);

    let digest = report::markdown(&results, baseline.as_ref(), args.brief);
    let json_text = serde_json::to_string_pretty(&results).unwrap_or_default();
    for (name, text) in [(history::RESULTS, &json_text), ("summary.md", &digest)] {
        if let Err(e) = fs::write(out_dir.join(name), text) {
            eprintln!("warning: can't write {name}: {e}");
        }
    }
    // Index the run by its folder relative to the bench dir (absolute if --out put it elsewhere).
    let folder = out_dir
        .strip_prefix(&dir)
        .unwrap_or(&out_dir)
        .to_string_lossy()
        .into_owned();
    if let Err(e) = history::append_index(&dir, &history::index_entry(&results, &folder)) {
        eprintln!("warning: can't add the run to the index: {e}");
    }
    if let Some(name) = &args.tag {
        let mut tags = history::read_tags(&dir);
        tags.insert(name.clone(), run_id.clone());
        if let Err(e) = history::write_tags(&dir, &tags) {
            eprintln!("warning: can't write tags: {e}");
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn args(cli: &[&str]) -> Args {
        Args::try_parse_from(std::iter::once("bench_scenarios").chain(cli.iter().copied()))
            .expect("valid arguments")
    }

    #[test]
    fn selects_all_by_namespace_by_slug_and_by_prefix_in_registry_order() {
        assert_eq!(
            select(&args(&[])).unwrap().len(),
            ScenarioId::ALL.len() + Scenario2dId::ALL.len() + PoolScenarioId::ALL.len()
        );
        assert_eq!(
            select(&args(&["--solver", "3d"])).unwrap().len(),
            ScenarioId::ALL.len()
        );
        assert_eq!(
            select(&args(&["--solver", "2d"])).unwrap().len(),
            Scenario2dId::ALL.len()
        );
        assert_eq!(
            select(&args(&["--solver", "pool"])).unwrap(),
            PoolScenarioId::ALL.map(BenchTarget::Pool)
        );
        assert_eq!(
            select(&args(&["-n", "antenna"])).unwrap(),
            [
                BenchTarget::Fdtd3d(ScenarioId::PatchAntenna10Ghz),
                BenchTarget::Fdtd3d(ScenarioId::SlotAntenna10Ghz),
            ]
        );
        assert_eq!(
            select(&args(&["-n", "via_side"])).unwrap(),
            [
                BenchTarget::Electrostatic2d(Scenario2dId::ViaSide3LayerFr4),
                BenchTarget::Electrostatic2d(Scenario2dId::ViaSide4LayerFr4),
            ]
        );
        assert_eq!(
            select(&args(&["-s", "coax_via/cells_*", "core/dipole"])).unwrap(),
            [
                BenchTarget::Fdtd3d(ScenarioId::Dipole),
                BenchTarget::Fdtd3d(ScenarioId::CoaxVia200um),
                BenchTarget::Fdtd3d(ScenarioId::CoaxVia100um),
                BenchTarget::Fdtd3d(ScenarioId::CoaxVia50um),
                BenchTarget::Fdtd3d(ScenarioId::CoaxVia25um),
            ]
        );
        assert!(select(&args(&["-s", "no/such"])).is_err());
        assert!(Args::try_parse_from(["bench_scenarios", "-n", "nonsense"]).is_err());
    }

    #[test]
    fn subcommands_and_run_flags_parse_apart() {
        let tag = args(&["tag", "before", "2026-12"]);
        assert!(matches!(tag.command, Some(Cmd::Tag { ref name, .. }) if name == "before"));
        let run = args(&["-s", "core/dipole", "-m", "try fusing", "--tag", "fused"]);
        assert_eq!(run.message.as_deref(), Some("try fusing"));
        assert!(run.command.is_none());
        assert!(Args::try_parse_from(["bench_scenarios", "runs", "-s", "core/dipole"]).is_err());
        let listed = args(&["--dir", "elsewhere", "runs", "--limit", "3"]);
        assert_eq!(listed.dir.as_deref(), Some(Path::new("elsewhere")));
        assert!(matches!(listed.command, Some(Cmd::Runs { limit: 3 })));
        let t = args(&["timeline", "pool_trace/two_layer_pair", "--from", "200", "--to", "500"]);
        assert!(matches!(t.command, Some(Cmd::Timeline { from: Some(200.0), to: Some(500.0), run: None, .. })));
        let d = args(&["diff", "before", "after", "-n", "lumped", "--brief"]);
        assert!(
            matches!(d.command, Some(Cmd::Diff { ref base, brief: true, .. }) if base == "before")
        );
    }

    #[test]
    fn diff_selects_by_namespace_and_slug_and_recounts() {
        let mut results = json!({"scenarios": [
            {"slug": "lumped/rc_step", "passed": true},
            {"slug": "lumped/lc_resonator", "passed": false},
            {"slug": "core/dipole", "passed": true},
            {"slug": "coax_via/cells_50um", "passed": true},
        ]});
        filter_scenarios(
            &mut results,
            &["lumped".to_owned()],
            &["coax_via/*".to_owned()],
        );
        assert_eq!(
            slugs(&results),
            [
                "lumped/rc_step",
                "lumped/lc_resonator",
                "coax_via/cells_50um"
            ]
        );
        assert_eq!(
            (results["passed"].clone(), results["failed"].clone()),
            (json!(2), json!(1))
        );
    }
}
