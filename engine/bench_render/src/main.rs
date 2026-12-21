//! Headless GPU & CPU frame-time benchmark runner for `visualiser_ui` render layers.
//!
//! ```text
//! cargo run -p bench_render --release
//! cargo run -p bench_render --release -- -s csg/via_4layer_fence --frames 60 --trace
//! cargo run -p bench_render --release -- --resolution 1920x1080 --tag render-baseline
//! cargo run -p bench_render --release -- diff render-baseline after-raster
//! ```

mod cases;

use std::{
    collections::BTreeSet,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
    time::{SystemTime, UNIX_EPOCH},
};

use bench_common::{fmt::fmt_s, history, tree};
use cases::{RenderCaseId, RenderCaseRun, RenderOptions, run_case};
use clap::{Parser, Subcommand};
use gpu_common::{GpuContext, memory::byte_label, profiler};
use serde_json::{Value, json};

#[global_allocator]
static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();

#[derive(Subcommand, Debug)]
enum Cmd {
    /// List recorded render benchmark runs.
    Runs {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Name a run (`tag NAME RUN`), or remove a tag (`tag NAME --remove`).
    Tag {
        name: String,
        #[arg(required_unless_present = "remove")]
        run: Option<String>,
        #[arg(long)]
        remove: bool,
    },
    /// Compare two saved runs without a GPU.
    Diff { base: String, new: String },
}

#[derive(Parser, Debug)]
#[command(about = "Headless GPU/CPU frame-time benchmark for visualiser_ui render layers")]
struct Args {
    #[command(subcommand)]
    command: Option<Cmd>,

    /// Where runs are kept [default: $BENCH_RENDER_DIR, else target/bench_render].
    #[arg(long, global = true)]
    dir: Option<PathBuf>,

    /// Only these cases, by slug (e.g. `csg/via_4layer_fence` or `csg/*`).
    #[arg(short, long, num_args = 1..)]
    scenario: Vec<String>,

    /// List available render cases and exit.
    #[arg(long)]
    list: bool,

    /// Render resolution as `WxH` [default: 1280x720].
    #[arg(long, default_value = "1280x720")]
    resolution: String,

    /// Timed orbit frames per case.
    #[arg(long, default_value_t = 30)]
    frames: usize,

    /// Untimed warm-up frames before timing.
    #[arg(long, default_value_t = 5)]
    warmup: usize,

    /// Write Perfetto Chrome trace JSON per case.
    #[arg(long)]
    trace: bool,

    /// Baseline to compare against (`last`, tag, run id prefix, or results.json path).
    #[arg(long, default_value = "last")]
    baseline: String,

    /// Don't compare against a baseline.
    #[arg(long)]
    no_baseline: bool,

    /// Optional description saved with the run.
    #[arg(short, long)]
    message: Option<String>,

    /// Tag this run.
    #[arg(long)]
    tag: Option<String>,
}

fn parse_resolution(spec: &str) -> Result<(u32, u32), String> {
    let (w, h) = spec
        .split_once('x')
        .or_else(|| spec.split_once('X'))
        .ok_or_else(|| format!("expected WxH resolution, got `{spec}`"))?;
    let w: u32 = w.parse().map_err(|_| format!("invalid width `{w}`"))?;
    let h: u32 = h.parse().map_err(|_| format!("invalid height `{h}`"))?;
    if w == 0 || h == 0 {
        return Err("resolution must be > 0".to_owned());
    }
    Ok((w, h))
}

fn workspace_dir() -> PathBuf {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    crate_dir
        .ancestors()
        .nth(2)
        .unwrap_or(crate_dir)
        .to_path_buf()
}

fn bench_dir(args: &Args) -> PathBuf {
    if let Some(dir) = &args.dir {
        return dir.clone();
    }
    if let Some(dir) = std::env::var_os("BENCH_RENDER_DIR") {
        return PathBuf::from(dir);
    }
    std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_dir().join("target"))
        .join("bench_render")
}

fn slug_matches(slug: &str, pattern: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => slug.starts_with(prefix),
        None => slug == pattern,
    }
}

fn select(patterns: &[String]) -> Result<Vec<RenderCaseId>, String> {
    if patterns.is_empty() {
        return Ok(RenderCaseId::ALL.to_vec());
    }
    let mut chosen = BTreeSet::new();
    for p in patterns {
        let mut found = false;
        for (i, &id) in RenderCaseId::ALL.iter().enumerate() {
            if slug_matches(id.slug(), p) || id.namespace() == p {
                chosen.insert(i);
                found = true;
            }
        }
        if !found {
            return Err(format!("no render case matches `{p}`; run with --list"));
        }
    }
    Ok(chosen.into_iter().map(|i| RenderCaseId::ALL[i]).collect())
}

fn case_json(run: &RenderCaseRun, trace: Option<&str>) -> Value {
    let cpu_tree = run
        .profile
        .as_ref()
        .map(|b| tree::tree_json(&tree::cpu_tree(b), run.total_wall_s * 1e9, 0.01));
    let passes: Vec<Value> = run
        .profile
        .as_ref()
        .map(|b| {
            b.summary()
                .gpu
                .into_iter()
                .map(|s| {
                    json!({
                        "name": s.name,
                        "count": s.count,
                        "mean_ms": s.mean_ns * 1e-6,
                        "p95_ms": s.p95_ns * 1e-6,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "slug": run.id.slug(),
        "label": run.id.label(),
        "passed": run.error.is_none(),
        "error": run.error,
        "resolution": [run.width, run.height],
        "frames": run.frames,
        "op_count": run.op_count,
        "cell_count": run.cell_count,
        "setup_s": run.setup_s,
        "wall_s": run.total_wall_s,
        "wall_ms_per_frame": run.wall_ms_per_frame(),
        "fps": run.fps(),
        "gpu_pass_mean_ms": run.gpu_pass_mean_ms,
        "gpu_pass_p95_ms": run.gpu_pass_p95_ms,
        "gpu_bytes": run.gpu_bytes,
        "cpu_peak_bytes": run.cpu_peak_bytes,
        "run_churn_bytes": run.run_churn.bytes,
        "gpu_passes": passes,
        "cpu_tree": cpu_tree,
        "trace": trace,
    })
}

fn markdown(results: &Value, baseline: Option<&Value>) -> String {
    let mut out = String::new();
    let cases = results["scenarios"].as_array().cloned().unwrap_or_default();
    let _ = writeln!(
        out,
        "# bench_render: {}/{} passed\n",
        results["passed"],
        cases.len()
    );
    let a = &results["adapter"];
    let o = &results["options"];
    let _ = writeln!(
        out,
        "Run {} · {} build · {} ({}) · {}x{} · {} timed frames ({} warm-up)\n",
        results["run"]["id"].as_str().unwrap_or("?"),
        results["build"].as_str().unwrap_or("?"),
        a["name"].as_str().unwrap_or("unknown"),
        a["backend"].as_str().unwrap_or("?"),
        o["width"],
        o["height"],
        o["frames"],
        o["warmup"],
    );
    let _ = writeln!(
        out,
        "| case | ops / cells | setup | wall ms/f | GPU ms/f (p95) | FPS | GPU mem | vs baseline |\n|---|---:|---:|---:|---:|---:|---:|---|"
    );
    for c in &cases {
        let slug = c["slug"].as_str().unwrap_or("?");
        let size_str = if slug.starts_with("csg/") {
            format!("{} ops", c["op_count"])
        } else {
            format!("{} cells", c["cell_count"])
        };
        let setup = c["setup_s"]
            .as_f64()
            .map_or_else(|| "–".to_owned(), fmt_s);
        let wall_ms = c["wall_ms_per_frame"].as_f64().unwrap_or(0.0);
        let gpu_str = match (
            c["gpu_pass_mean_ms"].as_f64(),
            c["gpu_pass_p95_ms"].as_f64(),
        ) {
            (Some(m), Some(p)) => format!("{m:.2} ({p:.2})"),
            (Some(m), None) => format!("{m:.2}"),
            _ => "–".to_owned(),
        };
        let fps = c["fps"].as_f64().unwrap_or(0.0);
        let gpu_mem = c["gpu_bytes"]
            .as_u64()
            .map_or_else(|| "–".to_owned(), byte_label);
        let vs = baseline
            .and_then(|b| b["scenarios"].as_array())
            .and_then(|arr| arr.iter().find(|e| e["slug"] == slug))
            .and_then(|b| {
                let now = c["gpu_pass_mean_ms"]
                    .as_f64()
                    .or_else(|| c["wall_ms_per_frame"].as_f64())?;
                let then = b["gpu_pass_mean_ms"]
                    .as_f64()
                    .or_else(|| b["wall_ms_per_frame"].as_f64())?;
                if then <= 0.0 {
                    return None;
                }
                let pct = 100.0 * (now - then) / then;
                Some(format!("{pct:+.1}%"))
            })
            .unwrap_or_else(|| "–".to_owned());
        let _ = writeln!(
            out,
            "| {slug} | {size_str} | {setup} | {wall_ms:.2} | {gpu_str} | {fps:.0} | {gpu_mem} | {vs} |"
        );
    }
    out
}

fn main() -> ExitCode {
    let args = Args::parse();
    let dir = bench_dir(&args);

    match &args.command {
        Some(Cmd::Runs { limit }) => {
            let index = history::read_index(&dir);
            let tags = history::read_tags(&dir);
            for e in &index[index.len().saturating_sub(*limit)..] {
                let id = e["id"].as_str().unwrap_or("?");
                let tagged: Vec<&str> = tags
                    .iter()
                    .filter(|(_, run)| run.as_str() == id)
                    .map(|(k, _)| k.as_str())
                    .collect();
                println!(
                    "{id}  {}/{}  {}  [{}]",
                    e["passed"],
                    e["scenarios"],
                    e["description"].as_str().unwrap_or(""),
                    tagged.join(", ")
                );
            }
            return ExitCode::SUCCESS;
        }
        Some(Cmd::Tag { name, run, remove }) => {
            let mut tags = history::read_tags(&dir);
            if *remove {
                tags.remove(name);
            } else {
                let index = history::read_index(&dir);
                match history::find_run(&dir, &index, run.as_deref().unwrap_or_default()) {
                    Ok(e) => {
                        let id = e["id"].as_str().unwrap_or_default().to_owned();
                        println!("{name} → {id}");
                        tags.insert(name.clone(), id);
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            if let Err(e) = history::write_tags(&dir, &tags) {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
            return ExitCode::SUCCESS;
        }
        Some(Cmd::Diff { base, new }) => {
            let index = history::read_index(&dir);
            let Ok(b) = history::load_named(&dir, &index, base) else {
                eprintln!("error: could not load `{base}`");
                return ExitCode::from(2);
            };
            let Ok(n) = history::load_named(&dir, &index, new) else {
                eprintln!("error: could not load `{new}`");
                return ExitCode::from(2);
            };
            let diff = history::diff_baseline(&b, &n);
            print!("{}", markdown(&n, Some(&diff)));
            return ExitCode::SUCCESS;
        }
        None => {}
    }

    if args.list {
        for &id in RenderCaseId::ALL {
            println!("  {:<24} {}", id.slug(), id.label());
        }
        return ExitCode::SUCCESS;
    }

    let (width, height) = match parse_resolution(&args.resolution) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let ids = match select(&args.scenario) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let ctx = match pollster::block_on(GpuContext::new(None, Some("bench_render"))) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: no GPU: {e}");
            return ExitCode::from(2);
        }
    };
    let adapter = ctx.adapter_info().map_or(Value::Null, |a| {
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
        "tool": "bench_render",
        "schema": history::SCHEMA,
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
        "gpu_timestamps": ctx.supports_gpu_timestamps(),
        "options": {
            "width": width,
            "height": height,
            "frames": args.frames,
            "warmup": args.warmup,
            "profile": true,
            "memory_lines": false,
        },
    });

    let baseline = if args.no_baseline {
        None
    } else {
        let slugs: Vec<&str> = ids.iter().map(|id| id.slug()).collect();
        history::resolve_baseline(&dir, &args.baseline, &results, &slugs).ok().flatten()
    };

    let out_dir = dir.join(&run_id);
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("error: can't create {}: {e}", out_dir.display());
        return ExitCode::from(2);
    }
    profiler::set_sessions_only(true);
    profiler::set_enabled(true);

    let opts = RenderOptions {
        width,
        height,
        warmup: args.warmup,
        frames: args.frames.max(1),
        profile: true,
    };

    let mut entries = Vec::new();
    let mut passed = 0usize;
    for (i, &id) in ids.iter().enumerate() {
        eprint!("[{}/{}] {} ... ", i + 1, ids.len(), id.slug());
        let run = run_case(&ctx, id, opts);
        let trace = match (&run.profile, args.trace) {
            (Some(batch), true) => {
                let path = out_dir.join(format!("{}.trace.json", id.slug().replace('/', "__")));
                fs::write(&path, profiler::chrome_trace(batch))
                    .ok()
                    .map(|_| path.display().to_string())
            }
            _ => None,
        };
        if run.error.is_none() {
            passed += 1;
            eprintln!(
                "wall {:.2} ms/f, GPU {} ms/f ({:.0} FPS)",
                run.wall_ms_per_frame(),
                run.gpu_pass_mean_ms
                    .map_or_else(|| "–".to_owned(), |m| format!("{m:.2}")),
                run.fps()
            );
        } else {
            eprintln!("ERROR: {}", run.error.as_deref().unwrap_or("?"));
        }
        entries.push(case_json(&run, trace.as_deref()));
    }

    results["passed"] = json!(passed);
    results["failed"] = json!(ids.len() - passed);
    results["scenarios"] = Value::Array(entries);

    let md = markdown(&results, baseline.as_ref());
    let _ = fs::write(
        out_dir.join(history::RESULTS),
        serde_json::to_string_pretty(&results).unwrap_or_default(),
    );
    let _ = fs::write(out_dir.join("summary.md"), &md);
    let _ = history::append_index(&dir, &history::index_entry(&results, &run_id));
    if let Some(name) = &args.tag {
        let mut tags = history::read_tags(&dir);
        tags.insert(name.clone(), run_id.clone());
        let _ = history::write_tags(&dir, &tags);
    }

    print!("{md}");
    eprintln!("wrote {}", out_dir.display());
    if passed == ids.len() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
