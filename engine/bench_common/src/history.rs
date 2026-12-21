//! Every run's identity and where it is kept: one folder per run, an index of runs
//! (`runs.jsonl`), names for runs (`tags.json`), and finding the runs a new run compares with.
//!
//! ```text
//! <bench dir>/                          target/bench, or BENCH_DIR, or --dir
//! ├── runs.jsonl                        one line per run, oldest first
//! ├── tags.json                         {"before-fusion": "<run id>", ...}
//! └── 2026-12-12T14-34-05Z_42043e8/     one folder per run, named by its id
//!     ├── results.json
//!     ├── summary.md
//!     └── <namespace>__<case>.trace.json  (with --trace)
//! ```

use std::{
    collections::BTreeMap,
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    process::Command,
};

use serde_json::{Value, json};

/// Results format version stored in every `results.json`. Bump when a field is removed or
/// changes meaning, so older results are never compared as if they meant the same.
pub const SCHEMA: u32 = 2;

pub const INDEX: &str = "runs.jsonl";
pub const TAGS: &str = "tags.json";
pub const RESULTS: &str = "results.json";

/// FNV-1a, 64 bit: a hash that, unlike `DefaultHasher`, stays the same across Rust releases.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `unix_s` as UTC `YYYY-MM-DDTHH:MM:SSZ` (days to civil date after Howard Hinnant).
pub fn iso_utc(unix_s: u64) -> String {
    let days = (unix_s / 86_400) as i64;
    let secs = unix_s % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

/// The working tree's commit and whether it had changes. A changed tree also gets a fingerprint
/// of those changes (tracked diffs and untracked file names), so two runs on one commit with
/// different edits are told apart.
pub fn git_info(dir: &Path) -> Value {
    let run = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| o.stdout)
    };
    let text = |args: &[&str]| run(args).map(|b| String::from_utf8_lossy(&b).trim().to_owned());
    let status = text(&["status", "--porcelain"]);
    let dirty = status.as_ref().map(|s| !s.is_empty());
    let changes = (dirty == Some(true)).then(|| {
        let mut bytes = run(&["diff", "HEAD"]).unwrap_or_default();
        if let Some(untracked) = run(&["ls-files", "--others", "--exclude-standard"]) {
            bytes.extend(untracked);
        }
        format!("{:08x}", fnv1a(&bytes) as u32)
    });
    json!({
        "commit": text(&["rev-parse", "--short", "HEAD"]),
        "branch": text(&["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": dirty,
        "changes": changes,
    })
}

/// A run's id: its start time (sortable, safe in file names) and commit, `-dirty` if the tree had
/// uncommitted changes.
pub fn run_id(unix_s: u64, git: &Value) -> String {
    let time = iso_utc(unix_s).replace(':', "-");
    let commit = git["commit"].as_str().unwrap_or("nogit");
    let dirty = if git["dirty"] == true { "-dirty" } else { "" };
    format!("{time}_{commit}{dirty}")
}

/// What has to match for two runs' times to be comparable.
pub fn compat_key(results: &Value) -> Value {
    json!({
        "schema": results["schema"],
        "build": results["build"],
        "adapter": results["adapter"]["name"],
        "driver": results["adapter"]["driver_info"],
        "steps": results["options"]["steps"],
        "profile": results["options"]["profile"],
        "memory_lines": results["options"]["memory_lines"].as_bool().unwrap_or(false),
    })
}

/// How `base` differs from `now` in what makes runs comparable, as readable phrases.
pub fn mismatches(now: &Value, base: &Value) -> Vec<String> {
    let (a, b) = (compat_key(now), compat_key(base));
    [
        "schema",
        "build",
        "adapter",
        "driver",
        "steps",
        "profile",
        "memory_lines",
    ]
        .iter()
        .filter(|k| a[**k] != b[**k])
        .map(|k| {
            let show = |v: &Value| match v {
                Value::Null => "none".to_owned(),
                Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            format!("{k} {} → {}", show(&b[*k]), show(&a[*k]))
        })
        .collect()
}

/// Whether an indexed run's `"compat"` matches `key`, treating a missing `memory_lines` field
/// (from older index entries) as `false`.
fn compat_matches(indexed: &Value, key: &Value) -> bool {
    ["schema", "build", "adapter", "driver", "steps", "profile"]
        .iter()
        .all(|k| indexed[*k] == key[*k])
        && indexed["memory_lines"].as_bool().unwrap_or(false)
            == key["memory_lines"].as_bool().unwrap_or(false)
}
/// One index line, from a run's results.
pub fn index_entry(results: &Value, folder: &str) -> Value {
    json!({
        "id": results["run"]["id"],
        "started": results["run"]["started"],
        "description": results["run"]["description"],
        "folder": folder,
        "git": results["git"],
        "compat": compat_key(results),
        "scenarios": results["scenarios"].as_array().map_or(0, Vec::len),
        "passed": results["passed"],
        "failed": results["failed"],
    })
}

pub fn read_index(dir: &Path) -> Vec<Value> {
    fs::read_to_string(dir.join(INDEX))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

pub fn append_index(dir: &Path, entry: &Value) -> std::io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(INDEX))?;
    writeln!(f, "{entry}")
}

pub fn write_index(dir: &Path, entries: &[Value]) -> std::io::Result<()> {
    let text: String = entries.iter().map(|e| format!("{e}\n")).collect();
    fs::write(dir.join(INDEX), text)
}

pub fn read_tags(dir: &Path) -> BTreeMap<String, String> {
    fs::read_to_string(dir.join(TAGS))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn write_tags(dir: &Path, tags: &BTreeMap<String, String>) -> std::io::Result<()> {
    fs::write(
        dir.join(TAGS),
        serde_json::to_string_pretty(tags).unwrap_or_default(),
    )
}

/// The indexed run that `name` means: a tag, a whole run id, or the only id starting with it.
pub fn find_run<'a>(dir: &Path, index: &'a [Value], name: &str) -> Result<&'a Value, String> {
    let id = read_tags(dir)
        .get(name)
        .cloned()
        .unwrap_or_else(|| name.to_owned());
    if let Some(e) = index.iter().find(|e| e["id"] == id.as_str()) {
        return Ok(e);
    }
    let matches: Vec<&Value> = index
        .iter()
        .filter(|e| e["id"].as_str().is_some_and(|i| i.starts_with(&id)))
        .collect();
    match matches.as_slice() {
        [one] => Ok(one),
        [] => Err(format!(
            "no run or tag `{name}`; see `bench_scenarios runs`"
        )),
        many => Err(format!(
            "`{name}` matches {} runs; give more of the id",
            many.len()
        )),
    }
}

pub fn load_results(path: &Path) -> Result<Value, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{} isn't valid JSON: {e}", path.display()))
}

/// The run a scenario entry came from, for naming it in a comparison.
fn run_ref(results: &Value) -> Value {
    json!({
        "id": results["run"]["id"],
        "started": results["run"]["started"],
        "description": results["run"]["description"],
        "commit": results["git"]["commit"],
        "dirty": results["git"]["dirty"],
        "changes": results["git"]["changes"],
    })
}

/// A baseline: `{"runs": [...], "mismatches": [...], "scenarios": [...]}`, where each scenario
/// entry carries `"baseline_run"`, the run it came from.
fn baseline_from(results: &Value, now: &Value) -> Value {
    let r = run_ref(results);
    let scenarios: Vec<Value> = results["scenarios"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|s| {
            let mut s = s.clone();
            s["baseline_run"] = r.clone();
            s
        })
        .collect();
    json!({
        "mode": "named",
        "runs": [r],
        "mismatches": mismatches(now, results),
        "scenarios": scenarios,
    })
}

/// The baseline for a run whose header is `now` (its results without scenarios yet), over the
/// scenario slugs it will run.
///
/// `last` takes each scenario from the newest earlier run that is compatible (same schema,
/// build, adapter, driver, `--steps` and profiling) and passed it. Anything else names one run
/// (a tag or a run id or a prefix of one) or a `results.json` file; that run is used even if it
/// is not compatible, with the differences listed, unless its schema differs, which is refused.
pub fn resolve_baseline(
    dir: &Path,
    name: &str,
    now: &Value,
    slugs: &[&str],
) -> Result<Option<Value>, String> {
    let index = read_index(dir);
    if name == "last" {
        let key = compat_key(now);
        let mut found: BTreeMap<String, Value> = BTreeMap::new();
        let mut runs: Vec<Value> = Vec::new();
        for e in index.iter().rev().filter(|e| compat_matches(&e["compat"], &key)) {
            if found.len() == slugs.len() {
                break;
            }
            let Some(folder) = e["folder"].as_str() else {
                continue;
            };
            let Ok(results) = load_results(&dir.join(folder).join(RESULTS)) else {
                continue;
            };
            let r = run_ref(&results);
            let mut used = false;
            for s in results["scenarios"].as_array().into_iter().flatten() {
                let Some(slug) = s["slug"].as_str() else {
                    continue;
                };
                if slugs.contains(&slug) && s["passed"] == true && !found.contains_key(slug) {
                    let mut s = s.clone();
                    s["baseline_run"] = r.clone();
                    found.insert(slug.to_owned(), s);
                    used = true;
                }
            }
            if used {
                runs.push(r);
            }
        }
        if found.is_empty() {
            return Ok(None);
        }
        return Ok(Some(json!({
            "mode": "last",
            "runs": runs,
            "mismatches": [],
            "scenarios": found.into_values().collect::<Vec<_>>(),
        })));
    }

    let results = load_named(dir, &index, name)?;
    Ok(Some(baseline_from(&results, now)))
}

/// The results `name` means: a `results.json` path, or an indexed run (a tag, a run id or a
/// unique prefix of one). Results in another schema are refused: their fields may mean something
/// else.
pub fn load_named(dir: &Path, index: &[Value], name: &str) -> Result<Value, String> {
    let path = PathBuf::from(name);
    let results = if path.is_file() {
        load_results(&path)?
    } else {
        let e = find_run(dir, index, name)?;
        let folder = e["folder"].as_str().unwrap_or_default();
        load_results(&dir.join(folder).join(RESULTS))?
    };
    if results["schema"] != json!(SCHEMA) {
        return Err(format!(
            "`{name}` has results schema {}, this bench reads schema {SCHEMA}; \
             its fields may mean something else, so it can't be compared",
            results["schema"]
        ));
    }
    Ok(results)
}

/// `base` as the baseline of `new`, for comparing two saved runs: every scenario is compared
/// with `base`'s, and anything that makes them incomparable is listed.
pub fn diff_baseline(base: &Value, new: &Value) -> Value {
    baseline_from(base, new)
}

/// Run ids to delete to keep the `keep` newest runs and every tagged one, oldest first.
pub fn prune_candidates(
    index: &[Value],
    tags: &BTreeMap<String, String>,
    keep: usize,
) -> Vec<String> {
    let tagged: Vec<&str> = tags.values().map(String::as_str).collect();
    let cutoff = index.len().saturating_sub(keep);
    index[..cutoff]
        .iter()
        .filter_map(|e| e["id"].as_str())
        .filter(|id| !tagged.contains(id))
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_ids_sort_with_time_and_name_the_commit() {
        assert_eq!(iso_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(iso_utc(1_797_046_833), "2026-12-12T03:40:33Z");
        let git = json!({"commit": "42043e8", "dirty": true});
        assert_eq!(run_id(0, &git), "1970-01-01T00-00-00Z_42043e8-dirty");
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    fn results(id: &str, build: &str, scenarios: Value) -> Value {
        json!({
            "schema": SCHEMA, "build": build,
            "adapter": {"name": "GPU", "driver_info": "1"},
            "options": {"steps": null, "profile": true},
            "run": {"id": id, "started": "t", "description": null},
            "git": {"commit": "c", "dirty": false},
            "passed": 1, "failed": 0, "scenarios": scenarios,
        })
    }

    /// A bench folder in the temp dir holding `runs`, oldest first.
    fn bench_dir(name: &str, runs: &[Value]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bench_history_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for r in runs {
            let id = r["run"]["id"].as_str().unwrap();
            fs::create_dir_all(dir.join(id)).unwrap();
            fs::write(dir.join(id).join(RESULTS), r.to_string()).unwrap();
            append_index(&dir, &index_entry(r, id)).unwrap();
        }
        dir
    }

    #[test]
    fn last_takes_each_scenario_from_the_newest_compatible_run_that_passed_it() {
        let pass = |slug: &str, steps: u64| json!({"slug": slug, "passed": true, "steps": steps});
        let fail = |slug: &str| json!({"slug": slug, "passed": false});
        let dir = bench_dir(
            "last",
            &[
                results("r1", "release", json!([pass("a", 1), pass("b", 1)])),
                results("r2", "release", json!([fail("a"), pass("c", 2)])),
                results("r3", "debug", json!([pass("a", 3), pass("b", 3)])),
            ],
        );
        let now = results("r4", "release", json!([]));
        let base = resolve_baseline(&dir, "last", &now, &["a", "b", "c"])
            .unwrap()
            .unwrap();
        let from: BTreeMap<&str, &str> = base["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                (
                    s["slug"].as_str().unwrap(),
                    s["baseline_run"]["id"].as_str().unwrap(),
                )
            })
            .collect();
        // r3 is a debug build and r2 failed `a`, so `a` and `b` come from r1, `c` from r2.
        assert_eq!(
            from,
            BTreeMap::from([("a", "r1"), ("b", "r1"), ("c", "r2")])
        );
        assert_eq!(base["runs"].as_array().unwrap().len(), 2);

        // Naming a run uses it as is, listing what differs.
        let named = resolve_baseline(&dir, "r3", &now, &["a"]).unwrap().unwrap();
        assert_eq!(named["mismatches"], json!(["build debug → release"]));

        // Tags and unique prefixes name runs; other schemas are refused.
        write_tags(
            &dir,
            &BTreeMap::from([("before".to_owned(), "r2".to_owned())]),
        )
        .unwrap();
        let tagged = resolve_baseline(&dir, "before", &now, &["c"])
            .unwrap()
            .unwrap();
        assert_eq!(tagged["runs"][0]["id"], "r2");
        assert!(resolve_baseline(&dir, "r", &now, &["a"]).is_err());
        let old = dir.join("old.json");
        let mut v1 = results("r0", "release", json!([]));
        v1["schema"] = json!(SCHEMA - 1);
        fs::write(&old, v1.to_string()).unwrap();
        let err = resolve_baseline(&dir, old.to_str().unwrap(), &now, &["a"]).unwrap_err();
        assert!(err.contains("schema"), "{err}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn prune_keeps_the_newest_runs_and_every_tagged_one() {
        let index: Vec<Value> = ["r1", "r2", "r3", "r4"]
            .iter()
            .map(|id| json!({"id": id}))
            .collect();
        let tags = BTreeMap::from([("keep".to_owned(), "r1".to_owned())]);
        assert_eq!(prune_candidates(&index, &tags, 2), ["r2"]);
        assert!(prune_candidates(&index, &tags, 10).is_empty());
    }
}
