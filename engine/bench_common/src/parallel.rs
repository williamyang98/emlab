//! How well a run used the workers of the job pool: how many of them ran at once, why the others didn't, which
//! jobs held up the end, and how much time in the jobs has no name. A call tree can't show this, as it adds up each
//! thread and forgets when things ran.
//!
//! It is calculated from a [`Timeline`], which comes from a recorded profile or from a trace that was written to a
//! file.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
};

use gpu_common::profiler::{ProfileBatch, SessionEdge};
use serde_json::{Value, json};

use crate::fmt::fmt_s;

/// The threads of the pool are named like this.
const WORKER: &str = "job_pool_";
/// The profiler's own thread, which is no part of the run.
const PROFILER: &str = "profiler collector";
/// One job, or a few that wait for each other, limit a run if they take this much of it.
const LONG_CHAIN: f64 = 0.7;
/// Workers that are idle for less than this share of the time are no problem.
const WELL_USED: f64 = 0.15;
/// A kind of job is reported if this much of its time has no name, and it is this much of all work.
const UNNAMED: [f64; 2] = [0.2, 0.05];
/// Jobs that follow each other within this share of the run are part of a chain.
const CHAIN_GAP: f64 = 0.02;
/// Idle stretches are listed if at least this much of the workers' time is lost in them.
const STRETCH: f64 = 0.02;
/// Rows in each table.
const ROWS: usize = 6;

/// Whether a thread of this name runs jobs.
pub fn is_worker(thread: &str) -> bool {
    thread.starts_with(WORKER)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub name: String,
    pub depth: usize,
    pub start_ns: f64,
    pub end_ns: f64,
}

impl Span {
    fn duration_ns(&self) -> f64 {
        (self.end_ns - self.start_ns).max(0.0)
    }

    /// How much of it is between `from` and `to`.
    fn within_ns(&self, [from, to]: [f64; 2]) -> f64 {
        (self.end_ns.min(to) - self.start_ns.max(from)).max(0.0)
    }
}

/// One thread. Its spans are in the order that they began.
#[derive(Clone, Debug, PartialEq)]
pub struct Lane {
    pub name: String,
    pub spans: Vec<Span>,
}

impl Lane {
    fn is_worker(&self) -> bool {
        is_worker(&self.name)
    }

    fn sort(&mut self) {
        self.spans.sort_by(|a, b| a.start_ns.total_cmp(&b.start_ns).then(a.depth.cmp(&b.depth)));
    }

    /// Those that are in no other: on a worker, its jobs.
    fn outermost(&self) -> impl Iterator<Item = &Span> {
        self.spans.iter().filter(|span| span.depth == 0)
    }

    /// The time in each span between the times of `window`, without that in the spans inside it.
    fn self_ns(&self, window: [f64; 2]) -> Vec<f64> {
        let mut own: Vec<f64> = self.spans.iter().map(|span| span.within_ns(window)).collect();
        let mut open: Vec<usize> = Vec::new();
        for (i, span) in self.spans.iter().enumerate() {
            while open.pop_if(|&mut at| self.spans[at].end_ns <= span.start_ns || self.spans[at].depth >= span.depth).is_some() {}
            if let Some(&parent) = open.last() {
                own[parent] = (own[parent] - span.within_ns(window)).max(0.0);
            }
            open.push(i);
        }
        own
    }
}

/// What every thread did, and when.
#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    pub lanes: Vec<Lane>,
    /// When the run began and ended.
    pub run_ns: [f64; 2],
}

impl Timeline {
    /// The run is the first session, or everything if there is none.
    pub fn from_batch(batch: &ProfileBatch) -> Self {
        let lane = |info: &gpu_common::profiler::CpuLaneInfo| {
            let spans = batch.cpu_scopes.iter().filter(|scope| scope.lane == info.lane).map(|scope| Span {
                name: scope.name.to_owned(),
                depth: usize::from(scope.depth),
                start_ns: scope.start_ns as f64,
                end_ns: scope.end_ns as f64,
            });
            Lane { name: info.name.to_string(), spans: spans.collect() }
        };
        let edge = |edge| batch.sessions.iter().find(|event| event.edge == edge).map(|event| event.at_ns as f64);
        let session = edge(SessionEdge::Begin).zip(edge(SessionEdge::End)).map(|(from, to)| [from, to]);
        Self::new(batch.cpu_lanes.iter().map(lane).collect(), session)
    }

    /// Reads what [`chrome_trace`](gpu_common::profiler::chrome_trace) has written.
    pub fn from_chrome_trace(text: &str) -> Result<Self, String> {
        let trace: Value = serde_json::from_str(text).map_err(|e| format!("this is not a trace: {e}"))?;
        let events = trace["traceEvents"].as_array().ok_or("this is not a trace: it has no `traceEvents`")?;
        let mut lanes: BTreeMap<u64, Lane> = BTreeMap::new();
        let mut session = None;
        for event in events {
            let tid = event["tid"].as_u64().unwrap_or(0);
            let lane = || Lane { name: format!("thread {tid}"), spans: Vec::new() };
            let times = || {
                let start_ns = event["ts"].as_f64()? * 1e3;
                Some([start_ns, start_ns + event["dur"].as_f64()? * 1e3])
            };
            if event["name"] == "thread_name" && event["pid"] == 1 {
                lanes.entry(tid).or_insert_with(lane).name = event["args"]["name"].as_str().unwrap_or("?").to_owned();
            } else if event["cat"] == "session" {
                session = session.or_else(times);
            } else if event["cat"] == "scope" {
                let [start_ns, end_ns] = times().ok_or("a scope in the trace has no time")?;
                lanes.entry(tid).or_insert_with(lane).spans.push(Span {
                    name: event["name"].as_str().unwrap_or("?").to_owned(),
                    depth: event["args"]["depth"].as_u64().unwrap_or(0) as usize,
                    start_ns,
                    end_ns,
                });
            }
        }
        Ok(Self::new(lanes.into_values().collect(), session))
    }

    fn new(mut lanes: Vec<Lane>, session: Option<[f64; 2]>) -> Self {
        lanes.retain(|lane| !lane.spans.is_empty() && lane.name != PROFILER);
        lanes.iter_mut().for_each(Lane::sort);
        let spans = || lanes.iter().flat_map(|lane| &lane.spans);
        let run_ns = session.unwrap_or_else(|| {
            let from = spans().map(|span| span.start_ns).fold(f64::INFINITY, f64::min);
            let to = spans().map(|span| span.end_ns).fold(f64::NEG_INFINITY, f64::max);
            if from <= to { [from, to] } else { [0.0; 2] }
        });
        Self { lanes, run_ns }
    }

    /// Seconds since the start of the run.
    fn at_s(&self, ns: f64) -> f64 {
        (ns - self.run_ns[0]) * 1e-9
    }

    /// How often each name ran on any thread, and the time in it alone.
    fn by_name(&self) -> BTreeMap<&str, (usize, f64)> {
        let mut out = BTreeMap::new();
        for lane in &self.lanes {
            for (span, own_ns) in lane.spans.iter().zip(lane.self_ns([f64::NEG_INFINITY, f64::INFINITY])) {
                let (count, total_ns): &mut (usize, f64) = out.entry(span.name.as_str()).or_default();
                *count += 1;
                *total_ns += own_ns;
            }
        }
        out
    }
}

/// Why a worker had nothing to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IdleWorker {
    /// No job ran at all: the thread that hands them out was busy itself, or hadn't started.
    Caller,
    /// More jobs came later, which waited for the ones that ran.
    LaterJobs,
    /// No more jobs came. The last ones only had to finish.
    NothingLeft,
}

impl IdleWorker {
    const ALL: [Self; 3] = [Self::Caller, Self::LaterJobs, Self::NothingLeft];

    fn key(self) -> &'static str {
        match self {
            Self::Caller => "caller",
            Self::LaterJobs => "later_jobs",
            Self::NothingLeft => "nothing_left",
        }
    }

    fn text(self) -> &'static str {
        match self {
            Self::Caller => "no job was there: the thread that hands them out was busy",
            Self::LaterJobs => "the next jobs waited for the results of these",
            Self::NothingLeft => "no jobs were left: only the last ones ran",
        }
    }
}

/// A time in which the same number of workers ran, for the same reason.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    window: [f64; 2],
    /// Time of all workers that ran (ns).
    busy_ns: f64,
    /// `None` if all of them ran.
    idle: Option<IdleWorker>,
}

impl Stretch {
    fn duration_ns(&self) -> f64 {
        self.window[1] - self.window[0]
    }

    fn lost_ns(&self, workers: usize) -> f64 {
        self.duration_ns() * workers as f64 - self.busy_ns
    }
}

/// The jobs in the order that they began.
fn jobs(timeline: &Timeline) -> Vec<(&Lane, &Span)> {
    let workers = timeline.lanes.iter().filter(|lane| lane.is_worker());
    let [from, to] = timeline.run_ns;
    let mut jobs: Vec<_> = workers.flat_map(|lane| lane.outermost().map(move |job| (lane, job))).collect();
    jobs.retain(|(_, job)| job.end_ns > from && job.start_ns < to);
    jobs.sort_by(|a, b| a.1.start_ns.total_cmp(&b.1.start_ns));
    jobs
}

/// The run split wherever a job began or ended.
fn stretches(timeline: &Timeline, jobs: &[(&Lane, &Span)], workers: usize) -> Vec<Stretch> {
    let [from, to] = timeline.run_ns;
    let mut edges: Vec<(f64, i32)> =
        jobs.iter().flat_map(|(_, job)| [(job.start_ns.clamp(from, to), 1), (job.end_ns.clamp(from, to), -1)]).collect();
    edges.push((to, 0));
    edges.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let last_start = jobs.last().map_or(from, |(_, job)| job.start_ns);
    let (mut at, mut busy) = (from, 0);
    let mut out = Vec::new();
    for (edge, change) in edges {
        if edge > at {
            let idle = match busy as usize {
                n if n >= workers => None,
                0 => Some(IdleWorker::Caller),
                _ if last_start >= edge => Some(IdleWorker::LaterJobs),
                _ => Some(IdleWorker::NothingLeft),
            };
            out.push(Stretch { window: [at, edge], busy_ns: f64::from(busy) * (edge - at), idle });
            at = edge;
        }
        busy += change;
    }
    out
}

/// The jobs that waited for each other up to the end of the run, the last one first. It ends at a job that waited for
/// a free worker instead, or when nothing ran before.
fn chain<'a>(timeline: &Timeline, jobs: &[(&'a Lane, &'a Span)], stretches: &[Stretch]) -> Vec<&'a Span> {
    let gap_ns = CHAIN_GAP * (timeline.run_ns[1] - timeline.run_ns[0]);
    let ends_last = |a: &&'a Span, b: &&'a Span| a.end_ns.total_cmp(&b.end_ns);
    let mut out = Vec::new();
    let mut next = jobs.iter().map(|(_, job)| *job).max_by(ends_last);
    while let Some(job) = next {
        out.push(job);
        let was_full = stretches.iter().any(|s| s.idle.is_none() && (s.window[1] - job.start_ns).abs() < gap_ns);
        let before = jobs.iter().map(|(_, other)| *other).filter(|other| {
            other.end_ns <= job.start_ns && other.end_ns > job.start_ns - gap_ns
        });
        next = if was_full { None } else { before.max_by(ends_last) };
    }
    out
}

/// The names in `window` with the most time in them alone, on the threads that `is_of`. Time in a job but in none of
/// its steps is called that.
fn steps(timeline: &Timeline, window: [f64; 2], is_of: impl Fn(&Lane) -> bool) -> Vec<(String, f64)> {
    let mut own: BTreeMap<String, f64> = BTreeMap::new();
    for lane in timeline.lanes.iter().filter(|lane| is_of(lane)) {
        for (span, ns) in lane.spans.iter().zip(lane.self_ns(window)).filter(|(_, ns)| *ns > 0.0) {
            let is_job = span.depth == 0 && lane.is_worker();
            let name = if is_job { format!("(no name in \"{}\")", span.name) } else { span.name.clone() };
            *own.entry(name).or_default() += ns;
        }
    }
    let mut own: Vec<_> = own.into_iter().collect();
    own.sort_by(|a, b| b.1.total_cmp(&a.1));
    own
}

fn steps_json(timeline: &Timeline, window: [f64; 2], is_of: impl Fn(&Lane) -> bool) -> Value {
    let steps = steps(timeline, window, is_of);
    let all_ns: f64 = steps.iter().map(|(_, ns)| ns).sum();
    steps.iter().take(3).map(|(name, ns)| json!({"name": name, "total_s": ns * 1e-9, "share": ns / all_ns})).collect()
}

/// The numbers of workers that are counted together.
fn busy_groups(workers: usize) -> Vec<[usize; 2]> {
    let mut groups = vec![[0, 0]];
    let mut from = 1;
    while from < workers {
        groups.push([from, (2 * from - 1).min(workers - 1)]);
        from *= 2;
    }
    groups.push([workers, workers]);
    groups
}

/// The same work on one thread.
#[derive(Clone, Copy, Debug)]
pub struct Alone<'a> {
    pub run_s: f64,
    /// `None` without the profiler.
    pub timeline: Option<&'a Timeline>,
}

/// The digest of a run on a pool of up to `workers` threads, on a processor with `cores`, for the results file.
pub fn parallel_json(timeline: &Timeline, alone: Option<Alone>, workers: usize, cores: usize) -> Value {
    let jobs = jobs(timeline);
    let run_ns = timeline.run_ns[1] - timeline.run_ns[0];
    if jobs.is_empty() || run_ns <= 0.0 {
        return Value::Null;
    }
    // More than expected if the pool was another one
    let workers = workers.max(timeline.lanes.iter().filter(|lane| lane.is_worker()).count());
    let stretches = stretches(timeline, &jobs, workers);
    let work_ns: f64 = stretches.iter().map(|s| s.busy_ns).sum();
    let could_ns = run_ns * workers as f64;
    let idle_share = |why: IdleWorker| {
        stretches.iter().filter(|s| s.idle == Some(why)).map(|s| s.lost_ns(workers)).sum::<f64>() / could_ns
    };
    let idle: serde_json::Map<String, Value> =
        IdleWorker::ALL.iter().map(|&why| (why.key().to_owned(), json!(idle_share(why)))).collect();

    let by_busy: Vec<Value> = busy_groups(workers)
        .into_iter()
        .map(|[from, to]| {
            let is_in = |s: &&Stretch| (from..=to).contains(&((s.busy_ns / s.duration_ns()).round() as usize));
            let total_ns: f64 = stretches.iter().filter(is_in).map(Stretch::duration_ns).sum();
            json!({"from": from, "to": to, "total_s": total_ns * 1e-9, "share": total_ns / run_ns})
        })
        .filter(|row| n(&row["total_s"]) > 0.0)
        .collect();

    let job_json = |(lane, job): &(&Lane, &Span)| {
        json!({
            "name": job.name,
            "worker": lane.name,
            "start_s": timeline.at_s(job.start_ns),
            "end_s": timeline.at_s(job.end_ns),
            "steps": steps_json(timeline, [job.start_ns, job.end_ns], |other| other.name == lane.name),
        })
    };
    let mut last: Vec<_> = jobs.clone();
    last.sort_by(|a, b| b.1.end_ns.total_cmp(&a.1.end_ns));
    let last: Vec<Value> = last.iter().take(ROWS).map(job_json).collect();

    let mut chain = chain(timeline, &jobs, &stretches);
    chain.reverse();
    let chain_share = chain.iter().map(|job| job.duration_ns()).sum::<f64>() / run_ns;
    // The short ones don't matter
    let chain: Vec<&str> =
        chain.iter().filter(|job| job.duration_ns() >= CHAIN_GAP * run_ns).map(|job| job.name.as_str()).collect();

    // Neighbours with the same reason are one
    let mut merged: Vec<Stretch> = Vec::new();
    for stretch in &stretches {
        match merged.last_mut().filter(|last| last.idle == stretch.idle) {
            Some(last) => {
                last.window[1] = stretch.window[1];
                last.busy_ns += stretch.busy_ns;
            }
            None => merged.push(*stretch),
        }
    }
    merged.retain(|s| s.idle.is_some() && s.lost_ns(workers) >= STRETCH * could_ns);
    merged.sort_by(|a, b| b.lost_ns(workers).total_cmp(&a.lost_ns(workers)));
    let idle_stretches: Vec<Value> = merged
        .iter()
        .take(ROWS)
        .filter_map(|s| {
            let why = s.idle?;
            Some(json!({
                "start_s": timeline.at_s(s.window[0]),
                "end_s": timeline.at_s(s.window[1]),
                "busy": s.busy_ns / s.duration_ns(),
                "lost_share": s.lost_ns(workers) / could_ns,
                "cause": why.key(),
                "text": why.text(),
                "running": steps_json(timeline, s.window, |lane| lane.is_worker() == (why != IdleWorker::Caller)),
            }))
        })
        .collect();

    // Time in a job but in none of its steps, for each kind of job
    let mut kinds: BTreeMap<&str, (usize, f64, f64, f64)> = BTreeMap::new();
    for lane in timeline.lanes.iter().filter(|lane| lane.is_worker()) {
        for (job, own_ns) in lane.spans.iter().zip(lane.self_ns(timeline.run_ns)).filter(|(job, _)| job.depth == 0) {
            let kind = kinds.entry(&job.name).or_default();
            kind.0 += 1;
            kind.1 += job.within_ns(timeline.run_ns);
            kind.2 += own_ns;
            kind.3 = kind.3.max(job.duration_ns());
        }
    }
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let kinds: Vec<Value> = kinds
        .into_iter()
        .map(|(name, (count, total_ns, own_ns, longest_ns))| {
            let unnamed = own_ns / total_ns.max(1.0);
            json!({
                "name": name,
                "count": count,
                "total_s": total_ns * 1e-9,
                "share": total_ns / work_ns,
                "longest_s": longest_ns * 1e-9,
                "unnamed_share": unnamed,
                "is_mostly_unnamed": unnamed >= UNNAMED[0] && total_ns >= UNNAMED[1] * work_ns,
            })
        })
        .collect();

    let slowdown = alone.and_then(|alone| Some(slowdown_json(timeline, alone.timeline?)));
    let mut out = json!({
        "workers": workers,
        "cores": cores,
        "jobs": jobs.len(),
        "run_s": run_ns * 1e-9,
        "work_s": work_ns * 1e-9,
        "busy": work_ns / run_ns,
        "alone_s": alone.map(|alone| alone.run_s),
        "speedup": alone.map(|alone| alone.run_s / (run_ns * 1e-9)),
        "idle": idle,
        "by_busy": by_busy,
        "chain": {"jobs": chain, "share": chain_share},
        "idle_stretches": idle_stretches,
        "last_jobs": last,
        "kinds": kinds,
        "slowdown": slowdown,
    });
    out["verdict"] = verdict(&out);
    out
}

/// How much longer the same steps take while others run. Compares the time per call, as the pool may do a step less
/// or more often.
fn slowdown_json(pool: &Timeline, alone: &Timeline) -> Value {
    let (pool, alone) = (pool.by_name(), alone.by_name());
    let mut rows: Vec<(&str, usize, [f64; 2])> = pool
        .iter()
        .filter_map(|(name, &(count, pool_ns))| {
            let &(alone_count, alone_ns) = alone.get(name)?;
            Some((*name, count, [alone_ns / alone_count as f64 * count as f64, pool_ns]))
        })
        .collect();
    rows.sort_by(|a, b| b.2[1].total_cmp(&a.2[1]));
    let sum = |i: usize| rows.iter().map(|row| row.2[i]).sum::<f64>();
    let ratio = sum(1) / sum(0).max(1.0);
    let steps: Vec<Value> = rows
        .iter()
        .take(ROWS)
        .map(|&(name, count, [alone_ns, pool_ns])| {
            json!({
                "name": name,
                "count": count,
                "alone_s": alone_ns * 1e-9,
                "pool_s": pool_ns * 1e-9,
                "ratio": pool_ns / alone_ns.max(1.0),
            })
        })
        .collect();
    json!({"ratio": ratio, "steps": steps})
}

/// What to work on, from the numbers of [`parallel_json`].
fn verdict(p: &Value) -> Value {
    let number = |v: &Value| v.as_f64().unwrap_or(0.0);
    let pct = |share: f64| format!("{:.0}%", 100.0 * share);
    let chain = number(&p["chain"]["share"]);
    let names: Vec<&str> = p["chain"]["jobs"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if chain >= LONG_CHAIN {
        let long = pct(chain);
        let text = match &names[..] {
            [job] => format!("one long job: \"{job}\" takes {long} of the run, so more workers can't make it faster; split that job or make it faster"),
            // Only the ends of a long one
            jobs => format!(
                "a chain of {} jobs that wait for each other takes {long} of the run ({}), so more workers can't make it faster; split them, make them faster, or let them start without waiting",
                jobs.len(),
                jobs.iter().rev().take(4).rev().map(|job| format!("\"{job}\"")).collect::<Vec<_>>().join(", then "),
            ),
        };
        return json!({"kind": "chain", "share": chain, "text": text});
    }
    let worst = IdleWorker::ALL.map(|why| (why, number(&p["idle"][why.key()])));
    let idle: f64 = worst.iter().map(|(_, share)| share).sum();
    if idle < WELL_USED {
        let text = format!("the workers are busy {} of the time, so less or faster work is what's left", pct(1.0 - idle));
        return json!({"kind": "work", "share": 1.0 - idle, "text": text});
    }
    let (why, share) = worst.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).expect("three reasons");
    let advice = match why {
        IdleWorker::Caller => "the thread that hands out the jobs is busy itself; move its work into jobs",
        IdleWorker::LaterJobs => "jobs wait for the results of others; start what doesn't need them earlier",
        IdleWorker::NothingLeft => "only the last jobs are still running; start the longest ones first, or split them",
    };
    let text = format!("idle workers: {} of their time is lost, {} of it because {advice}", pct(idle), pct(share / idle));
    json!({"kind": why.key(), "share": share, "text": text})
}

fn n(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn pct(v: &Value) -> String {
    format!("{:.0}%", 100.0 * n(v))
}

fn steps_text(steps: &Value) -> String {
    let steps = steps.as_array().into_iter().flatten().filter(|step| n(&step["share"]) >= 0.1);
    let text: Vec<String> = steps.map(|s| format!("{} {}", s["name"].as_str().unwrap_or("?"), pct(&s["share"]))).collect();
    if text.is_empty() { "nothing with a name".to_owned() } else { text.join(", ") }
}

/// "from – to" in milliseconds since the start of the run.
fn window_text(v: &Value) -> String {
    format!("{:.0}–{:.0} ms", 1e3 * n(&v["start_s"]), 1e3 * n(&v["end_s"]))
}

/// The section of the summary, from [`parallel_json`].
pub fn parallel_markdown(out: &mut String, p: &Value) {
    let rows = |key: &str| p[key].as_array().cloned().unwrap_or_default();
    let _ = writeln!(out, "\n### Parallelism\n");
    let _ = writeln!(
        out,
        "- {} jobs, on average {:.1} of {} workers busy ({} cores)",
        p["jobs"], n(&p["busy"]), p["workers"], p["cores"],
    );
    if p["speedup"].is_number() {
        let _ = writeln!(
            out,
            "- speedup: {:.1}x, {} on one thread and {} in the pool",
            n(&p["speedup"]),
            fmt_s(n(&p["alone_s"])),
            fmt_s(n(&p["run_s"])),
        );
    }
    if p["slowdown"].is_object() {
        let _ = writeln!(
            out,
            "- the same steps take {:.1}x as long while others run (they share memory, cache and cores)",
            n(&p["slowdown"]["ratio"]),
        );
    }
    let _ = writeln!(
        out,
        "- time of the workers: {} busy; idle {} as no job was there, {} as jobs waited for others, {} as none were left",
        pct(&json!(n(&p["busy"]) / n(&p["workers"]))),
        pct(&p["idle"]["caller"]),
        pct(&p["idle"]["later_jobs"]),
        pct(&p["idle"]["nothing_left"]),
    );
    for kind in rows("kinds").iter().filter(|kind| kind["is_mostly_unnamed"] == true) {
        let _ = writeln!(
            out,
            "- **no name for {} of \"{}\"** ({} of {}): put a `profile_scope!` in what it calls",
            pct(&kind["unnamed_share"]),
            kind["name"].as_str().unwrap_or("?"),
            fmt_s(n(&kind["unnamed_share"]) * n(&kind["total_s"])),
            fmt_s(n(&kind["total_s"])),
        );
    }

    let _ = writeln!(out, "\n| workers busy | time | share |\n|---:|---:|---:|");
    for row in rows("by_busy") {
        let workers = if row["from"] == row["to"] { row["from"].to_string() } else { format!("{}–{}", row["from"], row["to"]) };
        let _ = writeln!(out, "| {workers} | {} | {} |", fmt_s(n(&row["total_s"])), pct(&row["share"]));
    }

    let stretches = rows("idle_stretches");
    if !stretches.is_empty() {
        let _ = writeln!(
            out,
            "\nWhere the most time of workers is lost:\n\n| when | busy | lost | why | what ran |\n|---|---:|---:|---|---|"
        );
        for s in &stretches {
            let _ = writeln!(
                out,
                "| {} | {:.1} | {} | {} | {} |",
                window_text(s),
                n(&s["busy"]),
                pct(&s["lost_share"]),
                s["text"].as_str().unwrap_or("?"),
                steps_text(&s["running"]),
            );
        }
    }

    let _ = writeln!(out, "\n| kind of job | jobs | total | share | longest | without a name |\n|---|---:|---:|---:|---:|---:|");
    for kind in rows("kinds") {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} |",
            kind["name"].as_str().unwrap_or("?"),
            kind["count"],
            fmt_s(n(&kind["total_s"])),
            pct(&kind["share"]),
            fmt_s(n(&kind["longest_s"])),
            pct(&kind["unnamed_share"]),
        );
    }

    let _ = writeln!(out, "\nThe last jobs to end:\n\n| job | when | took | its steps |\n|---|---|---:|---|");
    for job in rows("last_jobs") {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            job["name"].as_str().unwrap_or("?"),
            window_text(&job),
            fmt_s(n(&job["end_s"]) - n(&job["start_s"])),
            steps_text(&job["steps"]),
        );
    }

    if let Some(steps) = p["slowdown"]["steps"].as_array() {
        let _ = writeln!(
            out,
            "\n| step (time in it alone) | calls | on one thread | in the pool | ratio |\n|---|---:|---:|---:|---:|"
        );
        for step in steps {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {:.1}x |",
                step["name"].as_str().unwrap_or("?"),
                step["count"],
                fmt_s(n(&step["alone_s"])),
                fmt_s(n(&step["pool_s"])),
                n(&step["ratio"]),
            );
        }
    }
}

/// Columns of the chart in [`timeline_text`].
const COLUMNS: usize = 80;
/// Spans listed for each thread.
const SPANS: usize = 12;

/// What each thread did between two times (seconds since the start of the run), as text: a chart with a row for each
/// thread, then its jobs with their longest steps.
pub fn timeline_text(timeline: &Timeline, window_s: [Option<f64>; 2]) -> Result<String, String> {
    let run_s = timeline.at_s(timeline.run_ns[1]);
    let [from_s, to_s] = [window_s[0].unwrap_or(0.0).max(0.0), window_s[1].unwrap_or(run_s).min(run_s)];
    if from_s >= to_s {
        return Err(format!("the run is from 0 to {:.0} ms, so there is nothing in that window", run_s * 1e3));
    }
    let window = [from_s, to_s].map(|s| timeline.run_ns[0] + s * 1e9);
    let column_ns = (window[1] - window[0]) / COLUMNS as f64;

    // The main thread first, as the pool's come after it
    let mut lanes: Vec<&Lane> =
        timeline.lanes.iter().filter(|lane| lane.outermost().any(|span| span.within_ns(window) > 0.0)).collect();
    lanes.sort_by_key(|lane| {
        let number = lane.name.strip_prefix(WORKER).and_then(|number| number.parse::<usize>().ok());
        (lane.is_worker(), number)
    });
    let n_idle = timeline.lanes.iter().filter(|lane| lane.is_worker()).count()
        - lanes.iter().filter(|lane| lane.is_worker()).count();
    let mut names: BTreeMap<&str, f64> = BTreeMap::new();
    for span in lanes.iter().flat_map(|lane| lane.outermost()) {
        *names.entry(&span.name).or_default() += span.within_ns(window);
    }
    let mut names: Vec<_> = names.into_iter().filter(|(_, ns)| *ns > 0.0).collect();
    names.sort_by(|a, b| b.1.total_cmp(&a.1));
    let letter = |name: &str| {
        let at = names.iter().position(|(other, _)| *other == name).unwrap_or(usize::MAX);
        b"abcdefghijklmnopqrstuvwxyz".get(at).map_or('?', |&letter| char::from(letter))
    };

    let mut out = format!(
        "{:.1}–{:.1} ms of {:.1} ms, {:.2} ms for each column, `.` is idle\n",
        from_s * 1e3,
        to_s * 1e3,
        run_s * 1e3,
        column_ns * 1e-6
    );
    for (name, ns) in &names {
        let _ = writeln!(out, "  {} = {name} ({})", letter(name), fmt_s(ns * 1e-9));
    }
    out.push('\n');
    let width = lanes.iter().map(|lane| lane.name.chars().count()).max().unwrap_or(0);
    for lane in &lanes {
        let column = |i: usize| {
            let column = [i, i + 1].map(|i| window[0] + i as f64 * column_ns);
            let longest = lane.outermost().max_by(|a, b| a.within_ns(column).total_cmp(&b.within_ns(column)));
            // More than half of it, all of its spans together
            let busy_ns: f64 = lane.outermost().map(|span| span.within_ns(column)).sum();
            longest.filter(|_| busy_ns > 0.5 * column_ns).map_or('.', |span| letter(&span.name))
        };
        let _ = writeln!(out, "{:width$} {}", lane.name, (0..COLUMNS).map(column).collect::<String>());
    }
    if n_idle > 0 {
        let _ = writeln!(out, "and {n_idle} workers that did nothing here");
    }

    for lane in &lanes {
        let _ = writeln!(out, "\n{}", lane.name);
        let mut spans: Vec<&Span> = lane.outermost().filter(|span| span.within_ns(window) > 0.0).collect();
        spans.sort_by(|a, b| b.within_ns(window).total_cmp(&a.within_ns(window)));
        let n_more = spans.len().saturating_sub(SPANS);
        spans.truncate(SPANS);
        spans.sort_by(|a, b| a.start_ns.total_cmp(&b.start_ns));
        for span in spans {
            let _ = writeln!(
                out,
                "  {:>8.1} – {:<8.1} {} ({})",
                timeline.at_s(span.start_ns) * 1e3,
                timeline.at_s(span.end_ns) * 1e3,
                span.name,
                fmt_s(span.duration_ns() * 1e-9)
            );
            let inside = [span.start_ns.max(window[0]), span.end_ns.min(window[1])];
            let all_ns = inside[1] - inside[0];
            for (name, ns) in steps(timeline, inside, |other| other.name == lane.name) {
                if ns < 0.05 * all_ns {
                    break;
                }
                let _ = writeln!(out, "  {:21}{:>9} {name}", "", fmt_s(ns * 1e-9));
            }
        }
        if n_more > 0 {
            let _ = writeln!(out, "  and {n_more} shorter ones");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: f64 = 1e6;

    /// Spans as name, depth, start and end (ms).
    fn lane(name: &str, spans: &[(&str, usize, f64, f64)]) -> Lane {
        let span = |&(name, depth, from, to): &(&str, usize, f64, f64)| Span {
            name: name.to_owned(),
            depth,
            start_ns: from * MS,
            end_ns: to * MS,
        };
        Lane { name: name.to_owned(), spans: spans.iter().map(span).collect() }
    }

    fn timeline(lanes: Vec<Lane>, to_ms: f64) -> Timeline {
        Timeline::new(lanes, Some([0.0, to_ms * MS]))
    }

    fn near(v: &Value, expected: f64) {
        assert!((n(v) - expected).abs() < 1e-9, "{v} instead of {expected}");
    }

    #[test]
    fn idle_time_is_split_by_its_reason() {
        // A plan, then two jobs that wait for it, and one of them runs on alone
        let t = timeline(
            vec![
                lane("main", &[("load", 0, 0.0, 9.0), ("join", 0, 91.0, 100.0)]),
                lane("job_pool_0", &[("plan", 0, 10.0, 20.0), ("solve", 0, 20.0, 50.0)]),
                lane("job_pool_1", &[("solve", 0, 20.0, 90.0)]),
            ],
            100.0,
        );
        let p = parallel_json(&t, None, 2, 8);
        near(&p["busy"], 1.1);
        near(&p["idle"]["caller"], 0.2);
        near(&p["idle"]["later_jobs"], 0.05);
        near(&p["idle"]["nothing_left"], 0.2);
        assert_eq!(p["chain"]["jobs"], json!(["plan", "solve"]));
        near(&p["chain"]["share"], 0.8);
        assert_eq!(p["verdict"]["kind"], "chain");
        let shares: Vec<f64> = p["by_busy"].as_array().unwrap().iter().map(|row| n(&row["share"])).collect();
        assert_eq!(shares.len(), 3);
        for (share, expected) in shares.iter().zip([0.2, 0.5, 0.3]) {
            assert!((share - expected).abs() < 1e-9, "{shares:?}");
        }
        // The caller's own steps, where it was the one that ran
        let caller = p["idle_stretches"].as_array().unwrap().iter().find(|s| s["cause"] == "caller").unwrap();
        assert!(["load", "join"].contains(&caller["running"][0]["name"].as_str().unwrap()), "{caller}");
    }

    #[test]
    fn a_job_that_waited_for_a_free_worker_ends_the_chain() {
        let t = timeline(
            vec![
                lane("job_pool_0", &[("a", 0, 0.0, 50.0), ("b", 0, 50.0, 100.0)]),
                lane("job_pool_1", &[("a", 0, 0.0, 95.0)]),
            ],
            100.0,
        );
        let p = parallel_json(&t, None, 2, 2);
        assert_eq!(p["chain"]["jobs"], json!(["b"]));
        assert_eq!(p["verdict"]["kind"], "work", "{}", p["verdict"]);
    }

    #[test]
    fn time_without_a_name_and_slower_steps_are_found() {
        let pool = timeline(
            vec![lane("job_pool_0", &[("job", 0, 0.0, 100.0), ("mesh", 1, 10.0, 40.0), ("inner", 2, 20.0, 30.0)])],
            100.0,
        );
        // Twice as many calls in the same time
        let alone = timeline(vec![lane("main", &[("mesh", 0, 0.0, 10.0), ("mesh", 0, 10.0, 20.0)])], 20.0);
        let p = parallel_json(&pool, Some(Alone { run_s: 0.05, timeline: Some(&alone) }), 1, 1);
        near(&p["kinds"][0]["unnamed_share"], 0.7);
        assert_eq!(p["kinds"][0]["is_mostly_unnamed"], true);
        near(&p["speedup"], 0.5);
        assert_eq!(p["slowdown"]["steps"].as_array().unwrap().len(), 1);
        near(&p["slowdown"]["ratio"], 2.0);
        let mut text = String::new();
        parallel_markdown(&mut text, &p);
        assert!(text.contains("no name for 70% of \"job\""), "{text}");
        assert!(text.contains("| mesh | 1 | 10.0 ms | 20.0 ms | 2.0x |"), "{text}");
    }

    #[test]
    fn a_run_without_jobs_has_no_parallelism() {
        let t = timeline(vec![lane("main", &[("step", 0, 0.0, 100.0)])], 100.0);
        assert!(parallel_json(&t, None, 4, 4).is_null());
    }

    #[test]
    fn a_window_shows_what_ran_in_it() {
        let t = timeline(
            vec![
                lane("job_pool_10", &[("solve", 0, 0.0, 50.0), ("mesh", 1, 0.0, 30.0)]),
                lane("job_pool_2", &[("solve", 0, 0.0, 100.0)]),
                lane("job_pool_3", &[("early", 0, 0.0, 10.0)]),
            ],
            100.0,
        );
        let text = timeline_text(&t, [Some(0.02), Some(0.1)]).unwrap();
        assert!(text.starts_with("20.0–100.0 ms of 100.0 ms, 1.00 ms for each column"), "{text}");
        let rows: Vec<&str> = text.lines().filter(|line| line.contains("aaa")).collect();
        assert_eq!(rows[0], format!("job_pool_2  {}", "a".repeat(80)));
        assert_eq!(rows[1], format!("job_pool_10 {}{}", "a".repeat(30), ".".repeat(50)));
        // Only what is in the window counts
        assert!(text.contains("10.0 ms mesh") && text.contains("20.0 ms (no name in \"solve\")"), "{text}");
        assert!(!text.contains("early") && text.contains("and 1 workers that did nothing here"), "{text}");
        assert!(timeline_text(&t, [Some(0.2), None]).is_err());
    }

    #[test]
    fn a_written_trace_reads_back_the_same() {
        use gpu_common::profiler::{CpuLaneInfo, CpuScopeRecord, SessionEvent, chrome_trace};
        let scope = |lane, name, depth, start_ns, end_ns| CpuScopeRecord { lane, name, depth, start_ns, end_ns };
        let session = |edge, at_ns| SessionEvent { id: 1, name: "run".into(), edge, at_ns };
        let batch = ProfileBatch {
            cpu_lanes: vec![
                CpuLaneInfo { lane: 0, name: "main".into() },
                CpuLaneInfo { lane: 7, name: "job_pool_0".into() },
                CpuLaneInfo { lane: 8, name: PROFILER.into() },
            ],
            cpu_scopes: vec![
                scope(7, "mesh", 1, 3_000, 5_000),
                scope(7, "job", 0, 2_000, 9_000),
                scope(0, "join", 0, 9_000, 10_000),
                scope(8, "collect", 0, 4_000, 5_000),
            ],
            sessions: vec![session(SessionEdge::Begin, 1_000), session(SessionEdge::End, 11_000)],
            ..Default::default()
        };
        let direct = Timeline::from_batch(&batch);
        assert_eq!(direct.run_ns, [1_000.0, 11_000.0]);
        assert_eq!(direct.lanes.len(), 2, "the profiler's thread is no part of the run");
        let read = Timeline::from_chrome_trace(&chrome_trace(&batch)).unwrap();
        // A trace starts at 0
        assert_eq!(read.run_ns, [0.0, 10_000.0]);
        assert_eq!(parallel_json(&read, None, 1, 1), parallel_json(&direct, None, 1, 1));
        assert!(Timeline::from_chrome_trace("{}").is_err());
    }
}
