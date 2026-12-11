//! Per-scope statistics over collected records, printable as a text table.

use std::{collections::HashMap, fmt};

use super::{ClockStatus, DroppedCounts, IdleCause, ProfileBatch, Utilisation};

/// Duration statistics for every scope that shares a name (and, on the GPU, a stream).
#[derive(Clone, Debug, PartialEq)]
pub struct ScopeStats {
    /// `""` for CPU scopes.
    pub stream: String,
    pub name: String,
    pub count: usize,
    pub total_ns: f64,
    pub mean_ns: f64,
    pub p50_ns: f64,
    pub p95_ns: f64,
    pub max_ns: f64,
}

/// How long submissions waited and ran, from the CPU and GPU times placed on one clock.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubmissionStats {
    /// Submissions that had timed passes and a clock estimate.
    pub count: usize,
    /// How long the `queue.submit` call took on the CPU.
    pub submit_call: Option<ScopeStats>,
    /// `queue.submit` returning to the GPU starting the submission: time spent behind earlier
    /// work in the queue.
    pub queue_wait: Option<ScopeStats>,
    /// The submission's time on the GPU: [`super::SubmissionRecord::gpu_span_ns`].
    pub gpu_span: Option<ScopeStats>,
    /// The GPU finishing to the completion callback running on the CPU.
    pub completion_latency: Option<ScopeStats>,
}

/// Statistics over one or more [`ProfileBatch`]es: per-scope tables for the CPU and the GPU,
/// submission timing, and each device's clock status. `Display` prints it as text tables.
#[derive(Clone, Debug, Default)]
pub struct ProfileSummary {
    /// Sorted by total time, largest first.
    pub cpu: Vec<ScopeStats>,
    /// Sorted by total time, largest first.
    pub gpu: Vec<ScopeStats>,
    pub submissions: SubmissionStats,
    /// GPU busy and idle time, and CPU waits, over the whole batch.
    pub utilisation: Utilisation,
    pub clocks: Vec<ClockStatus>,
    pub dropped: DroppedCounts,
}

fn stats(stream: &str, name: &str, mut durations: Vec<f64>) -> ScopeStats {
    durations.sort_by(f64::total_cmp);
    let count = durations.len();
    let total_ns: f64 = durations.iter().sum();
    // Nearest-rank percentile.
    let pct = |p: f64| durations[((p * count as f64).ceil() as usize).clamp(1, count) - 1];
    ScopeStats {
        stream: stream.to_owned(),
        name: name.to_owned(),
        count,
        total_ns,
        mean_ns: total_ns / count as f64,
        p50_ns: pct(0.50),
        p95_ns: pct(0.95),
        max_ns: durations[count - 1],
    }
}

fn grouped<'a>(items: impl Iterator<Item = ((&'a str, &'a str), f64)>) -> Vec<ScopeStats> {
    let mut groups: HashMap<(&str, &str), Vec<f64>> = HashMap::new();
    for (key, duration) in items {
        groups.entry(key).or_default().push(duration);
    }
    let mut out: Vec<ScopeStats> = groups
        .into_iter()
        .map(|((stream, name), durations)| stats(stream, name, durations))
        .collect();
    out.sort_by(|a, b| b.total_ns.total_cmp(&a.total_ns).then(a.name.cmp(&b.name)));
    out
}

impl ProfileSummary {
    pub fn from_batch(batch: &ProfileBatch) -> Self {
        let cpu = grouped(batch.cpu_scopes.iter().map(|s| {
            (("", s.name), s.end_ns.saturating_sub(s.start_ns) as f64)
        }));
        let gpu = grouped(batch.gpu_scopes.iter().map(|s| {
            ((&*s.stream, &*s.label), s.gpu_end_ns - s.gpu_begin_ns)
        }));
        Self {
            cpu,
            gpu,
            submissions: Self::submission_stats(batch),
            utilisation: Utilisation::from_batch(batch, None),
            clocks: batch.clocks.clone(),
            dropped: batch.dropped,
        }
    }

    fn submission_stats(batch: &ProfileBatch) -> SubmissionStats {
        let offset = |device: u32| {
            batch
                .clocks
                .iter()
                .rev()
                .find(|c| c.device == device)
                .and_then(|c| c.estimate)
                .map(|e| e.offset_ns)
        };
        let (mut call, mut queue, mut span, mut completion) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for sub in &batch.submissions {
            let (Some((begin, end)), Some(offset)) = (sub.gpu_span_ns(), offset(sub.device)) else {
                continue;
            };
            call.push(sub.cpu_submitted_ns.saturating_sub(sub.cpu_submit_ns) as f64);
            queue.push(begin + offset - sub.cpu_submitted_ns as f64);
            span.push(end - begin);
            completion.push(sub.cpu_done_ns as f64 - (end + offset));
        }

        let some = |name: &str, v: Vec<f64>| (!v.is_empty()).then(|| stats("", name, v));
        SubmissionStats {
            count: span.len(),
            submit_call: some("submit call", call),
            queue_wait: some("queue wait", queue),
            gpu_span: some("gpu span", span),
            completion_latency: some("completion latency", completion),
        }
    }
}

/// Longest idle gaps listed in the text summary.
const LISTED_GAPS: usize = 5;

fn utilisation(f: &mut fmt::Formatter<'_>, u: &Utilisation) -> fmt::Result {
    writeln!(f, "GPU utilisation (CPU clock)")?;
    if u.devices.is_empty() {
        writeln!(f, "  (no submissions with timestamps and a clock estimate)")?;
    }
    for d in &u.devices {
        let measured = d.measured_ns();
        let pct = |ns: f64| {
            if measured > 0.0 {
                100.0 * ns / measured
            } else {
                0.0
            }
        };
        writeln!(
            f,
            "  device {}: busy {:.1}% of {} ({} in passes){}",
            d.device,
            pct(d.busy_ns),
            time(measured),
            time(d.pass_ns),
            if d.whole_command_buffers {
                ""
            } else {
                "; busy = first pass to last pass"
            },
        )?;
        for cause in IdleCause::ALL {
            let t = d.idle(cause);
            if t.count > 0 {
                writeln!(
                    f,
                    "    idle, {:<32} {:>5.1}%  {:>11} in {:>5} gaps, longest {}",
                    cause.label(),
                    pct(t.total_ns),
                    time(t.total_ns),
                    t.count,
                    time(t.max_ns),
                )?;
            }
        }
    }
    let worst = u.worst_gaps();
    if !worst.is_empty() {
        writeln!(f, "  Longest idle gaps")?;
        for g in worst.into_iter().take(LISTED_GAPS) {
            write!(
                f,
                "    {:>10}  device {} after submission {}: {}",
                time(g.duration_ns()),
                g.device,
                g.before,
                g.cause.label(),
            )?;
            match &g.wait {
                Some(w) => {
                    write!(f, "; {} in {}", w.lane_name, w.wait.what)?;
                    if let Some(s) = w.wait.submission {
                        write!(f, " on submission {s}")?;
                    }
                    if !w.scopes.is_empty() {
                        write!(f, " (in {})", w.scopes.join(" > "))?;
                    }
                    writeln!(f)?;
                }
                None => writeln!(f)?,
            }
        }
    }
    if u.lanes.iter().any(|l| l.waits > 0) {
        writeln!(f, "  CPU threads waiting for the GPU")?;
        for l in u.lanes.iter().filter(|l| l.waits > 0) {
            writeln!(
                f,
                "    {:<24} blocked {:>11}, awaiting {:>11} in {} waits; {} in top-level scopes",
                l.name,
                time(l.blocked_ns),
                time(l.awaiting_ns),
                l.waits,
                time(l.scoped_ns),
            )?;
        }
    }
    Ok(())
}

/// Formats nanoseconds with a unit that keeps 3–4 significant digits.
fn time(ns: f64) -> String {
    let abs = ns.abs();
    if abs >= 1.0e9 {
        format!("{:.3} s", ns / 1.0e9)
    } else if abs >= 1.0e6 {
        format!("{:.3} ms", ns / 1.0e6)
    } else if abs >= 1.0e3 {
        format!("{:.1} µs", ns / 1.0e3)
    } else {
        format!("{ns:.0} ns")
    }
}

fn table(
    f: &mut fmt::Formatter<'_>,
    title: &str,
    rows: &[ScopeStats],
    with_stream: bool,
    share_of: Option<f64>,
) -> fmt::Result {
    writeln!(f, "{title}")?;
    if rows.is_empty() {
        return writeln!(f, "  (none)");
    }
    let name_w = rows.iter().map(|r| r.name.chars().count()).max().unwrap_or(0).max(5);
    let stream_w = rows.iter().map(|r| r.stream.chars().count()).max().unwrap_or(0).max(6);
    let mut header = String::from("  ");
    if with_stream {
        header += &format!("{:<stream_w$}  ", "stream");
    }
    header += &format!(
        "{:<name_w$}  {:>7}  {:>11}  {:>10}  {:>10}  {:>10}  {:>10}",
        "scope", "count", "total", "mean", "p50", "p95", "max"
    );
    if share_of.is_some() {
        header += "  share";
    }
    writeln!(f, "{header}")?;
    writeln!(f, "  {}", "-".repeat(header.chars().count() - 2))?;
    for r in rows {
        let mut line = String::from("  ");
        if with_stream {
            line += &format!("{:<stream_w$}  ", r.stream);
        }
        line += &format!(
            "{:<name_w$}  {:>7}  {:>11}  {:>10}  {:>10}  {:>10}  {:>10}",
            r.name,
            r.count,
            time(r.total_ns),
            time(r.mean_ns),
            time(r.p50_ns),
            time(r.p95_ns),
            time(r.max_ns),
        );
        if let Some(total) = share_of.filter(|t| *t > 0.0) {
            line += &format!("  {:>4.1}%", 100.0 * r.total_ns / total);
        }
        writeln!(f, "{line}")?;
    }
    Ok(())
}

impl fmt::Display for ProfileSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gpu_total: f64 = self.gpu.iter().map(|r| r.total_ns).sum();
        table(
            f,
            "GPU passes (GPU clock)",
            &self.gpu,
            true,
            Some(gpu_total),
        )?;
        writeln!(f)?;
        table(
            f,
            "CPU scopes (nested scopes include their children)",
            &self.cpu,
            false,
            None,
        )?;
        writeln!(f)?;

        let s = &self.submissions;
        let rows: Vec<ScopeStats> = [
            &s.submit_call,
            &s.queue_wait,
            &s.gpu_span,
            &s.completion_latency,
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
        table(
            f,
            &format!("Submissions ({} with timed passes)", s.count),
            &rows,
            false,
            None,
        )?;
        writeln!(f)?;
        utilisation(f, &self.utilisation)?;
        writeln!(f)?;

        writeln!(f, "Clocks")?;
        for c in &self.clocks {
            write!(
                f,
                "  device {}: timestamps {}, period {:.3} ns/tick",
                c.device,
                if c.timestamps_supported { "on" } else { "unsupported" },
                c.timestamp_period_ns,
            )?;
            match c.estimate {
                Some(e) => writeln!(
                    f,
                    ", offset {} (up to {} later; hard lower bound {} earlier) over {} samples, \
                     {} resets, {} rejected",
                    time(e.offset_ns),
                    time(e.uncertainty_ns()),
                    time(e.offset_ns - e.lower_ns),
                    c.samples,
                    c.resets,
                    c.rejected,
                )?,
                None => writeln!(f, ", no offset estimate yet")?,
            }
        }
        let d = &self.dropped;
        if *d != DroppedCounts::default() {
            writeln!(
                f,
                "Dropped: {} CPU scopes, {} GPU passes, {} submissions, {} failed readbacks",
                d.cpu_scopes, d.gpu_passes, d.submissions, d.failed_readbacks
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::profiler::{CpuScopeRecord, GpuScopeRecord};

    #[test]
    fn groups_sorts_and_formats() {
        let gpu = |label: &str, begin: f64, end: f64| GpuScopeRecord {
            device: 0,
            stream: Arc::from("sim"),
            submission: 0,
            label: Arc::from(label),
            gpu_begin_ns: begin,
            gpu_end_ns: end,
            cpu_begin_ns: None,
            cpu_end_ns: None,
        };
        let batch = ProfileBatch {
            gpu_scopes: vec![
                gpu("small", 0.0, 1_000.0),
                gpu("big", 1_000.0, 101_000.0),
                gpu("big", 200_000.0, 500_000.0),
            ],
            cpu_scopes: vec![CpuScopeRecord {
                lane: 0,
                name: "step",
                depth: 0,
                start_ns: 10,
                end_ns: 2_010,
            }],
            ..Default::default()
        };
        let summary = ProfileSummary::from_batch(&batch);
        assert_eq!(summary.gpu[0].name, "big");
        assert_eq!(summary.gpu[0].count, 2);
        assert_eq!(summary.gpu[0].total_ns, 400_000.0);
        assert_eq!(summary.gpu[0].p50_ns, 100_000.0);
        assert_eq!(summary.gpu[0].max_ns, 300_000.0);
        assert_eq!(summary.cpu[0].mean_ns, 2_000.0);

        let text = summary.to_string();
        assert!(text.contains("big"), "{text}");
        assert!(text.contains("400.0 µs"), "{text}");
        assert!(text.contains("99.8%"), "{text}");
    }
}
