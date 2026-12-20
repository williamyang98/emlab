//! Profiles as Chrome Trace Event JSON, which ui.perfetto.dev, `chrome://tracing` and Tracy's
//! `tracy-import-chrome` open.
//!
//! One process for the CPU (a thread per lane, with scopes and waits) and one per GPU device (a
//! thread per stream with its passes, one with each stream's submissions, and one with idle gaps
//! named by their [`IdleCause`]). GPU times are placed on the CPU clock with each device's latest
//! offset estimate; a device without one is left out. Times are microseconds from the earliest
//! record.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    io::{self, Write},
};

use super::{IdleCause, ProfileBatch, SessionEdge, Utilisation};

/// The CPU's process id; GPU device `d` is `GPU_PID_BASE + d`, sessions are `SESSION_PID`.
const CPU_PID: u32 = 1;
const SESSION_PID: u32 = 2;
const MEMORY_PID: u32 = 3;
const GPU_PID_BASE: u32 = 10;

/// Appends `s` to `out` as a JSON string, quotes included.
fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Events {
    out: String,
    first: bool,
    t0_ns: f64,
}

impl Events {
    fn begin(&mut self) {
        if !self.first {
            self.out.push_str(",\n");
        }
        self.first = false;
    }

    fn name_meta(&mut self, kind: &str, pid: u32, tid: Option<u32>, name: &str) {
        self.begin();
        let _ = write!(self.out, "{{\"ph\":\"M\",\"name\":\"{kind}\",\"pid\":{pid}");
        if let Some(tid) = tid {
            let _ = write!(self.out, ",\"tid\":{tid}");
        }
        self.out.push_str(",\"args\":{\"name\":");
        json_str(&mut self.out, name);
        self.out.push_str("}}");
    }

    /// A complete event from `start_ns` to `end_ns` (CPU clock). `args` is a JSON object body.
    /// `at` is the event's (process, thread); `span` its (start, end).
    fn span(&mut self, at: (u32, u32), name: &str, cat: &str, span: (f64, f64), args: &str) {
        let ((pid, tid), (start_ns, end_ns)) = (at, span);
        self.begin();
        let ts = (start_ns - self.t0_ns) / 1e3;
        let dur = ((end_ns - start_ns) / 1e3).max(0.0);
        let _ = write!(
            self.out,
            "{{\"ph\":\"X\",\"pid\":{pid},\"tid\":{tid},\"name\":"
        );
        json_str(&mut self.out, name);
        let _ = write!(
            self.out,
            ",\"cat\":\"{cat}\",\"ts\":{ts:.3},\"dur\":{dur:.3}"
        );
        if !args.is_empty() {
            let _ = write!(self.out, ",\"args\":{{{args}}}");
        }
        self.out.push('}');
    }

    /// A counter sample at `time_ns` (CPU clock). `args` is a JSON object body.
    fn counter(&mut self, pid: u32, name: &str, time_ns: f64, args: &str) {
        self.begin();
        let ts = (time_ns - self.t0_ns) / 1e3;
        let _ = write!(self.out, "{{\"ph\":\"C\",\"pid\":{pid},\"name\":");
        json_str(&mut self.out, name);
        let _ = write!(self.out, ",\"ts\":{ts:.3},\"args\":{{{args}}}}}");
    }
}

/// Writes `batch` as Chrome Trace Event JSON.
pub fn write_chrome_trace(batch: &ProfileBatch, out: &mut impl Write) -> io::Result<()> {
    out.write_all(chrome_trace(batch).as_bytes())
}

/// `batch` as Chrome Trace Event JSON.
pub fn chrome_trace(batch: &ProfileBatch) -> String {
    let offset = |device: u32| {
        batch
            .clocks
            .iter()
            .rev()
            .find(|c| c.device == device)
            .and_then(|c| c.estimate)
            .map(|e| e.offset_ns)
    };
    let t0_ns = batch
        .cpu_scopes
        .iter()
        .map(|s| s.start_ns as f64)
        .chain(batch.waits.iter().map(|w| w.start_ns as f64))
        .chain(batch.submissions.iter().map(|s| s.cpu_submit_ns as f64))
        .chain(batch.sessions.iter().map(|s| s.at_ns as f64))
        .chain(batch.memory_samples.iter().map(|m| m.time_ns as f64))
        .fold(f64::INFINITY, f64::min);
    let mut ev = Events {
        out: String::from("{\"displayTimeUnit\":\"ns\",\"traceEvents\":[\n"),
        first: true,
        t0_ns: if t0_ns.is_finite() { t0_ns } else { 0.0 },
    };

    // CPU threads: scopes, then waits on the same thread.
    ev.name_meta("process_name", CPU_PID, None, "CPU");
    for lane in &batch.cpu_lanes {
        ev.name_meta("thread_name", CPU_PID, Some(lane.lane), &lane.name);
    }
    for s in &batch.cpu_scopes {
        let args = format!("\"depth\":{}", s.depth);
        ev.span(
            (CPU_PID, s.lane),
            s.name,
            "scope",
            (s.start_ns as f64, s.end_ns as f64),
            &args,
        );
    }
    for w in &batch.waits {
        let mut args = format!("\"blocking\":{}", w.blocking);
        if let Some(sub) = w.submission {
            let _ = write!(args, ",\"submission\":{sub}");
        }
        ev.span(
            (CPU_PID, w.lane),
            w.what,
            "wait",
            (w.start_ns as f64, w.end_ns as f64),
            &args,
        );
    }

    // Sessions, one row, from begin to end.
    let mut open: BTreeMap<u64, (u64, &str)> = BTreeMap::new();
    let mut named_sessions = false;
    for e in &batch.sessions {
        match e.edge {
            SessionEdge::Begin => {
                open.insert(e.id, (e.at_ns, &e.name));
            }
            SessionEdge::End => {
                if let Some((start, name)) = open.remove(&e.id) {
                    if !named_sessions {
                        ev.name_meta("process_name", SESSION_PID, None, "Sessions");
                        named_sessions = true;
                    }
                    ev.span(
                        (SESSION_PID, 0),
                        name,
                        "session",
                        (start as f64, e.at_ns as f64),
                        "",
                    );
                }
            }
        }
    }

    // Memory counter tracks (CPU and GPU live MB over time).
    if !batch.memory_samples.is_empty() {
        ev.name_meta("process_name", MEMORY_PID, None, "Memory");
        for m in &batch.memory_samples {
            let cpu_mb = m.cpu_bytes as f64 * 1e-6;
            let gpu_mb = m.gpu_bytes as f64 * 1e-6;
            ev.counter(
                MEMORY_PID,
                "CPU live (MB)",
                m.time_ns as f64,
                &format!("\"MB\":{cpu_mb:.3}"),
            );
            ev.counter(
                MEMORY_PID,
                "GPU live (MB)",
                m.time_ns as f64,
                &format!("\"MB\":{gpu_mb:.3}"),
            );
        }
    }

    // GPU devices: a thread per stream for passes, one per stream for submissions, and the idle
    // gaps.
    let mut devices: Vec<u32> = batch.submissions.iter().map(|s| s.device).collect();
    devices.sort_unstable();
    devices.dedup();
    let utilisation = Utilisation::from_batch(batch, None);
    for device in devices {
        let Some(offset) = offset(device) else {
            continue;
        };
        let pid = GPU_PID_BASE + device;
        ev.name_meta("process_name", pid, None, &format!("GPU {device}"));
        let mut streams: Vec<&str> = batch
            .submissions
            .iter()
            .filter(|s| s.device == device)
            .map(|s| &*s.stream)
            .collect();
        streams.sort_unstable();
        streams.dedup();
        let tid_of = |stream: &str| streams.iter().position(|s| *s == stream).unwrap_or(0) as u32;
        let idle_tid = 0;
        ev.name_meta("thread_name", pid, Some(idle_tid), "idle gaps");
        for (i, stream) in streams.iter().enumerate() {
            let i = i as u32;
            ev.name_meta(
                "thread_name",
                pid,
                Some(1 + 2 * i),
                &format!("{stream} submissions"),
            );
            ev.name_meta(
                "thread_name",
                pid,
                Some(2 + 2 * i),
                &format!("{stream} passes"),
            );
        }
        for s in batch.submissions.iter().filter(|s| s.device == device) {
            let Some((a, b)) = s.gpu_span_ns() else {
                continue;
            };
            let args = format!(
                "\"submit_call_ns\":{},\"timed_passes\":{}",
                s.cpu_submitted_ns.saturating_sub(s.cpu_submit_ns),
                s.timed_passes
            );
            let tid = 1 + 2 * tid_of(&s.stream);
            let name = format!("submission {}", s.id);
            ev.span(
                (pid, tid),
                &name,
                "submission",
                (a + offset, b + offset),
                &args,
            );
        }
        for p in batch.gpu_scopes.iter().filter(|p| p.device == device) {
            let args = format!("\"submission\":{}", p.submission);
            let tid = 2 + 2 * tid_of(&p.stream);
            let (a, b) = (p.gpu_begin_ns + offset, p.gpu_end_ns + offset);
            ev.span((pid, tid), &p.label, "pass", (a, b), &args);
        }
        if let Some(d) = utilisation.devices.iter().find(|d| d.device == device) {
            for g in &d.gaps {
                let cause = match g.cause {
                    IdleCause::SyncStall => "sync_stall",
                    IdleCause::Queued => "queued",
                    IdleCause::Starved => "starved",
                };
                let mut args = format!("\"before\":{},\"after\":{}", g.before, g.after);
                if let Some(w) = &g.wait {
                    args.push_str(",\"waiting_thread\":");
                    json_str(&mut args, &w.lane_name);
                    args.push_str(",\"waited_in\":");
                    json_str(&mut args, w.wait.what);
                    args.push_str(",\"call_path\":");
                    json_str(&mut args, &w.scopes.join(" > "));
                }
                let name = format!("idle: {cause}");
                ev.span(
                    (pid, idle_tid),
                    &name,
                    "idle",
                    (g.start_ns, g.end_ns),
                    &args,
                );
            }
        }
    }

    ev.out.push_str("\n]}\n");
    ev.out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::profiler::{
        ClockStatus, CpuLaneInfo, CpuScopeRecord, GpuScopeRecord, OffsetEstimate, SessionEvent,
        SubmissionRecord, WaitRecord,
    };

    #[test]
    fn records_become_named_complete_events() {
        let batch = ProfileBatch {
            cpu_lanes: vec![CpuLaneInfo {
                lane: 0,
                name: Arc::from("main \"thread\""),
            }],
            cpu_scopes: vec![CpuScopeRecord {
                lane: 0,
                name: "Simulation::step",
                depth: 0,
                start_ns: 1_000,
                end_ns: 3_000,
            }],
            waits: vec![WaitRecord {
                lane: 0,
                what: "GpuStream::sync",
                blocking: true,
                device: Some(0),
                submission: Some(0),
                start_ns: 3_000,
                end_ns: 9_000,
            }],
            submissions: vec![SubmissionRecord {
                device: 0,
                stream: Arc::from("sim"),
                id: 0,
                cpu_submit_ns: 2_000,
                cpu_submitted_ns: 2_500,
                cpu_done_ns: 9_000,
                gpu_begin_ns: Some(3_000.0),
                gpu_end_ns: Some(8_000.0),
                gpu_cb_begin_ns: None,
                gpu_cb_end_ns: None,
                timed_passes: 1,
            }],
            gpu_scopes: vec![GpuScopeRecord {
                device: 0,
                stream: Arc::from("sim"),
                submission: 0,
                label: Arc::from("kernel_update_voltage:X"),
                gpu_begin_ns: 3_000.0,
                gpu_end_ns: 8_000.0,
                cpu_begin_ns: None,
                cpu_end_ns: None,
            }],
            clocks: vec![ClockStatus {
                device: 0,
                timestamps_supported: true,
                timestamp_period_ns: 1.0,
                estimate: Some(OffsetEstimate {
                    offset_ns: 0.0,
                    lower_ns: 0.0,
                    upper_ns: 0.0,
                }),
                samples: 1,
                resets: 0,
                rejected: 0,
            }],
            sessions: vec![
                SessionEvent {
                    id: 7,
                    name: Arc::from("run"),
                    edge: SessionEdge::Begin,
                    at_ns: 500,
                },
                SessionEvent {
                    id: 7,
                    name: Arc::from("run"),
                    edge: SessionEdge::End,
                    at_ns: 9_500,
                },
            ],
            memory_samples: vec![crate::memory::MemorySample {
                time_ns: 2_500,
                cpu_bytes: 12_500_000,
                gpu_bytes: 48_000_000,
            }],
            ..Default::default()
        };
        let json = chrome_trace(&batch);
        // Times are microseconds from the earliest record (the session's begin, 500 ns).
        assert!(
            json.contains(
                "\"name\":\"Simulation::step\",\"cat\":\"scope\",\"ts\":0.500,\"dur\":2.000"
            ),
            "{json}"
        );
        assert!(
            json.contains("\"name\":\"GpuStream::sync\",\"cat\":\"wait\""),
            "{json}"
        );
        assert!(
            json.contains(
                "\"name\":\"kernel_update_voltage:X\",\"cat\":\"pass\",\"ts\":2.500,\"dur\":5.000"
            ),
            "{json}"
        );
        assert!(
            json.contains("\"name\":\"run\",\"cat\":\"session\""),
            "{json}"
        );
        assert!(json.contains("main \\\"thread\\\""), "{json}");
        assert!(
            json.contains("\"ph\":\"C\",\"pid\":3,\"name\":\"CPU live (MB)\",\"ts\":2.000,\"args\":{\"MB\":12.500}"),
            "{json}"
        );
        assert!(
            json.contains("\"ph\":\"C\",\"pid\":3,\"name\":\"GPU live (MB)\",\"ts\":2.000,\"args\":{\"MB\":48.000}"),
            "{json}"
        );
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert!(parsed["traceEvents"].as_array().unwrap().len() > 8);
    }
}
