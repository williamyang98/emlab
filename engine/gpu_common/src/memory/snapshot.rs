//! CPU and GPU memory together at one moment, and what changed between two of them.

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, MutexGuard},
};

use mem_track::capture::{self, Frame, StackUsage};

use super::{report, totals};
use crate::profiler::{live_devices, now_ns};

/// Whose memory a [`MemoryRow`] counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemoryKind {
    /// The program's heap, as counted by [`mem_track`].
    Cpu,
    /// Buffers and textures of every device with a [`crate::GpuContext`].
    Gpu,
    /// The heap of a browser Web Worker, as it last reported it: see [`record_worker_memory`].
    Worker,
}

impl MemoryKind {
    pub const ALL: [Self; 3] = [Self::Cpu, Self::Gpu, Self::Worker];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "GPU",
            Self::Worker => "Worker",
        }
    }
}

/// What one scope holds on the CPU, or one allocation site on the GPU. Scopes inside it are rows of
/// their own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRow {
    pub kind: MemoryKind,
    /// The path of the scope that allocated it, as [`scope::path`] writes it. Empty for GPU memory
    /// made without [`super::TrackedDevice`], such as that of `egui` and of wgpu.
    pub scope: String,
    /// The label of the largest GPU allocation, or the function of a CPU source line.
    pub label: String,
    /// `file:line`: where the allocation was made, or where a CPU scope was opened.
    pub location: Option<String>,
    pub bytes: u64,
    pub allocations: u64,
    /// The most bytes it held since the start or [`mem_track::reset_peaks`]. Not known on the GPU.
    pub peak_bytes: Option<u64>,
    /// The program's functions that led to the largest allocation, one per line, innermost first.
    /// Only for CPU source lines.
    pub stack: Option<Arc<str>>,
}

/// What identifies a row in another snapshot.
type RowKey<'a> = (MemoryKind, &'a str, Option<&'a str>, &'a str);

impl MemoryRow {
    fn key(&self) -> RowKey<'_> {
        // The largest allocation of a site can change; only untracked rows are told apart by it.
        let label = if self.location.is_none() {
            self.label.as_str()
        } else {
            ""
        };
        (self.kind, &self.scope, self.location.as_deref(), label)
    }
}

/// How a [`MemoryRow`] differs between two snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryChange {
    /// The later row, or the earlier one with nothing live if it is gone.
    pub row: MemoryRow,
    pub bytes_before: u64,
    pub allocations_before: u64,
}

impl MemoryChange {
    /// Bytes gained, negative if it shrank.
    pub fn change(&self) -> i64 {
        self.row.bytes as i64 - self.bytes_before as i64
    }
}

/// A Web Worker's heap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerHeap {
    /// Size of its WebAssembly memory, which never shrinks.
    pub heap_bytes: u64,
    pub peak_bytes: u64,
}

static WORKER: Mutex<Option<(WorkerHeap, Vec<MemoryRow>)>> = Mutex::new(None);

fn worker() -> MutexGuard<'static, Option<(WorkerHeap, Vec<MemoryRow>)>> {
    WORKER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Keeps what a Web Worker reported of its own heap, which this program can't see, for later
/// [`MemorySnapshot`]s. Replaces the report before. The rows are a scope's path, live and peak bytes.
pub fn record_worker_memory(
    heap: WorkerHeap,
    scopes: impl IntoIterator<Item = (String, u64, u64)>,
) {
    let rows = scopes
        .into_iter()
        .map(|(scope, bytes, peak_bytes)| MemoryRow {
            kind: MemoryKind::Worker,
            scope,
            label: String::new(),
            location: None,
            bytes,
            allocations: 0,
            peak_bytes: Some(peak_bytes),
            stack: None,
        });
    let rows = rows.collect();
    *worker() = Some((heap, rows));
}

/// Total memory at one moment, cheap enough to read many times a second.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemorySample {
    /// On the clock of [`now_ns`].
    pub time_ns: u64,
    /// May lag by 64 KiB for each scope and group of threads. 0 if [`mem_track`] is not installed.
    pub cpu_bytes: u64,
    /// Leaves out the padding between allocations.
    pub gpu_bytes: u64,
}

impl MemorySample {
    pub fn now() -> Self {
        let gpu = live_devices()
            .iter()
            .map(totals)
            .map(|t| t.buffer_bytes + t.texture_bytes)
            .sum();
        Self {
            time_ns: now_ns(),
            cpu_bytes: mem_track::live_bytes(),
            gpu_bytes: gpu,
        }
    }
}

/// CPU and GPU memory at one moment, by scope and source line. `to_string()` is a text table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// On the clock of [`now_ns`].
    pub time_ns: u64,
    /// Everything that is live or was since the peaks were reset, largest first.
    pub rows: Vec<MemoryRow>,
    /// The source lines that hold CPU memory, largest first, as far as [`mem_track::capture`] saw.
    /// This is the memory of the CPU's [`Self::rows`] again: see [`Self::by_line`].
    pub cpu_lines: Vec<MemoryRow>,
    /// 0 if [`mem_track::TrackingAllocator`] is not the global allocator.
    pub cpu_bytes: u64,
    /// The most the CPU held at once since the start or [`mem_track::reset_peaks`].
    pub cpu_peak_bytes: u64,
    /// `None` if there is no device, or none that lists its allocations: see [`report`].
    pub gpu_bytes: Option<u64>,
    /// What wgpu holds from the driver, where that is known.
    pub gpu_reserved_bytes: Option<u64>,
    /// `None` until a worker has reported. Always `None` on native.
    pub worker: Option<WorkerHeap>,
}

impl MemorySnapshot {
    /// Reads everything. Takes well under a millisecond for hundreds of scopes and allocations, so
    /// a few times a second is fine, but not every frame.
    pub fn take() -> Self {
        scope::scope!("MemorySnapshot::take");
        let cpu_peak_bytes = mem_track::peak_bytes();
        let cpu = mem_track::snapshot();
        let cpu_bytes = cpu.iter().map(|u| u.live_bytes).sum();
        let mut rows: Vec<MemoryRow> = cpu
            .into_iter()
            .filter(|u| u.peak_bytes > 0)
            .map(|u| MemoryRow {
                kind: MemoryKind::Cpu,
                scope: scope::path(u.scope),
                label: String::new(),
                location: scope::info(u.scope)
                    .location
                    .map(|l| source_line(l.file(), l.line())),
                bytes: u.live_bytes,
                allocations: u.live_allocations,
                peak_bytes: Some(u.peak_bytes),
                stack: None,
            })
            .collect();

        let reports: Vec<_> = live_devices().iter().filter_map(report).collect();
        let gpu_bytes =
            (!reports.is_empty()).then(|| reports.iter().map(|r| r.allocated_bytes).sum());
        let gpu_reserved_bytes = reports
            .iter()
            .filter_map(|r| r.reserved_bytes)
            .reduce(|a, b| a + b);
        let gpu = reports.iter().flat_map(|r| r.by_site()).map(|u| MemoryRow {
            kind: MemoryKind::Gpu,
            scope: u.site.map_or_else(String::new, |s| scope::path(s.scope)),
            label: u.label,
            location: u
                .site
                .map(|s| source_line(s.location.file(), s.location.line())),
            bytes: u.bytes,
            allocations: u.allocations as u64,
            peak_bytes: None,
            stack: None,
        });
        rows.extend(gpu);

        let worker = worker().as_ref().map(|(heap, worker_rows)| {
            rows.extend(worker_rows.iter().cloned());
            *heap
        });
        Self {
            time_ns: now_ns(),
            rows: merged(rows),
            cpu_lines: merged(capture::captured().iter().map(line_row).collect()),
            cpu_bytes,
            cpu_peak_bytes: cpu_peak_bytes.max(cpu_bytes),
            gpu_bytes,
            gpu_reserved_bytes,
            worker,
        }
    }

    /// The same snapshot with the CPU's rows by source line instead of by scope. What is missing from
    /// the lines, mostly memory from before capturing began, is one row without a scope.
    pub fn by_line(&self) -> Self {
        let (cpu, mut rows): (Vec<_>, Vec<_>) =
            self.rows.iter().cloned().partition(|r| r.kind == MemoryKind::Cpu);
        let total: u64 = cpu.iter().map(|r| r.bytes).sum();
        let captured: u64 = self.cpu_lines.iter().map(|r| r.bytes).sum();
        rows.extend(self.cpu_lines.iter().cloned());
        if total > captured {
            rows.push(MemoryRow {
                kind: MemoryKind::Cpu,
                scope: String::new(),
                label: "not captured".to_owned(),
                location: None,
                bytes: total - captured,
                allocations: 0,
                peak_bytes: None,
                stack: None,
            });
        }
        rows.sort_by_key(|r| std::cmp::Reverse(r.bytes));
        Self {
            rows,
            ..self.clone()
        }
    }

    /// The rows whose live bytes differ from those of `before`, largest change first.
    pub fn changes_since(&self, before: &Self) -> Vec<MemoryChange> {
        let mut earlier: HashMap<RowKey<'_>, &MemoryRow> =
            before.rows.iter().map(|r| (r.key(), r)).collect();
        let mut changes: Vec<MemoryChange> = self
            .rows
            .iter()
            .map(|row| {
                let old = earlier.remove(&row.key());
                MemoryChange {
                    row: row.clone(),
                    bytes_before: old.map_or(0, |r| r.bytes),
                    allocations_before: old.map_or(0, |r| r.allocations),
                }
            })
            .collect();
        changes.extend(earlier.into_values().map(|old| MemoryChange {
            row: MemoryRow {
                bytes: 0,
                allocations: 0,
                ..old.clone()
            },
            bytes_before: old.bytes,
            allocations_before: old.allocations,
        }));
        changes.retain(|c| c.change() != 0);
        changes.sort_by(|a, b| {
            let size = |c: &MemoryChange| c.change().unsigned_abs();
            size(b)
                .cmp(&size(a))
                .then_with(|| a.row.key().cmp(&b.row.key()))
        });
        changes
    }
}

/// Functions of a stack listed in [`MemoryRow::stack`].
const STACK_LINES: usize = 12;

/// The source line that holds what `usage` counts: the innermost that is the program's own.
fn line_row(usage: &StackUsage) -> MemoryRow {
    let describe = |f: &Frame| match &f.location {
        Some((file, line)) => format!("{}  {}", f.function, source_line(file, *line)),
        None => f.function.clone(),
    };
    let mut first = None;
    let mut stack = Vec::new();
    for &address in &usage.stack {
        for frame in capture::resolve(address).iter().filter(|f| f.is_program()) {
            first.get_or_insert_with(|| frame.clone());
            stack.push(describe(frame));
        }
        if stack.len() >= STACK_LINES {
            break;
        }
    }
    let (label, location) = first.map_or_else(
        || ("unknown function".to_owned(), None),
        |f| (f.function, f.location.map(|(file, line)| source_line(&file, line))),
    );
    MemoryRow {
        kind: MemoryKind::Cpu,
        scope: scope::path(usage.scope),
        label,
        location,
        bytes: usage.live_bytes,
        allocations: usage.live_allocations,
        peak_bytes: None,
        stack: (!stack.is_empty()).then(|| stack.join("\n").into()),
    }
}

/// `rows` with those of one key added up, as two devices or call stacks can share a line, largest
/// first. Their peaks are added up too, though they may not have been at the same moment.
fn merged(mut rows: Vec<MemoryRow>) -> Vec<MemoryRow> {
    // The largest of each key comes first, so its label and stack stand for the rest.
    rows.sort_by(|a, b| a.key().cmp(&b.key()).then(b.bytes.cmp(&a.bytes)));
    rows.dedup_by(|row, same| {
        let shared = row.key() == same.key();
        if shared {
            same.bytes += row.bytes;
            same.allocations += row.allocations;
            same.peak_bytes = same.peak_bytes.zip(row.peak_bytes).map(|(a, b)| a + b);
        }
        shared
    });
    rows.sort_by_key(|r| std::cmp::Reverse(r.bytes));
    rows
}

/// `file:line` with forward slashes, from the crate's folder on for files of this repository. The
/// compiler gives their path from the repository's folder, debug info the whole path.
fn source_line(file: &str, line: u32) -> String {
    let file = file.replace('\\', "/");
    let file = file
        .strip_prefix("engine/")
        .or_else(|| Some(file.rsplit_once("/engine/")?.1))
        .unwrap_or(&file);
    format!("{file}:{line}")
}

/// Formats bytes in decimal units: 1 MB is 10⁶ bytes.
pub fn byte_label(bytes: u64) -> String {
    let b = bytes as f64;
    match bytes {
        0..1_000 => format!("{bytes} B"),
        1_000..1_000_000 => format!("{:.1} kB", b / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1} MB", b / 1e6),
        _ => format!("{:.2} GB", b / 1e9),
    }
}

/// [`byte_label`] with a sign: `+1.2 MB`.
pub fn byte_change_label(change: i64) -> String {
    let sign = match change {
        0 => "",
        1.. => "+",
        _ => "−",
    };
    format!("{sign}{}", byte_label(change.unsigned_abs()))
}

/// Rows written by `Display`; the rest are only counted.
const PRINTED_ROWS: usize = 40;

impl fmt::Display for MemorySnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CPU {} (peak {})",
            byte_label(self.cpu_bytes),
            byte_label(self.cpu_peak_bytes)
        )?;
        if let Some(bytes) = self.gpu_bytes {
            write!(f, ", GPU {}", byte_label(bytes))?;
        }
        if let Some(bytes) = self.gpu_reserved_bytes {
            write!(f, " ({} reserved)", byte_label(bytes))?;
        }
        if let Some(heap) = self.worker {
            let (heap, peak) = (byte_label(heap.heap_bytes), byte_label(heap.peak_bytes));
            write!(f, ", worker heap {heap} (peak {peak})")?;
        }
        writeln!(
            f,
            "\n{:<6} {:>10} {:>10} {:>7}  scope, label, source line",
            "", "live", "peak", "count"
        )?;
        for r in self.rows.iter().take(PRINTED_ROWS) {
            let peak = r.peak_bytes.map_or_else(|| "-".to_owned(), byte_label);
            write!(
                f,
                "{:<6} {:>10} {peak:>10} {:>7}  ",
                r.kind.as_str(),
                byte_label(r.bytes),
                r.allocations
            )?;
            writeln!(f, "{}", describe(r))?;
        }
        let rest = self.rows.len().saturating_sub(PRINTED_ROWS);
        if rest > 0 {
            writeln!(f, "... and {rest} more")?;
        }
        Ok(())
    }
}

fn describe(row: &MemoryRow) -> String {
    let scope = if row.scope.is_empty() {
        "untracked"
    } else {
        &row.scope
    };
    let label = if row.label.is_empty() {
        String::new()
    } else {
        format!(", {}", row.label)
    };
    let location = row
        .location
        .as_ref()
        .map_or_else(String::new, |l| format!(", {l}"));
    format!("{scope}{label}{location}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: MemoryKind, scope: &str, label: &str, line: Option<u32>, bytes: u64) -> MemoryRow {
        MemoryRow {
            kind,
            scope: scope.to_owned(),
            label: label.to_owned(),
            location: line.map(|l| source_line("engine\\a\\src\\lib.rs", l)),
            bytes,
            allocations: 1,
            peak_bytes: None,
            stack: None,
        }
    }

    fn snapshot(rows: Vec<MemoryRow>) -> MemorySnapshot {
        MemorySnapshot {
            rows,
            ..Default::default()
        }
    }

    #[test]
    fn changes_match_rows_by_site_and_list_what_is_gone() {
        use MemoryKind::{Cpu, Gpu};
        let before = snapshot(vec![
            row(Gpu, "build", "ex", Some(1), 100),
            row(Gpu, "build", "ez", Some(2), 50),
            row(Gpu, "", "egui", None, 10),
            row(Cpu, "build", "", Some(1), 7),
        ]);
        let after = snapshot(vec![
            // The same site, though its largest allocation has another label.
            row(Gpu, "build", "ey", Some(1), 130),
            row(Gpu, "", "wgpu", None, 5),
            row(Cpu, "build", "", Some(1), 7),
        ]);
        let changes: Vec<_> = after
            .changes_since(&before)
            .iter()
            .map(|c| (c.row.label.clone(), c.bytes_before, c.row.bytes))
            .collect();
        let expected = [
            ("ez", 50, 0),
            ("ey", 100, 130),
            ("egui", 10, 0),
            ("wgpu", 0, 5),
        ];
        assert_eq!(changes, expected.map(|(l, a, b)| (l.to_owned(), a, b)));
        assert!(after.changes_since(&after).is_empty());
    }

    #[test]
    fn lines_replace_the_scopes_and_the_rest_stays_visible() {
        use MemoryKind::{Cpu, Gpu};
        let snapshot = MemorySnapshot {
            cpu_lines: vec![row(Cpu, "build", "f", Some(9), 70)],
            ..snapshot(vec![
                row(Cpu, "build", "", Some(1), 100),
                row(Gpu, "build", "ex", Some(2), 50),
            ])
        };
        let rows = snapshot.by_line().rows;
        let rows: Vec<_> = rows.iter().map(|r| (r.label.as_str(), r.bytes)).collect();
        assert_eq!(rows, [("f", 70), ("ex", 50), ("not captured", 30)]);
    }

    #[test]
    fn rows_of_one_site_on_two_devices_are_added_up() {
        let rows = [
            row(MemoryKind::Gpu, "build", "ex", Some(1), 100),
            row(MemoryKind::Gpu, "build", "ex", Some(1), 20),
        ];
        let merged = merged(rows.into());
        assert_eq!(
            (merged.len(), merged[0].bytes, merged[0].allocations),
            (1, 120, 2)
        );
    }

    #[test]
    fn labels_pick_a_unit_and_keep_the_sign() {
        assert_eq!(byte_label(999), "999 B");
        assert_eq!(byte_label(1_500), "1.5 kB");
        assert_eq!(byte_label(376_410_000), "376.4 MB");
        assert_eq!(byte_label(2_500_000_000), "2.50 GB");
        assert_eq!(byte_change_label(-1_500), "−1.5 kB");
        assert_eq!(byte_change_label(0), "0 B");
        assert_eq!(source_line("engine\\a\\src\\lib.rs", 3), "a/src/lib.rs:3");
        assert_eq!(source_line("C:\\x\\engine\\a\\b.rs", 3), "a/b.rs:3");
    }
}
