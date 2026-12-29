//! The Memory view: CPU and GPU memory over time, and who holds it, now or against an earlier
//! snapshot.

use std::collections::VecDeque;

use egui::{RichText, Ui};
use egui_plot::{HoverPosition, Legend, Line, Plot, PlotPoints};
use gpu_common::memory::{
    MemoryChange, MemoryKind, MemoryRow, MemorySample, MemorySnapshot, byte_change_label,
    byte_label,
};
use mem_track::capture;

use crate::ui::{Palette, series};

const SAMPLE_EVERY_NS: u64 = 100_000_000;
/// Five minutes at that rate.
const MAX_SAMPLES: usize = 3000;
/// How old the snapshot of "Now" may get while it is shown.
const REFRESH_NS: u64 = 500_000_000;
/// Taking another drops the oldest.
pub const MAX_SNAPSHOTS: usize = 12;
/// Rows drawn; the rest are only counted. The table lays out every row it has, seen or not.
const MAX_ROWS: usize = 200;
const PLOT_HEIGHT: f32 = 130.0;

/// A snapshot the user took.
struct Kept {
    number: usize,
    snapshot: MemorySnapshot,
}

impl Kept {
    fn title(&self) -> String {
        let s = &self.snapshot;
        let total = s.cpu_bytes + s.gpu_bytes.unwrap_or(0);
        format!("Snapshot {} · {}", self.number, byte_label(total))
    }
}

/// Samples, snapshots and what of them is shown.
pub(super) struct MemoryView {
    samples: VecDeque<MemorySample>,
    /// Memory as it is, or was when it was last shown.
    now: MemorySnapshot,
    /// Never retake [`Self::now`], for tests.
    fixed: bool,
    kept: Vec<Kept>,
    taken: usize,
    /// The number of the snapshot shown; `None` shows "Now".
    shown: Option<usize>,
    /// The number of the snapshot that the shown one is compared with.
    baseline: Option<usize>,
    kinds: [bool; MemoryKind::ALL.len()],
    /// Show the CPU's source lines instead of its scopes.
    by_line: bool,
    filter: String,
}

impl Default for MemoryView {
    fn default() -> Self {
        Self {
            samples: VecDeque::new(),
            now: MemorySnapshot::default(),
            fixed: false,
            kept: Vec::new(),
            taken: 0,
            shown: None,
            baseline: None,
            kinds: [true; MemoryKind::ALL.len()],
            by_line: false,
            filter: String::new(),
        }
    }
}

impl MemoryView {
    /// A view of these instead of the program's own memory, with `kept` as the snapshots taken.
    pub fn fixed(
        samples: Vec<MemorySample>,
        kept: Vec<MemorySnapshot>,
        now: MemorySnapshot,
    ) -> Self {
        let mut view = Self {
            samples: samples.into(),
            fixed: true,
            ..Self::default()
        };
        for snapshot in kept {
            view.now = snapshot;
            view.keep();
        }
        view.now = now;
        view
    }

    /// Records the totals, if the last time was long enough ago. Call once per frame.
    pub fn sample(&mut self) {
        let now = gpu_common::profiler::now_ns();
        if self
            .samples
            .back()
            .is_some_and(|s| now < s.time_ns + SAMPLE_EVERY_NS)
        {
            return;
        }
        if self.samples.len() >= MAX_SAMPLES {
            self.samples.pop_front();
        }
        self.samples.push_back(MemorySample::now());
    }

    fn refresh(&mut self, max_age_ns: u64) {
        let age = gpu_common::profiler::now_ns().saturating_sub(self.now.time_ns);
        if !self.fixed && (age >= max_age_ns || self.now.time_ns == 0) {
            self.now = MemorySnapshot::take();
        }
    }

    /// Keeps [`Self::now`], and compares with it if nothing else is chosen.
    fn keep(&mut self) {
        self.taken += 1;
        if self.kept.len() >= MAX_SNAPSHOTS {
            let dropped = self.kept.remove(0).number;
            self.shown = self.shown.filter(|n| *n != dropped);
            self.baseline = self.baseline.filter(|n| *n != dropped);
        }
        self.kept.push(Kept {
            number: self.taken,
            snapshot: self.now.clone(),
        });
        self.baseline.get_or_insert(self.taken);
    }

    fn get(&self, number: usize) -> Option<&MemorySnapshot> {
        self.kept
            .iter()
            .find(|k| k.number == number)
            .map(|k| &k.snapshot)
    }

    fn shown(&self) -> &MemorySnapshot {
        self.shown.and_then(|n| self.get(n)).unwrap_or(&self.now)
    }

    /// What has changed since the snapshot chosen to compare with, if one is.
    pub fn changes(&self) -> Option<Vec<MemoryChange>> {
        let baseline = self.get(self.baseline?)?;
        Some(if self.by_line {
            self.shown().by_line().changes_since(&baseline.by_line())
        } else {
            self.shown().changes_since(baseline)
        })
    }

    fn rows(&self) -> Vec<MemoryRow> {
        let shown = self.shown();
        if self.by_line {
            shown.by_line().rows
        } else {
            shown.rows.clone()
        }
    }

    /// Shows the CPU's source lines and starts capturing them, or goes back to its scopes.
    fn set_by_line(&mut self, on: bool) {
        self.by_line = on;
        if !self.fixed {
            capture::set_capturing(on);
            self.refresh(0);
        }
    }

    /// Ends what [`Self::set_by_line`] began, when the view goes away.
    pub fn stop_capturing(&self) {
        if self.by_line && !self.fixed {
            capture::set_capturing(false);
        }
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.kept.clear();
        self.shown = None;
        self.baseline = None;
    }

    /// The view's part of the panel's toolbar.
    pub fn toolbar(&mut self, ui: &mut Ui) {
        if ui
            .button("Take snapshot")
            .on_hover_text(
                "Keep what is allocated now. To find what a simulation leaves behind: take one, run \
                 and close the simulation, then read the table of what changed since.",
            )
            .clicked()
        {
            self.refresh(0);
            self.keep();
        }
        snapshot_picker(ui, "Show", &self.kept, &mut self.shown, "Now");
        snapshot_picker(
            ui,
            "Compare with",
            &self.kept,
            &mut self.baseline,
            "Nothing",
        );
        if ui
            .button("Reset peaks")
            .on_hover_text("Restart every CPU peak from what is allocated now")
            .clicked()
        {
            mem_track::reset_peaks();
            self.refresh(0);
        }
        if ui.button("Copy as text").clicked() {
            let shown = self.shown();
            ui.ctx().copy_text(if self.by_line {
                shown.by_line().to_string()
            } else {
                shown.to_string()
            });
        }
    }

    /// Draws the view. With `live` it follows the program's memory, else it holds still.
    pub fn ui(&mut self, ui: &mut Ui, live: bool) {
        if live || self.now.time_ns == 0 {
            self.refresh(REFRESH_NS);
        }
        totals_ui(ui, self.shown());
        self.plot(ui);
        ui.add_space(6.0);
        self.filters(ui);
        egui::ScrollArea::both()
            .id_salt("profiler:memory_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| match self.changes() {
                Some(changes) => {
                    let rows: Vec<_> = changes.iter().filter(|c| self.passes(&c.row)).collect();
                    changes_table(ui, &rows);
                }
                None => {
                    let rows = self.rows();
                    let rows: Vec<_> = rows
                        .iter()
                        .filter(|r| r.bytes > 0 && self.passes(r))
                        .collect();
                    rows_table(ui, &rows);
                }
            });
    }

    fn passes(&self, row: &MemoryRow) -> bool {
        let needle = self.filter.trim().to_lowercase();
        let has = |text: &str| text.to_lowercase().contains(&needle);
        self.kinds[row.kind as usize]
            && (needle.is_empty()
                || has(&row.scope)
                || has(&row.label)
                || row.location.as_deref().is_some_and(has))
    }

    fn filters(&mut self, ui: &mut Ui) {
        let worker = self.shown().worker.is_some();
        ui.horizontal_wrapped(|ui| {
            for kind in MemoryKind::ALL {
                if kind != MemoryKind::Worker || worker {
                    ui.toggle_value(&mut self.kinds[kind as usize], kind.as_str())
                        .on_hover_text(kind_help(kind));
                }
            }
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .hint_text("Filter by scope, label or file")
                    .desired_width(260.0),
            )
            .accessible_name("Filter the memory")
            .on_hover_text("Shows only what has this in its scope, label or file");
            let mut by_line = self.by_line;
            if capture::CAN_CAPTURE
                && ui
                    .toggle_value(&mut by_line, "CPU source lines")
                    .on_hover_text(CAPTURE_HELP)
                    .changed()
            {
                self.set_by_line(by_line);
            }
        });
    }

    fn plot(&self, ui: &mut Ui) {
        let dark = ui.visuals().dark_mode;
        let end = self.samples.back().map_or(0, |s| s.time_ns);
        let line = |name: &str, i: usize, bytes: fn(&MemorySample) -> u64| {
            let points: PlotPoints = self
                .samples
                .iter()
                .map(|s| [-((end - s.time_ns) as f64) * 1e-9, bytes(s) as f64 * 1e-6])
                .collect();
            Line::new(name.to_owned(), points)
                .width(1.8)
                .color(series(i, dark))
        };
        let plot = Plot::new("profiler:memory_plot")
            .legend(Legend::default().position(egui_plot::Corner::LeftTop))
            .grid_color(Palette::of(dark).plot_axis)
            .x_axis_formatter(|mark, _| format!("{} s", mark.value))
            .y_axis_label("MB")
            .include_y(0.0)
            .height(PLOT_HEIGHT)
            .allow_scroll(false)
            .label_formatter(|hover| match hover {
                HoverPosition::NearDataPoint {
                    plot_name,
                    position: p,
                    ..
                } => Some(format!(
                    "{plot_name} {}\n{:.1} s",
                    byte_label((p.y * 1e6) as u64),
                    p.x
                )),
                HoverPosition::Elsewhere { .. } => None,
            })
            .show(ui, |plot| {
                plot.line(line("CPU", 0, |s| s.cpu_bytes));
                plot.line(line("GPU", 1, |s| s.gpu_bytes));
            });
        crate::ui::describe_view(ui, &plot.response, "Memory over time", || {
            let most = |bytes: fn(&MemorySample) -> u64| byte_label(self.samples.iter().map(bytes).max().unwrap_or(0));
            format!("Up to {} on the CPU and {} on the GPU", most(|s| s.cpu_bytes), most(|s| s.gpu_bytes))
        });
    }
}

const CAPTURE_HELP: &str = "Record the call stack of CPU allocations from now on, and list the \
    lines that hold memory instead of the scopes. Large blocks are exact, small ones estimated from \
    a sample. Turn it on before what you want to see: earlier memory shows as 'not captured'. A \
    release build has no line numbers; use --profile profiling.";

fn kind_help(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::Cpu => "The program's heap, by the scope that allocated it",
        MemoryKind::Gpu => {
            "Buffers and textures, by the scope and source line that created them. In the browser, \
             dropped ones stay until JavaScript's garbage collector runs."
        }
        MemoryKind::Worker => {
            "The heaps of the Web Workers, as they were after their last job"
        }
    }
}

fn snapshot_picker(
    ui: &mut Ui,
    label: &str,
    kept: &[Kept],
    selected: &mut Option<usize>,
    none: &str,
) {
    let label_id = ui.label(label).id;
    let current = kept.iter().find(|k| Some(k.number) == *selected);
    egui::ComboBox::from_id_salt(("profiler:memory", label))
        .selected_text(current.map_or_else(|| none.to_owned(), Kept::title))
        .width(170.0)
        .show_ui(ui, |ui| {
            ui.selectable_value(selected, None, none);
            for k in kept.iter().rev() {
                ui.selectable_value(selected, Some(k.number), k.title());
            }
        })
        .response
        .labelled_by(label_id);
}

fn totals_ui(ui: &mut Ui, s: &MemorySnapshot) {
    let palette = Palette::of_ui(ui);
    ui.horizontal_wrapped(|ui| {
        let mut total = |name: &str, value: String, note: String| {
            ui.label(name);
            ui.strong(value);
            ui.colored_label(palette.text_muted, note);
            ui.add_space(12.0);
        };
        if s.cpu_peak_bytes > 0 {
            total(
                "CPU",
                byte_label(s.cpu_bytes),
                format!("peak {}", byte_label(s.cpu_peak_bytes)),
            );
        } else {
            total(
                "CPU",
                "not counted".to_owned(),
                "this program has no mem_track".to_owned(),
            );
        }
        match s.gpu_bytes {
            Some(bytes) => {
                let reserved = s
                    .gpu_reserved_bytes
                    .map(|r| format!("{} reserved", byte_label(r)));
                total("GPU", byte_label(bytes), reserved.unwrap_or_default());
            }
            None => total(
                "GPU",
                "–".to_owned(),
                "no solver has opened the GPU yet".to_owned(),
            ),
        }
        if let Some(w) = s.worker {
            let peak = format!("heaps of {} workers, peak {} in use", w.workers, byte_label(w.peak_bytes));
            total("Workers", byte_label(w.heap_bytes), peak);
        }
    });
}

pub(super) fn table(ui: &mut Ui, id: &str, headers: &[&str], add_rows: impl FnOnce(&mut Ui)) {
    egui::Grid::new(("profiler:memory", id))
        .striped(true)
        .num_columns(headers.len())
        .show(ui, |ui| {
            for header in headers {
                ui.strong(*header);
            }
            ui.end_row();
            add_rows(ui);
        });
}

fn rows_table(ui: &mut Ui, rows: &[&MemoryRow]) {
    if rows.is_empty() {
        ui.weak("Nothing to show.");
        return;
    }
    table(
        ui,
        "rows",
        &["", "Live", "Peak", "Count", "Scope", "Label", "Source line"],
        |ui| {
            for r in rows.iter().take(MAX_ROWS) {
                ui.label(r.kind.as_str());
                ui.label(byte_label(r.bytes));
                ui.label(r.peak_bytes.map_or_else(String::new, byte_label));
                ui.label(count_label(r));
                who_ui(ui, r);
                ui.end_row();
            }
        },
    );
    rest_ui(ui, rows.len());
}

fn changes_table(ui: &mut Ui, rows: &[&MemoryChange]) {
    if rows.is_empty() {
        ui.weak("Nothing has changed since that snapshot.");
        return;
    }
    let total: i64 = rows.iter().map(|c| c.change()).sum();
    ui.label(format!(
        "{} in all since that snapshot",
        byte_change_label(total)
    ));
    let headers = [
        "",
        "Change",
        "Before",
        "Live",
        "Count",
        "Scope",
        "Label",
        "Source line",
    ];
    table(ui, "changes", &headers, |ui| {
        let palette = Palette::of_ui(ui);
        for c in rows.iter().take(MAX_ROWS) {
            let color = if c.change() > 0 {
                palette.warn
            } else {
                palette.pass
            };
            ui.label(c.row.kind.as_str());
            ui.label(RichText::new(byte_change_label(c.change())).color(color));
            ui.label(byte_label(c.bytes_before));
            ui.label(byte_label(c.row.bytes));
            ui.label(count_label(&c.row));
            who_ui(ui, &c.row);
            ui.end_row();
        }
    });
    rest_ui(ui, rows.len());
}

/// Empty where it is not known, as for a worker.
fn count_label(row: &MemoryRow) -> String {
    if row.allocations == 0 && row.bytes > 0 {
        String::new()
    } else {
        row.allocations.to_string()
    }
}

/// The scope, label and source line cells.
fn who_ui(ui: &mut Ui, row: &MemoryRow) {
    if row.scope.is_empty() && row.kind == MemoryKind::Cpu {
        ui.weak("–")
            .on_hover_text("Allocated before source lines were recorded, or missed by the sample");
    } else if row.scope.is_empty() {
        ui.weak("untracked")
            .on_hover_text("Made by egui, wgpu or another library");
    } else {
        ui.label(short_path(&row.scope))
            .on_hover_text(row.scope.replace(" > ", "\n> "));
    }
    let label = ui.label(short_label(&row.label));
    if row.label.chars().count() > LABEL_CHARS {
        label.on_hover_text(&row.label);
    }
    let hover = match (&row.stack, row.kind) {
        (Some(stack), _) => stack,
        (None, MemoryKind::Gpu) => "Where it was created",
        (None, _) => "Where the scope is opened",
    };
    ui.label(row.location.as_deref().unwrap_or_default())
        .on_hover_text(hover);
}

/// Longest label shown whole: names of generic functions can fill a screen.
const LABEL_CHARS: usize = 60;

/// The end of a long `label`, where a function's own name is.
fn short_label(label: &str) -> String {
    match label.chars().count().checked_sub(LABEL_CHARS) {
        None | Some(0) => label.to_owned(),
        Some(extra) => format!("…{}", label.chars().skip(extra + 1).collect::<String>()),
    }
}

/// The innermost two scopes of `path`.
fn short_path(path: &str) -> String {
    let mut inner = path.rsplitn(3, " > ");
    match (inner.next(), inner.next(), inner.next()) {
        (Some(last), Some(outer), Some(_)) => format!("… > {outer} > {last}"),
        _ => path.to_owned(),
    }
}

fn rest_ui(ui: &mut Ui, rows: usize) {
    if rows > MAX_ROWS {
        ui.weak(format!(
            "{} smaller rows are not shown; filter to see them.",
            rows - MAX_ROWS
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_keep_their_innermost_scopes() {
        assert_eq!(short_path("a"), "a");
        assert_eq!(short_path("a > b"), "a > b");
        assert_eq!(short_path("a > b > c > d"), "… > c > d");
        assert_eq!(short_label(&"x".repeat(60)), "x".repeat(60));
        assert_eq!(
            short_label(&format!("{}::new", "é".repeat(90)))
                .chars()
                .count(),
            60
        );
    }

    #[test]
    fn a_dropped_snapshot_is_no_longer_compared_with() {
        let mut view = MemoryView::fixed(
            Vec::new(),
            vec![MemorySnapshot::default()],
            MemorySnapshot::default(),
        );
        assert_eq!(view.baseline, Some(1));
        for _ in 0..MAX_SNAPSHOTS {
            view.keep();
        }
        assert_eq!(view.kept.len(), MAX_SNAPSHOTS);
        assert!(view.changes().is_some_and(|c| c.is_empty()) || view.baseline.is_none());
        assert!(view.baseline != Some(1));
    }
}
