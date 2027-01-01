//! A live view of `gpu_common::profiler`: CPU threads and GPU streams on one timeline, a
//! flamegraph of where the time went, how busy each GPU was and why it sat idle, the same
//! statistics as the text table, and which scopes hold CPU and GPU memory.
//!
//! [`ProfilerPanel`] turns profiling on while it exists. Call [`ProfilerPanel::collect`] once per
//! frame, even while its window is hidden, so the profiler's buffers never fill, and
//! [`ProfilerPanel::ui`] to draw it.

mod captures;
mod flame;
mod history;
mod memory;
mod shared;
mod stalls;
mod timeline;
mod workers;

use std::{cell::RefCell, collections::HashMap, time::Duration};

use egui::{Color32, RichText, Ui};
use gpu_common::{
    memory::{MemorySample, MemorySnapshot},
    profiler::{self, ProfileSummary, ScopeStats, SessionEdge},
};

use memory::MemoryView;

pub use captures::{Capture, Captures, MAX_CAPTURES};
pub use flame::{FlameNode, cpu_tree, gpu_tree};
pub use history::{DEFAULT_RETENTION_NS, ProfileHistory};
pub use shared::SharedProfiler;

/// Switches between the workspace and the profiler, where a host offers one.
pub const SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(
    egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT),
    egui::Key::P,
);
pub use timeline::TimelineView;

use crate::ui::{Palette, series, tab};

/// Formats nanoseconds with a unit that keeps 3–4 significant digits.
pub fn time_label(ns: f64) -> String {
    let abs = ns.abs();
    if abs >= 1.0e9 {
        format!("{:.3} s", ns / 1.0e9)
    } else if abs >= 1.0e6 {
        format!("{:.2} ms", ns / 1.0e6)
    } else if abs >= 1.0e3 {
        format!("{:.1} µs", ns / 1.0e3)
    } else {
        format!("{ns:.0} ns")
    }
}

/// One colour per scope name, assigned in the order the panel first draws each name, so the
/// first eight names get distinct series colours and later ones lighter and darker variants.
#[derive(Default)]
pub struct ScopeColors {
    order: RefCell<HashMap<String, usize>>,
}

impl ScopeColors {
    pub fn get(&self, name: &str, dark_mode: bool) -> Color32 {
        let mut order = self.order.borrow_mut();
        let i = match order.get(name) {
            Some(&i) => i,
            None => {
                let i = order.len();
                order.insert(name.to_owned(), i);
                i
            }
        };
        let base = series(i % 8, dark_mode);
        let (toward, amount) = if dark_mode {
            (Color32::WHITE, Color32::BLACK)
        } else {
            (Color32::BLACK, Color32::WHITE)
        };
        match (i / 8) % 3 {
            0 => base,
            1 => base.lerp_to_gamma(toward, 0.35),
            _ => base.lerp_to_gamma(amount, 0.3),
        }
    }
}

/// Text colour that reads on `fill`: the series colours are light in dark mode and dark in light.
fn text_on(_fill: Color32, dark_mode: bool) -> Color32 {
    if dark_mode {
        Color32::from_rgb(12, 14, 20)
    } else {
        Color32::WHITE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Timeline,
    Flamegraph,
    Utilisation,
    Table,
    Memory,
    Workers,
}

/// Which records the flamegraph and table summarise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Span {
    /// What the timeline shows.
    Visible,
    /// Everything still in the history.
    All,
}

const WINDOWS: [(&str, f64); 5] = [
    ("10 ms", 10.0e6),
    ("50 ms", 50.0e6),
    ("200 ms", 200.0e6),
    ("1 s", 1.0e9),
    ("5 s", 5.0e9),
];

/// The profiler window's state. Creating one turns profiling on; dropping it turns it off.
///
/// Besides the rolling live history it keeps one capture per profiler session (the Tests page
/// opens one per run), so a run stays whole after it ends.
pub struct ProfilerPanel {
    live: ProfileHistory,
    captures: Captures,
    /// The capture shown, by session id; `None` shows the live history.
    selected: Option<u64>,
    /// Switch to each run's capture as it begins.
    show_runs: bool,
    /// Record only while a session is open.
    sessions_only: bool,
    timeline: TimelineView,
    view: View,
    span: Span,
    recording: bool,
    /// Stop adding records, so the view holds still for inspection.
    frozen: bool,
    cpu_focus: Vec<String>,
    gpu_focus: Vec<String>,
    colors: ScopeColors,
    memory: MemoryView,
}

impl Default for ProfilerPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerPanel {
    pub fn new() -> Self {
        profiler::set_sessions_only(true);
        profiler::set_enabled(true);
        Self {
            live: ProfileHistory::new(DEFAULT_RETENTION_NS),
            captures: Captures::default(),
            selected: None,
            show_runs: true,
            sessions_only: true,
            timeline: TimelineView::default(),
            view: View::Timeline,
            span: Span::Visible,
            recording: true,
            frozen: false,
            cpu_focus: Vec::new(),
            gpu_focus: Vec::new(),
            colors: ScopeColors::default(),
            memory: MemoryView::default(),
        }
    }

    /// A panel showing `history` instead of live data, with recording off: for tests and saved
    /// captures.
    pub fn with_history(history: ProfileHistory) -> Self {
        let mut panel = Self::new();
        panel.set_recording(false);
        panel.set_sessions_only(false);
        panel.live = history;
        panel
    }

    /// Shows this memory instead of the program's own, as if each of `kept` had been taken with the
    /// button: for tests.
    pub fn set_memory(
        &mut self,
        samples: Vec<MemorySample>,
        kept: Vec<MemorySnapshot>,
        now: MemorySnapshot,
    ) {
        self.memory = MemoryView::fixed(samples, kept, now);
    }

    /// The history shown: the selected capture's, or the live one.
    pub fn history(&self) -> &ProfileHistory {
        self.shown()
    }

    fn shown(&self) -> &ProfileHistory {
        shown(&self.live, &self.captures, self.selected)
    }

    pub fn captures(&self) -> &Captures {
        &self.captures
    }

    /// Records only while a profiler session (a run) is open, instead of all the time.
    pub fn set_sessions_only(&mut self, on: bool) {
        self.sessions_only = on;
        profiler::set_sessions_only(on);
    }

    /// Shows the capture of a session, all of it or as it grows. Nothing changes if it is no longer kept.
    pub fn show_session(&mut self, id: u64) {
        let Some(capture) = self.captures.get(id) else { return };
        let is_open = capture.end_ns.is_none();
        self.selected = Some(id);
        self.fit_selected();
        self.timeline.follow = is_open;
    }

    /// Fits the timeline to the selected capture.
    fn fit_selected(&mut self) {
        let Some(c) = self.selected.and_then(|id| self.captures.get(id)) else {
            return;
        };
        let start = c.start_ns as f64;
        let end = c
            .end_ns
            .map(|e| e as f64)
            .or(c.history.latest_ns())
            .unwrap_or(start);
        let pad = ((end - start) * 0.02).max(1_000.0);
        self.timeline.range = (start - pad, end + pad);
        self.timeline.follow = false;
    }

    pub fn set_recording(&mut self, on: bool) {
        self.recording = on;
        profiler::set_enabled(on);
    }

    /// Takes what the profiler recorded since the last call. Call once per frame.
    pub fn collect(&mut self) {
        if !self.recording {
            return;
        }
        // What the history holds is the profiler's, not the page's.
        let _scope = scope::Scope::enter_untimed("ProfilerPanel::collect");
        let batch = profiler::collect();
        if self.frozen {
            return;
        }
        self.memory.sample();
        let events = self.captures.append(&batch);
        self.live.append(batch);
        for (edge, id) in events {
            match edge {
                SessionEdge::Begin if self.show_runs => {
                    self.selected = Some(id);
                    self.timeline.follow = true;
                }
                SessionEdge::End if self.selected == Some(id) => self.fit_selected(),
                _ => {}
            }
        }
        // A capture dropped as the oldest leaves the view on the live history.
        if self
            .selected
            .is_some_and(|id| self.captures.get(id).is_none())
        {
            self.selected = None;
        }
    }

    fn span_range(&self) -> (f64, f64) {
        match self.span {
            Span::Visible => self.timeline.range,
            Span::All => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        if self.recording && !self.frozen {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        self.toolbar(ui);
        self.status(ui);
        ui.separator();
        match self.view {
            View::Timeline => timeline::timeline_ui(
                ui,
                shown(&self.live, &self.captures, self.selected),
                &mut self.timeline,
                &self.colors,
            ),
            View::Flamegraph => self.flame_ui(ui),
            View::Utilisation => self.utilisation_ui(ui),
            View::Table => self.table_ui(ui),
            View::Memory => self.memory.ui(ui, self.recording && !self.frozen),
            View::Workers => workers::workers_ui(ui, &job_pool::status()),
        }
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            let palette = Palette::of_ui(ui);
            let record = if !self.recording {
                RichText::new("○ Record")
            } else if self.sessions_only && !profiler::is_enabled() {
                RichText::new("● Armed (runs)").color(palette.warn)
            } else {
                RichText::new("● Recording").color(palette.fail)
            };
            if ui
                .selectable_label(self.recording, record)
                .on_hover_text(
                    "Turn the profiler on or off for the whole process (when 'Only during runs' \
                     is active, stays armed until a run begins)",
                )
                .clicked()
            {
                self.set_recording(!self.recording);
            }
            ui.toggle_value(&mut self.frozen, "Freeze")
                .on_hover_text("Stop adding records so the view holds still");
            if ui
                .button("Clear")
                .on_hover_text("Forget the live history, every run's capture and every memory snapshot")
                .clicked()
            {
                self.live.clear();
                self.captures.clear();
                self.memory.clear();
                self.selected = None;
                self.cpu_focus.clear();
                self.gpu_focus.clear();
            }
            ui.separator();
            self.source_ui(ui);
            ui.separator();
            for view in [
                View::Timeline,
                View::Flamegraph,
                View::Utilisation,
                View::Table,
                View::Memory,
                View::Workers,
            ] {
                let title = match view {
                    View::Timeline => "Timeline",
                    View::Flamegraph => "Flamegraph",
                    View::Utilisation => "Utilisation",
                    View::Table => "Table",
                    View::Memory => "Memory",
                    View::Workers => "Workers",
                };
                if tab(ui, self.view == view, title).clicked() {
                    self.view = view;
                }
            }
            ui.separator();
            match self.view {
                View::Memory => self.memory.toolbar(ui),
                View::Workers => {}
                View::Timeline => {
                    ui.label("Window");
                    for (label, ns) in WINDOWS {
                        let selected = (self.timeline.width_ns() - ns).abs() < 1.0;
                        if ui.selectable_label(selected, label).clicked() {
                            let end = self.timeline.range.1;
                            self.timeline.range = (end - ns, end);
                        }
                    }
                    ui.toggle_value(&mut self.timeline.follow, "Follow live")
                        .on_hover_text(
                            "Keep the newest records at the right edge. Scroll to zoom, drag to \
                             pan, double-click to fit everything.",
                        );
                }
                View::Flamegraph | View::Utilisation | View::Table => {
                    ui.label("Summarise");
                    ui.selectable_value(&mut self.span, Span::Visible, "Timeline window");
                    ui.selectable_value(&mut self.span, Span::All, "Whole history");
                    if self.view == View::Table && ui.button("Copy as text").clicked() {
                        let text = self.shown().window(self.span_range()).summary().to_string();
                        ui.ctx().copy_text(text);
                    }
                }
            }
        });
    }

    fn status(&self, ui: &mut Ui) {
        let palette = Palette::of_ui(ui);
        ui.horizontal_wrapped(|ui| {
            if self.sessions_only && self.recording {
                ui.colored_label(
                    palette.text_muted,
                    if profiler::is_enabled() {
                        "Recording this run."
                    } else {
                        "Waiting for a run: recording only during runs."
                    },
                );
            }
            if self.shown().clocks.is_empty() {
                ui.colored_label(palette.text_muted, "No GPU stream has submitted work yet.");
            }
            let mut devices: Vec<_> = self.shown().clocks.values().collect();
            devices.sort_by_key(|c| c.device);
            for c in devices {
                let text = match (c.timestamps_supported, c.estimate) {
                    (false, _) => format!(
                        "GPU {}: no TIMESTAMP_QUERY, only CPU scopes and submissions",
                        c.device
                    ),
                    (true, None) => format!("GPU {}: waiting for timestamps", c.device),
                    (true, Some(e)) => format!(
                        "GPU {}: timestamps on, clock offset known to +{} ({} samples, {} resets)",
                        c.device,
                        time_label(e.uncertainty_ns()),
                        c.samples,
                        c.resets
                    ),
                };
                ui.colored_label(palette.text_muted, text);
            }
            let d = self.shown().dropped;
            let lost = d.cpu_scopes + d.gpu_passes + d.submissions + d.failed_readbacks;
            if lost > 0 {
                ui.colored_label(palette.warn, format!("{lost} records dropped"))
                    .on_hover_text(format!(
                        "{} CPU scopes, {} GPU passes, {} submissions, {} failed readbacks",
                        d.cpu_scopes, d.gpu_passes, d.submissions, d.failed_readbacks
                    ));
            }
        });
    }

    /// Picks the live history or a run's capture, and how runs are recorded.
    fn source_ui(&mut self, ui: &mut Ui) {
        let label = |c: &Capture| {
            let running = if c.end_ns.is_none() { " (running)" } else { "" };
            match c.duration_ns() {
                Some(d) => format!("{} · {}{running}", c.name, time_label(d)),
                None => format!("{}{running}", c.name),
            }
        };
        let current = match self.selected.and_then(|id| self.captures.get(id)) {
            Some(c) => label(c),
            None => "Live".to_owned(),
        };
        let mut pick = None;
        egui::ComboBox::from_id_salt("profiler:source")
            .selected_text(current)
            .width(220.0)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(self.selected.is_none(), "Live")
                    .clicked()
                {
                    pick = Some(None);
                }
                for c in self.captures.iter().rev() {
                    if ui
                        .selectable_label(self.selected == Some(c.id), label(c))
                        .clicked()
                    {
                        pick = Some(Some(c.id));
                    }
                }
            })
            .response
            .on_hover_text("The live history, or one run's capture (newest first)");
        if let Some(pick) = pick {
            self.selected = pick;
            if pick.is_some() {
                self.fit_selected();
            } else {
                self.timeline.follow = true;
            }
        }
        ui.toggle_value(&mut self.show_runs, "Show each run")
            .on_hover_text("Switch to each run's capture as it starts, and fit it when it ends");
        let mut only = self.sessions_only;
        if ui
            .toggle_value(&mut only, "Only during runs")
            .on_hover_text(
                "Record only while a page marks a run (the Tests page does), not the renderer \
                 between runs",
            )
            .changed()
        {
            self.set_sessions_only(only);
        }
    }

    fn flame_ui(&mut self, ui: &mut Ui) {
        let batch = self.shown().window(self.span_range());
        let names = &self.shown().lane_names;
        let cpu = cpu_tree(&batch, |lane| {
            names
                .get(&lane)
                .map_or_else(|| format!("thread {lane}"), |n| n.to_string())
        });
        let gpu = gpu_tree(&batch);
        egui::ScrollArea::vertical()
            .id_salt("profiler:flame_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.strong("GPU passes");
                flame::flame_ui(ui, &gpu, &mut self.gpu_focus, &self.colors);
                ui.add_space(12.0);
                ui.strong("CPU scopes");
                flame::flame_ui(ui, &cpu, &mut self.cpu_focus, &self.colors);
            });
    }

    fn utilisation_ui(&mut self, ui: &mut Ui) {
        let utilisation = self.shown().utilisation(self.span_range(), true);
        let anchor = self.shown().latest_ns().unwrap_or(0.0);
        let jump = egui::ScrollArea::both()
            .id_salt("profiler:utilisation_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| stalls::stalls_ui(ui, &utilisation, anchor))
            .inner;
        if let Some(range) = jump {
            self.timeline.range = range;
            self.timeline.follow = false;
            self.view = View::Timeline;
        }
    }

    fn table_ui(&mut self, ui: &mut Ui) {
        let summary = self.shown().window(self.span_range()).summary();
        egui::ScrollArea::both()
            .id_salt("profiler:table_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| summary_ui(ui, &summary, &self.colors));
    }
}

impl Drop for ProfilerPanel {
    fn drop(&mut self) {
        self.memory.stop_capturing();
        if self.sessions_only {
            profiler::set_sessions_only(false);
        }
        if self.recording {
            profiler::set_enabled(false);
        }
    }
}

/// The selected capture's history, or `live`.
fn shown<'a>(
    live: &'a ProfileHistory,
    captures: &'a Captures,
    selected: Option<u64>,
) -> &'a ProfileHistory {
    selected
        .and_then(|id| captures.get(id))
        .map_or(live, |c| &c.history)
}

fn stats_grid(
    ui: &mut Ui,
    id: &str,
    rows: &[ScopeStats],
    with_stream: bool,
    share_of: Option<f64>,
    colors: &ScopeColors,
) {
    if rows.is_empty() {
        ui.weak("Nothing recorded.");
        return;
    }
    egui::Grid::new(id).striped(true).num_columns(9).show(ui, |ui| {
        if with_stream {
            ui.strong("Stream");
        }
        for h in ["Scope", "Count", "Total", "Mean", "p50", "p95", "Max"] {
            ui.strong(h);
        }
        if share_of.is_some() {
            ui.strong("Share");
        }
        ui.end_row();
        for r in rows {
            if with_stream {
                ui.label(&r.stream);
            }
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot.center(), 4.0, colors.get(&r.name, ui.visuals().dark_mode));
                ui.label(&r.name);
            });
            ui.label(r.count.to_string());
            for v in [r.total_ns, r.mean_ns, r.p50_ns, r.p95_ns, r.max_ns] {
                ui.label(time_label(v));
            }
            if let Some(total) = share_of.filter(|t| *t > 0.0) {
                ui.label(format!("{:.1}%", 100.0 * r.total_ns / total));
            }
            ui.end_row();
        }
    });
}

/// The [`ProfileSummary`] tables as egui grids.
pub fn summary_ui(ui: &mut Ui, summary: &ProfileSummary, colors: &ScopeColors) {
    let gpu_total: f64 = summary.gpu.iter().map(|r| r.total_ns).sum();
    ui.strong("GPU passes");
    stats_grid(ui, "profiler:gpu_table", &summary.gpu, true, Some(gpu_total), colors);
    ui.add_space(10.0);
    ui.strong("CPU scopes (nested scopes include their children)");
    stats_grid(ui, "profiler:cpu_table", &summary.cpu, false, None, colors);
    ui.add_space(10.0);
    let s = &summary.submissions;
    ui.strong(format!("Submissions ({} with timed passes)", s.count));
    let rows: Vec<ScopeStats> = [&s.submit_call, &s.queue_wait, &s.gpu_span, &s.completion_latency]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
    stats_grid(ui, "profiler:submission_table", &rows, false, None, colors);
    for d in &summary.utilisation.devices {
        ui.label(format!(
            "GPU {} busy {:.1}% of {}: see Utilisation for why it sat idle",
            d.device,
            100.0 * d.busy_fraction(),
            time_label(d.measured_ns())
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_labels_pick_a_unit() {
        assert_eq!(time_label(512.0), "512 ns");
        assert_eq!(time_label(79_700.0), "79.7 µs");
        assert_eq!(time_label(-4_520_000.0), "-4.52 ms");
        assert_eq!(time_label(2.5e9), "2.500 s");
    }

    #[test]
    fn scope_colours_are_distinct_then_stable() {
        let colors = ScopeColors::default();
        let first: Vec<_> = (0..8).map(|i| colors.get(&format!("s{i}"), true)).collect();
        for (i, a) in first.iter().enumerate() {
            assert!(first[i + 1..].iter().all(|b| a != b));
        }
        assert_eq!(colors.get("s3", true), first[3]);
        assert_ne!(colors.get("s8", true), first[0]);
    }

    #[test]
    fn a_session_can_be_shown_by_its_id() {
        let edge = |id: u64, edge, at_ns| profiler::SessionEvent { id, name: format!("run {id}").into(), edge, at_ns };
        let (begin, end) = (profiler::SessionEdge::Begin, profiler::SessionEdge::End);
        let mut panel = ProfilerPanel::new();
        let sessions = vec![edge(1, begin, 0), edge(1, end, 50_000), edge(2, begin, 60_000)];
        panel.captures.append(&profiler::ProfileBatch { sessions, ..Default::default() });
        panel.show_session(1);
        assert!(panel.selected == Some(1) && !panel.timeline.follow);
        // One that still runs is followed, and nothing is known of the last
        panel.show_session(2);
        panel.show_session(3);
        assert!(panel.selected == Some(2) && panel.timeline.follow);
    }
}
