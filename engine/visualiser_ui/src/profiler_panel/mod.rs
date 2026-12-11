//! A live view of `gpu_common::profiler`: CPU threads and GPU streams on one timeline, a
//! flamegraph of where the time went, and the same statistics as the text table.
//!
//! [`ProfilerPanel`] turns profiling on while it exists. Call [`ProfilerPanel::collect`] once per
//! frame, even while its window is hidden, so the profiler's buffers never fill, and
//! [`ProfilerPanel::ui`] to draw it.

mod flame;
mod history;
mod timeline;

use std::{cell::RefCell, collections::HashMap, time::Duration};

use egui::{Color32, RichText, Ui};
use gpu_common::profiler::{self, ProfileSummary, ScopeStats};

pub use flame::{FlameNode, cpu_tree, gpu_tree};
pub use history::{DEFAULT_RETENTION_NS, ProfileHistory};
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
    Table,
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
pub struct ProfilerPanel {
    history: ProfileHistory,
    timeline: TimelineView,
    view: View,
    span: Span,
    recording: bool,
    /// Stop adding records, so the view holds still for inspection.
    frozen: bool,
    cpu_focus: Vec<String>,
    gpu_focus: Vec<String>,
    colors: ScopeColors,
}

impl Default for ProfilerPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerPanel {
    pub fn new() -> Self {
        profiler::set_enabled(true);
        Self {
            history: ProfileHistory::new(DEFAULT_RETENTION_NS),
            timeline: TimelineView::default(),
            view: View::Timeline,
            span: Span::Visible,
            recording: true,
            frozen: false,
            cpu_focus: Vec::new(),
            gpu_focus: Vec::new(),
            colors: ScopeColors::default(),
        }
    }

    /// A panel showing `history` instead of live data, with recording off: for tests and saved
    /// captures.
    pub fn with_history(history: ProfileHistory) -> Self {
        let mut panel = Self::new();
        panel.set_recording(false);
        panel.history = history;
        panel
    }

    pub fn history(&self) -> &ProfileHistory {
        &self.history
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
        let batch = profiler::collect();
        if !self.frozen {
            self.history.append(batch);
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
            View::Timeline => timeline::timeline_ui(ui, &self.history, &mut self.timeline, &self.colors),
            View::Flamegraph => self.flame_ui(ui),
            View::Table => self.table_ui(ui),
        }
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            let palette = Palette::of_ui(ui);
            let record = if self.recording {
                RichText::new("● Recording").color(palette.fail)
            } else {
                RichText::new("○ Record")
            };
            if ui
                .selectable_label(self.recording, record)
                .on_hover_text("Turn the profiler on or off for the whole process")
                .clicked()
            {
                self.set_recording(!self.recording);
            }
            ui.toggle_value(&mut self.frozen, "Freeze")
                .on_hover_text("Stop adding records so the view holds still");
            if ui.button("Clear").clicked() {
                self.history.clear();
                self.cpu_focus.clear();
                self.gpu_focus.clear();
            }
            ui.separator();
            for view in [View::Timeline, View::Flamegraph, View::Table] {
                let title = match view {
                    View::Timeline => "Timeline",
                    View::Flamegraph => "Flamegraph",
                    View::Table => "Table",
                };
                if tab(ui, self.view == view, title).clicked() {
                    self.view = view;
                }
            }
            ui.separator();
            match self.view {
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
                View::Flamegraph | View::Table => {
                    ui.label("Summarise");
                    ui.selectable_value(&mut self.span, Span::Visible, "Timeline window");
                    ui.selectable_value(&mut self.span, Span::All, "Whole history");
                    if self.view == View::Table && ui.button("Copy as text").clicked() {
                        let text = self.history.window(self.span_range()).summary().to_string();
                        ui.ctx().copy_text(text);
                    }
                }
            }
        });
    }

    fn status(&self, ui: &mut Ui) {
        let palette = Palette::of_ui(ui);
        ui.horizontal_wrapped(|ui| {
            if self.history.clocks.is_empty() {
                ui.colored_label(palette.text_muted, "No GPU stream has submitted work yet.");
            }
            let mut devices: Vec<_> = self.history.clocks.values().collect();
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
            let d = self.history.dropped;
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

    fn flame_ui(&mut self, ui: &mut Ui) {
        let batch = self.history.window(self.span_range());
        let names = &self.history.lane_names;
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

    fn table_ui(&mut self, ui: &mut Ui) {
        let summary = self.history.window(self.span_range()).summary();
        egui::ScrollArea::both()
            .id_salt("profiler:table_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| summary_ui(ui, &summary, &self.colors));
    }
}

impl Drop for ProfilerPanel {
    fn drop(&mut self) {
        if self.recording {
            profiler::set_enabled(false);
        }
    }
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
    if let Some(busy) = s.gpu_busy_fraction {
        ui.label(format!(
            "GPU busy {:.1}% of the time from first submit to last completion",
            100.0 * busy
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
}
