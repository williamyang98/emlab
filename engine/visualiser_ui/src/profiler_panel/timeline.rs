//! CPU threads and GPU streams on one time axis.

use std::collections::HashMap;

use egui::{Align2, Color32, FontId, Rect, Sense, Stroke, Ui, pos2, vec2};
use gpu_common::profiler::{DeviceUtilisation, GpuIdleGap, IdleCause, WaitRecord};

use super::{ScopeColors, history::ProfileHistory, text_on, time_label};
use crate::ui::{Palette, with_alpha};

const ROW_H: f32 = 16.0;
const LANE_GAP: f32 = 8.0;
const GUTTER_W: f32 = 150.0;
const RULER_H: f32 = 20.0;
/// Narrowest visible range, in nanoseconds.
const MIN_RANGE_NS: f64 = 1_000.0;
/// Width of one column of the utilisation strip, in points.
const STRIP_COLUMN_W: f32 = 2.0;

/// Which part of the timeline is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelineView {
    /// Visible range on the CPU clock, in nanoseconds.
    pub range: (f64, f64),
    /// Keep the newest records at the right edge.
    pub follow: bool,
}

impl Default for TimelineView {
    fn default() -> Self {
        Self {
            range: (0.0, 50.0e6),
            follow: true,
        }
    }
}

impl TimelineView {
    pub fn width_ns(&self) -> f64 {
        self.range.1 - self.range.0
    }

    /// Zooms by `factor` (< 1 zooms in) keeping time `at` under the same point.
    pub fn zoom(&mut self, factor: f64, at: f64) {
        let (t0, t1) = self.range;
        let width = ((t1 - t0) * factor).max(MIN_RANGE_NS);
        let frac = ((at - t0) / (t1 - t0)).clamp(0.0, 1.0);
        let start = at - frac * width;
        self.range = (start, start + width);
    }

    pub fn pan(&mut self, dt: f64) {
        self.range = (self.range.0 + dt, self.range.1 + dt);
    }
}

/// Tick spacing of 1, 2 or 5 × 10ⁿ ns giving roughly `target` ticks over `width_ns`.
pub fn tick_step(width_ns: f64, target: f64) -> f64 {
    let raw = (width_ns / target.max(1.0)).max(1.0);
    let pow = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * pow)
        .find(|step| *step >= raw)
        .unwrap_or(10.0 * pow)
}

enum Lane {
    /// A thread's scopes, one row per depth, then a row of its waits for the GPU if it has any.
    Cpu {
        lane: u32,
        name: String,
        rows: usize,
        waits: bool,
    },
    /// A device's utilisation strip.
    Device { device: u32 },
    Gpu {
        device: u32,
        stream: std::sync::Arc<str>,
    },
}

impl Lane {
    fn rows(&self) -> usize {
        match self {
            Lane::Cpu { rows, waits, .. } => *rows + usize::from(*waits),
            Lane::Device { .. } => 1,
            // Submissions, then passes.
            Lane::Gpu { .. } => 2,
        }
    }
}

/// What the pointer is over, for the tooltip.
struct Hovered {
    title: String,
    lines: Vec<String>,
    /// A wait to outline: the one an idle gap is blamed on.
    highlight: Option<WaitRecord>,
}

impl Hovered {
    fn new(title: impl Into<String>, lines: Vec<String>) -> Self {
        Self {
            title: title.into(),
            lines,
            highlight: None,
        }
    }
}

/// The colour an idle cause is drawn in.
pub fn cause_color(cause: IdleCause, palette: &Palette) -> Color32 {
    match cause {
        IdleCause::SyncStall => palette.fail,
        IdleCause::Queued => palette.warn,
        IdleCause::Starved => with_alpha(palette.text_muted, 110),
    }
}

/// The colour busy GPU time is drawn in.
pub fn busy_color(palette: &Palette) -> Color32 {
    with_alpha(palette.pass, 190)
}

/// Tooltip lines for an idle gap.
pub fn gap_lines(gap: &GpuIdleGap) -> Vec<String> {
    let mut lines = vec![
        gap.cause.label().to_owned(),
        format!(
            "after submission {}, until submission {}",
            gap.before, gap.after
        ),
    ];
    match (&gap.wait, gap.cause) {
        (Some(w), _) => {
            let mut line = format!(
                "{} {} in {} for {}",
                w.lane_name,
                if w.wait.blocking {
                    "blocked"
                } else {
                    "awaited"
                },
                w.wait.what,
                time_label((w.wait.end_ns - w.wait.start_ns) as f64),
            );
            if let Some(s) = w.wait.submission {
                line += &format!(" on submission {s}");
            }
            lines.push(line);
            if !w.scopes.is_empty() {
                lines.push(format!("in {}", w.scopes.join(" › ")));
            }
            lines.push("Queue the next work before waiting to keep the GPU busy.".to_owned());
        }
        (None, IdleCause::Queued) => lines.push(
            "The next work was already submitted: the GPU was busy with untimed work \
             (another queue user, uploads) or starting it."
                .to_owned(),
        ),
        (None, _) => lines.push(
            "Nothing was queued and no thread was waiting: the CPU was busy elsewhere or \
             pacing itself."
                .to_owned(),
        ),
    }
    lines
}

/// Busy and idle time per cause in each column of the strip, as fractions of the column.
struct StripColumns {
    t0: f64,
    col_ns: f64,
    /// Per column: busy, then each [`IdleCause::ALL`].
    time: Vec<[f64; 4]>,
}

impl StripColumns {
    fn new(device: &DeviceUtilisation, t0: f64, col_ns: f64, columns: usize) -> Self {
        let mut strip = Self {
            t0,
            col_ns,
            time: vec![[0.0; 4]; columns],
        };
        for &(a, b) in &device.busy {
            strip.add(a, b, 0);
        }
        for gap in &device.gaps {
            let kind = 1 + IdleCause::ALL
                .iter()
                .position(|c| *c == gap.cause)
                .unwrap_or(0);
            strip.add(gap.start_ns, gap.end_ns, kind);
        }
        strip
    }

    fn add(&mut self, a: f64, b: f64, kind: usize) {
        let n = self.time.len();
        if n == 0 || b <= a {
            return;
        }
        let first = ((a - self.t0) / self.col_ns).floor().max(0.0) as usize;
        let last = (((b - self.t0) / self.col_ns).ceil() as usize).min(n);
        for c in first..last {
            let c0 = self.t0 + c as f64 * self.col_ns;
            let overlap = (b.min(c0 + self.col_ns) - a.max(c0)).max(0.0);
            self.time[c][kind] += overlap;
        }
    }
}

/// Draws rectangles for one row, merging ones narrower than a pixel into one-pixel slivers.
struct RowPainter<'a> {
    painter: &'a egui::Painter,
    y: f32,
    last_px: f32,
    dark: bool,
}

impl RowPainter<'_> {
    fn bar(&mut self, x0: f32, x1: f32, color: Color32, label: &str) -> Rect {
        let rect = Rect::from_x_y_ranges(x0..=x1.max(x0 + 1.0), self.y + 1.0..=self.y + ROW_H - 1.0);
        if x1 - x0 < 1.0 {
            let px = x0.floor();
            if px == self.last_px {
                return rect;
            }
            self.last_px = px;
        }
        self.painter.rect_filled(rect, 2.0, color);
        if rect.width() > 28.0 {
            self.painter.with_clip_rect(rect.shrink2(vec2(3.0, 0.0))).text(
                pos2(rect.left() + 3.0, rect.center().y),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(11.0),
                text_on(color, self.dark),
            );
        }
        rect
    }
}

/// Draws the timeline and handles zoom (wheel or pinch), pan (drag) and fit (double click).
pub fn timeline_ui(
    ui: &mut Ui,
    history: &ProfileHistory,
    view: &mut TimelineView,
    colors: &ScopeColors,
) {
    let palette = Palette::of_ui(ui);
    let dark = ui.visuals().dark_mode;
    if view.follow
        && let Some(latest) = history.latest_ns()
    {
        let width = view.width_ns();
        view.range = (latest - width, latest);
    }
    let (t0, t1) = view.range;
    let utilisation = history.utilisation(view.range, false);

    // Lanes: one per CPU thread with scopes or waits, then per device its utilisation strip and
    // one lane per GPU stream.
    let mut lanes = Vec::new();
    for (&lane, name) in &history.lane_names {
        let rows = history
            .cpu
            .iter()
            .filter(|s| s.lane == lane)
            .map(|s| s.depth as usize + 1)
            .max()
            .unwrap_or(0);
        let waits = history.waits.iter().any(|w| w.lane == lane);
        if rows > 0 || waits {
            lanes.push(Lane::Cpu {
                lane,
                name: name.to_string(),
                rows,
                waits,
            });
        }
    }
    let mut last_device = None;
    for (device, stream) in history.gpu_lanes() {
        if last_device != Some(device) {
            lanes.push(Lane::Device { device });
            last_device = Some(device);
        }
        lanes.push(Lane::Gpu { device, stream });
    }
    // Where each thread's waits row is, to outline the wait behind a hovered idle gap.
    let mut wait_rows: HashMap<u32, f32> = HashMap::new();
    let content_h: f32 = RULER_H
        + lanes
            .iter()
            .map(|l| l.rows() as f32 * ROW_H + LANE_GAP)
            .sum::<f32>();

    egui::ScrollArea::vertical()
        .id_salt("profiler:timeline_scroll")
        .scroll_source(egui::scroll_area::ScrollSource::SCROLL_BAR)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let size = vec2(ui.available_width(), content_h.max(ui.available_height()));
            let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
            crate::ui::describe_view(ui, &response, "Timeline", || {
                let names = lanes.iter().map(|lane| match lane {
                    Lane::Cpu { name, .. } => name.clone(),
                    Lane::Device { device } => format!("GPU {device}"),
                    Lane::Gpu { stream, .. } => stream.to_string(),
                });
                format!("{} are in view. From above: {}", time_label(t1 - t0), names.collect::<Vec<_>>().join(", "))
            });
            let plot = Rect::from_min_max(pos2(rect.left() + GUTTER_W, rect.top()), rect.max);
            let ns_per_px = (t1 - t0) / plot.width().max(1.0) as f64;
            let x_of = |t: f64| plot.left() + ((t - t0) / ns_per_px) as f32;
            let t_of = |x: f32| t0 + (x - plot.left()) as f64 * ns_per_px;

            // Zoom, pan, fit.
            if response.hovered() {
                let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                let factor = (-(scroll as f64) * 0.002).exp() / zoom as f64;
                if (factor - 1.0).abs() > 1e-6
                    && let Some(pos) = response.hover_pos()
                {
                    view.zoom(factor, t_of(pos.x.max(plot.left())));
                    // Zooming in on the past stops following; zooming at the live edge keeps it.
                    if response.hover_pos().is_some_and(|p| p.x < plot.right() - 40.0) {
                        view.follow = false;
                    }
                }
            }
            if response.dragged() {
                let dx = response.drag_delta().x as f64;
                if dx != 0.0 {
                    view.pan(-dx * ns_per_px);
                    view.follow = false;
                }
            }
            if response.double_clicked()
                && let (Some(a), Some(b)) = (history.earliest_ns(), history.latest_ns())
            {
                view.range = (a, b.max(a + MIN_RANGE_NS));
                view.follow = false;
            }

            let painter = ui.painter_at(rect);
            painter.rect_filled(plot, 0.0, palette.well);

            // Ruler: times relative to the newest record.
            let anchor = history.latest_ns().unwrap_or(t1);
            let step = tick_step(t1 - t0, (plot.width() / 110.0) as f64);
            let mut tick = ((t0 - anchor) / step).ceil() * step + anchor;
            while tick <= t1 {
                let x = x_of(tick);
                painter.line_segment(
                    [pos2(x, plot.top() + RULER_H - 4.0), pos2(x, plot.bottom())],
                    Stroke::new(1.0, palette.plot_grid),
                );
                painter.text(
                    pos2(x + 2.0, plot.top() + 2.0),
                    Align2::LEFT_TOP,
                    time_label(tick - anchor),
                    FontId::proportional(10.0),
                    palette.text_muted,
                );
                tick += step;
            }

            let pointer = response.hover_pos();
            let mut hovered: Option<Hovered> = None;
            let mut y = plot.top() + RULER_H;
            for lane in &lanes {
                let lane_h = lane.rows() as f32 * ROW_H;
                let lane_rect =
                    Rect::from_min_size(pos2(rect.left(), y), vec2(rect.width(), lane_h));
                painter.line_segment(
                    [
                        pos2(rect.left(), y - LANE_GAP / 2.0),
                        pos2(rect.right(), y - LANE_GAP / 2.0),
                    ],
                    Stroke::new(1.0, palette.border),
                );
                let device_use =
                    |device: u32| utilisation.devices.iter().find(|d| d.device == device);
                let (kind, title) = match lane {
                    Lane::Cpu { name, .. } => ("CPU", name.clone()),
                    Lane::Device { device } => (
                        "GPU",
                        match device_use(*device) {
                            Some(d) => {
                                format!("dev {device} · {:.0}% busy", 100.0 * d.busy_fraction())
                            }
                            None => format!("dev {device} · utilisation"),
                        },
                    ),
                    Lane::Gpu { device, stream } => ("GPU", format!("{stream} · dev {device}")),
                };
                painter
                    .with_clip_rect(Rect::from_min_size(
                        lane_rect.min,
                        vec2(GUTTER_W - 6.0, lane_h),
                    ))
                    .text(
                        pos2(rect.left() + 4.0, y + ROW_H / 2.0),
                        Align2::LEFT_CENTER,
                        format!("{kind}  {title}"),
                        FontId::proportional(12.0),
                        palette.text,
                    );
                let painter = painter.with_clip_rect(Rect::from_x_y_ranges(
                    plot.x_range(),
                    lane_rect.y_range(),
                ));

                match lane {
                    Lane::Device { device } => {
                        let Some(d) = device_use(*device) else {
                            y += lane_h + LANE_GAP;
                            continue;
                        };
                        let columns = (plot.width() / STRIP_COLUMN_W).ceil().max(1.0) as usize;
                        let col_ns = ns_per_px * STRIP_COLUMN_W as f64;
                        let strip = StripColumns::new(d, t0, col_ns, columns);
                        let colors_by_kind = [
                            busy_color(palette),
                            cause_color(IdleCause::SyncStall, palette),
                            cause_color(IdleCause::Queued, palette),
                            cause_color(IdleCause::Starved, palette),
                        ];
                        let (top, bottom) = (y + 1.0, y + ROW_H - 1.0);
                        for (c, time) in strip.time.iter().enumerate() {
                            let x0 = plot.left() + c as f32 * STRIP_COLUMN_W;
                            // Stack from the bottom: busy, then each cause of idling.
                            let mut y_cursor = bottom;
                            for (kind, t) in time.iter().enumerate() {
                                if *t <= 0.0 {
                                    continue;
                                }
                                let h = (bottom - top) * (*t / col_ns).min(1.0) as f32;
                                painter.rect_filled(
                                    Rect::from_x_y_ranges(
                                        x0..=x0 + STRIP_COLUMN_W,
                                        (y_cursor - h).max(top)..=y_cursor,
                                    ),
                                    0.0,
                                    colors_by_kind[kind],
                                );
                                y_cursor -= h;
                            }
                        }
                        let strip_rect = Rect::from_x_y_ranges(plot.x_range(), y..=y + ROW_H);
                        if let Some(p) = pointer.filter(|p| strip_rect.contains(*p)) {
                            let t = t_of(p.x);
                            // A gap under the pointer, or failing that the nearest within a
                            // column, gets its own tooltip; otherwise the column's mix.
                            let gap = d
                                .gaps
                                .iter()
                                .filter(|g| g.start_ns - col_ns <= t && t <= g.end_ns + col_ns)
                                .min_by(|a, b| {
                                    let dist = |g: &GpuIdleGap| {
                                        (g.start_ns - t).max(t - g.end_ns).max(0.0)
                                    };
                                    dist(a).total_cmp(&dist(b))
                                });
                            if let Some(gap) = gap {
                                let mut h = Hovered::new(
                                    format!("GPU idle {}", time_label(gap.duration_ns())),
                                    gap_lines(gap),
                                );
                                h.highlight = gap.wait.as_ref().map(|w| w.wait);
                                hovered = Some(h);
                            } else if let Some(time) = strip
                                .time
                                .get(((p.x - plot.left()) / STRIP_COLUMN_W) as usize)
                            {
                                let total: f64 = time.iter().sum();
                                if total > 0.0 {
                                    let mut lines =
                                        vec![format!("busy {:.0}%", 100.0 * time[0] / total)];
                                    for (cause, t) in IdleCause::ALL.iter().zip(&time[1..]) {
                                        if *t > 0.0 {
                                            lines.push(format!(
                                                "idle, {}: {:.0}%",
                                                cause.label(),
                                                100.0 * t / total
                                            ));
                                        }
                                    }
                                    hovered = Some(Hovered::new(
                                        format!("GPU {} over {}", d.device, time_label(col_ns)),
                                        lines,
                                    ));
                                }
                            }
                        }
                    }
                    Lane::Cpu {
                        lane, rows, waits, ..
                    } => {
                        if *waits {
                            let wait_y = y + *rows as f32 * ROW_H;
                            wait_rows.insert(*lane, wait_y);
                            let mut row = RowPainter {
                                painter: &painter,
                                y: wait_y,
                                last_px: f32::NAN,
                                dark,
                            };
                            for w in history.waits.iter().filter(|w| w.lane == *lane) {
                                let (a, b) = (w.start_ns as f64, w.end_ns as f64);
                                if b < t0 || a > t1 {
                                    continue;
                                }
                                let color = if w.blocking {
                                    palette.fail
                                } else {
                                    with_alpha(palette.fail, 100)
                                };
                                let rect = row.bar(x_of(a), x_of(b), color, w.what);
                                if pointer.is_some_and(|p| rect.contains(p)) {
                                    let mut lines = vec![
                                        format!("{} waiting for the GPU", time_label(b - a)),
                                        if w.blocking {
                                            "the thread was blocked".to_owned()
                                        } else {
                                            "awaited: the executor could run other tasks".to_owned()
                                        },
                                    ];
                                    if let Some(s) = w.submission {
                                        lines.push(format!("on submission {s}"));
                                    }
                                    hovered = Some(Hovered::new(w.what, lines));
                                }
                            }
                        }
                        let mut row_painters: Vec<RowPainter<'_>> = (0..*rows)
                            .map(|r| RowPainter {
                                painter: &painter,
                                y: y + r as f32 * ROW_H,
                                last_px: f32::NAN,
                                dark,
                            })
                            .collect();
                        for s in history.cpu.iter().filter(|s| s.lane == *lane) {
                            let (a, b) = (s.start_ns as f64, s.end_ns as f64);
                            if b < t0 || a > t1 {
                                continue;
                            }
                            let rect = row_painters[s.depth as usize].bar(
                                x_of(a),
                                x_of(b),
                                colors.get(s.name, dark),
                                s.name,
                            );
                            if pointer.is_some_and(|p| rect.contains(p)) {
                                hovered = Some(Hovered::new(
                                    s.name,
                                    vec![
                                        format!("{} on the CPU", time_label(b - a)),
                                        format!("started {}", time_label(a - anchor)),
                                    ],
                                ));
                            }
                        }
                    }
                    Lane::Gpu { device, stream } => {
                        let subs_y = y;
                        let passes_y = y + ROW_H;
                        let mut subs_row = RowPainter {
                            painter: &painter,
                            y: subs_y,
                            last_px: f32::NAN,
                            dark,
                        };
                        let wait = with_alpha(palette.text_muted, 70);
                        for s in history
                            .submissions
                            .iter()
                            .filter(|s| s.device == *device && s.stream == *stream)
                        {
                            let (submit, submitted, done) = (
                                s.cpu_submit_ns as f64,
                                s.cpu_submitted_ns as f64,
                                s.cpu_done_ns as f64,
                            );
                            if done < t0 || submit > t1 {
                                continue;
                            }
                            let gpu_span = history.submission_span(s);
                            let gpu_start = gpu_span.map(|g| g.0);
                            let mid = subs_y + ROW_H / 2.0;
                            // Waiting in the queue: a thin line from submit returning to the GPU
                            // starting, then a connector down to the first pass.
                            if let Some(start) = gpu_start {
                                painter.line_segment(
                                    [pos2(x_of(submitted), mid), pos2(x_of(start), mid)],
                                    Stroke::new(2.0, wait),
                                );
                                painter.line_segment(
                                    [pos2(x_of(start), mid), pos2(x_of(start), passes_y + 2.0)],
                                    Stroke::new(1.0, wait),
                                );
                            }
                            let call = subs_row.bar(
                                x_of(submit),
                                x_of(submitted),
                                palette.surface_active,
                                "submit",
                            );
                            // Completion callback.
                            let xd = x_of(done);
                            painter.line_segment(
                                [pos2(xd, subs_y + 3.0), pos2(xd, subs_y + ROW_H - 3.0)],
                                Stroke::new(1.5, palette.pass),
                            );
                            let row = Rect::from_x_y_ranges(
                                x_of(submit)..=xd.max(x_of(submit) + 1.0),
                                subs_y..=subs_y + ROW_H,
                            );
                            if pointer.is_some_and(|p| row.contains(p) || call.contains(p)) {
                                let mut lines =
                                    vec![format!("submit call {}", time_label(submitted - submit))];
                                if let Some((start, end)) = gpu_span {
                                    lines.push(format!(
                                        "queue wait {}",
                                        time_label(start - submitted)
                                    ));
                                    lines.push(format!("GPU span {}", time_label(end - start)));
                                    lines.push(format!(
                                        "completion {} after the GPU finished",
                                        time_label(done - end)
                                    ));
                                }
                                lines.push(format!("{} timed passes", s.timed_passes));
                                hovered = Some(Hovered::new(
                                    format!("Submission {} on {}", s.id, s.stream),
                                    lines,
                                ));
                            }
                        }

                        let mut pass_row = RowPainter {
                            painter: &painter,
                            y: passes_y,
                            last_px: f32::NAN,
                            dark,
                        };
                        for s in history
                            .gpu
                            .iter()
                            .filter(|s| s.device == *device && s.stream == *stream)
                        {
                            let Some((a, b)) = history.gpu_span(s) else {
                                continue;
                            };
                            if b < t0 || a > t1 {
                                continue;
                            }
                            let rect = pass_row.bar(x_of(a), x_of(b), colors.get(&s.label, dark), &s.label);
                            if pointer.is_some_and(|p| rect.contains(p)) {
                                hovered = Some(Hovered::new(
                                    s.label.to_string(),
                                    vec![
                                        format!("{} on the GPU", time_label(b - a)),
                                        format!("submission {}", s.submission),
                                        format!("started {}", time_label(a - anchor)),
                                    ],
                                ));
                            }
                        }
                    }
                }
                y += lane_h + LANE_GAP;
            }

            if lanes.is_empty() {
                painter.text(
                    plot.center(),
                    Align2::CENTER_CENTER,
                    "Nothing recorded yet. Run a simulation while recording.",
                    FontId::proportional(13.0),
                    palette.text_muted,
                );
            }

            if let Some(h) = hovered {
                // Outline the wait an idle gap is blamed on, on its thread's waits row.
                if let Some(w) = h.highlight
                    && let Some(&wait_y) = wait_rows.get(&w.lane)
                {
                    let rect = Rect::from_x_y_ranges(
                        x_of(w.start_ns as f64).max(plot.left())
                            ..=x_of(w.end_ns as f64)
                                .min(plot.right())
                                .max(x_of(w.start_ns as f64) + 2.0),
                        wait_y..=wait_y + ROW_H,
                    );
                    painter.rect_stroke(
                        rect.expand(1.5),
                        2.0,
                        Stroke::new(2.0, palette.accent),
                        egui::StrokeKind::Outside,
                    );
                }
                response.on_hover_ui_at_pointer(|ui| {
                    ui.strong(h.title);
                    for line in h.lines {
                        ui.label(line);
                    }
                });
            } else if let Some(p) = pointer
                && p.x >= plot.left()
            {
                // Cursor time readout.
                painter.line_segment(
                    [pos2(p.x, plot.top()), pos2(p.x, plot.bottom())],
                    Stroke::new(1.0, with_alpha(palette.accent, 120)),
                );
                painter.text(
                    pos2(p.x + 4.0, plot.top() + RULER_H - 2.0),
                    Align2::LEFT_TOP,
                    time_label(t_of(p.x) - anchor),
                    FontId::proportional(10.0),
                    palette.accent,
                );
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_steps_are_1_2_5() {
        assert_eq!(tick_step(1_000_000.0, 10.0), 100_000.0);
        assert_eq!(tick_step(1_500_000.0, 10.0), 200_000.0);
        assert_eq!(tick_step(4_000_000.0, 10.0), 500_000.0);
        assert_eq!(tick_step(9_000_000.0, 10.0), 1_000_000.0);
    }

    #[test]
    fn zoom_keeps_the_anchor_in_place() {
        let mut view = TimelineView {
            range: (0.0, 1000.0e3),
            follow: false,
        };
        view.zoom(0.5, 250.0e3);
        assert_eq!(view.range, (125.0e3, 625.0e3));
        view.zoom(1e-9, 300.0e3);
        assert!(view.width_ns() >= MIN_RANGE_NS);
    }
}
