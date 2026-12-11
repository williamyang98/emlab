//! CPU threads and GPU streams on one time axis.

use egui::{Align2, Color32, FontId, Rect, Sense, Stroke, Ui, pos2, vec2};

use super::{ScopeColors, history::ProfileHistory, text_on, time_label};
use crate::ui::{Palette, with_alpha};

const ROW_H: f32 = 16.0;
const LANE_GAP: f32 = 8.0;
const GUTTER_W: f32 = 150.0;
const RULER_H: f32 = 20.0;
/// Narrowest visible range, in nanoseconds.
const MIN_RANGE_NS: f64 = 1_000.0;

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
    Cpu { lane: u32, name: String, rows: usize },
    Gpu { device: u32, stream: std::sync::Arc<str> },
}

impl Lane {
    fn rows(&self) -> usize {
        match self {
            Lane::Cpu { rows, .. } => *rows,
            // Submissions, then passes.
            Lane::Gpu { .. } => 2,
        }
    }
}

/// What the pointer is over, for the tooltip.
struct Hovered {
    title: String,
    lines: Vec<String>,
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

    // Lanes: one per CPU thread with scopes in view, then one per GPU stream.
    let mut lanes = Vec::new();
    for (&lane, name) in &history.lane_names {
        let rows = history
            .cpu
            .iter()
            .filter(|s| s.lane == lane)
            .map(|s| s.depth as usize + 1)
            .max();
        if let Some(rows) = rows {
            lanes.push(Lane::Cpu {
                lane,
                name: name.to_string(),
                rows,
            });
        }
    }
    for (device, stream) in history.gpu_lanes() {
        lanes.push(Lane::Gpu { device, stream });
    }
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
                let lane_rect = Rect::from_min_size(pos2(rect.left(), y), vec2(rect.width(), lane_h));
                painter.line_segment(
                    [pos2(rect.left(), y - LANE_GAP / 2.0), pos2(rect.right(), y - LANE_GAP / 2.0)],
                    Stroke::new(1.0, palette.border),
                );
                let (kind, title) = match lane {
                    Lane::Cpu { name, .. } => ("CPU", name.clone()),
                    Lane::Gpu { device, stream } => ("GPU", format!("{stream} · dev {device}")),
                };
                painter.with_clip_rect(Rect::from_min_size(lane_rect.min, vec2(GUTTER_W - 6.0, lane_h)))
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
                    Lane::Cpu { lane, rows, .. } => {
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
                                hovered = Some(Hovered {
                                    title: s.name.to_owned(),
                                    lines: vec![
                                        format!("{} on the CPU", time_label(b - a)),
                                        format!("started {}", time_label(a - anchor)),
                                    ],
                                });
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
                            let gpu_start = history.gpu_start(s);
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
                                let mut lines = vec![
                                    format!("submit call {}", time_label(submitted - submit)),
                                ];
                                if let (Some(start), Some(begin), Some(end)) =
                                    (gpu_start, s.gpu_begin_ns, s.gpu_end_ns)
                                {
                                    lines.push(format!("queue wait {}", time_label(start - submitted)));
                                    lines.push(format!("GPU span {}", time_label(end - begin)));
                                    lines.push(format!(
                                        "completion {} after the GPU finished",
                                        time_label(done - (start + end - begin))
                                    ));
                                }
                                lines.push(format!("{} timed passes", s.timed_passes));
                                hovered = Some(Hovered {
                                    title: format!("Submission {} on {}", s.id, s.stream),
                                    lines,
                                });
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
                                hovered = Some(Hovered {
                                    title: s.label.to_string(),
                                    lines: vec![
                                        format!("{} on the GPU", time_label(b - a)),
                                        format!("submission {}", s.submission),
                                        format!("started {}", time_label(a - anchor)),
                                    ],
                                });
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
