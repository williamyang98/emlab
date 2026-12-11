//! How busy each GPU was, why it sat idle, and how long CPU threads waited for it.

use egui::{Color32, Rect, Sense, Ui, vec2};
use gpu_common::profiler::{IdleCause, Utilisation};

use super::{
    time_label,
    timeline::{busy_color, cause_color, gap_lines},
};
use crate::ui::Palette;

/// Idle gaps listed, longest first.
const LISTED_GAPS: usize = 200;

/// Draws the utilisation view. Returns the time range of a gap the user asked to see on the
/// timeline.
pub fn stalls_ui(ui: &mut Ui, u: &Utilisation, anchor_ns: f64) -> Option<(f64, f64)> {
    let palette = Palette::of_ui(ui);
    let mut jump = None;

    if u.devices.is_empty() {
        ui.weak(
            "No GPU work with timestamps and a clock estimate in this span. Utilisation needs \
             TIMESTAMP_QUERY and work submitted through a GpuStream while recording.",
        );
    }
    for d in &u.devices {
        let measured = d.measured_ns();
        ui.strong(format!(
            "GPU {}: busy {:.1}% of {}",
            d.device,
            100.0 * d.busy_fraction(),
            time_label(measured)
        ));
        // One bar: busy, then each cause of idling, in proportion.
        let (rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width().min(900.0), 14.0), Sense::hover());
        let mut x = rect.left();
        let mut segment = |ns: f64, color: Color32| {
            if measured <= 0.0 || ns <= 0.0 {
                return;
            }
            let w = rect.width() * (ns / measured) as f32;
            ui.painter().rect_filled(
                Rect::from_x_y_ranges(x..=(x + w).min(rect.right()), rect.y_range()),
                0.0,
                color,
            );
            x += w;
        };
        segment(d.busy_ns, busy_color(palette));
        for cause in IdleCause::ALL {
            segment(d.idle(cause).total_ns, cause_color(cause, palette));
        }
        ui.painter()
            .rect_stroke(rect, 0.0, (1.0, palette.border), egui::StrokeKind::Inside);

        egui::Grid::new(("profiler:utilisation", d.device))
            .num_columns(5)
            .striped(true)
            .show(ui, |ui| {
                for h in ["", "Share", "Total", "Gaps", "Longest"] {
                    ui.strong(h);
                }
                ui.end_row();
                swatch_label(ui, busy_color(palette), "busy");
                ui.label(format!("{:.1}%", 100.0 * d.busy_fraction()));
                ui.label(time_label(d.busy_ns));
                ui.label("");
                ui.label("");
                ui.end_row();
                ui.label("    of which in timed passes");
                ui.label(format!("{:.1}%", 100.0 * d.pass_ns / measured.max(1.0)));
                ui.label(time_label(d.pass_ns));
                ui.label("");
                ui.label("");
                ui.end_row();
                for cause in IdleCause::ALL {
                    let t = d.idle(cause);
                    swatch_label(
                        ui,
                        cause_color(cause, palette),
                        &format!("idle, {}", cause.label()),
                    );
                    ui.label(format!("{:.1}%", 100.0 * t.total_ns / measured.max(1.0)));
                    ui.label(time_label(t.total_ns));
                    ui.label(t.count.to_string());
                    ui.label(if t.count > 0 {
                        time_label(t.max_ns)
                    } else {
                        String::new()
                    });
                    ui.end_row();
                }
            });
        if !d.whole_command_buffers {
            ui.weak(
                "This device cannot time whole command buffers (TIMESTAMP_QUERY_INSIDE_ENCODERS), \
                 so busy time runs from each submission's first pass to its last; copies around \
                 them count as idle.",
            );
        }
        ui.add_space(10.0);
    }

    let gaps = u.worst_gaps();
    if !gaps.is_empty() {
        ui.strong(format!(
            "Longest idle gaps ({} of {})",
            gaps.len().min(LISTED_GAPS),
            gaps.len()
        ));
        egui::Grid::new("profiler:gaps")
            .num_columns(7)
            .striped(true)
            .show(ui, |ui| {
                for h in [
                    "Idle",
                    "Cause",
                    "At",
                    "After",
                    "Waiting thread",
                    "Waited in",
                    "",
                ] {
                    ui.strong(h);
                }
                ui.end_row();
                for gap in gaps.into_iter().take(LISTED_GAPS) {
                    ui.label(time_label(gap.duration_ns()));
                    swatch_label(ui, cause_color(gap.cause, palette), gap.cause.label())
                        .on_hover_ui(|ui| {
                            for line in gap_lines(gap) {
                                ui.label(line);
                            }
                        });
                    ui.label(time_label(gap.start_ns - anchor_ns));
                    ui.label(format!("submission {}", gap.before));
                    match &gap.wait {
                        Some(w) => {
                            ui.label(&*w.lane_name);
                            let mut what = w.wait.what.to_owned();
                            if let Some(s) = w.wait.submission {
                                what += &format!(" on {s}");
                            }
                            let label = ui.label(what);
                            if !w.scopes.is_empty() {
                                label.on_hover_text(w.scopes.join(" › "));
                            }
                        }
                        None => {
                            ui.label("");
                            ui.label("");
                        }
                    }
                    if ui
                        .small_button("Show")
                        .on_hover_text("Show on the timeline")
                        .clicked()
                    {
                        let pad = (gap.duration_ns() * 2.0).max(50_000.0);
                        jump = Some((gap.start_ns - pad, gap.end_ns + pad));
                    }
                    ui.end_row();
                }
            });
        ui.add_space(10.0);
    }

    if !u.lanes.is_empty() {
        ui.strong("CPU threads");
        egui::Grid::new("profiler:lanes")
            .num_columns(5)
            .striped(true)
            .show(ui, |ui| {
                for h in [
                    "Thread",
                    "Blocked on GPU",
                    "Awaiting GPU",
                    "Waits",
                    "In top-level scopes",
                ] {
                    ui.strong(h);
                }
                ui.end_row();
                for l in &u.lanes {
                    ui.label(&*l.name);
                    ui.label(time_label(l.blocked_ns));
                    ui.label(time_label(l.awaiting_ns));
                    ui.label(l.waits.to_string());
                    ui.label(time_label(l.scoped_ns));
                    ui.end_row();
                }
            });
        ui.weak(
            "Scopes and waits are wall time: a thread can be descheduled inside either. \
             Awaiting does not block the thread if the executor has other tasks.",
        );
    }
    jump
}

fn swatch_label(ui: &mut Ui, color: Color32, text: &str) -> egui::Response {
    ui.horizontal(|ui| {
        let (dot, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
        ui.painter().rect_filled(dot, 2.0, color);
        ui.label(text);
    })
    .response
}
