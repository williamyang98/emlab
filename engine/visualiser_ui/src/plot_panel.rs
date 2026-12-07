//! Reusable `egui` + `egui_plot` metric table, status badge, and 2D curve plotting widgets
//! shared by both `visualise_tests` (validation suite workbench) and optional user reports
//! inside `visualise_running`.

use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiMetricStatus {
    Pending,
    Pass,
    Fail,
}

#[derive(Clone, Debug)]
pub struct UiMetricCheck {
    pub name: String,
    pub measured: String,
    pub expected: String,
    pub error: String,
    pub status: UiMetricStatus,
}

#[derive(Clone, Debug)]
pub struct UiPlotSeries {
    pub name: String,
    pub points: Vec<[f64; 2]>,
    pub dashed: bool,
}

#[derive(Clone, Debug)]
pub struct UiPlotData {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<UiPlotSeries>,
}

#[derive(Clone, Debug)]
pub struct UiInfoRow {
    pub label: String,
    pub value: String,
}

/// Generic diagnostic report (summary, key-value info, pass/fail metrics, and 2D plot curves).
#[derive(Clone, Debug, Default)]
pub struct UiReport {
    pub summary: String,
    pub info: Vec<UiInfoRow>,
    pub metrics: Vec<UiMetricCheck>,
    pub plots: Vec<UiPlotData>,
}

impl UiReport {
    pub fn is_empty(&self) -> bool {
        self.summary.is_empty()
            && self.info.is_empty()
            && self.metrics.is_empty()
            && self.plots.is_empty()
    }
}

pub fn render_overall_badge(ui: &mut egui::Ui, metrics: &[UiMetricCheck]) {
    let all_pass = !metrics.is_empty()
        && metrics.iter().all(|m| m.status == UiMetricStatus::Pass);
    let any_fail = metrics.iter().any(|m| m.status == UiMetricStatus::Fail);
    let (label, color) = if all_pass {
        ("PASS", egui::Color32::from_rgb(60, 210, 110))
    } else if any_fail {
        ("FAIL", egui::Color32::from_rgb(235, 75, 75))
    } else {
        ("PENDING", egui::Color32::from_rgb(220, 180, 70))
    };
    ui.colored_label(color, egui::RichText::new(label).strong());
}

pub fn render_metrics_table(ui: &mut egui::Ui, id_salt: &str, metrics: &[UiMetricCheck]) {
    egui::Grid::new(id_salt)
        .striped(true)
        .num_columns(5)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.strong("Metric");
            ui.strong("Measured");
            ui.strong("Expected");
            ui.strong("Error");
            ui.strong("Status");
            ui.end_row();

            for m in metrics {
                ui.label(&m.name);
                ui.monospace(&m.measured);
                ui.monospace(&m.expected);
                ui.monospace(&m.error);
                match m.status {
                    UiMetricStatus::Pass => {
                        ui.colored_label(egui::Color32::from_rgb(60, 210, 110), "PASS");
                    }
                    UiMetricStatus::Fail => {
                        ui.colored_label(egui::Color32::from_rgb(235, 75, 75), "FAIL");
                    }
                    UiMetricStatus::Pending => {
                        ui.colored_label(egui::Color32::from_rgb(220, 180, 70), "WAIT");
                    }
                }
                ui.end_row();
            }
        });
}

pub fn render_plots_panel(
    ui: &mut egui::Ui,
    id_prefix: &str,
    plots: &[UiPlotData],
    selected_plot_idx: &mut usize,
) {
    if plots.is_empty() {
        ui.label("No plot curves yet.");
        return;
    }
    if *selected_plot_idx >= plots.len() {
        *selected_plot_idx = 0;
    }

    ui.horizontal(|ui| {
        for (idx, plot) in plots.iter().enumerate() {
            ui.selectable_value(selected_plot_idx, idx, &plot.title);
        }
    });

    let plot_data = &plots[*selected_plot_idx];
    Plot::new(format!("{id_prefix}:{}", plot_data.title))
        .legend(Legend::default())
        .x_axis_label(&plot_data.x_label)
        .y_axis_label(&plot_data.y_label)
        .height(ui.available_height().max(110.0))
        .show(ui, |plot_ui| {
            for series in &plot_data.series {
                let mut line =
                    Line::new(&series.name, PlotPoints::from(series.points.clone())).width(1.8);
                if series.dashed {
                    line = line.style(LineStyle::dashed_dense());
                }
                plot_ui.line(line);
            }
        });
}

/// One curve on a 2D polar radiation pattern plot (`[angle_deg, value_dbi]`).
#[derive(Clone, Debug)]
pub struct UiPolarSeries {
    pub name: String,
    pub points_deg_dbi: Vec<[f64; 2]>,
    pub dashed: bool,
}

/// 2D polar radiation pattern plot rendered via `egui::Painter`.
#[derive(Clone, Debug)]
pub struct UiPolarPlotData {
    pub title: String,
    pub unit_label: String,
    pub floor_db: f64,
    pub ceil_db: Option<f64>,
    pub series: Vec<UiPolarSeries>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarScaleMode {
    /// Radial distance linear in dBi from `floor_db` to `ceil_db`.
    Decibel,
    /// Radial distance proportional to normalized linear power `10^((dBi - d_max)/10)`.
    LinearPower,
}

#[derive(Clone, Copy, Debug)]
pub struct PolarPlotState {
    pub scale_mode: PolarScaleMode,
    pub dynamic_range_db: f64,
    pub fill_lobes: bool,
}

impl Default for PolarPlotState {
    fn default() -> Self {
        Self {
            scale_mode: PolarScaleMode::Decibel,
            dynamic_range_db: 35.0,
            fill_lobes: true,
        }
    }
}

fn polar_series_color(idx: usize) -> egui::Color32 {
    const PALETTE: [egui::Color32; 6] = [
        egui::Color32::from_rgb(0, 210, 255),   // cyan
        egui::Color32::from_rgb(255, 165, 64),  // amber
        egui::Color32::from_rgb(80, 240, 130),  // green
        egui::Color32::from_rgb(235, 110, 250), // magenta
        egui::Color32::from_rgb(250, 230, 90),  // yellow
        egui::Color32::from_rgb(255, 95, 95),   // coral
    ];
    PALETTE[idx % PALETTE.len()]
}

fn draw_dashed_polyline(
    painter: &egui::Painter,
    points: &[egui::Pos2],
    stroke: egui::Stroke,
    dash_len: f32,
    gap_len: f32,
) {
    if points.len() < 2 {
        return;
    }
    let period = dash_len + gap_len;
    let mut carry = 0.0f32;
    for pair in points.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let delta = b - a;
        let seg_len = delta.length();
        if seg_len <= 1e-4 {
            continue;
        }
        let dir = delta / seg_len;
        let mut s = 0.0f32;
        while s < seg_len {
            let phase = (carry + s) % period;
            if phase < dash_len {
                let end = (s + (dash_len - phase)).min(seg_len);
                painter.line_segment([a + dir * s, a + dir * end], stroke);
                s = end;
            } else {
                s += period - phase;
            }
        }
        carry = (carry + seg_len) % period;
    }
}

/// Interpolates the value (in dBi) of a polar series at `query_deg` (wrapped into `[0, 360)`).
fn sample_polar_series(points: &[[f64; 2]], query_deg: f64) -> Option<f64> {
    if points.is_empty() {
        return None;
    }
    let q = query_deg.rem_euclid(360.0);
    let mut best_dist = f64::INFINITY;
    let mut best_val = points[0][1];
    for &[ang, val] in points {
        let a = ang.rem_euclid(360.0);
        let mut diff = (a - q).abs();
        if diff > 180.0 {
            diff = 360.0 - diff;
        }
        if diff < best_dist {
            best_dist = diff;
            best_val = val;
        }
    }
    Some(best_val)
}

/// Renders an interactive 2D polar radiation pattern chart using `egui::Painter`.
///
/// Angle convention: `0°` at top (`+Z` broadside), `+90°` at right, `180°` at bottom (`-Z`),
/// `-90°` (`270°`) at left.
pub fn render_polar_plot(
    ui: &mut egui::Ui,
    plot: &UiPolarPlotData,
    state: &mut PolarPlotState,
) {
    ui.horizontal(|ui| {
        ui.strong(&plot.title);
        ui.separator();
        ui.selectable_value(&mut state.scale_mode, PolarScaleMode::Decibel, "dBi");
        ui.selectable_value(
            &mut state.scale_mode,
            PolarScaleMode::LinearPower,
            "Linear Power",
        );
        if state.scale_mode == PolarScaleMode::Decibel {
            ui.separator();
            ui.label("Range:");
            for &dr in &[20.0, 30.0, 35.0, 45.0] {
                ui.selectable_value(
                    &mut state.dynamic_range_db,
                    dr,
                    format!("{dr:.0} dB"),
                );
            }
        }
        ui.separator();
        ui.checkbox(&mut state.fill_lobes, "Fill");
    });

    let avail = ui.available_size();
    let desired = egui::vec2(avail.x.max(220.0), avail.y.max(150.0));
    let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 20, 26));
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(52, 58, 70)),
        egui::StrokeKind::Inside,
    );

    // Find peak directivity across all series to anchor the outer ring.
    let mut data_max = f64::NEG_INFINITY;
    for s in &plot.series {
        for &[_, v] in &s.points_deg_dbi {
            if v.is_finite() && v > data_max {
                data_max = v;
            }
        }
    }
    if !data_max.is_finite() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No polar radiation samples yet.",
            egui::FontId::proportional(13.0),
            egui::Color32::GRAY,
        );
        return;
    }

    let ceil_db = plot
        .ceil_db
        .unwrap_or_else(|| (data_max / 5.0).ceil() * 5.0);
    let floor_db = (ceil_db - state.dynamic_range_db).min(plot.floor_db.max(ceil_db - 60.0));
    let span_db = (ceil_db - floor_db).max(1.0);

    let radius = (rect.width().min(rect.height()) * 0.5 - 24.0).max(20.0);
    let center = rect.center();

    let grid_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(120, 132, 154, 70));
    let axis_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(150, 164, 190, 115));
    let label_color = egui::Color32::from_rgb(175, 185, 205);
    let label_font = egui::FontId::monospace(10.5);

    // Concentric rings
    let n_rings = 4usize;
    for ring in 1..=n_rings {
        let frac = (ring as f32) / (n_rings as f32);
        let r = radius * frac;
        painter.circle_stroke(center, r, if ring == n_rings { axis_stroke } else { grid_stroke });

        let ring_label = match state.scale_mode {
            PolarScaleMode::Decibel => {
                let val = floor_db + (frac as f64) * span_db;
                format!("{val:+.0}")
            }
            PolarScaleMode::LinearPower => format!("{:.2}", frac),
        };
        painter.text(
            egui::pos2(center.x + 3.0, center.y - r + 2.0),
            egui::Align2::LEFT_TOP,
            ring_label,
            label_font.clone(),
            egui::Color32::from_rgba_unmultiplied(180, 190, 210, 190),
        );
    }

    // Radial spokes every 30 degrees (0 deg = top/+Z, 90 deg = right, 180 deg = bottom/-Z)
    for deg in (0..360).step_by(30) {
        let rad = (deg as f32).to_radians();
        let dir = egui::vec2(rad.sin(), -rad.cos());
        let is_cardinal = deg % 90 == 0;
        painter.line_segment(
            [center, center + dir * radius],
            if is_cardinal { axis_stroke } else { grid_stroke },
        );
        let label_pos = center + dir * (radius + 12.0);
        let text = match deg {
            0 => "0° (+Z)".to_owned(),
            90 => "+90°".to_owned(),
            180 => "180° (-Z)".to_owned(),
            270 => "-90°".to_owned(),
            d if d > 180 => format!("{}°", d - 360),
            d => format!("+{d}°"),
        };
        painter.text(
            label_pos,
            egui::Align2::CENTER_CENTER,
            text,
            label_font.clone(),
            label_color,
        );
    }

    // Map each series to screen coordinates
    let map_val = |dbi: f64| -> f32 {
        match state.scale_mode {
            PolarScaleMode::Decibel => ((dbi - floor_db) / span_db).clamp(0.0, 1.0) as f32,
            PolarScaleMode::LinearPower => 10.0f64.powf((dbi - data_max) / 10.0).clamp(0.0, 1.0) as f32,
        }
    };

    for (idx, series) in plot.series.iter().enumerate() {
        if series.points_deg_dbi.len() < 2 {
            continue;
        }
        let color = polar_series_color(idx);
        let screen_pts: Vec<egui::Pos2> = series
            .points_deg_dbi
            .iter()
            .map(|&[deg, dbi]| {
                let rad = (deg as f32).to_radians();
                let r = radius * map_val(dbi);
                egui::pos2(center.x + r * rad.sin(), center.y - r * rad.cos())
            })
            .collect();

        if state.fill_lobes && screen_pts.len() >= 3 {
            let fill = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 34);
            // Fan triangulation from center so concave lobes render cleanly without convex-hull artifacts.
            let mut mesh = egui::Mesh::default();
            mesh.colored_vertex(center, fill);
            for &p in &screen_pts {
                mesh.colored_vertex(p, fill);
            }
            for i in 0..(screen_pts.len() - 1) {
                mesh.add_triangle(0, (i + 1) as u32, (i + 2) as u32);
            }
            painter.add(egui::Shape::mesh(mesh));
        }

        let stroke = egui::Stroke::new(2.0, color);
        if series.dashed {
            draw_dashed_polyline(&painter, &screen_pts, stroke, 7.0, 4.0);
        } else {
            painter.add(egui::Shape::line(screen_pts, stroke));
        }
    }

    // Legend in top-left corner
    let mut legend_y = rect.top() + 8.0;
    let legend_x = rect.left() + 10.0;
    for (idx, series) in plot.series.iter().enumerate() {
        let color = polar_series_color(idx);
        let y_mid = legend_y + 6.0;
        if series.dashed {
            painter.line_segment(
                [egui::pos2(legend_x, y_mid), egui::pos2(legend_x + 7.0, y_mid)],
                egui::Stroke::new(2.2, color),
            );
            painter.line_segment(
                [egui::pos2(legend_x + 11.0, y_mid), egui::pos2(legend_x + 18.0, y_mid)],
                egui::Stroke::new(2.2, color),
            );
        } else {
            painter.line_segment(
                [egui::pos2(legend_x, y_mid), egui::pos2(legend_x + 18.0, y_mid)],
                egui::Stroke::new(2.2, color),
            );
        }
        painter.text(
            egui::pos2(legend_x + 24.0, legend_y),
            egui::Align2::LEFT_TOP,
            &series.name,
            egui::FontId::proportional(11.5),
            egui::Color32::from_rgb(225, 232, 245),
        );
        legend_y += 16.0;
    }

    // Unit & peak readout in top-right corner
    let peak_text = format!("Peak: {data_max:+.2} {}", plot.unit_label);
    painter.text(
        egui::pos2(rect.right() - 10.0, rect.top() + 8.0),
        egui::Align2::RIGHT_TOP,
        peak_text,
        egui::FontId::monospace(11.0),
        egui::Color32::from_rgb(215, 225, 240),
    );

    // Interactive hover readout
    if let Some(pointer) = response.hover_pos() {
        let rel = pointer - center;
        if rel.length() <= radius + 16.0 && rel.length() > 2.0 {
            let mut deg = (rel.x.atan2(-rel.y)).to_degrees() as f64;
            if deg < -180.0 {
                deg += 360.0;
            }
            let rad = (deg as f32).to_radians();
            painter.line_segment(
                [center, center + egui::vec2(rad.sin(), -rad.cos()) * radius],
                egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
            );

            let mut lines = vec![format!("θ = {deg:+.1}°")];
            for s in &plot.series {
                if let Some(val) = sample_polar_series(&s.points_deg_dbi, deg) {
                    lines.push(format!("{}: {val:+.2} {}", s.name, plot.unit_label));
                }
            }
            painter.text(
                egui::pos2(rect.right() - 10.0, rect.bottom() - 8.0),
                egui::Align2::RIGHT_BOTTOM,
                lines.join("\n"),
                egui::FontId::monospace(10.5),
                egui::Color32::from_rgb(235, 242, 255),
            );
        }
    }
}
