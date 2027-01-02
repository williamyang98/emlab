//! A Smith chart: the reflection of a port over frequency, on a grid of the impedances that it stands for.

use egui::{Align2, Color32, FontId, Pos2, Sense, Shape, Stroke, Ui, vec2};

use crate::report::{InfoRow, PlotExport, PlotSeries};
use crate::ui::{Palette, describe_view, plots::copy_button_in_corner, theme};

/// The circles of the grid, relative to the impedance in the middle.
const GRID: [f64; 5] = [0.2, 0.5, 1.0, 2.0, 5.0];
/// How near the pointer has to be to a point to read it.
const REACH: f32 = 24.0;

/// One frequency of the curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmithPoint {
    pub freq_hz: f64,
    /// The real and the imaginary part of S11.
    pub s11: [f64; 2],
    /// Resistance and reactance.
    pub z_ohms: [f64; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct SmithChart {
    pub title: String,
    /// The impedance in the middle of the chart.
    pub z_ref_ohms: f64,
    /// By frequency.
    pub points: Vec<SmithPoint>,
    /// Marked on the curve, such as the target.
    pub marked_hz: Option<f64>,
}

impl SmithChart {
    fn marked(&self) -> Option<&SmithPoint> {
        let marked_hz = self.marked_hz?;
        let (first, last) = (self.points.first()?, self.points.last()?);
        let distance = |point: &SmithPoint| (point.freq_hz - marked_hz).abs();
        let nearest = self.points.iter().min_by(|a, b| distance(a).total_cmp(&distance(b)));
        nearest.filter(|_| (first.freq_hz..=last.freq_hz).contains(&marked_hz))
    }

    fn export(&self, context: &[InfoRow]) -> PlotExport {
        let curve = |name: &str, value: fn(&SmithPoint) -> f64| {
            PlotSeries::solid(name, self.points.iter().map(|p| [p.freq_hz * 1e-9, value(p)]).collect())
        };
        PlotExport {
            title: self.title.clone(),
            x_label: "Frequency (GHz)".to_owned(),
            context: context.to_vec(),
            curves: vec![
                curve("Re S11", |p| p.s11[0]),
                curve("Im S11", |p| p.s11[1]),
                curve("R (Ω)", |p| p.z_ohms[0]),
                curve("X (Ω)", |p| p.z_ohms[1]),
            ],
            ..PlotExport::default()
        }
    }
}

fn readout(point: &SmithPoint) -> String {
    let [r, x] = point.z_ohms;
    let sign = if x < 0.0 { '-' } else { '+' };
    let s11_db = 20.0 * point.s11[0].hypot(point.s11[1]).max(1e-12).log10();
    format!("{:.3} GHz: {r:.1} {sign} {:.1}j Ω, {s11_db:.1} dB", point.freq_hz * 1e-9, x.abs())
}

/// The reflection of the impedance `r + jx`, relative to the one in the middle.
fn reflection(r: f64, x: f64) -> [f64; 2] {
    let size = (r + 1.0).powi(2) + x * x;
    [(r * r - 1.0 + x * x) / size, 2.0 * x / size]
}

/// The chart, in what is left of `ui`. `context` says what it is of, for a copy of its data.
pub fn render_smith_chart(ui: &mut Ui, chart: &SmithChart, context: &[InfoRow], color: Color32) {
    const SAMPLES: usize = 96;
    let size = ui.available_size().max(vec2(200.0, 200.0));
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    let marked = chart.marked();
    describe_view(ui, &response, &chart.title, || {
        let at = marked.map(|point| format!(". The mark is at {}", readout(point)));
        format!("Smith chart around {} Ω{}", chart.z_ref_ohms, at.unwrap_or_default())
    });
    let painter = ui.painter_at(rect);
    let pal = Palette::of_ui(ui);
    painter.rect(rect, 4, pal.well, Stroke::new(1.0, pal.border), egui::StrokeKind::Inside);

    let radius = (0.5 * rect.size().min_elem() - 26.0).max(20.0);
    let at = |[re, im]: [f64; 2]| -> Pos2 { rect.center() + radius * vec2(re as f32, -im as f32) };
    let (grid, axis) = (Stroke::new(1.0, pal.plot_grid), Stroke::new(1.0, pal.plot_axis));
    let small = FontId::proportional(11.0);
    let along = |i: usize| i as f64 / SAMPLES as f64;
    for value in GRID {
        // The circle of one resistance, and the two arcs of one reactance
        let (center, size) = (value / (value + 1.0), 1.0 / (value + 1.0));
        painter.circle_stroke(at([center, 0.0]), radius * size as f32, if value == 1.0 { axis } else { grid });
        for sign in [1.0, -1.0] {
            let arc = (0..SAMPLES).map(|i| at(reflection(along(i) / (1.0 - along(i)), sign * value)));
            painter.add(Shape::line(arc.chain([at([1.0, 0.0])]).collect(), grid));
            let [re, im] = reflection(0.0, sign * value);
            let label = format!("{}{}j", if sign > 0.0 { "+" } else { "-" }, value * chart.z_ref_ohms);
            let place = rect.center() + (radius + 13.0) * vec2(re as f32, -im as f32);
            painter.text(place, Align2::CENTER_CENTER, label, small.clone(), pal.text_muted);
        }
        let place = at(reflection(value, 0.0)) + vec2(3.0, 2.0);
        painter.text(place, Align2::LEFT_TOP, format!("{}", value * chart.z_ref_ohms), small.clone(), pal.text_muted);
    }
    painter.circle_stroke(rect.center(), radius, axis);
    painter.line_segment([at([-1.0, 0.0]), at([1.0, 0.0])], axis);

    painter.add(Shape::line(chart.points.iter().map(|point| at(point.s11)).collect(), Stroke::new(2.0, color)));
    let corner = rect.right_top() + vec2(-10.0, 8.0);
    if let Some(point) = marked {
        painter.circle(at(point.s11), 4.5, color, Stroke::new(1.5, pal.well));
        painter.text(corner, Align2::RIGHT_TOP, readout(point), FontId::proportional(12.0), pal.text);
    }
    copy_button_in_corner(ui, rect.shrink(4.0), || chart.export(context));

    if let Some(pointer) = response.hover_pos() {
        let distance = |point: &SmithPoint| at(point.s11).distance(pointer);
        let nearest = chart.points.iter().min_by(|a, b| distance(a).total_cmp(&distance(b)));
        if let Some(point) = nearest.filter(|point| distance(point) < REACH) {
            painter.circle_stroke(at(point.s11), 5.0, Stroke::new(1.5, pal.text_strong));
            let place = rect.right_bottom() + vec2(-10.0, -8.0);
            let color = theme::with_alpha(pal.text_strong, 255);
            painter.text(place, Align2::RIGHT_BOTTOM, readout(point), FontId::proportional(12.0), color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_has_a_match_in_the_middle_and_a_short_at_the_left() {
        assert_eq!(reflection(1.0, 0.0), [0.0, 0.0]);
        assert_eq!(reflection(0.0, 0.0), [-1.0, 0.0]);
        // A reactance alone takes in nothing, and an inductive one is in the upper half
        let [re, im] = reflection(0.0, 1.0);
        assert!(re.abs() < 1e-12 && (im - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_target_outside_of_the_band_is_not_marked() {
        let point = |ghz: f64| SmithPoint { freq_hz: ghz * 1e9, s11: [0.0; 2], z_ohms: [50.0, 0.0] };
        let points = vec![point(1.0), point(2.0), point(3.0)];
        let chart = SmithChart { title: String::new(), z_ref_ohms: 50.0, points, marked_hz: Some(2.2e9) };
        assert_eq!(chart.marked().unwrap().freq_hz, 2e9);
        assert_eq!(SmithChart { marked_hz: Some(3.1e9), ..chart }.marked(), None);
    }
}
