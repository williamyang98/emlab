//! The timeline: every place along a trace that was solved, on a bar from port 1 to port 2, and what steps
//! through them.
//!
//! @design(trace_impedance)

use egui::{Color32, Key, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, WidgetInfo, pos2, vec2};
use visualiser_ui::ui::{self, icons};

use super::{
    draw::BoardColors,
    impedance::{Picked, SolvedProfile},
};
use crate::{SectionPart, TraceProfileResults};

const TRACK_HEIGHT: f32 = 16.0;
const TRACK_PADDING: f32 = 9.0;
/// A via is often shorter than what can be seen or clicked.
const MIN_VIA_WIDTH: f32 = 7.0;
/// Between the bar and the edges of its panel, if there is no plot to line up with.
pub(super) const DEFAULT_MARGINS: [f32; 2] = [12.0, 12.0];

/// A place that the timeline can stop at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Stop {
    pub(super) picked: Picked,
    /// Where the stretch that it stands for starts and ends, in distance from port 1 (metres).
    range_m: [f64; 2],
}

/// Every cut and via from port 1 to port 2.
pub(super) fn stops(results: &TraceProfileResults) -> Vec<Stop> {
    let ranges = results.sample_ranges_m();
    let mut stops = Vec::new();
    for section in results.sections() {
        match section.part {
            SectionPart::Trace(samples) => {
                stops.extend(samples.map(|i| Stop { picked: Picked::Slice(i), range_m: ranges[i] }));
            }
            SectionPart::Via(i) => {
                stops.push(Stop { picked: Picked::Via(i), range_m: [section.start_m, section.end_m()] });
            }
        }
    }
    stops
}

/// The cut whose impedance is furthest from the target. A via's is that of its barrel alone, which can't be
/// compared with the target.
fn worst(results: &TraceProfileResults) -> Option<Picked> {
    let away = |i: usize| (results.impedance_at(i) - results.target_z0_ohms).abs();
    let worst = (0..results.samples.len()).max_by(|&a, &b| away(a).total_cmp(&away(b)));
    worst.map(Picked::Slice)
}

pub(super) struct Timeline<'a> {
    pub(super) solved: &'a SolvedProfile,
    pub(super) selected: Picked,
    /// Fraction of the target that an impedance may be off.
    pub(super) tolerance: f64,
    /// From the left and right edge of its panel to the ends of the trace.
    pub(super) margins: [f32; 2],
}

impl Timeline<'_> {
    /// A title bar with what is selected, and the bar below it. `add_status` adds to the title bar, from the
    /// right. Returns what was selected with it.
    pub(super) fn show(&self, ui: &mut egui::Ui, add_status: impl FnOnce(&mut egui::Ui)) -> Option<Picked> {
        let results = &self.solved.results;
        let stops = &self.solved.stops;
        let at = stops.iter().position(|stop| stop.picked == self.selected);
        let step = |by: isize| stops.get(at?.checked_add_signed(by)?).map(|stop| stop.picked);
        let mut picked = None;

        ui::title_bar(ui, &self.title(), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (icon, by, help) in
                [(icons::ICON_CHEVRON_RIGHT, 1, "Next (→)"), (icons::ICON_CHEVRON_LEFT, -1, "Previous (←)")]
            {
                let to = step(by);
                let button = ui.add_enabled(to.is_some(), ui::icon_button(icon));
                if button.on_hover_text(help).clicked() {
                    picked = to;
                }
            }
            let help = "Goes to the cross-section whose impedance is furthest from the target";
            if ui.button("Worst").on_hover_text(help).clicked() {
                picked = worst(results);
            }
            ui.add_space(8.0);
            let (z, where_) = self.readout();
            let color = BoardColors::of_ui(ui).impedance(z, results.target_z0_ohms, self.tolerance);
            ui.label(egui::RichText::new(format!("{z:.1} Ω")).color(color).strong());
            ui.add_space(8.0);
            if ui.available_width() > 420.0 {
                ui.weak(where_);
            }
            add_status(ui);
        });
        // The keys belong to what is typed in, if there is anything
        if ui.memory(|m| m.focused().is_none()) {
            for (key, by) in [(Key::ArrowRight, 1), (Key::ArrowLeft, -1)] {
                if ui.input(|i| i.modifiers.is_none() && i.key_pressed(key)) {
                    picked = step(by);
                }
            }
        }
        self.track_ui(ui).or(picked)
    }

    fn title(&self) -> String {
        let results = &self.solved.results;
        match self.selected {
            Picked::Slice(i) => format!("Cross-Section {} of {}", i + 1, results.samples.len()),
            Picked::Via(i) => format!("Via {} of {}", i + 1, results.via_jumps.len()),
        }
    }

    /// The impedance that is selected, and where it is.
    fn readout(&self) -> (f64, String) {
        let results = &self.solved.results;
        match self.selected {
            Picked::Slice(i) => {
                let sample = &results.samples[i];
                let at = format!("{:.2} mm · {}", sample.distance_m * 1e3, self.solved.layer_name(sample.layer));
                (results.impedance_at(i), at)
            }
            Picked::Via(i) => {
                let via = &results.via_jumps[i];
                let [entry, exit] = [via.entry_layer, via.exit_layer].map(|row| self.solved.layer_name(row));
                (via.core_z_ohms, format!("{:.2} mm · {entry} → {exit}", via.distance_m * 1e3))
            }
        }
    }

    fn color(&self, colors: &BoardColors, picked: Picked) -> Color32 {
        let results = &self.solved.results;
        match picked {
            Picked::Slice(i) => colors.impedance(results.impedance_at(i), results.target_z0_ohms, self.tolerance),
            Picked::Via(_) => colors.via_jump,
        }
    }

    /// The bar from port 1 to port 2, which can be clicked and dragged along.
    fn track_ui(&self, ui: &mut egui::Ui) -> Option<Picked> {
        let results = &self.solved.results;
        let stops = &self.solved.stops;
        let size = vec2(ui.available_width(), TRACK_HEIGHT + 2.0 * TRACK_PADDING);
        let (area, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let track = Rect::from_min_max(
            pos2(area.left() + self.margins[0], area.top() + TRACK_PADDING),
            pos2(area.right() - self.margins[1], area.bottom() - TRACK_PADDING),
        );
        let spans = spans(stops, results.total_length_m, track);
        let colors = BoardColors::of_ui(ui);
        let painter = ui.painter_at(area);

        let panel = ui::Palette::of_ui(ui).panel;
        let rect_of = |[left, right]: [f32; 2]| Rect::from_x_y_ranges(left..=right, track.y_range());
        // The vias last, as they can be wider than what they stand for
        for is_via in [false, true] {
            for (stop, span) in stops.iter().zip(&spans) {
                if matches!(stop.picked, Picked::Via(_)) != is_via {
                    continue;
                }
                // Paler, so that the vias stand out
                let color = self.color(&colors, stop.picked);
                let fill = if is_via { color } else { panel.lerp_to_gamma(color, 0.6) };
                painter.rect_filled(rect_of(*span), 0, fill);
                if span[1] - span[0] >= 5.0 {
                    painter.vline(span[0], track.y_range(), Stroke::new(1.0, panel));
                }
            }
        }
        let x_of = |m: f64| track.left() + (m / results.total_length_m.max(1e-9)) as f32 * track.width();
        for gap in &results.plane_gaps {
            let [left, right] = gap.range_m.map(x_of);
            let rect = Rect::from_x_y_ranges(left..=right, track.y_range()).expand2(vec2(0.0, 3.0));
            painter.rect_stroke(rect, 0, Stroke::new(1.5, colors.plane_gap), StrokeKind::Inside);
        }

        // The playhead
        if let Some(at) = stops.iter().position(|stop| stop.picked == self.selected) {
            let [left, right] = spans[at];
            let x = 0.5 * (left + right);
            let ink = ui::Palette::of_ui(ui).text_strong;
            if matches!(self.selected, Picked::Via(_)) {
                painter.rect_stroke(rect_of(spans[at]), 0, Stroke::new(2.0, ink), StrokeKind::Outside);
            }
            painter.vline(x, area.y_range(), Stroke::new(2.0, ink));
            let tip = |dx: f32, dy: f32| Pos2::new(x + dx, area.top() + dy);
            let knob = vec![tip(-6.0, 0.0), tip(6.0, 0.0), tip(0.0, 7.0)];
            painter.add(Shape::convex_polygon(knob, ink, Stroke::NONE));
        }

        let value = stops.iter().position(|stop| stop.picked == self.selected).unwrap_or(0) as f64;
        response.widget_info(|| WidgetInfo::slider(ui.is_enabled(), value, "Place along the trace"));
        let is_held = response.is_pointer_button_down_on();
        let under = |pos: Pos2| stop_at(stops, &spans, pos.x).map(|i| stops[i].picked);
        let hovered = response.hover_pos().and_then(under);
        if let Some(hovered) = hovered
            && !is_held
        {
            let (z, at) = Self { selected: hovered, ..*self }.readout();
            response.clone().on_hover_text_at_pointer(format!("{at} · {z:.1} Ω"));
        }
        // On press, not on release, so that it follows the pointer
        let pressed = response.interact_pointer_pos().filter(|_| is_held).and_then(under);
        pressed.filter(|picked| *picked != self.selected)
    }
}

/// From where to where each stop is drawn on `track`.
fn spans(stops: &[Stop], length_m: f64, track: Rect) -> Vec<[f32; 2]> {
    let x_of = |m: f64| track.left() + (m / length_m.max(1e-9)) as f32 * track.width();
    let span = |stop: &Stop| {
        let [left, right] = stop.range_m.map(x_of);
        if matches!(stop.picked, Picked::Slice(_)) || right - left >= MIN_VIA_WIDTH {
            return [left, right];
        }
        let left = 0.5 * (left + right - MIN_VIA_WIDTH);
        let left = left.min(track.right() - MIN_VIA_WIDTH).max(track.left());
        [left, left + MIN_VIA_WIDTH]
    };
    stops.iter().map(span).collect()
}

/// The stop at `x`, or the nearest one. A via is in front of what it covers.
fn stop_at(stops: &[Stop], spans: &[[f32; 2]], x: f32) -> Option<usize> {
    let distance = |i: usize| (spans[i][0] - x).max(x - spans[i][1]).max(0.0);
    let is_cut = |i: usize| matches!(stops[i].picked, Picked::Slice(_));
    (0..stops.len()).min_by(|&a, &b| distance(a).total_cmp(&distance(b)).then(is_cut(a).cmp(&is_cut(b))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CrossSectionConfig, PcbBoard, analyze_trace_single_ended};

    #[test]
    fn the_stops_cover_the_trace_in_order_and_a_short_via_can_still_be_hit() {
        let board = PcbBoard::demo_4layer_single_ended();
        let results = analyze_trace_single_ended(&board, "SIG1", &CrossSectionConfig::default()).unwrap();
        let stops = stops(&results);
        assert_eq!(stops.len(), results.samples.len() + results.via_jumps.len());
        assert_eq!(stops[0].range_m[0], 0.0);
        for pair in stops.windows(2) {
            let (end, start) = (pair[0].range_m[1], pair[1].range_m[0]);
            assert!((end - start).abs() < 1e-9, "{:?} ends at {end}, and the next starts at {start}", pair[0]);
        }
        assert!((stops.last().unwrap().range_m[1] - results.total_length_m).abs() < 1e-9);

        // So narrow that the via is less than a point wide
        let track = Rect::from_min_size(Pos2::ZERO, vec2(12.0, 10.0));
        let spans = spans(&stops, results.total_length_m, track);
        let via = stops.iter().position(|stop| stop.picked == Picked::Via(0)).unwrap();
        assert!(spans[via][1] - spans[via][0] >= MIN_VIA_WIDTH - 1e-3);
        assert_eq!(stop_at(&stops, &spans, 0.5 * (spans[via][0] + spans[via][1])), Some(via));
        assert_eq!(stop_at(&stops, &spans, -50.0), Some(0));
    }

    #[test]
    fn the_worst_place_of_the_demo_board_is_over_its_gap() {
        let board = PcbBoard::demo_4layer_single_ended();
        let results = analyze_trace_single_ended(&board, "SIG1", &CrossSectionConfig::default()).unwrap();
        let Some(Picked::Slice(i)) = worst(&results) else { panic!("there are cuts") };
        assert_eq!(results.gap_at(i), Some(0));
    }

    #[test]
    fn it_follows_the_arrow_keys_and_the_pointer() {
        let board = std::sync::Arc::new(PcbBoard::demo_4layer_single_ended());
        let config = CrossSectionConfig::default();
        let results = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        let solved = SolvedProfile {
            inputs: crate::page::impedance::ProfileInputs { nets: vec!["SIG1".into()], config },
            board,
            sections: results.sections(),
            gaps: Vec::new(),
            stops: stops(&results),
            results,
        };
        let ctx = egui::Context::default();
        ui::theme::install(&ctx);
        let mut selected = Picked::Slice(0);
        let mut frame = |events: Vec<egui::Event>| {
            let screen_rect = Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 200.0)));
            let input = egui::RawInput { events, screen_rect, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                let timeline = Timeline { solved: &solved, selected, tolerance: 0.1, margins: DEFAULT_MARGINS };
                selected = timeline.show(ui, |_| ()).unwrap_or(selected);
            });
            out.textures_delta.clear();
            selected
        };
        let key = |key, pressed| egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let press = |k| vec![key(k, true), key(k, false)];
        frame(Vec::new());
        assert_eq!(frame(press(Key::ArrowLeft)), Picked::Slice(0), "there is nothing before the first");
        assert_eq!(frame(press(Key::ArrowRight)), Picked::Slice(1));

        // The bar is below the title bar, and the via at 12.8 to 14.5 of 22.5 mm
        let at = |mm: f32| pos2(12.0 + mm / 22.53 * 976.0, 32.0 + TRACK_PADDING + 4.0);
        frame(vec![egui::Event::PointerMoved(at(4.0))]);
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let Picked::Slice(i) = frame(vec![button(at(4.0), true)]) else { panic!("there is a cut") };
        assert_eq!(solved.results.gap_at(i), Some(0));
        assert_eq!(frame(vec![egui::Event::PointerMoved(at(13.7))]), Picked::Via(0), "it was dragged there");
        frame(vec![button(at(13.7), false)]);
        assert_eq!(frame(vec![egui::Event::PointerMoved(at(1.0))]), Picked::Via(0), "it was let go");
    }
}
