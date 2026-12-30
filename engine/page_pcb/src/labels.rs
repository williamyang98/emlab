//! What is written on the board in 2D and in 3D: the ports, the names of pins, and the impedance of each section.
//! None of them covers another, as long as there is room.
//!
//! @design(trace_impedance)

use std::sync::Arc;

use egui::{Align2, Color32, FontId, Galley, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2};

use super::{
    PcbImportPage,
    draw::{BoardColors, Pill, draw_label_pill},
    impedance::SolvedProfile,
    overlay::{BoardView, trace_z_m, via_middle},
};
use pcb_features::path::part_of;
use pcb_impedance::{SectionPart, TraceSection};
use pcb_import::{Polarity, geometry::hypot2};

/// Between a label and what it is beside (points).
const GAP: f32 = 12.0;

/// The last digit of an impedance.
const SHOWN_OHMS: f64 = 0.1;

/// A label that should go beside a point on the screen.
struct Wanted {
    at: Pos2,
    /// Away from the trace, to one of its sides.
    side: Vec2,
    /// From the point to the edge of the copper on that side.
    clearance: f32,
    size: Vec2,
    /// At a via, which has room on all sides.
    is_via: bool,
    /// Shown even if it has to go further away, or over something else.
    is_required: bool,
}

fn is_free(rect: Rect, area: Rect, taken: &[Rect]) -> bool {
    area.contains_rect(rect) && !taken.iter().any(|t| t.expand(2.0).intersects(rect))
}

/// The name of a pin, such as `J1:2`.
pub(super) struct PinName {
    text: String,
    /// The pad on the screen.
    pad: Rect,
    owner: PinOwner,
}

/// Which pins choose first where their name goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PinOwner {
    Port,
    /// The other trace of a pair, for example.
    PartOfPort,
    Trace,
}

/// Where the name of a pin goes: on its pad, or else beside it. `None` if there is no room.
fn place_name(pad: Rect, size: Vec2, area: Rect, taken: &[Rect]) -> Option<Rect> {
    let beside = (0..3).flat_map(|step| {
        let away = 0.5 * (pad.size() + size) + Vec2::splat(6.0) + step as f32 * Vec2::splat(size.y + 4.0);
        [Vec2::UP, Vec2::DOWN, Vec2::RIGHT, Vec2::LEFT].map(|side| pad.center() + side * away)
    });
    let spots = std::iter::once(pad.center()).chain(beside);
    spots.map(|center| Rect::from_center_size(center, size)).find(|&r| is_free(r, area, taken))
}

/// Where each label goes, or `None` if there is no room for it. Earlier ones choose first, and none goes over
/// what is `taken`.
fn place<'a>(wanted: impl IntoIterator<Item = &'a Wanted>, area: Rect, mut taken: Vec<Rect>) -> Vec<Option<Rect>> {
    let place_one = |w: &Wanted| {
        let steps = if w.is_required { 5 } else { 2 };
        let spot = |step: i32, side: Vec2| {
            // So that the label clears the copper, however it lies towards it
            let half = 0.5 * (w.size.x * side.x.abs() + w.size.y * side.y.abs());
            let away = w.clearance + GAP + half + step as f32 * (w.size.y + 4.0);
            Rect::from_center_size(w.at + away * side, w.size)
        };
        let sides = [w.side, -w.side, w.side.rot90(), -w.side.rot90()];
        let sides = &sides[..if w.is_via { 4 } else { 2 }];
        let mut spots = (0..steps).flat_map(|step| sides.iter().map(move |&side| spot(step, side)));
        let found = spots.find(|&r| is_free(r, area, &taken)).or_else(|| {
            let first = spot(0, w.side);
            let max = (area.max - w.size).max(area.min);
            let inside = Rect::from_min_size(first.min.clamp(area.min, max), w.size);
            w.is_required.then_some(inside)
        });
        taken.extend(found);
        found
    };
    wanted.into_iter().map(place_one).collect()
}

struct Label {
    wanted: Wanted,
    text: Arc<Galley>,
    color: Color32,
    is_selected: bool,
    /// Which to show first if there isn't room for all.
    rank: f64,
}

impl PcbImportPage {
    /// Writes the names of pins on their pads. With `with_trace`, it leaves out those on the chosen trace, and
    /// returns them for [`Self::draw_labels`].
    pub(super) fn draw_pin_names(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        with_trace: bool,
    ) -> Vec<PinName> {
        let highlight = self.shown_highlight();
        let nets = if with_trace { self.profile_inputs().nets } else { Vec::new() };
        let ports = self.shown_ports();
        let z_spans = self.board.stackup.z_spans_from_bottom();
        let mut of_trace = Vec::new();
        // A pad through the board is on several layers
        let mut seen = Vec::new();
        for (i, layer) in self.board.layers.iter().enumerate() {
            if !self.layer_visible.get(i).copied().unwrap_or(true) {
                continue;
            }
            let z = z_spans.get(layer.stackup_row).map_or(0.0, |span| span.1);
            for f in &layer.features {
                let is_highlighted = highlight.has_feature(f);
                // Other names would only be in the way
                if f.polarity != Polarity::Dark || (highlight.is_some() && !is_highlighted) {
                    continue;
                }
                let (Some(part), Some(pin)) = (&f.refdes, &f.pin) else { continue };
                let (min, max) = f.shape.aabb();
                let corners = [min, [max[0], min[1]], max, [min[0], max[1]]];
                let Some(pad) = view.project_all(&corners, z).map(|points| Rect::from_points(&points)) else {
                    continue;
                };
                if !painter.clip_rect().contains(pad.center()) {
                    continue;
                }
                let text = format!("{part}:{pin}");
                if f.net.as_ref().is_some_and(|net| nets.contains(net)) {
                    if seen.contains(&(part, pin, min)) {
                        continue;
                    }
                    seen.push((part, pin, min));
                    let port_pins = || ports.iter().flatten();
                    let owner = if port_pins().any(|port| *port == format!("{part}.{pin}")) {
                        PinOwner::Port
                    } else if port_pins().any(|port| part_of(port) == part) {
                        PinOwner::PartOfPort
                    } else {
                        PinOwner::Trace
                    };
                    of_trace.push(PinName { text, pad, owner });
                } else if view.is_3d || is_highlighted {
                    draw_label_pill(painter, pad.center(), &text, colors.plate, colors.text);
                } else {
                    let font = FontId::proportional(9.5);
                    painter.text(pad.center(), Align2::CENTER_CENTER, text, font, Color32::WHITE);
                }
            }
        }
        of_trace
    }

    /// The ports, `pins` and impedances. The ports choose their places first, then the pins.
    pub(super) fn draw_labels(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        mut pins: Vec<PinName>,
    ) {
        let area = painter.clip_rect().shrink(4.0);
        let ports = self.port_pills(painter, colors, view);
        let mut taken: Vec<Rect> = ports.iter().map(|pill| pill.rect).collect();

        // All lines go below all text
        pins.sort_by_key(|pin| pin.owner);
        let mut names = Vec::new();
        for pin in pins {
            let at = pin.pad.center();
            let mut name = Pill::new(painter, at, &pin.text, colors.text);
            match place_name(pin.pad, name.rect.size(), area, &taken) {
                Some(rect) => name.rect = rect,
                None if pin.owner == PinOwner::Port => {}
                None => continue,
            }
            taken.push(name.rect);
            if !name.rect.contains(at) {
                painter.line_segment([at, name.rect.center()], Stroke::new(1.0, colors.text));
            }
            names.push(name);
        }

        let shown = self.solved().filter(|_| self.show_impedance_labels);
        let mut labels = shown.map_or_else(Vec::new, |solved| self.impedance_labels(painter, colors, view, area, solved));
        labels.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        let spots = place(labels.iter().map(|label| &label.wanted), area, taken);
        let labels: Vec<(Label, Rect)> =
            labels.into_iter().zip(spots).filter_map(|(label, spot)| Some((label, spot?))).collect();
        for (label, rect) in &labels {
            painter.line_segment([label.wanted.at, rect.center()], Stroke::new(1.0, label.color));
        }

        for name in names {
            name.draw(painter, colors.plate);
        }
        for port in ports {
            port.draw(painter, colors.text);
        }
        // The most important ones on top
        for (Label { text, color, is_selected, .. }, rect) in labels.into_iter().rev() {
            painter.rect_filled(rect, 3.0, colors.label);
            let border = if is_selected { Stroke::new(1.5, colors.text) } else { Stroke::new(1.0, color) };
            painter.rect_stroke(rect, 3.0, border, StrokeKind::Inside);
            painter.galley(rect.center() - 0.5 * text.size(), text, color);
        }
    }

    fn impedance_labels(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        area: Rect,
        solved: &SolvedProfile,
    ) -> Vec<Label> {
        let res = &solved.results;
        let (target, tolerance) = (res.target_z0_ohms, 0.01 * self.tolerance_pct);
        let away = |z: f64| (z - target).abs();
        let worst = solved
            .sections
            .iter()
            .enumerate()
            .max_by(|a, b| away(a.1.worst_ohms(target)).total_cmp(&away(b.1.worst_ohms(target))))
            .map(|(i, _)| i);

        let label = |(i, section): (usize, &TraceSection)| {
            // Its impedance, the point it is at, the direction across the trace, and how far its copper goes there
            let (is_selected, z, point, across, reach_m) = match &section.part {
                SectionPart::Trace(range) => {
                    let selected = Some(self.selected_slice_idx)
                        .filter(|k| self.selected_via.is_none() && range.contains(k));
                    let project = |k: usize| {
                        let s = &res.samples[k];
                        (view.project)([s.pos[0], s.pos[1], trace_z_m(solved, s.layer)])
                            .filter(|&at| area.contains(at))
                    };
                    // At the worst impedance, which may be all along it, and there as near to the middle as can be seen
                    let is_worst = |k: usize| {
                        let away = res.impedance_at(k) - section.worst_ohms(target);
                        away.abs() < 0.5 * SHOWN_OHMS
                    };
                    let middle = (range.start + range.end) / 2;
                    let mut order: Vec<usize> = range.clone().collect();
                    order.sort_by_key(|&k| (Some(k) != selected, !is_worst(k), k.abs_diff(middle)));
                    // A label for one point stays at it
                    if self.is_focused {
                        order.truncate(1);
                    }
                    let k = order.into_iter().find(|&k| project(k).is_some())?;
                    let s = &res.samples[k];
                    let reach_m = 0.5 * s.pair_gap_m.map_or(s.trace_width_m, |gap| gap + 2.0 * s.trace_width_m);
                    let z = trace_z_m(solved, s.layer);
                    (selected.is_some(), res.impedance_at(k), [s.pos[0], s.pos[1], z], s.cut_dir, reach_m)
                }
                SectionPart::Via(v) => {
                    let via = &res.via_jumps[*v];
                    let (a, b) = (via.barrels.first()?, via.barrels.last()?);
                    let length = hypot2(b[0] - a[0], b[1] - a[1]);
                    let across = if length > 1e-9 {
                        [(b[0] - a[0]) / length, (b[1] - a[1]) / length]
                    } else {
                        [0.0, 1.0]
                    };
                    (self.selected_via == Some(*v), via.z0_ohms, via_middle(solved, via), across, 0.5 * length + via.zone_radius_m)
                }
            };
            if self.is_focused && !is_selected {
                return None;
            }
            let at = (view.project)(point).filter(|&at| area.contains(at))?;
            let edge = (view.project)([
                point[0] + reach_m * across[0],
                point[1] + reach_m * across[1],
                point[2],
            ])?;
            let clearance = at.distance(edge);
            // Seen from the end of the trace, there is no side: above it then
            let side = if clearance > 0.5 { (edge - at) / clearance } else { Vec2::UP };
            // The upper side first
            let side = if side.y > 0.0 { -side } else { side };

            let color = colors.impedance(z, target, tolerance);
            let text = painter.layout_no_wrap(format!("{z:.1} Ω"), FontId::proportional(11.0), color);
            let is_worst = worst == Some(i);
            // Then what is off target, before what is long
            let is_off = away(z) > tolerance * target;
            let rank = f64::from(u8::from(is_selected)) * 4.0
                + f64::from(u8::from(is_worst)) * 2.0
                + f64::from(u8::from(is_off))
                + section.length_m / res.total_length_m.max(1e-9);
            let wanted = Wanted {
                at,
                side,
                clearance,
                size: text.size() + Vec2::new(8.0, 4.0),
                is_via: matches!(section.part, SectionPart::Via(_)),
                is_required: is_selected || is_worst,
            };
            Some(Label { wanted, text, color, is_selected, rank })
        };
        solved.sections.iter().enumerate().filter_map(label).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wanted(x: f32, is_required: bool) -> Wanted {
        Wanted {
            at: Pos2::new(x, 100.0),
            side: Vec2::UP,
            clearance: 5.0,
            size: Vec2::new(40.0, 16.0),
            is_via: false,
            is_required,
        }
    }

    #[test]
    fn labels_that_do_not_fit_are_left_out_but_for_the_required() {
        let area = Rect::from_min_size(Pos2::ZERO, Vec2::splat(200.0));
        // Room for two on either side of the same place
        let four = [100.0, 105.0, 95.0, 102.0].map(|x| wanted(x, false));
        let is_shown = |last: Wanted| {
            let spots = place(four.iter().chain([&last]), area, Vec::new());
            spots.iter().map(Option::is_some).collect::<Vec<_>>()
        };
        assert_eq!(is_shown(wanted(98.0, false)), [true, true, true, true, false]);
        assert_eq!(is_shown(Wanted { is_via: true, ..wanted(98.0, false) }), [true; 5], "it goes beside them");

        let spots = place(four.iter().chain([&wanted(98.0, true)]), area, Vec::new());
        let rects: Vec<Rect> = spots.into_iter().flatten().collect();
        assert_eq!(rects.len(), 5, "it goes further away");
        for (i, a) in rects.iter().enumerate() {
            assert!(area.contains_rect(*a));
            assert!(rects[..i].iter().all(|b| !a.intersects(*b)), "{rects:?}");
            assert!(!a.expand(5.0).contains(Pos2::new(100.0, 100.0)), "it covers the trace");
        }
    }

    #[test]
    fn a_name_goes_beside_its_pad_if_something_is_on_it() {
        let area = Rect::from_min_size(Pos2::ZERO, Vec2::splat(200.0));
        let (pad, size) = (Rect::from_center_size(Pos2::new(100.0, 100.0), Vec2::splat(20.0)), Vec2::new(40.0, 14.0));
        let mut taken = Vec::new();
        for _ in 0..9 {
            let name = place_name(pad, size, area, &taken).unwrap();
            assert!(area.contains_rect(name) && !taken.iter().any(|t| name.intersects(*t)), "{name:?} {taken:?}");
            assert_eq!(name.intersects(pad), taken.is_empty(), "{name:?}");
            taken.push(name);
        }
        assert_eq!(place_name(pad, size, area, &[area]), None);
    }

    #[test]
    fn a_required_label_stays_in_view() {
        let area = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 20.0));
        let spots = place(&[Wanted { at: Pos2::new(2.0, 10.0), ..wanted(0.0, true) }], area, Vec::new());
        assert!(area.contains_rect(spots[0].unwrap()));
    }
}
