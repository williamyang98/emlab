//! The impedance of each section, written beside it on the board in 2D and in 3D.
//!
//! @design(trace_impedance)

use std::sync::Arc;

use egui::{Color32, FontId, Galley, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2};

use super::{
    PcbImportPage,
    draw::BoardColors,
    impedance::SolvedProfile,
    overlay::{BoardView, trace_z_m, via_middle},
};
use crate::{SectionPart, geometry::hypot2};

/// Between a label and what it is beside (points).
const GAP: f32 = 12.0;

/// A label that should go beside a point on the screen.
struct Wanted {
    at: Pos2,
    /// Away from the trace, to one of its sides.
    side: Vec2,
    /// From the point to the edge of the copper on that side.
    clearance: f32,
    size: Vec2,
    /// Shown even if it has to go further away, or over something else.
    is_required: bool,
}

/// Where each label goes, or `None` if there is no room for it. Earlier ones choose first, and none goes over
/// what is `taken`.
fn place(wanted: &[Wanted], area: Rect, mut taken: Vec<Rect>) -> Vec<Option<Rect>> {
    let place_one = |w: &Wanted| {
        let steps = if w.is_required { 5 } else { 1 };
        let spot = |step: i32, sign: f32| {
            // So that the label clears the copper, however it lies towards it
            let half = 0.5 * (w.size.x * w.side.x.abs() + w.size.y * w.side.y.abs());
            let away = w.clearance + GAP + half + step as f32 * (w.size.y + 4.0);
            Rect::from_center_size(w.at + sign * away * w.side, w.size)
        };
        let spots = || (0..steps).flat_map(|step| [1.0, -1.0].map(|sign| spot(step, sign)));
        let is_free = |r: &Rect| {
            area.contains_rect(*r) && !taken.iter().any(|t| t.expand(2.0).intersects(*r))
        };
        let found = spots().find(is_free).or_else(|| {
            let first = spot(0, 1.0);
            let max = (area.max - w.size).max(area.min);
            let inside = Rect::from_min_size(first.min.clamp(area.min, max), w.size);
            w.is_required.then_some(inside)
        });
        taken.extend(found);
        found
    };
    wanted.iter().map(place_one).collect()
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
    pub(super) fn draw_impedance_labels(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        area: Rect,
        taken: Vec<Rect>,
    ) {
        let Some(solved) = self.solved().filter(|_| self.show_impedance_labels) else {
            return;
        };
        let mut labels = self.impedance_labels(painter, colors, view, area, solved);
        labels.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        let (wanted, labels): (Vec<Wanted>, Vec<_>) = labels
            .into_iter()
            .map(|l| (l.wanted, (l.text, l.color, l.is_selected)))
            .unzip();
        let spots = place(&wanted, area, taken);
        // The most important ones on top
        for ((spot, wanted), (text, color, is_selected)) in
            spots.into_iter().zip(&wanted).zip(labels).rev()
        {
            let Some(rect) = spot else { continue };
            let leader = Stroke::new(1.0, color);
            painter.line_segment([wanted.at, rect.center()], leader);
            painter.rect_filled(rect, 3.0, colors.label);
            let border = if is_selected { Stroke::new(1.5, colors.text) } else { leader };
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

        let label = |(i, section): (usize, &crate::TraceSection)| {
            // The point it is at, the direction across the trace, and how far its copper goes there
            let (is_selected, point, across, reach_m) = match &section.part {
                SectionPart::Trace(range) => {
                    let selected = Some(self.selected_slice_idx)
                        .filter(|k| self.selected_via.is_none() && range.contains(k));
                    let project = |k: usize| {
                        let s = &res.samples[k];
                        (view.project)([s.pos[0], s.pos[1], trace_z_m(solved, s.layer)])
                            .filter(|&at| area.contains(at))
                    };
                    // In the middle, or as near to it as can be seen
                    let middle = (range.start + range.end) / 2;
                    let mut order: Vec<usize> = range.clone().collect();
                    order.sort_by_key(|&k| (Some(k) != selected, k.abs_diff(middle)));
                    // A label for one point stays at it
                    if self.is_focused {
                        order.truncate(1);
                    }
                    let k = order.into_iter().find(|&k| project(k).is_some())?;
                    let s = &res.samples[k];
                    let reach_m = 0.5 * s.pair_gap_m.map_or(s.trace_width_m, |gap| gap + 2.0 * s.trace_width_m);
                    let z = trace_z_m(solved, s.layer);
                    (selected.is_some(), [s.pos[0], s.pos[1], z], s.cut_dir, reach_m)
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
                    (self.selected_via == Some(*v), via_middle(solved, via), across, 0.5 * length + via.zone_radius_m)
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

            let z = match section.part {
                SectionPart::Trace(_) if self.is_focused => res.impedance_at(self.selected_slice_idx),
                _ => section.worst_ohms(target),
            };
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
            is_required,
        }
    }

    #[test]
    fn labels_that_do_not_fit_are_left_out_but_for_the_required() {
        let area = Rect::from_min_size(Pos2::ZERO, Vec2::splat(200.0));
        // Room for two at the same place: one on either side
        let spots = place(&[wanted(100.0, false), wanted(105.0, false), wanted(95.0, false)], area, Vec::new());
        assert_eq!(spots.iter().map(Option::is_some).collect::<Vec<_>>(), [true, true, false]);

        let spots = place(&[wanted(100.0, false), wanted(105.0, false), wanted(95.0, true)], area, Vec::new());
        let rects: Vec<Rect> = spots.into_iter().flatten().collect();
        assert_eq!(rects.len(), 3, "it goes further away");
        for (i, a) in rects.iter().enumerate() {
            assert!(area.contains_rect(*a));
            assert!(rects[..i].iter().all(|b| !a.intersects(*b)), "{rects:?}");
            assert!(!a.expand(5.0).contains(Pos2::new(100.0, 100.0)), "it covers the trace");
        }
    }

    #[test]
    fn a_required_label_stays_in_view() {
        let area = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 20.0));
        let spots = place(&[Wanted { at: Pos2::new(2.0, 10.0), ..wanted(0.0, true) }], area, Vec::new());
        assert!(area.contains_rect(spots[0].unwrap()));
    }
}
