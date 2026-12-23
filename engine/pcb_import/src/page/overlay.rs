//! What the impedance profile adds to the board, in 2D and in 3D: the sections of the trace, the selected
//! cut, and the region that each via's model stands for.
//!
//! @design(trace_impedance)

use egui::{Color32, Painter, Pos2, Shape, Stroke};

use super::{
    PcbImportPage,
    draw::{BoardColors, around},
    impedance::{Picked, SolvedProfile},
};
use crate::{DrillHole, PcbBoard, ViaJumpResult, geometry::hypot2, preview3d::Volume};

/// How far a via's region sticks out of the copper that it connects, so that its top can be seen (metres).
const VOLUME_MARGIN_M: f64 = 0.03e-3;

/// A 2D or 3D view of the board.
pub(super) struct BoardView<'a> {
    /// Where `(x, y, z)` in the board is on the screen (metres, `z` from its bottom). `None` if it is behind
    /// the camera.
    pub(super) project: &'a dyn Fn([f64; 3]) -> Option<Pos2>,
    pub(super) pixels_per_m: f64,
    pub(super) is_3d: bool,
}

impl BoardView<'_> {
    /// The points at height `z`, or nothing if one of them can't be seen.
    fn project_all(&self, points: &[[f64; 2]], z: f64) -> Option<Vec<Pos2>> {
        points.iter().map(|p| (self.project)([p[0], p[1], z])).collect()
    }
}

/// What a click on the board selects.
pub(super) struct PickedOnBoard {
    /// The profile that it is of, if that isn't the one that is shown.
    other: Option<usize>,
    picked: Picked,
}

/// A part of a via between two heights (metres from the bottom of the board).
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViaPart {
    z: [f64; 2],
    is_stub: bool,
}

/// The part of `via` that connects its traces, then its stubs: what is drilled beyond them.
fn via_parts(board: &PcbBoard, via: &ViaJumpResult) -> Vec<ViaPart> {
    let spans = board.stackup.z_spans_from_bottom();
    // Rows are from the top down
    let first = via.entry_layer.min(via.exit_layer);
    let last = via.entry_layer.max(via.exit_layer);
    let (high, low) = (spans[first].1, spans[last].0);
    let mut parts = vec![ViaPart { z: [low, high], is_stub: false }];

    let rows = |d: &DrillHole| (d.start_layer.min(d.end_layer), d.start_layer.max(d.end_layer));
    let is_drill = |d: &&DrillHole| {
        let at_via = via
            .barrels
            .first()
            .is_some_and(|b| hypot2(d.center[0] - b[0], d.center[1] - b[1]) < 1e-6);
        let (start, end) = rows(d);
        at_via && start <= first && end >= last
    };
    let Some(drill) = board.drills.iter().find(is_drill) else {
        return parts;
    };
    let (start, end) = rows(drill);
    let (mut top, mut bottom) = (spans[start].1, spans[end].0);
    match drill.backdrill_to_layer {
        Some(stop) if stop >= last && stop < spans.len() => bottom = bottom.max(spans[stop].0),
        Some(stop) if stop <= first => top = top.min(spans[stop].1),
        _ => {}
    }
    for z in [[high, top], [bottom, low]] {
        if z[1] - z[0] > 1e-6 {
            parts.push(ViaPart { z, is_stub: true });
        }
    }
    parts
}

/// The heights that `via` connects its traces between.
pub(super) fn via_z_m(board: &PcbBoard, via: &ViaJumpResult) -> [f64; 2] {
    via_parts(board, via)[0].z
}

/// The height that a trace on stackup row `layer` is drawn at.
pub(super) fn trace_z_m(solved: &SolvedProfile, layer: usize) -> f64 {
    let spans = solved.board.stackup.z_spans_from_bottom();
    spans.get(layer).map_or(0.0, |(low, high)| 0.5 * (low + high))
}

/// Whether `pos` is inside the convex outline around `points`: seen from there, they are on all sides.
fn is_among(points: &[Pos2], pos: Pos2) -> bool {
    let mut angles: Vec<f32> = points.iter().map(|&p| (p - pos).angle()).collect();
    angles.sort_by(f32::total_cmp);
    let (Some(first), Some(last)) = (angles.first(), angles.last()) else {
        return false;
    };
    let around_the_back = first + std::f32::consts::TAU - last;
    let widest = angles.windows(2).map(|w| w[1] - w[0]).fold(around_the_back, f32::max);
    widest < std::f32::consts::PI
}

impl PcbImportPage {
    /// The regions of the vias for the 3D view.
    pub(super) fn via_volumes(&self, colors: &BoardColors) -> Vec<Volume> {
        let Some(solved) = self.solved() else {
            return Vec::new();
        };
        let mut volumes = Vec::new();
        for (i, via) in solved.results.via_jumps.iter().enumerate() {
            let alpha = if self.selected_via == Some(i) { 0.55 } else { 0.32 };
            for part in via_parts(&solved.board, via) {
                let color = if part.is_stub { colors.stub } else { colors.via_jump };
                let [r, g, b, _] = color.to_array().map(|c| f32::from(c) / 255.0);
                let [low, high] = part.z;
                let margin = if part.is_stub { 0.0 } else { VOLUME_MARGIN_M };
                volumes.push(Volume {
                    outline: around(&via.barrels, via.zone_radius_m),
                    z_m: [low - margin, high + margin],
                    color: [r, g, b, alpha],
                });
            }
        }
        volumes
    }

    pub(super) fn draw_profile(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>) {
        for (_, other) in self.profiles.others() {
            self.draw_other(painter, colors, view, other);
        }
        let Some(solved) = self.solved() else {
            return;
        };
        for (i, via) in solved.results.via_jumps.iter().enumerate() {
            self.draw_via(painter, colors, view, solved, via, self.selected_via == Some(i));
        }
        self.draw_sections(painter, colors, view, solved);
        self.draw_selected_cut(painter, colors, view, solved);
        self.draw_impedance_labels(painter, colors, view, painter.clip_rect().shrink(4.0));
    }

    fn draw_via(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        solved: &SolvedProfile,
        via: &ViaJumpResult,
        is_selected: bool,
    ) {
        let (fill, width) = if is_selected { (0.4, 3.0) } else { (0.18, 1.5) };
        let outline = around(&via.barrels, via.zone_radius_m);
        let parts = via_parts(&solved.board, via);
        let ring = Stroke::new(1.5, colors.via_jump);
        if view.is_3d {
            // The mesh has the volume itself
            for part in &parts {
                let color = if part.is_stub { colors.stub } else { colors.via_jump };
                let [Some(low), Some(high)] = part.z.map(|z| view.project_all(&outline, z)) else {
                    continue;
                };
                // Upright edges, so that the two ends belong together where copper hides the volume
                for (&a, &b) in low.iter().zip(&high).step_by(outline.len().div_ceil(4).max(1)) {
                    painter.line_segment([a, b], Stroke::new(1.0, color));
                }
                for points in [low, high] {
                    painter.add(Shape::closed_line(points, Stroke::new(width - 0.5, color)));
                }
            }
        } else if let Some(points) = view.project_all(&outline, 0.0) {
            // Everything in here is in the via's own model, up to its antipads
            let stroke = Stroke::new(width, colors.via_jump);
            painter.add(Shape::convex_polygon(points, colors.via_jump.gamma_multiply(fill), stroke));
        }

        let top = solved.board.stackup.total_thickness_m();
        for &[x, y] in &via.return_vias {
            let is_same = |d: &&DrillHole| hypot2(d.center[0] - x, d.center[1] - y) < 1e-6;
            let drill = solved.board.drills.iter().find(is_same);
            let drill_m = drill.map_or(0.3e-3, |d| d.drill_diameter_m);
            if let Some(center) = (view.project)([x, y, top]) {
                let radius = (0.5 * drill_m * view.pixels_per_m) as f32 + 6.0;
                painter.circle_stroke(center, radius, ring);
            }
        }
    }

    /// A trace that isn't the one in the panels: its path and vias, without anything to select in them.
    fn draw_other(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        solved: &SolvedProfile,
    ) {
        let alpha = if self.is_outdated(solved) { 0.4 } else { 1.0 };
        let stroke = Stroke::new(1.0, colors.via_jump.gamma_multiply(alpha));
        for via in &solved.results.via_jumps {
            let outline = around(&via.barrels, via.zone_radius_m);
            for z in via_z_m(&solved.board, via) {
                if let Some(points) = view.project_all(&outline, z) {
                    painter.add(Shape::closed_line(points, stroke));
                }
            }
        }
        self.draw_path(painter, colors, view, solved, alpha);
    }

    /// The path in the colour of its impedance.
    fn draw_path(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        solved: &SolvedProfile,
        alpha: f32,
    ) {
        let res = &solved.results;
        let ranges = res.sample_ranges_m();
        let color = |z: f64| -> Color32 {
            colors.impedance(z, res.target_z0_ohms, 0.01 * self.tolerance_pct).gamma_multiply(alpha)
        };
        let project = |i: usize, p: [f64; 2]| {
            (view.project)([p[0], p[1], trace_z_m(solved, res.samples[i].layer)])
        };
        for (i, pair) in res.samples.windows(2).enumerate() {
            let (a, b) = (&pair[0], &pair[1]);
            // A via is between them
            if a.layer != b.layer || (ranges[i][1] - ranges[i + 1][0]).abs() > 1e-9 {
                continue;
            }
            // The colour changes where the cross-section does
            let t = (ranges[i][1] - a.distance_m) / (b.distance_m - a.distance_m).max(1e-9);
            let t = t.clamp(0.0, 1.0);
            let edge = [0, 1].map(|k| a.pos[k] + t * (b.pos[k] - a.pos[k]));
            for (from, to, z) in
                [(a.pos, edge, a.primary_z_ohms()), (edge, b.pos, b.primary_z_ohms())]
            {
                if let (Some(from), Some(to)) = (project(i, from), project(i, to)) {
                    painter.line_segment([from, to], Stroke::new(2.0, color(z)));
                }
            }
        }
    }

    /// The path, with a dot at each cross-section.
    fn draw_sections(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        solved: &SolvedProfile,
    ) {
        self.draw_path(painter, colors, view, solved, 1.0);
        let res = &solved.results;
        for (i, s) in res.samples.iter().enumerate() {
            let is_selected = self.selected_via.is_none() && i == self.selected_slice_idx;
            let Some(at) = (view.project)([s.pos[0], s.pos[1], trace_z_m(solved, s.layer)]) else {
                continue;
            };
            let color = colors.impedance(s.primary_z_ohms(), res.target_z0_ohms, 0.01 * self.tolerance_pct);
            painter.circle_filled(at, if is_selected { 5.0 } else { 3.0 }, color);
            if is_selected {
                painter.circle_stroke(at, 7.0, Stroke::new(1.5, colors.text));
            }
        }
    }

    /// A line across the board, or a pane through it in 3D.
    fn draw_selected_cut(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        solved: &SolvedProfile,
    ) {
        let Some(s) = solved.results.samples.get(self.selected_slice_idx) else {
            return;
        };
        if self.selected_via.is_some() {
            return;
        }
        let half_width = solved.inputs.config.half_width_m;
        let [a, b] = [-half_width, half_width]
            .map(|u| [s.pos[0] + u * s.cut_dir[0], s.pos[1] + u * s.cut_dir[1]]);
        let stroke = Stroke::new(1.5, colors.measure);
        if view.is_3d {
            let top = solved.board.stackup.total_thickness_m();
            let corners = [(a, 0.0), (b, 0.0), (b, top), (a, top)];
            let corners = corners.into_iter().map(|(p, z)| (view.project)([p[0], p[1], z]));
            if let Some(points) = corners.collect::<Option<Vec<Pos2>>>() {
                painter.add(Shape::convex_polygon(points, colors.measure.gamma_multiply(0.12), stroke));
            }
        } else if let Some(points) = view.project_all(&[a, b], 0.0) {
            painter.line_segment([points[0], points[1]], stroke);
        }
    }

    /// The cross-section or via that a click at `pos` is on, of any trace that has a profile.
    pub(super) fn pick_on_profiles(&self, view: &BoardView<'_>, pos: Pos2) -> Option<PickedOnBoard> {
        let shown = self.solved().map(|p| (None, p));
        let others = self.profiles.others().map(|(i, p)| (Some(i), p));
        let hits = shown.into_iter().chain(others).filter_map(|(other, profile)| {
            let (picked, distance) = pick(profile, view, pos)?;
            Some((PickedOnBoard { other, picked }, distance))
        });
        // The one that is shown, if several are as near
        hits.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(hit, _)| hit)
    }

    /// Selects what was clicked, or clears what a search has highlighted if that is nothing.
    pub(super) fn select_on_board(&mut self, hit: Option<PickedOnBoard>) {
        self.clear_highlight();
        let Some(hit) = hit else {
            return;
        };
        if let Some(index) = hit.other {
            self.show_profile(index);
        }
        self.select(hit.picked);
    }
}

/// The cross-section or via of a trace that a click at `pos` is on, and how far it is from it (points).
fn pick(solved: &SolvedProfile, view: &BoardView<'_>, pos: Pos2) -> Option<(Picked, f32)> {
    /// A click this near to a dot is meant for it, also where a via's region is in front of it.
    const ON_DOT: f32 = 8.0;
    const NEAR_DOT: f32 = 24.0;
    let samples = solved.results.samples.iter().enumerate();
    let nearest = samples
        .filter_map(|(i, s)| {
            let at = (view.project)([s.pos[0], s.pos[1], trace_z_m(solved, s.layer)])?;
            Some((i, at.distance(pos)))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    let dot_within =
        |reach: f32| nearest.filter(|(_, d)| *d < reach).map(|(i, d)| (Picked::Slice(i), d));
    let is_on_via = |via: &ViaJumpResult| {
        let outline = around(&via.barrels, via.zone_radius_m);
        via_parts(&solved.board, via).iter().any(|part| {
            let [low, high] = part.z.map(|z| view.project_all(&outline, z).unwrap_or_default());
            is_among(&[low, high].concat(), pos)
        })
    };
    let via = || solved.results.via_jumps.iter().position(is_on_via).map(|i| (Picked::Via(i), ON_DOT));
    dot_within(ON_DOT).or_else(via).or_else(|| dot_within(NEAR_DOT))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CrossSectionConfig, analyze_trace_single_ended};

    #[test]
    fn a_click_is_inside_an_outline_or_not() {
        let square = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0]].map(Pos2::from);
        assert!(is_among(&square, Pos2::new(1.5, 0.5)));
        assert!(!is_among(&square, Pos2::new(3.0, 1.0)));
        assert!(!is_among(&[], Pos2::ZERO));
    }

    /// The stub is what the drill leaves beyond the traces, and a backdrill takes it away.
    #[test]
    fn a_via_shows_the_stub_that_is_drilled() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let results = analyze_trace_single_ended(&board, "SIG1", &cfg).unwrap();
        let mut via = results.via_jumps[0].clone();
        let whole = via_parts(&board, &via);
        assert_eq!(whole.len(), 1, "it goes from the top to the bottom: {whole:?}");

        // To the first inner layer instead
        let copper: Vec<usize> =
            (0..board.stackup.layers.len()).filter(|&i| board.stackup.layers[i].is_copper()).collect();
        (via.entry_layer, via.exit_layer) = (copper[0], copper[1]);
        let parts = via_parts(&board, &via);
        assert_eq!(parts.iter().map(|p| p.is_stub).collect::<Vec<_>>(), [false, true]);
        assert_eq!(parts[1].z, [whole[0].z[0], parts[0].z[0]]);

        for drill in &mut board.drills {
            drill.backdrill_to_layer = Some(copper[1]);
        }
        assert_eq!(via_parts(&board, &via).len(), 1, "it is drilled out");
    }
}
