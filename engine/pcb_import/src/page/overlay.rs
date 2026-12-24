//! What the impedance profile adds to the board, in 2D and in 3D: the sections of the trace, the selected
//! cut, and the region that each via's model stands for.
//!
//! @design(trace_impedance)

use std::collections::BTreeSet;

use egui::{Color32, Mesh, Painter, Pos2, Shape, Stroke};

use super::{
    PcbImportPage,
    draw::{BoardColors, around},
    impedance::{Picked, SolvedProfile},
    labels::PinName,
    timeline::{Stop, bar_color},
};
use crate::{DrillHole, PcbBoard, PlaneGapResult, TraceSegment, ViaJumpResult, geometry::hypot2, preview3d::Volume};

/// Opacity of the paths of the traces that aren't the chosen one.
const OTHER_PATH: f32 = 0.25;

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
    pub(super) fn project_all(&self, points: &[[f64; 2]], z: f64) -> Option<Vec<Pos2>> {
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

/// The middle of `via` in all three directions, where its point on the path is.
pub(super) fn via_middle(solved: &SolvedProfile, via: &ViaJumpResult) -> [f64; 3] {
    let [low, high] = via_z_m(&solved.board, via);
    [via.center[0], via.center[1], 0.5 * (low + high)]
}

/// A place on the path, with the points that the line goes through there.
struct PathStop {
    picked: Picked,
    points: Vec<[f64; 3]>,
    /// Where the stretch that it stands for ends, in distance from port 1 (metres).
    end_m: f64,
}

/// The path from port 1 to port 2 as one line: through each cross-section, and down each via.
fn path_stops(solved: &SolvedProfile) -> Vec<PathStop> {
    let results = &solved.results;
    let stop = |stop: &Stop| {
        let points = match stop.picked {
            Picked::Slice(i) => {
                let s = &results.samples[i];
                vec![[s.pos[0], s.pos[1], trace_z_m(solved, s.layer)]]
            }
            Picked::Via(i) => {
                let via = &results.via_jumps[i];
                let middle = via_middle(solved, via);
                let at = |layer: usize| [middle[0], middle[1], trace_z_m(solved, layer)];
                vec![at(via.entry_layer), middle, at(via.exit_layer)]
            }
            Picked::ViaPart(..) => return None,
        };
        Some(PathStop { picked: stop.picked, points, end_m: stop.range_m[1] })
    };
    solved.stops.iter().filter_map(stop).collect()
}

/// [`path_stops`] as straight lines, each with the place whose colour it has.
fn path_lines(solved: &SolvedProfile) -> Vec<(Picked, [[f64; 3]; 2])> {
    let stops = path_stops(solved);
    let mut lines = Vec::new();
    for (i, stop) in stops.iter().enumerate() {
        lines.extend(stop.points.windows(2).map(|p| (stop.picked, [p[0], p[1]])));
        let Some(next) = stops.get(i + 1) else { continue };
        let (Some(&from), Some(&to)) = (stop.points.last(), next.points.first()) else { continue };
        match (stop.picked, next.picked) {
            (Picked::Slice(a), Picked::Slice(b)) => {
                // The colour changes where the cross-section does
                let [a, b] = [a, b].map(|i| solved.results.samples[i].distance_m);
                let t = ((stop.end_m - a) / (b - a).max(1e-9)).clamp(0.0, 1.0);
                let edge = [0, 1, 2].map(|k| from[k] + t * (to[k] - from[k]));
                lines.extend([(stop.picked, [from, edge]), (next.picked, [edge, to])]);
            }
            // The trace goes on up to the via
            (Picked::Slice(_), _) => lines.push((stop.picked, [from, to])),
            _ => lines.push((next.picked, [from, to])),
        }
    }
    lines
}

/// The height that a trace on stackup row `layer` is drawn at.
pub(super) fn trace_z_m(solved: &SolvedProfile, layer: usize) -> f64 {
    layer_z_m(&solved.board, layer)
}

fn layer_z_m(board: &PcbBoard, layer: usize) -> f64 {
    let spans = board.stackup.z_spans_from_bottom();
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

/// How a gap in a plane is drawn.
pub(super) struct GapShape {
    /// Rectangles that fill it: lowest and highest corner (metres).
    strips: Vec<[[f64; 2]; 2]>,
    /// The lines around it.
    edges: Vec<[[f64; 2]; 2]>,
}

impl GapShape {
    pub(super) fn new(gap: &PlaneGapResult) -> Self {
        let Some(&first) = gap.cells.first() else {
            return Self { strips: Vec::new(), edges: Vec::new() };
        };
        let side = gap.cell_m;
        let index = |p: &[f64; 2]| [0, 1].map(|i| ((p[i] - first[i]) / side).round() as i32);
        // Its lowest corner
        let corner = |c: [i32; 2]| [0, 1].map(|i| first[i] + (f64::from(c[i]) - 0.5) * side);
        let cells: BTreeSet<[i32; 2]> = gap.cells.iter().map(index).collect();
        let mut out = Self { strips: Vec::new(), edges: Vec::new() };
        // Cells that go on along y, which the set is sorted by within each x
        for &[x, y] in cells.iter().filter(|[x, y]| !cells.contains(&[*x, y - 1])) {
            let end = (y..).find(|&y| !cells.contains(&[x, y])).unwrap_or(y);
            out.strips.push([corner([x, y]), corner([x + 1, end])]);
        }
        // Edges between a cell and what isn't one, as long as they go on
        for axis in 0..2 {
            for side in [0, 1] {
                let step = |c: [i32; 2], axis: usize, by: i32| {
                    let mut c = c;
                    c[axis] += by;
                    c
                };
                let is_edge = |c: [i32; 2]| cells.contains(&c) && !cells.contains(&step(c, axis, 2 * side - 1));
                for &c in cells.iter().filter(|&&c| is_edge(c) && !is_edge(step(c, 1 - axis, -1))) {
                    let from = step(c, axis, side);
                    let length = (1..).find(|&n| !is_edge(step(c, 1 - axis, n))).unwrap_or(1);
                    out.edges.push([corner(from), corner(step(from, 1 - axis, length))]);
                }
            }
        }
        out
    }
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
        let [r, g, b, _] = self.section_color(colors, solved).to_array().map(|c| f32::from(c) / 255.0);
        for drill in self.section_vias(solved) {
            let spans = solved.board.stackup.z_spans_from_bottom();
            let (first, last) = (drill.start_layer.min(drill.end_layer), drill.start_layer.max(drill.end_layer));
            volumes.push(Volume {
                // Around the faint barrel
                outline: around(&[drill.center], 0.5 * drill.drill_diameter_m + VOLUME_MARGIN_M),
                z_m: [spans[last].0 - VOLUME_MARGIN_M, spans[first].1 + VOLUME_MARGIN_M],
                color: [r, g, b, 0.7],
            });
        }
        volumes
    }

    /// The colour that the selected place has on the timeline.
    fn section_color(&self, colors: &BoardColors, solved: &SolvedProfile) -> Color32 {
        bar_color(colors, &solved.results, self.selected(), 0.01 * self.tolerance_pct)
    }

    /// Vias of other nets that the selected place was calculated with: the return vias of a via, and those
    /// beside a gap in a plane. A cross-section has none.
    fn section_vias<'a>(&self, solved: &'a SolvedProfile) -> Vec<&'a DrillHole> {
        let results = &solved.results;
        let centers: &[[f64; 2]] = match self.selected() {
            Picked::Slice(i) => results.gap_at(i).map_or(&[], |gap| &results.plane_gaps[gap].ground_vias),
            Picked::Via(i) | Picked::ViaPart(i, _) => &results.via_jumps[i].return_vias,
        };
        let drill_at = |&[x, y]: &[f64; 2]| {
            let mut drills = solved.board.drills.iter();
            drills.find(|d| hypot2(d.center[0] - x, d.center[1] - y) < 1e-6)
        };
        centers.iter().filter_map(drill_at).collect()
    }

    fn draw_section_vias(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>, solved: &SolvedProfile) {
        // The mesh has them in 3D
        if view.is_3d {
            return;
        }
        let color = self.section_color(colors, solved);
        for drill in self.section_vias(solved) {
            if let Some(center) = (view.project)([drill.center[0], drill.center[1], 0.0]) {
                let radius = (0.5 * drill.drill_diameter_m * view.pixels_per_m) as f32 + 5.0;
                painter.circle(center, radius, color.gamma_multiply(0.35), Stroke::new(2.0, color));
            }
        }
    }

    /// `pins` are the names of the pins on the trace.
    pub(super) fn draw_profile(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        pins: Vec<PinName>,
    ) {
        for (_, other) in self.profiles.others() {
            self.draw_path(painter, colors, view, other, OTHER_PATH);
        }
        if let Some(running) = &self.running
            && running.inputs.nets == self.profile_inputs().nets
            && let Some(partial) = running.partial()
        {
            draw_waiting(painter, colors, view, partial);
        }
        let Some(solved) = self.solved() else {
            self.draw_labels(painter, colors, view, pins);
            return;
        };
        for (i, via) in solved.results.via_jumps.iter().enumerate() {
            self.draw_via(painter, colors, view, solved, via, self.selected_via == Some(i));
        }
        self.draw_section_vias(painter, colors, view, solved);
        self.draw_gaps(painter, colors, view, solved);
        self.draw_sections(painter, colors, view, solved);
        self.draw_selected_cut(painter, colors, view, solved);
        self.draw_labels(painter, colors, view, pins);
    }

    /// The gaps in the planes that the return current goes round, on their layers.
    fn draw_gaps(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>, solved: &SolvedProfile) {
        let selected = solved.results.gap_at(self.selected_slice_idx).filter(|_| self.selected_via.is_none());
        for (i, (gap, shape)) in solved.results.plane_gaps.iter().zip(&solved.gaps).enumerate() {
            let z = trace_z_m(solved, gap.layer);
            let (fill, width) = if selected == Some(i) { (0.4, 3.0) } else { (0.18, 1.5) };
            let fill = colors.plane_gap.gamma_multiply(fill);
            // One mesh, since polygons have soft edges that would show between the strips
            let mut mesh = Mesh::default();
            for &[min, max] in &shape.strips {
                let corners = [min, [max[0], min[1]], max, [min[0], max[1]]];
                if let Some(points) = view.project_all(&corners, z) {
                    let first = mesh.vertices.len() as u32;
                    points.into_iter().for_each(|point| mesh.colored_vertex(point, fill));
                    mesh.add_triangle(first, first + 1, first + 2);
                    mesh.add_triangle(first, first + 2, first + 3);
                }
            }
            painter.add(mesh);
            for edge in &shape.edges {
                if let Some(points) = view.project_all(edge, z) {
                    painter.line_segment([points[0], points[1]], Stroke::new(width, colors.plane_gap));
                }
            }
        }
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
        for (picked, line) in path_lines(solved) {
            let color = bar_color(colors, &solved.results, picked, 0.01 * self.tolerance_pct).gamma_multiply(alpha);
            if let [Some(from), Some(to)] = line.map(view.project) {
                painter.line_segment([from, to], Stroke::new(2.0, color));
            }
        }
    }

    /// The path, with a dot at each cross-section and in the middle of each via.
    fn draw_sections(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        solved: &SolvedProfile,
    ) {
        self.draw_path(painter, colors, view, solved, 1.0);
        let selected = match self.selected() {
            Picked::ViaPart(via, _) => Picked::Via(via),
            picked => picked,
        };
        for (picked, at) in dots(solved) {
            let Some(at) = (view.project)(at) else {
                continue;
            };
            let color = bar_color(colors, &solved.results, picked, 0.01 * self.tolerance_pct);
            painter.circle_filled(at, if picked == selected { 5.0 } else { 3.0 }, color);
            if picked == selected {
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
        let half_width = s.half_width_m;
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
            let (picked, distance) = if other.is_none() {
                pick(profile, view, pos)
            } else {
                // Its vias and gaps aren't drawn
                nearest_dot(profile, view, pos).filter(|(_, d)| *d < NEAR_DOT)
            }?;
            Some((PickedOnBoard { other, picked }, distance))
        });
        // The one that is shown, if several are as near
        hits.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(hit, _)| hit)
    }

    /// Selects what was clicked. If that is nothing, all labels show again, and what a search has highlighted
    /// is cleared.
    pub(super) fn select_on_board(&mut self, hit: Option<PickedOnBoard>) {
        self.clear_highlight();
        let Some(hit) = hit else {
            self.is_focused = false;
            return;
        };
        if let Some(index) = hit.other {
            self.show_profile(index);
        }
        self.select(hit.picked);
    }
}

/// Of the square around a pad, branch or gap that isn't solved yet (points).
const BESIDE_SIZE: f32 = 13.0;

/// The rest of a path that is being solved, in grey: its line, a dot for each cut, the region of each via, and a
/// square for each pad, branch and gap.
fn draw_waiting(painter: &Painter, colors: &BoardColors, view: &BoardView<'_>, partial: &SolvedProfile) {
    let grey = colors.text_muted;
    let z = |layer: usize| layer_z_m(&partial.board, layer);
    // On from what is solved
    let mut line: Vec<[f64; 3]> = path_stops(partial).last().and_then(|stop| stop.points.last().copied()).into_iter().collect();
    let mut dots = Vec::new();
    for stop in &partial.waiting {
        match stop {
            TraceSegment::CrossSection(cut) => {
                line.push([cut.pos[0], cut.pos[1], z(cut.layer)]);
                dots.extend(line.last().copied());
            }
            TraceSegment::ViaJump(via) => {
                let [entry, exit] = [z(via.entry_layer), z(via.exit_layer)];
                let [x, y] = via.center;
                dots.push([x, y, 0.5 * (entry + exit)]);
                line.extend([[x, y, entry], [x, y, exit]]);
                let outline = around(&via.barrels, via.zone_radius_m);
                for z in [entry, exit] {
                    if let Some(points) = view.project_all(&outline, z) {
                        painter.add(Shape::closed_line(points, Stroke::new(1.5, grey)));
                    }
                }
            }
        }
    }
    for pair in line.windows(2) {
        if let (Some(from), Some(to)) = ((view.project)(pair[0]), (view.project)(pair[1])) {
            painter.line_segment([from, to], Stroke::new(1.5, grey));
        }
    }
    for at in dots.into_iter().filter_map(view.project) {
        painter.circle_filled(at, 3.0, grey);
    }
    // Over the path, which can be solved before them
    for (beside, _) in partial.beside.iter().filter(|(_, is_solved)| !is_solved) {
        if let Some(at) = (view.project)([beside.at[0], beside.at[1], z(beside.layer)]) {
            let square = egui::Rect::from_center_size(at, egui::Vec2::splat(BESIDE_SIZE));
            painter.rect_stroke(square, 0, Stroke::new(1.5, grey), egui::StrokeKind::Middle);
        }
    }
}

/// The point of each cross-section and via.
fn dots(solved: &SolvedProfile) -> impl Iterator<Item = (Picked, [f64; 3])> {
    let samples = solved.results.samples.iter().enumerate();
    let samples = samples.map(|(i, s)| (Picked::Slice(i), [s.pos[0], s.pos[1], trace_z_m(solved, s.layer)]));
    let vias = solved.results.via_jumps.iter().enumerate();
    samples.chain(vias.map(|(i, via)| (Picked::Via(i), via_middle(solved, via))))
}

/// The one closest to `pos`, and how far it is from it (points).
fn nearest_dot(solved: &SolvedProfile, view: &BoardView<'_>, pos: Pos2) -> Option<(Picked, f32)> {
    dots(solved)
        .filter_map(|(picked, at)| Some((picked, (view.project)(at)?.distance(pos))))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// A click within this of a dot selects it if nothing else is there (points).
const NEAR_DOT: f32 = 24.0;

/// The cross-section or via of a trace that a click at `pos` is on, and how far it is from it (points).
fn pick(solved: &SolvedProfile, view: &BoardView<'_>, pos: Pos2) -> Option<(Picked, f32)> {
    /// A click this near to a dot is meant for it, also where a via's region is in front of it.
    const ON_DOT: f32 = 8.0;
    let nearest = nearest_dot(solved, view, pos);
    let dot_within = |reach: f32| nearest.filter(|(_, d)| *d < reach);
    let is_on_via = |via: &ViaJumpResult| {
        let outline = around(&via.barrels, via.zone_radius_m);
        via_parts(&solved.board, via).iter().any(|part| {
            let [low, high] = part.z.map(|z| view.project_all(&outline, z).unwrap_or_default());
            is_among(&[low, high].concat(), pos)
        })
    };
    let via = || solved.results.via_jumps.iter().position(is_on_via).map(|i| (Picked::Via(i), ON_DOT));
    // A gap is selected by a cross-section over it
    let gap = || {
        let mut gaps = solved.results.plane_gaps.iter().zip(&solved.gaps).enumerate();
        let (index, _) = gaps.find(|(_, (gap, shape))| {
            let z = trace_z_m(solved, gap.layer);
            shape.strips.iter().any(|&[min, max]| {
                let corners = [min, [max[0], min[1]], max, [min[0], max[1]]];
                view.project_all(&corners, z).is_some_and(|points| is_among(&points, pos))
            })
        })?;
        let over: Vec<usize> =
            (0..solved.results.samples.len()).filter(|&i| solved.results.gap_at(i) == Some(index)).collect();
        over.get(over.len() / 2).map(|&i| (Picked::Slice(i), ON_DOT))
    };
    dot_within(ON_DOT).or_else(via).or_else(|| dot_within(NEAR_DOT)).or_else(gap)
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

    /// An L of three squares has two strips and six edges.
    #[test]
    fn a_gap_is_drawn_with_as_few_lines_as_it_has() {
        let gap = PlaneGapResult {
            layer: 2,
            range_m: [0.0, 1.0],
            at: [0.0; 2],
            z0_ohms: 100.0,
            inductance_h: 1.0e-9,
            ground_vias: Vec::new(),
            cells: vec![[0.5, 0.5], [0.5, 1.5], [1.5, 0.5]],
            cell_m: 1.0,
        };
        let shape = GapShape::new(&gap);
        assert_eq!(shape.strips, [[[0.0, 0.0], [1.0, 2.0]], [[1.0, 0.0], [2.0, 1.0]]]);
        assert_eq!(shape.edges.len(), 6, "{:?}", shape.edges);
        let around: f64 = shape.edges.iter().map(|[a, b]| hypot2(b[0] - a[0], b[1] - a[1])).sum();
        assert!((around - 8.0).abs() < 1e-9);
    }

    /// Beside the trace, a click in the gap still selects it. On the board next to it, it selects nothing.
    #[test]
    fn a_click_in_a_gap_selects_a_cut_over_it() {
        let board = job_pool::Shared::new(PcbBoard::demo_4layer_single_ended());
        let config = CrossSectionConfig::default();
        let results = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        let inputs = crate::page::impedance::ProfileInputs { nets: vec!["SIG1".into()], config };
        let solved = SolvedProfile::new(inputs, board, None, results);
        // Its path is one line, which goes through the middle of the via
        let lines = path_lines(&solved);
        assert!(lines.windows(2).all(|pair| pair[0].1[1] == pair[1].1[0]));
        let middle = via_middle(&solved, &solved.results.via_jumps[0]);
        assert!(lines.iter().any(|(picked, line)| *picked == Picked::Via(0) && line[1] == middle));

        let pixels_per_m = 100.0e3;
        let project = |[x, y, _]: [f64; 3]| Some(Pos2::new((x * pixels_per_m) as f32, (y * pixels_per_m) as f32));
        let view = BoardView { project: &project, pixels_per_m, is_3d: false };
        let [x, y] = solved.results.plane_gaps[0].at;
        let click = |dx: f64| pick(&solved, &view, project([x + dx, y + 1.5e-3, 0.0]).unwrap());
        let Some((Picked::Slice(i), _)) = click(0.0) else { panic!("nothing is selected") };
        assert_eq!(solved.results.gap_at(i), Some(0));
        assert!(click(-2.0e-3).is_none());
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
