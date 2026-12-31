//! The elements of the board, drawn over it: what `pcb_features` found, and which one a click means.
//!
//! @design(pcb_visualisation)

use egui::{Color32, Mesh, Painter, Pos2, Rect, Shape, Stroke};
use job_pool::{Job, JobContext, JobError, JobHandle, Priority, Shared, submit_with};
use serde::{Deserialize, Serialize};

use super::{
    PageSubTab, PcbImportPage,
    draw::{BoardColors, around},
    levels::draw_near_miss,
    overlay::BoardView,
    patterns::PatternView,
    route::RouteView,
    search::Bounds,
    structures::StructureView,
};
use crate::{
    highlight::{FADED, Highlight},
    preview3d::{CachedPolygon, Preview3dFrame},
};
use pcb_features::{AreaKind, ElementId, Elements, openings::outlines_of};
use pcb_import::{CopperShape, PcbBoard};

/// Which of the levels that a board is read in is on the board. See `web_app/docs/todo/board_features.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Level {
    #[default]
    Board,
    Elements,
    Patterns,
    Route,
    Structures,
}

/// What can be shown and hidden, in the order of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    Opening,
    Plane,
    Pour,
    Via,
    Trace,
    Pad,
    OtherCopper,
}

impl Kind {
    pub(super) const ALL: [Self; 7] =
        [Self::Opening, Self::Plane, Self::Pour, Self::Via, Self::Trace, Self::Pad, Self::OtherCopper];

    /// One of them, and many.
    pub(super) fn names(self) -> [&'static str; 2] {
        match self {
            Self::Opening => ["Opening", "Openings"],
            Self::Plane => ["Plane", "Planes"],
            Self::Pour => ["Pour", "Pours"],
            Self::Via => ["Via", "Vias"],
            Self::Trace => ["Trace Segment", "Trace Segments"],
            Self::Pad => ["Pad", "Pads"],
            Self::OtherCopper => ["Other Copper", "Other Copper"],
        }
    }

    pub(super) fn help(self) -> &'static str {
        match self {
            Self::Opening => "Where the planes of a layer have no copper, with plane all around: an antipad, a slot or a hole of a hatch",
            Self::Plane => "All pours of one net on one layer, if they are large enough to carry a return current",
            Self::Pour => "Filled areas of any size. The large ones are part of a plane, and look like it while planes are shown",
            Self::Via => "Plated holes, also those of pins",
            Self::Trace => "Straight pieces of the traces. An arc is many of them",
            Self::Pad => "The pads of parts, vias and holes",
            Self::OtherCopper => "Teardrops, and copper that says nothing about itself",
        }
    }

    pub(super) fn color(self, colors: &BoardColors) -> Color32 {
        colors.elements[self as usize]
    }
}

/// An element as it is drawn.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Drawn {
    id: ElementId,
    /// Stackup rows that it is drawn on.
    layers: Vec<usize>,
    /// Its outlines, and the holes in it (metres).
    rings: Vec<Vec<[f64; 2]>>,
    fill: CachedPolygon,
    /// A fill with fewer corners, and the radius of the round parts (metres).
    coarse: Option<(CachedPolygon, f64)>,
    bounds: Bounds,
    /// Of a pour that is part of a plane.
    is_in_plane: bool,
    /// Of a trace, which is drawn at least as a thin line.
    middle: Option<[[f64; 2]; 2]>,
}

impl Drawn {
    fn new(id: ElementId, layers: Vec<usize>, pieces: Vec<Vec<Vec<[f64; 2]>>>) -> Self {
        let mut fill = CachedPolygon::default();
        for piece in &pieces {
            let Some((outline, holes)) = piece.split_first() else { continue };
            let part = CachedPolygon::of_polygon(outline, holes);
            let first = fill.verts.len();
            fill.verts.extend(part.verts);
            fill.tris.extend(part.tris.into_iter().map(|tri| tri.map(|i| i + first)));
        }
        let rings: Vec<_> = pieces.into_iter().flatten().collect();
        let empty = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let bounds = rings.iter().flatten().fold(empty, |(min, max), p| {
            ([0, 1].map(|i| min[i].min(p[i])), [0, 1].map(|i| max[i].max(p[i])))
        });
        Self { id, layers, rings, fill, coarse: None, bounds, is_in_plane: false, middle: None }
    }

    /// One with round parts of `radius_m` and no notches. There are thousands on a board, and most are small in the view.
    fn round(id: ElementId, layers: Vec<usize>, outline: Vec<[f64; 2]>, radius_m: f64) -> Self {
        let verts: Vec<_> = outline.iter().copied().step_by(4).collect();
        let tris = (2..verts.len()).map(|i| [0, i - 1, i]).collect();
        let coarse = Some((CachedPolygon { verts, tris }, radius_m));
        Self { coarse, ..Self::new(id, layers, vec![vec![outline]]) }
    }
}

/// The elements of a board, ready to be drawn.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Found {
    pub(super) elements: Elements,
    /// From the largest kind to the smallest, so that a trace is over a plane.
    drawn: Vec<Drawn>,
}

impl Found {
    pub(super) fn new(board: &PcbBoard) -> Self {
        let elements = Elements::find(board);
        scope::scope!("outline the elements");
        let mut drawn = Vec::new();
        for (i, plane) in elements.planes.iter().enumerate() {
            let pieces = plane.pieces.iter().map(rings_of).collect();
            drawn.push(Drawn::new(ElementId::Plane(i), vec![plane.layer], pieces));
        }
        let areas = |is_wanted: fn(&AreaKind) -> bool| {
            let areas = elements.areas.iter().enumerate().filter(move |(_, area)| is_wanted(&area.kind));
            areas.map(|(i, area)| {
                let (id, layers, mut pieces) = (ElementId::Area(i), vec![area.layer], outlines_of(&area.shape));
                if matches!(area.shape, CopperShape::Polygon { .. } | CopperShape::Arc { .. }) || pieces.len() != 1 {
                    return Drawn::new(id, layers, pieces);
                }
                let (min, max) = area.shape.aabb();
                Drawn::round(id, layers, pieces.remove(0).remove(0), 0.5 * (max[0] - min[0]).min(max[1] - min[1]))
            })
        };
        drawn.extend(areas(|kind| *kind == AreaKind::Pour).map(|mut pour| {
            pour.is_in_plane = !elements.made_of(pour.id).is_empty();
            pour
        }));
        for (i, opening) in elements.openings.iter().enumerate() {
            drawn.push(Drawn::new(ElementId::Opening(i), vec![opening.layer], vec![rings_of(&opening.region)]));
        }
        drawn.extend(areas(|kind| *kind == AreaKind::Other));
        for (i, trace) in elements.traces.iter().enumerate() {
            let outline = around(&trace.ends, 0.5 * trace.width_m);
            let mut one = Drawn::round(ElementId::Trace(i), vec![trace.layer], outline, 0.5 * trace.width_m);
            one.middle = Some(trace.ends);
            drawn.push(one);
        }
        drawn.extend(areas(|kind| matches!(kind, AreaKind::Pad { .. })));
        for (i, via) in elements.vias.iter().enumerate() {
            let hole = &via.hole;
            let outline = around(&hole.ends(), 0.5 * hole.drill_diameter_m);
            let (first, last) = (hole.start_layer.min(hole.end_layer), hole.start_layer.max(hole.end_layer));
            drawn.push(Drawn::round(ElementId::Via(i), (first..=last).collect(), outline, 0.5 * hole.drill_diameter_m));
        }
        Self { elements, drawn }
    }

    fn drawn(&self, id: ElementId) -> Option<&Drawn> {
        self.drawn.iter().find(|drawn| drawn.id == id)
    }

    /// The ends and width of `share` of a trace segment (metres). `None` if that is all of it.
    fn stroke(&self, id: ElementId, [from, to]: [f64; 2]) -> Option<([[f64; 2]; 2], f64)> {
        // All of it has round ends
        let ElementId::Trace(i) = id else { return None };
        if from < 1e-6 && to > 1.0 - 1e-6 {
            return None;
        }
        let trace = self.elements.traces.get(i)?;
        let [a, b] = trace.ends;
        Some(([from, to].map(|t| [0, 1].map(|k| a[k] + t * (b[k] - a[k]))), trace.width_m))
    }

    pub(super) fn kind(&self, id: ElementId) -> Kind {
        match id {
            ElementId::Trace(_) => Kind::Trace,
            ElementId::Via(_) => Kind::Via,
            ElementId::Plane(_) => Kind::Plane,
            ElementId::Opening(_) => Kind::Opening,
            ElementId::Area(i) => match self.elements.areas[i].kind {
                AreaKind::Pad { .. } => Kind::Pad,
                AreaKind::Pour => Kind::Pour,
                AreaKind::Other => Kind::OtherCopper,
            },
        }
    }

    pub(super) fn count(&self, kind: Kind) -> usize {
        self.drawn.iter().filter(|drawn| self.kind(drawn.id) == kind).count()
    }

    /// Whether `id` is of the nets or the part that are highlighted. An opening is of the planes around it.
    fn is_highlighted(&self, board: &PcbBoard, id: ElementId, highlight: &Highlight) -> bool {
        let feature = |layer: usize, feature: usize| {
            board.layer_by_row(layer).and_then(|on| on.features.get(feature)).is_some_and(|f| highlight.has_feature(f))
        };
        let has_net = |net: &Option<String>| highlight.has_net(net.as_deref());
        match id {
            ElementId::Trace(i) => feature(self.elements.traces[i].layer, self.elements.traces[i].feature),
            ElementId::Area(i) => feature(self.elements.areas[i].layer, self.elements.areas[i].feature),
            ElementId::Via(i) => highlight.has_drill(&self.elements.vias[i].hole),
            ElementId::Plane(i) => has_net(&self.elements.planes[i].net),
            ElementId::Opening(i) => self.elements.openings[i].nets.iter().any(has_net),
        }
    }
}

fn rings_of(region: &pcb_features::Region) -> Vec<Vec<[f64; 2]>> {
    std::iter::once(&region.outline).chain(&region.islands).cloned().collect()
}

/// Finds the elements of a board and how to draw them, which takes too long for one frame.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct FindElements {
    board: Shared<PcbBoard>,
}

impl Job for FindElements {
    const NAME: &'static str = "find the elements of a board";
    type Output = Found;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<Found, JobError<String>> {
        Ok(Found::new(&self.board))
    }
}

/// The level that is shown, and what was picked on it.
#[derive(Default)]
pub(super) struct LevelView {
    pub(super) level: Level,
    running: Option<JobHandle<FindElements>>,
    found: Option<Box<Found>>,
    pub(super) error: Option<String>,
    pub(super) hidden: Vec<Kind>,
    /// All that is under the pointer, the most likely first.
    hovered: Vec<ElementId>,
    pub(super) selected: Option<ElementId>,
    /// All that was at the place of the last click.
    pub(super) clicked: Vec<ElementId>,
    /// One of [`Elements::near_misses`].
    pub(super) near_miss: Option<usize>,
    pub(super) patterns: PatternView,
    pub(super) route: RouteView,
    pub(super) structures: StructureView,
}

impl LevelView {
    /// Forgets the board, and stays at the same level.
    pub(super) fn reset(&mut self) {
        *self = Self { level: self.level, hidden: std::mem::take(&mut self.hidden), ..Self::default() };
    }

    pub(super) fn found(&self) -> Option<&Found> {
        self.found.as_deref()
    }

    pub(super) fn clear_selection(&mut self) {
        self.selected = None;
        self.near_miss = None;
        self.clicked.clear();
        self.patterns.clear_selection();
        self.route.clear_selection();
        self.structures.clear_selection();
    }

    /// Selects `id` from a list.
    pub(super) fn select(&mut self, id: ElementId) {
        if !self.clicked.contains(&id) {
            self.clicked.clear();
        }
        self.near_miss = None;
        self.selected = Some(id);
    }

    /// Finds what is under the pointer. `places` as in [`Elements::at`].
    pub(super) fn hover(&mut self, places: &[(usize, [f64; 2])], reach_m: f64) {
        let Some(found) = &self.found else { return };
        self.hovered = found.elements.at(places, reach_m);
        self.hovered.retain(|id| !self.hidden.contains(&found.kind(*id)));
    }

    /// The one that is under the pointer. What is selected stays that while the pointer is on it.
    pub(super) fn hovered(&self) -> Option<ElementId> {
        self.selected.filter(|id| self.hovered.contains(id)).or(self.hovered.first().copied())
    }

    /// Selects what is under the pointer. Another click there goes on to what is behind it.
    pub(super) fn click(&mut self) {
        let behind = self.selected.and_then(|id| self.hovered.iter().position(|other| *other == id));
        let next = self.hovered.get(behind.map_or(0, |i| i + 1)).copied();
        self.clear_selection();
        if next.is_some() {
            self.selected = next;
            self.clicked = self.hovered.clone();
        }
    }

    pub(super) fn is_anything_hovered(&self) -> bool {
        !self.hovered.is_empty()
    }
}

impl PcbImportPage {
    /// Whether the elements are drawn over the board now.
    pub(super) fn shows_elements(&self) -> bool {
        self.sub_tab == PageSubTab::Inspector && self.levels.level == Level::Elements
    }

    /// Whether what was found on some level is drawn over the board now.
    pub(super) fn shows_level(&self) -> bool {
        self.sub_tab == PageSubTab::Inspector && self.levels.level != Level::Board
    }

    /// Whether the level that is shown is of one trace. A click on another one goes on to that.
    pub(super) fn shows_trace(&self) -> bool {
        self.shows_route() || self.shows_structures()
    }

    /// Finds the elements when they are first looked at, or a level that was made from them. Call it in each frame.
    pub(super) fn poll_elements(&mut self, ctx: &egui::Context) {
        if let Some(result) = self.levels.running.as_mut().and_then(JobHandle::try_take) {
            self.levels.running = None;
            match result {
                Ok(found) => self.levels.found = Some(Box::new(found)),
                Err(e) => self.levels.error = Some(e.to_string()),
            }
        }
        let is_missing = self.levels.found.is_none() && self.levels.running.is_none() && self.levels.error.is_none();
        if self.shows_level() && is_missing {
            let ctx = ctx.clone();
            let job = submit_with(Priority::First, FindElements { board: self.board.clone().into() });
            self.levels.running = Some(job.on_done(move || ctx.request_repaint()));
        }
    }

    /// The layers that are on, with `p` on each, as seen in 2D.
    pub(super) fn places_2d(&self, p: [f64; 2]) -> Vec<(usize, [f64; 2])> {
        let is_on = |(i, _): &(usize, _)| self.layer_visible.get(*i).copied().unwrap_or(true);
        let mut places: Vec<_> =
            self.board.layers.iter().enumerate().filter(is_on).map(|(_, layer)| (layer.stackup_row, p)).collect();
        if self.flip_bottom {
            places.reverse();
        }
        places
    }

    /// Where the line of sight through `pos` meets the layers that are on, the closest first.
    pub(super) fn places_3d(&self, frame: &Preview3dFrame, pos: Pos2) -> Vec<(usize, [f64; 2])> {
        let Some((from, dir)) = frame.unproject_ray(pos).filter(|(_, dir)| dir[2].abs() > 1e-7) else {
            return Vec::new();
        };
        let spans = self.board.stackup.z_spans_from_bottom();
        let place = |(row, _): (usize, [f64; 2])| {
            let (low, high) = spans[row];
            let t = (0.5 * (low + high) * frame.z_scale - frame.center[2] - from[2]) / dir[2];
            (t > 0.0).then(|| (t, (row, [0, 1].map(|i| from[i] + t * dir[i] + frame.center[i]))))
        };
        let mut places: Vec<_> = self.places_2d([0.0; 2]).into_iter().filter_map(place).collect();
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        places.into_iter().map(|(_, place)| place).collect()
    }

    /// `is_from_below` is whether the bottom of the board is closer to the eye.
    pub(super) fn draw_elements(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView<'_>,
        is_from_below: bool,
    ) {
        let Some(found) = self.levels.found() else { return };
        let spans = self.board.stackup.z_spans_from_bottom();
        let height = |row: usize| spans.get(row).map_or(0.0, |(low, high)| 0.5 * (low + high));
        let mut rows: Vec<usize> = self.places_2d([0.0; 2]).into_iter().map(|(row, _)| row).collect();
        rows.sort_unstable();
        if !is_from_below {
            rows.reverse();
        }
        let is_shown = |kind: Kind| !self.levels.hidden.contains(&kind);
        for &row in &rows {
            for drawn in found.drawn.iter().filter(|drawn| drawn.layers.contains(&row)) {
                let kind = found.kind(drawn.id);
                let is_drawn_already = drawn.is_in_plane && is_shown(Kind::Plane);
                // All of them would be in one place
                let is_repeated = kind == Kind::Via && !view.is_3d && row != rows[rows.len() - 1];
                if !is_shown(kind) || is_drawn_already || is_repeated {
                    continue;
                }
                let is_faded = self.highlight.is_some() && !found.is_highlighted(&self.board, drawn.id, &self.highlight);
                let faded = if is_faded { FADED } else { 1.0 };
                let color = kind.color(colors).gamma_multiply(faded);
                draw_one(painter, view, drawn, height(row), kind, color);
            }
        }
        let marks = [(self.levels.hovered(), colors.hover, 1.5), (self.levels.selected, colors.text, 2.5)];
        for (id, color, width) in marks {
            let Some(drawn) = id.and_then(|id| found.drawn(id)) else { continue };
            for &row in drawn.layers.iter().filter(|row| rows.contains(row)) {
                for ring in &drawn.rings {
                    draw_ring(painter, view, ring, height(row), Stroke::new(width, color));
                }
            }
        }
        if let Some(miss) = self.levels.near_miss.and_then(|i| found.elements.near_misses.get(i)) {
            let z = height(miss.layer.unwrap_or(rows.last().copied().unwrap_or(0)));
            draw_near_miss(painter, colors, view, miss.at, z);
        }
    }

    /// The height in the board of each layer of `drawn` that is on. In 2D only one, as they are in one place.
    fn heights_of(&self, view: &BoardView<'_>, drawn: &Drawn) -> Vec<f64> {
        let spans = self.board.stackup.z_spans_from_bottom();
        let rows = self.places_2d([0.0; 2]).into_iter().map(|(row, _)| row).filter(|row| drawn.layers.contains(row));
        let heights = rows.map(|row| spans.get(row).map_or(0.0, |(low, high)| 0.5 * (low + high)));
        heights.take(if view.is_3d { usize::MAX } else { 1 }).collect()
    }

    /// Fills an element with `color`, or only `share` of a trace segment, from 0 to 1.
    pub(super) fn draw_part(
        &self,
        painter: &Painter,
        view: &BoardView<'_>,
        found: &Found,
        id: ElementId,
        share: Option<[f64; 2]>,
        color: Color32,
    ) {
        let Some(drawn) = found.drawn(id) else { return };
        for z in self.heights_of(view, drawn) {
            match share.and_then(|share| found.stroke(id, share)) {
                Some((ends, width_m)) => {
                    if let Some(points) = view.project_all(&ends, z) {
                        let width = (width_m * view.pixels_per_m).max(1.5) as f32;
                        painter.line_segment([points[0], points[1]], Stroke::new(width, color.gamma_multiply(0.9)));
                    }
                }
                None => draw_one(painter, view, drawn, z, found.kind(id), color),
            }
        }
    }

    /// Outlines what [`Self::draw_part`] fills.
    pub(super) fn mark_part(
        &self,
        painter: &Painter,
        view: &BoardView<'_>,
        found: &Found,
        id: ElementId,
        share: Option<[f64; 2]>,
        stroke: Stroke,
    ) {
        let Some(drawn) = found.drawn(id) else { return };
        for z in self.heights_of(view, drawn) {
            match share.and_then(|share| found.stroke(id, share)) {
                Some(([a, b], width_m)) => {
                    let outline = CopperShape::Segment { a, b, width_m };
                    for ring in outlines_of(&outline).into_iter().flatten() {
                        draw_ring(painter, view, &ring, z, stroke);
                    }
                }
                None => drawn.rings.iter().for_each(|ring| draw_ring(painter, view, ring, z, stroke)),
            }
        }
    }

    /// Selects `id`, and shows its kind and one of its layers if they are off.
    pub(super) fn show_element(&mut self, id: ElementId) {
        let Some((kind, layers)) =
            self.levels.found().and_then(|found| Some((found.kind(id), found.drawn(id)?.layers.clone())))
        else {
            return;
        };
        self.levels.hidden.retain(|hidden| *hidden != kind);
        if !self.places_2d([0.0; 2]).iter().any(|(row, _)| layers.contains(row)) {
            for (layer, is_visible) in self.board.layers.iter().zip(&mut self.layer_visible) {
                *is_visible |= layers.contains(&layer.stackup_row);
            }
            self.preview3d.invalidate();
        }
        self.levels.select(id);
    }

    /// Around an element (metres).
    pub(super) fn element_bounds(&self, id: ElementId) -> Option<Bounds> {
        Some(self.levels.found()?.drawn(id)?.bounds)
    }
}

/// A circle of this radius looks the same with a quarter of its corners (points).
const COARSE_PX: f64 = 6.0;

/// Corners closer than this on the screen are one (points). A line through both would have a spike there.
const SAME_CORNER_PX: f32 = 0.75;

fn draw_ring(painter: &Painter, view: &BoardView<'_>, ring: &[[f64; 2]], z: f64, stroke: Stroke) {
    let Some(mut points) = view.project_all(ring, z) else { return };
    points.dedup_by(|a, b| a.distance(*b) < SAME_CORNER_PX);
    while points.len() > 1 && points[0].distance(points[points.len() - 1]) < SAME_CORNER_PX {
        points.pop();
    }
    if points.len() > 2 {
        painter.add(Shape::closed_line(points, stroke));
    }
}

fn draw_one(painter: &Painter, view: &BoardView<'_>, drawn: &Drawn, z: f64, kind: Kind, color: Color32) {
    let (min, max) = drawn.bounds;
    let corners = [min, [max[0], min[1]], max, [min[0], max[1]]];
    let Some(corners) = view.project_all(&corners, z) else { return };
    if !Rect::from_points(&corners).expand(2.0).intersects(painter.clip_rect()) {
        return;
    }
    if let Some(ends) = drawn.middle.and_then(|ends| view.project_all(&ends, z)) {
        painter.line_segment([ends[0], ends[1]], Stroke::new(1.0, color));
    }
    let opacity = match kind {
        Kind::Plane => 0.22,
        Kind::Pour => 0.35,
        Kind::Opening => 0.4,
        _ => 0.9,
    };
    let coarse = drawn.coarse.as_ref().filter(|(_, radius_m)| radius_m * view.pixels_per_m <= COARSE_PX);
    let fill = coarse.map_or(&drawn.fill, |(fill, _)| fill);
    let Some(points) = view.project_all(&fill.verts, z) else { return };
    let mut mesh = Mesh::default();
    for point in points {
        mesh.colored_vertex(point, color.gamma_multiply(opacity));
    }
    mesh.indices = fill.tris.iter().flatten().map(|&i| i as u32).collect();
    painter.add(Shape::mesh(mesh));
    if matches!(kind, Kind::Plane | Kind::Pour | Kind::Opening) {
        for ring in &drawn.rings {
            draw_ring(painter, view, ring, z, Stroke::new(1.0, color));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Web Worker sends them as bytes.
    #[test]
    fn found_elements_can_be_sent_and_each_can_be_drawn() {
        let found = Found::new(&PcbBoard::demo_4layer_differential());
        let sent = job_pool::copy_through_bytes(&found).unwrap();
        assert_eq!(sent.elements, found.elements);
        let Elements { traces, areas, vias, planes, openings, .. } = &sent.elements;
        assert_eq!(sent.drawn.len(), traces.len() + areas.len() + vias.len() + planes.len() + openings.len());
        for drawn in &sent.drawn {
            assert!(!drawn.fill.tris.is_empty() && !drawn.layers.is_empty(), "{:?}", drawn.id);
            let (min, max) = drawn.bounds;
            assert!((0..2).all(|i| min[i] < max[i]), "{:?}", drawn.id);
        }
    }
}
