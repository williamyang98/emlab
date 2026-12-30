//! One element by itself: finding it at a place, what it was made from, and what uses it.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{DrillHole, PcbBoard, geometry::point_to_segment_dist};

use crate::{
    elements::{AreaKind, Elements, PlaneAt, TraceSegment},
    features::{LineFeature, TraceFeatures},
    openings::{Opening, Plane, apart_m, cuts_of},
    path::TraceSpan,
    stubs::StubKind,
};

/// Closer than this, two centre lines are the same (metres).
const SAME_LINE_M: f64 = 1.0e-6;

/// One of the [`Elements`]: its number in the list of its kind. It only holds for these elements, as the lists change
/// with the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ElementId {
    Trace(usize),
    Area(usize),
    Via(usize),
    Plane(usize),
    Opening(usize),
}

/// What an element was made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    Element(ElementId),
    /// A feature of the board, on this stackup row.
    Copper { layer: usize, feature: usize },
    /// One of the board's holes.
    Hole(usize),
}

/// The part of a trace that uses an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UseKind {
    Line,
    /// A change of layers.
    Via,
    /// It carries the return current of such a change.
    ReturnVia,
    Branch,
    /// A pad on the way.
    Pad,
    Gap,
    /// It counts as ground.
    Ground,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ElementUse {
    pub kind: UseKind,
    /// From where to where along the trace, both the same for what is at one place (metres). `None` for the ground,
    /// which is everywhere.
    pub range_m: Option<[f64; 2]>,
}

impl Elements {
    /// What a click means, the most likely first. `places` has the stackup rows that can be seen, the closest to the eye
    /// first, and the point of the click on each. Traces, pads and holes this close to it count too (metres).
    ///
    /// A pour or plane covers a lot, so it comes after all that is smaller, also on the layers behind it.
    pub fn at(&self, places: &[(usize, [f64; 2])], reach_m: f64) -> Vec<ElementId> {
        let depth = |layer: usize| places.iter().position(|(row, _)| *row == layer);
        // How much it covers, whether the click was only near it, how deep it is, and its kind
        let mut found: Vec<((u8, usize, u8), ElementId)> = Vec::new();
        let mut near = |distance_m: f64, depth: usize, kind: u8, id: ElementId| {
            if distance_m <= reach_m {
                found.push(((u8::from(distance_m > 0.0), depth, kind), id));
            }
        };
        for (i, via) in self.vias.iter().enumerate() {
            let hole = &via.hole;
            let rows = hole.start_layer.min(hole.end_layer)..=hole.start_layer.max(hole.end_layer);
            for (depth, (_, p)) in places.iter().enumerate().filter(|(_, (row, _))| rows.contains(row)) {
                let distance_m = hole.shape().distance_to_point(*p);
                if distance_m <= reach_m {
                    near(distance_m, if distance_m > 0.0 { depth } else { 0 }, 0, ElementId::Via(i));
                    break;
                }
            }
        }
        for (i, trace) in self.traces.iter().enumerate() {
            let Some(depth) = depth(trace.layer) else { continue };
            let [a, b] = trace.ends;
            let distance_m = (point_to_segment_dist(places[depth].1, a, b) - 0.5 * trace.width_m).max(0.0);
            near(distance_m, depth, 2, ElementId::Trace(i));
        }
        for (i, area) in self.areas.iter().enumerate().filter(|(_, area)| area.kind != AreaKind::Pour) {
            let Some(depth) = depth(area.layer) else { continue };
            let kind = if area.kind == AreaKind::Other { 3 } else { 1 };
            near(area.shape.distance_to_point(places[depth].1), depth, kind, ElementId::Area(i));
        }
        for (i, opening) in self.openings.iter().enumerate() {
            let Some(depth) = depth(opening.layer) else { continue };
            if opening.region.contains(places[depth].1) {
                found.push(((0, depth, 4), ElementId::Opening(i)));
            }
        }
        for (depth, &(layer, p)) in places.iter().enumerate() {
            let is_cut = matches!(self.plane_at(layer, p), Some(PlaneAt::Opening(_) | PlaneAt::Outside));
            let on_layer = self.planes.iter().enumerate().filter(|(_, plane)| plane.layer == layer);
            for (i, _) in on_layer.filter(|(_, plane)| plane.contains(p)) {
                found.push(((2, depth, 0), ElementId::Plane(i)));
            }
            for (i, area) in self.areas.iter().enumerate() {
                let is_pour = area.layer == layer && area.kind == AreaKind::Pour;
                if is_pour && area.shape.contains_point(p) && !(is_cut && self.plane_of(i).is_some()) {
                    found.push(((2, depth, 1), ElementId::Area(i)));
                }
            }
        }
        found.sort_by_key(|(order, _)| *order);
        found.into_iter().map(|(_, id)| id).collect()
    }

    /// The plane that the pour `areas[area]` belongs to.
    fn plane_of(&self, area: usize) -> Option<usize> {
        let area = &self.areas[area];
        self.planes.iter().position(|plane| plane.layer == area.layer && plane.features.contains(&area.feature))
    }

    fn planes_around<'a>(&'a self, opening: &'a Opening) -> impl Iterator<Item = (usize, &'a Plane)> {
        let is_around = |plane: &Plane| plane.layer == opening.layer && opening.nets.contains(&plane.net);
        self.planes.iter().enumerate().filter(move |(_, plane)| is_around(plane))
    }

    /// The pads around the hole of a via, which its diameters were measured on.
    fn pads_of(&self, via: usize) -> impl Iterator<Item = usize> {
        let via = &self.vias[via];
        let is_its = move |area: &crate::CopperArea| {
            matches!(area.kind, AreaKind::Pad { .. })
                && via.pads.iter().any(|pad| pad.layer == area.layer)
                && (via.hole.net.is_none() || area.net == via.hole.net)
                && area.shape.contains_point(via.hole.center)
        };
        self.areas.iter().enumerate().filter(move |(_, area)| is_its(area)).map(|(i, _)| i)
    }

    /// The elements, copper and holes that `id` was made from. `board` is the one that they were found on.
    pub fn sources(&self, board: &PcbBoard, id: ElementId) -> Vec<Source> {
        match id {
            ElementId::Trace(i) => vec![Source::Copper { layer: self.traces[i].layer, feature: self.traces[i].feature }],
            ElementId::Area(i) => vec![Source::Copper { layer: self.areas[i].layer, feature: self.areas[i].feature }],
            ElementId::Via(i) => {
                let pads = self.pads_of(i).map(|area| Source::Element(ElementId::Area(area)));
                self.vias[i].drill.map(Source::Hole).into_iter().chain(pads).collect()
            }
            ElementId::Plane(i) => {
                let plane = &self.planes[i];
                let is_its = |area: &crate::CopperArea| area.layer == plane.layer && plane.features.contains(&area.feature);
                let pours = self.areas.iter().enumerate().filter(|(_, area)| is_its(area));
                pours.map(|(area, _)| Source::Element(ElementId::Area(area))).collect()
            }
            ElementId::Opening(i) => {
                let opening = &self.openings[i];
                let (ids, planes): (Vec<usize>, Vec<&Plane>) = self.planes_around(opening).unzip();
                let layer = opening.layer;
                let cuts = board.layer_by_row(layer).map(|on| cuts_of(on, opening, &planes)).unwrap_or_default();
                let planes = ids.into_iter().map(|plane| Source::Element(ElementId::Plane(plane)));
                planes.chain(cuts.into_iter().map(|feature| Source::Copper { layer, feature })).collect()
            }
        }
    }

    /// The elements that were made from `id`.
    pub fn made_of(&self, id: ElementId) -> Vec<ElementId> {
        match id {
            ElementId::Area(i) if self.areas[i].kind == AreaKind::Pour => {
                self.plane_of(i).map(ElementId::Plane).into_iter().collect()
            }
            ElementId::Area(i) => {
                (0..self.vias.len()).filter(|&via| self.pads_of(via).any(|pad| pad == i)).map(ElementId::Via).collect()
            }
            ElementId::Plane(i) => {
                let is_around = |opening: &Opening| self.planes_around(opening).any(|(plane, _)| plane == i);
                let openings = self.openings.iter().enumerate().filter(|(_, opening)| is_around(opening));
                openings.map(|(opening, _)| ElementId::Opening(opening)).collect()
            }
            ElementId::Trace(_) | ElementId::Via(_) | ElementId::Opening(_) => Vec::new(),
        }
    }

    /// The vias in an opening, or the openings that a via goes through.
    pub fn through(&self, id: ElementId) -> Vec<ElementId> {
        match id {
            ElementId::Via(i) => {
                let has_it = |opening: &Opening| self.vias[i].drill.is_some_and(|drill| opening.drills.contains(&drill));
                let openings = self.openings.iter().enumerate().filter(|(_, opening)| has_it(opening));
                openings.map(|(opening, _)| ElementId::Opening(opening)).collect()
            }
            ElementId::Opening(i) => {
                let drills = &self.openings[i].drills;
                let is_in = |drill: Option<usize>| drill.is_some_and(|drill| drills.contains(&drill));
                let vias = self.vias.iter().enumerate().filter(|(_, via)| is_in(via.drill));
                vias.map(|(via, _)| ElementId::Via(via)).collect()
            }
            _ => Vec::new(),
        }
    }
}

impl Plane {
    /// Whether it has copper at `p`.
    pub fn contains(&self, p: [f64; 2]) -> bool {
        self.pieces.iter().any(|piece| piece.contains(p))
    }
}

/// Whether part of `trace` lies on `span`, and not only one of its ends.
fn is_on(trace: &TraceSegment, span: &TraceSpan) -> bool {
    const STEPS: usize = 16;
    let [a, b] = trace.ends;
    let is_near = |k: &usize| {
        let t = *k as f64 / STEPS as f64;
        span.closest_point([0, 1].map(|i| a[i] + t * (b[i] - a[i]))).1 <= SAME_LINE_M
    };
    trace.layer == span.layer && (0..=STEPS).filter(is_near).count() > 1
}

impl TraceFeatures {
    /// Which parts of this trace use the element `id` of the same board.
    pub fn uses_of(&self, elements: &Elements, id: ElementId) -> Vec<ElementUse> {
        let at = |kind: UseKind, distance_m: f64| ElementUse { kind, range_m: Some([distance_m; 2]) };
        let mut uses = Vec::new();
        match id {
            ElementId::Trace(i) => {
                let trace = &elements.traces[i];
                let is_line = |line: &&LineFeature| {
                    std::iter::once(&line.span).chain(&line.partner).any(|span| is_on(trace, span))
                };
                uses.extend(self.lines().filter(is_line).map(|line| ElementUse {
                    kind: UseKind::Line,
                    range_m: Some([line.start_m, line.start_m + line.length_m()]),
                }));
                uses.extend(self.branches().filter(|(_, branch)| {
                    branch.pieces.iter().filter(|piece| piece.layer == trace.layer).any(|piece| {
                        let points = vec![piece.start, piece.end];
                        let span = TraceSpan { layer: piece.layer, points, widths_m: Vec::new(), length_m: 0.0 };
                        piece.width_m.is_some() && is_on(trace, &span)
                    })
                }).map(|(distance_m, _)| at(UseKind::Branch, distance_m)));
            }
            ElementId::Via(i) => {
                let hole = &elements.vias[i].hole;
                let is_it = |other: &DrillHole| {
                    apart_m(other.center, hole.center) <= SAME_LINE_M
                        && (other.start_layer, other.end_layer) == (hole.start_layer, hole.end_layer)
                };
                for via in self.vias() {
                    if std::iter::once(&via.jump).chain(&via.partner).any(|jump| is_it(&jump.drill)) {
                        uses.push(at(UseKind::Via, via.distance_m));
                    } else if via.ground_vias.iter().any(is_it) {
                        uses.push(at(UseKind::ReturnVia, via.distance_m));
                    }
                }
                let has_it = |branch: &crate::Branch| branch.pieces.iter().filter_map(|piece| piece.via.as_ref()).any(is_it);
                let branches = self.branches().filter(|(_, branch)| has_it(branch));
                uses.extend(branches.map(|(distance_m, _)| at(UseKind::Branch, distance_m)));
            }
            ElementId::Area(i) => {
                let area = &elements.areas[i];
                for stub in &self.stubs {
                    let path = &self.setup.paths[stub.path];
                    if stub.net != area.net.as_deref().unwrap_or_default() {
                        continue;
                    }
                    let kind = match &stub.kind {
                        StubKind::Pad(pad) if path.pads[*pad].layer == area.layer && path.pads[*pad].shape == area.shape => {
                            UseKind::Pad
                        }
                        StubKind::Branch(branch) if branch.pieces.iter().any(|piece| {
                            piece.layer == area.layer && piece.pads.contains(&area.shape)
                        }) => UseKind::Branch,
                        _ => continue,
                    };
                    uses.push(at(kind, self.distance_of(stub)));
                }
            }
            ElementId::Plane(i) => {
                if elements.planes[i].net.as_deref().is_none_or(|net| self.references.holds(net)) {
                    uses.push(ElementUse { kind: UseKind::Ground, range_m: None });
                }
            }
            ElementId::Opening(i) => {
                let name = elements.openings[i].name();
                let is_it = |other: &crate::OpeningName| other.is_same(&name);
                let gaps = self.plane_gaps.iter().filter(|gap| gap.opening.as_ref().is_some_and(is_it));
                uses.extend(gaps.map(|gap| ElementUse { kind: UseKind::Gap, range_m: Some(gap.range_m) }));
                let vias = self.vias().filter(|via| via.layers.iter().flat_map(|on| on.openings.iter().flatten()).any(is_it));
                uses.extend(vias.map(|via| at(UseKind::Via, via.distance_m)));
            }
        }
        uses
    }

    fn branches(&self) -> impl Iterator<Item = (f64, &crate::Branch)> {
        self.stubs.iter().filter_map(|stub| match &stub.kind {
            StubKind::Branch(branch) => Some((self.distance_of(stub), branch)),
            StubKind::Pad(_) => None,
        })
    }

    /// How far along the trace `stub` is (metres).
    fn distance_of(&self, stub: &crate::StubFeature) -> f64 {
        self.lines().nth(stub.line).map_or(0.0, |line| line.start_m + stub.along * line.length_m())
    }
}
