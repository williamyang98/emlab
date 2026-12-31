//! [`Structures`]: what each part of a trace is electrically, and which elements of the board it was made from.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt::{Display, Write as _},
};

use pcb_import::{CopperShape, DrillHole, PcbBoard};

use crate::{
    element_id::ElementId,
    elements::{AreaKind, Elements, closest_on, mm, place},
    features::{LineFeature, TraceFeatures, WayFeature},
    openings::apart_m,
    path::TraceSpan,
    plane_gaps::OpeningRole,
    stubs::StubKind,
    via::ViaFeature,
};

/// Closer than this, two places or two centre lines are the same (metres).
const SAME_PLACE_M: f64 = 1.0e-6;
/// Shorter pieces of a trace that are left over are rounding (metres).
const MIN_REST_M: f64 = 2.0e-6;

/// One structure of a [`TraceFeatures`]: its number in the list that it is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StructureId {
    /// One of [`TraceFeatures::way`].
    Way(usize),
    /// One of [`TraceFeatures::stubs`].
    Stub(usize),
    /// One of [`TraceFeatures::plane_gaps`].
    Gap(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StructureKind {
    Line,
    /// A change of layers: the via or the two of a pair, the traces inside of its antipad, and the ground around it.
    Transition,
    /// A pad on the way.
    Pad,
    Branch,
    Gap,
}

/// What an element is for a structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartRole {
    /// The signal goes along it.
    Trace,
    /// The signal goes through it.
    Via,
    Pad,
    /// The opening around a via of the signal.
    Antipad,
    /// The opening that a gap is in.
    Opening,
    /// It carries the return current from one plane to another.
    ReturnVia,
    /// A ground via that is as close, but doesn't join the planes that the return current moves between.
    OtherGroundVia,
    /// It carries the return current.
    Plane,
}

/// An element that a structure was made from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Part {
    pub role: PartRole,
    pub element: ElementId,
    /// Of a trace segment, from where to where along it (0 to 1). The rest of it is in other structures.
    pub share: Option<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Structure {
    pub id: StructureId,
    pub kind: StructureKind,
    /// Distance from port 1, both the same for what is at one place (metres).
    pub range_m: [f64; 2],
    /// Its middle on the board (metres).
    pub at: [f64; 2],
    /// Stackup row of the trace. That where the signal enters, for a via.
    pub layer: usize,
    pub parts: Vec<Part>,
}

/// Why no structure has a piece of copper of the signal's nets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RestReason {
    /// The hole of a pin, or a via that the signal doesn't change layers at.
    HoleOnTheWay,
    /// Only the cuts across the trace see it.
    Pour,
    /// [`TraceConfig::branches`](crate::TraceConfig::branches) is off.
    NoBranches,
    /// It may be on the way before port 1 or after port 2, which were moved from their pins.
    NotBetweenPorts,
    /// A trace that joins two places which are already on the way or on a branch, or one that isn't connected to them.
    SecondWay,
    /// A pad or teardrop whose edge just touches the middle of the trace.
    NotCounted,
    NotOnTheWay,
}

impl Display for RestReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::HoleOnTheWay => "a hole on the way where the signal stays on its layer",
            Self::Pour => "a pour of the signal, which only the cuts see",
            Self::NoBranches => "pads and branches are left out of this trace",
            Self::NotBetweenPorts => "not between the ports",
            Self::SecondWay => "a second way between places that are joined already, or not connected to them",
            Self::NotCounted => "the trace only touches its edge, so its load isn't counted",
            Self::NotOnTheWay => "neither on the way nor on a branch of it",
        })
    }
}

/// Copper of the signal's nets that no structure has.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rest {
    pub element: ElementId,
    /// As in [`Part::share`].
    pub share: Option<[f64; 2]>,
    pub reason: RestReason,
}

/// The structures of a trace, with what each was made from.
///
/// Their numbers only hold for the [`TraceFeatures`] and [`Elements`] that they were made with.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Structures {
    /// In the order of the signal.
    pub all: Vec<Structure>,
    /// What is left of the copper of the signal's nets.
    pub rest: Vec<Rest>,
}

/// Whether both are the same copper, up to rounding: the last digits change when features are saved, or sent to a web worker.
fn is_same_shape(one: &CopperShape, other: &CopperShape) -> bool {
    let is_near = |a: [f64; 2], b: [f64; 2]| (0..2).all(|i| (a[i] - b[i]).abs() <= 1.0e-9);
    let ((min, max), (other_min, other_max)) = (one.aabb(), other.aabb());
    let is_same_outline = match (one, other) {
        (CopperShape::Polygon { outer: a, .. }, CopperShape::Polygon { outer: b, .. }) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| is_near(*a, *b))
        }
        _ => std::mem::discriminant(one) == std::mem::discriminant(other),
    };
    is_same_outline && is_near(min, other_min) && is_near(max, other_max)
}

/// The parts of the segment from `a` to `b` that the line through `points` goes along, from 0 to 1.
fn shares_of([a, b]: [[f64; 2]; 2], points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let at = |t: f64| [0, 1].map(|i| a[i] + t * (b[i] - a[i]));
    let mut shares: Vec<[f64; 2]> = Vec::new();
    let least = 1.0e-9 / apart_m(a, b).max(1.0e-12);
    for edge in points.windows(2).map(|w| [w[0], w[1]]).filter(|[p, q]| apart_m(*p, *q) > 1.0e-12) {
        let mut ends = edge.map(|p| closest_on([a, b], p));
        ends.sort_by(f64::total_cmp);
        let is_on = |t: f64| {
            let p = at(t);
            let along = closest_on(edge, p);
            apart_m(p, [0, 1].map(|i| edge[0][i] + along * (edge[1][i] - edge[0][i]))) <= SAME_PLACE_M
        };
        if ends[1] - ends[0] > least && is_on(ends[0]) && is_on(ends[1]) {
            shares.push(ends);
        }
    }
    joined(shares, least)
}

/// In order, with those that meet as one.
fn joined(mut shares: Vec<[f64; 2]>, least: f64) -> Vec<[f64; 2]> {
    shares.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut out: Vec<[f64; 2]> = Vec::new();
    for share in shares {
        match out.last_mut() {
            Some(last) if share[0] <= last[1] + least => last[1] = last[1].max(share[1]),
            _ => out.push(share),
        }
    }
    out
}

/// The copper that structures have already. Each piece is only in the first one that takes it, so that nothing counts twice.
#[derive(Default)]
struct Taken {
    whole: HashSet<ElementId>,
    shares: HashMap<ElementId, Vec<[f64; 2]>>,
}

impl Taken {
    /// Leaves those of `parts` that no structure had before. The ground may be in several.
    fn take(&mut self, elements: &Elements, parts: Vec<Part>) -> Vec<Part> {
        let mut own = Vec::new();
        for part in parts {
            match (part.role, part.element, part.share) {
                (PartRole::Trace, ElementId::Trace(i), Some(share)) => {
                    let [a, b] = elements.traces[i].ends;
                    let least = MIN_REST_M / apart_m(a, b).max(1.0e-12);
                    let before = self.shares.entry(part.element).or_default();
                    for share in without(share, before).into_iter().filter(|[from, to]| to - from > least) {
                        own.push(Part { share: Some(share), ..part });
                    }
                    before.push(share);
                    *before = joined(std::mem::take(before), 0.0);
                }
                (PartRole::Via | PartRole::Pad, element, _) if !self.whole.insert(element) => {}
                _ => own.push(part),
            }
        }
        own
    }
}

/// What is left of a share without `others`, which are in order.
fn without([from, to]: [f64; 2], others: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut left = Vec::new();
    let mut start = from;
    for &[a, b] in others.iter().filter(|other| other[1] > from && other[0] < to) {
        if a > start {
            left.push([start, a]);
        }
        start = start.max(b);
    }
    if start < to {
        left.push([start, to]);
    }
    left
}

/// Finds the elements that structures were made from.
struct Finder<'a> {
    elements: &'a Elements,
    features: &'a TraceFeatures,
}

impl Finder<'_> {
    /// The trace segments of `net` along a line, in its order.
    fn traces(&self, net: &str, layer: usize, points: &[[f64; 2]]) -> Vec<Part> {
        let traces = self.elements.traces.iter().enumerate();
        let own = traces.filter(|(_, trace)| trace.layer == layer && trace.net.as_deref() == Some(net));
        let line = TraceSpan { layer, points: points.to_vec(), widths_m: Vec::new(), length_m: 0.0 };
        let mut found: Vec<(f64, Part)> = Vec::new();
        for (i, trace) in own {
            let [a, b] = trace.ends;
            for share in shares_of(trace.ends, points) {
                let t = 0.5 * (share[0] + share[1]);
                let along_m = line.distance_along([0, 1].map(|k| a[k] + t * (b[k] - a[k])));
                let part = Part { role: PartRole::Trace, element: ElementId::Trace(i), share: Some(share) };
                found.push((along_m, part));
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found.into_iter().map(|(_, part)| part).collect()
    }

    /// A via with its pads. None if a script made it up.
    fn via(&self, role: PartRole, hole: &DrillHole) -> Vec<Part> {
        let is_it = |other: &DrillHole| {
            apart_m(other.center, hole.center) <= SAME_PLACE_M
                && (other.start_layer, other.end_layer) == (hole.start_layer, hole.end_layer)
        };
        let Some(via) = self.elements.vias.iter().position(|via| is_it(&via.hole)) else { return Vec::new() };
        let mut parts = vec![Part { role, element: ElementId::Via(via), share: None }];
        if role == PartRole::Via {
            let pads = self.elements.pads_of(via);
            parts.extend(pads.map(|pad| Part { role: PartRole::Pad, element: ElementId::Area(pad), share: None }));
        }
        parts
    }

    /// The pad with this shape. If it is drawn several times, the first that isn't `taken`.
    fn pad(&self, net: &str, layer: usize, shape: &CopperShape, taken: &Taken) -> Option<Part> {
        let is_it = |(i, area): &(usize, &crate::CopperArea)| {
            let is_free = !taken.whole.contains(&ElementId::Area(*i));
            is_free && area.layer == layer && area.net.as_deref() == Some(net) && is_same_shape(&area.shape, shape)
        };
        let (area, _) = self.elements.areas.iter().enumerate().find(is_it)?;
        Some(Part { role: PartRole::Pad, element: ElementId::Area(area), share: None })
    }

    fn plane(&self, name: &crate::PlaneName) -> Option<Part> {
        let plane = self.elements.planes.iter().position(|plane| plane.is(name))?;
        Some(Part { role: PartRole::Plane, element: ElementId::Plane(plane), share: None })
    }

    fn opening(&self, role: PartRole, name: &crate::OpeningName) -> Option<Part> {
        let opening = self.elements.openings.iter().position(|opening| opening.name().is_same(name))?;
        Some(Part { role, element: ElementId::Opening(opening), share: None })
    }

    /// The parts of a line on its way: what the transition before it has, its own, and what the one after it has.
    fn line(&self, i: usize, line: &LineFeature) -> [Vec<Part>; 3] {
        let way = &self.features.way;
        let is_via = |i: Option<usize>| i.and_then(|i| way.get(i)).is_some_and(|other| matches!(other, WayFeature::Via(_)));
        let [from, to] = match line.clear_of_vias {
            // All of it is inside of the only via that it leads to
            [from, to] if from == to && !is_via(i.checked_sub(1)) => [0.0; 2],
            [from, to] if from == to && !is_via(Some(i + 1)) => [1.0; 2],
            clear => clear,
        };
        let mut parts = [Vec::new(), Vec::new(), Vec::new()];
        let spans = std::iter::once(&line.span).chain(&line.partner);
        for (span, path) in spans.zip(&self.features.setup.paths) {
            let level = |along: f64| line.span.level_on(span, along * line.span.length_m);
            for (parts, [a, b]) in parts.iter_mut().zip([[0.0, from], [from, to], [to, 1.0]]) {
                let (a, b) = (level(a), level(b));
                if b > a {
                    let part: TraceSpan = span.part(a, b);
                    parts.extend(self.traces(&path.net, span.layer, &part.points));
                }
            }
        }
        parts[1].extend(line.planes.iter().filter_map(|name| self.plane(name)));
        parts
    }

    fn transition(&self, via: &ViaFeature) -> Vec<Part> {
        let mut parts: Vec<Part> = Vec::new();
        for jump in std::iter::once(&via.jump).chain(&via.partner) {
            parts.extend(self.via(PartRole::Via, &jump.drill));
        }
        for name in via.layers.iter().flat_map(|layer| layer.openings.iter().flatten()) {
            // The two of a pair can be in one
            let antipad = self.opening(PartRole::Antipad, name);
            parts.extend(antipad.filter(|part| !parts.contains(part)));
        }
        parts.extend(via.planes.iter().filter_map(|name| self.plane(name)));
        parts.extend(via.ground_vias.iter().flat_map(|hole| self.via(PartRole::ReturnVia, hole)));
        parts.extend(via.other_ground_vias.iter().flat_map(|hole| self.via(PartRole::OtherGroundVia, hole)));
        parts
    }

    fn way(&self) -> Vec<Structure> {
        let way = &self.features.way;
        let mut found: Vec<Structure> = Vec::new();
        let mut of_lines: Vec<(usize, Vec<Part>)> = Vec::new();
        for (i, feature) in way.iter().enumerate() {
            let id = StructureId::Way(i);
            found.push(match feature {
                WayFeature::Line(line) => {
                    let [before, own, after] = self.line(i, line);
                    of_lines.extend(i.checked_sub(1).map(|i| (i, before)));
                    of_lines.push((i + 1, after));
                    Structure {
                        id,
                        kind: StructureKind::Line,
                        range_m: [line.start_m, line.start_m + line.length_m()],
                        at: line.cut_at(0.5).0,
                        layer: line.span.layer,
                        parts: own,
                    }
                }
                WayFeature::Via(via) => Structure {
                    id,
                    kind: StructureKind::Transition,
                    range_m: [via.distance_m, via.distance_m + via.length_m],
                    at: via.center(),
                    layer: via.jump.entry_layer,
                    parts: self.transition(via),
                },
            });
        }
        for (i, parts) in of_lines {
            if let Some(structure) = found.get_mut(i) {
                structure.parts.extend(parts);
            }
        }
        found
    }

    /// Without what is `taken` already, such as the via of a transition that a branch starts at.
    fn stubs(&self, taken: &mut Taken) -> Vec<Structure> {
        let mut found = Vec::new();
        for (i, stub) in self.features.stubs.iter().enumerate() {
            let mut parts = Vec::new();
            let kind = match &stub.kind {
                StubKind::Pad(pad) => {
                    let pad = &self.features.setup.paths[stub.path].pads[*pad];
                    let pad = self.pad(&stub.net, pad.layer, &pad.shape, taken);
                    parts.extend(taken.take(self.elements, pad.into_iter().collect()));
                    StructureKind::Pad
                }
                StubKind::Branch(branch) => {
                    for piece in &branch.pieces {
                        let along = match &piece.via {
                            Some(hole) => self.via(PartRole::Via, hole),
                            None if piece.width_m.is_some() => {
                                self.traces(&stub.net, piece.layer, &[piece.start, piece.end])
                            }
                            None => Vec::new(),
                        };
                        parts.extend(taken.take(self.elements, along));
                        for shape in piece.pads.iter().chain(piece.loads.iter().map(|load| &load.shape)) {
                            let pad = self.pad(&stub.net, piece.layer, shape, taken);
                            parts.extend(taken.take(self.elements, pad.into_iter().collect()));
                        }
                    }
                    StructureKind::Branch
                }
            };
            let range_m = [self.features.stub_at_m(stub); 2];
            found.push(Structure { id: StructureId::Stub(i), kind, range_m, at: stub.at, layer: stub.layer, parts });
        }
        found
    }

    fn gaps(&self) -> impl Iterator<Item = Structure> {
        self.features.plane_gaps.iter().enumerate().map(|(i, gap)| {
            let opening = gap.opening.as_ref().and_then(|name| self.opening(PartRole::Opening, name));
            Structure {
                id: StructureId::Gap(i),
                kind: StructureKind::Gap,
                range_m: gap.range_m,
                at: gap.at,
                layer: gap.trace_layer,
                parts: opening.into_iter().collect(),
            }
        })
    }

    /// Whether the centre line of the trace goes over `area`.
    fn is_crossed(&self, area: &crate::CopperArea) -> bool {
        let (min, max) = area.shape.aabb();
        let middle = [0, 1].map(|k| 0.5 * (min[k] + max[k]));
        let spans = self.features.lines().flat_map(|line| std::iter::once(&line.span).chain(&line.partner));
        spans.filter(|span| span.layer == area.layer).any(|span| area.shape.contains_point(span.closest_point(middle).0))
    }

    /// All traces, pads and vias of the signal's nets that `structures` don't have.
    fn rest(&self, structures: &[Structure]) -> Vec<Rest> {
        let elements = self.elements;
        let nets = self.features.setup.nets();
        let is_own = |net: &Option<String>| net.as_ref().is_some_and(|net| nets.contains(net));
        let parts = || structures.iter().flat_map(|structure| &structure.parts);
        let has = |id: ElementId| parts().any(|part| part.element == id);
        let config = &self.features.setup.config;
        let elsewhere = match config.range_m {
            Some(_) => RestReason::NotBetweenPorts,
            None if !config.branches => RestReason::NoBranches,
            None => RestReason::NotOnTheWay,
        };
        let is_on_way = |layers: std::ops::RangeInclusive<usize>, at: [f64; 2], reach_m: f64| {
            let spans = self.features.lines().flat_map(|line| std::iter::once(&line.span).chain(&line.partner));
            spans.filter(|span| layers.contains(&span.layer)).any(|span| span.closest_point(at).1 <= reach_m)
        };
        let mut rest = Vec::new();
        for (i, trace) in elements.traces.iter().enumerate().filter(|(_, trace)| is_own(&trace.net)) {
            let element = ElementId::Trace(i);
            let shares = parts().filter(|part| part.element == element).filter_map(|part| part.share).collect();
            let length_m = apart_m(trace.ends[0], trace.ends[1]);
            let mut from = 0.0;
            for [start, end] in joined(shares, 0.0).into_iter().chain([[1.0, 1.0]]) {
                if (start - from) * length_m > MIN_REST_M {
                    let is_second = elsewhere == RestReason::NotOnTheWay;
                    let reason = if is_second { RestReason::SecondWay } else { elsewhere };
                    rest.push(Rest { element, share: Some([from, start]), reason });
                }
                from = end;
            }
        }
        let mut pads_of_holes = Vec::new();
        for (i, via) in elements.vias.iter().enumerate().filter(|(_, via)| is_own(&via.hole.net)) {
            let element = ElementId::Via(i);
            if has(element) {
                continue;
            }
            let layers = via.hole.start_layer.min(via.hole.end_layer)..=via.hole.start_layer.max(via.hole.end_layer);
            let is_here = is_on_way(layers, via.hole.center, via.reach_m());
            let reason = if is_here { RestReason::HoleOnTheWay } else { elsewhere };
            rest.push(Rest { element, share: None, reason });
            pads_of_holes.extend(elements.pads_of(i).map(|pad| (pad, reason)));
        }
        for (i, area) in elements.areas.iter().enumerate().filter(|(_, area)| is_own(&area.net)) {
            let element = ElementId::Area(i);
            if has(element) {
                continue;
            }
            let of_hole = pads_of_holes.iter().find(|(pad, _)| *pad == i).map(|(_, reason)| *reason);
            let reason = match (area.kind == AreaKind::Pour, of_hole, elsewhere) {
                (true, ..) => RestReason::Pour,
                (_, Some(reason), _) => reason,
                (_, _, RestReason::NotOnTheWay) if self.is_crossed(area) => RestReason::NotCounted,
                _ => elsewhere,
            };
            rest.push(Rest { element, share: None, reason });
        }
        rest
    }
}

impl Structures {
    /// Finds what `features` were made from. `elements` are those of the same board.
    pub fn of(features: &TraceFeatures, elements: &Elements) -> Self {
        scope::scope!("Structures::of");
        let finder = Finder { elements, features };
        let mut all = finder.way();
        let mut taken = Taken::default();
        for structure in &mut all {
            structure.parts = taken.take(elements, std::mem::take(&mut structure.parts));
        }
        all.extend(finder.gaps());
        all.extend(finder.stubs(&mut taken));
        let rest = finder.rest(&all);
        all.sort_by_key(|structure| (structure.range_m[0] * 1e9).round() as i64);
        Self { all, rest }
    }

    pub fn get(&self, id: StructureId) -> Option<&Structure> {
        self.all.iter().find(|structure| structure.id == id)
    }

    /// Each as a tree of what it was made from, in millimetres, and then what no structure has. `features`, `elements` and
    /// `board` are those that they were made with.
    pub fn to_text(&self, board: &PcbBoard, elements: &Elements, features: &TraceFeatures) -> String {
        let on = |row: usize| board.layer_by_row(row).map_or("?", |layer| &layer.name);
        let range = |[from, to]: [f64; 2]| if to > from { format!("{},{}", mm(from), mm(to)) } else { mm(from) };
        let mut out = String::new();
        let mut line = |text: String| writeln!(out, "{text}").expect("a String takes all text");
        line(format!("structures of {} length={}", features.setup.nets().join(" "), mm(features.total_length_m)));
        for structure in &self.all {
            let what = match (structure.id, structure.kind) {
                (StructureId::Way(i), StructureKind::Transition) => match &features.way[i] {
                    WayFeature::Via(via) => {
                        let names = |rows: &Vec<usize>| rows.iter().map(|&row| on(row)).collect::<Vec<_>>().join(",");
                        let [from, to] = via.return_layers.each_ref().map(names);
                        format!("transition to {}, return from {from} to {to}", on(via.jump.exit_layer))
                    }
                    WayFeature::Line(_) => "transition".to_owned(),
                },
                (StructureId::Gap(i), _) => format!("gap in {}", on(features.plane_gaps[i].layer)),
                (_, StructureKind::Pad) => "pad".to_owned(),
                (_, StructureKind::Branch) => "branch".to_owned(),
                _ => "line".to_owned(),
            };
            line(format!("  {} at={} {}: {what}", range(structure.range_m), place(structure.at), on(structure.layer)));
            for part in &structure.parts {
                line(format!("    {}", part_text(on, elements, features, structure, part)));
            }
        }
        let mut others: Vec<_> = features.openings.iter().filter(|one| one.role.reason().is_some()).collect();
        others.sort_by(|a, b| a.range_m[0].total_cmp(&b.range_m[0]));
        line(format!("in no structure: {}", self.rest.len() + others.len()));
        for one in others {
            let opening = one.opening.map_or("none".to_owned(), |name| place(name.center));
            let reason = one.role.reason().unwrap_or_default();
            line(format!("  {} at={} over {} opening={opening}: {reason}", range(one.range_m), place(one.at), on(one.layer)));
        }
        for Rest { element, share, reason } in &self.rest {
            line(format!("  {}: {reason}", element_text(on, elements, *element, *share)));
        }
        out
    }
}

/// Its kind, layer and place.
fn element_text<'a>(
    on: impl Fn(usize) -> &'a str,
    elements: &Elements,
    id: ElementId,
    share: Option<[f64; 2]>,
) -> String {
    match id {
        ElementId::Trace(i) => {
            let trace = &elements.traces[i];
            let at = |t: f64| place([0, 1].map(|k| trace.ends[0][k] + t * (trace.ends[1][k] - trace.ends[0][k])));
            let [from, to] = share.unwrap_or([0.0, 1.0]).map(at);
            format!("trace {} from={from} to={to} feature={}", on(trace.layer), trace.feature)
        }
        ElementId::Area(i) => {
            let area = &elements.areas[i];
            let (min, max) = area.shape.aabb();
            let (kind, pin) = match &area.kind {
                AreaKind::Pad { pin: Some(pin) } => ("pad", format!(" pin={pin}")),
                AreaKind::Pad { pin: None } => ("pad", String::new()),
                AreaKind::Pour => ("pour", String::new()),
                AreaKind::Other => ("copper", String::new()),
            };
            let at = place([0, 1].map(|k| 0.5 * (min[k] + max[k])));
            format!("{kind} {} at={at}{pin} feature={}", on(area.layer), area.feature)
        }
        ElementId::Via(i) => {
            let via = &elements.vias[i];
            let drill = via.drill.map_or_else(|| "none".to_owned(), |drill| drill.to_string());
            format!("via at={} drill={drill}", place(via.hole.center))
        }
        ElementId::Plane(i) => {
            let plane = &elements.planes[i];
            format!("plane {} net={}", on(plane.layer), plane.net.as_deref().unwrap_or("none"))
        }
        ElementId::Opening(i) => {
            let name = elements.openings[i].name();
            format!("opening {} at={}", on(name.layer), place(name.center))
        }
    }
}

fn part_text<'a>(
    on: impl Fn(usize) -> &'a str,
    elements: &Elements,
    features: &TraceFeatures,
    structure: &Structure,
    part: &Part,
) -> String {
    let element = element_text(on, elements, part.element, part.share);
    let via = match structure.id {
        StructureId::Way(i) => match &features.way[i] {
            WayFeature::Via(via) => Some(via),
            WayFeature::Line(_) => None,
        },
        _ => None,
    };
    match (part.role, part.element, via) {
        (PartRole::Antipad, ElementId::Opening(i), Some(via)) => {
            let layer = via.layers.iter().find(|layer| layer.layer == elements.openings[i].layer);
            let radius_m = layer.and_then(|layer| layer.ground_radius_m);
            format!("antipad radius={}: {element}", radius_m.map_or("none".to_owned(), mm))
        }
        (PartRole::ReturnVia, ElementId::Via(i), Some(via)) => {
            format!("return {element} away={}", mm(via.distance_to_barrel(elements.vias[i].hole.center)))
        }
        (PartRole::OtherGroundVia, ElementId::Via(i), Some(via)) => {
            let away_m = via.distance_to_barrel(elements.vias[i].hole.center);
            format!("{element} away={}, doesn't join the planes of the return current", mm(away_m))
        }
        _ => element,
    }
}

/// How a structure uses an element.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ElementUse {
    pub structure: StructureId,
    pub kind: StructureKind,
    pub role: PartRole,
    /// That of the structure (metres).
    pub range_m: [f64; 2],
}

impl Structures {
    /// The structures that were made from the element `id`.
    pub fn uses_of(&self, id: ElementId) -> Vec<ElementUse> {
        let uses = self.all.iter().filter_map(|structure| {
            let part = structure.parts.iter().find(|part| part.element == id)?;
            let Structure { id, kind, range_m, .. } = *structure;
            Some(ElementUse { structure: id, kind, role: part.role, range_m })
        });
        uses.collect()
    }
}

impl OpeningRole {
    /// Why no structure has the opening. `None` if one has it.
    pub fn reason(&self) -> Option<&'static str> {
        match self {
            Self::Gap(_) | Self::Antipad(_) => None,
            Self::OtherHole => Some("around a hole of the signal where it stays on its layer"),
            Self::NoEnd => Some("it goes on for more than 6 mm beside the trace"),
            Self::TooShort => Some("less than 0.1 mm along the trace"),
            Self::OneSided => Some("the plane is only there on one side of it, so it is no gap"),
        }
    }
}
