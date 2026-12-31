//! [`Route`]: the way of a signal from port 1 to port 2, with all that it meets in order. It only says what is there. What
//! that is electrically comes after it, in [`TraceFeatures`](crate::TraceFeatures).
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

use pcb_import::{CopperFeature, FeatureRole, PcbBoard, geometry::sample_layer_point};

use crate::{
    elements::{AreaKind, Elements, mm, place},
    error::FeatureError,
    openings::{Opening, OpeningName, PlaneName, apart_m},
    path::{TracePath, TracePathItem, TraceSpan, ViaJump},
    patterns::Patterns,
    ports::PortFit,
    reference::ReferenceNets,
    setup::TraceSetup,
    stubs::{StubFeature, StubKind, find_stubs},
    via::height_m,
};

/// How far apart the places are where the planes are looked at (metres).
const STEP_M: f64 = 0.05e-3;
/// Smaller turns are rounding: a corner that is 1 µm off turns a short piece by about this much (radians).
const MIN_TURN: f64 = 0.02;
/// The pieces of an arc turn by less than this at each corner (radians).
const ARC_TURN: f64 = 0.27;
/// Widths that differ by less are the same (metres).
const SAME_WIDTH_M: f64 = 1.0e-6;
/// The two traces of a pair turn together if their corners are within this many times the distance between them, and their
/// angles within [`SAME_TURN`] (radians).
const TOGETHER: f64 = 3.0;
const SAME_TURN: f64 = 0.1;

/// The way of a trace or a pair, and what is on it. All `range_m` are in metres from port 1, with the height of the vias.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Route {
    /// The way itself.
    pub setup: TraceSetup,
    /// The nets that count as ground.
    pub references: ReferenceNets,
    /// Port 1 and port 2.
    pub ends: [RouteEnd; 2],
    /// One for each of [`TraceSetup::items`]. Each starts where the one before ends.
    pub legs: Vec<RouteLeg>,
    /// The closest planes above and below each of the legs, all along it. None for a via.
    #[serde(default)]
    pub planes: Vec<Vec<PlaneName>>,
    pub bends: Vec<Bend>,
    pub width_changes: Vec<WidthChange>,
    /// Pads on the way, and branches that lead away from it. Also without
    /// [`TraceConfig::branches`](crate::TraceConfig::branches).
    pub stubs: Vec<StubFeature>,
    /// Where the closest plane above or below has no copper.
    pub crossings: Vec<Crossing>,
    /// With the height of its vias (metres).
    pub length_m: f64,
}

/// Where a route starts or ends, and why there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteEnd {
    /// Along the whole first trace, as in [`TraceConfig::range_m`](crate::TraceConfig::range_m).
    pub along_m: f64,
    /// On the first trace (metres).
    pub at: [f64; 2],
    /// Stackup row.
    pub layer: usize,
    /// The pin that it is at. `None` if the board names none there, or if the port was moved away from it.
    pub pin: Option<String>,
    /// Whether a port of a 3D simulation fits there.
    pub fit: PortFit,
}

/// A stretch on one layer, or a via.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteLeg {
    /// Distance from port 1 (metres).
    pub start_m: f64,
    /// Of a pair, the mean of both (metres).
    pub length_m: f64,
    /// How much longer the second trace of a pair is than the first (metres).
    pub partner_longer_m: Option<f64>,
}

/// Where the way turns: at a corner, or along an arc.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bend {
    pub range_m: [f64; 2],
    /// Which trace of the pair turns. `None` if both do, or if there is only one.
    pub trace: Option<usize>,
    /// Its middle, on the first trace that turns (metres).
    pub at: [f64; 2],
    /// Stackup row.
    pub layer: usize,
    /// To the left as seen from above on the way from port 1, or to the right if negative (radians).
    pub angle_rad: f64,
    /// How much longer the second trace of a pair is than the first here (metres), if both turn. The outer one is longer.
    pub partner_longer_m: Option<f64>,
    /// The corner is on a pad, which the signal spreads over.
    pub is_on_pad: bool,
}

/// Where the trace gets wider or narrower: at once, or step by step in a taper.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WidthChange {
    pub range_m: [f64; 2],
    /// Which trace of the pair. `None` if both do, or if there is only one.
    pub trace: Option<usize>,
    /// Its middle (metres).
    pub at: [f64; 2],
    /// Stackup row.
    pub layer: usize,
    pub before_m: f64,
    pub after_m: f64,
}

/// A stretch without the plane that is the closest one above or below next to it. It is over an antipad, a slot or a hole of a
/// hatch, or past the edge of the plane.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Crossing {
    pub range_m: [f64; 2],
    /// Stackup row of the plane.
    pub layer: usize,
    pub trace_layer: usize,
    /// Whether the plane is there before it and after it. If not, `range_m` goes to where the trace starts or leaves the
    /// layer, such as at a via.
    pub has_plane: [bool; 2],
    /// The opening of the planes. `None` if it is past the edge of the planes of the layer.
    pub opening: Option<OpeningName>,
    /// Middle of the trace over it (metres).
    pub at: [f64; 2],
    /// Straight across the trace there.
    pub across: [f64; 2],
    /// Of the trace there.
    pub width_m: f64,
    /// Places on the trace over it, one after the other (metres).
    pub over: Vec<[f64; 2]>,
}

/// One thing that a signal meets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Met<'a> {
    Via(&'a ViaJump),
    Bend(&'a Bend),
    Width(&'a WidthChange),
    Stub(&'a StubFeature),
    Opening(&'a Crossing),
}

/// Where a signal meets something.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop<'a> {
    /// Both are the same for something without a length.
    pub range_m: [f64; 2],
    pub met: Met<'a>,
}

impl Stop<'_> {
    /// Its middle on the board (metres).
    pub fn at(&self) -> [f64; 2] {
        match self.met {
            Met::Via(jump) => jump.center,
            Met::Bend(bend) => bend.at,
            Met::Width(change) => change.at,
            Met::Stub(stub) => stub.at,
            Met::Opening(crossing) => crossing.at,
        }
    }

    /// Stackup row of the trace there. A via has that where the signal enters.
    pub fn layer(&self) -> usize {
        match self.met {
            Met::Via(jump) => jump.entry_layer,
            Met::Bend(bend) => bend.layer,
            Met::Width(change) => change.layer,
            Met::Stub(stub) => stub.layer,
            Met::Opening(crossing) => crossing.trace_layer,
        }
    }
}

/// A corner of a trace, or several that count together.
#[derive(Clone, Copy, Debug)]
struct Corner {
    /// Along the span (metres).
    s: [f64; 2],
    ends: [[f64; 2]; 2],
    /// The directions before and after it.
    ways: [[f64; 2]; 2],
    angle_rad: f64,
}

impl Corner {
    fn middle(&self, span: &TraceSpan) -> [f64; 2] {
        span.sample_at(0.5 * (self.s[0] + self.s[1])).0
    }
}

/// Where `span` turns. Corners closer together than it is wide between them count as one, and so do those of an arc.
fn corners(span: &TraceSpan) -> Vec<Corner> {
    let mut found: Vec<(Corner, f64)> = Vec::new();
    let mut before: Option<[f64; 2]> = None;
    let mut s = 0.0;
    // Since the last corner
    let mut width_m = 0.0;
    for (i, ends) in span.points.windows(2).enumerate() {
        let [a, b] = [ends[0], ends[1]];
        let length_m = apart_m(a, b);
        if length_m <= 1e-9 {
            continue;
        }
        let way = [0, 1].map(|k| (b[k] - a[k]) / length_m);
        if let Some(from) = before {
            let turn = (from[0] * way[1] - from[1] * way[0]).atan2(from[0] * way[0] + from[1] * way[1]);
            if turn.abs() > 1e-6 {
                let is_arc = |last: f64| last.abs() < ARC_TURN && turn.abs() < ARC_TURN && last * turn > 0.0;
                match found.last_mut() {
                    Some((corner, last)) if s - corner.s[1] <= width_m || is_arc(*last) => {
                        (corner.s[1], corner.ends[1], corner.ways[1]) = (s, a, way);
                        corner.angle_rad += turn;
                        *last = turn;
                    }
                    _ => found.push((Corner { s: [s; 2], ends: [a; 2], ways: [from, way], angle_rad: turn }, turn)),
                }
                width_m = 0.0;
            }
        }
        before = Some(way);
        width_m = span.widths_m.get(i).copied().unwrap_or(0.0).max(width_m);
        s += length_m;
    }
    found.into_iter().map(|(corner, _)| corner).filter(|corner| corner.angle_rad.abs() >= MIN_TURN).collect()
}

/// Where `span` changes its width: from where to where along it, and the widths before and after. Steps the same way that are
/// closer together than the trace is wide are one taper.
fn steps(span: &TraceSpan) -> Vec<([f64; 2], [f64; 2])> {
    let mut found: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut before: Option<f64> = None;
    let mut s = 0.0;
    for (ends, &width_m) in span.points.windows(2).zip(&span.widths_m) {
        let length_m = apart_m(ends[0], ends[1]);
        if length_m <= 1e-9 {
            continue;
        }
        if let Some(from) = before.filter(|from| (from - width_m).abs() > SAME_WIDTH_M) {
            match found.last_mut() {
                Some((range, widths))
                    if s - range[1] <= from && (widths[1] - widths[0]) * (width_m - from) > 0.0 =>
                {
                    (range[1], widths[1]) = (s, width_m);
                }
                _ => found.push(([s; 2], [from, width_m])),
            }
        }
        before = Some(width_m);
        s += length_m;
    }
    found
}

/// Puts what the two traces of a pair do together side by side. The rest is left alone, with its trace.
fn joined<T: Copy>(first: Vec<T>, second: Vec<T>, is_same: impl Fn(&T, &T) -> bool) -> Vec<(Option<T>, Option<T>)> {
    let mut rest = second;
    let mut out = Vec::new();
    for one in first {
        let other = rest.iter().position(|other| is_same(&one, other)).map(|i| rest.remove(i));
        out.push((Some(one), other));
    }
    out.extend(rest.into_iter().map(|other| (None, Some(other))));
    out
}

/// A stretch on one layer, with its place on the route.
struct Line<'a> {
    leg: RouteLeg,
    span: &'a TraceSpan,
    partner: Option<&'a TraceSpan>,
}

impl Line<'_> {
    /// From port 1, for distances along one of its spans.
    fn range_m(&self, span: &TraceSpan, s: [f64; 2]) -> [f64; 2] {
        s.map(|s| self.leg.start_m + s / span.length_m.max(1e-12) * self.leg.length_m)
    }

    /// Whether two places on its spans are next to each other.
    fn is_beside(&self, at: [f64; 2], other: [f64; 2]) -> bool {
        let apart = self.partner.map_or(0.0, |partner| partner.closest_point(at).1);
        apart_m(at, other) <= TOGETHER * apart
    }

    fn bends(&self, elements: &Elements, nets: &[String]) -> Vec<Bend> {
        let layer = self.span.layer;
        let is_on_pad = |at: [f64; 2]| {
            elements.areas.iter().any(|area| {
                area.layer == layer
                    && matches!(area.kind, AreaKind::Pad { .. })
                    && area.net.as_ref().is_some_and(|net| nets.contains(net))
                    && area.shape.contains_point(at)
            })
        };
        let bend = |corner: &Corner, span: &TraceSpan, trace: Option<usize>| {
            let at = corner.middle(span);
            Bend {
                range_m: self.range_m(span, corner.s),
                trace,
                at,
                layer,
                angle_rad: corner.angle_rad,
                partner_longer_m: None,
                is_on_pad: is_on_pad(at),
            }
        };
        let Some(partner) = self.partner else {
            return corners(self.span).iter().map(|corner| bend(corner, self.span, None)).collect();
        };
        let is_same = |a: &Corner, b: &Corner| {
            (a.angle_rad - b.angle_rad).abs() <= SAME_TURN && self.is_beside(a.middle(self.span), b.middle(partner))
        };
        let both = joined(corners(self.span), corners(partner), is_same);
        both.iter()
            .filter_map(|both| {
                Some(match both {
                    (Some(a), Some(b)) => {
                        // From level with each other before it to level with each other after it
                        let ahead = |i: usize| (0..2).map(|k| (b.ends[i][k] - a.ends[i][k]) * a.ways[i][k]).sum::<f64>();
                        let longer_m = (b.s[1] - b.s[0]) - (a.s[1] - a.s[0]) + ahead(0) - ahead(1);
                        Bend { partner_longer_m: Some(longer_m), ..bend(a, self.span, None) }
                    }
                    (Some(a), None) => bend(a, self.span, Some(0)),
                    (None, Some(b)) => bend(b, partner, Some(1)),
                    (None, None) => return None,
                })
            })
            .collect()
    }

    fn width_changes(&self) -> Vec<WidthChange> {
        type Step = ([f64; 2], [f64; 2]);
        let middle = |span: &TraceSpan, [from, to]: [f64; 2]| span.sample_at(0.5 * (from + to)).0;
        let change = |(range, widths): &Step, span: &TraceSpan, trace: Option<usize>| WidthChange {
            range_m: self.range_m(span, *range),
            trace,
            at: middle(span, *range),
            layer: span.layer,
            before_m: widths[0],
            after_m: widths[1],
        };
        let Some(partner) = self.partner else {
            return steps(self.span).iter().map(|step| change(step, self.span, None)).collect();
        };
        let is_same = |a: &Step, b: &Step| {
            (0..2).all(|i| (a.1[i] - b.1[i]).abs() <= SAME_WIDTH_M)
                && self.is_beside(middle(self.span, a.0), middle(partner, b.0))
        };
        let both = joined(steps(self.span), steps(partner), is_same);
        both.iter()
            .filter_map(|(a, b)| match (a, b) {
                (Some(a), b) => Some(change(a, self.span, b.is_none().then_some(0))),
                (None, b) => b.as_ref().map(|b| change(b, partner, Some(1))),
            })
            .collect()
    }

    /// Looks for the closest plane on each side, all along the way. Gives those, and where they are open.
    fn planes(
        &self,
        board: &PcbBoard,
        elements: &Elements,
        references: &ReferenceNets,
    ) -> (Vec<PlaneName>, Vec<Crossing>) {
        let trace_layer = self.span.layer;
        let steps = (self.leg.length_m / STEP_M).ceil().max(1.0) as usize;
        let points: Vec<(f64, [f64; 2], [f64; 2])> = (0..=steps)
            .map(|i| {
                let along = i as f64 / steps as f64;
                let (at, across) = self.span.cut_at(self.partner, along);
                (self.leg.start_m + along * self.leg.length_m, at, across)
            })
            .collect();
        let (mut min, mut max) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (_, p, _) in &points {
            (min, max) = ([0, 1].map(|i| min[i].min(p[i])), [0, 1].map(|i| max[i].max(p[i])));
        }
        let near = |row: usize| -> Vec<&CopperFeature> {
            let features = board.layer_by_row(row).map_or(&[][..], |layer| &layer.features);
            let is_near = |feat: &&CopperFeature| {
                let (a, b) = feat.shape.aabb();
                (0..2).all(|i| a[i] <= max[i] && b[i] >= min[i])
            };
            features.iter().filter(is_near).collect()
        };
        let mut rows: Vec<usize> = board.layers.iter().map(|layer| layer.stackup_row).collect();
        rows.sort_unstable();
        let above: Vec<usize> = rows.iter().rev().copied().filter(|&row| row < trace_layer).collect();
        let below: Vec<usize> = rows.iter().copied().filter(|&row| row > trace_layer).collect();
        let (mut planes, mut found) = (Vec::new(), Vec::new());
        for side in [above, below] {
            let layers: Vec<(usize, Vec<&CopperFeature>)> = side.iter().map(|&row| (row, near(row))).collect();
            // The closest plane at each point
            let mut closest: Vec<Option<usize>> = Vec::with_capacity(points.len());
            for (_, p, _) in &points {
                let ground = layers.iter().enumerate().find_map(|(i, (row, features))| {
                    let (net, role) = sample_layer_point(features.iter().copied(), *p)?;
                    let is_ground = role == FeatureRole::Pour && references.holds_copper(net, role);
                    is_ground.then_some((i, *row, net))
                });
                closest.push(ground.map(|(i, ..)| i));
                if let Some((_, layer, net)) = ground
                    && !planes.iter().any(|plane: &PlaneName| plane.layer == layer && plane.net.as_deref() == net)
                {
                    planes.push(PlaneName { layer, net: net.map(str::to_owned) });
                }
            }
            for (plane, start, end) in without_plane(&closest) {
                let has_plane = [start > 0, end < points.len()];
                let halfway = |i: usize| 0.5 * (points[i - 1].0 + points[i].0);
                let from_m = if has_plane[0] { halfway(start) } else { points[0].0 };
                let to_m = if has_plane[1] { halfway(end) } else { points[steps].0 };
                let over: Vec<[f64; 2]> = points[start..end].iter().map(|point| point.1).collect();
                let middle = ((start + end) / 2).min(steps);
                let (_, at, across) = points[middle];
                let along = middle as f64 / steps as f64;
                let layer = layers[plane].0;
                found.push(Crossing {
                    range_m: [from_m, to_m],
                    layer,
                    trace_layer,
                    has_plane,
                    opening: over.iter().find_map(|&p| elements.opening_at(layer, p)).map(Opening::name),
                    at,
                    across,
                    width_m: self.span.sample_at(along * self.span.length_m).2,
                    over,
                });
            }
        }
        (planes, found)
    }
}

/// Where the closest plane is missing, from `closest` at each point: which one, the first point without it, and the first that
/// has it again. It is at least on one side.
fn without_plane(closest: &[Option<usize>]) -> Vec<(usize, usize, usize)> {
    let is_further = |here: Option<usize>, plane: usize| here.is_none_or(|here| here > plane);
    let mut found = Vec::new();
    let n = closest.len();
    let mut k = 1;
    while k < n {
        let Some(plane) = closest[k - 1].filter(|&plane| is_further(closest[k], plane)) else {
            k += 1;
            continue;
        };
        let back = (k..n).find(|&i| !is_further(closest[i], plane));
        found.push((plane, k, back.unwrap_or(n)));
        // Without it, one that is further away can be missing after it
        k = back.unwrap_or(k) + 1;
    }
    // Those that are missing from the start on
    let mut first = closest[0];
    for (k, &here) in closest.iter().enumerate().skip(1) {
        if let Some(plane) = here.filter(|&plane| is_further(first, plane)) {
            found.push((plane, 0, k));
            first = here;
        }
    }
    found
}

impl Route {
    /// Follows the way of `setup`.
    pub fn find(board: &PcbBoard, setup: &TraceSetup) -> Result<Self, FeatureError> {
        Self::of(board, &Elements::find(board), setup)
    }

    /// The same with the elements of the board, if they are known.
    pub fn of(board: &PcbBoard, elements: &Elements, setup: &TraceSetup) -> Result<Self, FeatureError> {
        scope::scope!("Route::of");
        let references = setup.references(board)?;
        let nets = setup.nets();
        let mut route = Self {
            ends: ends_of(board, setup)?,
            legs: Vec::new(),
            planes: Vec::new(),
            bends: Vec::new(),
            width_changes: Vec::new(),
            stubs: setup.paths.iter().enumerate().flat_map(|(i, path)| find_stubs(path, i)).collect(),
            crossings: Vec::new(),
            length_m: 0.0,
            setup: setup.clone(),
            references,
        };
        for (_, item, partner) in setup.items() {
            let start_m = route.length_m;
            let leg = match (item, partner) {
                (TracePathItem::ViaJump(jump), _) => {
                    RouteLeg { start_m, length_m: height_m(board, jump), partner_longer_m: None }
                }
                (TracePathItem::Span(span), Some(TracePathItem::Span(partner))) => RouteLeg {
                    start_m,
                    length_m: 0.5 * (span.length_m + partner.length_m),
                    partner_longer_m: Some(partner.length_m - span.length_m),
                },
                (TracePathItem::Span(span), _) => RouteLeg { start_m, length_m: span.length_m, partner_longer_m: None },
            };
            let mut planes = Vec::new();
            if let TracePathItem::Span(span) = item {
                let partner = match partner {
                    Some(TracePathItem::Span(partner)) => Some(partner),
                    _ => None,
                };
                let line = Line { leg, span, partner };
                route.bends.extend(line.bends(elements, &nets));
                route.width_changes.extend(line.width_changes());
                let (closest, crossings) = line.planes(board, elements, &route.references);
                planes = closest;
                route.crossings.extend(crossings);
            }
            route.planes.push(planes);
            route.length_m += leg.length_m;
            route.legs.push(leg);
        }
        Ok(route)
    }

    /// All that the signal meets, in its order.
    pub fn stops(&self) -> Vec<Stop<'_>> {
        let vias = self.setup.items().zip(&self.legs).filter_map(|((_, item, _), leg)| match item {
            TracePathItem::ViaJump(jump) => {
                Some(Stop { range_m: [leg.start_m, leg.start_m + leg.length_m], met: Met::Via(jump) })
            }
            TracePathItem::Span(_) => None,
        });
        let bends = self.bends.iter().map(|bend| Stop { range_m: bend.range_m, met: Met::Bend(bend) });
        let widths = self.width_changes.iter().map(|change| Stop { range_m: change.range_m, met: Met::Width(change) });
        let stubs = self.stubs.iter().map(|stub| Stop { range_m: [self.stub_at_m(stub); 2], met: Met::Stub(stub) });
        let crossings = self.crossings.iter().map(|crossing| Stop { range_m: crossing.range_m, met: Met::Opening(crossing) });
        let mut stops: Vec<Stop<'_>> = vias.chain(bends).chain(widths).chain(stubs).chain(crossings).collect();
        // What is in the same place stays in this order, and not in that of rounding
        stops.sort_by_key(|stop| (stop.range_m[0] * 1e9).round() as i64);
        stops
    }

    /// The stretches on one layer, with the index of each in [`Self::legs`].
    fn lines(&self) -> impl Iterator<Item = (usize, Line<'_>)> {
        self.setup.items().zip(&self.legs).filter_map(|((i, item, partner), &leg)| {
            let TracePathItem::Span(span) = item else { return None };
            let partner = match partner {
                Some(TracePathItem::Span(partner)) => Some(partner),
                _ => None,
            };
            Some((i, Line { leg, span, partner }))
        })
    }

    /// Distance of a stub from port 1 (metres).
    fn stub_at_m(&self, stub: &StubFeature) -> f64 {
        self.lines().nth(stub.line).map_or(0.0, |(_, line)| line.leg.start_m + stub.along * line.leg.length_m)
    }

    /// How much longer the second trace of a pair is than the first, all in all (metres).
    pub fn partner_longer_m(&self) -> Option<f64> {
        let mut longer = self.legs.iter().filter_map(|leg| leg.partner_longer_m).peekable();
        longer.peek()?;
        Some(longer.sum())
    }

    /// From port 1, for the distance along the whole first trace that ports are counted in. `None` if that is before port 1
    /// or after port 2.
    pub fn from_port_m(&self, along_m: f64) -> Option<f64> {
        let mut start = self.ends[0].along_m;
        for (_, line) in self.lines() {
            let s = along_m - start;
            if s >= -1e-9 && s <= line.span.length_m + 1e-9 {
                return Some(line.range_m(line.span, [s; 2])[0]);
            }
            start += line.span.length_m;
        }
        None
    }

    /// The place on the route that is closest to `at` on the layer of stackup row `layer`: how far along the whole first trace
    /// it is, as for a port, and how far its centre line is from `at` (metres). Of a pair, `at` may be on either trace.
    pub fn along_at(&self, layer: usize, at: [f64; 2]) -> Option<(f64, f64)> {
        let mut start = self.ends[0].along_m;
        let mut best: Option<(f64, f64)> = None;
        for (_, line) in self.lines() {
            for span in std::iter::once(line.span).chain(line.partner).filter(|span| span.layer == layer) {
                let (on, away_m) = span.closest_point(at);
                if best.is_none_or(|(_, closest)| away_m < closest) {
                    best = Some((start + span.level_on(line.span, span.distance_along(on)), away_m));
                }
            }
            start += line.span.length_m;
        }
        best
    }

    /// Where the first trace is at a distance along the whole of it, as for a port: the place, its stackup row and the width.
    pub fn place_at(&self, along_m: f64) -> Option<([f64; 2], usize, f64)> {
        let mut start = self.ends[0].along_m;
        for (_, line) in self.lines() {
            let s = along_m - start;
            if s >= -1e-9 && s <= line.span.length_m + 1e-9 {
                let (at, _, width_m) = line.span.sample_at(s);
                return Some((at, line.span.layer, width_m));
            }
            start += line.span.length_m;
        }
        None
    }

    /// The centre lines from one distance along the whole first trace to another, each with its stackup row. Those of a pair
    /// are level with each other.
    pub fn lines_between(&self, [from, to]: [f64; 2]) -> Vec<(usize, Vec<[f64; 2]>)> {
        let mut found = Vec::new();
        let mut start = self.ends[0].along_m;
        for (_, line) in self.lines() {
            let part = [(from - start).max(0.0), (to - start).min(line.span.length_m)];
            start += line.span.length_m;
            if part[1] <= part[0] {
                continue;
            }
            for span in std::iter::once(line.span).chain(line.partner) {
                let [a, b] = part.map(|s| line.span.level_on(span, s));
                found.push((span.layer, span.part(a, b).points));
            }
        }
        found
    }

    /// Where the traces of a pair run side by side, as the `patterns` of its board say. Empty if they are none there.
    pub fn beside_m(&self, patterns: &Patterns) -> Vec<[f64; 2]> {
        let nets = self.setup.nets();
        let [first, second] = nets.as_slice() else { return Vec::new() };
        let Some(pair) = patterns.pair_of(first).filter(|pair| pair.has(second)) else { return Vec::new() };
        let own = usize::from(pair.nets[0] != *first);
        let mut found: Vec<[f64; 2]> = Vec::new();
        for (_, line) in self.lines() {
            for stretch in pair.stretches.iter().filter(|stretch| stretch.layer == line.span.layer) {
                let ends = stretch.parts.iter().flat_map(|part| part.lines[own]);
                let on_line = ends.filter(|&p| line.span.closest_point(p).1 < 1e-6).map(|p| line.span.distance_along(p));
                let range = on_line.fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], s| [a.min(s), b.max(s)]);
                if range[1] > range[0] {
                    found.push(line.range_m(line.span, range));
                }
            }
        }
        found.sort_by(|a, b| a[0].total_cmp(&b[0]));
        found
    }

    /// All of it, one per line, in millimetres and degrees.
    pub fn to_text(&self, board: &PcbBoard) -> String {
        let on = |row: usize| board.layer_by_row(row).map_or("?", |layer| &layer.name);
        let nets = self.setup.nets();
        let of = |trace: Option<usize>| trace.map_or(String::new(), |i| format!(" {}", nets[i]));
        let range = |[from, to]: [f64; 2]| if to > from { format!("{},{}", mm(from), mm(to)) } else { mm(from) };
        let longer = |longer_m: Option<f64>| longer_m.map_or(String::new(), |m| format!(" partner_longer={}", mm(m)));
        let mut out = String::new();
        let mut line = |text: String| writeln!(out, "{text}").expect("a String takes all text");
        line(format!("route {} length={}{}", nets.join(" "), mm(self.length_m), longer(self.partner_longer_m())));
        let end = |i: usize| {
            let RouteEnd { along_m, at, layer, pin, fit } = &self.ends[i];
            let pin = pin.as_deref().unwrap_or("none");
            format!("port {} along={} at={} {} pin={pin}: {fit}", i + 1, mm(*along_m), place(*at), on(*layer))
        };
        line(end(0));
        for stop in self.stops() {
            let (at, trace_on) = (place(stop.at()), on(stop.layer()));
            let what = match stop.met {
                Met::Via(jump) => format!("via to {}", on(jump.exit_layer)),
                Met::Bend(bend) => {
                    let pad = if bend.is_on_pad { " on a pad" } else { "" };
                    let angle = bend.angle_rad.to_degrees();
                    format!("bend{}{pad} angle={angle:.2}{}", of(bend.trace), longer(bend.partner_longer_m))
                }
                Met::Width(change) => {
                    format!("width{} from={} to={}", of(change.trace), mm(change.before_m), mm(change.after_m))
                }
                Met::Stub(stub) => match &stub.kind {
                    StubKind::Pad(_) => format!("pad {}", stub.net),
                    StubKind::Branch(branch) => format!("branch {} length={}", stub.net, mm(branch.length_m())),
                },
                Met::Opening(crossing) => {
                    let opening = crossing.opening.map_or("none".to_owned(), |name| place(name.center));
                    let end = match crossing.has_plane {
                        [true, true] => "",
                        [_, false] => ", up to the end on this layer",
                        [false, true] => ", from the start on this layer",
                    };
                    format!("over {} opening={opening}{end}", on(crossing.layer))
                }
            };
            line(format!("  {} at={at} {trace_on}: {what}", range(stop.range_m)));
        }
        line(end(1));
        out
    }
}

/// Where the ports are, and why there.
fn ends_of(board: &PcbBoard, setup: &TraceSetup) -> Result<[RouteEnd; 2], FeatureError> {
    let no_trace = || FeatureError::PathNotFound("the route has no traces".into());
    let first: &TracePath = setup.paths.first().ok_or_else(no_trace)?;
    let places = first.ends().ok_or_else(no_trace)?;
    let fits = setup.fits_at_ends(board)?;
    // The pins are those of the whole path, which this may only be a part of
    let whole_m = match setup.config.range_m {
        Some(_) => setup.whole(board)?.paths[0].total_planar_length_m,
        None => first.total_planar_length_m,
    };
    let from_m = setup.config.range_m.map_or(0.0, |range| range[0]);
    let along = [from_m, from_m + first.total_planar_length_m];
    let is_at_pin = [along[0] <= 1e-6, along[1] >= whole_m - 1e-6];
    Ok([0, 1].map(|i| RouteEnd {
        along_m: along[i],
        at: places[i].0,
        layer: places[i].1,
        pin: first.coverage.ends[i].clone().filter(|_| is_at_pin[i]),
        fit: fits[i],
    }))
}
