//! Trace path extraction across copper layers and PTH via jumps.
//!
//! Finds the way between two ends of a net in the graph of its copper, as an ordered path of alternating [`TracePathItem::Span`]s and
//! [`TracePathItem::ViaJump`]s from start to end.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use pcb_import::{
    CopperShape, DrillHole, PcbBoard, PortSpec,
    geometry::{hypot2, point_to_segment_dist},
};

use crate::{
    elements::{AreaKind, CopperArea, Elements, closest_on},
    error::FeatureError,
    net_graph::{EdgeKind, NetGraph},
    stubs::{center_of, is_around_a_hole},
};

/// Shorter stretches of a trace than this don't count (metres).
pub(crate) const MIN_SPAN_M: f64 = 1.0e-6;

/// One continuous trace span on a single copper layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceSpan {
    /// Copper stackup row index.
    pub layer: usize,
    /// Ordered centerline vertices along this span (metres).
    pub points: Vec<[f64; 2]>,
    /// Segment width for each edge `points[i] -> points[i+1]` (metres).
    pub widths_m: Vec<f64>,
    /// Total arc length of this span (metres).
    pub length_m: f64,
}

impl TraceSpan {
    /// Evaluates `(position, unit_tangent, width_m)` at distance `s` along this span (`0 <= s <= length_m`).
    pub fn sample_at(&self, s: f64) -> ([f64; 2], [f64; 2], f64) {
        let mut rem = s.clamp(0.0, self.length_m);
        for (idx, seg) in self.points.windows(2).enumerate() {
            let dx = seg[1][0] - seg[0][0];
            let dy = seg[1][1] - seg[0][1];
            let len = hypot2(dx, dy);
            let w = self.widths_m.get(idx).copied().unwrap_or(0.2e-3);
            if len <= 1e-12 {
                continue;
            }
            if rem <= len || idx + 1 == self.points.len() - 1 {
                let t = (rem / len).clamp(0.0, 1.0);
                let p = [seg[0][0] + t * dx, seg[0][1] + t * dy];
                let tan = [dx / len, dy / len];
                return (p, tan, w);
            }
            rem -= len;
        }
        let p = self.points.first().copied().unwrap_or([0.0, 0.0]);
        (p, [1.0, 0.0], self.widths_m.first().copied().unwrap_or(0.2e-3))
    }

    /// Projects `query` onto the closest point on this span, returning `(closest_point, distance_m)`.
    pub fn closest_point(&self, query: [f64; 2]) -> ([f64; 2], f64) {
        let mut best_p = self.points.first().copied().unwrap_or(query);
        let mut best_d = f64::INFINITY;
        for seg in self.points.windows(2) {
            let ab = [seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]];
            let len2 = ab[0] * ab[0] + ab[1] * ab[1];
            let t = if len2 <= 1e-24 {
                0.0
            } else {
                (((query[0] - seg[0][0]) * ab[0] + (query[1] - seg[0][1]) * ab[1]) / len2)
                    .clamp(0.0, 1.0)
            };
            let p = [seg[0][0] + t * ab[0], seg[0][1] + t * ab[1]];
            let d = hypot2(query[0] - p[0], query[1] - p[1]);
            if d < best_d {
                best_d = d;
                best_p = p;
            }
        }
        (best_p, best_d)
    }
}

/// Where a cut goes through both traces of a pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairPoint {
    pub on_span: [f64; 2],
    pub on_partner: [f64; 2],
}

impl TraceSpan {
    /// The point of `partner` that is level with distance `s` along this span: the line through both is
    /// perpendicular to the mean direction of the two traces. Their middle is then on the pair's
    /// centre line, also where the pair bends or fans out. The closest point isn't, as it stays at the
    /// corner of a bend.
    pub fn pair_at(&self, partner: &TraceSpan, s: f64) -> PairPoint {
        /// Steps on either side of the closest point to search.
        const STEPS: i32 = 60;
        let (pos, tangent, _) = self.sample_at(s);
        let (closest, distance) = partner.closest_point(pos);
        let closest_s = partner.distance_along(closest);
        // How far ahead of `pos` the partner is there
        let ahead = |s: f64| {
            let (other, other_tangent, _) = partner.sample_at(s);
            let mean = [tangent[0] + other_tangent[0], tangent[1] + other_tangent[1]];
            (other[0] - pos[0]) * mean[0] + (other[1] - pos[1]) * mean[1]
        };
        let at = |i: i32| {
            let reach = 1.5 * distance.max(1e-5);
            (closest_s + reach * f64::from(i) / f64::from(STEPS)).clamp(0.0, partner.length_m)
        };
        // Near a bend there can be two such places. The right one is about as far along the partner, from
        // the start, or from the end if one of the two has a detour in between to match their lengths.
        let mismatch = |other: f64| {
            let from_end = (partner.length_m - other) - (self.length_m - s);
            (other - s).abs().min(from_end.abs())
        };
        let mut level: Option<f64> = None;
        for i in -STEPS..STEPS {
            let [mut behind, mut past] = [at(i), at(i + 1)];
            if past <= behind || ahead(behind) > 0.0 || ahead(past) < 0.0 {
                continue;
            }
            for _ in 0..30 {
                let half = 0.5 * (behind + past);
                if ahead(half) <= 0.0 { behind = half } else { past = half }
            }
            if level.is_none_or(|best| mismatch(behind) < mismatch(best)) {
                level = Some(behind);
            }
        }
        // At the ends, one trace can reach a little further than the other
        let on_partner = level.map_or(closest, |s| partner.sample_at(s).0);
        PairPoint { on_span: pos, on_partner }
    }

    /// Distance along this span to `point`, which is on it (metres).
    pub fn distance_along(&self, point: [f64; 2]) -> f64 {
        let (mut nearest, mut along, mut start) = (f64::INFINITY, 0.0, 0.0);
        for seg in self.points.windows(2) {
            let from_start = hypot2(point[0] - seg[0][0], point[1] - seg[0][1]);
            let distance = point_to_segment_dist(point, seg[0], seg[1]);
            let length = hypot2(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]);
            if distance < nearest {
                nearest = distance;
                along = start + from_start.min(length);
            }
            start += length;
        }
        along
    }
}

impl TraceSpan {
    /// Centre and direction of the cut at `along` this span, from 0 to 1, or of the pair with `partner`.
    pub fn cut_at(&self, partner: Option<&TraceSpan>, along: f64) -> ([f64; 2], [f64; 2]) {
        let s = along * self.length_m;
        let (pos, tangent, _) = self.sample_at(s);
        let across = [-tangent[1], tangent[0]];
        let Some(partner) = partner else {
            return (pos, across);
        };
        let PairPoint { on_span: p, on_partner: n } = self.pair_at(partner, s);
        let center = [0.5 * (p[0] + n[0]), 0.5 * (p[1] + n[1])];
        let distance = hypot2(p[0] - n[0], p[1] - n[1]);
        if distance <= 1e-6 {
            return (center, across);
        }
        (center, [(p[0] - n[0]) / distance, (p[1] - n[1]) / distance])
    }

    /// Distance along `other` to what is level with `s` along this span: the ends go with the ends (metres).
    pub(crate) fn level_on(&self, other: &TraceSpan, s: f64) -> f64 {
        if s <= MIN_SPAN_M {
            0.0
        } else if s >= self.length_m - MIN_SPAN_M {
            other.length_m
        } else if other == self {
            s
        } else {
            other.distance_along(self.pair_at(other, s).on_partner)
        }
    }

    /// The stretch from `from` to `to` along this span (metres).
    pub fn part(&self, from: f64, to: f64) -> Self {
        let ends = [from, to].map(|s| self.sample_at(s).0);
        let (mut points, mut widths_m, mut start) = (vec![ends[0]], Vec::new(), 0.0);
        for (seg, &width_m) in self.points.windows(2).zip(&self.widths_m) {
            let end = start + hypot2(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]);
            if end > from + 1e-9 && start < to - 1e-9 {
                points.push(if end < to { seg[1] } else { ends[1] });
                widths_m.push(width_m);
            }
            start = end;
        }
        Self { layer: self.layer, points, widths_m, length_m: to - from }
    }
}

/// One vertical via transition along a traced net.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaJump {
    pub center: [f64; 2],
    pub drill: DrillHole,
    pub entry_layer: usize,
    pub exit_layer: usize,
}

/// Ordered element along a single-ended trace path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TracePathItem {
    Span(TraceSpan),
    ViaJump(ViaJump),
}

/// Complete ordered path for one net from start to end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TracePath {
    pub net: String,
    pub items: Vec<TracePathItem>,
    pub total_planar_length_m: f64,
    pub coverage: PathCoverage,
    /// What hangs off the path.
    pub branches: Vec<Branch>,
    /// The pads that the path goes over or ends in, and the teardrops there. Without the pads of vias.
    pub pads: Vec<PathPad>,
}

/// One of [`TracePath::pads`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathPad {
    pub layer: usize,
    pub shape: CopperShape,
}

/// Copper of the net that leads away from its path and ends somewhere, such as at a part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    /// Where it leaves the path, on the centre line of the trace (metres).
    pub at: [f64; 2],
    pub layer: usize,
    /// Each comes after the one that it goes on from.
    pub pieces: Vec<BranchPiece>,
}

/// One way on in a [`Branch`], and the pads at its far end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BranchPiece {
    /// Index of the piece that it goes on from. `None` at the path.
    pub from: Option<usize>,
    pub layer: usize,
    pub start: [f64; 2],
    pub end: [f64; 2],
    /// Width of the trace (metres). `None` for a via or a way across a pad, which have no length of trace.
    pub width_m: Option<f64>,
    /// The hole that it goes through, if it is a via.
    pub via: Option<DrillHole>,
    pub pads: Vec<CopperShape>,
    /// What its trace goes over on the way.
    #[serde(default)]
    pub loads: Vec<BranchLoad>,
}

/// A pad without a pin name, or a teardrop, on the way of a [`BranchPiece`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BranchLoad {
    pub shape: CopperShape,
    /// Where its middle is, from 0 at the start of the piece to 1 at its end.
    pub along: f64,
    pub is_teardrop: bool,
}

impl Branch {
    /// Of all its traces (metres).
    pub fn length_m(&self) -> f64 {
        let traces = self.pieces.iter().filter(|piece| piece.width_m.is_some());
        traces.map(|piece| hypot2(piece.end[0] - piece.start[0], piece.end[1] - piece.start[1])).sum()
    }
}

impl TracePath {
    /// Around the middle of its traces and vias (metres).
    pub fn bounds_m(&self) -> Option<([f64; 2], [f64; 2])> {
        let points = self.items.iter().flat_map(|item| match item {
            TracePathItem::Span(span) => span.points.as_slice(),
            TracePathItem::ViaJump(via) => std::slice::from_ref(&via.center),
        });
        let first = *points.clone().next()?;
        Some(points.fold((first, first), |(min, max), p| {
            ([0, 1].map(|k| min[k].min(p[k])), [0, 1].map(|k| max[k].max(p[k])))
        }))
    }

    /// The same path from its end to its start.
    pub fn reversed(mut self) -> Self {
        self.items.reverse();
        self.coverage.ends.reverse();
        for item in &mut self.items {
            match item {
                TracePathItem::Span(span) => {
                    span.points.reverse();
                    span.widths_m.reverse();
                }
                TracePathItem::ViaJump(via) => {
                    std::mem::swap(&mut via.entry_layer, &mut via.exit_layer);
                }
            }
        }
        self
    }

    pub fn spans(&self) -> impl Iterator<Item = &TraceSpan> {
        self.items.iter().filter_map(|item| match item {
            TracePathItem::Span(span) => Some(span),
            TracePathItem::ViaJump(_) => None,
        })
    }

    /// Where the path starts and ends, and on which stackup rows. `None` if it has no traces.
    pub fn ends(&self) -> Option<[([f64; 2], usize); 2]> {
        let (first, last) = (self.spans().next()?, self.spans().last()?);
        Some([(*first.points.first()?, first.layer), (*last.points.last()?, last.layer)])
    }
}

/// How a path was chosen, and what it leaves out.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PathCoverage {
    /// The pins at its start and end, such as `U4.29`, where the board names them.
    pub ends: [Option<String>; 2],
    /// The other pins of the net.
    pub other_pins: Vec<String>,
    /// Those of [`Self::other_pins`] that no copper connects to the path.
    pub unconnected_pins: Vec<String>,
    /// Length of the net's traces on branches that the path doesn't take (metres).
    pub branch_length_m: f64,
    /// How much of the path goes straight across pads and pours instead of along a trace (metres).
    pub across_copper_m: f64,
}

/// The pins of `net`, such as `U4.29`: part and pad.
pub fn net_pins(board: &PcbBoard, net: &str) -> Vec<String> {
    NetGraph::new(&Elements::of_net(board, net), net).pins.into_iter().map(|(name, _)| name).collect()
}

/// A place on the board: a position and a stackup row.
type Place = ([f64; 2], usize);

/// Extracts an ordered [`TracePath`] for `net` across all copper layers and PTH vias in `board`.
///
/// If `start_hint` / `end_hint` are `None`, matching [`PortSpec`] entries in `board.ports` are
/// used when present. Otherwise the path is the one between the two pins that are furthest apart
/// along the traces, where pins of parts with more than two count first: a resistor or capacitor is
/// more often beside the signal's way than at its end. Without named pins, it is between the ends of
/// traces. It is always the shortest way, and starts at the left.
pub fn extract_trace_path(
    board: &PcbBoard,
    net: &str,
    start_hint: Option<Place>,
    end_hint: Option<Place>,
) -> Result<TracePath, FeatureError> {
    let (elements, graph) = net_graph(board, net)?;
    let (port_start, port_end) = ports_for_net(board, net);
    if let (Some(start), Some(end)) = (start_hint.or(port_start), end_hint.or(port_end)) {
        let ends = [start, end].map(|place| graph.nearest_node(place).into_iter().collect::<Vec<_>>());
        return path_between(board, &elements, net, &graph, &ends[0], &ends[1]);
    }

    let [start, end] = furthest_pins(board, &graph)
        .or_else(|| furthest_apart(&graph, graph.loose_ends().into_iter().map(|node| (0, vec![node])).collect()))
        .ok_or_else(|| FeatureError::PathNotFound(format!("net '{net}' has fewer than 2 trace endpoints")))?;
    let left_first = |a: &[usize], b: &[usize]| {
        let [a, b] = [a, b].map(|nodes| graph.nodes[nodes[0]].pos);
        a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])).is_le()
    };
    if left_first(&start, &end) {
        path_between(board, &elements, net, &graph, &start, &end)
    } else {
        path_between(board, &elements, net, &graph, &end, &start)
    }
}

/// The path of `net` between two places by name: a pin such as `U4.29`, or a part such as `U4` for the
/// nearest of its pins.
pub fn extract_path_between(
    board: &PcbBoard,
    net: &str,
    start: &str,
    end: &str,
) -> Result<TracePath, FeatureError> {
    let (elements, graph) = net_graph(board, net)?;
    let find = |name: &str| {
        let is_it = |pin: &str| pin == name || part_of(pin) == name;
        let nodes: Vec<usize> =
            graph.pins.iter().filter(|(pin, _)| is_it(pin)).flat_map(|(_, nodes)| nodes.clone()).collect();
        if nodes.is_empty() {
            let pins: Vec<&str> = graph.pins.iter().map(|(pin, _)| pin.as_str()).collect();
            return Err(FeatureError::PathNotFound(format!(
                "'{name}' has no pin on net '{net}', which has {}",
                if pins.is_empty() { "no named pins".into() } else { pins.join(", ") }
            )));
        }
        Ok(nodes)
    };
    path_between(board, &elements, net, &graph, &find(start)?, &find(end)?)
}

/// `U4` of `U4.29`.
pub fn part_of(pin: &str) -> &str {
    pin.rsplit_once('.').map_or(pin, |(part, _)| part)
}

/// The pieces of `net`, and what they connect.
fn net_graph(board: &PcbBoard, net: &str) -> Result<(Elements, NetGraph), FeatureError> {
    let elements = Elements::of_net(board, net);
    let graph = NetGraph::new(&elements, net);
    if graph.adj.iter().flatten().any(|edge| edge.kind == EdgeKind::Trace) {
        Ok((elements, graph))
    } else {
        Err(FeatureError::PathNotFound(format!("no trace segments found for net '{net}'")))
    }
}

/// The nodes of the two pins to profile between, see [`extract_trace_path`].
fn furthest_pins(board: &PcbBoard, graph: &NetGraph) -> Option<[Vec<usize>; 2]> {
    let mut pins_of: HashMap<&str, HashSet<&str>> = HashMap::new();
    for feat in board.layers.iter().flat_map(|layer| &layer.features) {
        if let (Some(part), Some(pin)) = (&feat.refdes, &feat.pin) {
            pins_of.entry(part).or_default().insert(pin);
        }
    }
    let is_large = |pin: &str| pins_of.get(part_of(pin)).is_some_and(|pins| pins.len() > 2);
    let ranked = |(pin, nodes): &(String, Vec<usize>)| (usize::from(is_large(pin)), nodes.clone());
    furthest_apart(graph, graph.pins.iter().map(ranked).collect())
}

/// Of `places`, each with a rank, the connected two with the highest ranks and then the longest way
/// between them.
fn furthest_apart(graph: &NetGraph, places: Vec<(usize, Vec<usize>)>) -> Option<[Vec<usize>; 2]> {
    let mut best: Option<(usize, f64, [usize; 2])> = None;
    for (i, (rank, from)) in places.iter().enumerate() {
        let routes = graph.routes_from(from);
        for (j, (other_rank, to)) in places.iter().enumerate().skip(i + 1) {
            let Some((_, distance_m)) = routes.closest(to).filter(|&(_, d)| d > 0.0) else { continue };
            let ranks = rank + other_rank;
            if best.is_none_or(|(r, d, _)| ranks > r || (ranks == r && distance_m > d)) {
                best = Some((ranks, distance_m, [i, j]));
            }
        }
    }
    best.map(|(_, _, ends)| ends.map(|i| places[i].1.clone()))
}

/// The shortest way from one of the nodes `starts` to one of `ends`.
fn path_between(
    board: &PcbBoard,
    elements: &Elements,
    net: &str,
    graph: &NetGraph,
    starts: &[usize],
    ends: &[usize],
) -> Result<TracePath, FeatureError> {
    let nodes = &graph.nodes;
    let routes = graph.routes_from(starts);
    let (end, _) = routes.closest(ends).ok_or_else(|| {
        FeatureError::PathNotFound(format!("net '{net}' is disconnected between start and end"))
    })?;
    let steps = routes.steps_to(end);
    let (branches, pads) = branches_and_pads(board, elements, net, graph, &steps, end);
    let start = steps.first().map_or(end, |&(node, _)| node);

    let pin_at = |node: usize| {
        graph.pins.iter().find(|(_, nodes)| nodes.contains(&node)).map(|(pin, _)| pin.clone())
    };
    let end_pins = [pin_at(start), pin_at(end)];
    let others = || graph.pins.iter().filter(|(pin, _)| !end_pins.iter().flatten().any(|e| e == pin));
    let coverage = PathCoverage {
        other_pins: others().map(|(pin, _)| pin.clone()).collect(),
        unconnected_pins: others()
            .filter(|(_, nodes)| routes.closest(nodes).is_none())
            .map(|(pin, _)| pin.clone())
            .collect(),
        branch_length_m: graph.length_beside_m(&steps),
        across_copper_m: steps
            .iter()
            .map(|&(u, i)| &graph.adj[u][i])
            .filter(|edge| edge.kind == EdgeKind::Copper)
            .map(|edge| edge.length_m)
            .sum(),
        ends: end_pins.clone(),
    };

    // Runs on one layer become spans, and changes of layer via jumps
    let mut items: Vec<TracePathItem> = Vec::new();
    let mut total_planar_length_m = 0.0;
    let mut current_span: Option<TraceSpan> = None;
    for (u, edge_idx) in steps {
        let edge = &graph.adj[u][edge_idx];
        let EdgeKind::Via { via } = edge.kind else {
            total_planar_length_m += edge.length_m;
            let span = current_span.get_or_insert_with(|| TraceSpan {
                layer: nodes[u].layer,
                points: vec![nodes[u].pos],
                widths_m: Vec::new(),
                length_m: 0.0,
            });
            span.points.push(nodes[edge.to].pos);
            span.widths_m.push(edge.width_m);
            span.length_m += edge.length_m;
            continue;
        };
        items.extend(current_span.take().map(TracePathItem::Span));
        let drill = elements.vias[via].hole.clone();
        items.push(TracePathItem::ViaJump(ViaJump {
            center: drill.center,
            drill,
            entry_layer: nodes[u].layer,
            exit_layer: nodes[edge.to].layer,
        }));
    }
    items.extend(current_span.take().map(TracePathItem::Span));

    Ok(TracePath { net: net.to_owned(), items, total_planar_length_m, coverage, branches, pads })
}

/// How much of a pad a trace has to go over for its load to count, if it doesn't end there (metres).
const MIN_ON_PAD_M: f64 = 0.05e-3;

/// Takes those that `is_it` out of `areas`.
fn take<'a>(areas: &mut Vec<&'a CopperArea>, is_it: impl Fn(&CopperArea) -> bool) -> Vec<&'a CopperArea> {
    let (found, rest) = areas.drain(..).partition(|area| is_it(area));
    *areas = rest;
    found
}

/// Whether the straight way from `a` to `b` on `layer` goes over `area`.
fn is_crossed(area: &CopperArea, layer: usize, [a, b]: [[f64; 2]; 2]) -> bool {
    let way = [b[0] - a[0], b[1] - a[1]];
    let length_m = hypot2(way[0], way[1]);
    if area.layer != layer || length_m < 1.0e-9 {
        return false;
    }
    let middle = [0, 1].map(|k| 0.5 * (a[k] + b[k]));
    let on_it = area.shape.intersect_cut_line(middle, way.map(|v| v / length_m), 0.5 * length_m);
    // The pieces of an arc can be shorter than that
    on_it.iter().map(|(from, to)| to - from).sum::<f64>() >= MIN_ON_PAD_M.min(0.5 * length_m)
}

/// What hangs off the path of `steps` to `end`, and the pads on it. A loop is cut open where its two ways are
/// equally long.
fn branches_and_pads(
    board: &PcbBoard,
    elements: &Elements,
    net: &str,
    graph: &NetGraph,
    steps: &[(usize, usize)],
    end: usize,
) -> (Vec<Branch>, Vec<PathPad>) {
    let on_path: Vec<usize> = steps.iter().map(|&(node, _)| node).chain([end]).collect();
    let routes = graph.routes_from(&on_path);
    let mut away: Vec<usize> =
        (0..graph.nodes.len()).filter(|n| !on_path.contains(n) && routes.distance_m(*n).is_some()).collect();
    away.sort_by(|&a, &b| routes.distance_m(a).partial_cmp(&routes.distance_m(b)).expect("distances are finite"));

    let of_net = elements.areas.iter().filter(|area| area.net.as_deref() == Some(net) && area.kind != AreaKind::Pour);
    let mut loads: Vec<&CopperArea> = of_net.collect();
    // Pads first, as a teardrop only adds what is beyond its pad
    loads.sort_by_key(|area| area.kind == AreaKind::Other);
    let is_at = |area: &CopperArea, node: usize| {
        let node = &graph.nodes[node];
        area.kind != AreaKind::Other && area.layer == node.layer && area.shape.contains_point(node.pos)
    };
    let is_no_hole = |area: &CopperArea| !is_around_a_hole(board, net, &area.shape);
    let on_path_pad = |area: &CopperArea| PathPad { layer: area.layer, shape: area.shape.clone() };
    let mut on_way: Vec<PathPad> = Vec::new();
    for &node in &on_path {
        let here = take(&mut loads, |area| is_at(area, node));
        on_way.extend(here.into_iter().filter(|area| is_no_hole(area)).map(on_path_pad));
    }
    // The rest has no node of its own, such as a pad without a pin name in the middle of a segment
    let is_on_way = |area: &CopperArea| {
        steps.iter().any(|&(from, edge)| {
            let [a, b] = [from, graph.adj[from][edge].to].map(|node| &graph.nodes[node]);
            a.layer == b.layer && is_crossed(area, a.layer, [a.pos, b.pos])
        })
    };
    on_way.extend(take(&mut loads, |area| is_on_way(area) && is_no_hole(area)).into_iter().map(on_path_pad));

    let mut found: Vec<(usize, Branch)> = Vec::new();
    // Of each node: its branch and piece
    let mut place: HashMap<usize, (usize, usize)> = HashMap::new();
    for node in away {
        // Nodes in the same place as one of the path have no way of their own
        let Some(&(from, edge)) = routes.steps_to(node).last() else { continue };
        let edge = &graph.adj[from][edge];
        let (branch, before) = match place.get(&from) {
            Some(&(branch, piece)) => (branch, Some(piece)),
            None => {
                let index = found.iter().position(|(root, _)| *root == from).unwrap_or_else(|| {
                    let root = &graph.nodes[from];
                    found.push((from, Branch { at: root.pos, layer: root.layer, pieces: Vec::new() }));
                    found.len() - 1
                });
                (index, None)
            }
        };
        let pads = take(&mut loads, |area| is_at(area, node));
        let ends = [graph.nodes[from].pos, graph.nodes[node].pos];
        let layer = graph.nodes[node].layer;
        let mut on_piece = Vec::new();
        if edge.kind == EdgeKind::Trace {
            let crossed = take(&mut loads, |area| is_crossed(area, layer, ends) && is_no_hole(area));
            on_piece.extend(crossed.into_iter().map(|area| BranchLoad {
                shape: area.shape.clone(),
                along: closest_on(ends, center_of(&area.shape)),
                is_teardrop: area.kind == AreaKind::Other,
            }));
        }
        let pieces = &mut found[branch].1.pieces;
        place.insert(node, (branch, pieces.len()));
        pieces.push(BranchPiece {
            from: before,
            layer,
            start: ends[0],
            end: ends[1],
            width_m: (edge.kind == EdgeKind::Trace).then_some(edge.width_m),
            via: match edge.kind {
                EdgeKind::Via { via } => Some(elements.vias[via].hole.clone()),
                _ => None,
            },
            pads: pads.into_iter().map(|pad| pad.shape.clone()).collect(),
            loads: on_piece,
        });
    }
    (found.into_iter().map(|(_, branch)| branch).collect(), on_way)
}

fn ports_for_net(board: &PcbBoard, net: &str) -> (Option<Place>, Option<Place>) {
    let mut hits = Vec::new();
    for p in &board.ports {
        match p {
            PortSpec::SingleEnded {
                pos,
                layer,
                net: Some(n),
                ..
            } if n == net => hits.push((*pos, *layer)),
            PortSpec::Differential {
                pos_p,
                pos_n,
                layer,
                net_p,
                net_n,
                ..
            } => {
                if net_p.as_deref() == Some(net) {
                    hits.push((*pos_p, *layer));
                } else if net_n.as_deref() == Some(net) {
                    hits.push((*pos_n, *layer));
                }
            }
            _ => {}
        }
    }
    match hits.as_slice() {
        [first, .., last] => (Some(*first), Some(*last)),
        _ => (None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pcb_import::CopperFeature;

    #[test]
    fn extracts_single_ended_path_with_via_jump() {
        let board = PcbBoard::demo_4layer_single_ended();
        let path = extract_trace_path(&board, "SIG1", None, None).expect("extract SIG1");
        assert_eq!(path.items.len(), 3, "expected Span -> ViaJump -> Span");
        match &path.items[0] {
            TracePathItem::Span(s) => assert_eq!(s.layer, 0),
            other => panic!("expected Span on row 0, got {other:?}"),
        }
        match &path.items[1] {
            TracePathItem::ViaJump(v) => {
                assert_eq!(v.entry_layer, 0);
                assert_eq!(v.exit_layer, 6);
            }
            other => panic!("expected ViaJump, got {other:?}"),
        }
        match &path.items[2] {
            TracePathItem::Span(s) => assert_eq!(s.layer, 6),
            other => panic!("expected Span on row 6, got {other:?}"),
        }
    }

    /// A short way of many pieces wins over a long way of few, and the ends left over are counted.
    #[test]
    fn takes_the_shortest_way_through_a_net_with_a_loop_and_a_branch() {
        let mm = |x: f64, y: f64| [x * 1e-3, y * 1e-3];
        let mut board = PcbBoard::demo_4layer_single_ended();
        let mut add = |a, b| {
            board.layers[0].features.push(CopperFeature::trace_segment(a, b, 0.2e-3, "LOOP"));
        };
        // Straight in five pieces, or around in two
        for i in 0..5 {
            add(mm(f64::from(i), 20.0), mm(f64::from(i) + 1.0, 20.0));
        }
        add(mm(1.0, 20.0), mm(2.5, 25.0));
        add(mm(2.5, 25.0), mm(4.0, 20.0));
        add(mm(2.0, 20.0), mm(2.0, 19.0));
        let path = extract_trace_path(&board, "LOOP", None, None).unwrap();
        assert!((path.total_planar_length_m - 5.0e-3).abs() < 1e-9);
        // One of the ways around, and the branch
        assert!((path.coverage.branch_length_m - 11.44e-3).abs() < 0.01e-3);
    }

    fn span(points: &[[f64; 2]]) -> TraceSpan {
        let points: Vec<[f64; 2]> = points.iter().map(|p| [p[0] * 1e-3, p[1] * 1e-3]).collect();
        let length = |w: &[[f64; 2]]| hypot2(w[1][0] - w[0][0], w[1][1] - w[0][1]);
        TraceSpan {
            layer: 0,
            widths_m: vec![0.2e-3; points.len() - 1],
            length_m: points.windows(2).map(length).sum(),
            points,
        }
    }

    /// Where the traces of a pair fan in from a connector or out to their vias, each mirrors the other, so the centre line stays
    /// straight and the cuts go right across it.
    #[test]
    fn the_centre_line_of_a_pair_that_fans_in_and_out_is_straight() {
        let p = span(&[[0.5, 0.63], [1.78, 0.63], [2.02, 0.39], [5.0, 0.39], [6.0, 1.39]]);
        let n = span(&[[0.5, -0.63], [1.78, -0.63], [2.02, -0.39], [5.0, -0.39], [6.0, -1.39]]);
        for i in 0..=100 {
            let pair = p.pair_at(&n, p.length_m * f64::from(i) / 100.0);
            let [a, b] = [pair.on_span, pair.on_partner];
            assert!((a[0] - b[0]).abs() < 1e-8 && (a[1] + b[1]).abs() < 1e-8, "{i}: {pair:?}");
        }
    }

    /// In a bend of both traces, the centre line stays as far from one as from the other.
    #[test]
    fn the_centre_line_of_a_pair_in_a_bend_is_in_the_middle() {
        // 0.4 mm apart, turning left by 45 degrees
        let shift = 0.2 * (std::f64::consts::PI / 8.0).tan();
        let d = 0.2 / 2f64.sqrt();
        let p = span(&[[0.0, 0.2], [5.0 - shift, 0.2], [8.0 - d, 3.0 + d]]);
        let n = span(&[[0.0, -0.2], [5.0 + shift, -0.2], [8.0 + d, 3.0 - d]]);
        for i in 1..100 {
            let pair = p.pair_at(&n, p.length_m * f64::from(i) / 100.0);
            let [a, b] = [pair.on_span, pair.on_partner];
            let middle = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let to = |s: &TraceSpan| s.closest_point(middle).1;
            assert!((to(&p) - to(&n)).abs() < 0.01e-3, "{i}: {:e} {:e}", to(&p), to(&n));
            assert!(hypot2(a[0] - b[0], a[1] - b[1]) < 0.45e-3, "{i}: {pair:?}");
        }
    }

    /// A detour in one trace doesn't tilt the cuts beyond it.
    #[test]
    fn a_length_matching_detour_leaves_the_rest_of_the_pair_alone() {
        let p = span(&[[0.0, 0.3], [3.0, 0.3], [3.0, 1.3], [3.5, 1.3], [3.5, 0.3], [8.0, 0.3], [9.0, 1.3]]);
        let n = span(&[[0.0, -0.3], [8.0, -0.3], [9.0, -1.3]]);
        for i in 0..=100 {
            let s = p.length_m * f64::from(i) / 100.0;
            let pair = p.pair_at(&n, s);
            let [a, b] = [pair.on_span, pair.on_partner];
            if !(2.5e-3..=6.0e-3).contains(&s) {
                assert!((a[0] - b[0]).abs() < 1e-8, "{i}: {pair:?}");
            }
        }
    }
}
