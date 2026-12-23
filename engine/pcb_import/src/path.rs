//! Trace path extraction across copper layers and PTH via jumps.
//!
//! Builds a connectivity graph over trace strokes (`Segment` / `Arc`) and plated drill hits
//! (`DrillHole`), then walks an ordered path of alternating [`TracePathItem::Span`]s and
//! [`TracePathItem::ViaJump`]s from start to end.
//!
//! @design(trace_impedance)

use std::{cmp::Reverse, collections::BinaryHeap};

use crate::{
    board::{DrillHole, PcbBoard, PortSpec, is_ground_like_net},
    error::PcbImportError,
    geometry::{CopperShape, FeatureRole, Polarity, hypot2, point_to_segment_dist, sample_arc_points},
};

/// Maximum endpoint merge distance (metres) when stitching touching trace segments.
const NODE_MERGE_TOL_M: f64 = 0.05e-3;
/// Length that a via counts for when looking for the shortest path (metres).
const VIA_COST_M: f64 = 0.5e-3;
/// Search radius around a signal via for ground return vias (metres).
pub const RETURN_VIA_SEARCH_RADIUS_M: f64 = 3.5e-3;

/// One continuous trace span on a single copper layer.
#[derive(Clone, Debug, PartialEq)]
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PairPoint {
    pub on_span: [f64; 2],
    pub on_partner: [f64; 2],
}

impl TraceSpan {
    /// The point of `partner` that is level with distance `s` along this span: the line through both is
    /// perpendicular to the mean direction of the two traces. Their middle is then on the pair's
    /// centre line, also where the pair bends or fans out. The closest point isn't, as it stays at the
    /// corner of a bend.
    pub(crate) fn pair_at(&self, partner: &TraceSpan, s: f64) -> PairPoint {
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
    fn distance_along(&self, point: [f64; 2]) -> f64 {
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

/// One vertical via transition along a traced net.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaJump {
    pub center: [f64; 2],
    pub drill: DrillHole,
    pub entry_layer: usize,
    pub exit_layer: usize,
    /// Nearby ground/return PTH drills within [`RETURN_VIA_SEARCH_RADIUS_M`].
    pub nearby_return_vias: Vec<[f64; 2]>,
}

/// Ordered element along a single-ended trace path.
#[derive(Clone, Debug, PartialEq)]
pub enum TracePathItem {
    Span(TraceSpan),
    ViaJump(ViaJump),
}

/// Complete ordered path for one net from start to end.
#[derive(Clone, Debug, PartialEq)]
pub struct TracePath {
    pub net: String,
    pub items: Vec<TracePathItem>,
    pub total_planar_length_m: f64,
    /// How many other ends the net's traces have, on branches that the path doesn't take.
    pub other_ends: usize,
}

impl TracePath {
    /// The same path from its end to its start.
    pub fn reversed(mut self) -> Self {
        self.items.reverse();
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

    /// Where the path starts and ends, and on which stackup rows. `None` if it has no traces.
    pub fn ends(&self) -> Option<[([f64; 2], usize); 2]> {
        let mut spans = self.items.iter().filter_map(|item| match item {
            TracePathItem::Span(span) => Some(span),
            TracePathItem::ViaJump(_) => None,
        });
        let first = spans.next()?;
        let last = spans.next_back().unwrap_or(first);
        Some([(*first.points.first()?, first.layer), (*last.points.last()?, last.layer)])
    }
}

#[derive(Clone, Debug)]
struct GraphNode {
    pos: [f64; 2],
    layer: usize,
}

#[derive(Clone, Debug)]
enum GraphEdge {
    Trace {
        to: usize,
        width_m: f64,
        length_m: f64,
    },
    Via {
        to: usize,
        drill_idx: usize,
    },
}

/// Extracts an ordered [`TracePath`] for `net` across all copper layers and PTH vias in `board`.
///
/// If `start_hint` / `end_hint` are `None`, matching [`PortSpec`] entries in `board.ports` are
/// used when present; otherwise the graph's two degree-1 endpoints are
/// selected automatically: the leftmost and rightmost if there are more. The path is the shortest
/// between them.
pub fn extract_trace_path(
    board: &PcbBoard,
    net: &str,
    start_hint: Option<([f64; 2], usize)>,
    end_hint: Option<([f64; 2], usize)>,
) -> Result<TracePath, PcbImportError> {
    let mut nodes: Vec<GraphNode> = Vec::new();
    let mut adj: Vec<Vec<GraphEdge>> = Vec::new();

    let find_or_add = |nodes: &mut Vec<GraphNode>,
                       adj: &mut Vec<Vec<GraphEdge>>,
                       pos: [f64; 2],
                       layer: usize|
     -> usize {
        for (i, n) in nodes.iter().enumerate() {
            if n.layer == layer && hypot2(n.pos[0] - pos[0], n.pos[1] - pos[1]) <= NODE_MERGE_TOL_M
            {
                return i;
            }
        }
        let id = nodes.len();
        nodes.push(GraphNode { pos, layer });
        adj.push(Vec::new());
        id
    };

    // 1. Add all trace strokes belonging to `net`.
    for cl in &board.layers {
        for feat in &cl.features {
            if feat.polarity != Polarity::Dark || feat.role == FeatureRole::Pour {
                continue;
            }
            if feat.net.as_deref() != Some(net) {
                continue;
            }
            match &feat.shape {
                CopperShape::Segment { a, b, width_m } => {
                    let len = hypot2(b[0] - a[0], b[1] - a[1]);
                    if len <= 1e-9 {
                        continue;
                    }
                    let u = find_or_add(&mut nodes, &mut adj, *a, cl.stackup_row);
                    let v = find_or_add(&mut nodes, &mut adj, *b, cl.stackup_row);
                    if u != v {
                        adj[u].push(GraphEdge::Trace {
                            to: v,
                            width_m: *width_m,
                            length_m: len,
                        });
                        adj[v].push(GraphEdge::Trace {
                            to: u,
                            width_m: *width_m,
                            length_m: len,
                        });
                    }
                }
                CopperShape::Arc {
                    center,
                    radius_m,
                    start_rad,
                    sweep_rad,
                    width_m,
                } => {
                    let pts = sample_arc_points(*center, *radius_m, *start_rad, *sweep_rad);
                    for w in pts.windows(2) {
                        let len = hypot2(w[1][0] - w[0][0], w[1][1] - w[0][1]);
                        if len <= 1e-9 {
                            continue;
                        }
                        let u = find_or_add(&mut nodes, &mut adj, w[0], cl.stackup_row);
                        let v = find_or_add(&mut nodes, &mut adj, w[1], cl.stackup_row);
                        if u != v {
                            adj[u].push(GraphEdge::Trace {
                                to: v,
                                width_m: *width_m,
                                length_m: len,
                            });
                            adj[v].push(GraphEdge::Trace {
                                to: u,
                                width_m: *width_m,
                                length_m: len,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if nodes.is_empty() {
        return Err(PcbImportError::PathNotFound(format!(
            "no trace segments found for net '{net}'"
        )));
    }

    // 2. Stitch copper layers vertically through plated drills belonging to (or touching) `net`.
    for (drill_idx, drill) in board.drills.iter().enumerate() {
        if !drill.plated {
            continue;
        }
        let matches_net = drill.net.as_deref() == Some(net);
        let touch_tol = (0.5 * drill.drill_diameter_m).max(0.15e-3) + 0.10e-3;
        let lo = drill.start_layer.min(drill.end_layer);
        let hi = drill.start_layer.max(drill.end_layer);

        let mut connected_nodes: Vec<usize> = Vec::new();
        for (i, n) in nodes.iter().enumerate() {
            if n.layer < lo || n.layer > hi {
                continue;
            }
            let dist = hypot2(n.pos[0] - drill.center[0], n.pos[1] - drill.center[1]);
            if dist <= touch_tol && (matches_net || drill.net.is_none()) {
                connected_nodes.push(i);
            }
        }
        // Connect distinct-layer nodes touching this via.
        for i in 0..connected_nodes.len() {
            for j in (i + 1)..connected_nodes.len() {
                let u = connected_nodes[i];
                let v = connected_nodes[j];
                if nodes[u].layer != nodes[v].layer {
                    adj[u].push(GraphEdge::Via { to: v, drill_idx });
                    adj[v].push(GraphEdge::Via { to: u, drill_idx });
                }
            }
        }
    }

    // 3. Resolve start & end nodes from hints, board.ports, or degree-1 endpoints.
    let (port_start, port_end) = ports_for_net(board, net);
    let start_h = start_hint.or(port_start);
    let end_h = end_hint.or(port_end);

    let mut leaves: Vec<usize> = (0..nodes.len()).filter(|&i| adj[i].len() == 1).collect();
    let (start_id, end_id) = match (start_h, end_h) {
        (Some(sh), Some(eh)) => (nearest_node(&nodes, sh), nearest_node(&nodes, eh)),
        _ => {
            leaves.sort_by(|&a, &b| {
                nodes[a].pos[0]
                    .total_cmp(&nodes[b].pos[0])
                    .then_with(|| nodes[a].pos[1].total_cmp(&nodes[b].pos[1]))
            });
            if leaves.len() >= 2 {
                (leaves[0], *leaves.last().unwrap())
            } else if nodes.len() >= 2 {
                (0, nodes.len() - 1)
            } else {
                return Err(PcbImportError::PathNotFound(format!(
                    "net '{net}' has fewer than 2 trace endpoints"
                )));
            }
        }
    };

    let other_ends = leaves.iter().filter(|&&i| i != start_id && i != end_id).count();

    // 4. Shortest path (Dijkstra) from start_id to end_id, in whole nanometres.
    let mut prev: Vec<Option<(usize, usize)>> = vec![None; nodes.len()];
    let mut distance_nm = vec![u64::MAX; nodes.len()];
    let mut queue = BinaryHeap::new();
    distance_nm[start_id] = 0;
    queue.push(Reverse((0, start_id)));
    while let Some(Reverse((distance, u))) = queue.pop() {
        if u == end_id {
            break;
        }
        if distance > distance_nm[u] {
            continue;
        }
        for (edge_idx, edge) in adj[u].iter().enumerate() {
            let (v, length_m) = match edge {
                GraphEdge::Trace { to, length_m, .. } => (*to, *length_m),
                GraphEdge::Via { to, .. } => (*to, VIA_COST_M),
            };
            let through_u = distance + (length_m * 1e9).round() as u64;
            if through_u < distance_nm[v] {
                distance_nm[v] = through_u;
                prev[v] = Some((u, edge_idx));
                queue.push(Reverse((through_u, v)));
            }
        }
    }
    if distance_nm[end_id] == u64::MAX {
        return Err(PcbImportError::PathNotFound(format!(
            "net '{net}' is disconnected between start and end"
        )));
    }

    // Reconstruct path of (from_node, edge).
    let mut steps: Vec<(usize, GraphEdge)> = Vec::new();
    let mut cur = end_id;
    while let Some((u, edge_idx)) = prev[cur] {
        steps.push((u, adj[u][edge_idx].clone()));
        cur = u;
    }
    steps.reverse();

    // 5. Collapse consecutive Trace edges into TraceSpans and Via edges into ViaJumps.
    let mut items: Vec<TracePathItem> = Vec::new();
    let mut total_planar_length_m = 0.0;
    let mut current_span: Option<TraceSpan> = None;

    for (u, edge) in steps {
        match edge {
            GraphEdge::Trace {
                to,
                width_m,
                length_m,
            } => {
                total_planar_length_m += length_m;
                let layer = nodes[u].layer;
                match &mut current_span {
                    Some(span) if span.layer == layer => {
                        span.points.push(nodes[to].pos);
                        span.widths_m.push(width_m);
                        span.length_m += length_m;
                    }
                    _ => {
                        if let Some(done) = current_span.take() {
                            items.push(TracePathItem::Span(done));
                        }
                        current_span = Some(TraceSpan {
                            layer,
                            points: vec![nodes[u].pos, nodes[to].pos],
                            widths_m: vec![width_m],
                            length_m,
                        });
                    }
                }
            }
            GraphEdge::Via { to, drill_idx } => {
                if let Some(done) = current_span.take() {
                    items.push(TracePathItem::Span(done));
                }
                let drill = board.drills[drill_idx].clone();
                let nearby_return_vias = find_return_vias(board, drill.center, Some(net));
                items.push(TracePathItem::ViaJump(ViaJump {
                    center: drill.center,
                    drill,
                    entry_layer: nodes[u].layer,
                    exit_layer: nodes[to].layer,
                    nearby_return_vias,
                }));
            }
        }
    }
    if let Some(done) = current_span.take() {
        items.push(TracePathItem::Span(done));
    }

    Ok(TracePath {
        net: net.to_owned(),
        items,
        total_planar_length_m,
        other_ends,
    })
}

/// Finds all nearby ground/return plated drills within [`RETURN_VIA_SEARCH_RADIUS_M`] of `center`.
pub(crate) fn find_return_vias(
    board: &PcbBoard,
    center: [f64; 2],
    exclude_net: Option<&str>,
) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    for d in &board.drills {
        if !d.plated {
            continue;
        }
        if let Some(ex) = exclude_net
            && d.net.as_deref() == Some(ex)
        {
            continue;
        }
        let dist = hypot2(d.center[0] - center[0], d.center[1] - center[1]);
        if dist < 1e-4 || dist > RETURN_VIA_SEARCH_RADIUS_M {
            continue;
        }
        if is_ground_like_net(d.net.as_deref(), FeatureRole::Unknown) {
            out.push(d.center);
        }
    }
    out
}

fn nearest_node(nodes: &[GraphNode], hint: ([f64; 2], usize)) -> usize {
    let (pos, layer) = hint;
    nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = hypot2(a.pos[0] - pos[0], a.pos[1] - pos[1])
                + if a.layer == layer { 0.0 } else { 1.0 };
            let db = hypot2(b.pos[0] - pos[0], b.pos[1] - pos[1])
                + if b.layer == layer { 0.0 } else { 1.0 };
            da.total_cmp(&db)
        })
        .map_or(0, |(i, _)| i)
}

type PortHint = ([f64; 2], usize);

fn ports_for_net(board: &PcbBoard, net: &str) -> (Option<PortHint>, Option<PortHint>) {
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

/// Checks whether a point is near any trace segment on `layer` (helper for snap diagnostics).
pub fn snap_to_nearest_trace(
    board: &PcbBoard,
    pos: [f64; 2],
    stackup_row: usize,
) -> Option<(Option<String>, [f64; 2], f64)> {
    let layer = board.layer_by_row(stackup_row)?;
    let mut best: Option<(Option<String>, [f64; 2], f64)> = None;
    for feat in &layer.features {
        if feat.polarity != Polarity::Dark || feat.role == FeatureRole::Pour {
            continue;
        }
        if let CopperShape::Segment { a, b, .. } = feat.shape {
            let d = point_to_segment_dist(pos, a, b);
            let ab = [b[0] - a[0], b[1] - a[1]];
            let len2 = ab[0] * ab[0] + ab[1] * ab[1];
            let t = if len2 <= 1e-24 {
                0.0
            } else {
                (((pos[0] - a[0]) * ab[0] + (pos[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0)
            };
            let proj = [a[0] + t * ab[0], a[1] + t * ab[1]];
            if best.as_ref().is_none_or(|b| d < b.2) {
                best = Some((feat.net.clone(), proj, d));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::CopperFeature;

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
                assert_eq!(v.nearby_return_vias.len(), 2);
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
        assert_eq!(path.other_ends, 1);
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
