//! What is connected to what on one net: its traces, pads and vias as a graph.
//!
//! @design(analysis/trace_impedance#find-the-path)

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
    f64::consts::FRAC_PI_4,
    ops::RangeInclusive,
};

use crate::{
    board::{DrillHole, PcbBoard},
    geometry::{CopperFeature, CopperShape, FeatureRole, Polarity, hypot2, sample_arc_points},
};

/// Points on one layer that are closer than this are the same (metres).
const NODE_MERGE_TOL_M: f64 = 0.05e-3;
/// Length that a via counts for when looking for the shortest path (metres).
const VIA_COST_M: f64 = 0.5e-3;

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub pos: [f64; 2],
    pub layer: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EdgeKind {
    /// Along the centre line of a trace.
    Trace,
    /// Straight across a pad, a pour, or the overlap of two traces.
    Copper,
    Via { drill_idx: usize },
}

#[derive(Clone, Debug)]
pub(crate) struct Edge {
    pub to: usize,
    pub kind: EdgeKind,
    pub width_m: f64,
    pub length_m: f64,
}

/// A straight piece of a trace's centre line.
struct Stroke {
    a: [f64; 2],
    b: [f64; 2],
    width_m: f64,
    layer: usize,
    /// Where others meet it, as fractions of its length. Its ends are in it.
    cuts: Vec<f64>,
}

impl Stroke {
    fn at(&self, t: f64) -> [f64; 2] {
        [self.a[0] + t * (self.b[0] - self.a[0]), self.a[1] + t * (self.b[1] - self.a[1])]
    }

    /// The fraction of its length that is closest to `p`.
    fn closest(&self, p: [f64; 2]) -> f64 {
        let d = [self.b[0] - self.a[0], self.b[1] - self.a[1]];
        (((p[0] - self.a[0]) * d[0] + (p[1] - self.a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]))
            .clamp(0.0, 1.0)
    }
}

/// The end of a trace on the side of another.
struct Overlap {
    end: [f64; 2],
    /// The closest point on the other's centre line.
    side: [f64; 2],
    layer: usize,
    width_m: f64,
}

pub(crate) struct NetGraph {
    pub nodes: Vec<Node>,
    pub adj: Vec<Vec<Edge>>,
    /// The nodes of each pin, such as `U4.29`. One through a hole has some on several layers.
    pub pins: Vec<(String, Vec<usize>)>,
}

/// The shortest ways from some nodes to all others.
pub(crate) struct Routes {
    distance_nm: Vec<u64>,
    /// The node before each one, and which of its edges leads on.
    prev: Vec<Option<(usize, usize)>>,
}

impl Routes {
    pub fn distance_m(&self, node: usize) -> Option<f64> {
        Some(self.distance_nm[node]).filter(|&d| d != u64::MAX).map(|d| d as f64 * 1e-9)
    }

    /// The closest of `nodes`, and how far it is (metres). `None` if none can be reached.
    pub fn closest(&self, nodes: &[usize]) -> Option<(usize, f64)> {
        let near = nodes.iter().copied().min_by_key(|&node| self.distance_nm[node])?;
        Some((near, self.distance_m(near)?))
    }

    /// Node and index of its edge for each step on the way to `end`.
    pub fn steps_to(&self, end: usize) -> Vec<(usize, usize)> {
        let mut steps: Vec<(usize, usize)> = Vec::new();
        let mut at = end;
        while let Some(step) = self.prev[at] {
            steps.push(step);
            at = step.0;
        }
        steps.reverse();
        steps
    }
}

fn root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// The plated holes that may be on `net`.
fn net_drills<'a>(board: &'a PcbBoard, net: &'a str) -> impl Iterator<Item = &'a DrillHole> {
    board.drills.iter().filter(move |d| d.plated && d.net.as_deref().is_none_or(|n| n == net))
}

fn layers_of(drill: &DrillHole) -> RangeInclusive<usize> {
    drill.start_layer.min(drill.end_layer)..=drill.start_layer.max(drill.end_layer)
}

/// How far from its centre a via connects to a trace (metres).
fn via_reach_m(drill: &DrillHole) -> f64 {
    (0.5 * drill.drill_diameter_m).max(0.15e-3) + 0.10e-3
}

fn pin_name(feat: &CopperFeature) -> Option<String> {
    Some(format!("{}.{}", feat.refdes.as_ref()?, feat.pin.as_ref()?))
}

fn middle(shape: &CopperShape) -> [f64; 2] {
    let (min, max) = shape.aabb();
    [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])]
}

/// Points just inside the rim of a pad all around, where the spokes of a pour end.
fn rim_points(pad: &CopperShape) -> [[f64; 2]; 8] {
    let ([x, y], (_, max)) = (middle(pad), pad.aabb());
    let half = [max[0] - x, max[1] - y];
    std::array::from_fn(|k| {
        let (sin, cos) = (k as f64 * FRAC_PI_4).sin_cos();
        [x + 0.95 * half[0] * cos, y + 0.95 * half[1] * sin]
    })
}

impl NetGraph {
    pub fn new(board: &PcbBoard, net: &str) -> Self {
        let copper: Vec<(usize, &CopperFeature)> = board
            .layers
            .iter()
            .flat_map(|layer| layer.features.iter().map(|feat| (layer.stackup_row, feat)))
            .filter(|(_, f)| f.polarity == Polarity::Dark && f.net.as_deref() == Some(net))
            .collect();
        let mut strokes: Vec<Stroke> = Vec::new();
        for &(layer, feat) in copper.iter().filter(|(_, f)| f.role != FeatureRole::Pour) {
            let mut add = |a: [f64; 2], b: [f64; 2], width_m: f64| {
                if hypot2(b[0] - a[0], b[1] - a[1]) > 1e-9 {
                    strokes.push(Stroke { a, b, width_m, layer, cuts: vec![0.0, 1.0] });
                }
            };
            match feat.shape {
                CopperShape::Segment { a, b, width_m } => add(a, b, width_m),
                CopperShape::Arc { center, radius_m, start_rad, sweep_rad, width_m } => {
                    let points = sample_arc_points(center, radius_m, start_rad, sweep_rad);
                    points.windows(2).for_each(|w| add(w[0], w[1], width_m));
                }
                _ => {}
            }
        }
        let pads: Vec<(usize, &CopperFeature, String)> = copper
            .iter()
            .filter(|(_, feat)| feat.role == FeatureRole::Pad)
            .filter_map(|&(layer, feat)| Some((layer, feat, pin_name(feat)?)))
            .collect();

        // A trace that ends on the side of another
        let mut overlaps: Vec<Overlap> = Vec::new();
        for i in 0..strokes.len() {
            for p in [strokes[i].a, strokes[i].b] {
                for j in (0..strokes.len()).filter(|&j| j != i) {
                    let other = &strokes[j];
                    if other.layer != strokes[i].layer {
                        continue;
                    }
                    let t = other.closest(p);
                    let q = other.at(t);
                    let apart = hypot2(p[0] - q[0], p[1] - q[1]);
                    if apart >= 0.5 * (strokes[i].width_m + other.width_m) {
                        continue;
                    }
                    if apart > NODE_MERGE_TOL_M {
                        let (layer, width_m) = (other.layer, strokes[i].width_m);
                        overlaps.push(Overlap { end: p, side: q, layer, width_m });
                    }
                    strokes[j].cuts.push(t);
                }
            }
        }
        // Vias that a trace goes over
        for drill in net_drills(board, net) {
            for stroke in strokes.iter_mut().filter(|s| layers_of(drill).contains(&s.layer)) {
                let t = stroke.closest(drill.center);
                let [at, c] = [stroke.at(t), drill.center];
                if hypot2(at[0] - c[0], at[1] - c[1]) <= via_reach_m(drill) {
                    stroke.cuts.push(t);
                }
            }
        }
        // Pads that a trace ends in or goes over
        let mut on_pads: Vec<([f64; 2], [f64; 2], usize, f64)> = Vec::new();
        for (layer, feat, _) in &pads {
            let center = middle(&feat.shape);
            for stroke in strokes.iter_mut().filter(|s| s.layer == *layer) {
                let t = stroke.closest(center);
                let at = stroke.at(t);
                if feat.shape.contains_point(at) {
                    stroke.cuts.push(t);
                    on_pads.push((center, at, *layer, stroke.width_m));
                }
            }
        }

        let mut graph = Self { nodes: Vec::new(), adj: Vec::new(), pins: Vec::new() };
        for stroke in &mut strokes {
            stroke.cuts.sort_by(f64::total_cmp);
            let nodes: Vec<usize> =
                stroke.cuts.iter().map(|&t| graph.node(stroke.at(t), stroke.layer)).collect();
            for w in nodes.windows(2) {
                graph.join(w[0], w[1], EdgeKind::Trace, stroke.width_m);
            }
        }
        for (center, at, layer, width_m) in on_pads {
            let [pad, trace] = [center, at].map(|p| graph.node(p, layer));
            graph.join(pad, trace, EdgeKind::Copper, width_m);
        }
        let mut pad_nodes: Vec<(CopperShape, usize)> = Vec::new();
        for (layer, feat, name) in pads {
            let node = graph.node(middle(&feat.shape), layer);
            pad_nodes.push((feat.shape.clone(), node));
            match graph.pins.iter_mut().find(|(pin, _)| *pin == name) {
                Some((_, nodes)) => nodes.push(node),
                None => graph.pins.push((name, vec![node])),
            }
        }
        pad_nodes.extend(graph.add_vias_into_copper(board, net, &copper));
        graph.join_through_vias(board, net);
        graph.join_through_copper(&copper, &pad_nodes, overlaps);
        graph
    }

    fn node(&mut self, pos: [f64; 2], layer: usize) -> usize {
        let is_here = |n: &Node| {
            n.layer == layer && hypot2(n.pos[0] - pos[0], n.pos[1] - pos[1]) <= NODE_MERGE_TOL_M
        };
        self.nodes.iter().position(is_here).unwrap_or_else(|| {
            self.nodes.push(Node { pos, layer });
            self.adj.push(Vec::new());
            self.nodes.len() - 1
        })
    }

    fn join(&mut self, u: usize, v: usize, kind: EdgeKind, width_m: f64) {
        if u == v || self.adj[u].iter().any(|e| e.to == v && e.kind == kind) {
            return;
        }
        let (a, b) = (self.nodes[u].pos, self.nodes[v].pos);
        let length_m = match kind {
            EdgeKind::Via { .. } => VIA_COST_M,
            _ => hypot2(b[0] - a[0], b[1] - a[1]),
        };
        for (from, to) in [(u, v), (v, u)] {
            self.adj[from].push(Edge { to, kind, width_m, length_m });
        }
    }

    /// Vias go into pours where no trace leads to them. Returns the area that each connects in, and its
    /// node.
    fn add_vias_into_copper(
        &mut self,
        board: &PcbBoard,
        net: &str,
        copper: &[(usize, &CopperFeature)],
    ) -> Vec<(CopperShape, usize)> {
        let mut added = Vec::new();
        for drill in net_drills(board, net).filter(|d| d.net.is_some()) {
            for (layer, feat) in copper.iter().filter(|(_, feat)| feat.role == FeatureRole::Pour) {
                if layers_of(drill).contains(layer)
                    && feat.shape.distance_to_point(drill.center) <= via_reach_m(drill)
                {
                    let area = CopperShape::Circle { center: drill.center, radius_m: via_reach_m(drill) };
                    added.push((area, self.node(drill.center, *layer)));
                }
            }
        }
        added
    }

    fn join_through_vias(&mut self, board: &PcbBoard, net: &str) {
        for (drill_idx, drill) in board.drills.iter().enumerate() {
            if !drill.plated || drill.net.as_deref().is_some_and(|n| n != net) {
                continue;
            }
            let (layers, c) = (layers_of(drill), drill.center);
            let is_at = |n: &Node| {
                layers.contains(&n.layer) && hypot2(n.pos[0] - c[0], n.pos[1] - c[1]) <= via_reach_m(drill)
            };
            let here: Vec<usize> = (0..self.nodes.len()).filter(|&i| is_at(&self.nodes[i])).collect();
            for (k, &u) in here.iter().enumerate() {
                for &v in &here[k + 1..] {
                    if self.nodes[u].layer != self.nodes[v].layer {
                        self.join(u, v, EdgeKind::Via { drill_idx }, 0.0);
                    }
                }
            }
        }
    }

    /// Joins what is still apart where copper of the net connects it, by the shortest ways.
    fn join_through_copper(
        &mut self,
        copper: &[(usize, &CopperFeature)],
        pads: &[(CopperShape, usize)],
        overlaps: Vec<Overlap>,
    ) {
        let mut parent: Vec<usize> = (0..self.nodes.len()).collect();
        for (u, edges) in self.adj.iter().enumerate() {
            for edge in edges {
                let [a, b] = [u, edge.to].map(|node| root(&mut parent, node));
                parent[a] = b;
            }
        }
        let mut ways: Vec<(f64, usize, usize, f64)> = Vec::new();
        for Overlap { end, side, layer, width_m } in overlaps {
            let apart = hypot2(end[0] - side[0], end[1] - side[1]);
            ways.push((apart, self.node(end, layer), self.node(side, layer), width_m));
        }
        for &(layer, feat) in copper {
            if matches!(feat.shape, CopperShape::Segment { .. } | CopperShape::Arc { .. }) {
                continue;
            }
            // A stroke that ends at the rim of the copper overlaps it with its round end
            // and a pad may only touch the spokes of a pour
            let touches_pad = |i: usize| {
                pads.iter().any(|(pad, node)| {
                    *node == i && rim_points(pad).iter().any(|&p| feat.shape.contains_point(p))
                })
            };
            let is_on = |&i: &usize| {
                self.nodes[i].layer == layer
                    && (feat.shape.distance_to_point(self.nodes[i].pos) <= NODE_MERGE_TOL_M
                        || touches_pad(i))
            };
            let here: Vec<usize> = (0..self.nodes.len()).filter(is_on).collect();
            for (k, &u) in here.iter().enumerate() {
                for &v in &here[k + 1..] {
                    if root(&mut parent, u) == root(&mut parent, v) {
                        continue;
                    }
                    let (a, b) = (self.nodes[u].pos, self.nodes[v].pos);
                    let widths = [u, v].map(|n| self.adj[n].iter().map(|e| e.width_m).fold(0.0, f64::max));
                    ways.push((hypot2(a[0] - b[0], a[1] - b[1]), u, v, widths[0].max(widths[1])));
                }
            }
        }
        ways.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, u, v, width_m) in ways {
            let [a, b] = [u, v].map(|node| root(&mut parent, node));
            if a != b {
                parent[a] = b;
                self.join(u, v, EdgeKind::Copper, width_m);
            }
        }
    }

    pub fn routes_from(&self, starts: &[usize]) -> Routes {
        let mut prev = vec![None; self.nodes.len()];
        let mut distance_nm = vec![u64::MAX; self.nodes.len()];
        let mut queue = BinaryHeap::new();
        for &start in starts {
            distance_nm[start] = 0;
            queue.push(Reverse((0, start)));
        }
        while let Some(Reverse((distance, u))) = queue.pop() {
            if distance > distance_nm[u] {
                continue;
            }
            for (i, edge) in self.adj[u].iter().enumerate() {
                let through_u = distance + (edge.length_m * 1e9).round() as u64;
                if through_u < distance_nm[edge.to] {
                    distance_nm[edge.to] = through_u;
                    prev[edge.to] = Some((u, i));
                    queue.push(Reverse((through_u, edge.to)));
                }
            }
        }
        Routes { distance_nm, prev }
    }

    pub fn nearest_node(&self, (pos, layer): ([f64; 2], usize)) -> Option<usize> {
        // Another layer counts as far away
        let apart = |n: &Node| {
            hypot2(n.pos[0] - pos[0], n.pos[1] - pos[1]) + if n.layer == layer { 0.0 } else { 1.0 }
        };
        (0..self.nodes.len()).min_by(|&a, &b| apart(&self.nodes[a]).total_cmp(&apart(&self.nodes[b])))
    }

    /// Where the traces just end.
    pub fn loose_ends(&self) -> Vec<usize> {
        let leads_one_way = |edges: &Vec<Edge>| {
            let neighbours: HashSet<usize> = edges.iter().map(|e| e.to).collect();
            neighbours.len() == 1 && edges.iter().any(|e| e.kind == EdgeKind::Trace)
        };
        (0..self.nodes.len()).filter(|&i| leads_one_way(&self.adj[i])).collect()
    }

    /// Length of the traces that aren't on the way of `steps` (metres).
    pub fn length_beside_m(&self, steps: &[(usize, usize)]) -> f64 {
        let key = |u: usize, v: usize| (u.min(v), u.max(v));
        let mut lengths: HashMap<(usize, usize), f64> = HashMap::new();
        for (u, edges) in self.adj.iter().enumerate() {
            for edge in edges.iter().filter(|e| e.kind == EdgeKind::Trace) {
                lengths.insert(key(u, edge.to), edge.length_m);
            }
        }
        for &(u, i) in steps {
            lengths.remove(&key(u, self.adj[u][i].to));
        }
        lengths.values().sum()
    }
}
