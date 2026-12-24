//! Geometric connectivity scanner for Gerbers without X2 net attributes.
//!
//! Uses a Union-Find over touching `Dark` copper features on each layer and vertical stitching
//! through plated [`DrillHole`](crate::DrillHole)s. Existing net names (from Gerber X2 or a
//! manifest) are preserved and propagated across their connected component; unlabeled components
//! receive inferred names (`GND` / `PLANE_N` for large pour components, `NET_1`, `NET_2`, ... for
//! signal trace components).

use std::collections::HashMap;

use crate::{
    board::PcbBoard,
    geometry::{CopperFeature, CopperShape, FeatureRole, Polarity, hypot2, point_to_segment_dist, sample_layer_point},
};

/// Touch tolerance (metres) when deciding whether two copper features are electrically connected.
const TOUCH_TOL_M: f64 = 0.025e-3;

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

struct FeatRef {
    layer_idx: usize,
    feat_idx: usize,
    min: [f64; 2],
    max: [f64; 2],
    is_named: bool,
}

/// Assigns net names to any unlabeled `Dark` copper features and plated drills on `board` via
/// 2D + via geometric connectivity.
///
/// Features that already carry a net name keep it (and propagate it to touching unlabeled
/// copper/drills).
pub fn infer_missing_nets(board: &mut PcbBoard) {
    let is_named = |net: &Option<String>| net.as_ref().is_some_and(|n| !n.is_empty());
    // Index all Dark copper features across all layers, plus all plated drills.
    let mut feat_refs: Vec<FeatRef> = Vec::new();
    for (l_idx, cl) in board.layers.iter().enumerate() {
        for (f_idx, f) in cl.features.iter().enumerate() {
            if f.polarity == Polarity::Dark {
                let (min, max) = f.shape.aabb();
                feat_refs.push(FeatRef {
                    layer_idx: l_idx,
                    feat_idx: f_idx,
                    min,
                    max,
                    is_named: is_named(&f.net),
                });
            }
        }
    }
    let n_feats = feat_refs.len();
    let drill_indices: Vec<usize> = board
        .drills
        .iter()
        .enumerate()
        .filter_map(|(i, d)| d.plated.then_some(i))
        .collect();
    let total = n_feats + drill_indices.len();
    if total == 0 {
        return;
    }

    let mut uf = UnionFind::new(total);

    // 1. Same-layer pairwise connectivity (AABB-filtered). Two features with a name have nothing to pass on, and
    // testing them takes most of the time on a large board.
    for (i, ri) in feat_refs.iter().enumerate() {
        let shape_i = &board.layers[ri.layer_idx].features[ri.feat_idx].shape;
        for (j, rj) in feat_refs.iter().enumerate().skip(i + 1) {
            if ri.layer_idx != rj.layer_idx {
                break;
            }
            if ri.is_named && rj.is_named {
                continue;
            }
            if !aabb_overlaps(ri.min, ri.max, rj.min, rj.max, TOUCH_TOL_M) {
                continue;
            }
            let shape_j = &board.layers[rj.layer_idx].features[rj.feat_idx].shape;
            if shapes_touch(shape_i, shape_j, TOUCH_TOL_M) {
                let f_i = &board.layers[ri.layer_idx].features[ri.feat_idx];
                let f_j = &board.layers[rj.layer_idx].features[rj.feat_idx];
                if (f_i.role == FeatureRole::Pour) != (f_j.role == FeatureRole::Pour) {
                    let probe = representative_point(if f_i.role == FeatureRole::Pour {
                        shape_j
                    } else {
                        shape_i
                    });
                    if separated_by_clear(
                        &board.layers[ri.layer_idx].features,
                        ri.feat_idx,
                        rj.feat_idx,
                        probe,
                    ) {
                        continue;
                    }
                }
                uf.union(i, j);
            }
        }
    }

    // 2. Vertical stitching through plated drills.
    for (d_slot, &d_idx) in drill_indices.iter().enumerate() {
        let drill = &board.drills[d_idx];
        let lo = drill.start_layer.min(drill.end_layer);
        let hi = drill.start_layer.max(drill.end_layer);
        let r_touch = 0.5 * drill.drill_diameter_m + 0.05e-3;
        let drill_node = n_feats + d_slot;

        let has_name = is_named(&drill.net);
        for (i, ri) in feat_refs.iter().enumerate() {
            if has_name && ri.is_named {
                continue;
            }
            let row = board.layers[ri.layer_idx].stackup_row;
            if row < lo || row > hi {
                continue;
            }
            if drill.center[0] < ri.min[0] - r_touch
                || drill.center[0] > ri.max[0] + r_touch
                || drill.center[1] < ri.min[1] - r_touch
                || drill.center[1] > ri.max[1] + r_touch
            {
                continue;
            }
            if board.layers[ri.layer_idx].features[ri.feat_idx].role == FeatureRole::Pour
                && sample_layer_point(&board.layers[ri.layer_idx].features, drill.center).is_none()
            {
                continue;
            }
            let dist = board.layers[ri.layer_idx].features[ri.feat_idx]
                .shape
                .distance_to_point(drill.center);
            if dist <= r_touch {
                uf.union(i, drill_node);
            }
        }
    }

    // 3. Collect components & resolve names.
    let mut comp_existing_name: HashMap<usize, String> = HashMap::new();
    let mut comp_has_pour: HashMap<usize, bool> = HashMap::new();
    let mut comp_order: Vec<usize> = Vec::new();

    for (i, ri) in feat_refs.iter().enumerate() {
        let root = uf.find(i);
        if !comp_has_pour.contains_key(&root) {
            comp_order.push(root);
        }
        let f = &board.layers[ri.layer_idx].features[ri.feat_idx];
        if f.role == FeatureRole::Pour {
            comp_has_pour.insert(root, true);
        } else {
            comp_has_pour.entry(root).or_insert(false);
        }
        if let Some(net) = &f.net
            && !net.is_empty()
        {
            comp_existing_name.entry(root).or_insert_with(|| net.clone());
        }
    }
    for (d_slot, &d_idx) in drill_indices.iter().enumerate() {
        let root = uf.find(n_feats + d_slot);
        if let Some(net) = &board.drills[d_idx].net
            && !net.is_empty()
        {
            comp_existing_name.entry(root).or_insert_with(|| net.clone());
        }
    }

    let mut comp_final_name: HashMap<usize, String> = HashMap::new();
    let mut plane_count = 0usize;
    let mut net_count = 0usize;
    for root in comp_order {
        if let Some(existing) = comp_existing_name.get(&root) {
            comp_final_name.insert(root, existing.clone());
        } else if comp_has_pour.get(&root).copied().unwrap_or(false) {
            plane_count += 1;
            let name = if plane_count == 1 {
                "GND".to_owned()
            } else {
                format!("PLANE_{plane_count}")
            };
            comp_final_name.insert(root, name);
        } else {
            net_count += 1;
            comp_final_name.insert(root, format!("NET_{net_count}"));
        }
    }

    // 4. Write resolved net names back to unlabeled features and drills.
    for (i, ri) in feat_refs.iter().enumerate() {
        let root = uf.find(i);
        if board.layers[ri.layer_idx].features[ri.feat_idx].net.is_none()
            && let Some(name) = comp_final_name.get(&root)
        {
            board.layers[ri.layer_idx].features[ri.feat_idx].net = Some(name.clone());
        }
    }
    for (d_slot, &d_idx) in drill_indices.iter().enumerate() {
        let root = uf.find(n_feats + d_slot);
        if board.drills[d_idx].net.is_none()
            && let Some(name) = comp_final_name.get(&root)
        {
            board.drills[d_idx].net = Some(name.clone());
        }
    }
}

fn aabb_overlaps(a_min: [f64; 2], a_max: [f64; 2], b_min: [f64; 2], b_max: [f64; 2], tol: f64) -> bool {
    a_min[0] <= b_max[0] + tol
        && a_max[0] >= b_min[0] - tol
        && a_min[1] <= b_max[1] + tol
        && a_max[1] >= b_min[1] - tol
}

fn representative_point(shape: &CopperShape) -> [f64; 2] {
    match shape {
        CopperShape::Segment { a, b, .. } => [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])],
        CopperShape::Arc {
            center,
            radius_m,
            start_rad,
            sweep_rad,
            ..
        } => {
            let ang = start_rad + 0.5 * sweep_rad;
            [center[0] + radius_m * ang.cos(), center[1] + radius_m * ang.sin()]
        }
        CopperShape::Circle { center, .. } | CopperShape::RoundedRect { center, .. } => *center,
        CopperShape::Polygon { outer, .. } => outer.first().copied().unwrap_or([0.0, 0.0]),
    }
}

fn separated_by_clear(features: &[CopperFeature], i: usize, j: usize, probe: [f64; 2]) -> bool {
    let lo = i.min(j);
    let hi = i.max(j);
    features[lo..=hi]
        .iter()
        .any(|f| f.polarity == Polarity::Clear && f.shape.contains_point(probe))
}

fn shapes_touch(a: &CopperShape, b: &CopperShape, tol: f64) -> bool {
    match (a, b) {
        (
            CopperShape::Segment {
                a: a0,
                b: a1,
                width_m: wa,
            },
            CopperShape::Segment {
                a: b0,
                b: b1,
                width_m: wb,
            },
        ) => {
            let max_d = 0.5 * (wa + wb) + tol;
            let d = point_to_segment_dist(*a0, *b0, *b1)
                .min(point_to_segment_dist(*a1, *b0, *b1))
                .min(point_to_segment_dist(*b0, *a0, *a1))
                .min(point_to_segment_dist(*b1, *a0, *a1));
            d <= max_d
        }
        (
            CopperShape::Circle {
                center: ca,
                radius_m: ra,
            },
            CopperShape::Circle {
                center: cb,
                radius_m: rb,
            },
        ) => hypot2(ca[0] - cb[0], ca[1] - cb[1]) <= ra + rb + tol,
        _ => {
            let pa = representative_point(a);
            let pb = representative_point(b);
            a.distance_to_point(pb) <= tol || b.distance_to_point(pa) <= tol
        }
    }
}
