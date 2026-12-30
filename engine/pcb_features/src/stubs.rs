//! What hangs off a trace: branches, and pads that the trace goes over.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{CopperShape, PcbBoard, geometry::hypot2};

use crate::path::{Branch, TracePath, TraceSpan};

/// Further from the path than this, a branch or pad belongs to a part of it that isn't profiled (metres).
const ON_PATH_M: f64 = 0.06e-3;

/// What a [`StubFeature`] is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum StubKind {
    Branch(Branch),
    /// One of [`TracePath::pads`].
    Pad(usize),
}

/// A branch or a pad that loads the trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StubFeature {
    pub kind: StubKind,
    /// Which of [`TraceSetup::paths`](crate::TraceSetup::paths) it is on.
    pub path: usize,
    pub net: String,
    /// Where it is on the trace (metres).
    pub at: [f64; 2],
    pub layer: usize,
    /// Which of [`TraceFeatures::lines`](crate::TraceFeatures::lines) it is on, and how far along, from 0 to 1.
    pub line: usize,
    pub along: f64,
}

/// Where `path` has branches, and pads on the way. It is the one at `path_index`.
pub fn find_stubs(path: &TracePath, path_index: usize) -> Vec<StubFeature> {
    let spans: Vec<&TraceSpan> = path.spans().collect();
    let closest = |p: [f64; 2], layer: usize| {
        let on_layer = spans.iter().enumerate().filter(|(_, span)| span.layer == layer);
        on_layer.map(|(i, span)| (i, span.closest_point(p))).min_by(|a, b| a.1.1.total_cmp(&b.1.1))
    };
    let along = |i: usize, p: [f64; 2]| spans[i].distance_along(p) / spans[i].length_m.max(1e-12);
    let mut out = Vec::new();
    for (index, pad) in path.pads.iter().enumerate() {
        let Some((span, (at, _))) = closest(center_of(&pad.shape), pad.layer) else { continue };
        if pad.shape.distance_to_point(at) <= ON_PATH_M {
            let (kind, net) = (StubKind::Pad(index), path.net.clone());
            out.push(StubFeature { kind, net, at, path: path_index, layer: pad.layer, line: span, along: along(span, at) });
        }
    }
    for branch in &path.branches {
        let Some((span, (at, apart_m))) = closest(branch.at, branch.layer) else { continue };
        if apart_m <= ON_PATH_M {
            let (kind, net) = (StubKind::Branch(branch.clone()), path.net.clone());
            out.push(StubFeature { kind, net, at, path: path_index, layer: branch.layer, line: span, along: along(span, at) });
        }
    }
    out
}

/// The middle of the box around `shape`.
pub fn center_of(shape: &CopperShape) -> [f64; 2] {
    let (min, max) = shape.aabb();
    [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])]
}

/// Whether `pad` belongs to a plated hole of `net`.
pub fn is_around_a_hole(board: &PcbBoard, net: &str, pad: &CopperShape) -> bool {
    let center = center_of(pad);
    board.drills.iter().filter(|d| d.plated && d.net.as_deref().is_none_or(|n| n == net)).any(|d| {
        hypot2(d.center[0] - center[0], d.center[1] - center[1]) < 0.25 * d.drill_diameter_m
    })
}
