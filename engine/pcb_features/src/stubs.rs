//! What hangs off a trace: branches, and pads that the trace goes over.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{CopperShape, DrillHole, PcbBoard, geometry::hypot2};

use crate::path::{Branch, PathPad, TracePath, TraceSpan};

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

impl TracePath {
    /// The trace on `layer` that is closest to `p`, by its place in [`Self::spans`], and the closest point on it.
    fn closest_span(&self, p: [f64; 2], layer: usize) -> Option<(usize, &TraceSpan, [f64; 2], f64)> {
        let on_layer = self.spans().enumerate().filter(|(_, span)| span.layer == layer);
        let closest = on_layer.map(|(i, span)| (i, span, span.closest_point(p)));
        closest.min_by(|a, b| a.2.1.total_cmp(&b.2.1)).map(|(i, span, (at, apart_m))| (i, span, at, apart_m))
    }

    /// Those of [`Self::pads`] that its traces go over. After [`TraceConfig::range_m`](crate::TraceConfig::range_m), the
    /// rest is past the ends.
    pub fn pads_here(&self) -> impl Iterator<Item = &PathPad> {
        self.pads.iter().filter(|pad| self.place_of_pad(pad).is_some())
    }

    /// Those of [`Self::branches`] that leave one of its traces.
    pub fn branches_here(&self) -> impl Iterator<Item = &Branch> {
        self.branches.iter().filter(|branch| self.place_of_branch(branch).is_some())
    }

    fn place_of_pad(&self, pad: &PathPad) -> Option<(usize, &TraceSpan, [f64; 2])> {
        let (i, span, at, _) = self.closest_span(center_of(&pad.shape), pad.layer)?;
        (pad.shape.distance_to_point(at) <= ON_PATH_M).then_some((i, span, at))
    }

    fn place_of_branch(&self, branch: &Branch) -> Option<(usize, &TraceSpan, [f64; 2])> {
        let (i, span, at, apart_m) = self.closest_span(branch.at, branch.layer)?;
        (apart_m <= ON_PATH_M).then_some((i, span, at))
    }
}

/// Where `path` has branches, and pads on the way. It is the one at `path_index`.
pub fn find_stubs(path: &TracePath, path_index: usize) -> Vec<StubFeature> {
    let feature = |kind: StubKind, layer: usize, (line, span, at): (usize, &TraceSpan, [f64; 2])| {
        let along = span.distance_along(at) / span.length_m.max(1e-12);
        StubFeature { kind, net: path.net.clone(), at, path: path_index, layer, line, along }
    };
    let pads = path.pads.iter().enumerate();
    let pads = pads.filter_map(|(i, pad)| Some(feature(StubKind::Pad(i), pad.layer, path.place_of_pad(pad)?)));
    let branches = path.branches.iter().filter_map(|branch| {
        Some(feature(StubKind::Branch(branch.clone()), branch.layer, path.place_of_branch(branch)?))
    });
    pads.chain(branches).collect()
}

/// The middle of the box around `shape`.
pub fn center_of(shape: &CopperShape) -> [f64; 2] {
    let (min, max) = shape.aabb();
    [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])]
}

/// Whether `pad` belongs to a plated hole of `net`.
pub fn is_around_a_hole(board: &PcbBoard, net: &str, pad: &CopperShape) -> bool {
    hole_of(board, net, pad).is_some()
}

/// The plated hole of `net` that `pad` is around.
pub fn hole_of<'a>(board: &'a PcbBoard, net: &str, pad: &CopperShape) -> Option<&'a DrillHole> {
    let center = center_of(pad);
    board.drills.iter().filter(|d| d.plated && d.net.as_deref().is_none_or(|n| n == net)).find(|d| {
        hypot2(d.center[0] - center[0], d.center[1] - center[1]) < 0.25 * d.drill_diameter_m
    })
}
