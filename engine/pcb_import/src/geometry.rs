//! Exact 2D vector copper primitives (in metres) and analytic 1D cut-line intersection.
//!
//! Every copper layer in a [`crate::PcbBoard`] is an ordered painter's-algorithm list of
//! [`CopperFeature`]s with [`Polarity::Dark`] (add copper) or [`Polarity::Clear`] (subtract
//! copper). This natively represents both Gerber `%LPD*%`/`%LPC*%` polarity stacks and KiCad
//! tracks/pads/filled zones with cutout holes without pixel aliasing or lossy shape fitting.

use serde::{Deserialize, Serialize};

/// Painter's-order copper polarity (mirrors Gerber `%LPD*%` / `%LPC*%`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    /// Adds copper where the shape is inside.
    #[default]
    Dark,
    /// Removes copper where the shape is inside (e.g. antipads, plane splits, thermal cutouts).
    Clear,
}

/// Optional semantic role of a copper feature (when known from CAD/Gerber X2/manifest).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureRole {
    Trace,
    Pad,
    Pour,
    #[default]
    Unknown,
}

impl FeatureRole {
    /// Of a teardrop of `net`: a part of its trace. One of ground is a part of the pour, as ground needs no way.
    pub(crate) fn of_teardrop(net: Option<&str>) -> Self {
        if net.is_some_and(|net| net.to_ascii_uppercase().contains("GND")) { Self::Pour } else { Self::Trace }
    }

    /// In lower case.
    pub fn label(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Pad => "pad",
            Self::Pour => "pour",
            Self::Unknown => "copper",
        }
    }
}

/// Exact 2D vector copper shape in board coordinates (metres).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CopperShape {
    /// Rounded-end trace stroke from `a` to `b` with width `width_m` (capsule / stadium).
    Segment {
        a: [f64; 2],
        b: [f64; 2],
        width_m: f64,
    },
    /// Circular arc stroke with width `width_m`, starting at `start_rad` and sweeping `sweep_rad`
    /// (positive = counter-clockwise).
    Arc {
        center: [f64; 2],
        radius_m: f64,
        start_rad: f64,
        sweep_rad: f64,
        width_m: f64,
    },
    /// Solid disk (round pad, via annular ring, or circular antipad when `Polarity::Clear`).
    Circle { center: [f64; 2], radius_m: f64 },
    /// Oriented rectangle with optional rounded corners (`corner_radius_m = 0` for sharp rect,
    /// `corner_radius_m = min(w, h)/2` for obround/stadium pad).
    RoundedRect {
        center: [f64; 2],
        width_m: f64,
        height_m: f64,
        #[serde(default)]
        corner_radius_m: f64,
        #[serde(default)]
        rotation_rad: f64,
    },
    /// Closed simple polygon with optional interior cutout holes (planes, pours, custom pads).
    Polygon {
        outer: Vec<[f64; 2]>,
        #[serde(default)]
        holes: Vec<Vec<[f64; 2]>>,
    },
}

impl CopperShape {
    /// The ends and widths of the straight strokes that a trace is drawn with. Empty for other shapes.
    fn strokes(&self) -> Vec<([f64; 2], [f64; 2], f64)> {
        match *self {
            Self::Segment { a, b, width_m } => vec![(a, b, width_m)],
            Self::Arc { center, radius_m, start_rad, sweep_rad, width_m } => {
                let points = sample_arc_points(center, radius_m, start_rad, sweep_rad);
                points.windows(2).map(|w| (w[0], w[1], width_m)).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Whether every width, height and radius is a number that is not negative.
    pub fn has_valid_size(&self) -> bool {
        let sizes = match *self {
            Self::Segment { width_m, .. } => [width_m, 0.0, 0.0],
            Self::Arc { radius_m, width_m, .. } => [radius_m, width_m, 0.0],
            Self::Circle { radius_m, .. } => [radius_m, 0.0, 0.0],
            Self::RoundedRect { width_m, height_m, corner_radius_m, .. } => {
                [width_m, height_m, corner_radius_m]
            }
            Self::Polygon { .. } => [0.0; 3],
        };
        sizes.iter().all(|v| v.is_finite() && *v >= 0.0)
    }
}

/// One copper feature on a PCB layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopperFeature {
    pub shape: CopperShape,
    #[serde(default)]
    pub polarity: Polarity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refdes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
    #[serde(default)]
    pub role: FeatureRole,
}

impl CopperFeature {
    /// Creates a dark signal trace segment on `net`.
    pub fn trace_segment(a: [f64; 2], b: [f64; 2], width_m: f64, net: impl Into<String>) -> Self {
        Self {
            shape: CopperShape::Segment { a, b, width_m },
            polarity: Polarity::Dark,
            net: Some(net.into()),
            refdes: None,
            pin: None,
            role: FeatureRole::Trace,
        }
    }

    /// Creates a dark circular pad.
    pub fn round_pad(center: [f64; 2], diameter_m: f64, net: Option<String>) -> Self {
        Self {
            shape: CopperShape::Circle {
                center,
                radius_m: 0.5 * diameter_m,
            },
            polarity: Polarity::Dark,
            net,
            refdes: None,
            pin: None,
            role: FeatureRole::Pad,
        }
    }

    /// Creates a dark rectangular copper pour/plane `[min, max]`.
    pub fn rect_pour(min: [f64; 2], max: [f64; 2], net: impl Into<String>) -> Self {
        Self {
            shape: CopperShape::Polygon {
                outer: vec![
                    [min[0], min[1]],
                    [max[0], min[1]],
                    [max[0], max[1]],
                    [min[0], max[1]],
                ],
                holes: Vec::new(),
            },
            polarity: Polarity::Dark,
            net: Some(net.into()),
            refdes: None,
            pin: None,
            role: FeatureRole::Pour,
        }
    }

    /// Creates a `Clear` circular cutout (e.g. an antipad in a plane).
    pub fn clear_circle(center: [f64; 2], radius_m: f64) -> Self {
        Self {
            shape: CopperShape::Circle { center, radius_m },
            polarity: Polarity::Clear,
            net: None,
            refdes: None,
            pin: None,
            role: FeatureRole::Pour,
        }
    }

    /// Creates a `Clear` rectangular cutout `[min, max]` (e.g. a plane split or keepout slot).
    pub fn clear_rect(min: [f64; 2], max: [f64; 2]) -> Self {
        Self {
            shape: CopperShape::Polygon {
                outer: vec![
                    [min[0], min[1]],
                    [max[0], min[1]],
                    [max[0], max[1]],
                    [min[0], max[1]],
                ],
                holes: Vec::new(),
            },
            polarity: Polarity::Clear,
            net: None,
            refdes: None,
            pin: None,
            role: FeatureRole::Pour,
        }
    }
}

/// One 1D copper interval `[u0, u1]` along a cross-section cut line (metres from cut origin).
#[derive(Clone, Debug, PartialEq)]
pub struct CutInterval {
    pub u0: f64,
    pub u1: f64,
    pub net: Option<String>,
    pub role: FeatureRole,
}

impl CopperShape {
    /// This shape, moved by `by` (metres).
    pub fn moved_by(&self, by: [f64; 2]) -> Self {
        let mut shape = self.clone();
        let points: Vec<&mut [f64; 2]> = match &mut shape {
            Self::Segment { a, b, .. } => vec![a, b],
            Self::Arc { center, .. } | Self::Circle { center, .. } | Self::RoundedRect { center, .. } => vec![center],
            Self::Polygon { outer, holes } => outer.iter_mut().chain(holes.iter_mut().flatten()).collect(),
        };
        for p in points {
            *p = [p[0] + by[0], p[1] + by[1]];
        }
        shape
    }

    /// Axis-aligned bounding box `(min, max)` in metres.
    pub fn aabb(&self) -> ([f64; 2], [f64; 2]) {
        match self {
            Self::Segment { a, b, width_m } => {
                let r = 0.5 * width_m.abs();
                (
                    [a[0].min(b[0]) - r, a[1].min(b[1]) - r],
                    [a[0].max(b[0]) + r, a[1].max(b[1]) + r],
                )
            }
            Self::Arc {
                center,
                radius_m,
                width_m,
                ..
            } => {
                let r = radius_m.abs() + 0.5 * width_m.abs();
                ([center[0] - r, center[1] - r], [center[0] + r, center[1] + r])
            }
            Self::Circle { center, radius_m } => {
                let r = radius_m.abs();
                ([center[0] - r, center[1] - r], [center[0] + r, center[1] + r])
            }
            Self::RoundedRect {
                center,
                width_m,
                height_m,
                rotation_rad,
                ..
            } => {
                let (s, c) = rotation_rad.sin_cos();
                let hx = 0.5 * width_m.abs();
                let hy = 0.5 * height_m.abs();
                let rx = hx * c.abs() + hy * s.abs();
                let ry = hx * s.abs() + hy * c.abs();
                (
                    [center[0] - rx, center[1] - ry],
                    [center[0] + rx, center[1] + ry],
                )
            }
            Self::Polygon { outer, .. } => {
                if outer.is_empty() {
                    return ([0.0, 0.0], [0.0, 0.0]);
                }
                let mut min = [f64::INFINITY, f64::INFINITY];
                let mut max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
                for p in outer {
                    min[0] = min[0].min(p[0]);
                    min[1] = min[1].min(p[1]);
                    max[0] = max[0].max(p[0]);
                    max[1] = max[1].max(p[1]);
                }
                (min, max)
            }
        }
    }

    /// Whether point `p` lies inside or on the boundary of this shape.
    pub fn contains_point(&self, p: [f64; 2]) -> bool {
        self.distance_to_point(p) <= 1e-12
    }

    /// Euclidean distance from `p` to this shape (`0.0` if `p` is inside or on the boundary).
    pub fn distance_to_point(&self, p: [f64; 2]) -> f64 {
        match self {
            Self::Segment { a, b, width_m } => {
                (point_to_segment_dist(p, *a, *b) - 0.5 * width_m).max(0.0)
            }
            Self::Arc {
                center,
                radius_m,
                start_rad,
                sweep_rad,
                width_m,
            } => {
                let pts = sample_arc_points(*center, *radius_m, *start_rad, *sweep_rad);
                let mut best = f64::INFINITY;
                for w in pts.windows(2) {
                    best = best.min(point_to_segment_dist(p, w[0], w[1]));
                }
                (best - 0.5 * width_m).max(0.0)
            }
            Self::Circle { center, radius_m } => {
                let d = hypot2(p[0] - center[0], p[1] - center[1]);
                (d - radius_m).max(0.0)
            }
            Self::RoundedRect {
                center,
                width_m,
                height_m,
                corner_radius_m,
                rotation_rad,
            } => {
                let (s, c) = (-rotation_rad).sin_cos();
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let lx = (dx * c - dy * s).abs();
                let ly = (dx * s + dy * c).abs();
                let r = corner_radius_m.clamp(0.0, 0.5 * width_m.min(*height_m));
                let qx = (lx - (0.5 * width_m - r)).max(0.0);
                let qy = (ly - (0.5 * height_m - r)).max(0.0);
                (hypot2(qx, qy) - r).max(0.0)
            }
            Self::Polygon { outer, holes } => {
                if outer.len() < 3 {
                    return f64::INFINITY;
                }
                let in_outer = point_in_ring(p, outer);
                let in_hole = holes.iter().any(|h| h.len() >= 3 && point_in_ring(p, h));
                if in_outer && !in_hole {
                    return 0.0;
                }
                let mut best = ring_edge_dist(p, outer);
                for h in holes {
                    best = best.min(ring_edge_dist(p, h));
                }
                best
            }
        }
    }

    /// Exact analytic intersection of this shape with the line segment
    /// `p(u) = origin + u * unit_dir` for `u in [-half_w, +half_w]`.
    ///
    /// Returns sorted, non-overlapping intervals `(u0, u1)` with `u0 < u1`.
    pub fn intersect_cut_line(
        &self,
        origin: [f64; 2],
        unit_dir: [f64; 2],
        half_w: f64,
    ) -> Vec<(f64, f64)> {
        let mut raw = match self {
            Self::Circle { center, radius_m } => {
                intersect_line_circle(origin, unit_dir, *center, *radius_m)
                    .into_iter()
                    .collect()
            }
            Self::Segment { a, b, width_m } => {
                intersect_line_capsule(origin, unit_dir, *a, *b, 0.5 * width_m)
            }
            Self::Arc {
                center,
                radius_m,
                start_rad,
                sweep_rad,
                width_m,
            } => {
                let pts = sample_arc_points(*center, *radius_m, *start_rad, *sweep_rad);
                let mut acc = Vec::new();
                for w in pts.windows(2) {
                    acc.extend(intersect_line_capsule(
                        origin,
                        unit_dir,
                        w[0],
                        w[1],
                        0.5 * width_m,
                    ));
                }
                acc
            }
            Self::RoundedRect {
                center,
                width_m,
                height_m,
                corner_radius_m,
                rotation_rad,
            } => intersect_line_rounded_rect(
                origin,
                unit_dir,
                *center,
                *width_m,
                *height_m,
                *corner_radius_m,
                *rotation_rad,
            ),
            Self::Polygon { outer, holes } => {
                let mut intervals = intersect_line_ring(origin, unit_dir, outer);
                for hole in holes {
                    let cut = intersect_line_ring(origin, unit_dir, hole);
                    intervals = subtract_intervals(&intervals, &cut);
                }
                intervals
            }
        };
        clamp_and_merge(&mut raw, -half_w, half_w)
    }
}

/// Evaluates a layer's painter's-order `features` along the cut line
/// `p(u) = origin + u * unit_dir` for `u in [-half_w, +half_w]`.
///
/// `Dark` features add copper intervals; `Clear` features carve out existing copper intervals.
pub fn intersect_layer_cut(
    features: &[CopperFeature],
    origin: [f64; 2],
    unit_dir: [f64; 2],
    half_w: f64,
) -> Vec<CutInterval> {
    paint_cut(features, |feat| feat.shape.intersect_cut_line(origin, unit_dir, half_w))
}

/// Like [`intersect_layer_cut`], but the traces of `nets` have their drawn width, also where the cut
/// crosses them at a slant. The copper beyond the outermost of them moves along, so that its clearance
/// is the one square to the trace. Their pads and teardrops are left out where the cut
/// crosses the trace itself.
pub fn intersect_trace_cut(
    features: &[CopperFeature],
    origin: [f64; 2],
    unit_dir: [f64; 2],
    half_w: f64,
    nets: &[&str],
) -> Vec<CutInterval> {
    let is_of = |net: Option<&str>, name: &str| net == Some(name);
    // Where the cut crosses the centre lines of the traces
    let mut crossed: Vec<(&str, f64)> = Vec::new();
    for feat in features.iter().filter(|f| f.polarity == Polarity::Dark) {
        let Some(net) = feat.net.as_deref().filter(|net| nets.contains(net)) else { continue };
        for (a, b, _) in feat.shape.strokes() {
            let crossing = stroke_crossing(origin, unit_dir, a, b);
            if crossing.is_within {
                crossed.push((net, crossing.middle));
            }
        }
    }
    let mut intervals = paint_cut(features, |feat| {
        let hits = feat.shape.intersect_cut_line(origin, unit_dir, half_w);
        let is_trace = feat.polarity == Polarity::Dark
            && nets.iter().any(|net| is_of(feat.net.as_deref(), net));
        if !is_trace || hits.is_empty() {
            return hits;
        }
        let strokes = feat.shape.strokes();
        if strokes.is_empty() {
            // A pad or teardrop that the trace goes over is a load on the line and not a wider piece of it
            let is_beside_trace = feat.role != FeatureRole::Pour
                && crossed.iter().any(|&(net, at)| {
                    let reach = hits.iter().map(|(u0, u1)| u0.abs().max(u1.abs())).fold(0.0, f64::max);
                    is_of(feat.net.as_deref(), net) && at.abs() <= reach
                });
            return if is_beside_trace { Vec::new() } else { hits };
        }
        let mut square = Vec::new();
        for (a, b, width_m) in strokes {
            let StrokeCrossing { middle, is_within, .. } = stroke_crossing(origin, unit_dir, a, b);
            // The round end at a bend, beside the stroke that goes on from there
            let is_joint = !is_within
                && crossed.iter().any(|&(net, at)| {
                    is_of(feat.net.as_deref(), net) && (at - middle).abs() < 0.5 * width_m
                });
            if is_joint {
                continue;
            }
            let (lo, hi) = (middle - 0.5 * width_m, middle + 0.5 * width_m);
            let raw = intersect_line_capsule(origin, unit_dir, a, b, 0.5 * width_m);
            square.extend(raw.into_iter().map(|(u0, u1)| (u0.max(lo), u1.min(hi))));
        }
        square.retain(|(u0, u1)| u1 > u0);
        clamp_and_merge(&mut square, -half_w, half_w)
    });

    // The traces that the cut is about, and not another leg of the same net
    let beside = |iv: &CutInterval| iv.u0.max(-iv.u1).max(0.0);
    let traces: Vec<usize> = nets
        .iter()
        .filter_map(|net| {
            (0..intervals.len())
                .filter(|&i| is_of(intervals[i].net.as_deref(), net))
                .min_by(|&a, &b| beside(&intervals[a]).total_cmp(&beside(&intervals[b])))
        })
        .collect();
    for (outermost, side) in [(traces.iter().max(), 1.0), (traces.iter().min(), -1.0)] {
        let Some(&k) = outermost else { continue };
        let Some(gap_m) = square_gap(features, origin, unit_dir, half_w, &intervals[k], side) else {
            continue;
        };
        let (edge, next) = if side > 0.0 {
            (intervals[k].u1, intervals.get(k + 1).map(|iv| iv.u0))
        } else {
            (-intervals[k].u0, k.checked_sub(1).map(|i| -intervals[i].u1))
        };
        // Never away: the closest copper may be at the end of the cut's slanted gap
        let Some(shift) = next.map(|next| side * (edge + gap_m - next).min(0.0)) else { continue };
        let beyond = if side > 0.0 { k + 1..intervals.len() } else { 0..k };
        for iv in &mut intervals[beyond] {
            // Copper that goes on beyond the window still does
            for u in [&mut iv.u0, &mut iv.u1] {
                if u.abs() < half_w - 1e-9 {
                    *u += shift;
                }
            }
        }
    }
    intervals
}

/// Where a cut crosses the centre line of a stroke.
struct StrokeCrossing {
    /// Along the cut. If it passes an end of the stroke, this is level with that end.
    middle: f64,
    /// Whether it doesn't pass an end.
    is_within: bool,
    /// Along the stroke, or zero for a dot.
    tangent: [f64; 2],
}

fn stroke_crossing(origin: [f64; 2], dir: [f64; 2], a: [f64; 2], b: [f64; 2]) -> StrokeCrossing {
    let length = hypot2(b[0] - a[0], b[1] - a[1]);
    let along = |p: [f64; 2]| (p[0] - origin[0]) * dir[0] + (p[1] - origin[1]) * dir[1];
    let off = |p: [f64; 2]| (p[1] - origin[1]) * dir[0] - (p[0] - origin[0]) * dir[1];
    if length <= 1e-12 {
        return StrokeCrossing { middle: along(a), is_within: false, tangent: [0.0; 2] };
    }
    let tangent = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
    let (off_a, off_b) = (off(a), off(b));
    let t = if (off_b - off_a).abs() <= 1e-3 * length {
        // The cut runs along the stroke
        0.5
    } else {
        off_a / (off_a - off_b)
    };
    let is_within = (-1e-9..=1.0 + 1e-9).contains(&t);
    let middle = along(a) + t.clamp(0.0, 1.0) * (along(b) - along(a));
    StrokeCrossing { middle, is_within, tangent }
}

/// Clearance from the trace that `iv` cuts to the next copper on one `side` of it, square to the trace
/// (metres). `None` if the cut is square to it already, or there is nothing.
fn square_gap(
    features: &[CopperFeature],
    origin: [f64; 2],
    dir: [f64; 2],
    half_w: f64,
    iv: &CutInterval,
    side: f64,
) -> Option<f64> {
    let middle = 0.5 * (iv.u0 + iv.u1);
    let center = [origin[0] + middle * dir[0], origin[1] + middle * dir[1]];
    let mut nearest: Option<(f64, [f64; 2])> = None;
    for feat in features.iter().filter(|f| f.polarity == Polarity::Dark && f.net == iv.net) {
        for (a, b, _) in feat.shape.strokes() {
            let distance = point_to_segment_dist(center, a, b);
            if nearest.is_none_or(|(best, _)| distance < best) {
                nearest = Some((distance, stroke_crossing(origin, dir, a, b).tangent));
            }
        }
    }
    let (_, tangent) = nearest.filter(|(distance, _)| *distance < 0.5 * (iv.u1 - iv.u0))?;
    let cos = -tangent[1] * dir[0] + tangent[0] * dir[1];
    // Along the trace there is no telling, and a square cut has the gap itself
    if !(0.2..0.999_9).contains(&cos.abs()) {
        return None;
    }
    let flip = side * cos.signum();
    let square = intersect_layer_cut(features, center, [-tangent[1] * flip, tangent[0] * flip], half_w);
    let trace = square.iter().position(|iv| iv.u0 <= 1e-9 && iv.u1 >= -1e-9)?;
    Some(square.get(trace + 1)?.u0 - square[trace].u1)
}

/// Evaluates painter's-order `features` along a cut, given the intervals where it crosses each.
fn paint_cut(
    features: &[CopperFeature],
    hits_of: impl Fn(&CopperFeature) -> Vec<(f64, f64)>,
) -> Vec<CutInterval> {
    let mut intervals: Vec<CutInterval> = Vec::new();
    for feat in features {
        let hits = hits_of(feat);
        if hits.is_empty() {
            continue;
        }
        match feat.polarity {
            Polarity::Dark => {
                for (u0, u1) in hits {
                    // Carve out any previous interval overlapped by this later Dark feature so
                    // painter's order gives the later feature's net/role cleanly.
                    intervals = subtract_cut_intervals(intervals, u0, u1);
                    intervals.push(CutInterval {
                        u0,
                        u1,
                        net: feat.net.clone(),
                        role: feat.role,
                    });
                }
            }
            Polarity::Clear => {
                for (u0, u1) in hits {
                    intervals = subtract_cut_intervals(intervals, u0, u1);
                }
            }
        }
    }

    // Sort by u0 and coalesce adjacent intervals that share the same net.
    intervals.sort_by(|a, b| a.u0.total_cmp(&b.u0));
    let mut merged: Vec<CutInterval> = Vec::with_capacity(intervals.len());
    for iv in intervals {
        if iv.u1 - iv.u0 <= 1e-11 {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && last.net == iv.net
            && iv.u0 <= last.u1 + 1e-9
        {
            last.u1 = last.u1.max(iv.u1);
            if last.role == FeatureRole::Unknown {
                last.role = iv.role;
            }
            continue;
        }
        merged.push(iv);
    }
    merged
}

/// Evaluates whether point `p` has copper on a painter's-order layer, and if so returns the
/// topmost dark feature's `(net, role)`.
pub fn sample_layer_point<'a>(
    features: impl IntoIterator<Item = &'a CopperFeature>,
    p: [f64; 2],
) -> Option<(Option<&'a str>, FeatureRole)> {
    let mut hit: Option<(Option<&str>, FeatureRole)> = None;
    for feat in features {
        if feat.shape.contains_point(p) {
            match feat.polarity {
                Polarity::Dark => hit = Some((feat.net.as_deref(), feat.role)),
                Polarity::Clear => hit = None,
            }
        }
    }
    hit
}

fn subtract_cut_intervals(intervals: Vec<CutInterval>, c0: f64, c1: f64) -> Vec<CutInterval> {
    let mut out = Vec::with_capacity(intervals.len());
    for iv in intervals {
        if c1 <= iv.u0 || c0 >= iv.u1 {
            out.push(iv);
        } else {
            if c0 > iv.u0 + 1e-11 {
                out.push(CutInterval {
                    u0: iv.u0,
                    u1: c0,
                    net: iv.net.clone(),
                    role: iv.role,
                });
            }
            if c1 < iv.u1 - 1e-11 {
                out.push(CutInterval {
                    u0: c1,
                    u1: iv.u1,
                    net: iv.net,
                    role: iv.role,
                });
            }
        }
    }
    out
}

fn subtract_intervals(base: &[(f64, f64)], cut: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut cur = base.to_vec();
    for &(c0, c1) in cut {
        let mut next = Vec::with_capacity(cur.len());
        for (a, b) in cur {
            if c1 <= a || c0 >= b {
                next.push((a, b));
            } else {
                if c0 > a + 1e-12 {
                    next.push((a, c0));
                }
                if c1 < b - 1e-12 {
                    next.push((c1, b));
                }
            }
        }
        cur = next;
    }
    cur
}

fn clamp_and_merge(intervals: &mut Vec<(f64, f64)>, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    intervals.retain_mut(|iv| {
        iv.0 = iv.0.max(lo);
        iv.1 = iv.1.min(hi);
        iv.1 - iv.0 > 1e-11
    });
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(intervals.len());
    for &(a, b) in intervals.iter() {
        if let Some(last) = out.last_mut()
            && a <= last.1 + 1e-10
        {
            last.1 = last.1.max(b);
        } else {
            out.push((a, b));
        }
    }
    out
}

#[inline]
pub fn hypot2(dx: f64, dy: f64) -> f64 {
    (dx * dx + dy * dy).sqrt()
}

pub fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    if len2 <= 1e-24 {
        return hypot2(p[0] - a[0], p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0);
    let proj = [a[0] + t * ab[0], a[1] + t * ab[1]];
    hypot2(p[0] - proj[0], p[1] - proj[1])
}

pub fn sample_arc_points(
    center: [f64; 2],
    radius_m: f64,
    start_rad: f64,
    sweep_rad: f64,
) -> Vec<[f64; 2]> {
    let n = ((sweep_rad.abs() / (5.0_f64.to_radians())).ceil() as usize).clamp(4, 144);
    (0..=n)
        .map(|i| {
            let ang = start_rad + sweep_rad * (i as f64 / n as f64);
            let (s, c) = ang.sin_cos();
            [center[0] + radius_m * c, center[1] + radius_m * s]
        })
        .collect()
}

fn intersect_line_circle(
    origin: [f64; 2],
    dir: [f64; 2],
    center: [f64; 2],
    radius: f64,
) -> Option<(f64, f64)> {
    if radius <= 0.0 {
        return None;
    }
    let oc = [origin[0] - center[0], origin[1] - center[1]];
    let b = oc[0] * dir[0] + oc[1] * dir[1];
    let c = oc[0] * oc[0] + oc[1] * oc[1] - radius * radius;
    let disc = b * b - c;
    if disc <= 0.0 {
        return None;
    }
    let s = disc.sqrt();
    Some((-b - s, -b + s))
}

/// Exact intersection of a line with a capsule (segment `[a, b]` inflated by radius `r`).
fn intersect_line_capsule(
    origin: [f64; 2],
    dir: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    r: f64,
) -> Vec<(f64, f64)> {
    let mut hits = Vec::with_capacity(3);
    if let Some(h) = intersect_line_circle(origin, dir, a, r) {
        hits.push(h);
    }
    if let Some(h) = intersect_line_circle(origin, dir, b, r) {
        hits.push(h);
    }
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = hypot2(dx, dy);
    if len > 1e-12 && r > 0.0 {
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let angle = dy.atan2(dx);
        if let Some(h) = intersect_line_obb(origin, dir, mid, 0.5 * len, r, angle) {
            hits.push(h);
        }
    }
    hits
}

/// Exact slab intersection of a line with an oriented bounding box centered at `center` with
/// half-extents `(hx, hy)` rotated by `angle_rad`.
fn intersect_line_obb(
    origin: [f64; 2],
    dir: [f64; 2],
    center: [f64; 2],
    hx: f64,
    hy: f64,
    angle_rad: f64,
) -> Option<(f64, f64)> {
    let (s, c) = (-angle_rad).sin_cos();
    let ox = origin[0] - center[0];
    let oy = origin[1] - center[1];
    let lo = [ox * c - oy * s, ox * s + oy * c];
    let ld = [dir[0] * c - dir[1] * s, dir[0] * s + dir[1] * c];

    let mut tmin = f64::NEG_INFINITY;
    let mut tmax = f64::INFINITY;
    for (o, d, h) in [(lo[0], ld[0], hx), (lo[1], ld[1], hy)] {
        if d.abs() < 1e-15 {
            if o < -h || o > h {
                return None;
            }
        } else {
            let t0 = (-h - o) / d;
            let t1 = (h - o) / d;
            tmin = tmin.max(t0.min(t1));
            tmax = tmax.min(t0.max(t1));
            if tmin >= tmax {
                return None;
            }
        }
    }
    Some((tmin, tmax))
}

fn intersect_line_rounded_rect(
    origin: [f64; 2],
    dir: [f64; 2],
    center: [f64; 2],
    width: f64,
    height: f64,
    corner_radius: f64,
    rotation_rad: f64,
) -> Vec<(f64, f64)> {
    let hx = 0.5 * width.abs();
    let hy = 0.5 * height.abs();
    let r = corner_radius.clamp(0.0, hx.min(hy));
    if r <= 1e-12 {
        return intersect_line_obb(origin, dir, center, hx, hy, rotation_rad)
            .into_iter()
            .collect();
    }
    let mut hits = Vec::with_capacity(6);
    if hx - r > 1e-12
        && let Some(h) = intersect_line_obb(origin, dir, center, hx - r, hy, rotation_rad)
    {
        hits.push(h);
    }
    if hy - r > 1e-12
        && let Some(h) = intersect_line_obb(origin, dir, center, hx, hy - r, rotation_rad)
    {
        hits.push(h);
    }
    let (s, c) = rotation_rad.sin_cos();
    let cx = hx - r;
    let cy = hy - r;
    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let lx = sx * cx;
        let ly = sy * cy;
        let corner = [center[0] + lx * c - ly * s, center[1] + lx * s + ly * c];
        if let Some(h) = intersect_line_circle(origin, dir, corner, r) {
            hits.push(h);
        }
    }
    hits
}

/// Exact intersection of a line `p(u) = origin + u * dir` with a closed simple polygon ring.
/// Uses the half-open edge crossing convention (standard even-odd scanline rule).
fn intersect_line_ring(origin: [f64; 2], dir: [f64; 2], ring: &[[f64; 2]]) -> Vec<(f64, f64)> {
    let n = ring.len();
    if n < 3 {
        return Vec::new();
    }
    // Transform vertices into the line's frame: u along `dir`, v perpendicular `(-dir.y, dir.x)`.
    let perp = [-dir[1], dir[0]];
    let mut crossings = Vec::new();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let va = (a[0] - origin[0]) * perp[0] + (a[1] - origin[1]) * perp[1];
        let vb = (b[0] - origin[0]) * perp[0] + (b[1] - origin[1]) * perp[1];
        if (va <= 0.0 && vb > 0.0) || (vb <= 0.0 && va > 0.0) {
            let t = -va / (vb - va);
            let ua = (a[0] - origin[0]) * dir[0] + (a[1] - origin[1]) * dir[1];
            let ub = (b[0] - origin[0]) * dir[0] + (b[1] - origin[1]) * dir[1];
            crossings.push(ua + t * (ub - ua));
        }
    }
    crossings.sort_by(|a, b| a.total_cmp(b));
    let mut intervals = Vec::with_capacity(crossings.len() / 2);
    for pair in crossings.as_chunks::<2>().0 {
        if pair[1] > pair[0] + 1e-12 {
            intervals.push((pair[0], pair[1]));
        }
    }
    intervals
}

pub fn point_in_ring(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    let mut inside = false;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if ((a[1] > p[1]) != (b[1] > p[1]))
            && (p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
        {
            inside = !inside;
        }
    }
    inside
}

pub fn ring_edge_dist(p: [f64; 2], ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        best = best.min(point_to_segment_dist(p, ring[i], ring[(i + 1) % n]));
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_pour_with_clear_antipad_splits_cut_interval() {
        let features = vec![
            CopperFeature::rect_pour([-5e-3, -5e-3], [5e-3, 5e-3], "GND"),
            CopperFeature::clear_circle([0.0, 0.0], 0.5e-3),
        ];
        let ivs = intersect_layer_cut(&features, [0.0, 0.0], [1.0, 0.0], 3e-3);
        assert_eq!(ivs.len(), 2);
        assert!((ivs[0].u0 - (-3e-3)).abs() < 1e-9);
        assert!((ivs[0].u1 - (-0.5e-3)).abs() < 1e-9);
        assert!((ivs[1].u0 - 0.5e-3).abs() < 1e-9);
        assert!((ivs[1].u1 - 3e-3).abs() < 1e-9);
    }

    #[test]
    fn diagonal_trace_perpendicular_cut_gives_exact_width() {
        let w = 0.32e-3;
        let seg = CopperFeature::trace_segment([0.0, 0.0], [10e-3, 10e-3], w, "SIG");
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        // Cut perpendicular to 45-degree trace at midpoint (5 mm, 5 mm)
        let ivs = intersect_layer_cut(&[seg], [5e-3, 5e-3], [-inv_sqrt2, inv_sqrt2], 2e-3);
        assert_eq!(ivs.len(), 1);
        assert!(((ivs[0].u1 - ivs[0].u0) - w).abs() < 1e-9);
    }
}
