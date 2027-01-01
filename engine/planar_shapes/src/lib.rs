//! Flat shapes in metres, exactly as they are drawn: whether a point is in one, and where a line enters and leaves it.
//!
//! Copper is drawn in order: a shape goes over those before it, or removes them. [`paint`] does that along a line. It is
//! shared by what reads boards and by what solves them, and knows neither.

use serde::{Deserialize, Serialize};

/// In metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PlanarShape {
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

impl PlanarShape {
    pub fn rect(min: [f64; 2], max: [f64; 2]) -> Self {
        Self::RoundedRect {
            center: [0, 1].map(|k| 0.5 * (min[k] + max[k])),
            width_m: max[0] - min[0],
            height_m: max[1] - min[1],
            corner_radius_m: 0.0,
            rotation_rad: 0.0,
        }
    }

    pub fn circle(center: [f64; 2], radius_m: f64) -> Self {
        Self::Circle { center, radius_m }
    }

    pub fn polygon(outer: Vec<[f64; 2]>) -> Self {
        Self::Polygon { outer, holes: Vec::new() }
    }

    /// A straight trace with round ends.
    pub fn trace(a: [f64; 2], b: [f64; 2], width_m: f64) -> Self {
        Self::Segment { a, b, width_m }
    }

    /// The ends and widths of the straight strokes that a trace is drawn with. Empty for other shapes.
    pub fn strokes(&self) -> Vec<([f64; 2], [f64; 2], f64)> {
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

impl PlanarShape {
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

/// A part of a line, and what it goes over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval<T> {
    pub u0: f64,
    pub u1: f64,
    pub of: T,
}

/// What is on top along a line, in order. `steps` has the shapes in the order that they are drawn in: where the line
/// crosses each, and what it is, or `None` if it removes what is there. `join` is asked about two intervals that touch. If it
/// says `true`, they become one, with what it made of the first.
pub fn paint<T: Clone>(
    steps: impl IntoIterator<Item = (Vec<(f64, f64)>, Option<T>)>,
    mut join: impl FnMut(&mut T, &T) -> bool,
) -> Vec<Interval<T>> {
    let mut intervals: Vec<Interval<T>> = Vec::new();
    for (hits, of) in steps {
        for (u0, u1) in hits {
            remove(&mut intervals, u0, u1);
            intervals.extend(of.clone().map(|of| Interval { u0, u1, of }));
        }
    }
    intervals.sort_by(|a, b| a.u0.total_cmp(&b.u0));
    let mut merged: Vec<Interval<T>> = Vec::with_capacity(intervals.len());
    for interval in intervals.into_iter().filter(|interval| interval.u1 - interval.u0 > 1e-11) {
        if let Some(last) = merged.last_mut()
            && interval.u0 <= last.u1 + 1e-9
            && join(&mut last.of, &interval.of)
        {
            last.u1 = last.u1.max(interval.u1);
        } else {
            merged.push(interval);
        }
    }
    merged
}

/// Takes the part from `from` to `to` out of all intervals.
fn remove<T: Clone>(intervals: &mut Vec<Interval<T>>, from: f64, to: f64) {
    if intervals.iter().all(|interval| to <= interval.u0 || from >= interval.u1) {
        return;
    }
    let mut left = Vec::with_capacity(intervals.len() + 1);
    for interval in intervals.drain(..) {
        if to <= interval.u0 || from >= interval.u1 {
            left.push(interval);
            continue;
        }
        if from > interval.u0 + 1e-11 {
            left.push(Interval { u1: from, of: interval.of.clone(), ..interval });
        }
        if to < interval.u1 - 1e-11 {
            left.push(Interval { u0: to, ..interval });
        }
    }
    *intervals = left;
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

/// Sorted, cut off at `lo` and `hi`, and with those that touch as one.
pub fn clamp_and_merge(intervals: &mut Vec<(f64, f64)>, lo: f64, hi: f64) -> Vec<(f64, f64)> {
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

/// Of `dx` and `dy`, faster than [`f64::hypot`].
#[inline]
pub fn hypot2(dx: f64, dy: f64) -> f64 {
    (dx * dx + dy * dy).sqrt()
}

/// From `p` to the closest point between `a` and `b`.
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

/// The ends of straight pieces of 5° or less.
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
pub fn intersect_line_capsule(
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

/// Whether `p` is in a closed polygon.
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

/// To the edge of a closed polygon, from the inside too.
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

    fn rect(center: [f64; 2], size: [f64; 2], rotation_rad: f64) -> PlanarShape {
        PlanarShape::RoundedRect { center, width_m: size[0], height_m: size[1], corner_radius_m: 0.0, rotation_rad }
    }

    #[test]
    fn later_shapes_go_over_earlier_ones() {
        let shapes = [
            (rect([0.0, 0.0], [10.0, 2.0], 0.0), Some("plane")),
            (PlanarShape::Circle { center: [0.0, 0.0], radius_m: 1.0 }, None),
            (rect([0.0, 0.0], [1.0, 1.0], 0.0), Some("pad")),
            (rect([4.0, 0.0], [4.0, 1.0], 0.0), Some("plane")),
        ];
        let steps = shapes.iter().map(|(shape, of)| (shape.intersect_cut_line([0.0; 2], [1.0, 0.0], 20.0), *of));
        let found = paint(steps, |a, b| a == b);
        let expected = [(-5.0, -1.0, "plane"), (-0.5, 0.5, "pad"), (1.0, 6.0, "plane")];
        assert_eq!(found.len(), expected.len(), "{found:?}");
        for (interval, (u0, u1, of)) in found.iter().zip(expected) {
            assert!((interval.u0 - u0).abs() < 1e-9 && (interval.u1 - u1).abs() < 1e-9 && interval.of == of, "{interval:?}");
        }
    }

    /// Where a line is in a shape agrees with which points are in it, for each kind and at a slant.
    #[test]
    fn lines_and_points_agree() {
        let shapes = [
            PlanarShape::Segment { a: [-1.0, -0.5], b: [1.5, 0.7], width_m: 0.6 },
            PlanarShape::Arc { center: [0.1, 0.2], radius_m: 1.2, start_rad: 0.3, sweep_rad: 2.0, width_m: 0.4 },
            PlanarShape::Circle { center: [0.3, -0.2], radius_m: 0.9 },
            PlanarShape::RoundedRect { center: [0.0; 2], width_m: 2.0, height_m: 1.0, corner_radius_m: 0.3, rotation_rad: 0.4 },
            PlanarShape::Polygon {
                outer: vec![[-1.5, -1.0], [1.5, -1.0], [1.0, 1.0], [-1.0, 1.2]],
                holes: vec![vec![[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]]],
            },
        ];
        for shape in &shapes {
            let mut crossed = 0;
            for k in 0..20 {
                let (sin, cos) = (0.31 * f64::from(k)).sin_cos();
                let origin = [0.05 * f64::from(k) - 0.5, 0.11];
                let inside = shape.intersect_cut_line(origin, [cos, sin], 3.0);
                crossed += inside.len();
                for step in 0..600 {
                    let u = 0.01 * f64::from(step) - 2.995;
                    let is_at_edge = inside.iter().any(|(u0, u1)| (u - u0).abs() < 1e-3 || (u - u1).abs() < 1e-3);
                    let is_in = inside.iter().any(|(u0, u1)| (*u0..=*u1).contains(&u));
                    let point = [origin[0] + u * cos, origin[1] + u * sin];
                    assert!(is_at_edge || is_in == shape.contains_point(point), "{shape:?} at {point:?}");
                }
            }
            assert!(crossed > 10);
        }
    }
}
