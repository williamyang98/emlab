//! The copper of a layer, and where a cut line crosses it. The shapes themselves are in [`planar_shapes`].
//!
//! Every copper layer in a [`crate::PcbBoard`] is an ordered painter's-algorithm list of
//! [`CopperFeature`]s with [`Polarity::Dark`] (add copper) or [`Polarity::Clear`] (subtract
//! copper). This natively represents both Gerber `%LPD*%`/`%LPC*%` polarity stacks and KiCad
//! tracks/pads/filled zones with cutout holes without pixel aliasing or lossy shape fitting.

use planar_shapes::{Interval, paint};
use serde::{Deserialize, Serialize};

pub use planar_shapes::{PlanarShape as CopperShape, hypot2, point_to_segment_dist, sample_arc_points};
pub(crate) use planar_shapes::{clamp_and_merge, intersect_line_capsule, point_in_ring, ring_edge_dist};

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
///
/// @design(analysis/trace_impedance#cut-across-the-trace)
pub(crate) fn intersect_trace_cut(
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
    let steps = features.iter().map(|feat| {
        let of = (feat.polarity == Polarity::Dark).then_some((feat.net.as_deref(), feat.role));
        (hits_of(feat), of)
    });
    // Copper of one net is one interval, with the first role that is known
    let painted = paint(steps, |(net, role), (next_net, next_role)| {
        let is_same = net == next_net;
        if is_same && *role == FeatureRole::Unknown {
            *role = *next_role;
        }
        is_same
    });
    let interval = |Interval { u0, u1, of: (net, role) }: Interval<(Option<&str>, _)>| CutInterval { u0, u1, net: net.map(str::to_owned), role };
    painted.into_iter().map(interval).collect()
}

/// Evaluates whether point `p` has copper on a painter's-order layer, and if so returns the
/// topmost dark feature's `(net, role)`.
pub fn sample_layer_point(features: &[CopperFeature], p: [f64; 2]) -> Option<(Option<&str>, FeatureRole)> {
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
