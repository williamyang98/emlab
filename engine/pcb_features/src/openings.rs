//! The planes of a copper layer, and where they have no copper.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashSet},
    f64::consts::{FRAC_PI_2, PI, TAU},
};

use i_overlay::{
    core::{fill_rule::FillRule, overlay_rule::OverlayRule},
    float::single::SingleFloatOverlay,
};
use pcb_import::{
    CopperFeature, CopperShape, FeatureRole, Polarity,
    board::CopperLayer,
    geometry::{hypot2, point_in_ring, sample_arc_points},
    triangulate::polygon_signed_area,
};

use crate::{
    elements::{ElementKind, NearMiss},
    reference::{MIN_PLANE_AREA_M2, pour_areas_m2},
};

/// Openings with less area than this are cracks between shapes that nearly touch (square metres).
const MIN_OPENING_AREA_M2: f64 = 0.01e-6;
/// Corners of a circle. It is 0.12 % too narrow between them.
const CIRCLE_CORNERS: usize = 64;
/// How far [`Elements::outside`](crate::Elements::outside) goes on past the planes (metres).
const FRAME_M: f64 = 1.0e-3;
/// Places closer than this are the same (metres).
const SAME_PLACE_M: f64 = 1.0e-6;

type Ring = Vec<[f64; 2]>;
/// Pieces of copper, each with its outline first and then the rings in it. As `i_overlay` wants them.
type Pieces = Vec<Vec<Ring>>;
/// Lowest and highest x and y.
type Bounds = ([f64; 2], [f64; 2]);

/// All pours of one net on one layer, if they are large enough to carry a return current.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    /// Stackup row.
    pub layer: usize,
    pub net: Option<String>,
    /// Of its copper, without the openings (square metres).
    pub area_m2: f64,
    /// That copper. The islands of a piece are the openings in it, cracks, and slots that split it.
    pub pieces: Vec<Region>,
    /// Which features of the layer it is made from.
    pub features: Vec<usize>,
}

/// Tells a [`Plane`] from the others of the board: there is one of each net on a layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaneName {
    /// Stackup row.
    pub layer: usize,
    pub net: Option<String>,
}

impl Plane {
    pub fn name(&self) -> PlaneName {
        PlaneName { layer: self.layer, net: self.net.clone() }
    }

    pub fn is(&self, name: &PlaneName) -> bool {
        self.layer == name.layer && self.net == name.net
    }
}

/// A connected part of a layer: its outline, and the rings in it that aren't part of it (metres).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Region {
    pub outline: Vec<[f64; 2]>,
    pub islands: Vec<Vec<[f64; 2]>>,
}

impl Region {
    /// Lowest and highest x and y (metres).
    pub fn bounds(&self) -> ([f64; 2], [f64; 2]) {
        bounds_of(&self.outline)
    }

    pub fn contains(&self, p: [f64; 2]) -> bool {
        let (min, max) = self.bounds();
        (0..2).all(|i| (min[i]..=max[i]).contains(&p[i]))
            && point_in_ring(p, &self.outline)
            && !self.islands.iter().any(|ring| point_in_ring(p, ring))
    }

    /// Without the islands (square metres).
    pub fn area_m2(&self) -> f64 {
        area_m2(std::iter::once(&self.outline).chain(&self.islands))
    }
}

/// Where the planes of a layer have no copper, with plane all around. Pads, traces and small pours may be in it.
///
/// It doesn't say what it is for: an antipad, a slot and a hole of a hatch look alike. A slot that is open at the
/// edge of the planes is no opening, but a part of what is outside of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Opening {
    /// Stackup row.
    pub layer: usize,
    pub region: Region,
    /// The planes around it. More than one where it separates them.
    pub nets: Vec<Option<String>>,
    /// Which of the board's holes go through it.
    pub drills: Vec<usize>,
}

/// Tells an [`Opening`] from the others of the board, also after some were added or removed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpeningName {
    /// Stackup row.
    pub layer: usize,
    /// The middle of the box around it (metres).
    pub center: [f64; 2],
    /// Width and height of that box (metres). One opening can be around another, with the same middle.
    pub size_m: [f64; 2],
}

impl OpeningName {
    /// Whether both name the same opening, up to rounding.
    pub fn is_same(&self, other: &Self) -> bool {
        let is_near = |a: [f64; 2], b: [f64; 2]| (0..2).all(|i| (a[i] - b[i]).abs() <= SAME_PLACE_M);
        self.layer == other.layer && is_near(self.center, other.center) && is_near(self.size_m, other.size_m)
    }
}

impl Opening {
    pub fn name(&self) -> OpeningName {
        let (min, max) = self.region.bounds();
        OpeningName {
            layer: self.layer,
            center: [0, 1].map(|i| 0.5 * (min[i] + max[i])),
            size_m: [0, 1].map(|i| max[i] - min[i]),
        }
    }
}

/// What [`find_planes`] finds on one layer.
#[derive(Default)]
pub(crate) struct LayerPlanes {
    pub planes: Vec<Plane>,
    pub openings: Vec<Opening>,
    /// What is around the planes. `None` without a plane.
    pub outside: Option<Region>,
    pub near_misses: Vec<NearMiss>,
}

pub(crate) fn find_planes(layer: &CopperLayer) -> LayerPlanes {
    scope::scope!("find_planes");
    let row = layer.stackup_row;
    let mut found = LayerPlanes::default();
    let mut copper: BTreeMap<Option<&str>, Pieces> = BTreeMap::new();
    for (net, area_m2) in pour_areas_m2(layer) {
        let is_of_net = |f: &CopperFeature| is_pour(f) && f.net.as_deref() == net;
        let features: Vec<usize> = (0..layer.features.len()).filter(|&i| is_of_net(&layer.features[i])).collect();
        if area_m2 < MIN_PLANE_AREA_M2 {
            let (min, max) = layer.features[features[0]].shape.aabb();
            let reason =
                format!("{:.2} mm² of pour, and a plane has {:.0} mm² or more", area_m2 * 1e6, MIN_PLANE_AREA_M2 * 1e6);
            let at = [0, 1].map(|i| 0.5 * (min[i] + max[i]));
            let net = net.map(str::to_owned);
            found.near_misses.push(NearMiss { kind: ElementKind::Plane, layer: Some(row), at, net, reason });
            continue;
        }
        let pieces = copper_of(&layer.features, is_of_net);
        let area_m2 = area_m2_of(&pieces);
        let regions = pieces.iter().filter_map(|rings| {
            let (outline, islands) = rings.split_first()?;
            Some(Region { outline: outline.clone(), islands: islands.to_vec() })
        });
        let (net_name, regions) = (net.map(str::to_owned), regions.collect());
        found.planes.push(Plane { layer: row, net: net_name, area_m2, pieces: regions, features });
        copper.insert(net, pieces);
    }
    let corners: Vec<(Option<&str>, HashSet<[i64; 2]>)> = if copper.len() > 1 {
        copper.iter().map(|(net, pieces)| (*net, pieces.iter().flatten().flatten().map(|&p| grid(p)).collect())).collect()
    } else {
        Vec::new()
    };
    let Some(all) = copper.into_values().reduce(|a, b| a.overlay(&b, OverlayRule::Union, FillRule::Positive)) else {
        return found;
    };
    if all.is_empty() {
        return found;
    }
    let (min, max) = bounds_of(all.iter().flatten().flatten());
    let [x0, y0] = min.map(|v| v - FRAME_M);
    let [x1, y1] = max.map(|v| v + FRAME_M);
    let frame: Ring = vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    for mut rings in frame.overlay(&all, OverlayRule::Difference, FillRule::Positive) {
        if rings.is_empty() {
            continue;
        }
        let region = Region { outline: rings.remove(0), islands: rings };
        if region.bounds().0[0] < min[0] - 0.5 * FRAME_M {
            found.outside = Some(region);
            continue;
        }
        let nets = match &found.planes[..] {
            [plane] => vec![plane.net.clone()],
            _ => {
                let touches = |corners: &HashSet<[i64; 2]>| region.outline.iter().any(|&p| is_corner(corners, p));
                corners.iter().filter(|(_, at)| touches(at)).map(|(net, _)| net.map(str::to_owned)).collect()
            }
        };
        let opening = Opening { layer: row, region, nets, drills: Vec::new() };
        let area_m2 = opening.region.area_m2();
        if area_m2 < MIN_OPENING_AREA_M2 {
            let least_mm2 = MIN_OPENING_AREA_M2 * 1e6;
            let reason = format!("a crack of {:.4} mm², and an opening has {least_mm2:.2} mm² or more", area_m2 * 1e6);
            let (kind, at) = (ElementKind::Opening, opening.name().center);
            let net = opening.nets.into_iter().next().flatten();
            found.near_misses.push(NearMiss { kind, layer: Some(row), at, net, reason });
        } else {
            found.openings.push(opening);
        }
    }
    // From left to right. Those in one column differ by rounding only
    let place = |opening: &Opening| opening.name().center.map(|v| (v / SAME_PLACE_M).round());
    let in_order = |a: &Opening, b: &Opening| -> Ordering {
        let ([ax, ay], [bx, by]) = (place(a), place(b));
        ax.total_cmp(&bx).then(ay.total_cmp(&by)).then(b.region.area_m2().total_cmp(&a.region.area_m2()))
    };
    found.openings.sort_by(in_order);
    found
}

/// Which features of `layer` cut out a part of `opening`, once there was copper of `planes`. None if the pours were drawn
/// around it.
pub(crate) fn cuts_of(layer: &CopperLayer, opening: &Opening, planes: &[&Plane]) -> Vec<usize> {
    let Some(&first) = planes.iter().flat_map(|plane| &plane.features).min() else { return Vec::new() };
    let (min, max) = opening.region.bounds();
    let rings: Pieces = vec![std::iter::once(&opening.region.outline).chain(&opening.region.islands).cloned().collect()];
    let is_in = |cut: &CopperFeature| {
        let (a, b) = cut.shape.aabb();
        (0..2).all(|i| a[i] <= max[i] && b[i] >= min[i]) && {
            let cut: Pieces = vec![rings_of(&cut.shape)];
            // More than the rounding where they only touch
            area_m2_of(&rings.overlay(&cut, OverlayRule::Intersect, FillRule::NonZero)) > 1.0e-3 * MIN_OPENING_AREA_M2
        }
    };
    let cuts = layer.features.iter().enumerate().skip(first + 1);
    cuts.filter(|(_, feat)| feat.polarity == Polarity::Clear && is_in(feat)).map(|(i, _)| i).collect()
}

fn is_pour(feat: &CopperFeature) -> bool {
    feat.role == FeatureRole::Pour && feat.polarity == Polarity::Dark
}

/// The copper of those `features` that `is_in` takes, after all that was cut out of it later.
fn copper_of(features: &[CopperFeature], is_in: impl Fn(&CopperFeature) -> bool) -> Pieces {
    // Some files draw a pour, cut it, draw the next one, and so on. What doesn't meet can be in another order, and
    // adding or cutting many at once is much faster. Even steps add, and odd ones cut
    let mut steps: Vec<Vec<&CopperFeature>> = Vec::new();
    let mut boxes: Vec<(usize, Bounds)> = Vec::new();
    for feat in features.iter().filter(|f| f.polarity == Polarity::Clear || is_in(f)) {
        let cuts = feat.polarity == Polarity::Clear;
        let (min, max) = feat.shape.aabb();
        let meets = |(a, b): &Bounds| (0..2).all(|i| a[i] <= max[i] && b[i] >= min[i]);
        let others = boxes.iter().filter(|(step, other)| (step % 2 == 1) != cuts && meets(other));
        let step = match others.map(|(step, _)| step + 1).max() {
            Some(step) => step,
            None if cuts => continue,
            None => 0,
        };
        if steps.len() <= step {
            steps.resize(step + 1, Vec::new());
        }
        steps[step].push(feat);
        boxes.push((step, (min, max)));
    }
    let mut copper = Pieces::new();
    for (step, drawn) in steps.iter().enumerate() {
        let shapes: Pieces = drawn.iter().map(|f| rings_of(&f.shape)).filter(|rings| !rings.is_empty()).collect();
        let rule = if step % 2 == 0 { OverlayRule::Union } else { OverlayRule::Difference };
        copper = copper.overlay(&shapes, rule, FillRule::Positive);
    }
    copper
}

/// The outlines of what is drawn as `shape`, each with the holes in it. An arc is many pieces that overlap.
pub fn outlines_of(shape: &CopperShape) -> Vec<Vec<Vec<[f64; 2]>>> {
    let rings = rings_of(shape);
    match shape {
        CopperShape::Polygon { .. } if !rings.is_empty() => vec![rings],
        _ => rings.into_iter().map(|ring| vec![ring]).collect(),
    }
}

/// Outlines go around to the left, and holes to the right.
fn rings_of(shape: &CopperShape) -> Vec<Ring> {
    let turned = |ring: &Ring, left: bool| {
        let mut ring = ring.clone();
        if (polygon_signed_area(&ring) > 0.0) != left {
            ring.reverse();
        }
        ring
    };
    // Points on a circle. The first is on the x axis, so that the box around it is right
    let arc = |center: [f64; 2], radius_m: f64, from: f64, sweep: f64| {
        let steps = (CIRCLE_CORNERS as f64 * sweep / TAU).round() as usize;
        (0..=steps).map(move |k| {
            let (sin, cos) = (from + sweep * k as f64 / steps as f64).sin_cos();
            [center[0] + radius_m * cos, center[1] + radius_m * sin]
        })
    };
    let stroke = |a: [f64; 2], b: [f64; 2], width_m: f64| -> Ring {
        let across = (b[1] - a[1]).atan2(b[0] - a[0]) - FRAC_PI_2;
        arc(b, 0.5 * width_m, across, PI).chain(arc(a, 0.5 * width_m, across + PI, PI)).collect()
    };
    match *shape {
        CopperShape::Segment { a, b, width_m } => vec![stroke(a, b, width_m)],
        CopperShape::Arc { center, radius_m, start_rad, sweep_rad, width_m } => {
            let points = sample_arc_points(center, radius_m, start_rad, sweep_rad);
            points.windows(2).map(|w| stroke(w[0], w[1], width_m)).collect()
        }
        CopperShape::Circle { center, radius_m } => {
            vec![arc(center, radius_m, 0.0, TAU).take(CIRCLE_CORNERS).collect()]
        }
        CopperShape::RoundedRect { center, width_m, height_m, corner_radius_m, rotation_rad } => {
            let r = corner_radius_m.clamp(0.0, 0.5 * width_m.min(height_m));
            let (dx, dy) = (0.5 * width_m - r, 0.5 * height_m - r);
            let (sin, cos) = rotation_rad.sin_cos();
            let corners = [[dx, dy], [-dx, dy], [-dx, -dy], [dx, -dy]].into_iter().enumerate();
            let ring = corners.flat_map(|(k, corner)| arc(corner, r, k as f64 * FRAC_PI_2, FRAC_PI_2));
            vec![ring.map(|[x, y]| [center[0] + x * cos - y * sin, center[1] + x * sin + y * cos]).collect()]
        }
        CopperShape::Polygon { ref outer, .. } if outer.len() < 3 => Vec::new(),
        CopperShape::Polygon { ref outer, ref holes } => {
            let holes = holes.iter().filter(|ring| ring.len() >= 3).map(|ring| turned(ring, false));
            std::iter::once(turned(outer, true)).chain(holes).collect()
        }
    }
}

fn area_m2<'a>(rings: impl Iterator<Item = &'a Ring>) -> f64 {
    rings.enumerate().map(|(i, ring)| polygon_signed_area(ring).abs() * if i == 0 { 1.0 } else { -1.0 }).sum()
}

fn area_m2_of(pieces: &Pieces) -> f64 {
    pieces.iter().map(|rings| area_m2(rings.iter())).sum()
}

fn bounds_of<'a>(points: impl IntoIterator<Item = &'a [f64; 2]>) -> Bounds {
    let empty = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    points.into_iter().fold(empty, |(min, max), p| ([0, 1].map(|i| min[i].min(p[i])), [0, 1].map(|i| max[i].max(p[i]))))
}

/// Rounding moves the corner of a plane by less than one step of this grid when it is joined with another one.
const GRID_M: f64 = 1.0e-8;

fn grid(p: [f64; 2]) -> [i64; 2] {
    p.map(|v| (v / GRID_M).round() as i64)
}

fn is_corner(corners: &HashSet<[i64; 2]>, p: [f64; 2]) -> bool {
    let [x, y] = grid(p);
    (-1..=1).any(|dx| (-1..=1).any(|dy| corners.contains(&[x + dx, y + dy])))
}

/// Whether something that was cut out later leaves nothing of `features[index]` within `radius_m` of `at`.
pub(crate) fn is_cut_away(features: &[CopperFeature], index: usize, at: [f64; 2], radius_m: f64) -> bool {
    features[index + 1..].iter().filter(|f| f.polarity == Polarity::Clear).any(|cut| {
        // Its outline may only pass by outside of the circle
        cut.shape.contains_point(at) && (0..32).all(|k| {
            let (sin, cos) = (TAU * f64::from(k) / 32.0).sin_cos();
            cut.shape.contains_point([at[0] + radius_m * cos, at[1] + radius_m * sin])
        })
    })
}

/// How far `a` is from `b` (metres).
pub(crate) fn apart_m(a: [f64; 2], b: [f64; 2]) -> f64 {
    hypot2(a[0] - b[0], a[1] - b[1])
}
