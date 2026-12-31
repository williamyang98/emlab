//! [`Elements`]: what each piece of copper of a board is. The level above the board itself, which knows no trace yet.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::fmt::{Display, Write as _};

use pcb_import::{
    CopperShape, DrillHole, FeatureRole, PcbBoard, Polarity,
    geometry::sample_arc_points,
};

use crate::openings::{Opening, OpeningName, Plane, Region, apart_m, find_planes, is_cut_away};

/// Shorter pieces of a trace than this are dots (metres).
const MIN_TRACE_M: f64 = 1.0e-9;

/// The pieces that a board is made of, found without knowing which trace is asked for.
///
/// Each says which features and holes of the [`PcbBoard`] it was made from. Those are numbers in lists, which change with
/// the board. What stays is the layer and the place of an element.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Elements {
    pub traces: Vec<TraceSegment>,
    /// Pads, pours and other areas of copper, in the order in which they are drawn.
    pub areas: Vec<CopperArea>,
    pub vias: Vec<Via>,
    pub planes: Vec<Plane>,
    pub openings: Vec<Opening>,
    /// Of each layer with planes: its stackup row, and what is around them.
    pub outside: Vec<(usize, Region)>,
    pub near_misses: Vec<NearMiss>,
}

/// A straight piece of a trace. An arc is many of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceSegment {
    /// Stackup row.
    pub layer: usize,
    pub net: Option<String>,
    /// Of its centre line (metres).
    pub ends: [[f64; 2]; 2],
    pub width_m: f64,
    /// Which feature of the layer it was made from.
    pub feature: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AreaKind {
    /// The pad of a part, a via or a hole. `pin` is its part and pad, such as `U4.29`, if it has one.
    Pad { pin: Option<String> },
    /// Of any size. The large ones are in a [`Plane`] too.
    Pour,
    /// Teardrops, and copper that says nothing about itself.
    Other,
}

/// An area of copper. An oval pad may be drawn as a line with round ends, and is a [`TraceSegment`] too, as a trace can
/// go on along it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopperArea {
    /// Stackup row.
    pub layer: usize,
    pub net: Option<String>,
    pub kind: AreaKind,
    /// As drawn, also where something was cut out of it later.
    pub shape: CopperShape,
    /// Which feature of the layer it was made from.
    pub feature: usize,
}

/// A plated hole, also that of a pin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Via {
    pub hole: DrillHole,
    /// Its round pads, from the top down.
    pub pads: Vec<ViaPad>,
    /// Stackup rows of the layers with copper of its net at the hole, from the top down.
    pub joins: Vec<usize>,
    /// Which of the board's holes it is. `None` for one that isn't on the board.
    pub drill: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaPad {
    /// Stackup row.
    pub layer: usize,
    pub diameter_m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementKind {
    Trace,
    Via,
    Plane,
    Opening,
}

/// Something that is nearly an element, and why it is none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NearMiss {
    pub kind: ElementKind,
    /// Stackup row. `None` for a hole.
    pub layer: Option<usize>,
    /// Its middle (metres).
    pub at: [f64; 2],
    pub net: Option<String>,
    pub reason: String,
}

/// What the planes of a layer are at one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlaneAt<'a> {
    Copper,
    Opening(&'a Opening),
    /// Past the edge of the planes, or in a slot that is open there.
    Outside,
}

impl Via {
    /// Finds the pads and the copper at `hole`, which is the board's hole number `drill`.
    pub(crate) fn measure(board: &PcbBoard, hole: &DrillHole, drill: Option<usize>) -> Self {
        let mut pads = Vec::new();
        let mut joins = Vec::new();
        for (row, layer) in spanned_layers(board, hole) {
            let diameter_m = board.measure_pad_diameter_m(hole.center, row, hole.net.as_deref());
            pads.extend(diameter_m.map(|diameter_m| ViaPad { layer: row, diameter_m }));
            let reach_m = Self::reach_of_m(hole);
            let is_joined = layer.iter().enumerate().any(|(i, feat)| {
                feat.polarity == Polarity::Dark
                    && (hole.net.is_none() || feat.net == hole.net)
                    && feat.shape.distance_to_point(hole.center) <= reach_m
                    && !is_cut_away(layer, i, hole.center, reach_m)
            });
            if is_joined {
                joins.push(row);
            }
        }
        Self { hole: hole.clone(), pads, joins, drill }
    }

    /// How far from its centre it connects to copper (metres).
    pub fn reach_m(&self) -> f64 {
        Self::reach_of_m(&self.hole)
    }

    fn reach_of_m(hole: &DrillHole) -> f64 {
        (0.5 * hole.drill_diameter_m).max(0.15e-3) + 0.10e-3
    }

    /// Of its pad on stackup row `layer` (metres).
    pub fn pad_diameter_m(&self, layer: usize) -> Option<f64> {
        self.pads.iter().find(|pad| pad.layer == layer).map(|pad| pad.diameter_m)
    }
}

/// The copper layers that `hole` goes through, from the top down, with their stackup rows.
fn spanned_layers<'a>(
    board: &'a PcbBoard,
    hole: &DrillHole,
) -> impl Iterator<Item = (usize, &'a [pcb_import::CopperFeature])> {
    let (first, last) = (hole.start_layer.min(hole.end_layer), hole.start_layer.max(hole.end_layer));
    (first..=last).filter_map(|row| Some((row, &board.layer_by_row(row)?.features[..])))
}

impl Elements {
    /// Everything on `board`.
    pub fn find(board: &PcbBoard) -> Self {
        scope::scope!("Elements::find");
        let mut found = Self::copper(board, None);
        for layer in &board.layers {
            let mut on_layer = find_planes(layer);
            found.planes.append(&mut on_layer.planes);
            found.openings.append(&mut on_layer.openings);
            found.outside.extend(on_layer.outside.map(|region| (layer.stackup_row, region)));
            found.near_misses.append(&mut on_layer.near_misses);
        }
        for (drill, hole) in board.drills.iter().enumerate() {
            for row in 0..board.stackup.layers.len() {
                if let Some(PlaneAt::Opening(opening)) = found.plane_at(row, hole.center) {
                    let name = opening.name();
                    let opening = found.openings.iter_mut().find(|opening| opening.name() == name);
                    opening.expect("it is one of them").drills.push(drill);
                }
            }
        }
        found
    }

    /// Only the traces, areas and vias that `net` may use. The planes and openings are missing, as finding those takes
    /// longer and the way of a trace doesn't need them.
    pub fn of_net(board: &PcbBoard, net: &str) -> Self {
        Self::copper(board, Some(net))
    }

    /// The traces, areas and vias of all nets, without the planes and openings.
    pub fn copper_of(board: &PcbBoard) -> Self {
        Self::copper(board, None)
    }

    fn copper(board: &PcbBoard, only: Option<&str>) -> Self {
        let mut found = Self::default();
        for layer in &board.layers {
            let row = layer.stackup_row;
            for (feature, feat) in layer.features.iter().enumerate() {
                if feat.polarity != Polarity::Dark || only.is_some_and(|net| feat.net.as_deref() != Some(net)) {
                    continue;
                }
                let strokes = match feat.shape {
                    CopperShape::Segment { a, b, width_m } => Some((vec![a, b], width_m)),
                    CopperShape::Arc { center, radius_m, start_rad, sweep_rad, width_m } => {
                        Some((sample_arc_points(center, radius_m, start_rad, sweep_rad), width_m))
                    }
                    _ => None,
                };
                let kind = match feat.role {
                    FeatureRole::Pad => {
                        let pin = feat.refdes.as_ref().zip(feat.pin.as_ref());
                        Some(AreaKind::Pad { pin: pin.map(|(part, pad)| format!("{part}.{pad}")) })
                    }
                    FeatureRole::Pour => Some(AreaKind::Pour),
                    _ => strokes.is_none().then_some(AreaKind::Other),
                };
                if let Some(kind) = kind {
                    let (net, shape) = (feat.net.clone(), feat.shape.clone());
                    found.areas.push(CopperArea { layer: row, net, kind, shape, feature });
                }
                let Some((points, width_m)) = strokes.filter(|_| feat.role != FeatureRole::Pour) else { continue };
                for ends in points.windows(2).map(|w| [w[0], w[1]]) {
                    let net = feat.net.clone();
                    if apart_m(ends[0], ends[1]) > MIN_TRACE_M {
                        found.traces.push(TraceSegment { layer: row, net, ends, width_m, feature });
                    } else if feat.role != FeatureRole::Pad {
                        let reason = "its ends are in the same place".to_owned();
                        let (kind, layer) = (ElementKind::Trace, Some(row));
                        found.near_misses.push(NearMiss { kind, layer, at: ends[0], net, reason });
                    }
                }
            }
        }
        for (drill, hole) in board.drills.iter().enumerate() {
            if only.is_some() && hole.net.is_some() && hole.net.as_deref() != only {
                continue;
            }
            if hole.plated {
                found.vias.push(Via::measure(board, hole, Some(drill)));
            } else {
                let reason = format!("the hole of {} isn't plated", hole.size_label());
                let (kind, net) = (ElementKind::Via, hole.net.clone());
                found.near_misses.push(NearMiss { kind, layer: None, at: hole.center, net, reason });
            }
        }
        found
    }

    /// The pads, each with its pin if it has one.
    pub fn pads(&self) -> impl Iterator<Item = (&CopperArea, Option<&str>)> {
        self.areas.iter().filter_map(|area| match &area.kind {
            AreaKind::Pad { pin } => Some((area, pin.as_deref())),
            _ => None,
        })
    }

    /// What the planes on stackup row `layer` are at `p`. `None` if it has none.
    pub fn plane_at(&self, layer: usize, p: [f64; 2]) -> Option<PlaneAt<'_>> {
        let (_, outside) = self.outside.iter().find(|(row, _)| *row == layer)?;
        let (min, max) = outside.bounds();
        if !(0..2).all(|i| (min[i]..=max[i]).contains(&p[i])) || outside.contains(p) {
            return Some(PlaneAt::Outside);
        }
        let opening = self.openings.iter().find(|opening| opening.layer == layer && opening.region.contains(p));
        Some(opening.map_or(PlaneAt::Copper, PlaneAt::Opening))
    }

    /// The opening on stackup row `layer` that `p` is in.
    pub fn opening_at(&self, layer: usize, p: [f64; 2]) -> Option<&Opening> {
        match self.plane_at(layer, p)? {
            PlaneAt::Opening(opening) => Some(opening),
            _ => None,
        }
    }

    pub fn opening(&self, name: &OpeningName) -> Option<&Opening> {
        self.openings.iter().find(|opening| opening.name().is_same(name))
    }

    /// One line for each element, with its layer and place first, in millimetres. `board` is the one that they were found on.
    pub fn to_text(&self, board: &PcbBoard) -> String {
        let layer = |row: usize| board.layer_by_row(row).map_or("?", |layer| &layer.name);
        let mut out = String::new();
        let mut line = |text: String| writeln!(out, "{text}").expect("a String takes all text");
        for trace in &self.traces {
            let [a, b] = trace.ends.map(place);
            let (on, net, width) = (layer(trace.layer), or_none(trace.net.as_deref()), mm(trace.width_m));
            line(format!("trace {on} from={a} to={b} width={width} net={net} feature={}", trace.feature));
        }
        for area in &self.areas {
            let (kind, pin) = match &area.kind {
                AreaKind::Pad { pin } => ("pad", format!(" pin={}", or_none(pin.as_deref()))),
                AreaKind::Pour => ("pour", String::new()),
                AreaKind::Other => ("copper", String::new()),
            };
            let (min, max) = area.shape.aabb();
            let (at, size) = (place([0, 1].map(|i| 0.5 * (min[i] + max[i]))), size([0, 1].map(|i| max[i] - min[i])));
            let (on, net) = (layer(area.layer), or_none(area.net.as_deref()));
            line(format!("{kind} {on} at={at} size={size} net={net}{pin} feature={}", area.feature));
        }
        for via in &self.vias {
            let pads: Vec<String> =
                via.pads.iter().map(|pad| format!("{}:{}", layer(pad.layer), mm(pad.diameter_m))).collect();
            let joins: Vec<&str> = via.joins.iter().map(|&row| layer(row)).collect();
            line(format!(
                "via at={} hole={} from={} to={} joins={} pads={} net={} drill={}",
                place(via.hole.center),
                via.hole.size_label().replace(' ', ""),
                layer(via.hole.start_layer),
                layer(via.hole.end_layer),
                list(&joins),
                list(&pads),
                or_none(via.hole.net.as_deref()),
                via.drill.map_or_else(|| "none".to_owned(), |drill| drill.to_string()),
            ));
        }
        for plane in &self.planes {
            let (on, net) = (layer(plane.layer), or_none(plane.net.as_deref()));
            line(format!("plane {on} net={net} area={} features={}", mm2(plane.area_m2), list(&plane.features)));
        }
        for opening in &self.openings {
            let name = opening.name();
            let nets: Vec<String> = opening.nets.iter().map(|net| or_none(net.as_deref())).collect();
            line(format!(
                "opening {} at={} size={} area={} planes={} islands={} drills={}",
                layer(name.layer),
                place(name.center),
                size(name.size_m),
                mm2(opening.region.area_m2()),
                list(&nets),
                opening.region.islands.len(),
                list(&opening.drills),
            ));
        }
        for miss in &self.near_misses {
            let kind = match miss.kind {
                ElementKind::Trace => "trace",
                ElementKind::Via => "via",
                ElementKind::Plane => "plane",
                ElementKind::Opening => "opening",
            };
            let on = miss.layer.map(|row| format!(" {}", layer(row))).unwrap_or_default();
            line(format!("no {kind}{on} at={} net={}: {}", place(miss.at), or_none(miss.net.as_deref()), miss.reason));
        }
        out
    }
}

/// `12.5` instead of `12.5000`, and no `-0`.
fn number(value: f64) -> String {
    let text = format!("{value:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" { "0".to_owned() } else { text.to_owned() }
}

pub(crate) fn mm(value_m: f64) -> String {
    number(value_m * 1e3)
}

fn mm2(value_m2: f64) -> String {
    number(value_m2 * 1e6)
}

pub(crate) fn place(at_m: [f64; 2]) -> String {
    at_m.map(mm).join(",")
}

fn size(size_m: [f64; 2]) -> String {
    size_m.map(mm).join("x")
}

fn or_none(name: Option<&str>) -> String {
    name.unwrap_or("none").to_owned()
}

fn list<T: Display>(items: &[T]) -> String {
    let items: Vec<String> = items.iter().map(T::to_string).collect();
    if items.is_empty() { "none".to_owned() } else { items.join(",") }
}

/// The fraction of the way from `ends[0]` to `ends[1]` that is closest to `p`.
pub(crate) fn closest_on([a, b]: [[f64; 2]; 2], p: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0)
}
