//! [`TraceFeatures`]: what a signal meets on its way from port 1 to port 2, as measured on the board.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{PcbBoard, geometry::hypot2};

use crate::{
    elements::Elements,
    error::FeatureError,
    path::{PairPoint, TracePathItem, TraceSpan},
    plane_gaps::{PathPoint, PlaneGap, find_gaps},
    reference::ReferenceNets,
    setup::TraceSetup,
    stubs::{StubFeature, find_stubs},
    via::{ViaFeature, ViaPlace, zone_radius},
};

/// What a trace or a pair is made of, and what loads it.
///
/// It can be changed before it is solved: without one of its [`Self::stubs`], the results are those of a board that
/// doesn't have it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceFeatures {
    pub setup: TraceSetup,
    /// The nets that count as ground.
    pub references: ReferenceNets,
    /// The way of the signal, in its order. Each starts where the one before ends.
    pub way: Vec<WayFeature>,
    /// Pads on the way, and branches that lead away from it. Empty without
    /// [`TraceConfig::branches`](crate::TraceConfig::branches).
    pub stubs: Vec<StubFeature>,
    /// Gaps in the planes that the trace goes over.
    pub plane_gaps: Vec<PlaneGap>,
    /// From where to where along the way there is a gap that has no end near the trace (metres).
    pub endless_gaps_m: Vec<[f64; 2]>,
    /// With the height of its vias (metres).
    pub total_length_m: f64,
}

/// A feature that has a length along the way.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WayFeature {
    Line(LineFeature),
    Via(Box<ViaFeature>),
}

/// A trace on one layer, or the two of a pair, from one via or port to the next.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineFeature {
    pub span: TraceSpan,
    /// The other one of a pair.
    pub partner: Option<TraceSpan>,
    /// Distance from port 1 to its start (metres).
    pub start_m: f64,
    /// The part of it, from 0 to 1, that is outside of [`ViaFeature::zone_radius_m`] at its ends. If it is all inside,
    /// both are in its middle.
    pub clear_of_vias: [f64; 2],
}

impl LineFeature {
    /// The mean length of a pair (metres).
    pub fn length_m(&self) -> f64 {
        let partner = self.partner.as_ref().unwrap_or(&self.span);
        0.5 * (self.span.length_m + partner.length_m)
    }

    /// Centre and direction of the cut at `along` the line, from 0 to 1.
    pub fn cut_at(&self, along: f64) -> ([f64; 2], [f64; 2]) {
        let s = along * self.span.length_m;
        let (pos, tangent, _) = self.span.sample_at(s);
        let across = [-tangent[1], tangent[0]];
        let Some(partner) = &self.partner else {
            return (pos, across);
        };
        let PairPoint { on_span: p, on_partner: n } = self.span.pair_at(partner, s);
        let center = [0.5 * (p[0] + n[0]), 0.5 * (p[1] + n[1])];
        let distance = hypot2(p[0] - n[0], p[1] - n[1]);
        if distance <= 1e-6 {
            return (center, across);
        }
        (center, [(p[0] - n[0]) / distance, (p[1] - n[1]) / distance])
    }
}

/// A circle around a via that isn't part of the lines.
#[derive(Clone, Copy)]
struct Zone {
    center: [f64; 2],
    radius_m: f64,
}

/// See [`LineFeature::clear_of_vias`].
fn clear_of_vias(span: &TraceSpan, before: Option<Zone>, after: Option<Zone>) -> [f64; 2] {
    const STEPS: usize = 400;
    let is_clear = |i: &usize, via: &Zone| {
        let (pos, ..) = span.sample_at(*i as f64 / STEPS as f64 * span.length_m);
        hypot2(pos[0] - via.center[0], pos[1] - via.center[1]) >= via.radius_m
    };
    let start = before.map_or(Some(0), |via| (0..=STEPS).find(|i| is_clear(i, &via)));
    let end = after.map_or(Some(STEPS), |via| (0..=STEPS).rfind(|i| is_clear(i, &via)));
    match (start, end) {
        (Some(start), Some(end)) if start < end => {
            [start as f64 / STEPS as f64, end as f64 / STEPS as f64]
        }
        _ => [0.5, 0.5],
    }
}

impl TraceFeatures {
    /// Finds everything along the traces of `setup`.
    pub fn find(board: &PcbBoard, setup: &TraceSetup) -> Result<Self, FeatureError> {
        scope::scope!("TraceFeatures::find");
        let references = setup.references(board)?;
        let elements = Elements::find(board);
        let names = setup.nets();
        let nets: Vec<&str> = names.iter().map(String::as_str).collect();
        // The two of a pair have the same kind of item at each place
        let items: Vec<&TracePathItem> = setup.items().map(|(_, item, _)| item).collect();
        let zone = |i: Option<usize>| match items.get(i?)? {
            TracePathItem::ViaJump(jump) => {
                Some(Zone { center: jump.center, radius_m: zone_radius(board, &elements, &references, &nets, jump) })
            }
            TracePathItem::Span(_) => None,
        };
        let span = |i: Option<usize>| match items.get(i?)? {
            TracePathItem::Span(span) => Some(span),
            TracePathItem::ViaJump(_) => None,
        };
        let mut way = Vec::new();
        let mut total_length_m = 0.0;
        for (i, item, partner) in setup.items() {
            let (before, after) = (i.checked_sub(1), Some(i + 1));
            let (feature, length_m) = match item {
                TracePathItem::Span(span) => {
                    let partner = match partner {
                        Some(TracePathItem::Span(partner)) => Some(partner.clone()),
                        _ => None,
                    };
                    let clear_of_vias = clear_of_vias(span, zone(before), zone(after));
                    let line = LineFeature { span: span.clone(), partner, start_m: total_length_m, clear_of_vias };
                    let length_m = line.length_m();
                    (WayFeature::Line(line), length_m)
                }
                TracePathItem::ViaJump(jump) => {
                    let partner = match partner {
                        Some(TracePathItem::ViaJump(partner)) => Some(partner),
                        _ => None,
                    };
                    let place = ViaPlace {
                        elements: &elements,
                        jump,
                        partner,
                        distance_m: total_length_m,
                        entry_width_m: span(before).and_then(|s| s.widths_m.last().copied()),
                        exit_width_m: span(after).and_then(|s| s.widths_m.first().copied()),
                    };
                    let via = ViaFeature::measure(board, &references, &nets, &place);
                    let length_m = via.length_m;
                    (WayFeature::Via(Box::new(via)), length_m)
                }
            };
            way.push(feature);
            total_length_m += length_m;
        }
        let stubs = if setup.config.branches {
            setup.paths.iter().enumerate().flat_map(|(i, path)| find_stubs(path, i)).collect()
        } else {
            Vec::new()
        };
        let mut found =
            Self { setup: setup.clone(), references, way, stubs, plane_gaps: Vec::new(), endless_gaps_m: Vec::new(), total_length_m };
        (found.plane_gaps, found.endless_gaps_m) = found.gaps(board, &elements);
        Ok(found)
    }

    /// The gaps in the planes under each line, and where they are too large to have an end.
    fn gaps(&self, board: &PcbBoard, elements: &Elements) -> (Vec<PlaneGap>, Vec<[f64; 2]>) {
        const STEP_M: f64 = 0.05e-3;
        let mut found = (Vec::new(), Vec::new());
        for line in self.lines() {
            let length_m = line.length_m();
            let steps = (length_m / STEP_M).ceil().max(1.0) as usize;
            let point = |i: usize| -> PathPoint {
                let along = i as f64 / steps as f64;
                let (at, across) = line.cut_at(along);
                (line.start_m + along * length_m, at, across, line.span.sample_at(along * line.span.length_m).2)
            };
            let points: Vec<PathPoint> = (0..=steps).map(point).collect();
            let (gaps, endless) = find_gaps(board, elements, &self.references, &self.setup.paths, line.span.layer, &points);
            found.0.extend(gaps);
            found.1.extend(endless);
        }
        found
    }

    /// The lines on the way, in its order.
    pub fn lines(&self) -> impl Iterator<Item = &LineFeature> {
        self.way.iter().filter_map(|feature| match feature {
            WayFeature::Line(line) => Some(line),
            WayFeature::Via(_) => None,
        })
    }

    pub fn vias(&self) -> impl Iterator<Item = &ViaFeature> {
        self.way.iter().filter_map(|feature| match feature {
            WayFeature::Via(via) => Some(&**via),
            WayFeature::Line(_) => None,
        })
    }
}
