//! [`TraceFeatures`]: what a signal meets on its way from port 1 to port 2, as measured on the board.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{PcbBoard, geometry::hypot2};

use crate::{
    element_id::ElementId,
    elements::Elements,
    error::FeatureError,
    ignored::Ignored,
    openings::PlaneName,
    path::{TracePathItem, TraceSpan},
    plane_gaps::{OpeningRole, OverOpening, PlaneGap, gaps_of},
    reference::ReferenceNets,
    route::Route,
    setup::TraceSetup,
    structures::{ElementUse, Structures},
    stubs::StubFeature,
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
    /// Everywhere that the closest plane above or below the trace is open, and what that is: one of the gaps, the antipad of a
    /// via, or why it is neither.
    pub openings: Vec<OverOpening>,
    /// What isn't solved, as it changes the impedance by less than [`TraceConfig::tolerance`](crate::TraceConfig::tolerance).
    /// Remove one to have it solved again. `None` if nothing got a score yet.
    #[serde(default)]
    pub ignored: Option<Vec<Ignored>>,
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
    /// The closest planes above and below it. Several on one side if the closest one isn't everywhere.
    #[serde(default)]
    pub planes: Vec<PlaneName>,
}

impl LineFeature {
    /// The mean length of a pair (metres).
    pub fn length_m(&self) -> f64 {
        let partner = self.partner.as_ref().unwrap_or(&self.span);
        0.5 * (self.span.length_m + partner.length_m)
    }

    /// Centre and direction of the cut at `along` the line, from 0 to 1.
    pub fn cut_at(&self, along: f64) -> ([f64; 2], [f64; 2]) {
        self.span.cut_at(self.partner.as_ref(), along)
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
    /// Finds the route of `setup`, and what it is made of.
    pub fn find(board: &PcbBoard, setup: &TraceSetup) -> Result<Self, FeatureError> {
        let elements = Elements::find(board);
        Ok(Self::of_route(board, &elements, &Route::of(board, &elements, setup)?))
    }

    /// Makes the structures of what a route meets. `elements` are those of its board.
    pub fn of_route(board: &PcbBoard, elements: &Elements, route: &Route) -> Self {
        scope::scope!("TraceFeatures::of_route");
        let Route { setup, references, .. } = route;
        let names = setup.nets();
        let nets: Vec<&str> = names.iter().map(String::as_str).collect();
        // The two of a pair have the same kind of item at each place
        let items: Vec<&TracePathItem> = setup.items().map(|(_, item, _)| item).collect();
        let zone = |i: Option<usize>| match items.get(i?)? {
            TracePathItem::ViaJump(jump) => {
                Some(Zone { center: jump.center, radius_m: zone_radius(board, elements, references, &nets, jump) })
            }
            TracePathItem::Span(_) => None,
        };
        let span = |i: Option<usize>| match items.get(i?)? {
            TracePathItem::Span(span) => Some(span),
            TracePathItem::ViaJump(_) => None,
        };
        let mut way = Vec::new();
        for (((i, item, partner), leg), planes) in setup.items().zip(&route.legs).zip(&route.planes) {
            let (before, after) = (i.checked_sub(1), Some(i + 1));
            way.push(match item {
                TracePathItem::Span(span) => {
                    let partner = match partner {
                        Some(TracePathItem::Span(partner)) => Some(partner.clone()),
                        _ => None,
                    };
                    let clear_of_vias = clear_of_vias(span, zone(before), zone(after));
                    let (span, planes) = (span.clone(), planes.clone());
                    WayFeature::Line(LineFeature { span, partner, start_m: leg.start_m, clear_of_vias, planes })
                }
                TracePathItem::ViaJump(jump) => {
                    let partner = match partner {
                        Some(TracePathItem::ViaJump(partner)) => Some(partner),
                        _ => None,
                    };
                    let place = ViaPlace {
                        elements,
                        jump,
                        partner,
                        distance_m: leg.start_m,
                        length_m: leg.length_m,
                        entry_width_m: span(before).and_then(|s| s.widths_m.last().copied()),
                        exit_width_m: span(after).and_then(|s| s.widths_m.first().copied()),
                    };
                    WayFeature::Via(Box::new(ViaFeature::measure(board, references, &nets, &place)))
                }
            });
        }
        let stubs = if setup.config.branches { route.stubs.clone() } else { Vec::new() };
        let (plane_gaps, openings) = gaps_of(board, elements, route, &way);
        Self {
            setup: setup.clone(),
            references: references.clone(),
            way,
            stubs,
            plane_gaps,
            openings,
            ignored: None,
            total_length_m: route.length_m,
        }
    }

    /// From where to where along the way there is a gap that has no end near the trace (metres).
    pub fn endless_gaps_m(&self) -> Vec<[f64; 2]> {
        self.openings.iter().filter(|one| one.role == OpeningRole::NoEnd).map(|one| one.range_m).collect()
    }

    /// How far a stub is from port 1 (metres).
    pub fn stub_at_m(&self, stub: &StubFeature) -> f64 {
        self.lines().nth(stub.line).map_or(0.0, |line| line.start_m + stub.along * line.length_m())
    }

    /// Which parts of this trace use the element `id` of the same board. For several elements, make the [`Structures`] once.
    pub fn uses_of(&self, elements: &Elements, id: ElementId) -> Vec<ElementUse> {
        Structures::of(self, elements).uses_of(id)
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
