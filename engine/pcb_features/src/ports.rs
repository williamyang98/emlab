//! The ports of a [`TraceSetup`]: where along the trace one fits, and why it doesn't elsewhere.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::{f64::consts::TAU, fmt};

use pcb_import::{CopperFeature, CopperShape, FeatureRole, PcbBoard, geometry::sample_layer_point};

use crate::{
    error::FeatureError,
    path::{TracePath, TracePathItem},
    reference::ReferenceNets,
    setup::{TraceSetup, limit_to},
};

/// How far apart the places are that are tried (metres).
const STEP_M: f64 = 0.05e-3;
/// How far round a port the ground goes on at least (metres). At the edge of a plane, the field spreads out past it, which
/// no cut across the trace shows. A port that hangs over the edge would only be half connected, so it is at least the
/// width of the trace.
const GROUND_AROUND_M: f64 = 0.3e-3;

/// One end of a [`TraceSetup`], where a source or a load goes from the trace to its reference plane.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TracePort {
    /// One for each trace.
    pub leads: Vec<PortLead>,
    /// Stackup row of the trace.
    pub layer: usize,
    /// Stackup row of the closest ground.
    pub reference_layer: usize,
    /// The way from the port into the trace, as a unit vector.
    pub direction: [f64; 2],
}

/// Where a [`TracePort`] is on one trace.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortLead {
    pub position_m: [f64; 2],
    pub width_m: f64,
}

/// Whether a port of a 3D simulation fits at a place on the trace. The cuts of a profile need no port, so a profile can
/// also start where none fits, such as on a pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortFit {
    /// On bare trace, with ground all around it right above or below.
    Fits { reference_layer: usize },
    /// On a pad, a teardrop or other copper that isn't a trace. The planes stay clear of the pad of a pin, for one, and
    /// a teardrop ties its pad to the port, also where the pad is past the end.
    OnPad,
    NoGround,
    /// The closest copper above and below it is ground in some places around it only.
    PartlyGround,
}

impl PortFit {
    pub fn fits(self) -> bool {
        matches!(self, Self::Fits { .. })
    }
}

impl fmt::Display for PortFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Fits { .. } => "bare trace, with ground right above or below",
            Self::OnPad => "on a pad or a teardrop",
            Self::NoGround => "no ground right above or below",
            Self::PartlyGround => "the ground above or below ends too close to it",
        })
    }
}

/// All places along a trace, and whether a port fits there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortPlaces {
    /// One after the other. They cover all of the trace.
    pub stretches: Vec<PortStretch>,
}

/// A stretch of a trace where a port fits everywhere or nowhere, for the same reason.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortStretch {
    /// Along the first trace, as in [`TraceConfig::range_m`](crate::TraceConfig::range_m).
    pub range_m: [f64; 2],
    /// Stackup row of the trace.
    pub layer: usize,
    pub fit: PortFit,
}

impl PortPlaces {
    /// Where a port fits.
    pub fn fitting(&self) -> impl Iterator<Item = &PortStretch> {
        self.stretches.iter().filter(|stretch| stretch.fit.fits())
    }

    /// What it is at `at_m` along the trace.
    pub fn at(&self, at_m: f64) -> Option<&PortStretch> {
        let holds = |stretch: &&PortStretch| (stretch.range_m[0]..=stretch.range_m[1]).contains(&at_m);
        // Where two meet, it is in both, and is as good as the better one
        self.fitting().find(holds).or_else(|| self.stretches.iter().find(holds))
    }

    /// The place where a port fits that is closest to `at_m`.
    pub fn closest(&self, at_m: f64) -> Option<f64> {
        let places = self.fitting().map(|stretch| at_m.clamp(stretch.range_m[0], stretch.range_m[1]));
        places.min_by(|a, b| (a - at_m).abs().total_cmp(&(b - at_m).abs()))
    }
}

/// A piece of copper, with the box around it (metres).
type BoxedCopper<'a> = (&'a CopperFeature, [[f64; 2]; 2]);

/// Looks for places on the paths of a setup.
struct PortFinder<'a> {
    setup: &'a TraceSetup,
    references: ReferenceNets,
    /// The copper close to the paths, by stackup row.
    layers: Vec<Vec<BoxedCopper<'a>>>,
    /// Lowest and highest of each stackup row (metres).
    z_spans: Vec<(f64, f64)>,
}

impl<'a> PortFinder<'a> {
    fn new(board: &'a PcbBoard, setup: &'a TraceSetup) -> Result<Self, FeatureError> {
        let references = setup.references(board)?;
        let z_spans = board.stackup.z_spans_from_bottom();
        let bounds = setup.paths.iter().filter_map(TracePath::bounds_m).reduce(|a, b| {
            ([0, 1].map(|k| a.0[k].min(b.0[k])), [0, 1].map(|k| a.1[k].max(b.1[k])))
        });
        let width_m = setup.spans().flat_map(|span| &span.widths_m).copied().fold(GROUND_AROUND_M, f64::max);
        let near = |row: usize| {
            let features = board.layer_by_row(row).map_or(&[][..], |layer| &layer.features);
            let boxed = features.iter().map(|feat| (feat, <[_; 2]>::from(feat.shape.aabb())));
            let is_near = |(_, [min, max]): &(&CopperFeature, [[f64; 2]; 2])| {
                bounds.is_some_and(|(low, high)| (0..2).all(|k| min[k] <= high[k] + width_m && max[k] >= low[k] - width_m))
            };
            boxed.filter(is_near).collect()
        };
        let layers = (0..z_spans.len()).map(near).collect();
        Ok(Self { setup, references, layers, z_spans })
    }

    /// Whether a port fits at distance `s` along the first trace. `None` past its end.
    fn fit_at(&self, s: f64) -> Option<(usize, PortFit)> {
        let (layer, leads) = self.setup.leads_at(s)?;
        Some((layer, self.fit_of(layer, &leads)))
    }

    fn fit_of(&self, layer: usize, leads: &[PortLead]) -> PortFit {
        let is_on_pad = leads.iter().zip(&self.setup.paths).any(|(lead, path)| {
            self.layers[layer].iter().any(|(feat, _)| {
                let is_stroke = matches!(feat.shape, CopperShape::Segment { .. } | CopperShape::Arc { .. });
                feat.net.as_deref() == Some(&path.net)
                    && match feat.role {
                        FeatureRole::Pad | FeatureRole::Unknown => true,
                        FeatureRole::Trace => !is_stroke,
                        FeatureRole::Pour => false,
                    }
                    && feat.shape.distance_to_point(lead.position_m) < 0.5 * lead.width_m
            })
        });
        if is_on_pad {
            return PortFit::OnPad;
        }
        self.ground_at(layer, leads).unwrap_or_else(|miss| miss)
    }

    fn copper_at(&self, row: usize, p: [f64; 2]) -> Option<(Option<&str>, FeatureRole)> {
        let is_in = |[min, max]: &[[f64; 2]; 2]| (0..2).all(|k| min[k] - 1e-9 <= p[k] && p[k] <= max[k] + 1e-9);
        sample_layer_point(self.layers[row].iter().filter(|(_, bounds)| is_in(bounds)).map(|(feat, _)| *feat), p)
    }

    /// The copper layer closest to the one at `layer` that has ground above or below all of `leads` and around them,
    /// without other copper between.
    fn ground_at(&self, layer: usize, leads: &[PortLead]) -> Result<PortFit, PortFit> {
        const DIRECTIONS: usize = 8;
        let around_m = leads.iter().map(|lead| lead.width_m).fold(GROUND_AROUND_M, f64::max);
        let points: Vec<[f64; 2]> = leads
            .iter()
            .flat_map(|lead| {
                let [x, y] = lead.position_m;
                let around = (0..DIRECTIONS).map(move |i| {
                    let (sin, cos) = (TAU * i as f64 / DIRECTIONS as f64).sin_cos();
                    [x + around_m * cos, y + around_m * sin]
                });
                std::iter::once([x, y]).chain(around)
            })
            .collect();
        let gap_m = |row: usize| (self.z_spans[row].0 - self.z_spans[layer].1).max(self.z_spans[layer].0 - self.z_spans[row].1);
        let mut miss = PortFit::NoGround;
        let mut first_copper = |rows: &mut dyn Iterator<Item = usize>| {
            for row in rows {
                let hits: Vec<_> = points.iter().map(|&p| self.copper_at(row, p)).collect();
                if hits.iter().any(Option::is_some) {
                    let is_ground = |hit: &Option<_>| hit.is_some_and(|(net, role)| self.references.holds_copper(net, role));
                    if hits.iter().all(is_ground) {
                        return Some(row);
                    }
                    if hits.iter().any(is_ground) {
                        miss = PortFit::PartlyGround;
                    }
                    return None;
                }
            }
            None
        };
        let above = first_copper(&mut (0..layer).rev());
        let below = first_copper(&mut (layer + 1..self.z_spans.len()));
        let closest = above.into_iter().chain(below).min_by(|&a, &b| gap_m(a).total_cmp(&gap_m(b)));
        closest.map(|reference_layer| PortFit::Fits { reference_layer }).ok_or(miss)
    }
}

impl TraceSetup {
    /// Whether a port fits at each end.
    pub fn fits_at_ends(&self, board: &PcbBoard) -> Result<[PortFit; 2], FeatureError> {
        let finder = PortFinder::new(board, self)?;
        let total_m = self.paths.first().map_or(0.0, |path| path.total_planar_length_m);
        Ok([0.0, total_m].map(|s| finder.fit_at(s).map_or(PortFit::NoGround, |(_, fit)| fit)))
    }

    /// All places along the whole trace, also past the ends of this setup.
    pub fn port_places(&self, board: &PcbBoard) -> Result<PortPlaces, FeatureError> {
        scope::scope!("TraceSetup::port_places");
        let whole = self.whole(board)?;
        let finder = PortFinder::new(board, &whole)?;
        let total_m = whole.paths[0].total_planar_length_m;
        let steps = (total_m / STEP_M).floor() as usize;
        let mut stretches: Vec<PortStretch> = Vec::new();
        for s in (0..=steps).map(|i| i as f64 * STEP_M).chain([total_m]) {
            let Some((layer, fit)) = finder.fit_at(s) else { continue };
            match stretches.last_mut() {
                Some(last) if (last.layer, last.fit) == (layer, fit) => last.range_m[1] = s,
                Some(last) => {
                    // What is between two places doesn't count as one that fits
                    if fit.fits() && !last.fit.fits() {
                        last.range_m[1] = s;
                    }
                    let from = last.range_m[1];
                    stretches.push(PortStretch { range_m: [from, s], layer, fit });
                }
                None => stretches.push(PortStretch { range_m: [s; 2], layer, fit }),
            }
        }
        Ok(PortPlaces { stretches })
    }

    /// The same traces with port 1 or 2, by its `index` from 0, at `to_m` along the whole first trace. The other one stays.
    /// Fails where none fits, and says why and what is closest.
    pub fn move_port(&self, board: &PcbBoard, index: usize, to_m: f64) -> Result<Self, FeatureError> {
        let whole = self.whole(board)?;
        let total_m = whole.paths[0].total_planar_length_m;
        let mut range_m = self.config.range_m.unwrap_or([0.0, total_m]);
        range_m[index] = to_m;
        let at = format!("port {} doesn't fit at {:.2} mm", index + 1, to_m * 1e3);
        let fit = PortFinder::new(board, &whole)?.fit_at(to_m).filter(|_| to_m >= 0.0);
        let why = match fit {
            None => format!("the trace is {:.2} mm long", total_m * 1e3),
            Some((_, fit)) if !fit.fits() => fit.to_string(),
            Some(_) if range_m[0] >= range_m[1] => {
                format!("port {} is at {:.2} mm", 2 - index, range_m[1 - index] * 1e3)
            }
            Some(_) => {
                let mut moved = whole;
                limit_to(&mut moved.paths, range_m)?;
                moved.config.range_m = Some(range_m);
                return Ok(moved);
            }
        };
        let closest = self.port_places(board)?.closest(to_m).filter(|closest| *closest != to_m);
        let hint = closest.map(|m| format!(". The closest place where one fits is {:.2} mm", m * 1e3)).unwrap_or_default();
        Err(FeatureError::NoPort(format!("{at}: {why}{hint}")))
    }

    /// The same traces between the first and the last place where a port fits.
    pub fn between_ports(mut self, board: &PcbBoard) -> Result<Self, FeatureError> {
        let finder = PortFinder::new(board, &self)?;
        let total_m = self.paths[0].total_planar_length_m;
        let steps = (total_m / STEP_M).floor() as usize;
        let fits = |s: &f64| finder.fit_at(*s).is_some_and(|(_, fit)| fit.fits());
        let from = (0..=steps).map(|i| i as f64 * STEP_M).find(fits);
        let to = (0..=steps).map(|i| total_m - i as f64 * STEP_M).find(fits);
        let (Some(from), Some(to)) = (from, to) else {
            return Err(FeatureError::NoPort(format!(
                "there is no place for a port on '{}': no bare trace has ground right above or below it",
                self.paths[0].net
            )));
        };
        limit_to(&mut self.paths, [from, to])?;
        let start = self.config.range_m.map_or(0.0, |range| range[0]);
        self.config.range_m = Some([start + from, start + to]);
        Ok(self)
    }

    /// The layer and the places level with distance `s` along the first trace (metres).
    fn leads_at(&self, s: f64) -> Option<(usize, Vec<PortLead>)> {
        let mut start = 0.0;
        for (_, item, partner) in self.items() {
            let TracePathItem::Span(span) = item else { continue };
            // The lengths of the pieces add up to that of the trace but for rounding
            if s <= start + span.length_m + 1e-12 {
                let (position_m, _, width_m) = span.sample_at(s - start);
                let mut leads = vec![PortLead { position_m, width_m }];
                if let Some(TracePathItem::Span(partner)) = partner {
                    leads.push(PortLead { position_m: span.pair_at(partner, s - start).on_partner, width_m });
                }
                return Some((span.layer, leads));
            }
            start += span.length_m;
        }
        None
    }

    /// Port 1 and port 2. Fails if there is no ground above or below an end, see [`Self::between_ports`].
    pub fn ports(&self, board: &PcbBoard) -> Result<[TracePort; 2], FeatureError> {
        let finder = PortFinder::new(board, self)?;
        Ok([self.port(&finder, false)?, self.port(&finder, true)?])
    }

    fn port(&self, finder: &PortFinder<'_>, at_end: bool) -> Result<TracePort, FeatureError> {
        let mut leads = Vec::new();
        let mut place = None;
        for path in &self.paths {
            let span = if at_end { path.spans().last() } else { path.spans().next() };
            let span = span.ok_or_else(|| FeatureError::NoPort(format!("'{}' has no traces", path.net)))?;
            let (position_m, along, width_m) = span.sample_at(if at_end { span.length_m } else { 0.0 });
            leads.push(PortLead { position_m, width_m });
            let direction = if at_end { [-along[0], -along[1]] } else { along };
            place.get_or_insert((span.layer, direction));
        }
        let (layer, direction) = place.ok_or_else(|| FeatureError::NoPort("no trace to test".into()))?;
        let Ok(PortFit::Fits { reference_layer }) = finder.ground_at(layer, &leads) else {
            let [x, y] = leads[0].position_m.map(|v| v * 1e3);
            return Err(FeatureError::NoPort(format!(
                "no ground right above or below all of port {} at ({x:.2}, {y:.2}) mm",
                if at_end { 2 } else { 1 }
            )));
        };
        Ok(TracePort { leads, layer, reference_layer, direction })
    }
}
