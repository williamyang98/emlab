//! [`TraceSetup`]: which stretch of which traces is tested, and where its ports are. Every solver reads it, so that
//! their results can be compared.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use pcb_import::{
    FeatureRole, PcbBoard,
    geometry::{hypot2, sample_layer_point},
};

use crate::{
    error::FeatureError,
    path::{
        BranchPiece, TracePath, TracePathItem, TraceSpan, ViaJump, extract_path_between, extract_trace_path, part_of,
    },
    reference::ReferenceNets,
};

/// Shorter stretches of a trace than this don't count (metres).
const MIN_SPAN_M: f64 = 1.0e-6;

/// Which trace is tested, over which ground, and what is asked of it. Nothing here is about one solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceConfig {
    /// Where the trace starts and ends: pins such as `U4.29`, or parts such as `U4`. For a pair, the
    /// second trace is between the same parts. `None` picks them, see [`extract_trace_path`].
    pub ends: Option<[String; 2]>,
    /// Only this stretch, from where to where along the traces of the path (metres). Vias add nothing to
    /// this distance. For a pair, it is measured along the first trace. `None` takes it all.
    pub range_m: Option<[f64; 2]>,
    /// The nets that count as ground, for the cross-sections and as return vias. `None` takes those of
    /// [`reference_nets`](crate::reference_nets). Other nets with a plane float, see [`ReferenceNets`].
    pub reference_nets: Option<Vec<String>>,
    /// Counts branches as open stubs, and the pads on the way as capacitance. Without it, the results are those
    /// of the traces alone.
    pub branches: bool,
    /// Impedance of the ports, which the S-parameters and the TDR are against (ohms). `None` takes 50 ohms, and 100 for
    /// a pair.
    pub target_z0_ohms: Option<f64>,
    /// The highest frequency of the S-parameters and of the TDR pulse (Hz).
    pub f_max_hz: f64,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self { ends: None, range_m: None, reference_nets: None, branches: true, target_z0_ohms: None, f_max_hz: 20.0e9 }
    }
}

/// A trace or a pair to test, from port 1 to port 2.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSetup {
    /// The path of the trace, or of the two of a pair with their items side by side. Limited to
    /// [`TraceConfig::range_m`].
    pub paths: Vec<TracePath>,
    /// Impedance of the ports (ohms), of a pair the differential one.
    pub port_ohms: f64,
    pub config: TraceConfig,
}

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

impl TraceSetup {
    pub fn single_ended(board: &PcbBoard, net: &str, config: &TraceConfig) -> Result<Self, FeatureError> {
        board.validate()?;
        Self::new(vec![path_of(board, net, config)?], 50.0, config)
    }

    /// The pair `(net_p, net_n)`. Fails unless the two run side by side.
    pub fn differential(
        board: &PcbBoard,
        net_p: &str,
        net_n: &str,
        config: &TraceConfig,
    ) -> Result<Self, FeatureError> {
        board.validate()?;
        if net_p == net_n {
            return Err(FeatureError::PathNotFound("a pair needs two different nets".into()));
        }
        let path_p = path_of(board, net_p, config)?;
        let path_n = run_beside(&path_p, path_of_partner(board, net_n, &path_p)?);
        let describe = |path: &TracePath| {
            let vias = path.items.iter().filter(|i| matches!(i, TracePathItem::ViaJump(_))).count();
            format!("'{}' has {vias} vias in {:.1} mm", path.net, path.total_planar_length_m * 1e3)
        };
        let unalike = |what: &str| {
            let (p, n) = (describe(&path_p), describe(&path_n));
            Err(FeatureError::PathNotFound(format!(
                "the traces of the pair don't run side by side: {what} ({p}, {n})"
            )))
        };
        if path_p.items.len() != path_n.items.len() {
            return unalike("they change layers in different places");
        }
        let is_beside = |items: (&TracePathItem, &TracePathItem)| match items {
            (TracePathItem::Span(p), TracePathItem::Span(n)) => p.layer == n.layer,
            (TracePathItem::ViaJump(_), TracePathItem::ViaJump(_)) => true,
            _ => false,
        };
        if !path_p.items.iter().zip(&path_n.items).all(is_beside) {
            return unalike("they are on different layers");
        }
        Self::new(vec![path_p, path_n], 100.0, config)
    }

    fn new(
        mut paths: Vec<TracePath>,
        default_ohms: f64,
        config: &TraceConfig,
    ) -> Result<Self, FeatureError> {
        if let Some(range) = config.range_m {
            limit_to(&mut paths, range)?;
        }
        Ok(Self { paths, port_ohms: config.target_z0_ohms.unwrap_or(default_ohms), config: config.clone() })
    }

    /// The same traces without a limit to a stretch of them.
    pub fn whole(&self, board: &PcbBoard) -> Result<Self, FeatureError> {
        let config = TraceConfig { range_m: None, ..self.config.clone() };
        match self.nets().as_slice() {
            [net_p, net_n] => Self::differential(board, net_p, net_n, &config),
            nets => Self::single_ended(board, nets.first().map_or("", String::as_str), &config),
        }
    }

    /// The nets that count as ground for it.
    pub fn references(&self, board: &PcbBoard) -> Result<ReferenceNets, FeatureError> {
        Ok(ReferenceNets::checked(board, self.config.reference_nets.as_deref())?)
    }

    pub fn nets(&self) -> Vec<String> {
        self.paths.iter().map(|path| path.net.clone()).collect()
    }

    pub fn is_differential(&self) -> bool {
        self.paths.len() > 1
    }

    /// The items of the path from port 1 to port 2, each with that of the other trace of a pair.
    pub fn items(&self) -> impl Iterator<Item = (usize, &TracePathItem, Option<&TracePathItem>)> {
        let first = self.paths.first().map_or(&[][..], |path| &path.items);
        first.iter().enumerate().map(|(i, item)| (i, item, self.paths.get(1).and_then(|path| path.items.get(i))))
    }

    pub fn via_jumps(&self) -> impl Iterator<Item = &ViaJump> {
        self.paths.iter().flat_map(|path| &path.items).filter_map(|item| match item {
            TracePathItem::ViaJump(jump) => Some(jump),
            TracePathItem::Span(_) => None,
        })
    }

    /// What the branches are made of. None if they don't count.
    pub fn branch_pieces(&self) -> impl Iterator<Item = &BranchPiece> {
        let paths = self.paths.iter().filter(|_| self.config.branches);
        paths.flat_map(|path| &path.branches).flat_map(|branch| &branch.pieces)
    }

    pub fn spans(&self) -> impl Iterator<Item = &TraceSpan> {
        self.paths.iter().flat_map(|path| path.spans())
    }

    /// The same traces between the first and the last place where a port fits: on bare trace, with ground
    /// above or below it and all round. A port can't be on a through-hole pin, for one, as the planes stay
    /// clear of it.
    pub fn between_ports(mut self, board: &PcbBoard) -> Result<Self, FeatureError> {
        const STEP_M: f64 = 0.05e-3;
        /// How far round a port the ground goes on (metres). At the edge of a plane, the field spreads out
        /// past it, which no cut across the trace shows.
        const GROUND_AROUND_M: f64 = 0.3e-3;
        let references = self.references(board)?;
        let total_m = self.paths[0].total_planar_length_m;
        let steps = (total_m / STEP_M).floor() as usize;
        let fits = |s: f64| {
            let (layer, leads) = self.leads_at(s)?;
            let is_bare = leads.iter().zip(&self.paths).all(|(lead, path)| {
                let features = board.layer_by_row(layer).map_or(&[][..], |layer| &layer.features);
                !features.iter().any(|feat| {
                    feat.net.as_deref() == Some(&path.net)
                        && matches!(feat.role, FeatureRole::Pad | FeatureRole::Unknown)
                        && feat.shape.distance_to_point(lead.position_m) < 0.5 * lead.width_m
                })
            });
            Some(is_bare && closest_ground(board, &references, layer, &leads, GROUND_AROUND_M).is_some())
        };
        let first = |at: &dyn Fn(usize) -> f64| (0..=steps).map(at).find(|&s| fits(s) == Some(true));
        let from = first(&|i| i as f64 * STEP_M);
        let to = first(&|i| total_m - i as f64 * STEP_M);
        let (Some(from), Some(to)) = (from, to) else {
            return Err(FeatureError::PathNotFound(format!(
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
            if s <= start + span.length_m {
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
        let references = self.references(board)?;
        Ok([self.port(board, &references, false)?, self.port(board, &references, true)?])
    }

    fn port(&self, board: &PcbBoard, references: &ReferenceNets, at_end: bool) -> Result<TracePort, FeatureError> {
        let mut leads = Vec::new();
        let mut place = None;
        for path in &self.paths {
            let span = if at_end { path.spans().last() } else { path.spans().next() };
            let span = span.ok_or_else(|| FeatureError::PathNotFound(format!("'{}' has no traces", path.net)))?;
            let (position_m, along, width_m) = span.sample_at(if at_end { span.length_m } else { 0.0 });
            leads.push(PortLead { position_m, width_m });
            let direction = if at_end { [-along[0], -along[1]] } else { along };
            place.get_or_insert((span.layer, direction));
        }
        let (layer, direction) = place.ok_or_else(|| FeatureError::PathNotFound("no trace to test".into()))?;
        // A port that hangs over the edge of its plane would only be half connected
        let width_m = leads.iter().map(|lead| lead.width_m).fold(0.0, f64::max);
        let reference_layer = closest_ground(board, references, layer, &leads, width_m).ok_or_else(|| {
            let [x, y] = leads[0].position_m.map(|v| v * 1e3);
            FeatureError::PathNotFound(format!(
                "no ground right above or below all of port {} at ({x:.2}, {y:.2}) mm",
                if at_end { 2 } else { 1 }
            ))
        })?;
        Ok(TracePort { leads, layer, reference_layer, direction })
    }
}

/// The copper layer closest to the one at `layer` that has ground above or below all of `leads` and up to
/// `around_m` from them, without other copper between.
fn closest_ground(
    board: &PcbBoard,
    references: &ReferenceNets,
    layer: usize,
    leads: &[PortLead],
    around_m: f64,
) -> Option<usize> {
    const DIRECTIONS: usize = 8;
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
    let spans = board.stackup.z_spans_from_bottom();
    let gap_m = |row: usize| (spans[row].0 - spans[layer].1).max(spans[layer].0 - spans[row].1);
    let first_copper = |rows: &mut dyn Iterator<Item = usize>| {
        for row in rows {
            let Some(copper) = board.layer_by_row(row) else { continue };
            let hits: Vec<_> =
                points.iter().map(|&p| sample_layer_point(&copper.features, p)).collect();
            if hits.iter().any(Option::is_some) {
                let is_ground = |hit: &Option<_>| hit.is_some_and(|(net, role)| references.holds_copper(net, role));
                return hits.iter().all(is_ground).then_some(row);
            }
        }
        None
    };
    let above = first_copper(&mut (0..layer).rev());
    let below = first_copper(&mut (layer + 1..spans.len()));
    above.into_iter().chain(below).min_by(|&a, &b| gap_m(a).total_cmp(&gap_m(b)))
}

/// Cuts `paths` down to the stretch from `from` to `to` along the first of them, in metres of trace. The
/// other of a pair is cut level with it.
fn limit_to(paths: &mut [TracePath], [from, to]: [f64; 2]) -> Result<(), FeatureError> {
    let total_m = paths.first().map_or(0.0, |path| path.total_planar_length_m);
    if !(from >= 0.0 && to - from > MIN_SPAN_M && to <= total_m + MIN_SPAN_M) {
        return Err(FeatureError::PathNotFound(format!(
            "the stretch from {:.2} to {:.2} mm isn't on the trace, which is {:.2} mm long",
            from * 1e3,
            to * 1e3,
            total_m * 1e3
        )));
    }
    // Of each item: whether it stays, and for a trace from where to where
    let mut start = 0.0;
    let mut kept: Vec<Option<[f64; 2]>> = Vec::new();
    let first = paths[0].items.clone();
    for item in &first {
        kept.push(match item {
            TracePathItem::Span(span) => {
                let part = [(from - start).max(0.0), (to - start).min(span.length_m)];
                start += span.length_m;
                (part[1] - part[0] > MIN_SPAN_M).then_some(part)
            }
            TracePathItem::ViaJump(_) => (start - from > MIN_SPAN_M && to - start > MIN_SPAN_M).then_some([0.0; 2]),
        });
    }
    for path in paths {
        let items = std::mem::take(&mut path.items).into_iter().zip(&first).zip(&kept);
        path.items = items
            .filter_map(|((item, first), part)| {
                let [a, b] = (*part)?;
                Some(match (item, first) {
                    (TracePathItem::Span(span), TracePathItem::Span(first)) => {
                        let level = |s: f64| {
                            if s <= MIN_SPAN_M {
                                0.0
                            } else if s >= first.length_m - MIN_SPAN_M {
                                span.length_m
                            } else if span == *first {
                                s
                            } else {
                                span.distance_along(first.pair_at(&span, s).on_partner)
                            }
                        };
                        TracePathItem::Span(span.part(level(a), level(b)))
                    }
                    (item, _) => item,
                })
            })
            .collect();
        path.total_planar_length_m = path.spans().map(|span| span.length_m).sum();
    }
    Ok(())
}

fn path_of(board: &PcbBoard, net: &str, config: &TraceConfig) -> Result<TracePath, FeatureError> {
    match &config.ends {
        Some([start, end]) => extract_path_between(board, net, start, end),
        None => extract_trace_path(board, net, None, None),
    }
}

/// The path of the second trace of a pair: between the same parts as the first, if it has pins there.
fn path_of_partner(board: &PcbBoard, net: &str, first: &TracePath) -> Result<TracePath, FeatureError> {
    if let [Some(start), Some(end)] = &first.coverage.ends
        && let Ok(path) = extract_path_between(board, net, part_of(start), part_of(end))
    {
        return Ok(path);
    }
    extract_trace_path(board, net, None, None)
}

/// `path` from the end that is nearer to the start of `reference`. The ends of a path are picked for each
/// net by itself, so the traces of a pair can come out in opposite directions.
fn run_beside(reference: &TracePath, path: TracePath) -> TracePath {
    let (Some([from, to]), Some([start, end])) = (reference.ends(), path.ends()) else {
        return path;
    };
    // Another layer counts as far away
    let apart = |a: ([f64; 2], usize), b: ([f64; 2], usize)| {
        hypot2(a.0[0] - b.0[0], a.0[1] - b.0[1]) + if a.1 == b.1 { 0.0 } else { 1.0 }
    };
    if apart(from, end) + apart(to, start) < apart(from, start) + apart(to, end) {
        path.reversed()
    } else {
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ends of each net are picked by position, so a net can come out the other way round.
    #[test]
    fn a_reversed_path_runs_beside_its_partner() {
        let board = PcbBoard::demo_4layer_differential();
        let p = extract_trace_path(&board, "USB_DP", None, None).unwrap();
        let n = extract_trace_path(&board, "USB_DN", None, None).unwrap();
        assert_eq!(run_beside(&p, n.clone()), n);
        assert_eq!(run_beside(&p, n.clone().reversed()), n);
    }
}
