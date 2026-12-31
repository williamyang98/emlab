//! [`TraceSetup`]: which stretch of which traces is tested. Its ports are in [`ports`](crate::ports). Every solver reads it, so that
//! their results can be compared.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{PcbBoard, geometry::hypot2};

use crate::{
    error::FeatureError,
    path::{
        BranchPiece, MIN_SPAN_M, TracePath, TracePathItem, TraceSpan, ViaJump, extract_path_between, extract_trace_path, part_of,
    },
    reference::ReferenceNets,
};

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
    /// How much of the impedance may change, relative to it, by ignoring what hardly matters. It is for all that is
    /// ignored at one place together. With 0, everything is solved.
    #[serde(default)]
    pub tolerance: f64,
}

/// A trace without everything that matters this little would be another one.
const LARGEST_TOLERANCE: f64 = 0.2;

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            ends: None,
            range_m: None,
            reference_nets: None,
            branches: true,
            target_z0_ohms: None,
            f_max_hz: 20.0e9,
            tolerance: 0.0,
        }
    }
}

/// A trace or a pair to test, from port 1 to port 2.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceSetup {
    /// The path of the trace, or of the two of a pair with their items side by side. Limited to
    /// [`TraceConfig::range_m`].
    pub paths: Vec<TracePath>,
    /// Impedance of the ports (ohms), of a pair the differential one.
    pub port_ohms: f64,
    pub config: TraceConfig,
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
        if !(0.0..=LARGEST_TOLERANCE).contains(&config.tolerance) {
            return Err(FeatureError::Tolerance { given: config.tolerance, largest: LARGEST_TOLERANCE });
        }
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

    /// What the branches between its ends are made of. None if they don't count.
    pub fn branch_pieces(&self) -> impl Iterator<Item = &BranchPiece> {
        let paths = self.paths.iter().filter(|_| self.config.branches);
        paths.flat_map(|path| path.branches_here()).flat_map(|branch| &branch.pieces)
    }

    pub fn spans(&self) -> impl Iterator<Item = &TraceSpan> {
        self.paths.iter().flat_map(|path| path.spans())
    }
}

/// Cuts `paths` down to the stretch from `from` to `to` along the first of them, in metres of trace. The
/// other of a pair is cut level with it.
pub(crate) fn limit_to(paths: &mut [TracePath], [from, to]: [f64; 2]) -> Result<(), FeatureError> {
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
                        let level = |s: f64| first.level_on(&span, s);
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
