//! [`measure_cut`]: what a straight cut across a trace goes through, from the exact shapes on each layer.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{
    FeatureRole, PcbBoard,
    geometry::{CutInterval, hypot2, intersect_layer_cut, intersect_trace_cut},
};
use pcb_stackup::PcbStackup;

use crate::{error::FeatureError, reference::ReferenceNets};

/// How far beyond the traces a cut goes if the next copper layer is ground: in heights of the trace over that ground,
/// and at least so far (metres). That is within 0.2 % of a wide cut for heights of 0.1 to 0.48 mm. The fields of the
/// two traces of a pair cancel a little way off, those of a single trace go on: with 5 heights, it reads 1 to 3 % high.
const PAIR_REACH: (f64, f64) = (5.0, 1.0e-3);
const SINGLE_REACH: (f64, f64) = (10.0, 3.0e-3);

/// The net of a trace, or the two of a pair.
#[derive(Clone, Copy, Debug)]
pub enum SignalNets<'a> {
    Single(&'a str),
    Differential { pos: &'a str, neg: &'a str },
}

impl<'a> SignalNets<'a> {
    /// `names` has one or two.
    pub fn of(names: &'a [String]) -> Self {
        match names {
            [pos, neg] => Self::Differential { pos, neg },
            names => Self::Single(names.first().map_or("", String::as_str)),
        }
    }

    pub fn names(self) -> impl Iterator<Item = &'a str> {
        let (first, second) = match self {
            Self::Single(net) => (net, None),
            Self::Differential { pos, neg } => (pos, Some(neg)),
        };
        std::iter::once(first).chain(second)
    }
}

/// Quantised cross-section signature for caching identical slices along uniform trace segments.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SliceSignature {
    layer: usize,
    half_width_um: i64,
    /// `(stackup_row, role_tag, u0_um, u1_um)` per copper interval across all layers.
    intervals: Vec<(usize, u8, i64, i64)>,
}

/// A piece of copper in a cut across a trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutCopper {
    /// Stackup row.
    pub layer: usize,
    pub net: Option<String>,
    pub role: FeatureRole,
    pub part: CopperPart,
    /// Where it starts and ends along the cut, from its middle (metres).
    pub across_m: [f64; 2],
}

/// What a [`CutCopper`] is to the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CopperPart {
    /// The trace, or the positive one of a pair.
    Signal,
    /// The negative one of a pair.
    Partner,
    /// Carries the return current, at 0 V.
    Ground,
    /// A plane that doesn't count as ground, without a net charge.
    Floating,
    /// At 0 V like ground: traces of other nets, and other legs of the same one.
    Other,
}

/// The rows of the closest of `copper` that is ground straight above and below the middle of each trace.
fn closest_ground(copper: &[CutCopper], signal_layer: usize) -> [Option<usize>; 2] {
    let is_signal = |c: &&CutCopper| matches!(c.part, CopperPart::Signal | CopperPart::Partner);
    let middles: Vec<f64> = copper.iter().filter(is_signal).map(|c| 0.5 * (c.across_m[0] + c.across_m[1])).collect();
    let is_ground = |row: usize| {
        middles.iter().all(|middle| {
            let mut on_row = copper.iter().filter(|c| c.layer == row && c.part == CopperPart::Ground);
            on_row.any(|c| (c.across_m[0]..=c.across_m[1]).contains(middle))
        })
    };
    let last = copper.iter().map(|c| c.layer).max().unwrap_or(signal_layer);
    [(0..signal_layer).rev().find(|&row| is_ground(row)), (signal_layer + 1..=last).find(|&row| is_ground(row))]
}

/// How far two pieces are apart (metres). `spans` are the heights of the stackup rows.
fn gap_between(a: &CutCopper, b: &CutCopper, spans: &[(f64, f64)]) -> f64 {
    let beside = (a.across_m[0] - b.across_m[1]).max(b.across_m[0] - a.across_m[1]).max(0.0);
    let [a, b] = [spans[a.layer], spans[b.layer]];
    hypot2(beside, (a.0 - b.1).max(b.0 - a.1).max(0.0))
}

/// The net of the copper closest to a single trace, if that is another signal, and no ground is straight above or
/// below. `spans` are the heights of the stackup rows.
fn borrowed_ground(copper: &[CutCopper], signal_layer: usize, spans: &[(f64, f64)]) -> Option<String> {
    let is_pair = copper.iter().any(|c| c.part == CopperPart::Partner);
    if is_pair || closest_ground(copper, signal_layer) != [None; 2] {
        return None;
    }
    let line = copper.iter().find(|c| c.part == CopperPart::Signal)?;
    let away_m = |c: &CutCopper| gap_between(c, line, spans);
    let held = copper.iter().filter(|c| match c.part {
        CopperPart::Ground => true,
        CopperPart::Other => c.net != line.net,
        _ => false,
    });
    let closest = held.min_by(|a, b| away_m(a).total_cmp(&away_m(b)))?;
    closest.net.clone().filter(|_| closest.part == CopperPart::Other)
}

/// Whether one of `copper` is the line that is solved, and not another leg of the net or of its partner.
///
/// The net may come back beside itself, as in a serpentine. Only the leg at the cut's centre is that line: the wave is
/// elsewhere on the others, so they are held at 0 V like the traces of other nets.
fn is_line(copper: &[CutInterval], index: usize, net: &str) -> bool {
    let beside = |iv: &CutInterval| iv.u0.max(-iv.u1).max(0.0);
    let legs = copper.iter().enumerate().filter(|(_, iv)| iv.net.as_deref() == Some(net));
    legs.min_by(|a, b| beside(a.1).total_cmp(&beside(b.1))).is_some_and(|(i, _)| i == index)
}

/// The nets of the floating ones of `copper`, each once.
fn floating_nets(copper: &[CutCopper]) -> Vec<String> {
    let mut nets: Vec<String> = Vec::new();
    for net in copper.iter().filter(|c| c.part == CopperPart::Floating).filter_map(|c| c.net.as_ref()) {
        if !nets.contains(net) {
            nets.push(net.clone());
        }
    }
    nets
}

/// `floating` are the [`floating_nets`] of `copper`.
fn signature_of(layer: usize, half_width_m: f64, copper: &[CutCopper], floating: &[String]) -> SliceSignature {
    let is_line = |c: &&CutCopper| matches!(c.part, CopperPart::Signal | CopperPart::Partner);
    let lines = copper.iter().filter(is_line).map(|c| c.across_m);
    let reach_m = lines.fold(0.0_f64, |reach_m, [from, to]| reach_m.max(-from).max(to));
    let intervals = copper.iter().map(|c| {
        let tag = match c.part {
            CopperPart::Signal => 1,
            CopperPart::Partner => 2,
            CopperPart::Floating => 3 + floating.iter().position(|net| Some(net) == c.net.as_ref()).unwrap_or(0) as u8,
            CopperPart::Ground | CopperPart::Other => 0,
        };
        let [from, to] = c.across_m.map(|at| edge_key(at, reach_m));
        (c.layer, tag, from, to)
    });
    SliceSignature { layer, half_width_um: (half_width_m * 1e6).round() as i64, intervals: intervals.collect() }
}

/// How far a cut has to reach to each side of its centre (metres), from all the copper within
/// `widest_m`. The field stays near the traces if the next copper layer above or below is
/// ground all the way across them.
fn needed_half_width_m(
    board: &PcbBoard,
    references: &ReferenceNets,
    copper: &[(usize, Vec<CutInterval>)],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    widest_m: f64,
) -> f64 {
    let Some((_, on_layer)) = copper.iter().find(|(row, _)| *row == signal_layer) else {
        return widest_m;
    };
    let lines = on_layer.iter().enumerate().filter(|(i, _)| signal_nets.names().any(|net| is_line(on_layer, *i, net)));
    let [low, high] = lines.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], (_, iv)| {
        [low.min(iv.u0), high.max(iv.u1)]
    });
    let is_ground_across = |row: usize| {
        let on_row = copper.iter().filter(|(r, _)| *r == row).flat_map(|(_, intervals)| intervals);
        let mut ground: Vec<[f64; 2]> =
            on_row.filter(|iv| references.holds_copper(iv.net.as_deref(), iv.role)).map(|iv| [iv.u0, iv.u1]).collect();
        ground.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut up_to = low;
        for [from, to] in ground {
            if from <= up_to + 1.0e-6 {
                up_to = up_to.max(to);
            }
        }
        up_to >= high - 1.0e-6
    };
    let rows = || copper.iter().map(|(row, _)| *row);
    let next = [rows().filter(|&row| row < signal_layer).max(), rows().filter(|&row| row > signal_layer).min()];
    let spans = board.stackup.z_spans_from_bottom();
    let apart = |row: usize| {
        let [a, b] = [spans[row], spans[signal_layer]];
        (a.0 - b.1).max(b.0 - a.1)
    };
    let heights = next.into_iter().flatten().filter(|&row| is_ground_across(row)).map(apart);
    let Some(height_m) = heights.min_by(f64::total_cmp) else {
        return widest_m;
    };
    let (in_heights, least_m) = match signal_nets {
        SignalNets::Single(_) => SINGLE_REACH,
        SignalNets::Differential { .. } => PAIR_REACH,
    };
    let needed_m = high.max(-low) + (in_heights * height_m).max(least_m);
    // In steps, so that rounding makes no difference between cuts that look the same
    const STEP_M: f64 = 0.1e-3;
    ((needed_m / STEP_M - 1.0e-3).ceil() * STEP_M).min(widest_m)
}

/// Where a piece of copper starts or ends, as far as it matters to the impedance: far from the traces, which are
/// within `reach_m` of the centre, in steps of 50 µm.
fn edge_key(at_m: f64, reach_m: f64) -> i64 {
    const NEAR_M: f64 = 0.5e-3;
    let step = if at_m.abs() < reach_m + NEAR_M { 1.0 } else { 50.0 };
    ((at_m * 1e6 / step).round() * step) as i64
}

/// Where a cut is, and across which trace.
#[derive(Clone, Copy, Debug)]
pub struct CutLine<'a> {
    /// The middle of the trace, or between the two of a pair (metres).
    pub center: [f64; 2],
    /// Along the cut, for a pair from the negative to the positive trace.
    pub direction: [f64; 2],
    /// Stackup row of the trace.
    pub layer: usize,
    pub nets: SignalNets<'a>,
}

/// What a cut goes through, from [`measure_cut`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutLayout {
    /// Stackup row of the trace.
    pub layer: usize,
    pub trace_width_m: f64,
    /// Between the two traces of a pair (metres).
    pub pair_gap_m: Option<f64>,
    /// How far the cut reaches to each side (metres).
    pub half_width_m: f64,
    /// All the copper in it, layer by layer.
    pub copper: Vec<CutCopper>,
    /// Stackup row of the closest ground straight above the traces.
    pub ground_above: Option<usize>,
    pub ground_below: Option<usize>,
    /// The net that stands in for ground here, though it is none: the closest copper is that of another signal.
    pub borrowed_ground: Option<String>,
    /// Nets in it that count as ground.
    pub references_seen: Vec<String>,
    /// Nets with a plane in it that don't.
    pub floating: Vec<String>,
    /// Cuts with the same one have the same impedance.
    pub signature: SliceSignature,
}

/// Where a [`CutCopper`] is, seen from the trace.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutPlace {
    /// From the closest trace (metres).
    pub away_m: f64,
    /// Stackup row of the ground straight above or below the traces that it is beyond.
    pub behind: Option<usize>,
}

impl CutLayout {
    /// Where one of [`Self::copper`] is. `stackup` is that of its board.
    pub fn place_of(&self, copper: &CutCopper, stackup: &PcbStackup) -> CutPlace {
        let spans = stackup.z_spans_from_bottom();
        let is_line = |c: &&CutCopper| matches!(c.part, CopperPart::Signal | CopperPart::Partner);
        let away_m = self.copper.iter().filter(is_line).map(|line| gap_between(copper, line, &spans)).fold(f64::INFINITY, f64::min);
        let above = self.ground_above.filter(|&row| copper.layer < row);
        CutPlace { away_m, behind: above.or(self.ground_below.filter(|&row| copper.layer > row)) }
    }

    /// The same cut without the pieces of [`Self::copper`] at these places in it. `stackup` is that of its board.
    ///
    /// It stays as wide as it is. The traces themselves can't be left out.
    pub fn without(&self, pieces: &[usize], stackup: &PcbStackup) -> Self {
        let is_line = |c: &CutCopper| matches!(c.part, CopperPart::Signal | CopperPart::Partner);
        let kept = self.copper.iter().enumerate().filter(|(i, c)| is_line(c) || !pieces.contains(i));
        let copper: Vec<CutCopper> = kept.map(|(_, c)| c.clone()).collect();
        let floating = floating_nets(&copper);
        let [ground_above, ground_below] = closest_ground(&copper, self.layer);
        let is_left = |net: &&String| copper.iter().any(|c| c.net.as_ref() == Some(net));
        Self {
            signature: signature_of(self.layer, self.half_width_m, &copper, &floating),
            borrowed_ground: borrowed_ground(&copper, self.layer, &stackup.z_spans_from_bottom()),
            references_seen: self.references_seen.iter().filter(is_left).cloned().collect(),
            ground_above,
            ground_below,
            floating,
            copper,
            ..self.clone()
        }
    }
}

/// Measures the cut along `line`, up to `widest_m` to each side of its centre. It is narrower with ground right above or
/// below the trace.
pub fn measure_cut(
    board: &PcbBoard,
    references: &ReferenceNets,
    line: CutLine<'_>,
    widest_m: f64,
) -> Result<CutLayout, FeatureError> {
    measure(board, references, line, widest_m, false)
}

/// Like [`measure_cut`], but always as wide as `half_width_m`.
pub fn measure_wide_cut(
    board: &PcbBoard,
    references: &ReferenceNets,
    line: CutLine<'_>,
    half_width_m: f64,
) -> Result<CutLayout, FeatureError> {
    measure(board, references, line, half_width_m, true)
}

fn measure(
    board: &PcbBoard,
    references: &ReferenceNets,
    line: CutLine<'_>,
    widest_m: f64,
    is_widest: bool,
) -> Result<CutLayout, FeatureError> {
    let CutLine { center, direction, layer: signal_layer, nets } = line;
    let length = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
    if length <= 1e-12 {
        return Err(FeatureError::MissedTrace("a cut needs a direction".into()));
    }
    let direction = [direction[0] / length, direction[1] / length];
    let mut on_layers: Vec<(usize, Vec<CutInterval>)> = Vec::with_capacity(board.layers.len());
    for layer in &board.layers {
        let copper = if layer.stackup_row == signal_layer {
            let names: Vec<&str> = nets.names().collect();
            intersect_trace_cut(&layer.features, center, direction, widest_m, &names)
        } else {
            intersect_layer_cut(&layer.features, center, direction, widest_m)
        };
        on_layers.push((layer.stackup_row, copper));
    }
    let half_width_m = if is_widest {
        widest_m
    } else {
        needed_half_width_m(board, references, &on_layers, signal_layer, nets, widest_m)
    };

    let [positive, negative] = match nets {
        SignalNets::Single(net) => [Some(net), None],
        SignalNets::Differential { pos, neg } => [Some(pos), Some(neg)],
    };
    let mut copper: Vec<CutCopper> = Vec::new();
    let mut references_seen: Vec<String> = Vec::new();
    for (row, intervals) in &mut on_layers {
        intervals.retain(|iv| iv.u1 > -half_width_m + 1.0e-9 && iv.u0 < half_width_m - 1.0e-9);
        for iv in intervals.iter_mut() {
            (iv.u0, iv.u1) = (iv.u0.max(-half_width_m), iv.u1.min(half_width_m));
        }
        let is_trace = |k: usize, net: Option<&str>| {
            *row == signal_layer && net.is_some_and(|net| is_line(intervals, k, net))
        };
        for (k, iv) in intervals.iter().enumerate() {
            let other_net = iv.net.as_deref().filter(|net| !nets.names().any(|signal| signal == *net));
            let part = if is_trace(k, positive) {
                CopperPart::Signal
            } else if is_trace(k, negative) {
                CopperPart::Partner
            } else if other_net.is_some_and(|net| references.floats(net)) {
                CopperPart::Floating
            } else {
                if let Some(net) = other_net.filter(|net| references.holds(net))
                    && !references_seen.iter().any(|name| name == net)
                {
                    references_seen.push(net.to_owned());
                }
                let is_ground = references.holds_copper(iv.net.as_deref(), iv.role);
                if is_ground { CopperPart::Ground } else { CopperPart::Other }
            };
            let across_m = [iv.u0, iv.u1];
            copper.push(CutCopper { layer: *row, net: iv.net.clone(), role: iv.role, part, across_m });
        }
    }

    let trace = |part: CopperPart| copper.iter().find(|c| c.part == part).map(|c| c.across_m);
    let missed = |which: &str| {
        let [x, y] = center.map(|v| v * 1e3);
        FeatureError::MissedTrace(format!(
            "cut at ({x:.3} mm, {y:.3} mm) on layer {signal_layer} missed the {which} trace"
        ))
    };
    let first = trace(CopperPart::Signal).ok_or_else(|| missed("signal"))?;
    let second = trace(CopperPart::Partner);
    if negative.is_some() && second.is_none() {
        return Err(missed("negative differential"));
    }
    let pair_gap_m = second.map(|second| {
        let middle = |[from, to]: [f64; 2]| 0.5 * (from + to);
        let gap_m = if middle(first) < middle(second) { second[0] - first[1] } else { first[0] - second[1] };
        gap_m.max(0.0)
    });
    let floating = floating_nets(&copper);
    let signature = signature_of(signal_layer, half_width_m, &copper, &floating);
    let [ground_above, ground_below] = closest_ground(&copper, signal_layer);
    let borrowed_ground = borrowed_ground(&copper, signal_layer, &board.stackup.z_spans_from_bottom());
    Ok(CutLayout {
        layer: signal_layer,
        trace_width_m: first[1] - first[0],
        pair_gap_m,
        half_width_m,
        copper,
        ground_above,
        ground_below,
        borrowed_ground,
        references_seen,
        floating,
        signature,
    })
}

#[cfg(test)]
mod tests {
    use pcb_import::CopperFeature;

    use super::*;

    const WIDEST_M: f64 = 6.0e-3;

    /// A cut across a trace along x on the top layer.
    fn cut_at(board: &PcbBoard, center: [f64; 2], nets: SignalNets<'_>, widest_m: f64) -> CutLayout {
        let line = CutLine { center, direction: [0.0, 1.0], layer: 0, nets };
        measure_cut(board, &ReferenceNets::new(board, None), line, widest_m).unwrap()
    }

    /// A trace along x with a signal 0.15 mm beside it. Planes and coplanar ground come and go.
    #[test]
    fn another_signal_stands_in_for_ground_only_where_none_is_near() {
        let at_the_middle = |copper: &[(usize, CopperFeature)], nets: SignalNets<'_>| {
            let mut board = PcbBoard::demo_4layer_single_ended();
            board.drills.clear();
            let trace = |y: f64, net: &str| (0, CopperFeature::trace_segment([-9e-3, y], [9e-3, y], 0.15e-3, net));
            let all = [trace(0.0, "SIG"), trace(0.3e-3, "BESIDE")];
            for layer in &mut board.layers {
                let on_layer = all.iter().chain(copper).filter(|(row, _)| *row == layer.stackup_row);
                layer.features = on_layer.map(|(_, feature)| feature.clone()).collect();
            }
            cut_at(&board, [0.0; 2], nets, WIDEST_M).borrowed_ground
        };
        let single = SignalNets::Single("SIG");
        let plane = |from_y: f64| (2, CopperFeature::rect_pour([-9e-3, from_y], [9e-3, 9e-3], "GND"));
        let coplanar = (0, CopperFeature::rect_pour([-9e-3, -9e-3], [9e-3, -0.2e-3], "GND"));
        assert_eq!(at_the_middle(&[plane(2.0e-3)], single).as_deref(), Some("BESIDE"));
        assert_eq!(at_the_middle(&[plane(-9.0e-3)], single), None, "over a plane");
        assert_eq!(at_the_middle(&[plane(2.0e-3), coplanar], single), None, "ground is closer");
        let pair = SignalNets::Differential { pos: "SIG", neg: "BESIDE" };
        assert_eq!(at_the_middle(&[plane(2.0e-3)], pair), None, "a pair returns its own current");
    }

    /// Through a bend, the trace is as wide as before and after it.
    #[test]
    fn a_trace_keeps_its_width_through_a_bend() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let mm = |x: f64, y: f64| [x * 1e-3, y * 1e-3];
        board.layers[0].features = vec![
            CopperFeature::trace_segment(mm(0.0, 0.0), mm(3.0, 0.0), 0.35e-3, "SIG1"),
            CopperFeature::trace_segment(mm(3.0, 0.0), mm(5.0, 2.0), 0.35e-3, "SIG1"),
        ];
        for i in 0..=20 {
            let x = 2.5 + 0.05 * f64::from(i);
            let center = mm(x, (x - 3.0).max(0.0));
            let width_m = cut_at(&board, center, SignalNets::Single("SIG1"), WIDEST_M).trace_width_m;
            assert!((width_m - 0.35e-3).abs() < 1e-8, "{width_m:e} at x = {x} mm");
        }
    }

    /// Narrow over a plane, and as wide as it may be over the gap from 3 to 5 mm.
    #[test]
    fn a_cut_is_as_wide_as_it_has_to_be() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let layout = |board: &PcbBoard, x: f64, widest_m: f64| {
            cut_at(board, [x, 0.0], SignalNets::Single("SIG1"), widest_m)
        };
        let over_plane = layout(&board, 1.5e-3, WIDEST_M);
        assert!((3.0e-3..4.0e-3).contains(&over_plane.half_width_m), "{}", over_plane.half_width_m);
        assert_eq!(layout(&board, 4.0e-3, WIDEST_M).half_width_m, WIDEST_M);

        assert_eq!(layout(&board, 1.5e-3, 1.0e-3).half_width_m, 1.0e-3);

        // Copper of others beyond it changes nothing, and further in it does
        let with_trace_at = |board: &PcbBoard, y: f64| {
            let mut board = board.clone();
            let trace = CopperFeature::trace_segment([0.0, y], [3.0e-3, y], 0.2e-3, "OTHER");
            board.layers[0].features.push(trace);
            layout(&board, 1.5e-3, WIDEST_M).signature
        };
        assert_eq!(with_trace_at(&board, 5.0e-3), over_plane.signature);
        assert_ne!(with_trace_at(&board, 1.0e-3), over_plane.signature);
        assert_eq!(with_trace_at(&board, 1.5e-3), with_trace_at(&board, 1.51e-3));
        assert_ne!(with_trace_at(&board, 0.4e-3), with_trace_at(&board, 0.41e-3));

        // The field reaches further if the plane is
        board.stackup.set_layer_thickness_m(1, 0.48e-3);
        assert!(layout(&board, 1.5e-3, WIDEST_M).half_width_m > 4.5e-3);
    }
}
