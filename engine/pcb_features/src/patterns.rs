//! [`Patterns`]: which elements belong together by their shape and place. The level above the elements, which knows no
//! trace yet either. It has the pairs so far.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt::Write as _,
};

use pcb_import::{PcbBoard, geometry::point_to_segment_dist};

use crate::{
    elements::{AreaKind, Elements, TraceSegment, mm, place},
    openings::{apart_m, is_cut_away},
    reference::{is_ground_name, is_power_name, plane_nets},
};

/// Two traces are beside each other up to this gap, or up to [`WIDTHS_APART`] of the wider one (metres).
const GAP_M: f64 = 0.5e-3;
const WIDTHS_APART: f64 = 3.0;
/// The sine of the largest angle between them. The pieces of two arcs are a little askew.
const ASKEW: f64 = 0.1;
/// How much of the shorter trace has to be beside the other, if the names of the nets match.
const NAMED_SHARE: f64 = 0.25;
/// How much of both, if they don't.
const ALONE_SHARE: f64 = 0.5;
/// And for how long (metres). Traces between the pads of small parts often run side by side.
const ALONE_M: f64 = 5.0e-3;
/// Such a pair isn't alone if one of its traces is beside a third one for this share of the way, less than
/// [`CLOSE_GAPS`] as far away.
const OTHER_SHARE: f64 = 0.25;
const CLOSE_GAPS: f64 = 2.0;
/// How much the widths of such a pair may differ.
const WIDTHS_DIFFER: f64 = 0.1;
/// Distances that differ by less are the same (metres). Gaps are often a whole number of widths, right at a limit.
const SAME_M: f64 = 1.0e-7;
/// Shorter pieces than this are left out (metres).
const MIN_PART_M: f64 = 1.0e-6;

/// What belongs together on a board, found without knowing which trace is asked for.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Patterns {
    /// Each net is in one of them at most.
    pub pairs: Vec<Pair>,
    pub near_misses: Vec<PairMiss>,
}

/// Two nets whose traces run side by side, close to each other and with nothing in between.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pair {
    /// The positive one first if the names say which it is, or else in the order of the alphabet.
    pub nets: [String; 2],
    pub chosen_by: ChosenBy,
    /// Where they run side by side.
    pub stretches: Vec<PairStretch>,
    /// How much of the traces of each net is beside the other one (metres).
    pub beside_m: [f64; 2],
    /// How long all traces of each net are (metres).
    pub traces_m: [f64; 2],
}

/// How it was told that two nets side by side are a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChosenBy {
    /// Their names match, such as `USB_DP` and `USB_DN`.
    Names,
    /// Neither runs beside a third one.
    Alone,
}

/// Where two traces run side by side without a break.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairStretch {
    /// Stackup row.
    pub layer: usize,
    /// In their order along it.
    pub parts: Vec<PairPart>,
}

/// Where one trace segment is beside another.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairPart {
    /// Which of [`Elements::traces`], in the order of [`Pair::nets`].
    pub traces: [usize; 2],
    /// The parts of their centre lines that are level with each other, both in the same direction (metres).
    pub lines: [[[f64; 2]; 2]; 2],
    /// Between their edges, at both ends (metres).
    pub gap_m: [f64; 2],
}

/// Two nets that are nearly a pair, and why they are none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairMiss {
    pub nets: [String; 2],
    /// Stackup row and place where they are closest to being one (metres).
    pub layer: usize,
    pub at: [f64; 2],
    pub reason: String,
}

impl PairPart {
    pub fn length_m(&self) -> f64 {
        let [first, second] = self.lines.map(|[a, b]| apart_m(a, b));
        0.5 * (first + second)
    }

    /// Between the two traces, at both ends (metres).
    pub fn middle(&self) -> [[f64; 2]; 2] {
        let [first, second] = self.lines;
        [0, 1].map(|end| halfway(first[end], second[end]))
    }

    /// From `p` to the two traces with the gap between them, and 0 inside (metres).
    fn distance_m(&self, p: [f64; 2]) -> f64 {
        let [from, to] = self.middle();
        let ends = [0, 1].map(|end| (self.lines[0][end], self.lines[1][end]));
        let pitch_m = 0.5 * (apart_m(ends[0].0, ends[0].1) + apart_m(ends[1].0, ends[1].1));
        // From the middle to the outer edge of a trace
        let half_m = pitch_m - 0.25 * (self.gap_m[0] + self.gap_m[1]);
        (point_to_segment_dist(p, from, to) - half_m).max(0.0)
    }

    fn reversed(self) -> Self {
        let turn = |[a, b]: [[f64; 2]; 2]| [b, a];
        Self { traces: self.traces, lines: self.lines.map(turn), gap_m: [self.gap_m[1], self.gap_m[0]] }
    }

    /// From end `end` of this one to end `other_end` of `other`, on the trace where that is shorter, and on the other
    /// one (metres).
    fn apart_m(&self, end: usize, other: &Self, other_end: usize) -> [f64; 2] {
        let on = |trace: usize| apart_m(self.lines[trace][end], other.lines[trace][other_end]);
        [on(0).min(on(1)), on(0).max(on(1))]
    }
}

impl PairStretch {
    /// Along the middle of the two traces (metres).
    pub fn length_m(&self) -> f64 {
        0.5 * (self.length_on_m(0) + self.length_on_m(1))
    }

    /// Along one of them (metres). In a bend, part of the outer trace has nothing level with it, and counts as the
    /// straight way across.
    fn length_on_m(&self, trace: usize) -> f64 {
        let lines = || self.parts.iter().map(|part| part.lines[trace]);
        let corners = lines().zip(lines().skip(1)).map(|(before, after)| apart_m(before[1], after[0]));
        lines().map(|[a, b]| apart_m(a, b)).chain(corners).sum()
    }

    /// The smallest and the largest gap between the two traces (metres).
    pub fn gap_m(&self) -> [f64; 2] {
        let gaps = self.parts.iter().flat_map(|part| part.gap_m);
        gaps.fold([f64::INFINITY, 0.0], |[min, max], gap| [min.min(gap), max.max(gap)])
    }

    /// Its ends, in the middle of the two traces (metres).
    pub fn ends(&self) -> Option<[[f64; 2]; 2]> {
        Some([self.parts.first()?.middle()[0], self.parts.last()?.middle()[1]])
    }
}

impl Pair {
    /// Where they run side by side, in all (metres).
    pub fn length_m(&self) -> f64 {
        self.stretches.iter().map(PairStretch::length_m).sum()
    }

    pub fn has(&self, net: &str) -> bool {
        self.nets.iter().any(|name| name == net)
    }

    /// The segments that it was made from, as numbers in [`Elements::traces`].
    pub fn traces(&self) -> BTreeSet<usize> {
        self.stretches.iter().flat_map(|stretch| &stretch.parts).flat_map(|part| part.traces).collect()
    }
}

impl Patterns {
    /// Everything in `elements`, which are those of `board`. Without planes will do, as in [`Elements::copper_of`].
    pub fn find(board: &PcbBoard, elements: &Elements) -> Self {
        scope::scope!("Patterns::find");
        let neighbours = Neighbours::find(elements);
        let mut found = Self::default();
        let mut taken: HashSet<&str> = HashSet::new();

        // Names first, the longest pair of several
        let mut named: Vec<([&str; 2], Meeting)> = Vec::new();
        let names: Vec<&str> = neighbours.traces_m.keys().copied().collect();
        for (i, a) in names.iter().enumerate() {
            for b in &names[i + 1..] {
                let nets = match positive_of(a, b) {
                    Some(true) => [*a, *b],
                    Some(false) => [*b, *a],
                    None => continue,
                };
                named.push((nets, neighbours.meeting(board, elements, nets)));
            }
        }
        named.sort_by(|(_, a), (_, b)| b.shorter_m().total_cmp(&a.shorter_m()));
        let with_partner: HashSet<&str> = named.iter().flat_map(|(nets, _)| *nets).collect();
        for (nets, meeting) in named {
            let traces_m = nets.map(|net| neighbours.traces_m[net]);
            let reason = match nets.iter().find(|net| taken.contains(*net)) {
                Some(net) => Some(format!("{net} is one of another pair")),
                None => meeting.why_not_named(elements, nets, traces_m),
            };
            match reason {
                Some(reason) => found.near_misses.push(miss(elements, nets, &meeting, reason)),
                None => {
                    taken.extend(nets);
                    found.pairs.push(meeting.into_pair(nets, ChosenBy::Names, traces_m));
                }
            }
        }

        let planes = plane_nets(board);
        let is_signal = |net: &str| !is_ground_name(net) && !is_power_name(net) && !planes.iter().any(|name| name == net);
        for (&nets, &beside_m) in &neighbours.beside_m {
            let nets = [nets.0, nets.1];
            let Some(&back_m) = neighbours.beside_m.get(&(nets[1], nets[0])).filter(|_| nets[0] < nets[1]) else { continue };
            let traces_m = nets.map(|net| neighbours.traces_m[net]);
            let is_enough = |[beside, back]: [f64; 2]| {
                beside.min(back) >= ALONE_M && beside >= ALONE_SHARE * traces_m[0] && back >= ALONE_SHARE * traces_m[1]
            };
            if !nets.iter().all(|net| is_signal(net) && !with_partner.contains(net)) || !is_enough([beside_m, back_m]) {
                continue;
            }
            let meeting = neighbours.meeting(board, elements, nets);
            if !is_enough(meeting.beside_m) {
                continue;
            }
            match neighbours.why_not_alone(elements, nets, &meeting, is_signal) {
                Some(reason) => found.near_misses.push(miss(elements, nets, &meeting, reason)),
                None => found.pairs.push(meeting.into_pair(nets, ChosenBy::Alone, traces_m)),
            }
        }
        found.pairs.sort_by(|a, b| a.nets.cmp(&b.nets));
        found.near_misses.sort_by(|a, b| a.nets.cmp(&b.nets));
        found
    }

    /// The pair that `net` is one of.
    pub fn pair_of(&self, net: &str) -> Option<&Pair> {
        self.pairs.iter().find(|pair| pair.has(net))
    }

    /// The numbers of the pairs at a place, the closest first. `places` and `reach_m` are as in [`Elements::at`].
    pub fn pairs_at(&self, places: &[(usize, [f64; 2])], reach_m: f64) -> Vec<usize> {
        let mut found: Vec<((usize, f64), usize)> = Vec::new();
        for (i, pair) in self.pairs.iter().enumerate() {
            let at = pair.stretches.iter().filter_map(|stretch| {
                let depth = places.iter().position(|(row, _)| *row == stretch.layer)?;
                let away = stretch.parts.iter().map(|part| part.distance_m(places[depth].1));
                Some((depth, away.min_by(f64::total_cmp)?))
            });
            let closest = at.filter(|(_, away_m)| *away_m <= reach_m).min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            found.extend(closest.map(|at| (at, i)));
        }
        found.sort_by(|(a, _), (b, _)| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        found.into_iter().map(|(_, i)| i).collect()
    }

    /// What `net` is nearly a pair with, if it isn't in one.
    pub fn misses_of<'a>(&'a self, net: &'a str) -> impl Iterator<Item = &'a PairMiss> {
        let is_free = self.pair_of(net).is_none();
        self.near_misses.iter().filter(move |miss| is_free && miss.nets.iter().any(|name| name == net))
    }

    /// One line for each pair and each of its stretches, in millimetres, and last what is nearly one. `board` is the one
    /// that they were found on.
    pub fn to_text(&self, board: &PcbBoard) -> String {
        let layer = |row: usize| board.layer_by_row(row).map_or("?", |layer| &layer.name);
        let mut out = String::new();
        let mut line = |text: String| writeln!(out, "{text}").expect("a String takes all text");
        for pair in &self.pairs {
            let by = match pair.chosen_by {
                ChosenBy::Names => "names",
                ChosenBy::Alone => "alone",
            };
            let [beside, traces] = [pair.beside_m, pair.traces_m].map(|lengths| lengths.map(mm).join(","));
            line(format!("pair {} {} by={by} beside={beside} traces={traces}", pair.nets[0], pair.nets[1]));
            for stretch in &pair.stretches {
                let [from, to] = stretch.ends().map_or_else(Default::default, |ends| ends.map(place));
                let gap = stretch.gap_m().map(mm).join(",");
                let traces: Vec<String> = stretch.parts.iter().map(|part| part.traces.map(|i| i.to_string()).join("+")).collect();
                let (on, length) = (layer(stretch.layer), mm(stretch.length_m()));
                line(format!("  beside {on} from={from} to={to} length={length} gap={gap} traces={}", traces.join(",")));
            }
        }
        for miss in &self.near_misses {
            let (on, at) = (layer(miss.layer), place(miss.at));
            line(format!("no pair {} {} {on} at={at}: {}", miss.nets[0], miss.nets[1], miss.reason));
        }
        out
    }
}

/// Whether `a` is the positive net of a pair by the names of `a` and `b`. `None` if those don't match.
///
/// They differ in one letter, which is the last of a word: `/D+` and `/D-`, `USB_DP1` and `USB_DN1`, `CANH` and `CANL`.
fn positive_of(a: &str, b: &str) -> Option<bool> {
    let [a, b] = [a, b].map(|name| name.chars().collect::<Vec<char>>());
    let at = a.iter().zip(&b).position(|(a, b)| a != b)?;
    if a.len() != b.len() || a[at + 1..] != b[at + 1..] || at == 0 {
        return None;
    }
    let is_end_of_word = |of_letter: bool| match a.get(at + 1) {
        None => true,
        Some(next) if of_letter => !next.is_alphabetic(),
        Some(next) => !next.is_alphanumeric(),
    };
    [('+', '-'), ('P', 'N'), ('P', 'M'), ('H', 'L'), ('T', 'C')].into_iter().find_map(|(positive, negative)| {
        let is = |x: char, letter: char| x.eq_ignore_ascii_case(&letter);
        let is_positive = is(a[at], positive) && is(b[at], negative);
        let is_negative = is(a[at], negative) && is(b[at], positive);
        ((is_positive || is_negative) && is_end_of_word(positive.is_alphabetic())).then_some(is_positive)
    })
}

fn miss(elements: &Elements, nets: [&str; 2], meeting: &Meeting, reason: String) -> PairMiss {
    let longest = |a: &f64, b: &f64| a.total_cmp(b);
    let part = meeting.parts.iter().max_by(|(_, a), (_, b)| longest(&a.length_m(), &b.length_m()));
    let (layer, at) = match part {
        Some((layer, part)) => (*layer, halfway(part.middle()[0], part.middle()[1])),
        None => {
            let own = elements.traces.iter().filter(|trace| trace.net.as_deref() == Some(nets[0]));
            let trace = own.max_by(|a, b| longest(&length_of(a), &length_of(b)));
            trace.map_or((0, [0.0; 2]), |trace| (trace.layer, halfway(trace.ends[0], trace.ends[1])))
        }
    };
    PairMiss { nets: nets.map(str::to_owned), layer, at, reason }
}

/// Where two nets are beside each other.
#[derive(Debug, Default)]
struct Meeting {
    /// Each with its stackup row.
    parts: Vec<(usize, PairPart)>,
    beside_m: [f64; 2],
    /// Where they would be, but for other copper between them (metres).
    parted_m: f64,
}

impl Meeting {
    fn shorter_m(&self) -> f64 {
        self.beside_m[0].min(self.beside_m[1])
    }

    fn why_not_named(&self, elements: &Elements, nets: [&str; 2], traces_m: [f64; 2]) -> Option<String> {
        let shorter = usize::from(traces_m[1] < traces_m[0]);
        let needed_m = NAMED_SHARE * traces_m[shorter];
        if self.beside_m[shorter] >= needed_m && self.beside_m[shorter] > 0.0 {
            return None;
        }
        let layers = nets.map(|net| {
            let own = elements.traces.iter().filter(|trace| trace.net.as_deref() == Some(net));
            own.map(|trace| trace.layer).collect::<BTreeSet<usize>>()
        });
        let mm = |value_m: f64| format!("{:.2} mm", value_m * 1e3);
        Some(if self.parted_m >= needed_m {
            format!("other copper is between them for {}", mm(self.parted_m))
        } else if layers[0].is_disjoint(&layers[1]) {
            "they have no traces on the same layer".to_owned()
        } else if self.parts.is_empty() {
            "their traces are nowhere side by side".to_owned()
        } else {
            let (beside, all) = (mm(self.beside_m[shorter]), mm(traces_m[shorter]));
            format!("only {beside} of the {all} of {} is beside the other, and a pair needs a quarter", nets[shorter])
        })
    }

    fn into_pair(self, nets: [&str; 2], chosen_by: ChosenBy, traces_m: [f64; 2]) -> Pair {
        let mut by_layer: BTreeMap<usize, Vec<PairPart>> = BTreeMap::new();
        for (layer, part) in self.parts {
            by_layer.entry(layer).or_default().push(part);
        }
        let mut stretches = Vec::new();
        for (layer, parts) in by_layer {
            stretches.extend(join(parts).into_iter().map(|parts| PairStretch { layer, parts }));
        }
        let on = |trace: usize| stretches.iter().map(|stretch| stretch.length_on_m(trace)).sum::<f64>();
        // One can be on both sides of the other
        let beside_m = [0, 1].map(|i| on(i).min(traces_m[i]));
        Pair { nets: nets.map(str::to_owned), chosen_by, stretches, beside_m, traces_m }
    }
}

/// Puts the parts of one layer that follow each other into one list, in their order.
fn join(mut left: Vec<PairPart>) -> Vec<Vec<PairPart>> {
    // In a bend, the trace on the inside has no break, and the other one goes round a corner. One of 90 degrees is 1.41
    // times as wide as the traces are apart
    let is_joined = |a: &PairPart, end: usize, b: &PairPart, other_end: usize| {
        let pitch_m = |part: &PairPart, end: usize| apart_m(part.lines[0][end], part.lines[1][end]);
        let pitch_m = pitch_m(a, end).min(pitch_m(b, other_end));
        let [inner, outer] = a.apart_m(end, b, other_end);
        inner <= 0.1 * pitch_m && outer <= 1.5 * pitch_m
    };
    let mut stretches = Vec::new();
    while let Some(first) = left.pop() {
        let mut parts = vec![first];
        for _ in 0..2 {
            loop {
                let last = parts[parts.len() - 1];
                let ends = left.iter().enumerate().flat_map(|(i, part)| [(i, 0, part), (i, 1, part)]);
                let next = ends
                    .filter(|(_, end, part)| is_joined(&last, 1, part, *end))
                    .min_by(|a, b| last.apart_m(1, a.2, a.1)[1].total_cmp(&last.apart_m(1, b.2, b.1)[1]))
                    .map(|(i, end, _)| (i, end));
                let Some((i, end)) = next else { break };
                let part = left.swap_remove(i);
                parts.push(if end == 0 { part } else { part.reversed() });
            }
            // Then on from the other end
            parts = parts.into_iter().rev().map(PairPart::reversed).collect();
        }
        let start = |parts: &[PairPart]| parts[0].middle()[0];
        let turned: Vec<PairPart> = parts.iter().rev().map(|part| part.reversed()).collect();
        stretches.push(if start(&turned) < start(&parts) { turned } else { parts });
    }
    stretches.sort_by(|a, b| a[0].middle()[0].partial_cmp(&b[0].middle()[0]).expect("places are numbers"));
    stretches
}

/// Another trace segment that is level with a part of one, and close to it.
struct Neighbour {
    trace: usize,
    /// How far along the first one it starts and ends to be level with it (metres).
    from_m: f64,
    to_m: f64,
    /// Of its centre line, at both ends of the first one, to the left (metres).
    left_m: [f64; 2],
    /// Half the widths of both.
    copper_m: f64,
}

/// What is right beside each trace of a board.
struct Neighbours<'a> {
    traces_m: BTreeMap<&'a str, f64>,
    /// Of two nets in this order: where the first is beside the second, with stackup rows.
    parts: BTreeMap<(&'a str, &'a str), Vec<(usize, PairPart)>>,
    /// For how much of the first net's traces.
    beside_m: BTreeMap<(&'a str, &'a str), f64>,
    /// For how much there is another net's trace between them.
    parted_m: BTreeMap<(&'a str, &'a str), f64>,
}

impl<'a> Neighbours<'a> {
    fn find(elements: &'a Elements) -> Self {
        let mut found =
            Self { traces_m: BTreeMap::new(), parts: BTreeMap::new(), beside_m: BTreeMap::new(), parted_m: BTreeMap::new() };
        // An oval pad may be drawn as a line
        let pads: HashSet<(usize, usize)> = elements.pads().map(|(pad, _)| (pad.layer, pad.feature)).collect();
        let is_trace = |trace: &TraceSegment| !pads.contains(&(trace.layer, trace.feature));
        let reach_of = |trace: &TraceSegment| (WIDTHS_APART * trace.width_m).max(GAP_M);
        let mut by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, trace) in elements.traces.iter().enumerate().filter(|(_, trace)| is_trace(trace)) {
            by_layer.entry(trace.layer).or_default().push(i);
            if let Some(net) = trace.net.as_deref() {
                *found.traces_m.entry(net).or_default() += length_of(trace);
            }
        }
        for (layer, mut on_layer) in by_layer {
            let bounds = |i: usize| {
                let trace = &elements.traces[i];
                let ([a, b], reach) = (trace.ends, 0.5 * trace.width_m + reach_of(trace));
                ([0, 1].map(|k| a[k].min(b[k]) - reach), [0, 1].map(|k| a[k].max(b[k]) + reach))
            };
            on_layer.sort_by(|a, b| bounds(*a).0[0].total_cmp(&bounds(*b).0[0]));
            let boxes: Vec<_> = on_layer.iter().map(|&i| bounds(i)).collect();
            let mut near: Vec<Vec<Neighbour>> = on_layer.iter().map(|_| Vec::new()).collect();
            for (i, (min, max)) in boxes.iter().enumerate() {
                for (j, (other_min, other_max)) in boxes.iter().enumerate().skip(i + 1) {
                    if other_min[0] > max[0] {
                        break;
                    }
                    if other_min[1] > max[1] || other_max[1] < min[1] {
                        continue;
                    }
                    let [a, b] = [i, j].map(|k| &elements.traces[on_layer[k]]);
                    let gap_m = reach_of(a).max(reach_of(b));
                    near[i].extend(level(a, b, on_layer[j], gap_m));
                    near[j].extend(level(b, a, on_layer[i], gap_m));
                }
            }
            for (&trace, near) in on_layer.iter().zip(&near) {
                found.add(elements, layer, trace, near);
            }
        }
        found
    }

    /// Splits segment `trace` where something else gets to be the closest, on each side of it.
    fn add(&mut self, elements: &'a Elements, layer: usize, trace: usize, near: &[Neighbour]) {
        let segment = &elements.traces[trace];
        let Some(net) = segment.net.as_deref() else { return };
        let net_of = |near: &Neighbour| elements.traces[near.trace].net.as_deref();
        let length_m = length_of(segment);
        let mut stops: Vec<f64> = near.iter().flat_map(|near| [near.from_m, near.to_m]).collect();
        stops.sort_by(f64::total_cmp);
        stops.dedup_by(|a, b| *a - *b < MIN_PART_M);
        // Of each side: which neighbour is the closest, from where to where
        let mut open: [Option<(usize, [f64; 2])>; 2] = [None, None];
        let mut runs: Vec<(usize, [f64; 2])> = Vec::new();
        for stop in stops.windows(2) {
            let middle = 0.5 * (stop[0] + stop[1]);
            let left_m = |near: &Neighbour| near.left_m[0] + middle / length_m * (near.left_m[1] - near.left_m[0]);
            let mut beside: BTreeSet<&str> = BTreeSet::new();
            let mut parted: BTreeSet<&str> = BTreeSet::new();
            for (side, open) in open.iter_mut().enumerate() {
                let is_here = |near: &Neighbour| {
                    near.from_m < middle && middle < near.to_m && (left_m(near) > 0.0) == (side == 0)
                };
                let here = near.iter().enumerate().filter(|(_, near)| is_here(near));
                let mut here: Vec<(usize, f64)> = here.map(|(i, near)| (i, left_m(near).abs() - near.copper_m)).collect();
                here.sort_by(|a, b| a.1.total_cmp(&b.1));
                let closest = here.first().map(|(i, _)| *i);
                match open {
                    Some((i, range)) if closest == Some(*i) => range[1] = stop[1],
                    _ => {
                        runs.extend(open.take());
                        *open = closest.map(|i| (i, [stop[0], stop[1]]));
                    }
                }
                let Some(between) = closest.map(|i| net_of(&near[i])) else { continue };
                beside.extend(between);
                if between != Some(net) {
                    let behind = here[1..].iter().filter_map(|(i, _)| net_of(&near[*i]));
                    parted.extend(behind.filter(|behind| Some(*behind) != between));
                }
            }
            for (nets, sum) in [(&beside, &mut self.beside_m), (&parted, &mut self.parted_m)] {
                for other in nets.iter().filter(|other| **other != net) {
                    *sum.entry((net, other)).or_default() += stop[1] - stop[0];
                }
            }
        }
        runs.extend(open.into_iter().flatten());
        for (i, range) in runs {
            let near = &near[i];
            let Some(other) = net_of(near).filter(|other| *other != net) else { continue };
            let along = range.map(|s| s / length_m);
            let [a, b] = segment.ends;
            let left = [(a[1] - b[1]) / length_m, (b[0] - a[0]) / length_m];
            let left_m = along.map(|t| near.left_m[0] + t * (near.left_m[1] - near.left_m[0]));
            let line = along.map(|t| [0, 1].map(|k| a[k] + t * (b[k] - a[k])));
            let beside = [0, 1].map(|end| [0, 1].map(|k| line[end][k] + left_m[end] * left[k]));
            let gap_m = left_m.map(|left_m| left_m.abs() - near.copper_m);
            let part = PairPart { traces: [trace, near.trace], lines: [line, beside], gap_m };
            self.parts.entry((net, other)).or_default().push((layer, part));
        }
    }

    /// Where `nets` are beside each other, without the places that have a pour between them.
    fn meeting(&self, board: &PcbBoard, elements: &Elements, nets: [&str; 2]) -> Meeting {
        let key = (nets[0], nets[1]);
        let of = |sums: &BTreeMap<(&str, &str), f64>, key| sums.get(&key).copied().unwrap_or(0.0);
        let mut meeting = Meeting {
            parts: Vec::new(),
            beside_m: [of(&self.beside_m, key), of(&self.beside_m, (nets[1], nets[0]))],
            parted_m: of(&self.parted_m, key),
        };
        for &(layer, part) in self.parts.get(&key).into_iter().flatten() {
            let [from, to] = part.middle();
            if has_pour(board, elements, layer, halfway(from, to)) {
                meeting.beside_m = meeting.beside_m.map(|beside_m| (beside_m - part.length_m()).max(0.0));
                meeting.parted_m += part.length_m();
            } else {
                meeting.parts.push((layer, part));
            }
        }
        meeting
    }

    fn why_not_alone(
        &self,
        elements: &Elements,
        nets: [&str; 2],
        meeting: &Meeting,
        is_signal: impl Fn(&str) -> bool,
    ) -> Option<String> {
        let mean_gap = |part: &PairPart| 0.5 * (part.gap_m[0] + part.gap_m[1]);
        let mean = |value: &dyn Fn(&PairPart) -> f64| {
            let sum = |value: &dyn Fn(&PairPart) -> f64| -> f64 {
                meeting.parts.iter().map(|(_, part)| part.length_m() * value(part)).sum()
            };
            sum(value) / sum(&|_| 1.0)
        };
        let gap_m = mean(&mean_gap);
        for (i, net) in nets.into_iter().enumerate() {
            let others = self.parts.iter().filter(|((from, to), _)| *from == net && !nets.contains(to) && is_signal(to));
            let close = others.map(|((_, other), parts)| {
                let close = parts.iter().filter(|(_, part)| mean_gap(part) < CLOSE_GAPS * gap_m - SAME_M);
                (close.map(|(_, part)| part.length_m()).sum::<f64>(), other)
            });
            if let Some((length_m, other)) = close.max_by(|a, b| a.0.total_cmp(&b.0))
                && length_m > OTHER_SHARE * meeting.beside_m[i]
            {
                return Some(format!(
                    "{net} is also beside {other} for {:.2} mm, and no name says which one it belongs to",
                    length_m * 1e3
                ));
            }
        }
        let widths_m = [0, 1].map(|i| mean(&|part| elements.traces[part.traces[i]].width_m));
        let is_alike = (widths_m[0] - widths_m[1]).abs() <= WIDTHS_DIFFER * widths_m[0].max(widths_m[1]);
        (!is_alike).then(|| {
            let [first, second] = widths_m.map(|width_m| width_m * 1e3);
            format!("their traces are {first:.3} and {second:.3} mm wide, and no name says that they belong together")
        })
    }
}

/// How `other`, which is segment number `number`, is level with `trace`, if they are parallel and at most `gap_m` apart.
fn level(trace: &TraceSegment, other: &TraceSegment, number: usize, gap_m: f64) -> Option<Neighbour> {
    let [a, b] = trace.ends;
    let length_m = length_of(trace);
    let along = [0, 1].map(|k| (b[k] - a[k]) / length_m);
    let [p, q] = other.ends.map(|p| {
        let d = [p[0] - a[0], p[1] - a[1]];
        (d[0] * along[0] + d[1] * along[1], along[0] * d[1] - along[1] * d[0])
    });
    if (q.1 - p.1).abs() > ASKEW * length_of(other) {
        return None;
    }
    let (from_m, to_m) = (p.0.min(q.0).max(0.0), p.0.max(q.0).min(length_m));
    if to_m - from_m < MIN_PART_M {
        return None;
    }
    let left_at = |s: f64| p.1 + (s - p.0) / (q.0 - p.0) * (q.1 - p.1);
    let copper_m = 0.5 * (trace.width_m + other.width_m);
    let apart_m = left_at(0.5 * (from_m + to_m)).abs() - copper_m;
    // Copper that touches is one trace
    (apart_m > 0.0 && apart_m <= gap_m + SAME_M)
        .then(|| Neighbour { trace: number, from_m, to_m, left_m: [left_at(0.0), left_at(length_m)], copper_m })
}

fn has_pour(board: &PcbBoard, elements: &Elements, layer: usize, at: [f64; 2]) -> bool {
    let Some(on_layer) = board.layer_by_row(layer) else { return false };
    let pours = elements.areas.iter().filter(|area| area.layer == layer && area.kind == AreaKind::Pour);
    pours.filter(|pour| pour.shape.contains_point(at)).any(|pour| !is_cut_away(&on_layer.features, pour.feature, at, 0.0))
}

fn length_of(trace: &TraceSegment) -> f64 {
    apart_m(trace.ends[0], trace.ends[1])
}

fn halfway(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [0, 1].map(|i| 0.5 * (a[i] + b[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_say_which_net_is_the_positive_one() {
        for (positive, negative) in [
            ("/D+", "/D-"), ("USB_DP", "USB_DN"), ("USB_DP", "USB_DM"), ("CLK_P", "CLK_N"), ("CANH", "CANL"),
            ("TX+_C", "TX-_C"), ("/usb/D_P1", "/usb/D_N1"), ("HDMI_D2P", "HDMI_D2N"), ("DQS_T", "DQS_C"), ("rx_p", "rx_n"),
        ] {
            assert_eq!(positive_of(positive, negative), Some(true), "{positive} {negative}");
            assert_eq!(positive_of(negative, positive), Some(false), "{positive} {negative}");
        }
        for (a, b) in [
            ("/D+", "/E-"), ("+5V", "-5V"), ("CLK_P", "CLK_P"), ("CLK_P", "CLK_NN"), ("SPI", "SNI"), ("P1", "N1"), ("", "N"),
        ] {
            assert_eq!(positive_of(a, b), None, "{a} {b}");
        }
    }
}
