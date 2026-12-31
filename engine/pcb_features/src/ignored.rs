//! [`Ignored`]: what has too little effect on the impedance of a trace to be solved. It stays in its features, with how much it
//! would change and why.
//!
//! The scores need a solver, so they come from `pcb_impedance`.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};

use pcb_import::{PcbBoard, geometry::hypot2};

use crate::{
    cut::{CopperPart, CutCopper, CutLayout, CutLine, CutPlace, measure_cut},
    error::FeatureError,
    features::{LineFeature, TraceFeatures},
    structures::StructureId,
    stubs::StubKind,
};

/// Something that isn't solved, at one place along the trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ignored {
    pub what: IgnoredPart,
    /// Distance from port 1, both the same for what is at one place (metres).
    pub range_m: [f64; 2],
    /// About how much the impedance changes without it, relative to it. It says nothing about crosstalk, or for a pair
    /// about the common mode.
    pub share: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum IgnoredPart {
    /// A piece of copper in the cuts across the trace.
    Copper { copper: CutCopper, place: CutPlace },
    /// A pad, branch or gap. Never one of [`TraceFeatures::way`].
    Load(StructureId),
}

impl Ignored {
    /// Whether it is `copper` of a cut at `distance_m` from port 1.
    fn is_copper(&self, copper: &CutCopper, distance_m: f64) -> bool {
        let IgnoredPart::Copper { copper: own, .. } = &self.what else { return false };
        let ([from, to], [own_from, own_to]) = (copper.across_m, own.across_m);
        (self.range_m[0]..=self.range_m[1]).contains(&distance_m)
            && (copper.layer, copper.part, &copper.net) == (own.layer, own.part, &own.net)
            && from < own_to
            && to > own_from
    }

    /// Why it is ignored, such as "1.02 mm away, 0.2 %".
    pub fn reason(&self, board: &PcbBoard) -> String {
        let share = percent(self.share);
        match &self.what {
            IgnoredPart::Copper { place, .. } => match place.behind {
                Some(plane) => format!("behind the plane on {}, {share}", layer_name(board, plane)),
                None => format!("{:.2} mm away, {share}", place.away_m * 1e3),
            },
            IgnoredPart::Load(_) => format!("too small for the pulse, {share}"),
        }
    }
}

fn layer_name(board: &PcbBoard, row: usize) -> &str {
    board.layer_by_row(row).map_or("?", |layer| &layer.name)
}

/// `0.2 %`, and `below 0.01 %` instead of `0 %`.
pub fn percent(share: f64) -> String {
    match share * 100.0 {
        percent if percent < 0.01 => "below 0.01 %".to_owned(),
        percent if percent < 0.1 => format!("{percent:.2} %"),
        percent => format!("{percent:.1} %"),
    }
}

impl TraceFeatures {
    /// Measures the cut along `line`, at `distance_m` from port 1, without the copper that is [ignored](Self::ignored) there.
    /// See [`measure_cut`].
    pub fn measure_cut(
        &self,
        board: &PcbBoard,
        line: CutLine<'_>,
        distance_m: f64,
        widest_m: f64,
    ) -> Result<CutLayout, FeatureError> {
        let layout = measure_cut(board, &self.references, line, widest_m)?;
        let ignored = self.ignored.as_deref().unwrap_or_default();
        let is_ignored = |c: &CutCopper| ignored.iter().any(|one| one.is_copper(c, distance_m));
        let pieces: Vec<usize> = (0..layout.copper.len()).filter(|&i| is_ignored(&layout.copper[i])).collect();
        Ok(if pieces.is_empty() { layout } else { layout.without(&pieces, &board.stackup) })
    }

    /// Where something that is ignored is on the board: from where to where across the trace, in the middle of its range
    /// (metres), and its stackup row.
    pub fn place_of(&self, ignored: &Ignored) -> Option<([[f64; 2]; 2], usize)> {
        match &ignored.what {
            IgnoredPart::Copper { copper, .. } => {
                let at_m = 0.5 * (ignored.range_m[0] + ignored.range_m[1]);
                let away_m = |line: &LineFeature| (line.start_m - at_m).max(at_m - line.start_m - line.length_m());
                let line = self.lines().min_by(|a, b| away_m(a).total_cmp(&away_m(b)))?;
                let along = ((at_m - line.start_m) / line.length_m()).clamp(0.0, 1.0);
                let (center, across) = line.cut_at(along);
                let length = hypot2(across[0], across[1]);
                let at = |across_m: f64| [0, 1].map(|k| center[k] + across_m * across[k] / length);
                Some((copper.across_m.map(at), copper.layer))
            }
            IgnoredPart::Load(StructureId::Stub(i)) => self.stubs.get(*i).map(|stub| ([stub.at; 2], stub.layer)),
            IgnoredPart::Load(StructureId::Gap(i)) => self.plane_gaps.get(*i).map(|gap| ([gap.at; 2], gap.layer)),
            IgnoredPart::Load(StructureId::Way(_)) => None,
        }
    }

    /// Whether a pad, branch or gap is [ignored](Self::ignored).
    pub fn ignores(&self, load: StructureId) -> bool {
        self.ignored.iter().flatten().any(|one| one.what == IgnoredPart::Load(load))
    }
}

/// The same copper next to each other along the trace, for a list to read.
#[derive(Clone, Debug, PartialEq)]
pub struct IgnoredStretch {
    /// The one of them that changes the most.
    pub most: Ignored,
    pub range_m: [f64; 2],
}

/// `ignored` in the order of the trace. Copper of one net on one layer and side of the trace is one stretch, as long as it goes on.
pub fn stretches_of(ignored: &[Ignored]) -> Vec<IgnoredStretch> {
    // Cuts next to each other end where the next one starts, up to rounding
    const APART_M: f64 = 1.0e-6;
    let mut out: Vec<IgnoredStretch> = Vec::new();
    for one in ignored {
        let goes_on = out.iter_mut().find(|stretch| {
            let is_same = match (&stretch.most.what, &one.what) {
                (IgnoredPart::Copper { copper: a, place: at_a }, IgnoredPart::Copper { copper: b, place: at_b }) => {
                    let side = |c: &CutCopper| (c.across_m[0] > 0.0, c.across_m[1] < 0.0);
                    (a.layer, a.part, &a.net, side(a), at_a.behind) == (b.layer, b.part, &b.net, side(b), at_b.behind)
                }
                _ => false,
            };
            is_same && one.range_m[0] <= stretch.range_m[1] + APART_M
        });
        match goes_on {
            Some(stretch) => {
                stretch.range_m[1] = stretch.range_m[1].max(one.range_m[1]);
                if one.share > stretch.most.share {
                    stretch.most = one.clone();
                }
            }
            None => out.push(IgnoredStretch { most: one.clone(), range_m: one.range_m }),
        }
    }
    out.sort_by(|a, b| a.range_m[0].total_cmp(&b.range_m[0]));
    out
}

impl IgnoredStretch {
    /// What it is, such as "GND on In2.Cu". It is one of `features`.
    pub fn name(&self, board: &PcbBoard, features: &TraceFeatures) -> String {
        match &self.most.what {
            IgnoredPart::Copper { copper, .. } => {
                let loose = if copper.part == CopperPart::Floating { ", loose" } else { "" };
                let net = copper.net.as_deref().filter(|net| !net.is_empty()).unwrap_or("copper without a net");
                format!("{net} on {}{loose}", layer_name(board, copper.layer))
            }
            IgnoredPart::Load(StructureId::Stub(i)) => match features.stubs.get(*i).map(|stub| (&stub.kind, &stub.net)) {
                Some((StubKind::Branch(_), net)) => format!("branch of {net}"),
                Some((StubKind::Pad(_), net)) => format!("pad of {net}"),
                None => "a pad or branch that isn't there".to_owned(),
            },
            IgnoredPart::Load(StructureId::Gap(_)) => "gap in the plane".to_owned(),
            IgnoredPart::Load(StructureId::Way(_)) => "part of the way".to_owned(),
        }
    }
}

/// One line for each stretch of what `features` ignore, for people to read.
pub fn ignored_text(features: &TraceFeatures, board: &PcbBoard) -> String {
    let line = |one: &IgnoredStretch| {
        let [from, to] = one.range_m.map(|at| at * 1e3);
        let range = if to - from < 1.0e-3 { format!("{from:.2}") } else { format!("{from:.2} to {to:.2}") };
        format!("{range}: {}, {}\n", one.name(board, features), one.most.reason(board))
    };
    stretches_of(features.ignored.as_deref().unwrap_or_default()).iter().map(line).collect()
}
