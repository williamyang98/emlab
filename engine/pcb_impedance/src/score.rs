//! How much each thing changes the impedance of a trace, and what can be ignored: [`PlanScores`].
//!
//! 1. [`TracePlan::score`] gives everything beside the trace a score.
//! 2. [`TracePlan::small_ones`] are those that together stay within [`TraceConfig::tolerance`].
//! 3. [`TracePlan::ignoring`] is the plan without them. They stay in its features.
//!
//! [`crate::TraceAnalysis`] does all three if there is a tolerance.
//!
//! @design(trace_impedance)
//!
//! [`TraceConfig::tolerance`]: pcb_features::TraceConfig::tolerance

use serde::{Deserialize, Serialize};
use std::{collections::HashMap, f64::consts::TAU};

use pcb_features::{CopperPart, CutLayout, CutLine, Ignored, IgnoredPart, SliceSignature, StructureId};

use crate::{
    cross_section::{CachedSliceImpedance, CrossSectionPlan, CutScene, SliceCache},
    error::ImpedanceError,
    plan::{LumpedKind, LumpedPlan, TracePlan, TraceSegment},
    solved::SolvedLumped,
};

/// Without a piece of copper, the impedance changes by about this times the square of its share of the charge: the
/// field that its charge makes is as strong as the charge, and pulls on the charge itself.
const PER_SQUARED_CHARGE: f64 = 1.5;
/// Copper beside the trace gets this part of the tolerance, and what loads the trace the rest. Both can be at one place.
const COPPER_PART: f64 = 0.5;

/// The scores of a [`TracePlan`], all relative to the impedance there.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlanScores {
    /// One for each of [`TracePlan::segments`]. `None` for a via, and where it couldn't be solved.
    pub cuts: Vec<Option<CutScore>>,
    /// One for each of [`TracePlan::lumped`]: what the pulse of the TDR sees of it.
    pub loads: Vec<Option<f64>>,
}

/// How much the copper in one cut matters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutScore {
    /// The impedance with everything (ohms).
    pub ohms: f64,
    /// About how much it changes without each of [`CrossSectionPlan::copper`], from its charge. 0 for the traces themselves.
    pub shares: Vec<f64>,
    /// Those that are small enough together.
    pub small: Vec<usize>,
    /// How much it changes without all of them, solved.
    pub together: f64,
    /// Without them.
    pub(crate) simple: CachedSliceImpedance,
}

impl CachedSliceImpedance {
    pub(crate) fn primary_z_ohms(&self) -> f64 {
        self.z_diff_ohms.or(self.z0_ohms).unwrap_or(f64::NAN)
    }
}

/// How fast the edge of the TDR pulse rises where it is steepest, relative to its height (per second). It is that of
/// [`via_25d::PulseResponse`]: a Gaussian that is 20 dB down at `f_max_hz`.
fn steepest_rise_per_s(f_max_hz: f64) -> f64 {
    let sigma_s = (2.0 * 10.0_f64.ln()).sqrt() / (TAU * f_max_hz);
    1.0 / (TAU.sqrt() * sigma_s)
}

impl TracePlan {
    fn layout_of(&self, cut: &CrossSectionPlan) -> Result<CutLayout, ImpedanceError> {
        let line = CutLine { center: cut.pos, direction: cut.cut_dir, layer: cut.layer, nets: self.signal_nets() };
        Ok(self.features.measure_cut(&self.board, line, cut.distance_m, self.cuts.half_width_m)?)
    }

    /// Solves `cut` for the charge on each piece of its copper, and again without all that is small enough together.
    pub fn score_cut(&self, cut: &CrossSectionPlan) -> Result<CutScore, ImpedanceError> {
        scope::scope!("TracePlan::score_cut");
        let largest = COPPER_PART * self.features.setup.config.tolerance;
        let stackup = &self.board.stackup;
        let layout = self.layout_of(cut)?;
        let scene = |layout: CutLayout| CutScene::new(stackup, layout, self.signal_nets(), &self.cuts);
        let solve = |scene: &CutScene| scene.prepare_impedance()?.run().map_err(ImpedanceError::Electrostatic);
        let whole = scene(layout.clone());
        let solved = solve(&whole)?;
        let is_line = |i: usize| matches!(layout.copper[i].part, CopperPart::Signal | CopperPart::Partner);
        let charges = whole.charge_shares()?;
        let share = |(i, [with, without]): (usize, [f64; 2])| {
            if is_line(i) { 0.0 } else { PER_SQUARED_CHARGE * 0.5 * (with * with + without * without) }
        };
        let shares: Vec<f64> = charges.into_iter().enumerate().map(share).collect();

        // From the smallest on
        let mut order: Vec<usize> = (0..shares.len()).filter(|&i| !is_line(i)).collect();
        order.sort_by(|&a, &b| shares[a].total_cmp(&shares[b]));
        let mut sum = 0.0;
        let sums = order.iter().map(|&i| {
            sum += shares[i];
            sum
        });
        let sums: Vec<f64> = sums.collect();
        let mut small = order;
        small.truncate(sums.partition_point(|&sum| sum <= largest));
        let ohms = solved.primary_z_ohms();
        // The scores are only estimates, so it is solved without them, and again with fewer if that is too much
        while !small.is_empty() {
            let simple = solve(&scene(layout.without(&small, stackup)))?;
            let together = (simple.primary_z_ohms() / ohms - 1.0).abs();
            if together <= largest {
                return Ok(CutScore { ohms, shares, small, together, simple });
            }
            let limit = 0.9 * sums[small.len() - 1] * largest / together;
            small.truncate(sums.partition_point(|&sum| sum <= limit).min(small.len() - 1));
        }
        Ok(CutScore { ohms, shares, small, together: 0.0, simple: solved })
    }

    /// How much the pulse of the TDR sees of a pad, branch or gap where the trace has `ohms`: the peak or dip of its
    /// curve, relative to the impedance. For one that is long for the pulse, it is more than that.
    pub fn score_load(&self, solved: &SolvedLumped, ohms: f64) -> f64 {
        let share = if self.is_differential() { 0.25 } else { 1.0 };
        let capacitance_s = share * solved.capacitance_f().unwrap_or(0.0) * ohms;
        let inductance_s = (solved.inductance_h().unwrap_or(0.0) + solved.less_inductance_h()) / ohms;
        (capacitance_s + inductance_s) * steepest_rise_per_s(self.features.setup.config.f_max_hz)
    }

    /// Scores everything on this thread, one after the other.
    pub fn score(&self) -> PlanScores {
        let mut known: HashMap<&SliceSignature, Option<CutScore>> = HashMap::new();
        let mut cuts = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            cuts.push(match segment {
                TraceSegment::CrossSection(cut) => {
                    known.entry(&cut.signature).or_insert_with(|| self.score_cut(cut).ok()).clone()
                }
                TraceSegment::ViaJump(_) => None,
            });
        }
        let solved: Vec<_> =
            self.lumped.iter().map(|lumped| self.solve_lumped(lumped, &mut SliceCache::new())).collect();
        self.scores_of(cuts, &solved)
    }

    /// `loads` are the results of [`Self::lumped`].
    pub(crate) fn scores_of(
        &self,
        cuts: Vec<Option<CutScore>>,
        loads: &[Result<SolvedLumped, ImpedanceError>],
    ) -> PlanScores {
        let ohms_at = |at_m: f64| {
            let scored = self.segments.iter().zip(&cuts).filter_map(|(segment, score)| Some((segment, score.as_ref()?)));
            let away = |[from, to]: [f64; 2]| (from - at_m).max(at_m - to);
            let closest = scored.min_by(|a, b| away(a.0.range_m()).total_cmp(&away(b.0.range_m())));
            closest.map_or(self.port_ohms, |(_, score)| score.ohms)
        };
        let load_score = |(lumped, solved): (&LumpedPlan, &Result<SolvedLumped, _>)| {
            let middle_m = 0.5 * (lumped.range_m[0] + lumped.range_m[1]);
            Some(self.score_load(solved.as_ref().ok()?, ohms_at(middle_m)))
        };
        let loads = self.lumped.iter().zip(loads).map(load_score).collect();
        PlanScores { cuts, loads }
    }

    /// What stays within the tolerance at each place, along the trace. Vias and the traces themselves are never small.
    pub fn small_ones(&self, scores: &PlanScores) -> Vec<Ignored> {
        let mut out = Vec::new();
        for (segment, score) in self.segments.iter().zip(&scores.cuts) {
            let (TraceSegment::CrossSection(cut), Some(score)) = (segment, score) else { continue };
            let Ok(layout) = self.layout_of(cut) else { continue };
            // Cuts that look the same have the same pieces in the same order
            for (&piece, copper) in score.small.iter().filter_map(|i| Some((i, layout.copper.get(*i)?))) {
                let place = layout.place_of(copper, &self.board.stackup);
                let what = IgnoredPart::Copper { copper: copper.clone(), place };
                out.push(Ignored { what, range_m: cut.range_m, share: score.shares[piece] });
            }
        }
        out.extend(self.small_loads(&scores.loads));
        out.sort_by(|a, b| a.range_m[0].total_cmp(&b.range_m[0]));
        out
    }

    fn small_loads(&self, scores: &[Option<f64>]) -> Vec<Ignored> {
        let config = &self.features.setup.config;
        let largest = (1.0 - COPPER_PART) * config.tolerance;
        // The pulse sees two loads at once if it gets from one to the other and back while it rises. In air, to be safe
        let edge_m = 0.5 * rf_math::C0_SI / steepest_rise_per_s(config.f_max_hz);
        let mut order: Vec<(f64, &LumpedPlan)> =
            scores.iter().zip(&self.lumped).filter_map(|(score, lumped)| Some(((*score)?, lumped))).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut small: Vec<(f64, &LumpedPlan)> = Vec::new();
        for one in order {
            let is_close = |a: &LumpedPlan, b: &LumpedPlan| {
                a.range_m[0] - b.range_m[1] < edge_m && b.range_m[0] - a.range_m[1] < edge_m
            };
            small.push(one);
            let sum_at = |at: &LumpedPlan| small.iter().filter(|(_, other)| is_close(at, other)).map(|(share, _)| share).sum::<f64>();
            if small.iter().any(|(_, at)| sum_at(at) > largest) {
                small.pop();
            }
        }
        let id = |lumped: &LumpedPlan| match lumped.kind {
            LumpedKind::PlaneGap => StructureId::Gap(lumped.index),
            LumpedKind::Pad | LumpedKind::Branch => StructureId::Stub(lumped.index),
        };
        let ignored = |(share, lumped): (f64, &LumpedPlan)| {
            Ignored { what: IgnoredPart::Load(id(lumped)), range_m: lumped.range_m, share }
        };
        small.into_iter().map(ignored).collect()
    }

    /// The plan for the same trace without `ignored`, which its features then list.
    pub fn ignoring(&self, ignored: Vec<Ignored>) -> Result<Self, ImpedanceError> {
        let mut features = self.features.clone();
        features.ignored = Some(ignored);
        Self::of_features(self.board.clone(), features, &self.cuts)
    }

    /// The cuts of `simple`, which is this plan without what `scores` found to be small, as far as they are solved.
    pub(crate) fn cuts_solved_by(&self, scores: &PlanScores, simple: &Self) -> SliceCache {
        let solved = self.segments.iter().zip(&scores.cuts).filter_map(|(segment, score)| {
            let TraceSegment::CrossSection(cut) = segment else { return None };
            Some((cut.distance_m, score.as_ref()?))
        });
        let solved: Vec<(f64, &CutScore)> = solved.collect();
        let known = simple.cross_sections().filter_map(|cut| {
            let (_, score) = solved.iter().find(|(at_m, _)| *at_m == cut.distance_m)?;
            Some((cut.signature.clone(), score.simple))
        });
        known.collect()
    }
}
