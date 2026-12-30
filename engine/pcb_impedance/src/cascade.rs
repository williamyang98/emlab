//! Joins the solved pieces of a [`TracePlan`] into a [`TraceProfileResults`]: first everything in its place along the
//! path, then one ABCD matrix after the other, and from those the S-parameters and the TDR curve.
//!
//! Nothing is solved here, so a piece can be changed or replaced and joined again at once.
//!
//! @design(trace_impedance)

use rf_math::{C0_SI, TdrProfile, TdrSection, tdr_distance_m};
use via_25d::{Abcd, PulseResponse, ViaNetworkModel, ViaPart, ViaPartKind};

use pcb_features::PlaneGap;

use crate::{
    cross_section::{CachedSliceImpedance, CrossSectionPlan, SliceResult},
    error::ImpedanceError,
    plan::{LumpedKind, LumpedPlan, TracePlan, TraceSegment, missed_caveat},
    plane_gaps::{Detour, PlaneGapResult},
    results::{BorrowedGround, TraceProfileResults, ViaJumpResult},
    solved::{SolvedLumped, SolvedPart, SolvedSegment, SolvedVia},
    stubs::{Stub, StubResult},
    via_plan::ViaJumpPlan,
};

impl TracePlan {
    /// The results of the whole trace, from those of its pieces: one for each of [`Self::segments`] and
    /// [`Self::lumped`], in the same order.
    ///
    /// The cross-section next to one that couldn't be solved stands for its length. A pad, branch or gap that couldn't
    /// be solved is left out. Both are in the caveats.
    pub fn cascade(
        &self,
        segments: &[Result<SolvedSegment, ImpedanceError>],
        lumped: &[Result<SolvedLumped, ImpedanceError>],
    ) -> Result<TraceProfileResults, ImpedanceError> {
        scope::scope!("TracePlan::cascade");
        if segments.len() != self.segments.len() || lumped.len() != self.lumped.len() {
            return Err(ImpedanceError::WrongPieces(format!(
                "the trace has {} segments and {} lumped elements, not {} and {}",
                self.segments.len(),
                self.lumped.len(),
                segments.len(),
                lumped.len()
            )));
        }
        Joined::new(self, segments, lumped)?.finish()
    }
}

struct SolvedGap {
    result: PlaneGapResult,
    detour: Detour,
    /// Inductance of the line over a plane without the gap (henries per metre).
    plain_h_per_m: f64,
}

/// The solved pieces of a plan, or the first of them, while each finds its place.
pub(crate) struct Joined<'a> {
    is_differential: bool,
    /// Has no TDR yet. Its stubs and gaps are in [`Self::stubs`] and [`Self::gaps`].
    results: TraceProfileResults,
    elements: Vec<PathElement<'a>>,
    stubs: Vec<(StubResult, &'a Stub)>,
    gaps: Vec<SolvedGap>,
    /// Cuts that couldn't be solved, and why the first couldn't.
    missed: usize,
    first_miss: Option<&'a ImpedanceError>,
    /// Length of missed cuts that the next one has to stand for (metres).
    missed_length_m: f64,
}

impl<'a> Joined<'a> {
    /// `segments` and `lumped` can be the first ones only.
    pub fn new(
        plan: &'a TracePlan,
        segments: &'a [Result<SolvedSegment, ImpedanceError>],
        lumped: &'a [Result<SolvedLumped, ImpedanceError>],
    ) -> Result<Self, ImpedanceError> {
        let mut joined = Self {
            is_differential: plan.is_differential(),
            results: TraceProfileResults {
                net_names: plan.net_names.clone(),
                coverage: plan.coverage.clone(),
                is_differential: plan.is_differential(),
                target_z0_ohms: plan.port_ohms,
                total_length_m: plan.total_length_m,
                samples: Vec::new(),
                via_jumps: Vec::new(),
                via_fields: Vec::new(),
                stubs: Vec::new(),
                plane_gaps: Vec::new(),
                f_max_hz: plan.features.setup.config.f_max_hz,
                freqs_hz: Vec::new(),
                s11: Vec::new(),
                s21: Vec::new(),
                tdr: TdrProfile::default(),
                tdr_by_time_ps: Vec::new(),
                tdr_by_distance_mm: Vec::new(),
                caveats: plan.caveats.clone(),
            },
            elements: Vec::new(),
            stubs: Vec::new(),
            gaps: Vec::new(),
            missed: 0,
            first_miss: None,
            missed_length_m: 0.0,
        };
        for (segment, solved) in plan.segments.iter().zip(segments) {
            match (segment, solved) {
                (TraceSegment::CrossSection(cut), Ok(SolvedSegment::CrossSection(solved))) => joined.add_cut(cut, solved),
                (TraceSegment::CrossSection(cut), Err(why)) => joined.miss_cut(cut, why),
                (TraceSegment::ViaJump(via), Ok(SolvedSegment::ViaJump(solved))) => joined.add_via(via, solved),
                (TraceSegment::ViaJump(_), Err(why)) => return Err(ImpedanceError::Via25d(why.to_string())),
                (_, Ok(_)) => return Err(ImpedanceError::WrongPieces("a cross-section and a via are swapped".into())),
            }
        }
        for (lumped, solved) in plan.lumped.iter().zip(lumped) {
            joined.add_lumped(&plan.features.plane_gaps, lumped, solved)?;
        }
        Ok(joined)
    }

    fn add_cut(&mut self, cut: &CrossSectionPlan, solved: &CachedSliceImpedance) {
        // Stubs and gaps can still change its length
        self.elements.push(PathElement::Cut { sample: self.results.samples.len(), length_m: 0.0 });
        self.results.samples.push(SliceResult {
            distance_m: cut.distance_m,
            pos: cut.pos,
            cut_dir: cut.cut_dir,
            layer: cut.layer,
            z0_ohms: solved.z0_ohms,
            z_diff_ohms: solved.z_diff_ohms,
            z_common_ohms: solved.z_common_ohms,
            eps_eff: solved.eps_eff,
            vp_m_s: C0_SI / solved.eps_eff.sqrt(),
            trace_width_m: cut.trace_width_m,
            pair_gap_m: cut.pair_gap_m,
            half_width_m: cut.half_width_m,
            borrowed_ground: cut.borrowed_ground.clone(),
            length_m: cut.length_m() + std::mem::take(&mut self.missed_length_m),
        });
    }

    /// The cut next to it stands for its length.
    fn miss_cut(&mut self, cut: &CrossSectionPlan, why: &'a ImpedanceError) {
        self.missed += 1;
        self.first_miss.get_or_insert(why);
        match self.elements.last() {
            Some(PathElement::Cut { sample, .. }) => self.results.samples[*sample].length_m += cut.length_m(),
            _ => self.missed_length_m += cut.length_m(),
        }
    }

    fn add_via(&mut self, plan: &ViaJumpPlan, solved: &'a SolvedVia) {
        let (via, network, pair_coupling_f) = (&solved.model.via, &solved.network, solved.pair_coupling_f);
        self.results.via_jumps.push(ViaJumpResult {
            distance_m: plan.distance_m,
            length_m: plan.length_m,
            center: plan.center,
            entry_layer: plan.entry_layer,
            exit_layer: plan.exit_layer,
            drill_diameter_m: plan.drill_diameter_m,
            pad_diameter_m: plan.pad_diameter_m,
            pads: plan.layers.iter().filter_map(|layer| Some((layer.layer, layer.pad_diameter_m?))).collect(),
            antipad_diameter_m: via.antipad_diameter_m,
            return_via_count: plan.return_vias.len(),
            barrels: plan.barrels.clone(),
            return_vias: plan.return_vias.clone(),
            zone_radius_m: plan.zone_radius_m,
            parts: parts_of_jump(plan, solved),
            core_z_ohms: network.core_z_ohms,
            z0_ohms: solved.z0_ohms(),
            via_pitch_m: plan.via_pitch_m,
            pair_coupling_f,
        });
        self.results.via_fields.push(solved.fields.clone());
        let [before, after] = pair_coupling_f.map(|farads| PathElement::Coupling { farads });
        self.elements.push(before);
        self.elements.push(PathElement::Via {
            is_upwards: plan.entry_layer > plan.exit_layer,
            network,
            length_m: plan.length_m,
        });
        self.elements.push(after);
        for caveat in &solved.caveats {
            if !self.results.caveats.contains(caveat) {
                self.results.caveats.push(caveat.clone());
            }
        }
    }

    fn add_lumped(
        &mut self,
        gaps: &[PlaneGap],
        lumped: &LumpedPlan,
        solved: &'a Result<SolvedLumped, ImpedanceError>,
    ) -> Result<(), ImpedanceError> {
        let distance_m = lumped.range_m[0];
        match (lumped.kind, solved) {
            (_, Ok(SolvedLumped(SolvedPart::LeftOut))) => {}
            // Such as the end of a trace inside a pad
            (LumpedKind::Pad | LumpedKind::Branch, Ok(SolvedLumped(SolvedPart::Stub(stub)))) if stub.capacitance_f() <= 0.0 => {}
            (LumpedKind::Pad | LumpedKind::Branch, Ok(SolvedLumped(SolvedPart::Stub(stub)))) => {
                let result = StubResult {
                    net: lumped.net.clone(),
                    at: lumped.at,
                    layer: lumped.layer,
                    distance_m,
                    length_m: stub.length_m(),
                    capacitance_f: stub.capacitance_f(),
                };
                self.stubs.push((result, stub));
            }
            (LumpedKind::Pad | LumpedKind::Branch, Err(why)) => self.results.caveats.push(format!(
                "What hangs off '{}' at {:.1} mm couldn't be solved, and is left out: {why}",
                lumped.net,
                distance_m * 1e3
            )),
            (LumpedKind::PlaneGap, Ok(SolvedLumped(SolvedPart::Gap { plain, detour, ground_vias }))) => {
                let foreign = || ImpedanceError::WrongPieces("a gap isn't one of this trace".into());
                let gap = gaps.get(lumped.index).ok_or_else(foreign)?;
                let plain_h_per_m = plain.primary_z_ohms() / plain.vp_m_s;
                let length_m = gap.range_m[1] - gap.range_m[0];
                // The cut over it. There is none if it is inside the antipad of a via
                let over = self.results.samples.iter().find(|s| (gap.range_m[0]..gap.range_m[1]).contains(&s.distance_m));
                let cut = over.unwrap_or(plain);
                let c_f_per_m = 1.0 / (cut.primary_z_ohms() * cut.vp_m_s);
                let result = PlaneGapResult {
                    layer: gap.layer,
                    range_m: gap.range_m,
                    at: gap.at,
                    z0_ohms: ((plain_h_per_m + detour.inductance_h / length_m) / c_f_per_m).sqrt(),
                    inductance_h: detour.inductance_h,
                    ground_vias: ground_vias.clone(),
                    cells: gap.cells.clone(),
                    cell_m: gap.side_m,
                };
                self.gaps.push(SolvedGap { result, detour: *detour, plain_h_per_m });
            }
            (LumpedKind::PlaneGap, Err(why)) => self.results.caveats.push(format!(
                "The way of the return current round the gap in the plane at {:.1} mm couldn't be solved, and is left \
                 out: {why}",
                0.5 * (lumped.range_m[0] + lumped.range_m[1]) * 1e3
            )),
            _ => return Err(ImpedanceError::WrongPieces("a gap is swapped with a pad or a branch".into())),
        }
        Ok(())
    }

    /// Puts the detours round the gaps into the lengths of trace over them.
    fn place_gaps(&self, elements: Vec<PathElement<'a>>) -> Vec<PathElement<'a>> {
        let mut out = Vec::with_capacity(elements.len());
        let mut start_m = 0.0;
        for element in elements {
            let PathElement::Cut { sample, length_m } = element else {
                if let PathElement::Via { length_m, .. } = &element {
                    start_m += length_m;
                }
                out.push(element);
                continue;
            };
            let end_m = start_m + length_m;
            let mut at_m = start_m;
            let cut = &self.results.samples[sample];
            for gap in &self.gaps {
                let [from, to] = gap.result.range_m.map(|m| m.clamp(at_m, end_m));
                if to - from <= 1.0e-9 {
                    continue;
                }
                out.push(PathElement::Cut { sample, length_m: from - at_m });
                out.push(PathElement::OverGap {
                    length_m: to - from,
                    line: [gap.plain_h_per_m, 1.0 / (cut.primary_z_ohms() * cut.vp_m_s)],
                    detour: gap.detour,
                    share: (to - from) / (gap.result.range_m[1] - gap.result.range_m[0]),
                });
                at_m = to;
            }
            out.push(PathElement::Cut { sample, length_m: end_m - at_m });
            start_m = end_m;
        }
        out
    }

    /// The elements in the order of the path, with each stub in its place.
    fn place_stubs(&mut self) -> (Vec<PathElement<'a>>, Vec<StubResult>) {
        let share = if self.is_differential { 0.25 } else { 1.0 };
        self.stubs.sort_by(|a, b| a.0.distance_m.total_cmp(&b.0.distance_m));
        let mut stubs = std::mem::take(&mut self.stubs).into_iter().peekable();
        let (mut out, mut results, mut start_m) = (Vec::new(), Vec::new(), 0.0);
        for element in std::mem::take(&mut self.elements) {
            let mut place = |out: &mut Vec<PathElement<'a>>, (result, stub): (StubResult, &'a Stub)| {
                results.push(result);
                out.push(PathElement::Stub { stub, share });
            };
            match element {
                PathElement::Cut { sample, .. } => {
                    let end_m = start_m + self.results.samples[sample].length_m;
                    while let Some(next) = stubs.next_if(|(stub, _)| stub.distance_m <= end_m) {
                        let at_m = next.0.distance_m.max(start_m);
                        out.push(PathElement::Cut { sample, length_m: at_m - start_m });
                        place(&mut out, next);
                        start_m = at_m;
                    }
                    out.push(PathElement::Cut { sample, length_m: end_m - start_m });
                    start_m = end_m;
                }
                via => {
                    if let PathElement::Via { length_m, .. } = &via {
                        start_m += length_m;
                    }
                    out.push(via);
                }
            }
        }
        // Rounding can put one just past the end
        for (result, stub) in stubs {
            results.push(result);
            out.push(PathElement::Stub { stub, share });
        }
        (out, results)
    }

    /// The results of what is there. The cuts over a gap have the impedance without the detour if the gap is missing.
    /// The TDR and the S-parameters need the whole path, so they are empty, and so are the caveats and stubs.
    pub fn partial(mut self) -> TraceProfileResults {
        self.gaps.sort_by(|a, b| a.result.range_m[0].total_cmp(&b.result.range_m[0]));
        let plane_gaps = self.gaps.into_iter().map(|gap| gap.result).collect();
        TraceProfileResults { plane_gaps, caveats: Vec::new(), ..self.results }
    }

    /// The elements of the whole path in their places, and the stubs among them.
    fn elements(&mut self) -> (Vec<PathElement<'a>>, Vec<StubResult>) {
        let (elements, stubs) = self.place_stubs();
        self.gaps.sort_by(|a, b| a.result.range_m[0].total_cmp(&b.result.range_m[0]));
        (self.place_gaps(elements), stubs)
    }

    /// All of the results.
    pub fn finish(mut self) -> Result<TraceProfileResults, ImpedanceError> {
        if let Some(why) = self.first_miss {
            let n_solved = self.results.samples.len();
            let Some(last) = self.results.samples.last_mut() else {
                return Err(ImpedanceError::Electrostatic(why.to_string()));
            };
            last.length_m += self.missed_length_m;
            self.results.caveats.push(missed_caveat(self.missed, n_solved, why));
        }
        let (elements, stubs) = self.elements();
        let plane_gaps = self.gaps.into_iter().map(|gap| gap.result).collect();
        let mut results = TraceProfileResults { stubs, plane_gaps, ..self.results };
        // First, as it is about numbers that are off
        results.caveats.splice(..0, borrowed_caveat(&results));
        Ok(synthesize(&elements, results))
    }
}

/// What the model of a via is a cascade of, from the entry to the exit. The model itself goes from the top down.
fn parts_of_jump(plan: &ViaJumpPlan, solved: &SolvedVia) -> Vec<ViaPart> {
    let mut parts = solved.network.via_parts(&solved.model.via);
    if plan.entry_layer > plan.exit_layer {
        parts.reverse();
    }
    let [before, after] = solved.pair_coupling_f.map(|farads| (farads > 0.0).then_some(farads));
    let coupling = |farads: f64, layer: usize| {
        ViaPart { kind: ViaPartKind::Coupling { farads }, layer, length_m: 0.0, z_m: None }
    };
    let before = before.map(|farads| coupling(farads, plan.entry_layer));
    before.into_iter().chain(parts).chain(after.map(|farads| coupling(farads, plan.exit_layer))).collect()
}

fn borrowed_caveat(results: &TraceProfileResults) -> Option<String> {
    let borrowed = results.borrowed_grounds();
    let mut nets: Vec<&str> = borrowed.iter().flat_map(|stretch| &stretch.nets).map(String::as_str).collect();
    nets.sort_unstable();
    nets.dedup();
    let place = |stretch: &BorrowedGround| {
        let [from, to] = stretch.range_m.map(|m| m * 1e3);
        format!("from {from:.1} to {to:.1} mm")
    };
    let places: Vec<String> = borrowed.iter().map(place).collect();
    (!borrowed.is_empty()).then(|| {
        format!(
            "'{}' has no ground above or below it {}. The impedance there is that to {} beside it, which reads too low: \
             by 15 to 25 % in 3D simulations. For one trace of a pair, profile the pair instead.",
            results.net_names.join("' and '"),
            places.join(" and "),
            nets.join(" and ")
        )
    })
}

/// One element in the full-board trace + via ABCD cascade.
#[derive(Clone)]
enum PathElement<'a> {
    /// Some length (metres) of one of the samples.
    Cut { sample: usize, length_m: f64 },
    /// Some length of a sample over a gap in the plane.
    OverGap {
        length_m: f64,
        /// Inductance over a plane without the gap, and capacitance over the gap (henries and farads per metre).
        line: [f64; 2],
        detour: Detour,
        /// How much of the detour is in this length.
        share: f64,
    },
    /// Capacitance between the traces of a pair.
    Coupling { farads: f64 },
    Stub {
        stub: &'a Stub,
        /// How much of its admittance the line sees.
        share: f64,
    },
    Via {
        network: &'a ViaNetworkModel,
        length_m: f64,
        /// The trace enters at the end of `network`, which goes from the top down.
        is_upwards: bool,
    },
}

impl PathElement<'_> {
    fn abcd(&self, samples: &[SliceResult], freq_hz: f64) -> Abcd {
        match self {
            Self::Cut { sample, length_m } => {
                let s = &samples[*sample];
                Abcd::tline(s.primary_z_ohms(), s.vp_m_s, *length_m, freq_hz)
            }
            Self::OverGap { length_m, line: [l, c], detour, share } => {
                const STEP_M: f64 = 0.2e-3;
                let count = (length_m / STEP_M).ceil().max(1.0);
                let half = Abcd::tline((l / c).sqrt(), 1.0 / (l * c).sqrt(), 0.5 * length_m / count, freq_hz);
                let series = Abcd::series_z(detour.impedance(freq_hz) * (share / count));
                let step = half * series * half;
                (1..count as usize).fold(step, |all, _| all * step)
            }
            Self::Coupling { farads } => Abcd::shunt_c(*farads, freq_hz),
            Self::Stub { stub, share } => {
                Abcd::series_l(-stub.less_inductance_h, freq_hz) * Abcd::shunt_y(stub.admittance(freq_hz) * *share)
            }
            Self::Via { network, is_upwards, .. } => {
                let down = network.via_only_abcd(freq_hz);
                if *is_upwards { Abcd { a: down.d, d: down.a, ..down } } else { down }
            }
        }
    }

    /// `None` for what has no length along the path.
    fn tdr_section(&self, samples: &[SliceResult]) -> Option<TdrSection> {
        match self {
            Self::Cut { sample, length_m } => Some(TdrSection::new("trace", *length_m, samples[*sample].vp_m_s)),
            Self::OverGap { length_m, line: [l, c], detour, share } => {
                let l_all = l + detour.inductance_h * share / length_m;
                Some(TdrSection::new("trace", *length_m, 1.0 / (l_all * c).sqrt()))
            }
            Self::Stub { .. } | Self::Coupling { .. } => None,
            Self::Via { network, length_m, .. } => {
                Some(TdrSection::new("via", *length_m, C0_SI / network.core_er.sqrt()))
            }
        }
    }
}

/// Step of the S-parameters (Hz). That of the pulse is about ten times as coarse, and misses the notch of a branch.
const SPARAM_STEP_HZ: f64 = 50.0e6;

/// Fills in what a pulse sees of the whole path.
fn synthesize(
    elements: &[PathElement<'_>],
    results: TraceProfileResults,
) -> TraceProfileResults {
    let TraceProfileResults { is_differential, target_z0_ohms, f_max_hz, .. } = results;
    let tdr_sections: Vec<TdrSection> = elements.iter().filter_map(|el| el.tdr_section(&results.samples)).collect();
    let round_trip_s: f64 = tdr_sections
        .iter()
        .map(|s| 2.0 * s.length_m / s.velocity_m_s)
        .sum();
    let sparams_at = |f: f64| {
        let abcds = elements.iter().map(|el| el.abcd(&results.samples, f));
        abcds.fold(Abcd::IDENTITY, |all, abcd| all * abcd).to_sparams(target_z0_ohms)
    };
    let min_duration_s = (round_trip_s + 0.6e-9).max(1.2e-9);
    let response = PulseResponse::new(sparams_at, is_differential, f_max_hz, min_duration_s);
    let count = (f_max_hz / SPARAM_STEP_HZ * (1.0 + 1.0e-9)) as usize;
    let freqs_hz: Vec<f64> = (1..=count).map(|i| i as f64 * SPARAM_STEP_HZ).collect();
    let (s11, s21) = freqs_hz.iter().map(|&f| sparams_at(f)).unzip();
    let tdr = TdrProfile::new(
        &response.incident,
        &response.reflected,
        response.dt_s,
        response.pulse_delay_s,
        target_z0_ohms,
        &tdr_sections,
    );

    let t_end_ps = round_trip_s * 1e12 + 80.0;
    let tdr_by_time_ps: Vec<[f64; 2]> = tdr
        .samples()
        .map(|(t, z)| [t * 1e12, z])
        .filter(|p| (-40.0..=t_end_ps).contains(&p[0]))
        .collect();
    let tdr_by_distance_mm: Vec<[f64; 2]> = tdr_by_time_ps
        .iter()
        .filter(|p| p[0] >= 0.0)
        .map(|&[tp, z]| [tdr_distance_m(&tdr_sections, tp * 1e-12) * 1e3, z])
        .collect();

    TraceProfileResults {
        freqs_hz,
        s11,
        s21,
        tdr,
        tdr_by_time_ps,
        tdr_by_distance_mm,
        ..results
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use pcb_import::{CopperFeature, PcbBoard};

    use crate::{
        ProfileConfig, SectionPart, SliceCache, TraceSection, analyze_trace_single_ended,
    };

    fn is_near(value: f64, expected: f64, tolerance: f64) -> bool {
        (value - expected).abs() <= tolerance
    }

    type Solved = (Vec<Result<SolvedSegment, ImpedanceError>>, Vec<Result<SolvedLumped, ImpedanceError>>);

    fn solve(plan: &TracePlan) -> Solved {
        let mut cache = SliceCache::new();
        let segments = plan.segments.iter().map(|segment| plan.solve_segment(segment, &mut cache)).collect();
        let lumped = plan.lumped.iter().map(|lumped| plan.solve_lumped(lumped, &mut cache)).collect();
        (segments, lumped)
    }

    /// The pieces can be solved in any order and changed. Here the gap goes away, or the via gets another drill.
    #[test]
    fn the_parts_of_a_via_are_in_the_order_of_the_signal() {
        let board = PcbBoard::demo_4layer_single_ended();
        let results = analyze_trace_single_ended(&board, "SIG1", &ProfileConfig::default()).unwrap();
        let via = &results.via_jumps[0];
        assert_eq!(results.via_fields.len(), 1);
        assert!(results.via_fields[0].len() >= 2, "from the side and from above");

        let of_layer = |part: &ViaPart| part.layer;
        let layers: Vec<usize> = via.parts.iter().map(of_layer).collect();
        assert!(layers.is_sorted(), "it goes down: {layers:?}");
        assert!(matches!(via.parts[0].kind, ViaPartKind::Pad { .. }));
        assert!(matches!(via.parts.last().unwrap().kind, ViaPartKind::Pad { .. }));
        let is_bend = |part: &&ViaPart| matches!(part.kind, ViaPartKind::Bend { .. });
        let bends: Vec<usize> = via.parts.iter().filter(is_bend).map(of_layer).collect();
        assert_eq!(bends, [via.entry_layer, via.exit_layer]);

        // The dielectrics between the two traces, without the planes between them
        let height_m: f64 = via.parts.iter().map(|part| part.length_m).sum();
        assert!(height_m > 0.9 * via.length_m && height_m <= via.length_m, "{height_m} of {}", via.length_m);

        // The heights that the pads stand for leave nothing out
        let pads = via.parts.iter().filter(|part| matches!(part.kind, ViaPartKind::Pad { .. }));
        let bins: Vec<[f64; 2]> = pads.filter_map(|part| part.z_m).collect();
        assert_eq!(bins[0][1], f64::INFINITY);
        assert!(bins.windows(2).all(|pair| pair[0][0] >= pair[1][1]));
    }

    #[test]
    fn one_piece_can_be_replaced_before_the_cascade() {
        let config = ProfileConfig::with_step(2.0e-3);
        let board = PcbBoard::demo_4layer_single_ended();
        let plan = TracePlan::single_ended(Arc::new(board.clone()), "SIG1", &config).unwrap();
        let (mut segments, mut lumped) = solve(&plan);
        let whole = plan.cascade(&segments, &lumped).unwrap();
        let expected = crate::analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        assert_eq!((&whole.tdr, &whole.s21), (&expected.tdr, &expected.s21));
        assert_eq!((&whole.plane_gaps, &whole.caveats), (&expected.plane_gaps, &expected.caveats));

        let highest = |res: &TraceProfileResults| res.tdr_by_distance_mm.iter().map(|p| p[1]).fold(0.0, f64::max);
        lumped[0] = Ok(SolvedLumped::LEFT_OUT);
        let no_detour = plan.cascade(&segments, &lumped).unwrap();
        assert!(no_detour.plane_gaps.is_empty() && highest(&no_detour) < highest(&whole) - 3.0);

        let good = segments.iter().find_map(|s| match s {
            Ok(SolvedSegment::CrossSection(cut)) => Some(*cut),
            _ => None,
        });
        for solved in &mut segments {
            if let Ok(SolvedSegment::CrossSection(cut)) = solved {
                *cut = good.unwrap();
            }
        }
        assert!(highest(&plan.cascade(&segments, &lumped).unwrap()) < 55.0);

        let via = plan.via_jumps().next().unwrap();
        let mut model = via.model.clone();
        model.via.drill_diameter_m *= 0.5;
        let z = |model| plan.solve_via(via, model).unwrap().z0_ohms();
        assert!(z(&model) > z(&via.model) + 2.0);
    }

    #[test]
    fn every_piece_needs_its_own_result() {
        let config = ProfileConfig::with_step(2.0e-3);
        let board = Arc::new(PcbBoard::demo_4layer_single_ended());
        let plan = TracePlan::single_ended(board, "SIG1", &config).unwrap();
        let (mut segments, lumped) = solve(&plan);
        let via = plan.segments.iter().position(|s| matches!(s, TraceSegment::ViaJump(_))).unwrap();
        let expected_m = plan.cascade(&segments, &lumped).unwrap().samples.iter().map(|s| s.length_m).sum::<f64>();

        // The next cut stands for the first
        let first = std::mem::replace(&mut segments[0], Err(ImpedanceError::Electrostatic("missing".into())));
        let without = plan.cascade(&segments, &lumped).unwrap();
        assert!(is_near(without.samples.iter().map(|s| s.length_m).sum(), expected_m, 1e-12));
        assert!(without.caveats.last().unwrap().starts_with("1 of "), "{:?}", without.caveats);
        segments[0] = first;

        segments.swap(0, via);
        assert!(matches!(plan.cascade(&segments, &lumped), Err(ImpedanceError::WrongPieces(_))));
        segments.swap(0, via);
        assert!(matches!(plan.cascade(&segments[1..], &lumped), Err(ImpedanceError::WrongPieces(_))));
    }

    /// A gap of 0.3 mm behind the via, shorter than the step between cuts, is found where it is, and is a section
    /// of its own.
    #[test]
    fn a_short_gap_behind_a_via_is_in_its_place() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        for layer in board.layers.iter_mut().filter(|layer| layer.stackup_row == 4) {
            layer.features.push(CopperFeature::clear_rect([15.1e-3, 0.0], [15.4e-3, 4.0e-3]));
        }
        let plan = TracePlan::single_ended(Arc::new(board), "SIG1", &ProfileConfig::default()).unwrap();
        let (segments, lumped) = solve(&plan);
        let mut joined = Joined::new(&plan, &segments, &lumped).unwrap();
        let gap = joined.gaps.iter().find(|gap| gap.result.layer == 4).unwrap().result.clone();
        let mut start_m = 0.0;
        let mut found = Vec::new();
        for element in joined.elements().0 {
            let length_m = match element {
                PathElement::Cut { length_m, .. } | PathElement::Via { length_m, .. } => length_m,
                PathElement::OverGap { length_m, .. } => {
                    found.push(start_m);
                    length_m
                }
                PathElement::Stub { .. } | PathElement::Coupling { .. } => 0.0,
            };
            start_m += length_m;
        }
        assert!(found.iter().any(|&m| is_near(m, gap.range_m[0], 1e-6)), "{found:?} {gap:?}");

        let results = plan.cascade(&segments, &lumped).unwrap();
        let over: Vec<TraceSection> = results.sections().into_iter().filter(|part| part.gap.is_some()).collect();
        let [_, short] = &over[..] else { panic!("{over:?}") };
        assert!(is_near(short.start_m, gap.range_m[0], 0.05e-3) && is_near(short.length_m, 0.3e-3, 0.1e-3), "{short:?}");
        let SectionPart::Trace(samples) = &short.part else { panic!("{short:?}") };
        // The detour comes on top of the cut
        assert_eq!(short.z_max_ohms, gap.z0_ohms);
        assert!(gap.z0_ohms > 1.1 * results.samples[samples.start].primary_z_ohms(), "{gap:?}");
    }
}
