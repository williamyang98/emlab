//! What each size of a via does: how far a small change of it moves the parts of the circuit, and where the TDR shows
//! that. For tuning a via by hand, or with a script of your own.
//!
//! @design(analysis/via_tuning#tuning-by-hand)

use job_pool::{Job, JobContext, JobError, JobHandle, submit};
use rf_math::tdr_step_impedance;
use serde::{Deserialize, Serialize};
use via_design::{KnownFeeds, ViaConfig, ViaOptimiseSpec, ViaSearchParam, s11_limit_ghz};

use crate::{
    cascade::{CascadeElement, PulseResponse, ViaNetworkModel},
    circuit::{ViaPart, ViaPartKind},
    config::Via25dConfig,
    results::Via25dResults,
    runner::run_sync,
};

/// What the sizes of one via do, see [`measure_effects`].
#[derive(Clone, Debug)]
pub struct ViaEffects {
    /// The via as it is.
    pub results: Via25dResults,
    /// Round-trip times between the ports, clear of the spikes where the signal enters and leaves the board. Those of
    /// all curves here.
    pub time_s: Vec<f64>,
    /// TDR of the via as it is.
    pub z_ohms: Vec<f64>,
    pub sizes: Vec<SizeEffect>,
    /// Sizes that have no room to change, and why.
    pub not_measured: Vec<(ViaSearchParam, String)>,
    /// Where each part of [`ViaNetworkModel::circuit`] shows: how the TDR changes if only the value of that part grows,
    /// by the same step as the sizes.
    pub parts: Vec<TdrChange>,
}

/// What changes when one size does and all others stay ([`ViaConfig::with_size`]). Traces with an automatic width are
/// fitted again when the height of a dielectric changes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SizeEffect {
    pub param: ViaSearchParam,
    pub before_m: f64,
    /// Larger than before, unless there is only room for a smaller one.
    pub after_m: f64,
    /// Where the TDR changes most. A long stub rings, so the curve then goes both up and down: see all of it.
    pub peak: TdrChange,
    /// Change of the TDR at each time of [`ViaEffects::time_s`].
    pub tdr_ohms: Vec<f64>,
    /// Worst `|S11|` up to [`s11_limit_ghz`] of the via as it was, before and after.
    pub worst_s11_db: [f64; 2],
    /// The parts of the circuit that it moves. The one that changes the TDR most is first.
    pub parts: Vec<PartEffect>,
}

/// A part of the circuit that a size moves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartEffect {
    /// Its place in [`ViaNetworkModel::circuit`].
    pub index: usize,
    pub before: ViaPart,
    pub after: ViaPart,
    /// Where the TDR changes most if only this part does.
    pub peak: TdrChange,
}

/// Parts that change the TDR by less than this are left out, as each size changes the mesh of all others a little.
const MIN_PART_OHMS: f64 = 0.01;

/// The largest change of a TDR curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TdrChange {
    /// Positive where the impedance rises.
    pub ohms: f64,
    pub time_s: f64,
    pub place: TdrPlace,
}

/// The part of a TDR curve that a time is in. The curve shows a part of the via later than it is, as the edge of the
/// test pulse is about as long as the via.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TdrPlace {
    EntryTrace,
    ViaStart,
    ViaMiddle,
    ViaEnd,
    ExitTrace,
}

/// The times that a TDR is compared at.
struct Window {
    /// Of the samples between the ports.
    samples: std::ops::Range<usize>,
    time_s: Vec<f64>,
    /// Where the via starts and ends on the path.
    via_s: [f64; 2],
    edge_sigma_s: f64,
    /// How long the solver's record is, so that others are the same.
    duration_s: f64,
}

impl Window {
    fn new(results: &Via25dResults) -> Result<Self, String> {
        let (via, tdr) = (&results.config.via, &results.tdr);
        let [_, start, .., end, exit_port] = tdr.transitions.as_slice() else {
            return Err("the TDR of this via has no sections".to_owned());
        };
        let margin_s = via.tdr_margin_s(&tdr.transitions);
        let time_s = &tdr.profile.time_s;
        let first = time_s.partition_point(|&t| t < margin_s);
        let last = time_s.partition_point(|&t| t <= exit_port.round_trip_s - margin_s);
        if first >= last {
            return Err("the traces are too short to see the via in the TDR".to_owned());
        }
        // Half a sample less, so that rounding can't make the next record one longer
        let dt_s = time_s[1] - time_s[0];
        Ok(Self {
            duration_s: (time_s.len() as f64 - 0.5) * dt_s,
            samples: first..last,
            time_s: time_s[first..last].to_vec(),
            via_s: [start.round_trip_s, end.round_trip_s],
            edge_sigma_s: via.tdr_edge_sigma_s(),
        })
    }

    fn place(&self, time_s: f64) -> TdrPlace {
        let [start, end] = self.via_s;
        match (time_s - start) / (end - start) {
            _ if time_s < start => TdrPlace::EntryTrace,
            // What the end of the via does still shows for the length of the edge
            _ if time_s > end + self.edge_sigma_s => TdrPlace::ExitTrace,
            along if along < 1.0 / 3.0 => TdrPlace::ViaStart,
            along if along < 2.0 / 3.0 => TdrPlace::ViaMiddle,
            _ => TdrPlace::ViaEnd,
        }
    }

    fn peak(&self, change_ohms: &[f64]) -> TdrChange {
        let finite = self.time_s.iter().zip(change_ohms).filter(|(_, ohms)| ohms.is_finite());
        let largest = finite.max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()));
        let (&time_s, &ohms) = largest.unwrap_or((&self.via_s[0], &0.0));
        TdrChange { ohms, time_s, place: self.place(time_s) }
    }
}

impl TdrPlace {
    /// Such as "at the start of the via".
    pub fn label(self) -> &'static str {
        match self {
            Self::EntryTrace => "along the in trace",
            Self::ViaStart => "at the start of the via",
            Self::ViaMiddle => "in the middle of the via",
            Self::ViaEnd => "at the end of the via",
            Self::ExitTrace => "after the via",
        }
    }
}

/// `element` with its impedance, capacitance or inductance times `by`.
fn scaled(mut element: CascadeElement, by: f64) -> CascadeElement {
    match &mut element {
        CascadeElement::BarrelLine { z0_ohms: value, .. }
        | CascadeElement::ParallelPlateBarrel { z0_ohms: value, .. }
        | CascadeElement::ShuntCap { capacitance_f: value, .. }
        | CascadeElement::SeriesInd { inductance_h: value } => *value *= by,
    }
    element
}

impl ViaNetworkModel {
    /// This circuit with the value of each part times `by`, for [`Self::with_part_of`].
    fn with_all_scaled(&self, by: f64) -> Self {
        let mut all = self.clone();
        all.entry_feed.z0_ohms *= by;
        all.exit_feed.z0_ohms *= by;
        for element in &mut all.main_path {
            *element = scaled(element.clone(), by);
        }
        // The value of a stub is its capacitance, which its lines have more of if their impedance is lower
        for element in all.top_stub.iter_mut().chain(&mut all.bottom_stub).flat_map(|stub| &mut stub.elements) {
            let is_capacitor = matches!(element, CascadeElement::ShuntCap { .. });
            *element = scaled(element.clone(), if is_capacitor { by } else { 1.0 / by });
        }
        all
    }

    /// This circuit with one part of `other`, by its place in [`Self::circuit`]. Both have the same kinds of parts.
    fn with_part_of(&self, other: &Self, index: usize) -> Self {
        let mut mixed = self.clone();
        let path = 1 + usize::from(self.top_stub.is_some());
        let after_path = path + self.main_path.len();
        match index {
            0 => mixed.entry_feed = other.entry_feed,
            i if i < path => mixed.top_stub.clone_from(&other.top_stub),
            i if i < after_path => mixed.main_path[i - path] = other.main_path[i - path].clone(),
            i if i == after_path && self.bottom_stub.is_some() => mixed.bottom_stub.clone_from(&other.bottom_stub),
            _ => mixed.exit_feed = other.exit_feed,
        }
        mixed
    }

    /// The TDR in `window`, of a circuit that belongs to no via.
    fn tdr_in(&self, via: &ViaConfig, window: &Window) -> Vec<f64> {
        let sparams_at = |f: f64| self.sparams_at(f);
        let pulse = PulseResponse::new(sparams_at, self.is_differential, via.f_max_hz, window.duration_s);
        let (_, z_ohms) = tdr_step_impedance(&pulse.incident, &pulse.reflected, self.port_ohms);
        z_ohms[window.samples.clone()].to_vec()
    }
}

/// The sizes that [`measure_effects`] knows for `via`: all that the optimiser can tune.
pub fn sizes_with_effects(via: &ViaConfig) -> Vec<ViaSearchParam> {
    let params = ViaOptimiseSpec::feed_params(via).into_iter().chain(ViaOptimiseSpec::body_params(via));
    params.map(|(param, _)| param).collect()
}

/// Solves the via once as it is and once for each of `sizes`, which is then larger by the fraction `step`. A size
/// without room for that gets smaller instead, or goes as far as there is room.
///
/// Each solve takes a part of a second on the CPU, on this thread.
pub fn measure_effects(config: &Via25dConfig, sizes: &[ViaSearchParam], step: f64) -> Result<ViaEffects, String> {
    measure_effects_until(config, sizes, step, &JobContext::default())
}

/// [`measure_effects`], which gives up between two sizes if `context` is stopped.
fn measure_effects_until(
    config: &Via25dConfig,
    sizes: &[ViaSearchParam],
    step: f64,
    context: &JobContext,
) -> Result<ViaEffects, String> {
    if !(step > 0.0 && step <= 0.5) {
        return Err(format!("step must be above 0 and at most 0.5, not {step}"));
    }
    if let Some(param) = sizes.iter().find(|&&param| !ViaOptimiseSpec::can_tune(&config.via, param)) {
        return Err(format!("this via has no {}", param.label(&config.via)));
    }
    let results = run_sync(config)?;
    let window = Window::new(&results)?;
    let z_ohms = results.tdr.profile.z_ohms[window.samples.clone()].to_vec();
    let grown = results.network.with_all_scaled(1.0 + step);
    let where_it_shows = |index: usize| {
        let changed = results.network.with_part_of(&grown, index).tdr_in(&config.via, &window);
        window.peak(&changed.iter().zip(&z_ohms).map(|(z, was)| z - was).collect::<Vec<_>>())
    };
    let parts = (0..results.circuit().len()).map(where_it_shows).collect();
    let mut effects = ViaEffects {
        time_s: window.time_s.clone(),
        z_ohms,
        sizes: Vec::new(),
        not_measured: Vec::new(),
        parts,
        results,
    };
    for &param in sizes {
        context.check_stop().map_err(|_| "it was stopped".to_owned())?;
        match effect_of(&effects, &window, param, step) {
            Ok(effect) => effects.sizes.push(effect),
            Err(why) => effects.not_measured.push((param, why)),
        }
    }
    Ok(effects)
}

/// What a [`ViaEffects`] says about each part of the circuit, without the results.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartGuide {
    /// See [`ViaEffects::sizes`].
    sizes: Vec<SizeEffect>,
    /// See [`ViaEffects::parts`].
    parts: Vec<TdrChange>,
}

impl PartGuide {
    /// The sizes that move the part `index` of the circuit. The one that changes the TDR most through it is first.
    pub fn movers(&self, index: usize) -> Vec<(&SizeEffect, &PartEffect)> {
        let of_this = |size| {
            let size: &SizeEffect = size;
            Some((size, size.parts.iter().find(|part| part.index == index)?))
        };
        let mut movers: Vec<_> = self.sizes.iter().filter_map(of_this).collect();
        movers.sort_by(|(_, a), (_, b)| b.peak.ohms.abs().total_cmp(&a.peak.ohms.abs()));
        movers
    }

    /// How the TDR changes if only the value of the part `index` grows by [`GUIDE_STEP`].
    pub fn shows(&self, index: usize) -> Option<&TdrChange> {
        self.parts.get(index)
    }
}

/// How much larger each size and part is in a [`PartGuide`].
pub const GUIDE_STEP: f64 = 0.1;

/// Measures a [`PartGuide`], as a job.
#[derive(Serialize, Deserialize)]
pub(crate) struct MeasureParts {
    config: Via25dConfig,
    known: KnownFeeds,
}

impl Job for MeasureParts {
    const NAME: &'static str = "measure what the sizes of a via do";
    type Output = PartGuide;
    type Error = String;

    fn run(self, context: &JobContext) -> Result<PartGuide, JobError<String>> {
        let via = &self.config.via;
        let mut sizes = sizes_with_effects(via);
        // A layer without a size of its own has that of all others, which moves the same part as much
        sizes.retain(|size| match *size {
            ViaSearchParam::LayerPad(layer) => via.has_own_pad_size(layer),
            ViaSearchParam::LayerAntipad(layer) => via.has_own_antipad(layer),
            _ => true,
        });
        let effects = self.known.with(|| measure_effects_until(&self.config, &sizes, GUIDE_STEP, context));
        context.check_stop()?;
        let effects = effects.map_err(JobError::Failed)?;
        Ok(PartGuide { sizes: effects.sizes, parts: effects.parts })
    }
}

/// A [`PartGuide`] that is being measured in the background, which takes about a second. Dropping it stops it.
pub struct RunningPartGuide(JobHandle<MeasureParts>);

impl RunningPartGuide {
    /// `on_done` is called when there is something to [`Self::poll`], for example to request a repaint.
    pub fn start(config: &Via25dConfig, on_done: impl FnOnce() + Send + 'static) -> Self {
        let job = MeasureParts { config: config.clone(), known: KnownFeeds::of(&config.via) };
        Self(submit(job).on_done(on_done))
    }

    /// The guide once it is done, and `None` before and after that. Never blocks.
    pub fn poll(&mut self) -> Option<Result<PartGuide, String>> {
        Some(self.0.try_take()?.map_err(|why| why.to_string()))
    }
}

/// The values to try for a size, best first.
fn changed_values(before_m: f64, (low, high): (f64, f64), step: f64) -> Vec<f64> {
    let [larger, smaller] = [before_m * (1.0 + step), before_m * (1.0 - step)];
    let mut values = Vec::new();
    values.extend((larger <= high).then_some(larger));
    values.extend((smaller >= low).then_some(smaller));
    // Less than a tenth of the step would mostly show the mesh
    let has_room = |m: f64| (m / before_m - 1.0).abs() >= 0.1 * step;
    values.extend([high, low].into_iter().filter(|&m| m > smaller && m < larger && has_room(m)));
    values
}

fn effect_of(base: &ViaEffects, window: &Window, param: ViaSearchParam, step: f64) -> Result<SizeEffect, String> {
    let results = &base.results;
    let via = &results.config.via;
    let before_m = via.param_value(param).ok_or("the via doesn't have it")?;
    let mut why = "there is no room to change it".to_owned();
    for after_m in changed_values(before_m, via.param_bounds(param), step) {
        let config = Via25dConfig { via: via.with_size(param, after_m), ..results.config.clone() };
        match run_sync(&config) {
            Ok(changed) => return Ok(compare(base, window, param, [before_m, after_m], &changed)),
            Err(error) => why = error,
        }
    }
    Err(why)
}

fn compare(
    base: &ViaEffects,
    window: &Window,
    param: ViaSearchParam,
    [before_m, after_m]: [f64; 2],
    changed: &Via25dResults,
) -> SizeEffect {
    let results = &base.results;
    let via = &results.config.via;
    let less_base = |z_ohms: &[f64]| -> Vec<f64> { z_ohms.iter().zip(&base.z_ohms).map(|(z, was)| z - was).collect() };

    // Both start at the same time and have the same step, which only the pulse sets
    let tdr_ohms = less_base(&changed.tdr.profile.z_ohms[window.samples.clone()]);
    let limit_ghz = s11_limit_ghz(via);
    let worst_s11_db = [results, changed].map(|r| r.sparams.worst_s11_db_below(limit_ghz).unwrap_or(f64::NAN));

    let circuits = [results, changed].map(|r| r.network.circuit(&r.config.via));
    let [was, is] = &circuits;
    let moved = was.iter().zip(is).enumerate().filter(|(_, (before, after))| !is_same_part(before, after));
    let mut parts: Vec<PartEffect> = moved
        .map(|(index, (before, after))| {
            let mixed = results.network.with_part_of(&changed.network, index);
            let peak = window.peak(&less_base(&mixed.tdr_in(via, window)));
            PartEffect { index, before: before.clone(), after: after.clone(), peak }
        })
        .filter(|part: &PartEffect| part.peak.ohms.abs() >= MIN_PART_OHMS)
        .collect();
    parts.sort_by(|a, b| b.peak.ohms.abs().total_cmp(&a.peak.ohms.abs()));
    SizeEffect { param, before_m, after_m, peak: window.peak(&tdr_ohms), tdr_ohms, worst_s11_db, parts }
}

/// Whether two parts are the same to a signal.
fn is_same_part(a: &ViaPart, b: &ViaPart) -> bool {
    match (&a.kind, &b.kind) {
        // Not the charge that it was worked out from
        (ViaPartKind::Pad { farads: a, .. }, ViaPartKind::Pad { farads: b, .. }) => a == b,
        (ViaPartKind::Stub { parts: a, .. }, ViaPartKind::Stub { parts: b, .. }) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| is_same_part(a, b))
        }
        (kind_a, kind_b) => kind_a == kind_b && a.length_m == b.length_m,
    }
}

#[cfg(test)]
mod tests {
    use via_design::{FeedEnd, ViaPreset};

    use super::*;

    fn effects_of(preset: ViaPreset, step: f64) -> ViaEffects {
        let config = Via25dConfig::from_preset(preset);
        measure_effects(&config, &sizes_with_effects(&config.via), step).unwrap()
    }

    fn mean(curve: &[f64]) -> f64 {
        curve.iter().sum::<f64>() / curve.len() as f64
    }

    /// Which way each size goes, what it moves and where that shows, on all example vias.
    #[test]
    fn each_size_does_what_the_guide_says() {
        std::thread::scope(|scope| {
            for preset in ViaPreset::ALL {
                scope.spawn(move || check_guide(preset));
            }
        });
    }

    fn check_guide(preset: ViaPreset) {
        let effects = effects_of(preset, 0.1);
        let via = &effects.results.config.via;
        assert_eq!(effects.sizes.len(), sizes_with_effects(via).len(), "{preset:?}: {:?}", effects.not_measured);
        let circuit = effects.results.circuit();
        assert_eq!(effects.parts.len(), circuit.len());
        for (part, shows) in circuit.iter().zip(&effects.parts) {
            let what = format!("{preset:?} {}: {shows:?}", part.title(via));
            match &part.kind {
                ViaPartKind::Trace { end, .. } => {
                    let own = if *end == FeedEnd::Entry { TdrPlace::EntryTrace } else { TdrPlace::ExitTrace };
                    assert!(shows.ohms > 0.0 && shows.place == own, "{what}");
                }
                ViaPartKind::Barrel { .. } => assert!(shows.ohms > 0.0, "{what}"),
                ViaPartKind::Bend { .. } => assert!(shows.ohms > 0.0 && shows.ohms < 0.3, "{what}"),
                ViaPartKind::Pad { farads, .. } => assert!(shows.ohms < 0.0 || *farads < 1e-15, "{what}"),
                // A long one also rings
                ViaPartKind::Stub { .. } => assert!(shows.ohms < 0.0 || preset == ViaPreset::SixLayerStub, "{what}"),
                ViaPartKind::Coupling { .. } => unreachable!("2.5D leaves it out"),
            }
        }
        for effect in &effects.sizes {
            let what = format!("{preset:?} {}: {:?}, {:?}", effect.param.symbol(via), effect.peak, effect.parts);
            assert_eq!(effect.tdr_ohms.len(), effects.time_s.len());
            assert!((effect.after_m / effect.before_m - 1.1).abs() < 1e-9, "{what}");

            let (raises, own_parts): (bool, fn(&ViaPartKind) -> bool) = match effect.param {
                ViaSearchParam::TraceWidth(_) => (false, |kind| matches!(kind, ViaPartKind::Trace { .. })),
                ViaSearchParam::TraceGap(_) => (true, |kind| matches!(kind, ViaPartKind::Trace { .. })),
                ViaSearchParam::RingDistance | ViaSearchParam::ViaPitch => (true, is_barrel_or_stub),
                ViaSearchParam::ReturnViaDiameter => (false, is_barrel_or_stub),
                // It moves the pads about as much where the barrel is short
                ViaSearchParam::DrillDiameter => {
                    let is_barrel = |part: &&PartEffect| matches!(part.before.kind, ViaPartKind::Barrel { .. });
                    let barrel = effect.parts.iter().find(is_barrel);
                    assert!(barrel.unwrap().peak.ohms < 0.0, "{what}");
                    (false, |_| true)
                }
                param if param.is_pad() => (false, is_pad_or_stub),
                param if param.is_antipad() => (true, is_pad_or_stub),
                // Heights have no simple rule
                _ => continue,
            };
            // Nothing is left of the barrel at some antipads of a backdrilled via
            let Some(main) = effect.parts.first() else {
                assert!(effect.param.is_antipad() && effect.peak.ohms.abs() < 0.02, "{what}");
                continue;
            };
            assert!(own_parts(&main.before.kind), "{what}");
            assert_eq!(mean(&effect.tdr_ohms) > 0.0, raises, "{what}");
            // The stub of this one is long enough to ring, so either way can be the largest
            if preset != ViaPreset::SixLayerStub {
                assert_eq!(effect.peak.ohms > 0.0, raises, "{what}");
            }
            // As in the guide. What the end of the via does can show after it
            let place = effect.peak.place;
            let is_there = match effect.param {
                ViaSearchParam::TraceWidth(end) => place == [TdrPlace::EntryTrace, TdrPlace::ExitTrace][end as usize],
                ViaSearchParam::ViaPitch => place == TdrPlace::ViaMiddle,
                ViaSearchParam::DrillDiameter => matches!(place, TdrPlace::ViaMiddle | TdrPlace::ViaEnd),
                ViaSearchParam::RingDistance | ViaSearchParam::ReturnViaDiameter => place >= TdrPlace::ViaMiddle,
                ViaSearchParam::ExitAntipadDiameter => place >= TdrPlace::ViaEnd,
                _ => true,
            };
            assert!(is_there, "{what}");
        }
        // The antipads and pads show in the order that the signal passes them
        for of_layer in [ViaSearchParam::LayerAntipad, ViaSearchParam::LayerPad] {
            let place_of = |layer: usize| {
                let size = effects.sizes.iter().find(|effect| effect.param == of_layer(layer));
                size.map(|effect| effect.peak.time_s)
            };
            if let Some((first, last)) = place_of(via.entry_layer).zip(place_of(via.exit_layer)) {
                assert!(first < last, "{preset:?}: {first} {last}");
            }
        }
    }

    fn is_barrel_or_stub(kind: &ViaPartKind) -> bool {
        matches!(kind, ViaPartKind::Barrel { .. } | ViaPartKind::Stub { .. })
    }

    fn is_pad_or_stub(kind: &ViaPartKind) -> bool {
        matches!(kind, ViaPartKind::Pad { .. } | ViaPartKind::Stub { .. })
    }

    /// A script can add up the curves of several sizes to see what they do together.
    #[test]
    fn small_changes_add_up() {
        let effects = effects_of(ViaPreset::FourLayerDifferential, 0.05);
        let sizes = [ViaSearchParam::PadDiameter, ViaSearchParam::ViaPitch, ViaSearchParam::AntipadDiameter];
        let mut config = effects.results.config.clone();
        let mut sum = vec![0.0; effects.time_s.len()];
        for effect in effects.sizes.iter().filter(|effect| sizes.contains(&effect.param)) {
            config.via.set_param(effect.param, effect.after_m);
            sum.iter_mut().zip(&effect.tdr_ohms).for_each(|(sum, ohms)| *sum += ohms);
        }
        let window = Window::new(&effects.results).unwrap();
        let both = run_sync(&config).unwrap().tdr.profile.z_ohms[window.samples.clone()].to_vec();
        let real: Vec<f64> = both.iter().zip(&effects.z_ohms).map(|(z, was)| z - was).collect();
        let off = real.iter().zip(&sum).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let largest = window.peak(&real).ohms.abs();
        assert!(largest > 1.0 && off < 0.15 * largest, "{off} off of {largest}");
    }

    /// With all parts of another circuit it is that circuit, also with stubs at both ends.
    #[test]
    fn a_circuit_can_take_each_part_of_another() {
        for preset in [ViaPreset::SixLayerStriplineToStripline, ViaPreset::SixLayerStub, ViaPreset::TwoLayer] {
            let config = Via25dConfig::from_preset(preset);
            let base = run_sync(&config).unwrap();
            let mut via = config.via.with_size(ViaSearchParam::PadDiameter, 1.1 * config.via.pad_diameter_m);
            via.set_param(ViaSearchParam::TraceWidth(FeedEnd::Entry), 0.3e-3);
            via.set_param(ViaSearchParam::TraceWidth(FeedEnd::Exit), 0.3e-3);
            let other = run_sync(&Via25dConfig { via, ..config }).unwrap();
            let [was, is] = [&base, &other].map(|r| r.network.circuit(&r.config.via));
            assert_eq!(was.len(), is.len(), "{preset:?}");
            for index in 0..was.len() {
                let mixed = base.network.with_part_of(&other.network, index);
                for (k, part) in mixed.circuit(&base.config.via).iter().enumerate() {
                    let from = if k == index { &is[k] } else { &was[k] };
                    assert!(is_same_part(part, from), "{preset:?} {index} {k}: {part:?} {from:?}");
                }
            }
        }
    }

    #[test]
    fn the_guide_of_a_part_has_the_sizes_that_move_it() {
        let config = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut running = RunningPartGuide::start(&config, || ());
        let started = std::time::Instant::now();
        let guide = loop {
            if let Some(guide) = running.poll() {
                break guide.unwrap();
            }
            assert!(started.elapsed().as_secs() < 180, "it is never done");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        eprintln!("measured in {:.2} s", started.elapsed().as_secs_f64());
        let circuit = run_sync(&config).unwrap().circuit();
        let first_mover = |title: &str| {
            let index = circuit.iter().position(|part| part.title(&config.via) == title).expect(title);
            assert!(guide.shows(index).is_some());
            let movers = guide.movers(index);
            assert!(movers.is_sorted_by(|(_, a), (_, b)| a.peak.ohms.abs() >= b.peak.ohms.abs()), "{title}");
            movers[0].0.param
        };
        assert_eq!(first_mover("In trace"), ViaSearchParam::TraceWidth(FeedEnd::Entry));
        assert_eq!(first_mover("Pad L0"), ViaSearchParam::PadDiameter);
        // It has no antipad of its own, so that of all others is enough
        let plane = circuit.iter().position(|part| part.title(&config.via) == "Plane L2").unwrap();
        let antipads = guide.movers(plane).into_iter().map(|(size, _)| size.param).filter(|param| param.is_antipad());
        let [shared, exit] = [ViaSearchParam::AntipadDiameter, ViaSearchParam::ExitAntipadDiameter];
        let antipads: Vec<_> = antipads.filter(|&param| param != exit).collect();
        assert!(antipads.contains(&shared) && !antipads.contains(&ViaSearchParam::LayerAntipad(2)), "{antipads:?}");
        assert!(guide.movers(circuit.len()).is_empty() && guide.shows(circuit.len()).is_none());
    }

    #[test]
    fn a_size_without_room_goes_the_other_way() {
        let near = |values: Vec<f64>, want: &[f64]| {
            let all_near = values.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12);
            assert!(values.len() == want.len() && all_near, "{values:?}");
        };
        near(changed_values(1.0, (0.5, 2.0), 0.1), &[1.1, 0.9]);
        near(changed_values(1.0, (0.5, 1.05), 0.1), &[0.9, 1.05]);
        near(changed_values(1.0, (0.97, 1.05), 0.1), &[1.05, 0.97]);
        near(changed_values(1.0, (0.999, 1.001), 0.1), &[]);
    }

    #[test]
    fn a_size_that_the_via_lacks_is_an_error() {
        let config = Via25dConfig::from_preset(ViaPreset::FourLayer);
        assert!(measure_effects(&config, &[ViaSearchParam::ViaPitch], 0.1).is_err());
        assert!(measure_effects(&config, &[ViaSearchParam::PadDiameter], 0.0).is_err());
    }
}
