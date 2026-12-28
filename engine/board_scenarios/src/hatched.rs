//! Lines over hatched planes: 2D against 3D, and what 2D adds for the openings against finite differences in the whole
//! volume. What others published is in [`hatched_published`].
//!
//! What counts most is what a hatch changes, so each line is solved with solid planes too, in both. An error that
//! has nothing to do with the hatch cancels then. The capacitance and the inductance are compared on their own, as they
//! come from two solves in 2D and from one wave in 3D.

use std::ops::RangeInclusive;

use line_design::{
    CoplanarGuard, FR4_EPSILON_R, GuardStitchingVias, HatchAngle, LineConfig, LinePreset, LineTopology, PlaneHatch,
};
use pcb_stackup::PcbStackup;
use rf_math::{LineMode, LineModes};
use sim_report::{InfoRow, Report};
use transmission_line_2d::{HatchEffect, Line2d};
use transmission_line_3d::{Line3d, TransmissionLineResults, TransmissionLineSimulation};

use crate::{checks, hatched_converged, hatched_published, running::Env};

const MM: f64 = 1e-3;
/// For copper this thin, 2D only has to correct its flat sheets a little for a hatch.
const THIN_M: f64 = 0.005e-3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HatchedLine {
    /// The charge on planes with openings, against finite differences.
    ChargeInVolume,
    /// The loss of their copper, against finite differences.
    CopperLossInVolume,
    /// A slow line, for the speed of the planar solver and that it stops late enough.
    ThinPairGuards,
    /// The same for ten quicker ones.
    Presets,
    /// A microstrip that others solved with CST.
    PublishedCst,
    /// A pair on a flexible board that others measured.
    MeasuredFlexPair,
    /// Bars at 45°, with the loss of the copper.
    Diagonal,
    /// Bars along the trace, which is above one of them.
    OverBar,
    /// Bars along the trace, which is above the openings.
    OverOpenings,
    /// Guards with vias, where the hatch is at 45° and the vias would end in the openings.
    Fence,
    Pair,
    PairWithFence,
    /// A stripline with one plane hatched, measured from that plane and from the solid one.
    StriplineEitherPlane,
    StriplineBothPlanes,
}

impl HatchedLine {
    pub const ALL: [Self; 14] = [
        Self::ChargeInVolume,
        Self::CopperLossInVolume,
        Self::ThinPairGuards,
        Self::Presets,
        Self::PublishedCst,
        Self::MeasuredFlexPair,
        Self::Diagonal,
        Self::OverBar,
        Self::OverOpenings,
        Self::Fence,
        Self::Pair,
        Self::PairWithFence,
        Self::StriplineEitherPlane,
        Self::StriplineBothPlanes,
    ];

    pub(crate) fn slug(self) -> &'static str {
        match self {
            Self::ChargeInVolume => "line_hatched/charge_in_volume",
            Self::CopperLossInVolume => "line_hatched/copper_loss_in_volume",
            Self::ThinPairGuards => "line_hatched/thin_pair_guards",
            Self::Presets => "line_hatched/presets",
            Self::PublishedCst => "line_hatched/cst_microstrip",
            Self::MeasuredFlexPair => "line_hatched/measured_flex_pair",
            Self::Diagonal => "line_hatched/microstrip_45deg",
            Self::OverBar => "line_hatched/microstrip_over_bar",
            Self::OverOpenings => "line_hatched/microstrip_over_openings",
            Self::Fence => "line_hatched/microstrip_fence",
            Self::Pair => "line_hatched/microstrip_pair",
            Self::PairWithFence => "line_hatched/microstrip_pair_fence",
            Self::StriplineEitherPlane => "line_hatched/stripline_either_plane",
            Self::StriplineBothPlanes => "line_hatched/stripline_both_planes",
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::ChargeInVolume => "Hatched plane, charge",
            Self::CopperLossInVolume => "Hatched plane, loss of the copper",
            Self::ThinPairGuards => "Hatched plane, pair on a thin dielectric",
            Self::Presets => "Hatched planes, ten lines",
            Self::PublishedCst => "Hatched plane, microstrip in CST",
            Self::MeasuredFlexPair => "Hatched plane, measured pair",
            Self::Diagonal => "Hatched plane, microstrip at 45°",
            Self::OverBar => "Hatched plane, trace over a bar",
            Self::OverOpenings => "Hatched plane, trace over openings",
            Self::Fence => "Hatched plane, trace with a fence",
            Self::Pair => "Hatched plane, pair",
            Self::PairWithFence => "Hatched plane, pair with a fence",
            Self::StriplineEitherPlane => "Stripline with either plane hatched",
            Self::StriplineBothPlanes => "Stripline with both planes hatched",
        }
    }

    /// Whether it compares with 3D. The others are for 2D alone, and need no GPU.
    pub(crate) fn is_3d(self) -> bool {
        let is_in_volume = matches!(self, Self::ChargeInVolume | Self::CopperLossInVolume);
        !is_in_volume && !self.is_converged() && !self.is_published()
    }

    /// Whether it compares with the converged result of the same solver.
    pub(crate) fn is_converged(self) -> bool {
        matches!(self, Self::ThinPairGuards | Self::Presets)
    }

    fn is_published(self) -> bool {
        matches!(self, Self::PublishedCst | Self::MeasuredFlexPair)
    }
}

pub(crate) async fn compare(env: Env, line: HatchedLine) -> Result<Report, String> {
    let single = LineTopology::SingleEnded { width_m: 0.34 * MM };
    let pair = LineTopology::DifferentialPair { width_m: 0.25 * MM, gap_m: 0.2 * MM };
    let board = PcbStackup::microstrip_2layer(0.2 * MM, FR4_EPSILON_R, THIN_M, None);
    let microstrip = |topology| without_loss(board.clone(), topology);
    let [diagonal, straight] = [HatchAngle::Diagonal, HatchAngle::Straight];
    match line {
        HatchedLine::ChargeInVolume => charge_in_volume(env).await,
        HatchedLine::CopperLossInVolume => copper_loss_in_volume(env).await,
        HatchedLine::ThinPairGuards => hatched_converged::compare_thin_pair(env).await,
        HatchedLine::Presets => hatched_converged::compare_presets(env).await,
        HatchedLine::PublishedCst => hatched_published::compare_cst(env).await,
        HatchedLine::MeasuredFlexPair => hatched_published::compare_flex_pair(env).await,
        HatchedLine::Diagonal => compare_diagonal(env).await,
        HatchedLine::OverBar => compare_effect(env, below(microstrip(single), straight, 0.0), 0.02).await,
        HatchedLine::OverOpenings => compare_effect(env, finer(below(microstrip(single), straight, 0.4)), 0.02).await,
        HatchedLine::Fence => {
            // Here, vias in every opening that they touch would leave none below the trace
            let line = microstrip(LineTopology::SingleEnded { width_m: 0.3 * MM });
            compare_fence(env, below(with_fence(line), diagonal, 0.28)).await
        }
        HatchedLine::Pair => compare_effect(env, finer(below(microstrip(pair), diagonal, 0.0)), 0.035).await,
        HatchedLine::PairWithFence => {
            let line = microstrip(LineTopology::DifferentialPair { width_m: 0.22 * MM, gap_m: 0.2 * MM });
            compare_effect(env, below(with_fence(line), diagonal, 0.0), 0.035).await
        }
        HatchedLine::StriplineEitherPlane => compare_either_plane(env).await,
        HatchedLine::StriplineBothPlanes => {
            let board = PcbStackup::stripline_3layer(0.2 * MM, FR4_EPSILON_R, 0.2 * MM, FR4_EPSILON_R, THIN_M);
            let line = without_loss(board, LineTopology::SingleEnded { width_m: 0.17 * MM });
            let line = below(LineConfig { signal_layer_index: 2, ..line }, diagonal, 0.0);
            compare_effect(env, LineConfig { hatch_above: line.hatch_below, ..line }, 0.03).await
        }
    }
}

/// Bars of 0.2 mm and gaps of 0.6 mm: coarse for these boards, so that they do a lot.
fn hatch(angle: HatchAngle, shift_mm: f64) -> PlaneHatch {
    PlaneHatch { bar_m: 0.2 * MM, gap_m: 0.6 * MM, angle, shift_m: shift_mm * MM }
}

fn below(line: LineConfig, angle: HatchAngle, shift_mm: f64) -> LineConfig {
    LineConfig { hatch_below: Some(hatch(angle, shift_mm)), ..line }
}

fn without_loss(stackup: PcbStackup, topology: LineTopology) -> LineConfig {
    let mut line = LineConfig {
        stackup: stackup.without_loss(),
        topology,
        copper_roughness_m: None,
        ..LineConfig::default()
    };
    line.settings_2d.resolution_m = 0.01 * MM;
    line.settings_3d.resolution_m = 0.04 * MM;
    line
}

/// 3D takes a hatch for more than it is with cells of 0.04 mm, most of all where a lot of the field goes through the
/// openings. It gets closer to 2D with finer ones, and to finite differences in the volume.
fn finer(mut line: LineConfig) -> LineConfig {
    line.settings_3d.resolution_m = 0.028 * MM;
    line
}

fn with_fence(line: LineConfig) -> LineConfig {
    let vias = GuardStitchingVias { pitch_m: 0.5 * MM, via_radius_m: 0.075 * MM, inset_from_edge_m: 0.25 * MM };
    let guard = CoplanarGuard { gap_m: 0.15 * MM, guard_width_m: Some(0.5 * MM), stitching: Some(vias) };
    LineConfig { coplanar_guard: Some(guard), ..line }
}

fn with_solid_planes(line: &LineConfig) -> LineConfig {
    LineConfig { hatch_below: None, hatch_above: None, ..line.clone() }
}

async fn simulate(env: &Env, line: LineConfig) -> Result<TransmissionLineResults, String> {
    env.simulate(|ctx| {
        let stream = ctx.stream(Some("line_3d_hatched"));
        Ok(TransmissionLineSimulation::from_config(stream, Line3d(line))?.0.into_parts())
    })
    .await
}

/// A line with hatched planes and with solid ones, in 2D and 3D.
struct Solved {
    hatched: [LineModes; 2],
    solid: [LineModes; 2],
}

/// By how much a hatch changes a mode.
struct Effect {
    impedance: f64,
    capacitance: f64,
    inductance: f64,
}

impl Effect {
    fn of(hatched: LineMode, solid: LineMode) -> Self {
        let impedance = hatched.z0_ohms / solid.z0_ohms;
        // Both together give the speed of the wave
        let slower = (hatched.eps_eff / solid.eps_eff).sqrt();
        Self { impedance, capacitance: slower / impedance, inductance: slower * impedance }
    }
}

async fn solve(env: &Env, line: &LineConfig) -> Result<Solved, String> {
    let mut solid = with_solid_planes(line);
    let hatched_2d = env.solve(Line2d(line.clone()).prepare()?).await?.modes();
    let solid_2d = env.solve(Line2d(solid.clone()).prepare()?).await?.modes();
    let hatched_3d = simulate(env, line.clone()).await?;
    // The impedance rises with frequency, and that of a hatched line is from lower ones by itself. Without the same pulse
    // and frequencies, a part of what the hatch does goes missing.
    solid.settings_3d.f_max_hz = Some(Line3d(line.clone()).run_settings().f_max_hz);
    let (from_hz, to_hz) = hatched_3d.band_hz;
    let solid_3d = simulate(env, solid).await?.modes_between(from_hz, to_hz)?;
    Ok(Solved { hatched: [hatched_2d, hatched_3d.modes()], solid: [solid_2d, solid_3d] })
}

/// 3D to 2D for each mode: the impedance itself, and what the hatch does to it, which may be apart by `most`.
fn effect_report(line: &LineConfig, solved: &Solved, most: f64) -> Result<Report, String> {
    let mut report = Report { info: info_of(line), ..Report::default() };
    let by_mode = |modes: LineModes| [modes.single, modes.odd, modes.even];
    let [hatched_2d, hatched_3d] = solved.hatched.map(by_mode);
    let [solid_2d, solid_3d] = solved.solid.map(by_mode);
    for (i, of_mode) in ["", ", odd", ", even"].into_iter().enumerate() {
        let (Some(hatched_2d), Some(solid_2d)) = (hatched_2d[i], solid_2d[i]) else { continue };
        let missing = "the 3D simulation has no impedance";
        let (hatched_3d, solid_3d) = (hatched_3d[i].ok_or(missing)?, solid_3d[i].ok_or(missing)?);
        let [in_2d, in_3d] = [Effect::of(hatched_2d, solid_2d), Effect::of(hatched_3d, solid_3d)];
        if report.summary.is_empty() {
            let [a, b] = [&in_2d, &in_3d].map(|effect| checks::percent(effect.impedance));
            report.summary = format!("Change of Z0{of_mode}: {a} in 2D and {b} in 3D");
        }
        let name = |what: &str| format!("{what}{of_mode}, 3D to 2D");
        let z0 = [hatched_3d.z0_ohms, hatched_2d.z0_ohms];
        // 3D reads low by itself with these cells: the odd mode of a pair by 4 %, with solid planes too
        report.metrics.push(checks::ratio(&name("Z0"), z0, (1.0, "Ω"), 0.945..=1.03));
        for (what, both) in [
            ("Change of Z0", [in_3d.impedance, in_2d.impedance]),
            ("Change of C", [in_3d.capacitance, in_2d.capacitance]),
            ("Change of L", [in_3d.inductance, in_2d.inductance]),
        ] {
            report.metrics.push(checks::ratio(&name(what), both, (1.0, "× solid"), 1.0 - most..=1.0 + most));
        }
    }
    Ok(report)
}

fn info_of(line: &LineConfig) -> Vec<InfoRow> {
    let hatch = line.hatch_below.or(line.hatch_above);
    let mut info = Vec::new();
    if let Some(hatch) = hatch {
        let [bar, gap, shift] = [hatch.bar_m, hatch.gap_m, hatch.shift_m].map(|m| m / MM);
        info.push(InfoRow::new("Hatch", format!("Bars of {bar:.1} mm, gaps of {gap:.1} mm, {}", hatch.angle.label())));
        info.push(InfoRow::new("From the middle of the line to a crossing of bars", format!("{shift:.2} mm")));
    }
    if let Some((low, high)) = Line3d(line.clone()).hatch_band_hz() {
        info.push(InfoRow::new("Frequencies in 3D", format!("{:.0} to {:.0} GHz", low * 1e-9, high * 1e-9)));
    }
    info
}

async fn compare_effect(env: Env, line: LineConfig, most: f64) -> Result<Report, String> {
    let solved = solve(&env, &line).await?;
    effect_report(&line, &solved, most)
}

/// With the vias of the fence and without. Only 3D can do the latter, as 2D has guards at ground.
async fn compare_fence(env: Env, line: LineConfig) -> Result<Report, String> {
    let solved = solve(&env, &line).await?;
    let mut report = effect_report(&line, &solved, 0.02)?;
    let mut without = line;
    if let Some(guard) = &mut without.coplanar_guard {
        guard.stitching = None;
    }
    let without = simulate(&env, without).await?.modes().single;
    let both = [solved.hatched[1].single, without].map(|mode| mode.map_or(f64::NAN, |mode| mode.z0_ohms));
    // Guards that float carry no current back
    report.metrics.push(checks::ratio("Z0 in 3D, vias to no vias", both, (1.0, "Ω"), 0.85..=0.93));
    Ok(report)
}

/// With copper of 18 µm and its loss.
async fn compare_diagonal(env: Env) -> Result<Report, String> {
    let board = PcbStackup::microstrip_2layer(0.2 * MM, FR4_EPSILON_R, 0.018 * MM, None);
    let line = without_loss(board, LineTopology::SingleEnded { width_m: 0.34 * MM });
    let line = below(LineConfig { copper_roughness_m: Some(0.0), ..line }, HatchAngle::Diagonal, 0.1);
    let hatched_2d = env.solve(Line2d(line.clone()).prepare()?).await?;
    let solid_2d = env.solve(Line2d(with_solid_planes(&line)).prepare()?).await?;
    let hatched_3d = simulate(&env, line.clone()).await?;
    let [in_2d, solid] = [&hatched_2d, &solid_2d].map(|results| results.modes().single.ok_or("2D has no impedance"));
    let (in_2d, solid) = (in_2d?, solid?);
    let in_3d = hatched_3d.modes().single.ok_or("the 3D simulation has no impedance")?;
    let squares = |per_m: Option<f64>| per_m.ok_or("there is no loss of the copper");
    let [squares_2d, solid_squares] = [squares(hatched_2d.squares_per_m)?, squares(solid_2d.squares_per_m)?];
    let squares_3d = squares(hatched_3d.median_squares_per_m)?;
    let per_m = (1.0, "squares/m");
    Ok(Report {
        summary: format!("{:.1} Ω in 2D and {:.1} Ω in 3D", in_2d.z0_ohms, in_3d.z0_ohms),
        info: info_of(&line),
        metrics: vec![
            checks::ratio("Z0, 3D to 2D", [in_3d.z0_ohms, in_2d.z0_ohms], (1.0, "Ω"), 0.97..=1.02),
            checks::ratio("Effective εr, 3D to 2D", [in_3d.eps_eff, in_2d.eps_eff], (1.0, ""), 0.97..=1.03),
            checks::ratio("Z0, hatched to solid in 2D", [in_2d.z0_ohms, solid.z0_ohms], (1.0, "Ω"), 1.15..=1.27),
            checks::ratio("Resistance of the copper, 3D to 2D", [squares_3d, squares_2d], per_m, 0.85..=1.10),
            checks::ratio("The same, hatched to solid in 2D", [squares_2d, solid_squares], per_m, 1.2..=1.4),
        ],
        ..Report::default()
    })
}

/// First the plane that the ports measure from, then the other. In the middle between them, both are the same line.
async fn compare_either_plane(env: Env) -> Result<Report, String> {
    let mut solid = LineConfig::from_preset(LinePreset::StriplineSingle);
    solid.stackup = solid.stackup.without_loss();
    solid.copper_roughness_m = None;
    let below = below(solid.clone(), HatchAngle::Diagonal, 0.1);
    let above = LineConfig { hatch_above: below.hatch_below, ..solid.clone() };
    let solid_2d = env.solve(Line2d(solid.clone()).prepare()?).await?.modes().single.ok_or("2D has no impedance")?;
    let in_2d = env.solve(Line2d(below.clone()).prepare()?).await?.modes().single.ok_or("2D has no impedance")?;
    let missing = "the 3D simulation has no impedance";
    let from_hatched = simulate(&env, below.clone()).await?.modes().single.ok_or(missing)?;
    let from_solid = simulate(&env, above).await?.modes().single.ok_or(missing)?;
    let er = f64::from(solid.stackup.max_epsilon_r());
    let z0 = |a: LineMode, b: LineMode| [a.z0_ohms, b.z0_ohms];
    Ok(Report {
        summary: format!("{:.1} Ω, and {:.1} Ω with solid planes", in_2d.z0_ohms, solid_2d.z0_ohms),
        info: info_of(&below),
        metrics: vec![
            checks::ratio("Z0, lower plane hatched to upper", z0(from_hatched, from_solid), (1.0, "Ω"), 0.98..=1.02),
            checks::ratio("Effective εr to that of the board", [from_hatched.eps_eff, er], (1.0, ""), 0.98..=1.02),
            checks::ratio("Z0, 3D to 2D", z0(from_hatched, in_2d), (1.0, "Ω"), 0.98..=1.02),
            checks::ratio("Z0, hatched to solid in 2D", z0(in_2d, solid_2d), (1.0, "Ω"), 1.02..=1.08),
        ],
        ..Report::default()
    })
}

/// What a hatch at 0° changes for a microstrip on 0.2 mm.
async fn effect_in_2d(
    env: &Env,
    hatch: PlaneHatch,
    topology: LineTopology,
    [epsilon_r, thickness_m]: [f64; 2],
    width_m: Option<f64>,
) -> Result<HatchEffect, String> {
    let board = PcbStackup::microstrip_2layer(0.2 * MM, epsilon_r as f32, thickness_m, None);
    let line = LineConfig { hatch_below: Some(hatch), ..without_loss(board, topology) };
    let planar = Line2d(line).planar()?.ok_or("the line has no hatched plane")?;
    env.solve_hatch(transmission_line_2d::PlanarLine { width_m, ..planar }).await
}

/// The references have cells of 0.05 and 0.025 mm that line up with all copper, extrapolated to none. They repeat
/// across the line after 4.8 mm.
async fn charge_in_volume(env: Env) -> Result<Report, String> {
    let single = LineTopology::SingleEnded { width_m: 0.4 * MM };
    let pair = LineTopology::DifferentialPair { width_m: 0.2 * MM, gap_m: 0.2 * MM };
    let mut report = Report {
        summary: "The part of the capacitance that a hatch at 0° leaves".to_owned(),
        info: vec![InfoRow::new("Compared with", "Finite differences in the whole volume".to_owned())],
        ..Report::default()
    };
    for (name, shift_mm, topology, signal, even) in [
        ("Trace over a bar", 0.0, single, 0.8801, None),
        ("Pair over a bar", 0.0, pair, 0.8883, Some(0.8295)),
        ("Pair over openings", 0.4, pair, 0.9401, Some(0.8030)),
    ] {
        let hatch = hatch(HatchAngle::Straight, shift_mm);
        let effect = effect_in_2d(&env, hatch, topology, [4.4, THIN_M], Some(4.8 * MM)).await?;
        let mut check = |name: String, ours: f64, volume: f64| {
            report.metrics.push(checks::ratio(&name, [ours, volume], (1.0, "× solid"), 0.995..=1.005));
        };
        let Some((even, volume)) = effect.even.zip(even) else {
            check(name.to_owned(), effect.signal.capacitance, signal);
            continue;
        };
        check(format!("{name}, odd"), effect.signal.capacitance, signal);
        check(format!("{name}, even"), even.capacitance, volume);
    }
    Ok(report)
}

/// The references are how fast the inductance grows when all copper recedes, with bars of real copper. A hatch without
/// thickness loses a little more, as its copper has no sides that the current can spread over.
async fn copper_loss_in_volume(env: Env) -> Result<Report, String> {
    const LIMITS: RangeInclusive<f64> = 0.99..=1.07;
    let mut report = Report {
        summary: "How much more is lost in all copper with a hatch at 0°".to_owned(),
        info: vec![
            InfoRow::new("Compared with", "Finite differences in the whole volume".to_owned()),
            InfoRow::new("Names of the checks", "Bars / gaps, copper, place of the trace".to_owned()),
        ],
        ..Report::default()
    };
    for (bar_mm, gap_mm, is_over_bar, thickness_um, volume) in [
        (0.2, 0.6, true, 35.0, 1.174),
        (0.2, 0.6, false, 35.0, 1.229),
        (0.2, 0.6, true, 18.0, 1.188),
        (0.2, 0.6, false, 18.0, 1.265),
        (0.1, 0.3, true, 35.0, 1.193),
        (0.1, 0.3, false, 18.0, 1.266),
        (0.3, 0.3, true, 35.0, 1.065),
        (0.3, 0.3, false, 35.0, 1.108),
    ] {
        let [bar_m, gap_m] = [bar_mm, gap_mm].map(|mm| mm * MM);
        let shift_m = if is_over_bar { 0.0 } else { 0.5 * (bar_m + gap_m) };
        let hatch = PlaneHatch { bar_m, gap_m, angle: HatchAngle::Straight, shift_m };
        let single = LineTopology::SingleEnded { width_m: 0.34 * MM };
        let effect = effect_in_2d(&env, hatch, single, [1.0, thickness_um * 1e-6], None).await?;
        let loss = effect.copper_loss.ok_or("2D has no loss of the copper")?;
        let place = if is_over_bar { "over a bar" } else { "over openings" };
        let name = format!("{bar_mm} / {gap_mm} mm, {thickness_um} µm, {place}");
        report.metrics.push(checks::ratio(&name, [loss, volume], (1.0, "× solid"), LIMITS));
    }
    Ok(report)
}
