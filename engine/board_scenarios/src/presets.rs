//! 2.5D against 3D for each of the built-in vias, with cells of 0.1 mm in 3D.
//!
//! Neither is known to be right, so a limit only holds how far apart they were when it was set. The S-parameters have
//! none, as they are far apart where 2.5D shouldn't be trusted: see `web_app/docs/validation/vias.md`.

use sim_report::{InfoRow, PlotData, PlotSeries, Report};
use via_3d::{AntipadShape, SParamResult, TdrResult, ViaConfig, ViaSimulation};
use via_25d::{Via25dConfig, ViaPreset, s11_limit_ghz};

use crate::{checks, running::Env};

const CELL_M: f64 = ViaConfig::SWEEP_M[1];

pub(crate) fn slug(preset: ViaPreset) -> &'static str {
    match preset {
        ViaPreset::TwoLayer => "via_25d_3d/two_layer",
        ViaPreset::TwoLayerDifferential => "via_25d_3d/two_layer_pair",
        ViaPreset::FourLayer => "via_25d_3d/four_layer",
        ViaPreset::FourLayerDifferential => "via_25d_3d/four_layer_pair",
        ViaPreset::FourLayerToInner => "via_25d_3d/four_layer_to_inner",
        ViaPreset::FourLayerToInnerDifferential => "via_25d_3d/four_layer_to_inner_pair",
        ViaPreset::SixLayerStub => "via_25d_3d/six_layer_stub",
        ViaPreset::SixLayerBackdrilled => "via_25d_3d/six_layer_backdrilled",
        ViaPreset::SixLayerStriplineToStripline => "via_25d_3d/six_layer_striplines",
        ViaPreset::FourLayerRingWithoutPour => "via_25d_3d/four_layer_ring",
    }
}

pub(crate) fn title(preset: ViaPreset) -> &'static str {
    match preset {
        ViaPreset::TwoLayer => "Via in 2.5D and 3D, 2 layers",
        ViaPreset::TwoLayerDifferential => "Via in 2.5D and 3D, 2 layers, pair",
        ViaPreset::FourLayer => "Via in 2.5D and 3D, 4 layers",
        ViaPreset::FourLayerDifferential => "Via in 2.5D and 3D, 4 layers, pair",
        ViaPreset::FourLayerToInner => "Via in 2.5D and 3D, to an inner layer",
        ViaPreset::FourLayerToInnerDifferential => "Via in 2.5D and 3D, to an inner layer, pair",
        ViaPreset::SixLayerStub => "Via in 2.5D and 3D, 6 layers, stub",
        ViaPreset::SixLayerBackdrilled => "Via in 2.5D and 3D, 6 layers, backdrilled",
        ViaPreset::SixLayerStriplineToStripline => "Via in 2.5D and 3D, 6 layers, striplines",
        ViaPreset::FourLayerRingWithoutPour => "Via in 2.5D and 3D, 4 layers, return ring",
    }
}

pub(crate) fn slug_with_loss(preset: ViaPreset) -> &'static str {
    match preset {
        ViaPreset::SixLayerStriplineToStripline => "via_25d_3d/six_layer_striplines_loss",
        _ => "via_25d_3d/four_layer_loss",
    }
}

pub(crate) fn title_with_loss(preset: ViaPreset) -> &'static str {
    match preset {
        ViaPreset::SixLayerStriplineToStripline => "Via in 2.5D and 3D, 6 layers, striplines, with loss",
        _ => "Via in 2.5D and 3D, 4 layers, with loss",
    }
}

/// RMS between the two TDR curves (Ω).
fn limit_ohms(preset: ViaPreset) -> f64 {
    match preset {
        ViaPreset::SixLayerBackdrilled => 1.5,
        ViaPreset::SixLayerStub => 2.0,
        ViaPreset::FourLayerDifferential
        | ViaPreset::SixLayerStriplineToStripline
        | ViaPreset::FourLayerRingWithoutPour => 2.5,
        ViaPreset::TwoLayerDifferential | ViaPreset::FourLayer => 3.0,
        ViaPreset::FourLayerToInner | ViaPreset::FourLayerToInnerDifferential => 3.5,
        ViaPreset::TwoLayer => 9.0,
    }
}

fn sample(curve: &[[f64; 2]], t_ps: f64) -> f64 {
    let i = curve.partition_point(|p| p[0] < t_ps).clamp(1, curve.len() - 1);
    let (a, b) = (curve[i - 1], curve[i]);
    let frac = ((t_ps - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + frac * (b[1] - a[1])
}

/// One via in both solvers.
struct Solved {
    via: ViaConfig,
    /// The TDR (ps, Ω) and the S-parameters, of 2.5D and then 3D.
    tdr: [TdrResult; 2],
    sparams: [SParamResult; 2],
    /// Where the via is in the TDR.
    window_ps: [f64; 2],
}

impl Solved {
    async fn new(env: &Env, via: ViaConfig) -> Result<Self, String> {
        let in_25d = env.solve_via(&Via25dConfig::from_via(via.clone())).await?.synthesize()?;
        let config = via.clone();
        let in_3d = env
            .simulate(|ctx| Ok(ViaSimulation::from_config(ctx.stream(Some("via_3d")), config)?.0.into_parts()))
            .await?;
        let tdr = [in_25d.tdr, in_3d.tdr.ok_or("the 3D simulation has no TDR")?];
        let sparams = [in_25d.sparams, in_3d.sparams.ok_or("the 3D simulation has no S-parameters")?];
        if tdr.iter().any(|tdr| tdr.by_time_ps.len() < 2) {
            return Err("a TDR curve is empty".to_owned());
        }
        let ends = via.transitions()?;
        let margin_ps = via.tdr_margin_s(&ends) * 1e12;
        let window_ps = [ends[1].round_trip_s * 1e12 - margin_ps, ends[4].round_trip_s * 1e12 + margin_ps];
        Ok(Self { via, tdr, sparams, window_ps })
    }

    /// Both impedances over the via, every picosecond.
    fn ohms(&self) -> Vec<[f64; 2]> {
        let [from_ps, to_ps] = self.window_ps;
        let n = (to_ps - from_ps).max(1.0).round() as usize;
        let at = |i: usize| [0, 1].map(|solver| sample(&self.tdr[solver].by_time_ps, from_ps + i as f64));
        (0..=n).map(at).collect()
    }

    /// RMS between the two TDR curves (Ω).
    fn rms_ohms(&self) -> f64 {
        let ohms = self.ohms();
        (ohms.iter().map(|[a, b]| (a - b).powi(2)).sum::<f64>() / ohms.len() as f64).sqrt()
    }

    /// Mean impedance over the via (Ω), of 2.5D and then 3D.
    fn mean_ohms(&self) -> [f64; 2] {
        let ohms = self.ohms();
        [0, 1].map(|solver| ohms.iter().map(|both| both[solver]).sum::<f64>() / ohms.len() as f64)
    }

    fn report(&self) -> Report {
        let limit_ghz = s11_limit_ghz(&self.via);
        let db = |value: Option<f64>| value.map_or("–".to_owned(), |db| format!("{db:.2} dB"));
        let ohms = |value: Option<f64>| value.map_or("–".to_owned(), |ohms| format!("{ohms:.1} Ω"));
        let [in_25d, in_3d] = &self.tdr;
        let solvers = [&self.sparams[0], &self.sparams[1]];
        let plot = |title: &str, x: &str, y: &str, [a, b]: [Vec<[f64; 2]>; 2]| PlotData {
            title: title.to_owned(),
            x_label: x.to_owned(),
            y_label: y.to_owned(),
            series: vec![PlotSeries::solid("2.5D", a), PlotSeries::dashed("3D", b)],
        };
        let curves = [in_25d, in_3d].map(|tdr| tdr.by_time_ps.clone());
        Report {
            summary: format!("{:.2} Ω between the TDR curves", self.rms_ohms()),
            info: vec![
                both("Lowest impedance".to_owned(), [in_25d.z_min_ohms, in_3d.z_min_ohms].map(ohms)),
                both("Highest impedance".to_owned(), [in_25d.z_max_ohms, in_3d.z_max_ohms].map(ohms)),
                both(
                    format!("Highest S11 up to {limit_ghz:.1} GHz"),
                    solvers.map(|s| db(s.worst_s11_db_below(limit_ghz))),
                ),
                both(
                    format!("Lowest S21 up to {limit_ghz:.1} GHz"),
                    solvers.map(|s| db(s.worst_s21_db_below(limit_ghz))),
                ),
            ],
            plots: vec![
                plot("TDR", "Time (ps)", "Impedance (Ω)", curves),
                plot("S21", "Frequency (GHz)", "S21 (dB)", solvers.map(|s| s.s21_db())),
            ],
            ..Report::default()
        }
    }
}

fn both(what: String, values: [String; 2]) -> InfoRow {
    InfoRow::new(what, both_text(values))
}

fn both_text([a, b]: [String; 2]) -> String {
    format!("{a} in 2.5D, {b} in 3D")
}

/// Without the loss of the copper, which [`compare_copper`] is for.
fn preset_for_both(preset: ViaPreset) -> ViaConfig {
    ViaConfig { resolution_m: CELL_M, copper_roughness_m: None, ..ViaConfig::from_preset(preset) }
}

pub(crate) async fn compare(env: Env, preset: ViaPreset) -> Result<Report, String> {
    let via = preset_for_both(preset);
    let solved = Solved::new(&env, via).await?;
    let rms = checks::below("RMS between the TDR curves", solved.rms_ohms(), limit_ohms(preset), "Ω", 2);
    Ok(Report { metrics: vec![rms], ..solved.report() })
}

/// From the top to the bottom of six layers, past three planes and an inner signal layer, all different.
fn own_layers() -> ViaConfig {
    let preset = preset_for_both(ViaPreset::SixLayerStub);
    let mut via = ViaConfig { exit_layer: 10, unused_pads: false, ..preset };
    for (layer, antipad_diameter_m, pad) in
        [(2, Some(1.1e-3), true), (4, None, true), (6, Some(0.9e-3), false), (8, Some(1.2e-3), true)]
    {
        via.edit_layer(layer, |own| (own.antipad_diameter_m, own.pad) = (antipad_diameter_m, Some(pad)));
    }
    via
}

pub(crate) async fn compare_layers(env: Env) -> Result<Report, String> {
    let via = own_layers();
    let alike = ViaConfig { layers: Default::default(), ..via.clone() };
    compare_change(env, [via, alike], ["by the layers", "with all layers alike"], 2.0).await
}

/// A pair with one slot round both vias. The round antipads leave some copper between the vias, so the slot matters.
pub(crate) async fn compare_slot(env: Env) -> Result<Report, String> {
    let preset = preset_for_both(ViaPreset::FourLayerDifferential);
    let round = ViaConfig { antipad_diameter_m: 0.8e-3, ..preset };
    let slotted = ViaConfig { antipad_shape: AntipadShape::Slot, ..round.clone() };
    compare_change(env, [slotted, round], ["by the slots", "with round antipads"], 2.5).await
}

/// Both have FR-4 all round, one with its traces on the surface and one with them inside.
pub(crate) const WITH_LOSS: [ViaPreset; 2] = [ViaPreset::FourLayer, ViaPreset::SixLayerStriplineToStripline];

/// What the loss of its FR-4 takes from S21. This compares the difference between a via with loss and one without, as
/// the solvers already differ a little without it.
pub(crate) async fn compare_loss(env: Env, preset: ViaPreset) -> Result<Report, String> {
    let with = preset_for_both(preset);
    let without = ViaConfig { stackup: with.stackup.clone().without_loss(), ..with.clone() };
    compare_lost(env, [with, without], 0.06).await
}

/// What S21 loses from the second via to the first, which 2.5D may have more or less of than 3D by `most`.
async fn compare_lost(env: Env, [with, without]: [ViaConfig; 2], most: f64) -> Result<Report, String> {
    let limits = 1.0 - most..=1.0 + most;
    let with = Solved::new(&env, with).await?;
    let without = Solved::new(&env, without).await?;
    let s21 = |solved: &Solved| solved.sparams.each_ref().map(|s| s.s21_db());
    let (s21_with, s21_without) = (s21(&with), s21(&without));
    let lost_db = |ghz: f64| [0, 1].map(|solver| sample(&s21_without[solver], ghz) - sample(&s21_with[solver], ghz));
    let mut report = with.report();
    let [in_25d, in_3d] = lost_db(10.0).map(|db| format!("{db:.2} dB"));
    report.summary = format!("{} lost at 10 GHz", both_text([in_25d, in_3d]));
    report.metrics = [10.0, 20.0]
        .map(|ghz| checks::ratio(&format!("Lost at {ghz} GHz, 2.5D to 3D"), lost_db(ghz), (1.0, "dB"), limits.clone()))
        .to_vec();
    Ok(report)
}

/// What rough copper takes from S21, compared as in [`compare_loss`]. The traces are half as long again as those of
/// the preset, as most of this is lost there.
pub(crate) async fn compare_copper(env: Env) -> Result<Report, String> {
    let preset = preset_for_both(ViaPreset::FourLayer);
    let without = ViaConfig {
        entry_length_m: 1.5 * preset.entry_length_m,
        exit_length_m: 1.5 * preset.exit_length_m,
        duration_s: 1.2 * preset.duration_s,
        ..preset
    };
    let with = ViaConfig { copper_roughness_m: Some(3e-6), ..without.clone() };
    compare_lost(env, [with, without], 0.1).await
}

/// How much the impedance changes from one via to another says whether both solvers use what differs alike, even where
/// they don't agree on the impedance itself. One that ignored it would have no change. `limit_ohms` is for the RMS
/// between the two TDR curves of the first.
async fn compare_change(
    env: Env,
    [via, other]: [ViaConfig; 2],
    [by, with]: [&str; 2],
    limit_ohms: f64,
) -> Result<Report, String> {
    let via = Solved::new(&env, via).await?;
    let other = Solved::new(&env, other).await?;
    let means = [via.mean_ohms(), other.mean_ohms()];
    let changes = [0, 1].map(|solver| means[0][solver] - means[1][solver]);
    let mut report = via.report();
    let ohms = |values: [f64; 2]| values.map(|value| format!("{value:.2} Ω"));
    report.summary = both_text(ohms(changes).map(|change| format!("{change} {by}")));
    report.info.push(both("Mean impedance".to_owned(), ohms(means[0])));
    report.info.push(both(format!("Mean impedance {with}"), ohms(means[1])));
    report.metrics = vec![
        checks::below("RMS between the TDR curves", via.rms_ohms(), limit_ohms, "Ω", 2),
        checks::ratio(&format!("Change {by}, 2.5D to 3D"), changes, (1.0, "Ω"), 0.5..=1.5),
    ];
    Ok(report)
}
