//! 2.5D against 3D for each of the built-in vias, with cells of 0.1 mm in 3D.
//!
//! Neither is known to be right, so a limit only holds how far apart they were when it was set. The S-parameters have
//! none, as they are far apart where 2.5D shouldn't be trusted: see `web_app/docs/validation/vias.md`.

use sim_report::{InfoRow, PlotData, PlotSeries, Report};
use via_3d::{ViaConfig, ViaSimulation};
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

pub(crate) async fn compare(env: Env, preset: ViaPreset) -> Result<Report, String> {
    let via = ViaConfig { resolution_m: CELL_M, ..ViaConfig::from_preset(preset) };
    let in_25d = env.solve_via(&Via25dConfig::from_via(via.clone())).await?.synthesize()?;
    let config = via.clone();
    let in_3d = env
        .simulate(|ctx| Ok(ViaSimulation::from_config(ctx.stream(Some("via_3d")), config)?.0.into_parts()))
        .await?;
    let tdr = in_3d.tdr.ok_or("the 3D simulation has no TDR")?;
    let sparams = in_3d.sparams.ok_or("the 3D simulation has no S-parameters")?;
    let curves = [&in_25d.tdr.by_time_ps, &tdr.by_time_ps];
    if curves.iter().any(|curve| curve.len() < 2) {
        return Err("a TDR curve is empty".to_owned());
    }

    // Over the via, every picosecond
    let ends = via.transitions()?;
    let margin_ps = via.tdr_margin_s(&ends) * 1e12;
    let [from_ps, to_ps] = [ends[1].round_trip_s * 1e12 - margin_ps, ends[4].round_trip_s * 1e12 + margin_ps];
    let n = (to_ps - from_ps).max(1.0).round() as usize;
    let squares = (0..=n).map(|i| {
        let [a, b] = curves.map(|curve| sample(curve, from_ps + i as f64));
        (a - b).powi(2)
    });
    let rms_ohms = (squares.sum::<f64>() / (n + 1) as f64).sqrt();

    let limit_ghz = s11_limit_ghz(&via);
    let db = |value: Option<f64>| value.map_or("–".to_owned(), |db| format!("{db:.2} dB"));
    let ohms = |value: Option<f64>| value.map_or("–".to_owned(), |ohms| format!("{ohms:.1} Ω"));
    let both = |what: String, [a, b]: [String; 2]| InfoRow::new(what, format!("{a} in 2.5D, {b} in 3D"));
    let solvers = [&in_25d.sparams, &sparams];
    let s21_db = |i: usize| solvers[i].s21_db();
    let plot = |title: &str, x: &str, y: &str, [a, b]: [Vec<[f64; 2]>; 2]| PlotData {
        title: title.to_owned(),
        x_label: x.to_owned(),
        y_label: y.to_owned(),
        series: vec![PlotSeries::solid("2.5D", a), PlotSeries::dashed("3D", b)],
    };
    Ok(Report {
        summary: format!("{rms_ohms:.2} Ω between the TDR curves"),
        info: vec![
            both("Lowest impedance".to_owned(), [in_25d.tdr.z_min_ohms, tdr.z_min_ohms].map(ohms)),
            both("Highest impedance".to_owned(), [in_25d.tdr.z_max_ohms, tdr.z_max_ohms].map(ohms)),
            both(format!("Highest S11 up to {limit_ghz:.1} GHz"), solvers.map(|s| db(s.worst_s11_db_below(limit_ghz)))),
            both(format!("Lowest S21 up to {limit_ghz:.1} GHz"), solvers.map(|s| db(s.worst_s21_db_below(limit_ghz)))),
        ],
        metrics: vec![checks::below("RMS between the TDR curves", rms_ohms, limit_ohms(preset), "Ω", 2)],
        plots: vec![
            plot("TDR", "Time (ps)", "Impedance (Ω)", curves.map(Clone::clone)),
            plot("S21", "Frequency (GHz)", "S21 (dB)", [s21_db(0), s21_db(1)]),
        ],
        ..Report::default()
    })
}
