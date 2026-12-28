//! Lines over hatched planes in 2D, against what others published: a simulation with CST in
//! `data/simulated/cst_meshed_plane`, and a measured pair in `data/measured/okayama_flex_board`.
//!
//! Their READMEs say where the numbers are from, how well they can be read, and what isn't known. The solver must not be
//! adjusted until it fits them: when one fails, compare with 3D first.

use line_design::{HatchAngle, LineConfig, LineTopology, PlaneHatch};
use pcb_stackup::{DielectricKind, PcbStackup, StackupLayer};
use rf_math::LineLoss;
use serde::Deserialize;
use sim_report::{InfoRow, PlotData, PlotSeries, Report};
use transmission_line_2d::{Line2d, LineNumbers};
use via_25d::Abcd;

use crate::{checks, running::Env};

const MM: f64 = 1e-3;
const CST_CREDIT: &str = "Z. Sun et al., IEEE Trans. Signal and Power Integrity, vol. 3, 2024, doi \
                          10.1109/TSIPI.2023.3339445. Numbers read off Figures 4 and 18.";
const FLEX_CREDIT: &str = "C. Wang, doctoral thesis, Okayama University, 2020. Numbers read off Figure 3.13.";

#[derive(Deserialize)]
struct CstLine {
    trace_width_mm: f64,
    height_mm: f64,
    copper_mm: f64,
    bar_mm: f64,
    opening_mm: f64,
    length_mm: f64,
    solid_end_mm: f64,
    port_ohms: f64,
    loss_ghz: f64,
    cases: CstCases,
}

#[derive(Deserialize)]
struct CstCases {
    centred: CstCase,
    shifted: CstCase,
}

#[derive(Deserialize)]
struct CstCase {
    shift_mm: f64,
    /// Frequency (GHz) and the size of S21 (dB).
    s21_db: Vec<[f64; 2]>,
    fitted: Fitted,
}

/// The hatched part of the line.
#[derive(Deserialize)]
struct Fitted {
    z0_ohms: f64,
    eps_eff: f64,
    loss_db_m: f64,
}

impl CstLine {
    fn load() -> Result<Self, String> {
        let text = include_str!("../../../data/simulated/cst_meshed_plane/cases.json");
        serde_json::from_str(text).map_err(|e| format!("cases.json: {e}"))
    }

    fn config(&self, hatch_shift_mm: Option<f64>) -> LineConfig {
        let hatch = |shift_mm| PlaneHatch {
            bar_m: self.bar_mm * MM,
            gap_m: self.opening_mm * MM,
            angle: HatchAngle::Diagonal,
            shift_m: shift_mm * MM,
        };
        LineConfig {
            stackup: PcbStackup::microstrip_2layer(self.height_mm * MM, 1.0, self.copper_mm * MM, None),
            topology: LineTopology::SingleEnded { width_m: self.trace_width_mm * MM },
            hatch_below: hatch_shift_mm.map(hatch),
            copper_roughness_m: Some(0.0),
            ..LineConfig::default()
        }
    }

    /// S21 in dB, with the ends over solid copper.
    fn s21_db(&self, hatched: &LineLoss, solid: &LineLoss, freq_ghz: f64) -> f64 {
        let end = section(solid, self.solid_end_mm * MM, freq_ghz * 1e9);
        let middle = section(hatched, (self.length_mm - 2.0 * self.solid_end_mm) * MM, freq_ghz * 1e9);
        let (_, s21) = (end * middle * end).to_sparams(self.port_ohms);
        20.0 * s21.norm().log10()
    }
}

fn section(line: &LineLoss, length_m: f64, freq_hz: f64) -> Abcd {
    let copper = line.copper.map(|copper| copper.surface.impedance_ohms(freq_hz) * copper.squares_per_m);
    let (z0_ohms, speed_m_s) = (line.mode.z0_ohms, line.mode.phase_velocity_m_s());
    Abcd::tline_with_losses(z0_ohms, speed_m_s, length_m, line.loss_tangent, copper.unwrap_or_default(), freq_hz)
}

async fn solve_loss(env: &Env, line: LineConfig) -> Result<LineLoss, String> {
    let solved = env.solve(Line2d(line.clone()).prepare()?).await?;
    LineNumbers::from(&solved).loss(&line).ok_or_else(|| "2D has no loss of the copper".to_owned())
}

pub(crate) async fn compare_cst(env: Env) -> Result<Report, String> {
    let line = CstLine::load()?;
    let solid = solve_loss(&env, line.config(None)).await?;
    let mut report =
        Report { info: vec![InfoRow::new("Reference", CST_CREDIT.to_owned())], ..Report::default() };
    let mut impedances = Vec::new();
    for (name, case) in [("centred", &line.cases.centred), ("shifted", &line.cases.shifted)] {
        let hatched = solve_loss(&env, line.config(Some(case.shift_mm))).await?;
        let theirs = &case.fitted;
        let mut check = |what: &str, numbers, unit, most: f64| {
            let limits = 1.0 - most..=1.0 + most;
            report.metrics.push(checks::ratio(&format!("{what}, {name}"), numbers, (1.0, unit), limits));
        };
        check("Impedance", [hatched.mode.z0_ohms, theirs.z0_ohms], "Ω", 0.015);
        check("Delay to that in air", [hatched.mode.eps_eff.sqrt(), theirs.eps_eff.sqrt()], "", 0.015);
        let loss_db_m = hatched.db_per_m(line.loss_ghz * 1e9).copper;
        check(&format!("Loss at {} GHz", line.loss_ghz), [loss_db_m, theirs.loss_db_m], "dB/m", 0.08);

        let ours: Vec<_> = case.s21_db.iter().map(|&[ghz, _]| [ghz, line.s21_db(&hatched, &solid, ghz)]).collect();
        let differences = ours.iter().zip(&case.s21_db).map(|(ours, theirs)| (ours[1] - theirs[1]).abs());
        let most = differences.fold(0.0, f64::max);
        report.metrics.push(checks::below(&format!("Largest difference of S21, {name}"), most, 0.2, "dB", 3));
        report.plots.push(PlotData {
            title: format!("|S21|, {name}"),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "|S21| (dB)".to_owned(),
            series: vec![PlotSeries::solid("2D", ours), PlotSeries::dashed("CST", case.s21_db.clone())],
        });
        impedances.push(checks::percent(hatched.mode.z0_ohms / theirs.z0_ohms));
    }
    report.summary = format!("Impedance {} from CST", impedances.join(" and "));
    Ok(report)
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind")]
enum Layer {
    Signal { thickness_um: f64 },
    Plane { thickness_um: f64 },
    Dielectric { thickness_um: f64, epsilon_r: f32, loss_tangent: f32 },
}

impl Layer {
    fn to_stackup(&self) -> StackupLayer {
        let um = |v: f64| v * 1e-6;
        match *self {
            Self::Signal { thickness_um } => StackupLayer::signal("Pair", um(thickness_um)),
            Self::Plane { thickness_um } => StackupLayer::plane("GND", um(thickness_um)),
            Self::Dielectric { thickness_um, epsilon_r, loss_tangent } => {
                let kind = DielectricKind::Dielectric;
                StackupLayer::dielectric("Dielectric", "Polyimide", um(thickness_um), epsilon_r, kind)
                    .with_loss_tangent(Some(loss_tangent))
            }
        }
    }
}

#[derive(Deserialize)]
struct FlexPair {
    layers: Vec<Layer>,
    trace_width_mm: f64,
    trace_gap_mm: f64,
    bar_mm: f64,
    opening_mm: f64,
    over_bar: Place,
    over_openings: Place,
    over_crossing: Place,
}

/// Where the pair is on the hatch.
#[derive(Deserialize)]
struct Place {
    angle_deg: f64,
    shift_mm: f64,
    measured_ohms: f64,
}

impl FlexPair {
    fn load() -> Result<Self, String> {
        let text = include_str!("../../../data/measured/okayama_flex_board/hatched_pair/case.json");
        serde_json::from_str(text).map_err(|e| format!("case.json: {e}"))
    }

    fn config(&self, place: &Place) -> Result<LineConfig, String> {
        let angle = HatchAngle::ALL.into_iter().find(|angle| angle.degrees() == place.angle_deg);
        let hatch = PlaneHatch {
            bar_m: self.bar_mm * MM,
            gap_m: self.opening_mm * MM,
            angle: angle.ok_or_else(|| format!("2D has no hatch at {}°", place.angle_deg))?,
            shift_m: place.shift_mm * MM,
        };
        let is_signal = |layer: &Layer| matches!(layer, Layer::Signal { .. });
        Ok(LineConfig {
            stackup: PcbStackup { layers: self.layers.iter().map(Layer::to_stackup).collect() },
            signal_layer_index: self.layers.iter().position(is_signal).ok_or("no signal layer")?,
            topology: LineTopology::DifferentialPair {
                width_m: self.trace_width_mm * MM,
                gap_m: self.trace_gap_mm * MM,
            },
            hatch_below: Some(hatch),
            ..LineConfig::default()
        })
    }
}

/// Mostly what the place of the pair changes. It is one board with nominal dimensions, so its impedance itself says less.
pub(crate) async fn compare_flex_pair(env: Env) -> Result<Report, String> {
    let pair = FlexPair::load()?;
    let mut report =
        Report { info: vec![InfoRow::new("Reference", FLEX_CREDIT.to_owned())], ..Report::default() };
    let mut solved = Vec::new();
    for (name, place) in [
        ("over a bar", &pair.over_bar),
        ("over the openings", &pair.over_openings),
        ("over a crossing", &pair.over_crossing),
    ] {
        let results = env.solve(Line2d(pair.config(place)?).prepare()?).await?;
        let mode = results.modes().differential().ok_or("2D has no differential mode")?;
        let numbers = [mode.z0_ohms, place.measured_ohms];
        let name_of = format!("Impedance {name}, {}°", place.angle_deg);
        report.metrics.push(checks::ratio(&name_of, numbers, (1.0, "Ω"), 0.95..=1.15));
        solved.push((name, numbers));
    }
    let over_bar = solved[0].1;
    let mut changes = Vec::new();
    for (name, numbers) in &solved[1..] {
        let change = [0, 1].map(|i| numbers[i] / over_bar[i]);
        report.metrics.push(checks::ratio(&format!("{name}, to over a bar"), change, (1.0, ""), 0.97..=1.03));
        changes.push(format!("{name} {}, measured {}", checks::percent(change[0]), checks::percent(change[1])));
    }
    report.summary = format!("To over a bar: {}", changes.join("; "));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_published_lines_are_valid() {
        let line = CstLine::load().unwrap();
        for case in [&line.cases.centred, &line.cases.shifted] {
            Line2d(line.config(Some(case.shift_mm))).validate().unwrap();
            assert!(case.s21_db.len() > 40 && case.s21_db.is_sorted_by(|a, b| a[0] < b[0]));
            assert!(case.s21_db.iter().all(|[_, db]| (-3.0..0.0).contains(db)));
        }
        let pair = FlexPair::load().unwrap();
        for place in [&pair.over_bar, &pair.over_openings, &pair.over_crossing] {
            Line2d(pair.config(place).unwrap()).validate().unwrap();
        }
    }
}
