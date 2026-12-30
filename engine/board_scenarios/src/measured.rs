//! The 2.5D profile against measured boards, in `data/measured`. Their READMEs say what is known about each.
//!
//! Real boards differ from their files, and the profile has no losses or connectors. So the limits are wider than those
//! against 3D. When one fails, compare with 3D first: a solver must not be adjusted until it fits a single board.

use std::{f64::consts::PI, fs};

use pcb_features::{TraceConfig, TraceSetup};
use pcb_impedance::TraceProfileResults;
use rf_math::Complex64;
use serde::Deserialize;
use sim_report::{InfoRow, MetricCheck, PlotData, PlotSeries, Report};

use crate::{checks, files, running::Env};

const STUB_SHORT: &str = "stub_short";

#[derive(Deserialize)]
struct Case {
    net: String,
    port_1_mm: [f64; 2],
    port_2_mm: [f64; 2],
}

/// The frequencies (Hz) and S11 of a one-port Touchstone file in MHz with real and imaginary parts.
fn parse_s11(text: &str) -> Result<(Vec<f64>, Vec<Complex64>), String> {
    if !text.lines().any(|line| line == "# MHz S RI R 50") {
        return Err("the measurement isn't in MHz with a port of 50 Ω".to_owned());
    }
    let rows = text.lines().filter(|line| !line.starts_with(['!', '#']));
    let rows: Result<Vec<_>, String> = rows
        .map(|line| {
            let row: Result<Vec<f64>, _> = line.split_whitespace().map(str::parse).collect();
            match row.map_err(|e| format!("'{line}': {e}"))?[..] {
                [freq_mhz, re, im] => Ok((freq_mhz * 1e6, Complex64::new(re, im))),
                _ => Err(format!("'{line}' isn't a 1-port")),
            }
        })
        .collect();
    Ok(rows?.into_iter().unzip())
}

/// S11 of the profile at one of the frequencies in between.
fn s11_at(results: &TraceProfileResults, freq_hz: f64) -> Complex64 {
    let next = results.freqs_hz.partition_point(|f| *f < freq_hz);
    let (a, b) = (results.freqs_hz[next - 1], results.freqs_hz[next]);
    results.s11[next - 1] + (results.s11[next] - results.s11[next - 1]) * ((freq_hz - a) / (b - a))
}

/// The mean over `width_hz` around each point.
fn smooth(freqs_hz: &[f64], values: &[Complex64], width_hz: f64) -> Vec<Complex64> {
    let mean = |&at: &f64| {
        let near = |f: &f64| (f - at).abs() <= 0.5 * width_hz;
        let values: Vec<_> = freqs_hz.iter().zip(values).filter(|(f, _)| near(f)).map(|(_, v)| *v).collect();
        values.iter().sum::<Complex64>() / values.len() as f64
    };
    freqs_hz.iter().map(mean).collect()
}

fn rms(values: impl Iterator<Item = f64>) -> f64 {
    let squares: Vec<f64> = values.map(|v| v * v).collect();
    (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()
}

/// An open branch of 8.35 mm. It reflects everything where it is a quarter of a wave long.
pub(crate) async fn compare_short_stub(env: Env) -> Result<Report, String> {
    let read = |name: &str| {
        let path = files::antmicro_dir(STUB_SHORT).join(name);
        fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let (freqs_hz, raw) = parse_s11(&read("measured.s1p")?)?;
    // A cable of the measurement makes a ripple with this period
    let measured = smooth(&freqs_hz, &raw, 0.264e9);
    let case: Case = serde_json::from_str(&read("case.json")?).map_err(|e| format!("case.json: {e}"))?;
    let board = env.build(|| files::antmicro(STUB_SHORT)).map_err(|e| e.to_string())?;

    let mut profiles = Vec::new();
    for branches in [true, false] {
        let config = TraceConfig { branches, ..Default::default() };
        let setup = TraceSetup::single_ended(&board, &case.net, &config).map_err(|e| e.to_string())?;
        profiles.push(env.solve_trace(&board, &setup).await?);
    }
    let [with, without] = &profiles[..] else { return Err("two profiles".to_owned()) };
    let length_mm = (case.port_2_mm[0] - case.port_1_mm[0]).hypot(case.port_2_mm[1] - case.port_1_mm[1]);
    if (with.total_length_m * 1e3 - length_mm).abs() >= 0.01 {
        let found_mm = with.total_length_m * 1e3;
        return Err(format!("the trace is {found_mm:.2} mm long, and the ports are {length_mm:.2} mm apart"));
    }
    let line_ohms = with.samples.first().ok_or("the trace has no cuts")?.primary_z_ohms();

    let difference = |results: &TraceProfileResults| {
        let pairs = freqs_hz.iter().zip(&measured).filter(|(f, _)| **f >= 0.3e9);
        rms(pairs.map(|(&f, s11)| s11.norm() - s11_at(results, f).norm()))
    };
    let ours: Vec<Complex64> = freqs_hz.iter().map(|&f| s11_at(with, f)).collect();
    let peak_ghz = |s11: &[Complex64]| {
        let highest = (0..s11.len()).max_by(|&a, &b| s11[a].norm().total_cmp(&s11[b].norm()));
        highest.map_or(f64::NAN, |highest| freqs_hz[highest] * 1e-9)
    };
    // The slope of the phase is the delay to the branch and back
    let delay_ps = |s11: &[Complex64]| {
        let points: Vec<_> = freqs_hz.iter().zip(s11).filter(|(f, _)| **f >= 2.0e9).map(|(_, s)| *s).collect();
        let turn: f64 = points.windows(2).map(|pair| (pair[1] / pair[0]).arg()).sum();
        -turn / (2.0 * PI * 4.0e9) * 1e12
    };
    let [our_delay_ps, measured_delay_ps] = [delay_ps(&ours), delay_ps(&measured)];
    let rms_without = difference(without);
    let curve = |s11: &[Complex64]| freqs_hz.iter().zip(s11).map(|(f, s)| [f * 1e-9, s.norm()]).collect::<Vec<_>>();
    let without_curve: Vec<Complex64> = freqs_hz.iter().map(|&f| s11_at(without, f)).collect();
    let peaks = [peak_ghz(&ours), peak_ghz(&measured)];
    Ok(Report {
        summary: format!("The stub reflects most at {:.2} GHz, measured at {:.2} GHz", peaks[0], peaks[1]),
        info: vec![
            InfoRow::new("Board", "Signal integrity test board by Antmicro, Apache License 2.0"),
            InfoRow::new("Trace", "A 50 Ω line with an open branch of 8.35 mm"),
            InfoRow::new("Measured", "S11 from 0.2 to 6 GHz, averaged over 0.26 GHz to take out the ripple of a cable"),
        ],
        metrics: vec![
            checks::ratio("Line, designed for 50 Ω", [line_ohms, 50.0], (1.0, "Ω"), 0.95..=1.05),
            checks::below("|S11| from 0.3 to 6 GHz, RMS", difference(with), 0.15, "", 3),
            MetricCheck::evaluated(
                "The same without the branch",
                format!("{rms_without:.3}"),
                "above 0.400, as the branch is what is measured",
                String::new(),
                rms_without > 0.4,
            ),
            // 3D has the same as the profile, so about 9 % of this is from the board or the measurement
            checks::ratio("Frequency of the reflection", peaks, (1.0, "GHz"), 0.88..=1.12),
            MetricCheck::evaluated(
                "Delay to the branch and back",
                format!("{our_delay_ps:.0} ps"),
                format!("{measured_delay_ps:.0} ps ± 30 ps"),
                format!("{:+.0} ps", our_delay_ps - measured_delay_ps),
                (our_delay_ps - measured_delay_ps).abs() < 30.0,
            ),
        ],
        plots: vec![PlotData {
            title: "|S11|".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "|S11|".to_owned(),
            series: vec![
                PlotSeries::solid("2.5D", curve(&ours)),
                PlotSeries::dashed("Measured, averaged", curve(&measured)),
                PlotSeries::dashed("2.5D without the branch", curve(&without_curve)),
            ],
        }],
        ..Report::default()
    })
}
