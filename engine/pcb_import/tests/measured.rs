//! The 2.5D profile against measured boards, in `data/measured`. Their READMEs say what is known about each.
//!
//! Real boards differ from their files, and the profile has no losses or connectors. So these tests allow more than those
//! against 3D. When one fails, compare with 3D first: a solver must not be adjusted until it fits a single board.

use std::{f64::consts::PI, fs, path::PathBuf};

use pcb_import::{BadFiles, CrossSectionConfig, TraceProfileResults, analyze_trace_single_ended, load_gerber_dir};
use rf_math::Complex64;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    net: String,
    port_1_mm: [f64; 2],
    port_2_mm: [f64; 2],
}

fn folder(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/measured").join(case)
}

/// The frequencies (Hz) and S11 of a one-port Touchstone file in MHz with real and imaginary parts.
fn measured_s11(case: &str) -> (Vec<f64>, Vec<Complex64>) {
    let text = fs::read_to_string(folder(case).join("measured.s1p")).unwrap();
    assert!(text.lines().any(|line| line == "# MHz S RI R 50"));
    let rows = text.lines().filter(|line| !line.starts_with(['!', '#']));
    rows.map(|line| {
        let row: Vec<f64> = line.split_whitespace().map(|word| word.parse().unwrap()).collect();
        (row[0] * 1e6, Complex64::new(row[1], row[2]))
    })
    .unzip()
}

fn profile(case: &str, branches: bool) -> TraceProfileResults {
    let board = load_gerber_dir(&folder(case).join("gerbers"), None, BadFiles::Reject).unwrap();
    let text = fs::read_to_string(folder(case).join("case.json")).unwrap();
    let case: Case = serde_json::from_str(&text).unwrap();
    let config = CrossSectionConfig { branches, ..Default::default() };
    let results = analyze_trace_single_ended(&board, &case.net, &config).unwrap();
    let length_mm = (case.port_2_mm[0] - case.port_1_mm[0]).hypot(case.port_2_mm[1] - case.port_1_mm[1]);
    assert!((results.total_length_m * 1e3 - length_mm).abs() < 0.01, "{}", results.total_length_m);
    results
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
#[test]
fn a_short_stub_reflects_as_measured() {
    let case = "antmicro_si_board/stub_short";
    let (freqs_hz, raw) = measured_s11(case);
    // A cable of the measurement makes a ripple with this period
    let measured = smooth(&freqs_hz, &raw, 0.264e9);
    let with = profile(case, true);
    let line_ohms = with.samples[0].primary_z_ohms();
    assert!((line_ohms - 50.0).abs() < 2.5, "Antmicro designed it for 50 ohms: {line_ohms}");

    let difference = |results: &TraceProfileResults| {
        let pairs = freqs_hz.iter().zip(&measured).filter(|(f, _)| **f >= 0.3e9);
        rms(pairs.map(|(&f, s11)| s11.norm() - s11_at(results, f).norm()))
    };
    let (is, without) = (difference(&with), difference(&profile(case, false)));
    assert!(is < 0.15 && without > 0.4, "{is} with the branch, {without} without");

    let highest = |s11: &dyn Fn(usize) -> f64| (0..freqs_hz.len()).max_by(|&a, &b| s11(a).total_cmp(&s11(b))).unwrap();
    let peak_hz = freqs_hz[highest(&|i| measured[i].norm())];
    let ours_hz = freqs_hz[highest(&|i| s11_at(&with, freqs_hz[i]).norm())];
    // 3D has the same as the profile, so about 9 % of this is from the board or the measurement
    assert!((ours_hz / peak_hz - 1.0).abs() < 0.12, "{ours_hz:e} is measured at {peak_hz:e}");

    // The slope of the phase is the delay to the branch and back
    let turn = |s11: &dyn Fn(usize) -> Complex64| {
        let mut points = (0..freqs_hz.len()).filter(|&i| freqs_hz[i] >= 2.0e9).map(s11);
        let mut last = points.next().unwrap();
        points.map(|s| (s / std::mem::replace(&mut last, s)).arg()).sum::<f64>()
    };
    let delays = [turn(&|i| measured[i]), turn(&|i| s11_at(&with, freqs_hz[i]))].map(|t| -t / (2.0 * PI * 4.0e9));
    assert!((delays[0] - delays[1]).abs() < 30e-12, "{delays:?}");
}
