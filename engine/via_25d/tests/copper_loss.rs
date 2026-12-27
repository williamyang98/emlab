//! Vias whose copper has the loss of its skin effect, against exact answers and formulas.

use std::f64::consts::{LN_10, PI};

use pcb_stackup::CopperContent;
use rf_math::{Complex64, CopperSurface, ETA_0_SI, microstrip_hammerstad_jensen, stripline_cohn};
use via_25d::{Abcd, FeedEnd, FeedSegment, Via25dConfig, Via25dResults, ViaConfig, ViaPreset, run_sync, solve_sync};

/// Without loss in the board, to see that of the copper alone.
fn with_copper(preset: ViaPreset, roughness_m: Option<f64>) -> ViaConfig {
    let via = ViaConfig::from_preset(preset);
    ViaConfig { stackup: via.stackup.clone().without_loss(), copper_roughness_m: roughness_m, ..via }
}

/// Wheeler's rule: how much the inductance of a line grows when all of its copper recedes. `z0` is its impedance in
/// vacuum with copper that is this much deeper.
fn squares_per_m(z0: impl Fn(f64) -> f64) -> f64 {
    const DEEPER_M: f64 = 1e-8;
    (z0(DEEPER_M) - z0(-DEEPER_M)) / (2.0 * DEEPER_M) / ETA_0_SI
}

#[test]
fn a_microstrip_has_the_resistance_of_its_formula() {
    let mut via = with_copper(ViaPreset::FourLayer, Some(0.0));
    // The formula has no pour beside the trace
    for layer in via.pour_layer_indices() {
        via.stackup.set_copper_content(layer, CopperContent::SIGNAL, &mut None);
        via.layers.remove(&layer);
    }
    let trace = via.solve_feed_2d(FeedEnd::Entry).unwrap();
    let height_m = via.feed(FeedEnd::Entry).unwrap().height_m();
    let copper_m = via.stackup.layers[via.entry_layer].thickness_m;
    let formula = squares_per_m(|d| {
        let [w, h, t] = [trace.width_m - 2.0 * d, height_m + 2.0 * d, copper_m - 2.0 * d];
        microstrip_hammerstad_jensen(w, h, 1.0, t).unwrap().z0_ohms
    });
    eprintln!("{:.0} squares in a metre, {formula:.0} by the formula, {trace:?}", trace.squares_per_m);
    assert!((trace.squares_per_m / formula - 1.0).abs() < 0.05);
}

/// The trace is between a plane and a pour, which are further from it on one side than on the other.
#[test]
fn a_stripline_has_the_resistance_of_its_formula() {
    let via = with_copper(ViaPreset::SixLayerStriplineToStripline, Some(0.0));
    let trace = via.solve_feed_2d(FeedEnd::Entry).unwrap();
    let layers = &via.stackup.layers;
    let copper_m = layers[via.entry_layer].thickness_m;
    let ground = |i: &usize| layers[*i].is_ground();
    let above = (0..via.entry_layer).rev().find(ground).unwrap();
    let below = (via.entry_layer + 1..layers.len()).find(ground).unwrap();
    let height = |from: usize, to: usize| layers[from + 1..to].iter().map(|l| l.thickness_m).sum::<f64>();
    let heights = [height(via.entry_layer, below), height(above, via.entry_layer)];
    let formula = squares_per_m(|d| {
        let [h_below, h_above] = heights.map(|h| h + 2.0 * d);
        stripline_cohn(trace.width_m - 2.0 * d, h_below, 1.0, h_above, 1.0, copper_m - 2.0 * d).unwrap().z0_ohms
    });
    eprintln!("{:.0} squares in a metre, {formula:.0} by the formula, {heights:?} {trace:?}", trace.squares_per_m);
    assert!((trace.squares_per_m / formula - 1.0).abs() < 0.08);
}

/// A line of the telegrapher's equations.
#[test]
fn the_circuit_has_the_copper_of_each_trace() {
    let via = with_copper(ViaPreset::FourLayerToInner, Some(2e-6));
    let network = solve_sync(&Via25dConfig::from_via(via)).unwrap().network;
    for line in [network.entry_feed, network.exit_feed] {
        let squares_per_m = line.copper.unwrap().squares_per_m;
        for freq_hz in [1e9, 10e9, 40e9] {
            let surface = CopperSurface { conductivity_s_m: 5.8e7, roughness_m: 2e-6 };
            let jw = Complex64::i() * 2.0 * PI * freq_hz;
            let series = jw * (line.z0_ohms / line.vp_m_s) + surface.impedance_ohms(freq_hz) * squares_per_m;
            let shunt = jw / (line.z0_ohms * line.vp_m_s);
            let (gamma_l, z) = ((series * shunt).sqrt() * line.length_m, (series / shunt).sqrt());
            let exact = [gamma_l.cosh(), z * gamma_l.sinh(), gamma_l.sinh() / z, gamma_l.cosh()];
            let Abcd { a, b, c, d } = line.abcd(freq_hz);
            for (found, exact) in [a, b, c, d].into_iter().zip(exact) {
                assert!((found / exact - 1.0).norm() < 1e-6, "{found} instead of {exact} at {freq_hz:e} Hz");
            }
        }
    }
}

/// How much of a wave the resistance of a trace takes (dB).
fn lost_db(feed: &FeedSegment, freq_hz: f64) -> f64 {
    let ohms = feed.copper.unwrap().ohms_per_m(freq_hz).re * feed.length_m;
    20.0 / LN_10 * ohms / (2.0 * feed.z0_ohms)
}

/// The via loses energy at every frequency, all of it along the traces, and more of it with rough copper. What the
/// circuit is described by stays.
#[test]
fn a_via_with_copper_only_loses_energy() {
    std::thread::scope(|scope| {
        for preset in [ViaPreset::FourLayer, ViaPreset::FourLayerToInnerDifferential] {
            scope.spawn(move || {
                let [perfect, smooth, rough] = [None, Some(0.0), Some(3e-6)]
                    .map(|rz| run_sync(&Via25dConfig::from_via(with_copper(preset, rz))).unwrap());
                let runs = [&perfect, &smooth, &rough];
                for (k, &ghz) in perfect.sparams.freqs_ghz.iter().enumerate() {
                    let kept = |r: &Via25dResults| r.sparams.s11[k].norm_sqr() + r.sparams.s21[k].norm_sqr();
                    let [a, b, c] = runs.map(kept);
                    assert!(c < b && b < a.min(1.0), "{preset:?} at {ghz} GHz: {a} {b} {c}");
                }
                let mut lost = [[0.0; 2]; 2];
                for (row, ghz) in lost.iter_mut().zip([5.0, 20.0]) {
                    let k = perfect.sparams.freqs_ghz.partition_point(|&f| f < ghz);
                    let freq_hz = 1e9 * perfect.sparams.freqs_ghz[k];
                    // Of the power that isn't reflected, as that changes a little too
                    let kept = |r: &Via25dResults| {
                        r.sparams.s21[k].norm_sqr() / (1.0 - r.sparams.s11[k].norm_sqr())
                    };
                    for (lost, run) in row.iter_mut().zip([&smooth, &rough]) {
                        *lost = 10.0 * (kept(&perfect) / kept(run)).log10();
                        let network = &run.network;
                        let traces = lost_db(&network.entry_feed, freq_hz) + lost_db(&network.exit_feed, freq_hz);
                        eprintln!("{preset:?} at {ghz} GHz: {lost:.3} dB, {traces:.3} dB in the traces");
                        // The via reflects some of it at 20 GHz, which then crosses a trace again
                        let is_right = (0.9..if ghz < 10.0 { 1.1 } else { 1.6 }).contains(&(*lost / traces));
                        assert!(is_right, "{preset:?} at {ghz} GHz: {lost}, {traces}");
                    }
                }
                assert!(lost[1][1] / lost[1][0] > 1.5 && lost[0][1] / lost[0][0] > 1.2, "{lost:?}");
                let ends = runs.map(|r| r.tdr.entry_trace_ohms.unwrap());
                eprintln!("{preset:?}: the entry trace reads {ends:.2?} ohms");
                for run in [&smooth, &rough] {
                    let values = |r: &Via25dResults| r.network.inductance_and_capacitance();
                    assert_eq!(values(&perfect), values(run));
                    assert_eq!(perfect.circuit(), run.circuit());
                }
            });
        }
    });
}

#[test]
fn a_roughness_that_no_copper_has_is_refused() {
    let config = |rz| Via25dConfig::from_via(with_copper(ViaPreset::FourLayer, Some(rz)));
    config(5e-6).validate().unwrap();
    for rz in [-1e-6, 3e-3, f64::NAN] {
        let error = config(rz).validate().unwrap_err();
        assert!(error.contains("roughness") && error.contains("20 µm"), "{error}");
    }
}
