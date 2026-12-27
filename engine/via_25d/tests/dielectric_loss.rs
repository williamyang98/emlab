//! Vias whose dielectrics have a loss tangent, against exact answers, a formula and a second way to calculate it.

use std::f64::consts::PI;

use pcb_stackup::CopperContent;
use rf_math::{C0_SI, Complex64, microstrip_hammerstad_jensen, permittivity_with_loss};
use via_25d::{Abcd, FeedEnd, LayerCapacitance, SolvedVia25d, Via25dConfig, ViaConfig, ViaPreset, run_sync, solve_sync};

const LOSS_TANGENT: f64 = 0.02;

/// `via` with the loss tangent in all its dielectrics, and perfect copper.
fn with_loss(mut via: ViaConfig, loss_tangent: f64) -> ViaConfig {
    via.copper_roughness_m = None;
    via.stackup.set_loss_tangent(Some(loss_tangent as f32));
    via
}

/// `via` with every relative permittivity times `by`.
fn with_permittivity(mut via: ViaConfig, by: f64) -> ViaConfig {
    for layer in 0..via.stackup.layers.len() {
        if let Some(epsilon_r) = via.stackup.layer_epsilon_r(layer) {
            via.stackup.set_layer_epsilon_r(layer, by * epsilon_r);
        }
    }
    via
}

fn solve(via: ViaConfig) -> SolvedVia25d {
    solve_sync(&Via25dConfig::from_via(via)).unwrap()
}

/// A trace between two planes has all its field in the board.
#[test]
fn a_line_in_one_dielectric_is_exact() {
    let via = ViaConfig::from_preset(ViaPreset::FourLayerToInner);
    let epsilon_r = via.stackup.layer_epsilon_r(1).unwrap();
    let line = solve(with_loss(via, LOSS_TANGENT)).network.exit_feed;
    assert!((line.loss_tangent / LOSS_TANGENT - 1.0).abs() < 1e-6, "{}", line.loss_tangent);
    for freq_hz in [1e9, 10e9, 40e9] {
        let index = permittivity_with_loss(epsilon_r, LOSS_TANGENT, freq_hz).sqrt();
        let jkl = Complex64::i() * 2.0 * PI * freq_hz / C0_SI * index * line.length_m;
        let z = line.z0_ohms * epsilon_r.sqrt() / index;
        let exact = [jkl.cosh(), z * jkl.sinh(), jkl.sinh() / z, jkl.cosh()];
        let Abcd { a, b, c, d } = line.abcd(freq_hz);
        for (found, exact) in [a, b, c, d].into_iter().zip(exact) {
            assert!((found / exact - 1.0).norm() < 1e-3, "{found} instead of {exact} at {freq_hz:e} Hz");
        }
        let lost_db = -20.0 * (-jkl).exp().norm().log10();
        eprintln!("{:4.0} GHz: {lost_db:.3} dB over {:.2} mm", 1e-9 * freq_hz, 1e3 * line.length_m);
    }
}

/// Only the part of the field that is in the board has loss.
#[test]
fn a_microstrip_has_the_loss_of_its_formula() {
    let mut via = ViaConfig::from_preset(ViaPreset::FourLayer);
    // The formula has no pour beside the trace
    for layer in via.pour_layer_indices() {
        via.stackup.set_copper_content(layer, CopperContent::SIGNAL, &mut None);
        via.layers.remove(&layer);
    }
    let via = with_loss(via, LOSS_TANGENT);
    let trace = via.solve_feed_2d(FeedEnd::Entry).unwrap();
    let height_m = via.feed(FeedEnd::Entry).unwrap().height_m();
    let copper_m = via.stackup.layers[via.entry_layer].thickness_m;
    let er = via.stackup.layer_epsilon_r(1).unwrap();
    let eps_eff = microstrip_hammerstad_jensen(trace.width_m, height_m, er, copper_m).unwrap().eps_eff;
    let formula = LOSS_TANGENT * er * (eps_eff - 1.0) / (eps_eff * (er - 1.0));
    eprintln!("{:.5} and {formula:.5} from the formula, {:?}", trace.loss_tangent, trace);
    assert!((trace.loss_tangent / formula - 1.0).abs() < 0.03, "{} instead of {formula}", trace.loss_tangent);
}

/// The loss of a trace or pad is how much its capacitance grows with the permittivity of what is around it.
#[test]
fn the_loss_of_each_part_is_how_its_capacitance_grows() {
    const STEP: f64 = 0.01;
    for preset in [ViaPreset::SixLayerStub, ViaPreset::FourLayerDifferential] {
        let mut via = ViaConfig::from_preset(preset);
        // The same traces in each
        via.pin_feeds(solve(via.clone()).feeds());
        let lossy = solve(with_loss(via.clone(), LOSS_TANGENT));
        let [less, more] = [1.0 - STEP, 1.0 + STEP].map(|by| solve(with_permittivity(via.clone(), by)));
        let slope = |of: &dyn Fn(&SolvedVia25d) -> f64| (of(&more) - of(&less)) / (2.0 * STEP);

        let whole = lossy.network.layer_caps.iter().map(LayerCapacitance::excess_f).sum::<f64>();
        for (i, cap) in lossy.network.layer_caps.iter().enumerate() {
            let grows = LOSS_TANGENT * slope(&|solved| solved.network.layer_caps[i].excess_f());
            eprintln!("{preset:?} layer {}: {:.3} fF, loss tangent {:.5}", cap.layer, 1e15 * cap.excess_f(), cap.loss_tangent());
            assert!((cap.excess_loss_f - grows).abs() < 1e-3 * LOSS_TANGENT * whole, "{cap:?}: {grows:e}");
        }
        for end in 0..2 {
            // C is proportional to eps_eff
            let grows = LOSS_TANGENT * slope(&|solved| solved.feeds()[end].eps_eff) / lossy.feeds()[end].eps_eff;
            let found = lossy.feeds()[end].loss_tangent;
            assert!((found / grows - 1.0).abs() < 1e-3, "{found} instead of {grows}");
        }
    }
}

/// The via loses energy at every frequency, most of it along the traces. What the circuit is described by stays.
#[test]
fn a_via_with_loss_only_loses_energy() {
    std::thread::scope(|scope| {
        for preset in [ViaPreset::FourLayer, ViaPreset::SixLayerStub, ViaPreset::FourLayerToInnerDifferential] {
            scope.spawn(move || {
                let via = ViaConfig::from_preset(preset);
                let without = with_loss(via.clone(), 0.0);
                let plain = run_sync(&Via25dConfig::from_via(without)).unwrap();
                let lossy = run_sync(&Via25dConfig::from_via(with_loss(via, LOSS_TANGENT))).unwrap();
                for (k, &ghz) in lossy.sparams.freqs_ghz.iter().enumerate() {
                    let kept = |r: &via_25d::Via25dResults| r.sparams.s11[k].norm_sqr() + r.sparams.s21[k].norm_sqr();
                    assert!(kept(&lossy) < kept(&plain).min(1.0), "{preset:?} at {ghz} GHz");
                }
                // The first points above 5 and 10 GHz
                let points = [5.0, 10.0].map(|ghz| lossy.sparams.freqs_ghz.partition_point(|&f| f < ghz));
                let ghz = points.map(|k| lossy.sparams.freqs_ghz[k]);
                let db = |r: &via_25d::Via25dResults, k: usize| 20.0 * r.sparams.s21[k].norm().log10();
                let [low, high] = points.map(|k| db(&plain, k) - db(&lossy, k));
                let trace = |feed: &via_25d::FeedSegment| {
                    let wavelengths = ghz[1] * 1e9 * feed.length_m / feed.vp_m_s;
                    PI * feed.loss_tangent * wavelengths * 20.0 / std::f64::consts::LN_10
                };
                let traces = trace(&lossy.network.entry_feed) + trace(&lossy.network.exit_feed);
                let ends = [&plain, &lossy].map(|r| [r.tdr.entry_trace_ohms.unwrap(), r.tdr.exit_trace_ohms.unwrap()]);
                eprintln!("{preset:?}: {low:.3}, {high:.3} dB at {ghz:.1?} GHz, {traces:.3} in traces, TDR {ends:.2?}");
                assert!(high > low && (1.0..1.6).contains(&(high / traces)), "{preset:?}: {low} {high} {traces}");
                // The circuit is described by its values without loss
                let values = |r: &via_25d::Via25dResults| r.network.inductance_and_capacitance();
                assert_eq!(values(&plain), values(&lossy));
                assert_eq!(plain.circuit(), lossy.circuit());
            });
        }
    });
}

#[test]
fn more_loss_than_the_material_can_have_is_refused() {
    let config = |tan| Via25dConfig::from_via(with_loss(ViaConfig::from_preset(ViaPreset::FourLayer), tan));
    config(0.4).validate().unwrap();
    let error = config(0.5).validate().unwrap_err();
    assert!(error.contains("loss tangent") && error.contains("0.46"), "{error}");
}
