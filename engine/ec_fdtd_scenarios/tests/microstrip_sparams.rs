//! End-to-end 3D FDTD validation of 2-port S-parameters on a stepped-impedance microstrip
//! (ported from `test_microstrip_sparams.py`).

use ec_fdtd_scenarios::{
    Scenario,
    cases::stepped_sparams::{SteppedMicrostripScenario, SteppedMicrostripSpec},
    rf_math::{cascaded_line_sparams, extract_thru_deembedded_sparams},
};
use gpu_common::tests::get_test_harness;
use ndarray::Array2;

#[pollster::test]
async fn stepped_impedance_microstrip_sparams_match_analytical_abcd() {
    let (device, queue) = get_test_harness().await;
    let step_spec = SteppedMicrostripSpec::default();
    let thru_spec = step_spec.thru_reference();

    // 1. Uniform feed thru line reference.
    let (mut sim_thru, sc_thru) =
        SteppedMicrostripScenario::build(device.clone(), queue.clone(), thru_spec).unwrap();
    let dt = sim_thru.setup().grid.dt as f64;
    let pulse = sc_thru.pulse_waveform();
    let wf = Array2::from_shape_vec((1, pulse.len()), pulse.to_vec()).unwrap();
    sim_thru.run_with_waveforms(&wf, 64, Some(1)).unwrap();
    let raw_thru = sim_thru.read_probes().await;
    let net_thru = sc_thru.extract_network(&raw_thru, dt, None, 4096);

    // 2. Stepped-impedance DUT referenced to feed line impedance.
    let (mut sim_dut, sc_dut) =
        SteppedMicrostripScenario::build(device, queue, step_spec.clone()).unwrap();
    sim_dut.run_with_waveforms(&wf, 64, Some(1)).unwrap();
    let raw_dut = sim_dut.read_probes().await;
    let net_dut = sc_dut.extract_network(&raw_dut, dt, Some(net_thru.z_ref_ohms), 4096);

    let (s11_thru, s21_thru) = extract_thru_deembedded_sparams(&net_dut, &net_thru);

    // 3. Analytical 2-port ABCD reference.
    let feed_hj = step_spec.feed_analytics().unwrap();
    let sec_hj = step_spec.section_analytics().unwrap();
    let (s11_theory, s21_theory) = cascaded_line_sparams(
        &net_dut.freqs_hz,
        feed_hj.z0_ohms,
        sec_hj.z0_ohms,
        sec_hj.eps_eff,
        step_spec.section_length_m(),
        step_spec.feed_length_between_ports_m(),
        Some(feed_hj.eps_eff),
    );

    let mut band_count = 0usize;
    let mut max_s11_pw_thru = 0.0f64;
    let mut max_s21_pw_thru = 0.0f64;
    let mut max_s11_th = 0.0f64;
    let mut max_s21_th = 0.0f64;
    let mut min_pow = f64::INFINITY;
    let mut max_pow = 0.0f64;
    let mut qtr_peak = 0.0f64;
    let mut half_dip = f64::INFINITY;

    for (k, &f) in net_dut.freqs_hz.iter().enumerate() {
        let s11_pw = net_dut.s11[k].norm();
        let s21_pw = net_dut.s21[k].norm();
        if (1.0e9..=7.0e9).contains(&f) {
            band_count += 1;
            max_s11_pw_thru = max_s11_pw_thru.max((s11_pw - s11_thru[k].norm()).abs());
            max_s21_pw_thru = max_s21_pw_thru.max((s21_pw - s21_thru[k].norm()).abs());
            max_s11_th = max_s11_th.max((s11_pw - s11_theory[k].norm()).abs());
            max_s21_th = max_s21_th.max((s21_pw - s21_theory[k].norm()).abs());
            let p = s11_pw * s11_pw + s21_pw * s21_pw;
            min_pow = min_pow.min(p);
            max_pow = max_pow.max(p);
        }
        if (4.5e9..=7.0e9).contains(&f) {
            qtr_peak = qtr_peak.max(s11_pw);
        }
        if (9.5e9..=12.5e9).contains(&f) {
            half_dip = half_dip.min(s11_pw);
        }
    }

    assert!(band_count >= 5);
    assert!(max_s11_pw_thru < 0.03, "S11 power-wave vs thru diff={max_s11_pw_thru:.4}");
    assert!(max_s21_pw_thru < 0.04, "S21 power-wave vs thru diff={max_s21_pw_thru:.4}");
    assert!(max_s11_th < 0.06, "S11 vs ABCD diff={max_s11_th:.4}");
    assert!(max_s21_th < 0.06, "S21 vs ABCD diff={max_s21_th:.4}");
    assert!(qtr_peak > 0.48, "expected quarter-wave peak > 0.48, got {qtr_peak:.3}");
    assert!(half_dip < 0.15, "expected half-wave dip < 0.15, got {half_dip:.3}");
    assert!(min_pow > 0.92 && max_pow < 1.09, "power balance={min_pow:.3}..{max_pow:.3}");

    // Also verify the Scenario::evaluate report passes directly!
    let report = sc_dut.evaluate(&raw_dut, dt);
    report.assert_all_passed("stepped_impedance_microstrip");
}
