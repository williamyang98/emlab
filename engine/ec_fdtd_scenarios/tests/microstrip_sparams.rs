//! End-to-end 3D FDTD validation of 2-port S-parameters on a stepped-impedance microstrip
//! (ported from `test_microstrip_sparams.py`).

use ec_fdtd_scenarios::{
    DecayRunConfig, Scenario, StopRule,
    cases::stepped_sparams::{SteppedMicrostrip, SteppedMicrostripScenario, SteppedMicrostripSpec},
    family::{FamilyScenario, ScenarioFamily},
    flush_scenario_probes,
    rf_math::{cascaded_line_sparams, extract_thru_deembedded_sparams},
    run_scenario_until_decayed, step_scenario,
};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn stepped_impedance_microstrip_sparams_match_analytical_abcd() {
    let ctx = get_test_context().await;
    let step_spec = SteppedMicrostripSpec::default();
    // 1. Stepped-impedance DUT, run past its pulse until the domain energy decays as its stop rule
    //    says (in simulated time, so the same on any mesh).
    let (mut sim_dut, sc_dut) =
        FamilyScenario::<SteppedMicrostrip>::build(step_spec.clone(), ctx.stream(Some("dut")))
            .unwrap();
    let dt = sim_dut.dt();
    let StopRule::EnergyDecay {
        decay_db,
        max_time_s,
    } = SteppedMicrostrip::stop_rule(&step_spec)
    else {
        unreachable!("the stepped line stops on energy decay")
    };
    let pulse_s = sc_dut.pulse_duration_s(dt).unwrap_or(0.0);
    let stop = run_scenario_until_decayed(
        &mut sim_dut,
        &sc_dut,
        DecayRunConfig::after(pulse_s, decay_db, max_time_s),
    )
    .await;
    assert!(stop.converged, "stepped line failed to decay: {stop:?}");

    // 2. Uniform feed thru line reference on the DUT's grid, run for exactly as many steps so
    //    both spectra share their frequency bins.
    let (mut sim_thru, thru) =
        SteppedMicrostripScenario::build_thru(ctx.stream(Some("thru")), &step_spec).unwrap();
    let sc_thru = FamilyScenario::<SteppedMicrostrip>::from_run(step_spec.thru_reference(), thru);
    assert_eq!(sim_thru.dt(), dt);
    step_scenario(&mut sim_thru, &sc_thru, stop.steps_run);
    flush_scenario_probes(&mut sim_thru, &sc_thru).await;
    let net_thru = sc_thru.run().extract_network(dt, None, 4096);
    let net_dut = sc_dut.run().extract_network(dt, Some(net_thru.z_ref_ohms), 4096);

    let (s11_thru, s21_thru) = extract_thru_deembedded_sparams(&net_dut, &net_thru);

    // 3. Analytical 2-port ABCD reference.
    let feed_hj = step_spec.feed_analytics().unwrap();
    let sec_hj = step_spec.section_analytics().unwrap();
    let (s11_theory, s21_theory) = cascaded_line_sparams(
        &net_dut.freqs_hz,
        feed_hj.z0_ohms,
        sec_hj.z0_ohms,
        sec_hj.eps_eff,
        step_spec.section_length_m,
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
    assert!(
        max_s11_pw_thru < 0.03,
        "S11 power-wave vs thru diff={max_s11_pw_thru:.4}"
    );
    assert!(
        max_s21_pw_thru < 0.04,
        "S21 power-wave vs thru diff={max_s21_pw_thru:.4}"
    );
    assert!(max_s11_th < 0.06, "S11 vs ABCD diff={max_s11_th:.4}");
    assert!(max_s21_th < 0.06, "S21 vs ABCD diff={max_s21_th:.4}");
    assert!(
        qtr_peak > 0.48,
        "expected quarter-wave peak > 0.48, got {qtr_peak:.3}"
    );
    assert!(
        half_dip < 0.15,
        "expected half-wave dip < 0.15, got {half_dip:.3}"
    );
    assert!(
        min_pow > 0.92 && max_pow < 1.09,
        "power balance={min_pow:.3}..{max_pow:.3}"
    );

    let report = sc_dut.evaluate(sim_dut.current_step(), dt);
    report.assert_all_passed("stepped_impedance_microstrip");
}
