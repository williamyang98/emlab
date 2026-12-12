//! End-to-end RF validation of zero-thickness 2D PEC microstrips, lumped load terminations,
//! lumped RC/LC circuits, and composable energy-decay auto-stop (ported from
//! `test_lumped_and_pec_microstrip.py`).

use ec_fdtd_scenarios::{
    DecayRunConfig, ScenarioId,
    cases::lumped_load::{LumpedLoad, LumpedLoadSpec},
    family::FamilyScenario,
    rf_math::{Complex64, compute_port_spectrum},
    run_scenario_until_decayed,
};
use gpu_common::tests::get_test_context;

/// Simulated time a line run may take to decay before the test fails.
const MAX_TIME_S: f64 = 2.0e-9;

#[pollster::test]
async fn zero_thickness_pec_microstrips_match_thin_strip_hj_with_decay_stop() {
    let ctx = get_test_context().await;
    for id in [ScenarioId::PecSheet50OhmFr4, ScenarioId::PecSheet85OhmFr4] {
        let mut built = id.default_config().build(ctx.clone()).expect("PEC sheet build");
        let (stop, report) = built.run_to_stop().await;
        assert!(stop.converged(), "[{}] failed to decay: {stop:?}", id.label());
        report.assert_all_passed(id.label());
    }
}

#[pollster::test]
async fn lumped_resistor_and_short_terminations_match_reflection_theory() {
    let ctx = get_test_context().await;

    // 1. Reference infinite matched line to extract exact discrete line impedance Z0(f).
    let (mut ref_sim, ref_sc) = FamilyScenario::<LumpedLoad>::build(
        LumpedLoadSpec::infinite_ref(),
        ctx.stream(Some("infinite_ref")),
    )
    .unwrap();
    let dt = ref_sim.dt();
    let pulse_s = ref_sc.run().pulse_waveform().len() as f64 * dt;
    let ref_stop = run_scenario_until_decayed(
        &mut ref_sim,
        &ref_sc,
        DecayRunConfig::after(pulse_s, -50.0, MAX_TIME_S),
    )
    .await;
    assert!(
        ref_stop.converged,
        "reference line failed to decay: {ref_stop:?}"
    );
    let (v_ref, i_ref) = ref_sc.run().port1.extract_vi_from_history();

    let measure_gamma = |spec: LumpedLoadSpec| {
        let ctx = ctx.clone();
        let v_ref = v_ref.clone();
        let i_ref = i_ref.clone();
        async move {
            let (mut sim, sc) =
                FamilyScenario::<LumpedLoad>::build(spec, ctx.stream(Some("load"))).unwrap();
            let stop = run_scenario_until_decayed(
                &mut sim,
                &sc,
                DecayRunConfig::after(pulse_s, -40.0, MAX_TIME_S),
            )
            .await;
            assert!(stop.converged, "load scenario failed to converge: {stop:?}");
            let (v_meas, _) = sc.run().port1.extract_vi_from_history();
            let nfft = (v_ref.len().max(v_meas.len()) * 2).next_power_of_two();
            let (_, v_ref_f, i_ref_f) = compute_port_spectrum(&v_ref, &i_ref, dt, 1, nfft);
            let z0_line: Vec<Complex64> = v_ref_f
                .iter()
                .zip(i_ref_f.iter())
                .map(|(&v, &i)| {
                    if i.norm() > 1e-30 {
                        v / i
                    } else {
                        Complex64::new(50.0, 0.0)
                    }
                })
                .collect();
            let (_, _, med_gamma) = sc.run().compute_reflection_spectrum(dt, Some(&z0_line), nfft);
            med_gamma
        }
    };

    // Matched 50-ohm lumped load -> low reflection
    let gamma_50 = measure_gamma(LumpedLoadSpec::matched_50ohm()).await;
    assert!(
        gamma_50 < 0.15,
        "matched 50-ohm load reflected too much: |Gamma|={gamma_50:.3}"
    );

    // Mismatched 150-ohm load on 50-ohm line -> |Gamma| ~ (150 - 50)/(150 + 50) = 0.50
    let gamma_150 = measure_gamma(LumpedLoadSpec::mismatched_150ohm()).await;
    assert!(
        (gamma_150 - 0.50).abs() < 0.08,
        "150-ohm load |Gamma|={gamma_150:.3}, expected ~0.50"
    );

    // PEC short -> near-total reflection
    let gamma_short = measure_gamma(LumpedLoadSpec::pec_short()).await;
    assert!(
        gamma_short > 0.92,
        "PEC short termination should reflect strongly: |Gamma|={gamma_short:.3}"
    );
}

#[pollster::test]
async fn lumped_rc_and_lc_scenarios_pass_evaluator() {
    let ctx = get_test_context().await;

    for id in [ScenarioId::LumpedRcStep, ScenarioId::LumpedLcResonator] {
        let mut built = id.default_config().build(ctx.clone()).unwrap();
        let (_, report) = built.run_to_stop().await;
        report.assert_all_passed(id.label());
    }
}
