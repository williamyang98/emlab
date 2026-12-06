//! End-to-end RF validation of zero-thickness 2D PEC microstrips, lumped load terminations,
//! lumped RC/LC circuits, and composable energy-decay auto-stop (ported from
//! `test_lumped_and_pec_microstrip.py`).

use ec_fdtd_scenarios::{
    DecayRunConfig, Scenario, ScenarioConfig,
    cases::{
        lumped_circuits::{LumpedLcSpec, LumpedRcSpec},
        lumped_load::{LumpedLoadScenario, LumpedLoadSpec},
        microstrip_z0::{MicrostripSpec, MicrostripZ0Scenario},
    },
    rf_math::{Complex64, compute_port_spectrum},
    run_scenario_until_decayed,
};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn zero_thickness_pec_microstrips_match_thin_strip_hj_with_decay_stop() {
    let ctx = get_test_context().await;
    let specs = [
        MicrostripSpec::pec_sheet_50ohm_fr4(),
        MicrostripSpec::pec_sheet_high_z_85ohm_fr4(),
    ];

    for spec in specs {
        let name = spec.label.clone();
        let (mut sim, scenario) =
            MicrostripZ0Scenario::build(ctx.stream(Some("pec")), spec).unwrap();
        let dt = sim.dt();
        let pulse_len = scenario.pulse_waveform().len();

        let stop = run_scenario_until_decayed(
            &mut sim,
            &scenario,
            DecayRunConfig {
                decay_db: -50.0,
                min_steps: pulse_len,
                max_steps: 2560,
                check_interval: 128,
                consecutive_checks: 1,
            },
        )
        .await;
        assert!(stop.converged, "[{name}] failed to converge: {stop:?}");
        assert!(stop.steps_run < 2560, "[{name}] expected early stop");

        let report = scenario.evaluate(sim.current_step(), dt);
        report.assert_all_passed(&name);
    }
}

#[pollster::test]
async fn lumped_resistor_and_short_terminations_match_reflection_theory() {
    let ctx = get_test_context().await;

    // 1. Reference infinite matched line to extract exact discrete line impedance Z0(f).
    let (mut ref_sim, ref_sc) = LumpedLoadScenario::build(
        ctx.stream(Some("infinite_ref")),
        LumpedLoadSpec::infinite_ref(),
    )
    .unwrap();
    let dt = ref_sim.dt();
    let pulse_len = ref_sc.pulse_waveform().len();
    let ref_stop = run_scenario_until_decayed(
        &mut ref_sim,
        &ref_sc,
        DecayRunConfig {
            decay_db: -50.0,
            min_steps: pulse_len,
            max_steps: 2048,
            check_interval: 128,
            consecutive_checks: 1,
        },
    )
    .await;
    assert!(ref_stop.converged);
    let (v_ref, i_ref) = ref_sc.port1.extract_vi_from_history();

    let measure_gamma = |spec: LumpedLoadSpec| {
        let ctx = ctx.clone();
        let v_ref = v_ref.clone();
        let i_ref = i_ref.clone();
        async move {
            let (mut sim, sc) =
                LumpedLoadScenario::build(ctx.stream(Some("load")), spec).unwrap();
            let stop = run_scenario_until_decayed(
                &mut sim,
                &sc,
                DecayRunConfig {
                    decay_db: -40.0,
                    min_steps: pulse_len,
                    max_steps: 2560,
                    check_interval: 128,
                    consecutive_checks: 1,
                },
            )
            .await;
            assert!(stop.converged, "load scenario failed to converge: {stop:?}");
            let (v_meas, _) = sc.port1.extract_vi_from_history();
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
            let (_, _, med_gamma) = sc.compute_reflection_spectrum(dt, Some(&z0_line), nfft);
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

    let mut rc = ScenarioConfig::LumpedRc(LumpedRcSpec::default())
        .build(ctx.clone())
        .unwrap();
    let rc_report = rc.run_and_evaluate(400).await;
    rc_report.assert_all_passed("lumped_rc");

    let mut lc = ScenarioConfig::LumpedLc(LumpedLcSpec::default())
        .build(ctx)
        .unwrap();
    let lc_report = lc.run_and_evaluate(1024).await;
    lc_report.assert_all_passed("lumped_lc");
}
