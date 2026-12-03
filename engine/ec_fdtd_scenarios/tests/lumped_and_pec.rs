//! End-to-end RF validation of zero-thickness 2D PEC microstrips, lumped load terminations,
//! lumped RC/LC circuits, and energy-decay auto-stop (ported from
//! `test_lumped_and_pec_microstrip.py`).

use ec_fdtd_3d::simulation::DecayStopConfig;
use ec_fdtd_scenarios::{
    Scenario, ScenarioConfig,
    cases::{
        lumped_circuits::{LumpedLcSpec, LumpedRcSpec},
        lumped_load::{LumpedLoadScenario, LumpedLoadSpec},
        microstrip_z0::{MicrostripSpec, MicrostripZ0Scenario},
    },
    rf_math::{Complex64, compute_port_spectrum},
};
use gpu_common::tests::get_test_harness;
use ndarray::Array2;

#[pollster::test]
async fn zero_thickness_pec_microstrips_match_thin_strip_hj_with_decay_stop() {
    let (device, queue) = get_test_harness().await;
    let specs = [
        MicrostripSpec::pec_sheet_50ohm_fr4(),
        MicrostripSpec::pec_sheet_high_z_85ohm_fr4(),
    ];

    for spec in specs {
        let name = spec.label.clone();
        let (mut sim, scenario) =
            MicrostripZ0Scenario::build(device.clone(), queue.clone(), spec).unwrap();
        let dt = sim.setup().grid.dt as f64;
        let pulse = scenario.pulse_waveform();
        let wf = Array2::from_shape_vec((1, pulse.len()), pulse.to_vec()).unwrap();

        let stop = sim
            .run_with_waveforms_until_decayed(
                &wf,
                DecayStopConfig {
                    decay_db: -50.0,
                    min_steps: pulse.len(),
                    max_steps: 2560,
                    check_every: 128,
                    batch_size: 64,
                    record_stride: Some(1),
                },
            )
            .await
            .expect("decay stop should succeed");
        assert!(stop.converged, "[{name}] failed to converge: {stop:?}");
        assert!(stop.steps_run < 2560, "[{name}] expected early stop");

        let raw = sim.read_probes().await;
        let report = scenario.evaluate(&raw, dt);
        report.assert_all_passed(&name);
    }
}

#[pollster::test]
async fn lumped_resistor_and_short_terminations_match_reflection_theory() {
    let (device, queue) = get_test_harness().await;

    // 1. Reference infinite matched line to extract exact discrete line impedance Z0(f).
    let (mut ref_sim, ref_sc) =
        LumpedLoadScenario::build(device.clone(), queue.clone(), LumpedLoadSpec::infinite_ref())
            .unwrap();
    let dt = ref_sim.setup().grid.dt as f64;
    let pulse = ref_sc.pulse_waveform().to_vec();
    let wf = Array2::from_shape_vec((1, pulse.len()), pulse.clone()).unwrap();
    let ref_stop = ref_sim
        .run_with_waveforms_until_decayed(
            &wf,
            DecayStopConfig {
                decay_db: -50.0,
                min_steps: pulse.len(),
                max_steps: 2048,
                check_every: 128,
                batch_size: 64,
                record_stride: Some(1),
            },
        )
        .await
        .unwrap();
    assert!(ref_stop.converged);
    let raw_ref = ref_sim.read_probes().await;
    let (v_ref, i_ref) = ref_sc.port1.extract_vi(&raw_ref);

    let measure_gamma = |spec: LumpedLoadSpec| {
        let device = device.clone();
        let queue = queue.clone();
        let wf = wf.clone();
        let v_ref = v_ref.clone();
        let i_ref = i_ref.clone();
        async move {
            let (mut sim, sc) = LumpedLoadScenario::build(device, queue, spec).unwrap();
            let stop = sim
                .run_with_waveforms_until_decayed(
                    &wf,
                    DecayStopConfig {
                        decay_db: -40.0,
                        min_steps: wf.ncols(),
                        max_steps: 2560,
                        check_every: 128,
                        batch_size: 64,
                        record_stride: Some(1),
                    },
                )
                .await
                .unwrap();
            assert!(stop.converged, "load scenario failed to converge: {stop:?}");
            let raw = sim.read_probes().await;
            let nfft = (v_ref.len().max(raw.nrows()) * 2).next_power_of_two();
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
            let (_, _, med_gamma) = sc.compute_reflection_spectrum(&raw, dt, Some(&z0_line), nfft);
            med_gamma
        }
    };

    // Matched 50-ohm lumped load -> low reflection
    let gamma_50 = measure_gamma(LumpedLoadSpec::matched_50ohm()).await;
    assert!(gamma_50 < 0.15, "matched 50-ohm load reflected too much: |Gamma|={gamma_50:.3}");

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
    let (device, queue) = get_test_harness().await;

    let mut rc = ScenarioConfig::LumpedRc(LumpedRcSpec::default())
        .build(device.clone(), queue.clone())
        .unwrap();
    let rc_report = rc.run_and_evaluate(400).await;
    rc_report.assert_all_passed("lumped_rc");

    let mut lc = ScenarioConfig::LumpedLc(LumpedLcSpec::default())
        .build(device, queue)
        .unwrap();
    let lc_report = lc.run_and_evaluate(1024).await;
    lc_report.assert_all_passed("lumped_lc");
}
