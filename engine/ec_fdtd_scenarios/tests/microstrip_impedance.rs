//! End-to-end 3D FDTD validation of microstrip characteristic impedance, effective permittivity,
//! dispersion, and matched 2-port S-parameters across 5 geometries (ported from
//! `test_microstrip_impedance.py`).

use ec_fdtd_scenarios::{
    ScenarioConfig,
    cases::microstrip_z0::{MicrostripSpec, MicrostripZ0Scenario},
    flush_scenario_probes,
    rf_math::median,
    step_scenario,
};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn microstrip_impedance_and_matched_sparams_across_five_geometries() {
    let ctx = get_test_context().await;
    let specs = [
        MicrostripSpec::fr4_low_z_33ohm(),
        MicrostripSpec::fr4_standard_50ohm(),
        MicrostripSpec::fr4_high_z_80ohm(),
        MicrostripSpec::rogers_50ohm_fine_scale(),
        MicrostripSpec::air_microstrip_coarse_scale(),
    ];

    for spec in specs {
        let name = spec.label.clone();
        let mut built = ScenarioConfig::MicrostripZ0(spec)
            .build(ctx.clone())
            .expect("microstrip scenario should build");
        let report = built.run_and_evaluate(900).await;
        report.assert_all_passed(&name);
    }
}

#[pollster::test]
async fn impedance_decreases_monotonically_with_trace_width_and_shows_dispersion() {
    let ctx = get_test_context().await;
    let widths_mm = [0.6, 1.4, 2.8];
    let mut measured_z0 = Vec::new();
    let mut fr4_50_eps_low = 0.0f64;
    let mut fr4_50_eps_high = 0.0f64;

    for w in widths_mm {
        let spec = MicrostripSpec::volumetric(format!("w={w} mm"), w * 1e-3, 0.8e-3, 4.4, 0.2e-3);
        let f_max = spec.f_max_hz;
        let (mut sim, scenario) =
            MicrostripZ0Scenario::build(ctx.stream(Some("width_sweep")), spec)
                .expect("microstrip scenario build");
        let dt = sim.dt();
        let n_steps = scenario.pulse_waveform().len();
        step_scenario(&mut sim, &scenario, n_steps);
        flush_scenario_probes(&mut sim, &scenario).await;
        let net = scenario.extract_network(dt, 4096);

        let low_z: Vec<f64> = net
            .freqs_hz
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f >= 0.05 * f_max && f <= 0.20 * f_max)
            .map(|(k, _)| net.z0_port1[k].re)
            .collect();
        measured_z0.push(median(&low_z));

        if w == 1.4 {
            let low_eps: Vec<f64> = net
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f >= 0.05 * f_max && f <= 0.20 * f_max)
                .map(|(k, _)| net.eps_eff[k])
                .collect();
            let high_eps: Vec<f64> = net
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f >= 0.45 * f_max && f <= 0.65 * f_max)
                .map(|(k, _)| net.eps_eff[k])
                .collect();
            fr4_50_eps_low = median(&low_eps);
            fr4_50_eps_high = median(&high_eps);
        }
    }

    assert!(
        measured_z0[0] > measured_z0[1] && measured_z0[1] > measured_z0[2],
        "expected monotonic Z0 drop with width: {measured_z0:?}"
    );
    assert!(
        measured_z0[0] - measured_z0[2] > 30.0,
        "expected > 30 ohm Z0 span: {measured_z0:?}"
    );
    assert!(
        fr4_50_eps_high > fr4_50_eps_low && fr4_50_eps_high < 4.4,
        "expected physical FR-4 dispersion: low={fr4_50_eps_low:.3}, high={fr4_50_eps_high:.3}"
    );
}
