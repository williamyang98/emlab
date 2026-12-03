//! End-to-end 3D FDTD validation of microstrip characteristic impedance, effective permittivity,
//! dispersion, and matched 2-port S-parameters across 5 geometries (ported from
//! `test_microstrip_impedance.py`).

use ec_fdtd_scenarios::{
    ScenarioConfig,
    cases::microstrip_z0::{MicrostripSpec, MicrostripZ0Scenario},
    rf_math::median,
};
use gpu_common::tests::get_test_harness;
use ndarray::Array2;

#[pollster::test]
async fn microstrip_impedance_and_matched_sparams_across_five_geometries() {
    let (device, queue) = get_test_harness().await;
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
            .build(device.clone(), queue.clone())
            .expect("microstrip scenario should build");
        let report = built.run_and_evaluate(900).await;
        report.assert_all_passed(&name);
    }
}

#[pollster::test]
async fn impedance_decreases_monotonically_with_trace_width_and_shows_dispersion() {
    let (device, queue) = get_test_harness().await;
    let widths = [3usize, 7, 14];
    let mut measured_z0 = Vec::new();
    let mut fr4_50_eps_low = 0.0f64;
    let mut fr4_50_eps_high = 0.0f64;

    for w in widths {
        let spec = MicrostripSpec::volumetric(format!("w={w}"), w, 4, 0.2e-3, 4.4);
        let f_max = spec.quasi_static_fmax_hz();
        let (mut sim, scenario) = MicrostripZ0Scenario::build(device.clone(), queue.clone(), spec)
            .expect("microstrip scenario build");
        let dt = sim.setup().grid.dt as f64;
        let pulse = scenario.pulse_waveform();
        let wf = Array2::from_shape_vec((1, pulse.len()), pulse.to_vec()).unwrap();
        sim.run_with_waveforms(&wf, 64, Some(1)).unwrap();
        let raw = sim.read_probes().await;
        let net = scenario.extract_network(&raw, dt, 4096);

        let low_z: Vec<f64> = net
            .freqs_hz
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f >= 0.05 * f_max && f <= 0.20 * f_max)
            .map(|(k, _)| net.z0_port1[k].re)
            .collect();
        measured_z0.push(median(&low_z));

        if w == 7 {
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
