//! End-to-end validation test for the 10 GHz half-wave rectangular slot antenna scenario
//! (Babinet dual of a half-wave dipole: broadband Norton-fed S11/Z_in + bidirectional GPU NTFF
//! radiation pattern).

use ec_fdtd_scenarios::{
    DecayRunConfig, ScenarioConfig, ScenarioId, rf_math::gaussian_pulse_window_s,
};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn slot_antenna_10ghz_s11_booker_impedance_and_gpu_ntff_pattern() {
    let ctx = get_test_context().await;
    let config = ScenarioId::SlotAntenna10Ghz.default_config();
    let ScenarioConfig::SlotAntenna(spec) = &config else {
        unreachable!("SlotAntenna10Ghz is a slot antenna")
    };
    let pulse_s = gaussian_pulse_window_s(spec.f_max_hz, 20.0, 4.5);
    let mut built = config.build(ctx).expect("build SlotAntenna10Ghz scenario");

    // Past the pulse until the slot has rung down 40 dB, in simulated time.
    let stop = built
        .run_until_decayed(DecayRunConfig::after(pulse_s, -40.0, 3.0e-9))
        .await;
    assert!(stop.converged, "slot failed to decay: {stop:?}");
    let report = built.evaluate();
    println!("SlotAntenna10Ghz summary: {}", report.summary);
    for m in &report.metrics {
        println!(
            "  [{:?}] {}: measured={} | expected={} | err={}",
            m.status, m.name, m.measured, m.expected, m.error
        );
    }
    report.assert_all_passed("SlotAntenna10Ghz");

    assert_eq!(report.metrics.len(), 6);
    assert_eq!(report.plots.len(), 3);
}
