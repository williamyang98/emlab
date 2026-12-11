//! End-to-end validation test for the 10 GHz inset-fed rectangular microstrip patch antenna
//! scenario (broadband S11 frequency response + full-GPU NTFF far-field radiation pattern).

use ec_fdtd_scenarios::{
    DecayRunConfig, ScenarioConfig, ScenarioId, rf_math::gaussian_pulse_window_s,
};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn patch_antenna_10ghz_s11_and_gpu_ntff_radiation_pattern() {
    let ctx = get_test_context().await;
    let config = ScenarioId::PatchAntenna10Ghz.default_config();
    let ScenarioConfig::PatchAntenna(spec) = &config else {
        unreachable!("PatchAntenna10Ghz is a patch antenna")
    };
    let pulse_s = gaussian_pulse_window_s(spec.f_max_hz, 15.0, 5.0);
    let mut built = config.build(ctx).expect("build PatchAntenna10Ghz scenario");

    // Past the pulse until the patch has rung down 40 dB, in simulated time.
    let stop = built
        .run_until_decayed(DecayRunConfig::after(pulse_s, -40.0, 3.0e-9))
        .await;
    assert!(stop.converged, "patch failed to decay: {stop:?}");
    let report = built.evaluate();
    report.assert_all_passed("PatchAntenna10Ghz");

    assert_eq!(report.metrics.len(), 5);
    assert_eq!(report.plots.len(), 3);
}
