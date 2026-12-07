//! End-to-end validation test for the 10 GHz inset-fed rectangular microstrip patch antenna
//! scenario (broadband S11 frequency response + full-GPU NTFF far-field radiation pattern).

use ec_fdtd_scenarios::ScenarioId;
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn patch_antenna_10ghz_s11_and_gpu_ntff_radiation_pattern() {
    let ctx = get_test_context().await;
    let mut built = ScenarioId::PatchAntenna10Ghz
        .default_config()
        .build(ctx)
        .expect("build PatchAntenna10Ghz scenario");

    let target = built.target_steps();
    let report = built.run_and_evaluate(target).await;
    report.assert_all_passed("PatchAntenna10Ghz");

    assert_eq!(report.metrics.len(), 5);
    assert_eq!(report.plots.len(), 3);
}
