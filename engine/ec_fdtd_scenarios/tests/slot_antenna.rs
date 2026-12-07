//! End-to-end validation test for the 10 GHz half-wave rectangular slot antenna scenario
//! (Babinet dual of a half-wave dipole: broadband Norton-fed S11/Z_in + bidirectional GPU NTFF
//! radiation pattern).

use ec_fdtd_scenarios::ScenarioId;
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn slot_antenna_10ghz_s11_booker_impedance_and_gpu_ntff_pattern() {
    let ctx = get_test_context().await;
    let mut built = ScenarioId::SlotAntenna10Ghz
        .default_config()
        .build(ctx)
        .expect("build SlotAntenna10Ghz scenario");

    let target = built.target_steps();
    let report = built.run_and_evaluate(target).await;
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
