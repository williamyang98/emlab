//! End-to-end 3D FDTD validation of canonical Uniform Linear Phased Array (ULA) antenna
//! configurations (Balanis 4e Ch. 6; Mailloux 2e), ported from `demo_phased_array.py`:
//! - 4-element broadside ULA (`d = lambda/2`, `beta = 0 deg`)
//! - 4-element electronically steered ULA (`d = lambda/2`, `theta_0 = +30 deg`)
//! - 4-element unidirectional ordinary end-fire ULA (`d = lambda/4`, `theta_0 = +90 deg`)
//! - 4-element binomial zero-sidelobe array (`d = lambda/2`, weights `[1, 3, 3, 1]`)
//! - 3-element sparse array with grating lobe (`d = lambda`, `theta_0 = +20 deg`)

use ec_fdtd_scenarios::ScenarioId;
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn phased_array_canonical_configurations_match_balanis_and_exact_3d_theory() {
    let ctx = get_test_context().await;
    let ids = [
        ScenarioId::PhasedArrayBroadside,
        ScenarioId::PhasedArraySteered30,
        ScenarioId::PhasedArrayEndFire,
        ScenarioId::PhasedArrayBinomial,
        ScenarioId::PhasedArrayGratingLobe,
    ];

    for id in ids {
        let mut built = id
            .default_config()
            .build(ctx.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let steps = built.target_steps();
        let report = built.run_and_evaluate(steps).await;
        report.assert_all_passed(id.label());
    }
}
