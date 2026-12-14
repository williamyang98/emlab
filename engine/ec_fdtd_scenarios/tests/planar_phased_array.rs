//! End-to-end 3D FDTD validation of a 2D Planar Microstrip Patch Phased Array (`4×4` patches on
//! Rogers RO4350B dielectric + finite PEC ground plane with coaxial probe feeds and full-GPU NTFF
//! elevation + azimuth + 3D far-field evaluation):
//! - Broadside (`theta_0 = 0 deg`, `phi_0 = 0 deg`)
//! - 2D Diagonal Steered (`theta_0 = 30 deg`, `phi_0 = 45 deg`)

use ec_fdtd_scenarios::ScenarioId;
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn linear_1d_patch_phased_array_variants_match_balanis() {
    let ctx = get_test_context().await;
    let ids = [
        ScenarioId::PhasedArrayBroadside,
        ScenarioId::PhasedArraySteered30,
        ScenarioId::PhasedArrayBinomial,
        ScenarioId::PhasedArrayGratingLobe,
    ];

    for id in ids {
        let mut built = id
            .default_config()
            .build(ctx.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let (_, report) = built.run_to_stop().await;
        println!("\n=== {} ===\n{}", id.label(), report.summary);
        for m in &report.metrics {
            println!(
                "  [{:?}] {:26} : {:16} | target {:20} ({})",
                m.status, m.name, m.measured, m.expected, m.error
            );
        }
        report.assert_all_passed(id.label());
    }
}

#[pollster::test]
async fn planar_2d_patch_phased_array_steers_in_elevation_and_azimuth() {
    let ctx = get_test_context().await;
    let ids = [
        ScenarioId::PlanarArrayBroadside,
        ScenarioId::PlanarArraySteered30x45,
    ];

    for id in ids {
        let mut built = id
            .default_config()
            .build(ctx.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let (_, report) = built.run_to_stop().await;
        println!("\n=== {} ===\n{}", id.label(), report.summary);
        for m in &report.metrics {
            println!(
                "  [{:?}] {:26} : {:16} | target {:20} ({})",
                m.status, m.name, m.measured, m.expected, m.error
            );
        }
        report.assert_all_passed(id.label());
    }
}
