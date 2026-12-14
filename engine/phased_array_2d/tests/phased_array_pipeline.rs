//! Pure-CPU meshing tests and GPU end-to-end tests for the `phased_array_2d` pipeline:
//! `PhasedArrayConfig -> ContinuousScene -> Mesher -> (DiscreteScene, MeshReport) -> Simulation -> PhasedArrayResults`.

use gpu_common::tests::get_test_context;
use phased_array_2d::{PhasedArrayConfig, simulate_phased_array};

#[test]
fn config_validation_rejects_invalid_array_parameters() {
    let mut bad = PhasedArrayConfig::broadside_4x4();
    bad.nx_elements = 1;
    bad.ny_elements = 1;
    assert!(bad.validate().is_err());

    let mut bad_zero = PhasedArrayConfig::broadside_4x4();
    bad_zero.nx_elements = 0;
    assert!(bad_zero.validate().is_err());

    let mut bad_steer = PhasedArrayConfig::broadside_4x4();
    bad_steer.steer_theta_deg = 75.0;
    assert!(bad_steer.validate().is_err());

    let mut bad_inset = PhasedArrayConfig::broadside_4x4();
    bad_inset.feed_inset_m = bad_inset.patch_length_m;
    assert!(bad_inset.validate().is_err());
}

#[test]
fn cpu_mesh_supports_1d_linear_patch_strips() {
    for cfg in [
        PhasedArrayConfig::linear_broadside_4x1(),
        PhasedArrayConfig::linear_steered_30_4x1(),
        PhasedArrayConfig::linear_binomial_4x1(),
        PhasedArrayConfig::linear_grating_lobe_3x1(),
    ] {
        let (_, discrete, _) = cfg.mesh().unwrap();
        assert_eq!(discrete.sources.len(), cfg.nx_elements * cfg.ny_elements);
        assert_eq!(discrete.probes.len(), 5);
        assert_eq!(discrete.far_fields.len(), 1);
    }
}

#[test]
fn cpu_mesh_places_feeds_probes_and_ntff_box() {
    let cfg = PhasedArrayConfig::broadside_4x4();
    let (scene, discrete, report) = cfg.mesh().unwrap();

    assert_eq!(discrete.sources.len(), 16);
    assert_eq!(discrete.probes.len(), 5);
    assert_eq!(discrete.far_fields.len(), 1);
    assert!(discrete.dt > 0.0 && discrete.dt.is_finite());

    let patches = scene
        .shape_ids()
        .filter(|&id| {
            scene
                .label_of(id)
                .is_some_and(|l| l.starts_with("patch_"))
        })
        .count();
    assert_eq!(patches, 16);
    assert!(report.grid.size.x > 0 && report.grid.size.y > 0 && report.grid.size.z > 0);

    // Leaky NTFF decay is wired when configured
    let leaky = cfg.with_ntff_decay_cycles(Some(3.0));
    let (_, discrete_leaky, _) = leaky.mesh().unwrap();
    assert!(discrete_leaky.far_fields[0].decay < 1.0);
}

#[pollster::test]
async fn simulate_phased_array_e2e_broadside_2x2() {
    let ctx = get_test_context().await;
    let mut cfg = PhasedArrayConfig::broadside_4x4();
    cfg.nx_elements = 2;
    cfg.ny_elements = 2;
    let res = simulate_phased_array(&ctx, &cfg).await.unwrap();

    assert!(
        res.theta_peak_deg.abs() <= 5.0,
        "broadside peak off: {:.1}°",
        res.theta_peak_deg
    );
    assert!(
        res.elevation_corr >= 0.90,
        "pattern correlation too low: {:.3}",
        res.elevation_corr
    );
    assert!(res.front_to_back_db > 8.0, "FBR too low: {:.1} dB", res.front_to_back_db);
}
