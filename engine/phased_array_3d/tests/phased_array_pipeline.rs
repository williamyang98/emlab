//! Pure-CPU meshing tests and GPU end-to-end tests for the `phased_array_3d` pipeline:
//! `PhasedArrayConfig -> ContinuousScene -> Mesher -> (DiscreteScene, MeshReport) -> Simulation -> PhasedArrayResults`.

use cgmath::Vector3;
use ec_fdtd_3d::MeshReport;
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use phased_array_3d::{MAX_RMS_ERROR_DB, PhasedArrayConfig, simulate_phased_array};

fn sheet_has_pec_at(report: &MeshReport, z_m: f64, x_m: f64, y_m: f64) -> bool {
    let (z_line, _) = report.grid.nearest_line(Axis3D::Z, z_m);
    let Some(plane) = report
        .sheet_planes
        .iter()
        .find(|s| s.normal == Axis3D::Z && s.plane_index == z_line)
    else {
        return false;
    };
    let cell = report
        .grid
        .cell_at(Vector3::new(x_m, y_m, z_m))
        .expect("point inside grid");
    plane.get(cell.x, cell.y).is_some()
}

#[test]
fn config_validation_rejects_invalid_array_parameters() {
    let mut bad = PhasedArrayConfig::broadside_4x4();
    bad.nx_elements = 1;
    bad.ny_elements = 1;
    assert!(bad.validate().is_err());

    let mut bad_zero = PhasedArrayConfig::broadside_4x4();
    bad_zero.nx_elements = 0;
    assert!(bad_zero.validate().is_err());

    let mut bad_too_many = PhasedArrayConfig::broadside_4x4();
    bad_too_many.nx_elements = 7;
    assert!(bad_too_many.validate().is_err());

    let mut bad_steer_hi = PhasedArrayConfig::broadside_4x4();
    bad_steer_hi.steer_theta_deg = 75.0;
    assert!(bad_steer_hi.validate().is_err());

    let mut bad_steer_lo = PhasedArrayConfig::broadside_4x4();
    bad_steer_lo.steer_theta_deg = -5.0;
    assert!(bad_steer_lo.validate().is_err());

    let mut bad_phi = PhasedArrayConfig::broadside_4x4();
    bad_phi.steer_phi_deg = 200.0;
    assert!(bad_phi.validate().is_err());

    let mut bad_inset = PhasedArrayConfig::broadside_4x4();
    bad_inset.feed_inset_m = bad_inset.patch_length_m;
    assert!(bad_inset.validate().is_err());

    let mut neg_inset = PhasedArrayConfig::broadside_4x4();
    neg_inset.feed_inset_m = -1e-3;
    assert!(neg_inset.validate().is_err());

    let mut bad_er = PhasedArrayConfig::broadside_4x4();
    bad_er.epsilon_r = 0.8;
    assert!(bad_er.validate().is_err());

    let mut bad_freq = PhasedArrayConfig::broadside_4x4();
    bad_freq.freq_hz = 0.0;
    assert!(bad_freq.validate().is_err());

    let mut bad_h = PhasedArrayConfig::broadside_4x4();
    bad_h.substrate_height_m = -0.5e-3;
    assert!(bad_h.validate().is_err());

    let mut bad_spacing = PhasedArrayConfig::broadside_4x4();
    bad_spacing.spacing_wavelengths = 0.0;
    assert!(bad_spacing.validate().is_err());

    // Overlapping patches along X (spacing <= patch_length)
    let mut overlap_x = PhasedArrayConfig::broadside_4x4();
    overlap_x.patch_length_m = overlap_x.spacing_m() + 1e-3;
    assert!(overlap_x.validate().is_err());

    // Overlapping patches along Y (spacing <= patch_width)
    let mut overlap_y = PhasedArrayConfig::broadside_4x4();
    overlap_y.patch_width_m = overlap_y.spacing_m() + 1e-3;
    assert!(overlap_y.validate().is_err());

    // Negative ground margin & non-positive NTFF decay
    let mut neg_margin = PhasedArrayConfig::broadside_4x4();
    neg_margin.gnd_margin_m = -1e-3;
    assert!(neg_margin.validate().is_err());

    let bad_decay = PhasedArrayConfig::broadside_4x4().with_ntff_decay_cycles(Some(0.0));
    assert!(bad_decay.validate().is_err());
}

#[test]
fn discrete_scene_places_ground_substrate_patches_and_inter_element_gaps() {
    let mut cfg = PhasedArrayConfig::broadside_4x4();
    cfg.nx_elements = 2;
    cfg.ny_elements = 2;
    let (_scene, discrete, report) = cfg.mesh().unwrap();

    let h = cfg.substrate_height_m;
    let d = cfg.spacing_m();
    let m = cfg.gnd_margin_m;
    let (gx, gy) = cfg.ground_size_m();

    // 1. Ground plane PEC at z = 0, substrate dielectric at z = h/2, air above z = h
    assert!(sheet_has_pec_at(&report, 0.0, 0.5 * gx, 0.5 * gy));
    let sub_cell = report
        .grid
        .cell_at(Vector3::new(0.5 * gx, 0.5 * gy, 0.5 * h))
        .unwrap();
    assert!(
        (discrete.epsilon_r[[sub_cell.z, sub_cell.y, sub_cell.x]] - cfg.epsilon_r as f32).abs()
            < 0.1,
        "substrate cell should have epsilon_r ≈ {}",
        cfg.epsilon_r
    );
    let air_cell = report
        .grid
        .cell_at(Vector3::new(0.5 * gx, 0.5 * gy, h + 3.0 * cfg.resolution_m))
        .unwrap();
    assert!(
        (discrete.epsilon_r[[air_cell.z, air_cell.y, air_cell.x]] - 1.0).abs() < 1e-3,
        "air cell above patch should have epsilon_r = 1.0"
    );

    // 2. Each patch centre has PEC on z = h
    for my in 0..cfg.ny_elements {
        for mx in 0..cfg.nx_elements {
            let cx = m + 0.5 * cfg.patch_length_m + mx as f64 * d;
            let cy = m + 0.5 * cfg.patch_width_m + my as f64 * d;
            assert!(
                sheet_has_pec_at(&report, h, cx, cy),
                "patch ({mx}, {my}) missing PEC at centre ({cx:.4}, {cy:.4})"
            );
        }
    }

    // 3. Midpoints between adjacent patches along X and Y must NOT be PEC (no shorting)
    let mid_x = m + 0.5 * cfg.patch_length_m + 0.5 * d;
    let y0 = m + 0.5 * cfg.patch_width_m;
    assert!(
        !sheet_has_pec_at(&report, h, mid_x, y0),
        "gap between adjacent X patches must not be shorted by PEC"
    );
    let x0 = m + 0.5 * cfg.patch_length_m;
    let mid_y = m + 0.5 * cfg.patch_width_m + 0.5 * d;
    assert!(
        !sheet_has_pec_at(&report, h, x0, mid_y),
        "gap between adjacent Y patches must not be shorted by PEC"
    );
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
async fn gpu_simulate_phased_array_e2e_broadside_2x2() {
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
    assert!(
        res.elevation_rms_error_db < MAX_RMS_ERROR_DB,
        "{:.2} dB from the analytical pattern",
        res.elevation_rms_error_db
    );
    assert!(res.front_to_back_db > 8.0, "FBR too low: {:.1} dB", res.front_to_back_db);
}

/// What the app shows first, with its fading far field.
#[pollster::test]
async fn gpu_the_grid_of_the_app_matches_the_analytical_pattern() {
    let ctx = get_test_context().await;
    let cfg = PhasedArrayConfig::broadside_4x4().with_ntff_decay_cycles(Some(3.0));
    let res = simulate_phased_array(&ctx, &cfg).await.unwrap();
    let error_db = res.elevation_rms_error_db;
    assert!(error_db < 0.5 * MAX_RMS_ERROR_DB, "{error_db:.2} dB from the analytical pattern");
}
