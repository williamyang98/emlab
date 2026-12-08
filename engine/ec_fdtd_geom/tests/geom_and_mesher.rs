use cgmath::{Deg, Quaternion, Rotation3, Vector3};
use ec_fdtd_3d::{AIR_EPSILON_R, FR4_EPSILON_R};
use ec_fdtd_geom::{
    AxisIntervalOverride, C0, FaceSpec, GeometryScene, GradedGrid3D, Material, MaterialId,
    MeshConfig, OP_ADD, OP_SUBTRACT, PEC_FACE_NEG_Z, Primitive, PrimitiveMeshHint, RasteriseConfig,
    RasterisedScene, ThirdsRuleConfig, pack_csg_ops, pack_materials,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

#[test]
fn cartesian_corners_and_edges_snap_to_yee_grid() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();

    // 20 mm x 30 mm x 1.6 mm FR-4 substrate with a 3 mm microstrip trace on top.
    let sub_min = [0.0, 0.0, 0.0];
    let sub_max = [20e-3, 30e-3, 1.6e-3];
    let trace_x = (8.5e-3, 11.5e-3);
    let trace_y = (0.0, 30e-3);

    scene.add_labeled(
        "substrate",
        Primitive::cuboid(sub_min, sub_max),
        fr4,
        Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, 4)),
    );
    scene.add(Primitive::sheet_xy(1.6e-3, trace_x, trace_y), pec);

    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.cells_per_wavelength = 15.0;
    cfg.max_grading_ratio = 1.25;
    cfg.padding = FaceSpec::new(
        Vector3::new(5e-3, 0.0, 3e-3),
        Vector3::new(5e-3, 0.0, 8e-3),
    );
    cfg.pml_cells = FaceSpec::uniform(6);
    cfg.overrides
        .push(AxisIntervalOverride::min_cells(Axis3D::X, trace_x.0, trace_x.1, 6));

    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();

    // Every box corner & sheet edge must lie on an exact Yee grid line.
    for &x in &[sub_min[0], sub_max[0], trace_x.0, trace_x.1] {
        let (_, err) = grid.nearest_line(Axis3D::X, x);
        assert!(err.abs() < 1e-11, "X anchor {x} missed grid line by {err}");
    }
    for &y in &[sub_min[1], sub_max[1]] {
        let (_, err) = grid.nearest_line(Axis3D::Y, y);
        assert!(err.abs() < 1e-11, "Y anchor {y} missed grid line by {err}");
    }
    for &z in &[sub_min[2], sub_max[2]] {
        let (_, err) = grid.nearest_line(Axis3D::Z, z);
        assert!(err.abs() < 1e-11, "Z anchor {z} missed grid line by {err}");
    }

    // Verify per-edge min_cells overrides.
    let trace_x_range = grid.span_to_cell_range(Axis3D::X, trace_x.0, trace_x.1);
    assert!(
        trace_x_range.len() >= 6,
        "Expected >= 6 cells across trace X, got {}",
        trace_x_range.len()
    );
    let sub_z_range = grid.span_to_cell_range(Axis3D::Z, sub_min[2], sub_max[2]);
    assert!(
        sub_z_range.len() >= 4,
        "Expected >= 4 cells across substrate Z, got {}",
        sub_z_range.len()
    );

    // Verify adjacent cell grading ratio across all 3 axes.
    for axis in Axis3D::ALL {
        let max_r = grid.max_ratio_on_axis(axis);
        assert!(
            max_r <= cfg.max_grading_ratio * (1.0 + 1e-4),
            "Axis {} max ratio {max_r} exceeded {}",
            axis.label(),
            cfg.max_grading_ratio
        );
        // Verify PML cells are strictly uniform at both ends.
        let ds = grid.spacing.get_axis(axis);
        for k in 1..6 {
            assert!((ds[k] - ds[0]).abs() < 1e-12, "Neg PML not uniform on {}", axis.label());
            assert!(
                (ds[ds.len() - 1 - k] - ds[ds.len() - 1]).abs() < 1e-12,
                "Pos PML not uniform on {}",
                axis.label()
            );
        }
    }
}

#[test]
fn grading_ratio_holds_across_extreme_feature_scales() {
    // 0.1 mm fine feature inside a 60 mm domain across tight grading ratios.
    for &ratio in &[1.15, 1.2, 1.3, 1.5] {
        let mut scene = GeometryScene::new();
        let copper = scene.add_material(Material::copper()).unwrap();
        scene.add_labeled(
            "fine_gap",
            Primitive::cuboid([0.0, 0.0, 0.0], [0.1e-3, 10e-3, 0.2e-3]),
            copper,
            Some(
                PrimitiveMeshHint::new()
                    .with_min_cells(Axis3D::X, 2)
                    .with_min_cells(Axis3D::Z, 2),
            ),
        );

        let mut cfg = MeshConfig::for_max_frequency(5e9);
        cfg.cells_per_wavelength = 12.0;
        cfg.max_grading_ratio = ratio;
        cfg.padding = FaceSpec::uniform(30e-3);

        let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
        for axis in Axis3D::ALL {
            let max_r = grid.max_ratio_on_axis(axis);
            assert!(
                max_r <= ratio * (1.0 + 1e-4),
                "ratio={ratio} axis={} produced max_r={max_r}",
                axis.label()
            );
        }
        // Verify variable grading actually grew cells in the outer air padding.
        let dx = &grid.spacing.x;
        let min_dx = dx.iter().copied().fold(f64::INFINITY, f64::min);
        let max_dx = dx.iter().copied().fold(0.0, f64::max);
        assert!(
            max_dx > min_dx * 5.0,
            "Expected significant cell grading from fine gap ({min_dx}) to air ({max_dx})"
        );
    }
}

#[test]
fn wavelength_rule_tightens_spacing_inside_high_er_dielectric() {
    let mut scene = GeometryScene::new();
    let high_er = scene
        .add_material(Material::dielectric("Alumina", 9.0, 0.0, 1.0, [0.9, 0.9, 0.9, 0.6]))
        .unwrap();
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 10e-3]), high_er);

    let f_max = 10e9;
    let n_lambda = 15.0;
    let mut cfg = MeshConfig::for_max_frequency(f_max);
    cfg.cells_per_wavelength = n_lambda;
    cfg.max_grading_ratio = 1.3;
    cfg.padding = FaceSpec::uniform(20e-3);

    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
    let max_diel_step = C0 / (f_max * 3.0 * n_lambda); // sqrt(9) = 3

    let range = grid.span_to_cell_range(Axis3D::X, 0.0, 10e-3);
    for i in range {
        assert!(
            grid.spacing.x[i] <= max_diel_step * (1.0 + 1e-6),
            "Cell {i} inside er=9 slab has dx={} > wavelength limit {max_diel_step}",
            grid.spacing.x[i]
        );
    }
}

#[test]
fn painters_add_subtract_and_pec_sheet_slot_decomposition() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();

    // FR-4 slab [0..10mm, 0..10mm, 0..2mm]
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 2e-3]), fr4);
    // Global subtract: carve a 2mm x 2mm through-hole in the corner [0..2mm, 0..2mm, 0..2mm]
    scene.subtract(Primitive::cuboid([0.0, 0.0, 0.0], [2e-3, 2e-3, 2e-3]));
    // 2D PEC patch on top at z = 2mm covering [2..8mm, 2..8mm]
    scene.add(Primitive::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)), pec);
    // Scoped subtract: cut an inset slot [4..6mm, 2..5mm] ONLY from PEC (preserving FR-4 underneath!)
    scene.subtract_from(
        Primitive::cuboid([4e-3, 2e-3, 1.5e-3], [6e-3, 5e-3, 2.5e-3]),
        pec,
    );

    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.cells_per_wavelength = 15.0;
    cfg.max_grading_ratio = 1.3;
    cfg.padding = FaceSpec::uniform(2e-3);
    cfg.pml_cells = FaceSpec::uniform(4);

    let raster = RasterisedScene::build(&scene, &cfg, &RasteriseConfig::default()).unwrap();

    // 1. Corner through-hole should be Air.
    let hole_x = raster.grid.span_to_cell_range(Axis3D::X, 0.0, 2e-3);
    let hole_y = raster.grid.span_to_cell_range(Axis3D::Y, 0.0, 2e-3);
    let sub_z = raster.grid.span_to_cell_range(Axis3D::Z, 0.0, 2e-3);
    for k in sub_z.clone() {
        for j in hole_y.clone() {
            for i in hole_x.clone() {
                assert_eq!(raster.cell_materials[[k, j, i]], MaterialId::AIR.0);
                assert!((raster.epsilon_r[[k, j, i]] - AIR_EPSILON_R).abs() < 1e-6);
            }
        }
    }

    // 2. FR-4 directly underneath the PEC inset slot must still be FR-4!
    let slot_x = raster.grid.span_to_cell_range(Axis3D::X, 4e-3, 6e-3);
    let slot_y = raster.grid.span_to_cell_range(Axis3D::Y, 2e-3, 5e-3);
    for k in sub_z.clone() {
        for j in slot_y.clone() {
            for i in slot_x.clone() {
                assert_eq!(raster.cell_materials[[k, j, i]], fr4.0);
                assert!((raster.epsilon_r[[k, j, i]] - FR4_EPSILON_R).abs() < 1e-6);
            }
        }
    }

    // 3. The notched 2D PEC sheet must decompose into >= 2 non-overlapping PecSheets,
    //    with PEC_FACE_NEG_Z set on patch cells and cleared inside the slot.
    assert!(
        raster.pec_sheets.len() >= 2,
        "Notched PEC sheet should decompose into multiple rectangles, got {}",
        raster.pec_sheets.len()
    );
    let (z_plane, _) = raster.grid.nearest_line(Axis3D::Z, 2e-3);
    for j in slot_y.clone() {
        for i in slot_x.clone() {
            assert_eq!(raster.pec_face_flags[[z_plane, j, i]] & PEC_FACE_NEG_Z, 0);
        }
    }
    let patch_top_y = raster.grid.span_to_cell_range(Axis3D::Y, 5e-3, 8e-3);
    for j in patch_top_y {
        for i in slot_x.clone() {
            assert_ne!(raster.pec_face_flags[[z_plane, j, i]] & PEC_FACE_NEG_Z, 0);
        }
    }

    // 4. Round-trip into ec_fdtd_3d::Setup validates cleanly.
    let setup = raster.to_setup(0.98).unwrap();
    assert!(setup.dt.is_finite() && setup.dt > 0.0);
    assert_eq!(setup.pec_sheets.len(), raster.pec_sheets.len());
    assert_eq!(setup.pml.thickness.x.neg, 4);

    // 5. GPU packing produces consistent counts.
    let gpu_ops = pack_csg_ops(&scene);
    assert_eq!(gpu_ops.len(), 4);
    assert_eq!(gpu_ops[0].op_kind, OP_ADD);
    assert_eq!(gpu_ops[1].op_kind, OP_SUBTRACT);
    assert_eq!(pack_materials(&scene).len(), 3);

    let packed = raster.pack_for_gpu();
    assert_eq!(
        packed.cell_data.len(),
        raster.grid.size.x * raster.grid.size.y * raster.grid.size.z
    );
    assert_eq!(
        packed.grid_lines.len(),
        (raster.grid.size.x + 1) + (raster.grid.size.y + 1) + (raster.grid.size.z + 1)
    );
}

#[test]
fn curved_primitives_subcell_averaging_and_transformed_box() {
    let mut scene = GeometryScene::new();
    let diel = scene
        .add_material(Material::dielectric("Ceramic", 5.0, 0.0, 1.0, [0.8, 0.3, 0.3, 1.0]))
        .unwrap();

    // Sphere of radius 4 mm + rotated box.
    scene.add(Primitive::sphere([0.0, 0.0, 0.0], 4e-3), diel);
    let rot = Quaternion::from_angle_z(Deg(45.0));
    scene.add(
        Primitive::cuboid([-1e-3, -1e-3, -1e-3], [1e-3, 1e-3, 1e-3])
            .transformed([6e-3, 0.0, 0.0], rot),
        diel,
    );

    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.cells_per_wavelength = 10.0;
    cfg.max_grading_ratio = 1.3;
    cfg.padding = FaceSpec::uniform(2e-3);

    let raster = RasterisedScene::build(
        &scene,
        &cfg,
        &RasteriseConfig {
            subcell_samples: 3,
            ..RasteriseConfig::default()
        },
    )
    .unwrap();

    // Subcell averaging on curved sphere boundary must produce intermediate epsilon_r in (1.0, 5.0).
    let has_partial = raster
        .epsilon_r
        .iter()
        .any(|&er| er > AIR_EPSILON_R + 0.1 && er < 5.0 - 0.1);
    assert!(
        has_partial,
        "Expected subcell-averaged intermediate epsilon_r values on curved sphere boundary"
    );

    let setup = raster.to_setup(0.98).unwrap();
    setup.validate().unwrap();
}

#[test]
fn thirds_rule_places_grid_lines_one_third_inside_and_two_thirds_outside_2d_metal() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();

    // 20 mm x 20 mm x 1.6 mm substrate with a 3 mm microstrip trace spanning X = [8.5mm, 11.5mm].
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [20e-3, 20e-3, 1.6e-3]), fr4);
    let x0 = 8.5e-3;
    let x1 = 11.5e-3;
    scene.add(Primitive::sheet_xy(1.6e-3, (x0, x1), (0.0, 20e-3)), pec);

    let delta_e = 0.6e-3;
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.cells_per_wavelength = 15.0;
    cfg.max_grading_ratio = 1.3;
    cfg.padding = FaceSpec::uniform(2e-3);
    cfg.thirds_rule = ThirdsRuleConfig {
        enabled: true,
        edge_resolution: Some(delta_e),
    };

    let raster = RasterisedScene::build(&scene, &cfg, &RasteriseConfig::default()).unwrap();

    // Verify grid lines sit at x0 - 2/3*delta_e, x0 + 1/3*delta_e, x1 - 1/3*delta_e, x1 + 2/3*delta_e.
    let expected = [
        x0 - (2.0 / 3.0) * delta_e,
        x0 + (1.0 / 3.0) * delta_e,
        x1 - (1.0 / 3.0) * delta_e,
        x1 + (2.0 / 3.0) * delta_e,
    ];
    for &coord in &expected {
        let (_, err) = raster.grid.nearest_line(Axis3D::X, coord);
        assert!(
            err.abs() < 1e-11,
            "Thirds-rule anchor {coord} missed Yee grid line by {err}"
        );
    }

    // Verify the rasterised 2D PecSheet starts at x0 + 1/3*delta_e and ends at x1 - 1/3*delta_e.
    assert_eq!(raster.pec_sheets.len(), 1);
    let sheet = &raster.pec_sheets[0];
    let x_start_phys = raster.grid.lines.x[sheet.u_range.start];
    let x_end_phys = raster.grid.lines.x[sheet.u_range.end];
    assert!(
        (x_start_phys - (x0 + (1.0 / 3.0) * delta_e)).abs() < 1e-11,
        "Expected PecSheet start at 1/3 inside ({}), got {x_start_phys}",
        x0 + (1.0 / 3.0) * delta_e
    );
    assert!(
        (x_end_phys - (x1 - (1.0 / 3.0) * delta_e)).abs() < 1e-11,
        "Expected PecSheet end at 1/3 inside ({}), got {x_end_phys}",
        x1 - (1.0 / 3.0) * delta_e
    );
}

#[test]
fn rf_band_config_enforces_quarter_wave_pml_clearance_and_diagnostics() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 2e-3]), fr4);

    let f_min = 5e9;
    let f_max = 10e9;
    let cfg = MeshConfig::for_rf_band(f_min, f_max);
    assert!(
        cfg.check_fdtd_guidelines().is_clean(),
        "for_rf_band defaults must satisfy all FDTD guidelines: {:?}",
        cfg.check_fdtd_guidelines().warnings
    );

    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
    let qwave = C0 / (4.0 * f_min); // 15 mm at 5 GHz

    // Distance from structure [0, 10mm] to inner PML interface must be >= lambda_max / 4.
    let inner_x_lo = grid.lines.x[cfg.pml_cells.neg.x];
    let inner_x_hi = grid.lines.x[grid.size.x - cfg.pml_cells.pos.x];
    assert!(
        -inner_x_lo >= qwave * (1.0 - 1e-6),
        "-X PML clearance ({}) < lambda_max/4 ({qwave})",
        -inner_x_lo
    );
    assert!(
        inner_x_hi - 10e-3 >= qwave * (1.0 - 1e-6),
        "+X PML clearance ({}) < lambda_max/4 ({qwave})",
        inner_x_hi - 10e-3
    );

    // Violating guidelines should produce clear diagnostic warnings.
    let mut bad_cfg = MeshConfig::for_max_frequency(10e9);
    bad_cfg.cells_per_wavelength = 8.0;
    bad_cfg.max_grading_ratio = 2.5;
    bad_cfg.pml_cells = FaceSpec::uniform(6);
    bad_cfg.padding = FaceSpec::uniform(1e-3);
    let diag = bad_cfg.check_fdtd_guidelines();
    assert!(
        diag.warnings.len() >= 3,
        "Expected warnings for low cells/lambda, high grading ratio, and tight PML clearance; got {:?}",
        diag.warnings
    );
}
