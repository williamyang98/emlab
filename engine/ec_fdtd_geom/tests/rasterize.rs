//! FDTD-adapter tests: rasterisation of an `em_geom::GeometryScene` onto a graded grid and export
//! into `ec_fdtd_3d::DiscreteScene`.

use cgmath::{Deg, Quaternion, Rotation3};
use ec_fdtd_geom::{PEC_FACE_NEG_Z, RasteriseConfig, RasterisedScene};
use em_geom::{
    AIR_EPSILON_R, FR4_EPSILON_R, FaceSpec, GeometryScene, Material, MaterialId, MeshConfig,
    OP_ADD, OP_SUBTRACT, Primitive, RasterConfig, ThirdsRuleConfig, pack_csg_ops, pack_materials,
};
use gpu_common::primitives::Axis3D;

#[test]
fn painters_add_subtract_and_pec_sheet_slot_decomposition() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();

    // FR-4 slab [0..10mm, 0..10mm, 0..2mm]
    scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 2e-3]),
        fr4,
    );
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
    cfg.policy.cells_per_wavelength = 15.0;
    cfg.grid.max_grading_ratio = 1.3;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(4);

    let raster = RasterisedScene::build(&scene, &cfg, &RasteriseConfig::default()).unwrap();

    // 1. Corner through-hole should be Air.
    let hole_x = raster.grid().span_to_cell_range(Axis3D::X, 0.0, 2e-3);
    let hole_y = raster.grid().span_to_cell_range(Axis3D::Y, 0.0, 2e-3);
    let sub_z = raster.grid().span_to_cell_range(Axis3D::Z, 0.0, 2e-3);
    for k in sub_z.clone() {
        for j in hole_y.clone() {
            for i in hole_x.clone() {
                assert_eq!(raster.cell_materials()[[k, j, i]], MaterialId::AIR.0);
                assert!((raster.epsilon_r[[k, j, i]] - AIR_EPSILON_R).abs() < 1e-6);
            }
        }
    }

    // 2. FR-4 directly underneath the PEC inset slot must still be FR-4!
    let slot_x = raster.grid().span_to_cell_range(Axis3D::X, 4e-3, 6e-3);
    let slot_y = raster.grid().span_to_cell_range(Axis3D::Y, 2e-3, 5e-3);
    for k in sub_z.clone() {
        for j in slot_y.clone() {
            for i in slot_x.clone() {
                assert_eq!(raster.cell_materials()[[k, j, i]], fr4.0);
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
    let (z_plane, _) = raster.grid().nearest_line(Axis3D::Z, 2e-3);
    for j in slot_y.clone() {
        for i in slot_x.clone() {
            assert_eq!(raster.pec_face_flags[[z_plane, j, i]] & PEC_FACE_NEG_Z, 0);
        }
    }
    let patch_top_y = raster.grid().span_to_cell_range(Axis3D::Y, 5e-3, 8e-3);
    for j in patch_top_y {
        for i in slot_x.clone() {
            assert_ne!(raster.pec_face_flags[[z_plane, j, i]] & PEC_FACE_NEG_Z, 0);
        }
    }

    // 4. Round-trip into ec_fdtd_3d::DiscreteScene validates cleanly.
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
        raster.grid().size.x * raster.grid().size.y * raster.grid().size.z
    );
    assert_eq!(
        packed.grid_lines.len(),
        (raster.grid().size.x + 1) + (raster.grid().size.y + 1) + (raster.grid().size.z + 1)
    );
}

#[test]
fn curved_primitives_subcell_averaging_and_transformed_box() {
    let mut scene = GeometryScene::new();
    let diel = scene
        .add_material(Material::dielectric(
            "Ceramic",
            5.0,
            0.0,
            1.0,
            [0.8, 0.3, 0.3, 1.0],
        ))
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
    cfg.policy.cells_per_wavelength = 10.0;
    cfg.grid.max_grading_ratio = 1.3;
    cfg.grid.padding = FaceSpec::uniform(2e-3);

    let raster = RasterisedScene::build(
        &scene,
        &cfg,
        &RasteriseConfig {
            raster: RasterConfig {
                subcell_samples: 3,
                ..RasterConfig::default()
            },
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
    scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [20e-3, 20e-3, 1.6e-3]),
        fr4,
    );
    let x0 = 8.5e-3;
    let x1 = 11.5e-3;
    scene.add(Primitive::sheet_xy(1.6e-3, (x0, x1), (0.0, 20e-3)), pec);

    let delta_e = 0.6e-3;
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.policy.cells_per_wavelength = 15.0;
    cfg.grid.max_grading_ratio = 1.3;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.thirds_rule = ThirdsRuleConfig {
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
        let (_, err) = raster.grid().nearest_line(Axis3D::X, coord);
        assert!(
            err.abs() < 1e-11,
            "Thirds-rule anchor {coord} missed Yee grid line by {err}"
        );
    }

    // Verify the rasterised 2D PecSheet starts at x0 + 1/3*delta_e and ends at x1 - 1/3*delta_e.
    assert_eq!(raster.pec_sheets.len(), 1);
    let sheet = &raster.pec_sheets[0];
    let x_start_phys = raster.grid().lines.x[sheet.u_range.start];
    let x_end_phys = raster.grid().lines.x[sheet.u_range.end];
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
fn derived_pec_items_trace_back_to_their_ops() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let slab = scene.add(Primitive::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]), fr4);
    let patch = scene.add(Primitive::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)), pec);
    let via = scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [1e-3, 1e-3, 2e-3]), pec);

    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.policy.cells_per_wavelength = 15.0;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    let raster = RasterisedScene::build(&scene, &cfg, &RasteriseConfig::default()).unwrap();

    assert_eq!(raster.pec_sheet_sources.len(), raster.pec_sheets.len());
    assert_eq!(raster.pec_lumped_sources.len(), raster.pec_lumped.len());
    assert!(!raster.pec_sheets.is_empty());
    assert!(raster.pec_sheet_sources.iter().all(|s| s == &[patch.id()]));
    assert!(!raster.pec_lumped.is_empty());
    assert!(raster.pec_lumped_sources.iter().all(|s| s == &[via.id()]));

    let from_patch = raster.derived_from(patch);
    assert_eq!(from_patch.pec_sheets.len(), raster.pec_sheets.len());
    assert!(from_patch.pec_lumped.is_empty());
    let from_via = raster.derived_from(via);
    assert_eq!(from_via.pec_lumped.len(), raster.pec_lumped.len());
    assert!(from_via.pec_sheets.is_empty());
    let from_slab = raster.derived_from(slab);
    assert!(from_slab.pec_sheets.is_empty() && from_slab.pec_lumped.is_empty());
}
