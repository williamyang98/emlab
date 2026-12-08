//! Golden regression test: pins the exact bit patterns of generated grids so refactors of the
//! mesher (core/policy split, boundary extrusion, sizing hooks) cannot silently change output.
//!
//! If a change is *meant* to alter meshing, re-run with `--nocapture`, check the printed hashes
//! are expected, and update `EXPECTED`.

use cgmath::{Deg, Quaternion, Rotation3, Vector3};
use em_geom::{
    AxisIntervalOverride, FaceSpec, GeometryScene, GradedGrid3D, Material, MeshConfig, Primitive,
    PrimitiveMeshHint, ThirdsRuleConfig,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

/// FNV-1a over the raw bits of every spacing and line value, plus the grid size.
fn grid_hash(grid: &GradedGrid3D) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for axis in Axis3D::ALL {
        eat(*grid.size.get_axis(axis) as u64);
        for &w in grid.spacing.get_axis(axis) {
            eat(w.to_bits());
        }
        for &l in grid.lines.get_axis(axis) {
            eat(l.to_bits());
        }
    }
    h
}

fn microstrip_scene() -> GeometryScene {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    scene.add_labeled(
        "substrate",
        Primitive::cuboid([0.0, 0.0, 0.0], [20e-3, 30e-3, 1.6e-3]),
        fr4,
        Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, 4)),
    );
    scene.add(Primitive::sheet_xy(1.6e-3, (8.5e-3, 11.5e-3), (0.0, 30e-3)), pec);
    scene.add(Primitive::sheet_xy(0.0, (0.0, 20e-3), (0.0, 30e-3)), pec);
    scene
}

fn mixed_scene() -> GeometryScene {
    let mut scene = GeometryScene::new();
    let diel = scene
        .add_material(Material::dielectric("Ceramic", 5.0, 0.0, 1.0, [0.8, 0.3, 0.3, 1.0]))
        .unwrap();
    let copper = scene.add_material(Material::copper()).unwrap();
    scene.add(Primitive::sphere([0.0, 0.0, 0.0], 4e-3), diel);
    scene.add(
        Primitive::cuboid([-1e-3, -1e-3, -1e-3], [1e-3, 1e-3, 1e-3])
            .transformed([6e-3, 0.0, 0.0], Quaternion::from_angle_z(Deg(45.0))),
        diel,
    );
    scene.add_labeled(
        "fine_gap",
        Primitive::cuboid([-8e-3, -2e-3, 0.0], [-7.9e-3, 2e-3, 0.2e-3]),
        copper,
        Some(
            PrimitiveMeshHint::new()
                .with_min_cells(Axis3D::X, 2)
                .with_max_step(Axis3D::Y, 0.4e-3),
        ),
    );
    scene.subtract(Primitive::cuboid([-1e-3, -1e-3, -5e-3], [1e-3, 1e-3, 0.0]));
    scene
}

fn cases() -> Vec<(&'static str, GeometryScene, MeshConfig)> {
    let mut out = Vec::new();

    // 1. Mesher-test style config: per-face padding, PML, override, Z hint.
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.grid.max_grading_ratio = 1.25;
    cfg.grid.padding = FaceSpec::new(Vector3::new(5e-3, 0.0, 3e-3), Vector3::new(5e-3, 0.0, 8e-3));
    cfg.policy.pml_cells = FaceSpec::uniform(6);
    cfg.grid.overrides
        .push(AxisIntervalOverride::min_cells(Axis3D::X, 8.5e-3, 11.5e-3, 6));
    out.push(("microstrip_overrides", microstrip_scene(), cfg));

    // 2. RF band defaults: thirds rule (auto delta) + lambda/4 PML clearance.
    out.push((
        "microstrip_rf_band",
        microstrip_scene(),
        MeshConfig::for_rf_band(4e9, 12e9),
    ));

    // 3. Explicit thirds-rule edge resolution, asymmetric PML, max_cell_size cap.
    let mut cfg = MeshConfig::for_max_frequency(8e9);
    cfg.grid.padding = FaceSpec::uniform(3e-3);
    cfg.policy.pml_cells = FaceSpec::new(Vector3::new(4, 0, 2), Vector3::new(8, 0, 6));
    cfg.grid.max_cell_size = Some(1.1e-3);
    cfg.policy.thirds_rule = ThirdsRuleConfig {
        enabled: true,
        edge_resolution: Some(0.6e-3),
    };
    out.push(("microstrip_thirds_explicit", microstrip_scene(), cfg));

    // 4. Curved/transformed/subtracted primitives with mixed hints and loose grading.
    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.policy.cells_per_wavelength = 10.0;
    cfg.grid.max_grading_ratio = 1.5;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(3);
    cfg.grid.overrides
        .push(AxisIntervalOverride::max_step(Axis3D::Z, -2e-3, 2e-3, 0.3e-3));
    out.push(("mixed_graded", mixed_scene(), cfg));

    // 5. Uniform path (max_grading_ratio == 1.0) with PML.
    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.grid.max_grading_ratio = 1.0;
    cfg.grid.padding = FaceSpec::uniform(1e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(2);
    out.push(("mixed_uniform", mixed_scene(), cfg));

    out
}

const EXPECTED: &[(&str, u64)] = &[
    ("microstrip_overrides", 0x2b2f_e5dc_91cf_fbb8),
    ("microstrip_rf_band", 0xef18_c9be_17a9_5f44),
    ("microstrip_thirds_explicit", 0x9244_f969_d511_7752),
    ("mixed_graded", 0xae6d_c462_bcd4_1d9c),
    ("mixed_uniform", 0x5ade_bada_ca3e_8756),
];

#[test]
fn generated_grids_match_golden_hashes() {
    let mut actual = Vec::new();
    for (name, scene, cfg) in cases() {
        let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
        let h = grid_hash(&grid);
        println!("(\"{name}\", 0x{h:016x}), // size {:?}", grid.size);
        actual.push((name, h));
    }
    assert_eq!(actual, EXPECTED);
}
