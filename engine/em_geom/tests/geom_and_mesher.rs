use cgmath::Vector3;
use em_geom::{
    AxisIntervalOverride, C0, FaceSpec, GeomResult, GeometryScene, GradedGrid3D, GridConfig,
    Material, MeshConfig, MeshPolicy, Primitive, PrimitiveMeshHint,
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
    cfg.policy.cells_per_wavelength = 15.0;
    cfg.grid.max_grading_ratio = 1.25;
    cfg.grid.padding = FaceSpec::new(
        Vector3::new(5e-3, 0.0, 3e-3),
        Vector3::new(5e-3, 0.0, 8e-3),
    );
    cfg.policy.pml_cells = FaceSpec::uniform(6);
    cfg.grid.overrides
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
            max_r <= cfg.grid.max_grading_ratio * (1.0 + 1e-4),
            "Axis {} max ratio {max_r} exceeded {}",
            axis.label(),
            cfg.grid.max_grading_ratio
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
        cfg.policy.cells_per_wavelength = 12.0;
        cfg.grid.max_grading_ratio = ratio;
        cfg.grid.padding = FaceSpec::uniform(30e-3);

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
    cfg.policy.cells_per_wavelength = n_lambda;
    cfg.grid.max_grading_ratio = 1.3;
    cfg.grid.padding = FaceSpec::uniform(20e-3);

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
fn rf_band_config_enforces_quarter_wave_pml_clearance_and_diagnostics() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 2e-3]), fr4);

    let f_min = 5e9;
    let f_max = 10e9;
    let cfg = MeshConfig::for_rf_band(f_min, f_max);
    assert!(
        cfg.diagnostics().is_clean(),
        "for_rf_band defaults must satisfy all FDTD guidelines: {:?}",
        cfg.diagnostics().warnings
    );

    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
    let qwave = C0 / (4.0 * f_min); // 15 mm at 5 GHz

    // Distance from structure [0, 10mm] to inner PML interface must be >= lambda_max / 4.
    let inner_x_lo = grid.lines.x[cfg.policy.pml_cells.neg.x];
    let inner_x_hi = grid.lines.x[grid.size.x - cfg.policy.pml_cells.pos.x];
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
    bad_cfg.policy.cells_per_wavelength = 8.0;
    bad_cfg.grid.max_grading_ratio = 2.5;
    bad_cfg.policy.pml_cells = FaceSpec::uniform(6);
    bad_cfg.grid.padding = FaceSpec::uniform(1e-3);
    let diag = bad_cfg.diagnostics();
    assert!(
        diag.warnings.len() >= 3,
        "Expected warnings for low cells/lambda, high grading ratio, and tight PML clearance; got {:?}",
        diag.warnings
    );
}

/// Minimal non-wave policy (as an electrostatic solver might use): a fixed step limit, no
/// wavelength sizing, and a single boundary cell per face instead of a PML.
struct FixedStepPolicy {
    step: f64,
}

impl MeshPolicy for FixedStepPolicy {
    fn validate(&self) -> GeomResult<()> {
        Ok(())
    }

    fn max_step(&self, _: &GeometryScene, _: Axis3D, _: (f64, f64), _: &GridConfig) -> f64 {
        self.step
    }

    fn boundary_cells(&self) -> FaceSpec<usize> {
        FaceSpec::uniform(1)
    }
}

#[test]
fn custom_policy_drives_sizing_and_boundary_extrusion() {
    let mut scene = GeometryScene::new();
    // High-er material would force fine cells under the time-domain policy; this policy ignores
    // wavelength entirely.
    let alumina = scene
        .add_material(Material::dielectric("Alumina", 9.0, 0.0, 1.0, [0.9, 0.9, 0.9, 0.6]))
        .unwrap();
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 10e-3]), alumina);

    let grid_cfg = GridConfig {
        max_grading_ratio: 1.0,
        ..GridConfig::default()
    };
    let cfg = MeshConfig::new(grid_cfg, FixedStepPolicy { step: 2e-3 });
    assert!(cfg.diagnostics().is_clean());

    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
    assert_eq!(grid.boundary_cells, FaceSpec::uniform(1));
    for axis in Axis3D::ALL {
        // 5 interior cells of 2 mm plus one extruded boundary cell on each side.
        assert_eq!(*grid.size.get_axis(axis), 7, "axis {}", axis.label());
        let lines = grid.lines.get_axis(axis);
        assert!((lines[0] + 2e-3).abs() < 1e-12);
        assert!((lines[1]).abs() < 1e-12);
        assert!((lines[6] - 10e-3).abs() < 1e-12);
    }
}
