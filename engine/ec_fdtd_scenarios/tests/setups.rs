//! Core setup builder and early verification scenario integration tests (moved from
//! `ec_fdtd_3d/tests/setup.rs`).

use cgmath::Vector3;
use ec_fdtd_3d::cpml::PmlConfig;
use ec_fdtd_scenarios::{
    ScenarioConfig,
    cases::basic::{DifferentialPair, Dipole, SingleEndedMicrostrip},
    setups::{
        AIR_EPSILON_R, COPPER_SIGMA, DifferentialPairConfig, DipoleConfig, FR4_EPSILON_R,
        MicrostripBoard, SingleEndedPairConfig, VACUUM_MU_R, create_dipole,
    },
};
use gpu_common::{primitives::Axis3D, tests::get_test_context};

/// A 7.2 mm x 3.2 mm board, 0.6 mm FR-4 with 0.2 mm copper, meshed at 0.2 mm with 6 PML cells.
fn small_board(length_m: f64, width_m: f64) -> MicrostripBoard {
    MicrostripBoard {
        resolution_m: 0.2e-3,
        length_m,
        width_m,
        air_below_m: 0.2e-3,
        air_above_m: 0.8e-3,
        metal_thickness_m: 0.2e-3,
        substrate_height_m: 0.6e-3,
        launch_x_m: 0.6e-3,
        pml_cells: [6; 3],
        substrate_epsilon_r: FR4_EPSILON_R,
        conductor_sigma: COPPER_SIGMA,
    }
}

#[test]
fn dipole_setup_initializes_grid_and_source() {
    let default_cfg = DipoleConfig::default();
    assert_eq!(default_cfg.size, Vector3::new(256, 256, 32));
    assert_eq!(default_cfg.source_length, 16);
    assert_eq!(default_cfg.source_direction, Axis3D::Z);
    assert!(default_cfg.pml.is_enabled());

    let cfg = DipoleConfig {
        size: Vector3::new(32, 30, 24),
        cell_spacing: Vector3::new(0.5, 0.5, 0.5),
        pml: PmlConfig::uniform(6),
        source_length: 8,
        source_direction: Axis3D::Z,
        source_amplitude: 2.5,
    };
    let (setup, sources) = create_dipole(&cfg).expect("valid dipole setup");

    assert_eq!(setup.size, cfg.size);
    assert!(setup.dt > 0.0 && setup.dt.is_finite());
    assert_eq!(setup.pml, cfg.pml);
    assert!(setup.grid_spacing.x.iter().all(|&v| v == 0.5));
    assert_eq!(setup.grid_lines.x[32], 16.0);
    assert!(setup.epsilon_r.iter().all(|&v| v == AIR_EPSILON_R));
    assert!(setup.mu_r.iter().all(|&v| v == VACUUM_MU_R));
    assert!(setup.sigma_k.iter().all(|&v| v == 0.0));

    assert_eq!(sources.len(), 1);
    let src = &sources[0];
    assert_eq!(src.direction, Axis3D::Z);
    assert_eq!(src.offset, Vector3::new(16, 15, 8));
    assert_eq!(src.size, Vector3::new(1, 1, 8));
    assert_eq!(src.value, 2.5);
}

#[test]
fn single_ended_pair_setup_initializes_materials_and_port() {
    let cfg = SingleEndedPairConfig {
        board: small_board(7.2e-3, 3.2e-3),
        trace_width_m: 0.4e-3,
        source_amplitude: 1.0,
    };
    let (geom, setup, report) = cfg.compile().expect("valid single-ended setup");
    let grid = &report.grid;
    let (h, t) = (0.6e-3, 0.2e-3);
    let trace_y = (1.4e-3, 1.8e-3);

    // Every interior cell holds what its centre lies in.
    let interior = grid.interior();
    let centre = |a: Axis3D, i: usize| grid.cell_center(a, i);
    for k in interior.cell_range(Axis3D::Z) {
        let z = centre(Axis3D::Z, k);
        for j in interior.cell_range(Axis3D::Y) {
            let y = centre(Axis3D::Y, j);
            for i in interior.cell_range(Axis3D::X) {
                assert_eq!(setup.mu_r[[k, j, i]], VACUUM_MU_R);
                let expected_eps = if (0.0..h).contains(&z) {
                    FR4_EPSILON_R
                } else {
                    AIR_EPSILON_R
                };
                let in_trace = (h..h + t).contains(&z) && (trace_y.0..trace_y.1).contains(&y);
                let expected_sig = if (-t..0.0).contains(&z) || in_trace {
                    COPPER_SIGMA
                } else {
                    0.0
                };
                assert_eq!(setup.epsilon_r[[k, j, i]], expected_eps, "cell {i},{j},{k}");
                assert_eq!(setup.sigma_k[[k, j, i]], expected_sig, "cell {i},{j},{k}");
            }
        }
    }

    // One launch across the substrate under the trace: every node across the trace, every
    // edge from the ground up to it.
    assert_eq!(geom.launches.len(), 1);
    assert_eq!(setup.sources.len(), 1);
    let port = &setup.sources[0];
    assert_eq!(port.direction, Axis3D::Z);
    let line = |a: Axis3D, at: f64| grid.nearest_line(a, at).0;
    let (y0, y1) = (line(Axis3D::Y, trace_y.0), line(Axis3D::Y, trace_y.1));
    let (z0, z1) = (line(Axis3D::Z, 0.0), line(Axis3D::Z, h));
    assert_eq!(
        port.offset,
        Vector3::new(line(Axis3D::X, 0.6e-3), y0, z0).map(|v| v as u32)
    );
    assert_eq!(
        port.size,
        Vector3::new(1, y1 - y0 + 1, z1 - z0).map(|v| v as u32)
    );
}

#[test]
fn differential_pair_setup_initializes_symmetric_traces_and_opposite_ports() {
    let cfg = DifferentialPairConfig {
        board: small_board(7.2e-3, 4.0e-3),
        trace_width_m: 0.4e-3,
        trace_gap_m: 0.4e-3,
        source_amplitude: 1.5,
    };
    let [pos, neg] = cfg.trace_y_m();
    assert!((pos.0 + neg.1 - 4.0e-3).abs() < 1e-15 && (pos.1 + neg.0 - 4.0e-3).abs() < 1e-15);
    let (geom, setup, report) = cfg.compile().expect("valid differential setup");

    // The grid and the conductors are mirror-symmetric across the board.
    let grid = &report.grid;
    let ny = grid.size.y;
    for j in 0..ny {
        assert!((grid.spacing.y[j] - grid.spacing.y[ny - 1 - j]).abs() < 1e-12);
    }
    for k in 0..grid.size.z {
        for j in 0..ny {
            for i in 0..grid.size.x {
                assert_eq!(setup.sigma_k[[k, j, i]], setup.sigma_k[[k, ny - 1 - j, i]]);
            }
        }
    }
    assert_eq!(geom.launches.len(), 2);
    assert_eq!(geom.probes.len(), 3);
    assert_eq!(setup.sources.len(), 2);
}

#[pollster::test]
async fn gpu_basic_scenarios_pass_through_unified_evaluator() {
    let ctx = get_test_context().await;

    // 1. Dipole scenario (runs until pulse + k * max_dist_to_cpml / c0 to verify full CPML absorption)
    let mut dipole = ScenarioConfig::new::<Dipole>(DipoleConfig {
        size: Vector3::new(28, 28, 24),
        cell_spacing: Vector3::new(1.0, 1.0, 1.0),
        pml: PmlConfig::uniform(6),
        source_length: 6,
        source_direction: Axis3D::Z,
        source_amplitude: 1.0,
    })
    .build(ctx.clone())
    .unwrap();
    let dipole_steps = dipole.target_steps();
    let rep = dipole.run_and_evaluate(dipole_steps).await;
    rep.assert_all_passed("dipole");

    // Also verify the default visualiser Dipole preset (64x64x32, 8-cell CPML).
    let mut default_dipole = ec_fdtd_scenarios::ScenarioId::Dipole
        .default_config()
        .build(ctx.clone())
        .unwrap();
    let default_dipole_steps = default_dipole.target_steps();
    // Long enough for the wave to get from the middle to the farthest corner, with cells of 1 m
    let to_corner_m = (32f64.powi(2) + 32f64.powi(2) + 16f64.powi(2)).sqrt();
    let run_time_s = default_dipole_steps as f64 * default_dipole.sim.dt();
    assert!(run_time_s > to_corner_m / ec_fdtd_scenarios::rf_math::C0_SI);
    let rep_default = default_dipole.run_and_evaluate(default_dipole_steps).await;
    rep_default.assert_all_passed("dipole_default");

    // 2. Single-ended microstrip confinement
    let mut single = ScenarioConfig::new::<SingleEndedMicrostrip>(SingleEndedPairConfig {
        board: small_board(8.8e-3, 3.2e-3),
        trace_width_m: 0.4e-3,
        source_amplitude: 1.0,
    })
    .build(ctx.clone())
    .unwrap();
    let single_steps = single.target_steps();
    let rep = single.run_and_evaluate(single_steps).await;
    rep.assert_all_passed("single_ended_microstrip");

    // 3. Differential pair antisymmetry & virtual ground
    let mut diff = ScenarioConfig::new::<DifferentialPair>(DifferentialPairConfig {
        board: small_board(8.8e-3, 4.0e-3),
        trace_width_m: 0.4e-3,
        trace_gap_m: 0.4e-3,
        source_amplitude: 1.0,
    })
    .build(ctx)
    .unwrap();
    let diff_steps = diff.target_steps();
    let rep = diff.run_and_evaluate(diff_steps).await;
    rep.assert_all_passed("differential_pair");
}

#[test]
fn setup_builders_return_err_for_invalid_configs() {
    let bad_dipole = DipoleConfig {
        source_length: 0,
        ..Default::default()
    };
    assert!(create_dipole(&bad_dipole).is_err());

    let bad_se = SingleEndedPairConfig {
        trace_width_m: 100e-3,
        ..Default::default()
    };
    assert!(bad_se.compile().is_err());

    let bad_diff = DifferentialPairConfig {
        trace_gap_m: 0.0,
        ..Default::default()
    };
    assert!(bad_diff.compile().is_err());
}

/// Every physically declared scenario recompiles its scene on the CPU (for the workbench's
/// geometry layers and inspector), and the mesh is the grid the scenario bakes.
#[test]
fn gpu_declared_scenarios_compile_the_scene_they_bake() {
    use ec_fdtd_scenarios::ScenarioId;

    let mut declared = 0;
    for id in ScenarioId::ALL {
        let config = id.default_config();
        let Some(compiled) = config.compile_scene() else {
            continue;
        };
        let (scene, discrete, report) = compiled.unwrap_or_else(|e| panic!("{id:?}: {e}"));
        assert!(!scene.ops().is_empty(), "{id:?}");
        assert_eq!(discrete.size, report.grid.size, "{id:?}");
        // Every scenario meshes within the PIT-007 rules its mesher enables: the thirds rule
        // everywhere, and quarter-wave clearance on the radiating structures.
        assert!(
            report.violations.is_empty(),
            "{id:?}: {:#?}",
            report.violations
        );
        declared += 1;
    }
    assert!(declared >= 20, "only {declared} scenarios have a declared scene");

    pollster::block_on(async {
        let ctx = get_test_context().await;
        let config = ScenarioId::Microstrip50OhmFr4.default_config();
        let (_, discrete, _) = config.compile_scene().unwrap().unwrap();
        let built = config.build(ctx.clone()).unwrap();
        assert_eq!(built.sim.size(), discrete.size);
        assert_eq!(built.sim.dt(), discrete.dt);
    });
}
