//! Core setup builder and early verification scenario integration tests (moved from
//! `ec_fdtd_3d/tests/setup.rs`).

use cgmath::Vector3;
use ec_fdtd_3d::cpml::PmlConfig;
use ec_fdtd_scenarios::{
    ScenarioConfig,
    setups::{
        AIR_EPSILON_R, COPPER_SIGMA, DifferentialPairConfig, DipoleConfig, FR4_EPSILON_R,
        SingleEndedPairConfig, VACUUM_MU_R, create_differential_pair, create_dipole,
        create_single_ended_pair,
    },
};
use gpu_common::{primitives::Axis3D, tests::get_test_harness};

#[pollster::test]
async fn dipole_setup_initializes_grid_and_source() {
    let (device, _queue) = get_test_harness().await;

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
    let setup = create_dipole(device, &cfg).expect("valid dipole setup");

    assert_eq!(setup.size, cfg.size);
    assert!(setup.grid.dt > 0.0 && setup.grid.dt.is_finite());
    assert_eq!(setup.grid.pml, cfg.pml);
    assert!(setup.grid.grid_spacing.x.cpu.iter().all(|&v| v == 0.5));
    assert_eq!(setup.grid.grid_lines.x.cpu[32], 16.0);
    assert!(setup.grid.epsilon_r.cpu.iter().all(|&v| v == AIR_EPSILON_R));
    assert!(setup.grid.mu_r.cpu.iter().all(|&v| v == VACUUM_MU_R));
    assert!(setup.grid.sigma_k.cpu.iter().all(|&v| v == 0.0));

    assert_eq!(setup.sources.len(), 1);
    let src = &setup.sources[0].cpu;
    assert_eq!(src.direction, Axis3D::Z);
    assert_eq!(src.offset, Vector3::new(16, 15, 8));
    assert_eq!(src.size, Vector3::new(1, 1, 8));
    assert_eq!(src.value, 2.5);
}

#[pollster::test]
async fn single_ended_pair_setup_initializes_materials_and_port() {
    let (device, _queue) = get_test_harness().await;

    let cfg = SingleEndedPairConfig {
        size: Vector3::new(48, 28, 22),
        cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
        pml: PmlConfig::uniform(6),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        port_margin_x: 3,
        substrate_epsilon_r: FR4_EPSILON_R,
        conductor_sigma: COPPER_SIGMA,
        source_amplitude: 1.0,
    };
    let setup = create_single_ended_pair(device, &cfg).expect("valid single-ended setup");

    let gnd_z = cfg.ground_z_range();
    let sub_z = cfg.substrate_z_range();
    let trace_z = cfg.trace_z_range();
    let trace_y = cfg.trace_y_range();

    assert_eq!(gnd_z, 7..8);
    assert_eq!(sub_z, 8..11);
    assert_eq!(trace_z, 11..12);
    assert_eq!(trace_y, 13..15);
    assert_eq!(cfg.port_x(), 9);

    for k in 0..cfg.size.z {
        for j in 0..cfg.size.y {
            for i in 0..cfg.size.x {
                let eps = setup.grid.epsilon_r.cpu[[k, j, i]];
                let sig = setup.grid.sigma_k.cpu[[k, j, i]];
                let mu = setup.grid.mu_r.cpu[[k, j, i]];
                assert_eq!(mu, VACUUM_MU_R);

                let expected_eps = if sub_z.contains(&k) { FR4_EPSILON_R } else { AIR_EPSILON_R };
                let expected_sig = if gnd_z.contains(&k) || (trace_z.contains(&k) && trace_y.contains(&j)) {
                    COPPER_SIGMA
                } else {
                    0.0
                };
                assert_eq!(eps, expected_eps);
                assert_eq!(sig, expected_sig);
            }
        }
    }

    assert_eq!(setup.sources.len(), 1);
    let port = &setup.sources[0].cpu;
    assert_eq!(port.direction, Axis3D::Z);
    assert_eq!(port.offset, Vector3::new(9, 13, 8));
    assert_eq!(port.size, Vector3::new(1, 3, 3));
    assert_eq!(port.value, 1.0);
}

#[pollster::test]
async fn differential_pair_setup_initializes_symmetric_traces_and_opposite_ports() {
    let (device, _queue) = get_test_harness().await;

    let cfg = DifferentialPairConfig {
        size: Vector3::new(48, 32, 22),
        cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
        pml: PmlConfig::uniform(6),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        trace_gap: 2,
        port_margin_x: 3,
        substrate_epsilon_r: FR4_EPSILON_R,
        conductor_sigma: COPPER_SIGMA,
        source_amplitude: 1.5,
    };
    let setup = create_differential_pair(device, &cfg).expect("valid differential setup");

    let neg_y = cfg.neg_trace_y_range();
    let pos_y = cfg.pos_trace_y_range();
    assert_eq!(neg_y, 13..15);
    assert_eq!(pos_y, 17..19);
    assert_eq!(neg_y.start + pos_y.end, cfg.size.y);
    assert_eq!(setup.sources.len(), 2);
    assert_eq!(setup.sources[0].cpu.value, 1.5);
    assert_eq!(setup.sources[1].cpu.value, -1.5);
}

#[pollster::test]
async fn basic_scenarios_pass_through_unified_evaluator() {
    let (device, queue) = get_test_harness().await;

    // 1. Dipole scenario (runs until pulse + k * max_dist_to_cpml / c0 to verify full CPML absorption)
    let mut dipole = ScenarioConfig::Dipole(DipoleConfig {
        size: Vector3::new(28, 28, 24),
        cell_spacing: Vector3::new(1.0, 1.0, 1.0),
        pml: PmlConfig::uniform(6),
        source_length: 6,
        source_direction: Axis3D::Z,
        source_amplitude: 1.0,
    })
    .build(device.clone(), queue.clone())
    .unwrap();
    let dipole_steps = dipole.target_steps();
    let rep = dipole.run_and_evaluate(dipole_steps).await;
    rep.assert_all_passed("dipole");

    // Also verify the default visualiser Dipole preset (64x64x32, 8-cell CPML).
    let mut default_dipole = ec_fdtd_scenarios::ScenarioId::Dipole
        .default_config()
        .build(device.clone(), queue.clone())
        .unwrap();
    let default_dipole_steps = default_dipole.target_steps();
    assert!(default_dipole_steps > 160);
    let rep_default = default_dipole.run_and_evaluate(default_dipole_steps).await;
    rep_default.assert_all_passed("dipole_default");

    // 2. Single-ended microstrip confinement
    let mut single = ScenarioConfig::SingleEnded(SingleEndedPairConfig {
        size: Vector3::new(56, 28, 22),
        cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
        pml: PmlConfig::uniform(6),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        port_margin_x: 3,
        substrate_epsilon_r: FR4_EPSILON_R,
        conductor_sigma: COPPER_SIGMA,
        source_amplitude: 1.0,
    })
    .build(device.clone(), queue.clone())
    .unwrap();
    let single_steps = single.target_steps();
    let rep = single.run_and_evaluate(single_steps).await;
    rep.assert_all_passed("single_ended_microstrip");

    // 3. Differential pair antisymmetry & virtual ground
    let mut diff = ScenarioConfig::Differential(DifferentialPairConfig {
        size: Vector3::new(56, 32, 22),
        cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
        pml: PmlConfig::uniform(6),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        trace_gap: 2,
        port_margin_x: 3,
        substrate_epsilon_r: FR4_EPSILON_R,
        conductor_sigma: COPPER_SIGMA,
        source_amplitude: 1.0,
    })
    .build(device, queue)
    .unwrap();
    let diff_steps = diff.target_steps();
    let rep = diff.run_and_evaluate(diff_steps).await;
    rep.assert_all_passed("differential_pair");
}

#[pollster::test]
async fn setup_builders_return_err_for_invalid_configs() {
    let (device, _queue) = get_test_harness().await;

    let bad_dipole = DipoleConfig {
        source_length: 0,
        ..Default::default()
    };
    assert!(create_dipole(device.clone(), &bad_dipole).is_err());

    let bad_se = SingleEndedPairConfig {
        substrate_thickness: 100,
        ..Default::default()
    };
    assert!(create_single_ended_pair(device.clone(), &bad_se).is_err());

    let bad_diff = DifferentialPairConfig {
        trace_gap: 0,
        ..Default::default()
    };
    assert!(create_differential_pair(device, &bad_diff).is_err());
}
