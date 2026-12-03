use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    runner::Engine,
    setups::{
        AIR_EPSILON_R, COPPER_SIGMA, DifferentialPairConfig, DipoleConfig, FR4_EPSILON_R,
        SingleEndedPairConfig, VACUUM_MU_R, create_differential_pair, create_dipole,
        create_single_ended_pair,
    },
};
use gpu_common::{
    primitives::Axis3D,
    tests::{get_test_harness, read_array},
};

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
                assert_eq!(eps, expected_eps, "epsilon_r mismatch at ({i}, {j}, {k})");
                assert_eq!(sig, expected_sig, "sigma_k mismatch at ({i}, {j}, {k})");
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

    let gnd_z = cfg.ground_z_range();
    let sub_z = cfg.substrate_z_range();
    let trace_z = cfg.trace_z_range();
    let neg_y = cfg.neg_trace_y_range();
    let pos_y = cfg.pos_trace_y_range();

    assert_eq!(neg_y, 13..15);
    assert_eq!(pos_y, 17..19);
    // Exact mirror symmetry around y = 16.
    assert_eq!(neg_y.start + pos_y.end, cfg.size.y);
    assert_eq!(neg_y.end + pos_y.start, cfg.size.y);

    // Gap between the two traces must be non-conductive air at trace_z.
    for j in neg_y.end..pos_y.start {
        assert_eq!(setup.grid.sigma_k.cpu[[trace_z.start, j, 20]], 0.0);
        assert_eq!(setup.grid.epsilon_r.cpu[[trace_z.start, j, 20]], AIR_EPSILON_R);
    }
    // Both traces and ground plane are conductive copper.
    for j in neg_y.clone() {
        assert_eq!(setup.grid.sigma_k.cpu[[trace_z.start, j, 20]], COPPER_SIGMA);
    }
    for j in pos_y.clone() {
        assert_eq!(setup.grid.sigma_k.cpu[[trace_z.start, j, 20]], COPPER_SIGMA);
    }
    assert_eq!(setup.grid.sigma_k.cpu[[gnd_z.start, 16, 20]], COPPER_SIGMA);
    assert_eq!(setup.grid.epsilon_r.cpu[[sub_z.start, 16, 20]], FR4_EPSILON_R);

    assert_eq!(setup.sources.len(), 2);
    let pos_port = &setup.sources[0].cpu;
    let neg_port = &setup.sources[1].cpu;
    assert_eq!(pos_port.direction, Axis3D::Z);
    assert_eq!(neg_port.direction, Axis3D::Z);
    assert_eq!(pos_port.offset, Vector3::new(9, 17, 8));
    assert_eq!(neg_port.offset, Vector3::new(9, 13, 8));
    assert_eq!(pos_port.size, Vector3::new(1, 3, 3));
    assert_eq!(neg_port.size, Vector3::new(1, 3, 3));
    assert_eq!(pos_port.value, 1.5);
    assert_eq!(neg_port.value, -1.5);
}

#[pollster::test]
async fn dipole_setup_bakes_and_steps_cleanly() {
    let (device, queue) = get_test_harness().await;
    let cfg = DipoleConfig {
        size: Vector3::new(28, 28, 24),
        cell_spacing: Vector3::new(1.0, 1.0, 1.0),
        pml: PmlConfig::uniform(6),
        source_length: 6,
        source_direction: Axis3D::Z,
        source_amplitude: 1.0,
    };
    let mut setup = create_dipole(device.clone(), &cfg).expect("valid dipole setup");
    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);

    let mut peak_probe = 0.0f32;
    for step in 0..60 {
        let arg = (step as f32 - 10.0) / 3.0;
        setup.sources[0].cpu.value = -arg * (-0.5 * arg * arg).exp();
        engine.step_fdtd(&queue, &mut setup);
        if step % 5 == 0 {
            let vz = read_array(&device, &queue, &setup.grid.voltage.z.gpu).await;
            peak_probe = peak_probe.max(vz[[12, 14, 18]].abs());
        }
    }

    engine.copy_voltage_current_to_cpu(&queue, &mut setup).await;
    assert!(peak_probe > 0.0, "dipole pulse should radiate to probe");
    assert!(setup.grid.voltage.z.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.x.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.y.cpu.iter().all(|v| v.is_finite()));
}

#[pollster::test]
async fn single_ended_pair_guides_wave_along_trace() {
    let (device, queue) = get_test_harness().await;
    let cfg = SingleEndedPairConfig {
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
    };
    let mut setup = create_single_ended_pair(device.clone(), &cfg).expect("valid single-ended setup");
    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);

    let sub_k = cfg.substrate_z_range().start + 1;
    let trace_center_y = cfg.trace_y_range().start + 1;
    let far_y = cfg.pml.thickness.y.neg + 1;
    let probe_x = cfg.port_x() + 14;

    let mut peak_under_trace = 0.0f32;
    let mut peak_off_trace = 0.0f32;

    for step in 0..140 {
        let arg = (step as f32 - 14.0) / 3.5;
        setup.sources[0].cpu.value = -arg * (-0.5 * arg * arg).exp();
        engine.step_fdtd(&queue, &mut setup);
        if step >= 40 && step % 4 == 0 {
            let vz = read_array(&device, &queue, &setup.grid.voltage.z.gpu).await;
            peak_under_trace = peak_under_trace.max(vz[[sub_k, trace_center_y, probe_x]].abs());
            peak_off_trace = peak_off_trace.max(vz[[sub_k, far_y, probe_x]].abs());
        }
    }

    engine.copy_voltage_current_to_cpu(&queue, &mut setup).await;
    assert!(setup.grid.voltage.x.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.voltage.y.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.voltage.z.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.x.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.y.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.z.cpu.iter().all(|v| v.is_finite()));

    assert!(peak_under_trace > 0.0, "guided pulse should reach downstream probe under trace");
    assert!(
        peak_under_trace > peak_off_trace * 3.0,
        "expected field confinement under microstrip trace: under={peak_under_trace}, off={peak_off_trace}"
    );
}

#[pollster::test]
async fn differential_pair_propagates_antisymmetric_differential_mode() {
    let (device, queue) = get_test_harness().await;
    let cfg = DifferentialPairConfig {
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
    };
    let mut setup = create_differential_pair(device.clone(), &cfg).expect("valid differential setup");
    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);

    let sub_k = cfg.substrate_z_range().start + 1;
    let pos_center_y = cfg.pos_trace_y_range().start + 1; // j = 18
    let neg_center_y = cfg.neg_trace_y_range().start + 1; // j = 14
    let mid_y = cfg.size.y / 2;                           // j = 16 (virtual ground plane)
    let probe_x = cfg.port_x() + 14;

    let mut peak_pos = 0.0f32;
    let mut max_antisym_err = 0.0f32;
    let mut max_mid_plane = 0.0f32;

    for step in 0..140 {
        let arg = (step as f32 - 14.0) / 3.5;
        let pulse = -arg * (-0.5 * arg * arg).exp();
        setup.sources[0].cpu.value = pulse;
        setup.sources[1].cpu.value = -pulse;
        engine.step_fdtd(&queue, &mut setup);

        if step >= 40 && step % 4 == 0 {
            let vz = read_array(&device, &queue, &setup.grid.voltage.z.gpu).await;
            let v_pos = vz[[sub_k, pos_center_y, probe_x]];
            let v_neg = vz[[sub_k, neg_center_y, probe_x]];
            let v_mid = vz[[sub_k, mid_y, probe_x]];
            peak_pos = peak_pos.max(v_pos.abs());
            max_antisym_err = max_antisym_err.max((v_pos + v_neg).abs());
            max_mid_plane = max_mid_plane.max(v_mid.abs());
        }
    }

    engine.copy_voltage_current_to_cpu(&queue, &mut setup).await;
    assert!(setup.grid.voltage.x.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.voltage.y.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.voltage.z.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.x.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.y.cpu.iter().all(|v| v.is_finite()));
    assert!(setup.grid.current.z.cpu.iter().all(|v| v.is_finite()));

    assert!(peak_pos > 0.0, "differential pulse should propagate downstream");
    let rel_antisym_err = max_antisym_err / peak_pos;
    let rel_mid_plane = max_mid_plane / peak_pos;
    assert!(
        rel_antisym_err < 1e-4,
        "expected antisymmetric differential mode (v_pos == -v_neg): rel_err={rel_antisym_err}"
    );
    assert!(
        rel_mid_plane < 1e-4,
        "expected virtual ground on symmetry midplane: rel_mid={rel_mid_plane}"
    );
}

#[pollster::test]
async fn setup_builders_return_err_for_invalid_configs() {
    let (device, _queue) = get_test_harness().await;

    let mut bad_dipole = DipoleConfig::default();
    bad_dipole.source_length = 0;
    assert!(create_dipole(device.clone(), &bad_dipole).is_err());

    let mut bad_se = SingleEndedPairConfig::default();
    bad_se.substrate_thickness = 100;
    assert!(create_single_ended_pair(device.clone(), &bad_se).is_err());

    let mut bad_diff = DifferentialPairConfig::default();
    bad_diff.trace_gap = 0;
    assert!(create_differential_pair(device, &bad_diff).is_err());
}
