use cgmath::{Vector2, Vector3};
use ec_fdtd_3d::{
    cpml::PmlConfig,
    setups::{DifferentialPairConfig, DipoleConfig, SingleEndedPairConfig},
};
use gpu_common::tests::{get_test_harness, read_array};
use visualiser_ui::{
    controller::SimulationController,
    ec_fdtd_3d_viewer::GridViewer,
    setup_config::{ExcitationConfig, SetupEditor, SetupKind, SetupPreset},
};

#[pollster::test]
async fn setup_editor_switches_presets_and_builds_all_variants() {
    let (device, _queue) = get_test_harness().await;

    let mut dipole = DipoleConfig::default();
    dipole.size = Vector3::new(32, 32, 20);
    dipole.pml = PmlConfig::uniform(4);
    dipole.source_length = 6;

    let initial_preset = SetupPreset::Dipole(dipole);
    let initial_excitation = ExcitationConfig::for_setup(SetupKind::Dipole);
    let mut editor = SetupEditor::new(initial_preset.clone(), initial_excitation);

    // Override trace presets to compact sizes for fast GPU allocation in tests.
    editor.single_ended = SingleEndedPairConfig {
        size: Vector3::new(32, 24, 18),
        pml: PmlConfig::uniform(4),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        port_margin_x: 2,
        ..SingleEndedPairConfig::default()
    };
    editor.differential = DifferentialPairConfig {
        size: Vector3::new(32, 28, 18),
        pml: PmlConfig::uniform(4),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        trace_gap: 2,
        port_margin_x: 2,
        ..DifferentialPairConfig::default()
    };

    assert!(!editor.is_dirty());

    for (kind, expected_sources) in [
        (SetupKind::Dipole, 1usize),
        (SetupKind::SingleEndedPair, 1usize),
        (SetupKind::DifferentialPair, 2usize),
    ] {
        editor.select_kind(kind);
        editor.pml_enabled = true;
        let preset = editor.current_preset();
        let setup = preset.build(device.clone()).expect("preset should build");
        assert_eq!(setup.sources.len(), expected_sources);
        assert!(setup.grid.pml.is_enabled());

        // Toggling CPML off preserves draft thicknesses while producing a disabled PML setup.
        editor.pml_enabled = false;
        let disabled_preset = editor.current_preset();
        let disabled_setup = disabled_preset
            .build(device.clone())
            .expect("disabled PML preset should build");
        assert!(!disabled_setup.grid.pml.is_enabled());
    }

    editor.select_kind(SetupKind::DifferentialPair);
    assert!(editor.is_dirty());
    let applied_preset = editor.current_preset();
    let applied_exc = editor.current_excitation();
    editor.mark_applied(applied_preset, applied_exc);
    assert!(!editor.is_dirty());
}

#[pollster::test]
async fn grid_viewer_scales_camera_to_physical_extent_and_clamps_z_slice() {
    let (device, queue) = get_test_harness().await;

    let mut viewer = GridViewer::new(device.clone(), queue, Vector2::new(64, 64));

    let dipole_setup = SetupPreset::Dipole(DipoleConfig {
        size: Vector3::new(32, 32, 24),
        cell_spacing: Vector3::new(1.0, 1.0, 1.0),
        pml: PmlConfig::uniform(4),
        source_length: 6,
        ..DipoleConfig::default()
    })
    .build(device.clone())
    .unwrap();

    viewer.set_view_to_grid(&dipole_setup.grid);
    viewer.set_z_slice(20);
    assert_eq!(viewer.z_slice(), 20);
    let dipole_zoom = viewer.camera_zoom();
    assert!((dipole_zoom - (2.0 / 32.0)).abs() < 1e-5);

    // Switching to a shorter, millimeter-scale microstrip grid clamps z_slice and rescales zoom.
    let pcb_setup = SetupPreset::SingleEndedPair(SingleEndedPairConfig {
        size: Vector3::new(40, 24, 16),
        cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
        pml: PmlConfig::uniform(4),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        port_margin_x: 2,
        ..SingleEndedPairConfig::default()
    })
    .build(device)
    .unwrap();

    viewer.set_view_to_grid(&pcb_setup.grid);
    assert_eq!(viewer.z_slice(), 15);
    let expected_pcb_zoom = 2.0 / (40.0 * 0.2e-3);
    assert!(
        (viewer.camera_zoom() - expected_pcb_zoom).abs() < 1e-3 * expected_pcb_zoom,
        "expected zoom {expected_pcb_zoom}, got {}",
        viewer.camera_zoom()
    );
}

#[pollster::test]
async fn simulation_controller_steps_resets_and_switches_setups() {
    let (device, queue) = get_test_harness().await;

    let dipole_preset = SetupPreset::Dipole(DipoleConfig {
        size: Vector3::new(24, 24, 20),
        pml: PmlConfig::uniform(4),
        source_length: 4,
        ..DipoleConfig::default()
    });
    let dipole_exc = ExcitationConfig::for_setup(SetupKind::Dipole);

    let mut controller = SimulationController::new(
        device.clone(),
        queue.clone(),
        &dipole_preset,
        dipole_exc,
    )
    .expect("initial dipole controller");

    assert_eq!(controller.stats().current_step, 0);
    assert_eq!(controller.setup().sources.len(), 1);

    controller.step(12);
    assert_eq!(controller.stats().current_step, 12);

    let vx_after_step = read_array(&device, &queue, &controller.setup().grid.voltage.x.gpu).await;
    let peak = vx_after_step
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    assert!(peak.is_finite() && peak > 0.0, "expected nonzero finite V_x after stepping, got {peak}");

    controller.reset();
    assert_eq!(controller.stats().current_step, 0);
    let vx_after_reset = read_array(&device, &queue, &controller.setup().grid.voltage.x.gpu).await;
    let reset_peak = vx_after_reset
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    assert_eq!(reset_peak, 0.0, "reset should zero GPU field buffers");

    // Switch to a differential pair setup and step again.
    let diff_preset = SetupPreset::DifferentialPair(DifferentialPairConfig {
        size: Vector3::new(32, 28, 18),
        pml: PmlConfig::uniform(4),
        bottom_air_cells: 1,
        metal_thickness: 1,
        substrate_thickness: 3,
        trace_width: 2,
        trace_gap: 2,
        port_margin_x: 2,
        ..DifferentialPairConfig::default()
    });
    let diff_exc = ExcitationConfig::for_setup(SetupKind::DifferentialPair);

    controller
        .load_setup(&diff_preset, diff_exc)
        .expect("differential pair load");
    assert_eq!(controller.stats().active_setup_kind, SetupKind::DifferentialPair);
    assert_eq!(controller.stats().current_step, 0);
    assert_eq!(controller.setup().sources.len(), 2);

    controller.step(8);
    assert_eq!(controller.stats().current_step, 8);
    let vz_diff = read_array(&device, &queue, &controller.setup().grid.voltage.z.gpu).await;
    assert!(vz_diff.iter().all(|v| v.is_finite()));
    let diff_peak = vz_diff.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    assert!(diff_peak > 0.0, "expected nonzero finite V_z after differential stepping");
}
