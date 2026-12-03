use cgmath::Vector3;
use ec_fdtd_3d::cpml::PmlConfig;
use ec_fdtd_scenarios::{
    ScenarioId,
    setups::{DipoleConfig, SingleEndedPairConfig, create_dipole, create_single_ended_pair},
};
use gpu_common::tests::get_test_harness;
use visualiser_ui::{
    app::VisualiserUi,
    driver::SimulationDriver,
    ec_fdtd_3d_viewer::GridViewer,
    scenario_ui::ScenarioDriver,
};

#[pollster::test]
async fn scenario_driver_switches_across_scenario_families_and_evaluates_reports() {
    let (device, queue) = get_test_harness().await;

    let mut driver = ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::LumpedRcStep)
        .expect("initial lumped RC scenario");

    // Step through the full recommended RC duration and verify the report passes.
    let target = driver.built().scenario.recommended_steps();
    driver.step(target);
    let report = driver.refresh_report().await;
    report.assert_all_passed("ScenarioDriver LumpedRcStep");
    assert!(!report.plots.is_empty());
    assert!(!report.info.is_empty());

    // Reset zeroes step counter and clears probe samples.
    driver.reset();
    assert_eq!(driver.status().current_step, 0);
    assert_eq!(driver.built().sim.probes().recorded_samples(), 0);

    // Switch through representative scenarios from every category.
    for id in [
        ScenarioId::Dipole,
        ScenarioId::SingleEndedMicrostrip,
        ScenarioId::DifferentialPair,
        ScenarioId::Microstrip50OhmFr4,
        ScenarioId::PecSheet50OhmFr4,
        ScenarioId::SteppedImpedanceSParams,
        ScenarioId::LumpedLoad50Ohm,
        ScenarioId::LumpedLcResonator,
    ] {
        driver
            .select_scenario(id)
            .unwrap_or_else(|e| panic!("failed to load {id:?}: {e}"));
        assert_eq!(driver.selected_id(), id);
        assert!(driver.take_grid_rebind());
        driver.step(8);
        assert_eq!(driver.status().current_step, 8);
        let rep = driver.refresh_report().await;
        assert!(!rep.info.is_empty(), "{id:?} should expose setup info rows");
        assert!(!rep.metrics.is_empty(), "{id:?} should expose metric rows");
    }
}

#[pollster::test]
async fn scenario_driver_nonblocking_poll_updates_report_headlessly() {
    let (device, queue) = get_test_harness().await;
    let mut ui_app = VisualiserUi::new(device.clone(), queue.clone(), ScenarioId::LumpedLcResonator)
        .expect("LC scenario UI");
    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);

    // Step and pump non-blocking poll_async across frames until the GPU readback completes.
    ui_app.driver_mut().step(32);
    let mut got_samples = false;
    for _ in 0..64 {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        egui_ctx.begin_pass(egui::RawInput::default());
        egui_ctx.root_ui(|ui| ui_app.render_ui(ui));
        let mut out = egui_ctx.end_pass();
        out.textures_delta.clear();
        if let Some(plot) = ui_app.driver().report().plots.first()
            && plot.series.iter().any(|s| !s.points.is_empty())
        {
            got_samples = true;
            break;
        }
    }
    assert!(
        got_samples,
        "non-blocking PendingProbeReadback should populate egui_plot series"
    );
}

#[pollster::test]
async fn grid_viewer_scales_camera_to_physical_extent_and_clamps_z_slice() {
    let (device, _queue) = get_test_harness().await;
    let mut viewer = GridViewer::new(device.clone());

    let dipole_setup = create_dipole(
        device.clone(),
        &DipoleConfig {
            size: Vector3::new(32, 32, 24),
            cell_spacing: Vector3::new(1.0, 1.0, 1.0),
            pml: PmlConfig::uniform(4),
            source_length: 6,
            ..DipoleConfig::default()
        },
    )
    .unwrap();

    viewer.set_view_to_grid(&dipole_setup.grid);
    viewer.set_z_slice(20);
    assert_eq!(viewer.z_slice(), 20);
    let dipole_zoom = viewer.camera_zoom();
    assert!((dipole_zoom - (2.0 / 32.0)).abs() < 1e-5);

    // Switching to a shorter, millimeter-scale microstrip grid clamps z_slice and rescales zoom.
    let pcb_setup = create_single_ended_pair(
        device,
        &SingleEndedPairConfig {
            size: Vector3::new(40, 24, 16),
            cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
            pml: PmlConfig::uniform(4),
            bottom_air_cells: 1,
            metal_thickness: 1,
            substrate_thickness: 3,
            trace_width: 2,
            port_margin_x: 2,
            ..SingleEndedPairConfig::default()
        },
    )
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
