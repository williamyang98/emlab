use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    probes::{FieldComponent, ProbeSpec},
    runner::Engine,
    simulation::Simulation,
};
use ec_fdtd_scenarios::{
    ScenarioId,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    setups::{DipoleConfig, create_dipole},
};
use gpu_common::{primitives::Axis3D, tests::get_test_harness};
use visualiser_ui::{
    app::{ViewerKind, VisualiserUi},
    driver::{
        CustomSimulationDriver, SetupInspector, SimulationDriver, SimulationRef, StepAction,
    },
    ec_fdtd_3d_viewer::GridComponents,
    scripted_driver::{ScriptedDriver, ScriptedItemStatus, ScriptedSuiteItem},
};

fn compact_dipole_cfg() -> DipoleConfig {
    DipoleConfig {
        size: Vector3::new(24, 24, 18),
        pml: PmlConfig::uniform(4),
        source_length: 4,
        ..DipoleConfig::default()
    }
}

fn run_headless_ui_frame<D: SimulationDriver>(
    ctx: &egui::Context,
    ui_app: &mut VisualiserUi<D>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut egui_wgpu::Renderer,
) -> bool {
    let mut full_output = ctx.run_ui(egui::RawInput::default(), |ui| {
        ui_app.render_ui(ui);
    });
    let needs_repaint = full_output
        .viewport_output
        .values()
        .any(|out| out.repaint_delay.is_zero());
    full_output.textures_delta.clear();

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("headless_driver_test_encoder"),
    });
    ui_app.on_command_encoder(&mut encoder, renderer);
    queue.submit([encoder.finish()]);
    needs_repaint
}

#[pollster::test]
async fn custom_driver_borrows_simulation_runs_callback_and_surfaces_errors() {
    let (device, queue) = get_test_harness().await;
    let setup = create_dipole(device.clone(), &compact_dipole_cfg()).unwrap();
    let mut sim = Simulation::new_baked(device.clone(), queue.clone(), setup);
    sim.add_probe(ProbeSpec::domain_max_abs(
        "vz_max",
        FieldComponent::Voltage(Axis3D::Z),
        &sim.setup().grid,
    ))
    .unwrap();

    // Advance 4 steps headless before opening the visualiser.
    sim.run_steps(4, 4, Some(1));
    assert_eq!(sim.current_step(), 4);

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );

    let mut callback_calls = 0usize;
    {
        let driver = CustomSimulationDriver::with_callback(
            "Python Callback Debug",
            SimulationRef::Borrowed(&mut sim),
            |s, steps| {
                callback_calls += 1;
                if callback_calls >= 2 {
                    return Err("simulated python callback error".to_owned());
                }
                s.run_steps(steps, steps, Some(1));
                Ok(())
            },
        );
        let mut ui_app = VisualiserUi::with_driver(device.clone(), queue.clone(), driver);
        ui_app.set_steps_per_frame(3);
        ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);

        let status = ui_app.driver().status();
        assert_eq!(status.current_step, 4);
        assert!(status.can_step);
        assert!(status.can_reset);
        assert!(!status.is_running);

        // Warm up initial egui panel layout convergence, then verify steady-state paused frame
        // does not step or request continuous repaints.
        for _ in 0..2 {
            run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
        }
        let repaint = run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
        assert!(!repaint);
        assert_eq!(ui_app.driver().status().current_step, 4);

        // Start playback -> 1st running frame executes callback (3 steps) and requests repaint.
        ui_app.driver_mut().set_running(true);
        let repaint = run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
        assert!(repaint);
        assert_eq!(ui_app.driver().status().current_step, 7);
        assert!(ui_app.driver().status().last_error.is_none());

        // 2nd running frame triggers callback error -> playback pauses automatically and records error.
        run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
        let err_status = ui_app.driver().status();
        assert!(!err_status.is_running);
        assert_eq!(
            err_status.last_error.as_deref(),
            Some("simulated python callback error")
        );
        // Once paused after error, further frames do not advance the simulation.
        run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
        assert_eq!(ui_app.driver().status().current_step, 7);
    }

    // Original Simulation remains usable after VisualiserUi drops, with all 7 probe samples intact.
    assert_eq!(sim.current_step(), 7);
    let probes = sim.read_probes().await;
    assert_eq!(probes.shape(), &[7, 1]);
    assert!(probes[[6, 0]] > 0.0 && probes[[6, 0]].is_finite());
}

#[pollster::test]
async fn custom_driver_constant_sources_and_read_only_modes() {
    let (device, queue) = get_test_harness().await;
    let setup = create_dipole(device.clone(), &compact_dipole_cfg()).unwrap();
    let mut sim = Simulation::new_baked(device.clone(), queue.clone(), setup);
    sim.add_probe(ProbeSpec::domain_max_abs(
        "vz_max",
        FieldComponent::Voltage(Axis3D::Z),
        &sim.setup().grid,
    ))
    .unwrap();

    // ConstantSources mode steps, records probes, and resets cleanly.
    {
        let mut driver = CustomSimulationDriver::from_borrowed(
            "Constant Sources",
            &mut sim,
            StepAction::ConstantSources {
                record_stride: Some(1),
            },
        );
        driver.step(5);
        assert_eq!(driver.status().current_step, 5);
        driver.reset();
        assert_eq!(driver.status().current_step, 0);
        driver.step(3);
    }
    let samples = sim.read_probes().await;
    assert_eq!(samples.shape(), &[3, 1]);
    assert!(samples[[2, 0]] > 0.0);

    // ReadOnly mode disables stepping and reset completely.
    {
        let mut driver =
            CustomSimulationDriver::from_borrowed("Read Only", &mut sim, StepAction::ReadOnly);
        assert!(!driver.status().can_step);
        assert!(!driver.status().can_reset);
        driver.set_running(true);
        assert!(!driver.status().is_running);
        driver.step(10);
        driver.reset();
        assert_eq!(driver.status().current_step, 3);
    }
}

#[pollster::test]
async fn setup_inspector_and_scenario_driver_render_both_viewer_modes() {
    let (device, queue) = get_test_harness().await;
    let cfg = compact_dipole_cfg();

    // SetupInspector on a raw baked Setup
    let mut raw_setup = create_dipole(device.clone(), &cfg).unwrap();
    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut raw_setup);
    engine.step_fdtd(&queue, &mut raw_setup);

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );

    {
        let inspector = SetupInspector::new("Raw Baked Setup", &raw_setup);
        let mut ui_app = VisualiserUi::with_driver(device.clone(), queue.clone(), inspector);
        ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
        assert!(!ui_app.driver().status().can_step);

        ui_app.set_viewer_kind(ViewerKind::Volume3D);
        run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);

        ui_app.set_viewer_kind(ViewerKind::Slice2D);
        run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    }

    // Default ScenarioDriver via VisualiserUi::new with live egui_plot bottom panel
    let mut ui_app = VisualiserUi::new(device.clone(), queue.clone(), ScenarioId::LumpedRcStep)
        .expect("scenario visualiser ui");
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
    assert!(ui_app.driver().has_side_panel());
    assert!(ui_app.driver().has_bottom_panel());

    ui_app.driver_mut().step(40);
    ui_app.driver_mut().refresh_report().await;
    assert_eq!(ui_app.driver().status().current_step, 40);
    assert!(!ui_app.driver().report().plots.is_empty());
    assert!(!ui_app.driver().report().info.is_empty());

    // Render full UI including side metrics/info/params panel and bottom egui_plot chart
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    ui_app.set_viewer_kind(ViewerKind::Slice2D);
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);

    let driver = ui_app.into_driver();
    assert_eq!(driver.status().current_step, 40);
}

#[pollster::test]
async fn scripted_driver_swaps_grids_and_renders_reports_and_suite_overview() {
    let (device, queue) = get_test_harness().await;
    let setup_a = create_dipole(device.clone(), &compact_dipole_cfg()).unwrap();
    let mut sim_a = Simulation::new_baked(device.clone(), queue.clone(), setup_a);
    sim_a.run_steps(4, 4, None);

    let mut cfg_b = compact_dipole_cfg();
    cfg_b.size = Vector3::new(20, 20, 14);
    let setup_b = create_dipole(device.clone(), &cfg_b).unwrap();
    let mut sim_b = Simulation::new_baked(device.clone(), queue.clone(), setup_b);
    sim_b.run_steps(6, 6, None);

    let comps_a: GridComponents = (&sim_a.setup().grid).into();
    let comps_b: GridComponents = (&sim_b.setup().grid).into();

    let mut driver = ScriptedDriver::new("Test A", comps_a.clone(), true, 9, sim_a.current_step());
    driver.set_report(ScenarioReport {
        summary: "Test A passed".to_owned(),
        info: vec![InfoRow::new("Grid", "24x24x18")],
        metrics: vec![MetricCheck::evaluated("Z0", "50.1 Ω", "50.0 Ω", "0.2%", true)],
        plots: vec![PlotData {
            title: "V(t)".to_owned(),
            x_label: "Step".to_owned(),
            y_label: "V".to_owned(),
            series: vec![PlotSeries::solid("V1", vec![[0.0, 0.0], [1.0, 0.5], [2.0, 0.2]])],
        }],
    });
    driver.set_suite_items(vec![
        ScriptedSuiteItem {
            name: "Test A".to_owned(),
            status: ScriptedItemStatus::Passed,
            summary: "ok".to_owned(),
            report: Some(driver.report().clone()),
            components: Some(comps_a),
            pml_enabled: true,
            suggested_z: 9,
            step: 4,
        },
        ScriptedSuiteItem {
            name: "Test B".to_owned(),
            status: ScriptedItemStatus::Running,
            summary: "running".to_owned(),
            report: None,
            components: Some(comps_b.clone()),
            pml_enabled: true,
            suggested_z: 7,
            step: 6,
        },
    ]);

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let mut ui_app = VisualiserUi::with_driver(device.clone(), queue.clone(), driver);
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);

    // Render Suite Overview + egui_plot bottom panel on grid A
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);

    // Zero-copy swap to grid B of different dimensions inside the same VisualiserUi
    ui_app.driver_mut().set_simulation_view(
        comps_b,
        Some("Test B".to_owned()),
        true,
        Some(7),
        sim_b.current_step(),
    );
    assert!(ui_app.driver_mut().take_grid_rebind());
    ui_app.rebind_viewers();
    assert_eq!(ui_app.driver().status().grid_size, Vector3::new(20, 20, 14));
    assert_eq!(ui_app.driver().status().current_step, 6);

    ui_app.set_viewer_kind(ViewerKind::Slice2D);
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
}
