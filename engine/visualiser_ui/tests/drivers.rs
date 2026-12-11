use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    field_component::FieldComponent,
    lumped::{LumpedElement, PecSheet},
    probes::ProbeSpec,
    simulation::Simulation,
};
use ec_fdtd_scenarios::setups::{DipoleConfig, create_dipole};
use gpu_common::{GpuContext, primitives::Axis3D, tests::get_test_context};
use visualiser_ui::{
    app::VisualiserUi,
    camera::CameraView,
    driver::{
        CustomSimulationDriver, FieldDataInspector, SimSource, SimulationRef, StepAction,
        WorkbenchPage,
    },
    overlays::{OverlayHighlight, OverlayVisibility},
    profiler_panel::SharedProfiler,
    report::{InfoRow, MetricCheck, MetricStatus, PlotData, PlotSeries, Report},
    running_driver::RunningSimDriver,
    ui::{Dock, TabId},
};

fn compact_dipole_cfg() -> DipoleConfig {
    DipoleConfig {
        size: Vector3::new(24, 24, 18),
        pml: PmlConfig::uniform(4),
        source_length: 4,
        ..DipoleConfig::default()
    }
}

fn build_dipole_sim(ctx: GpuContext, cfg: &DipoleConfig) -> Simulation {
    let (setup, sources) = create_dipole(cfg).unwrap();
    let mut sim = setup
        .bake_simulation(ctx.stream(Some("driver_test")))
        .unwrap();
    for s in sources {
        sim.add_source(s).unwrap();
    }
    sim
}

fn run_headless_ui_frame<D: WorkbenchPage>(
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
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let queue = ctx.queue.clone();
    let mut sim = build_dipole_sim(ctx, &compact_dipole_cfg());
    let probe = sim
        .add_probe(ProbeSpec::domain_max_abs(
            "vz_max",
            FieldComponent::Voltage(Axis3D::Z),
        ))
        .unwrap();

    // Advance 4 steps headless before opening the visualiser.
    for _ in 0..4 {
        sim.step();
        drop(sim.sample_probe(&probe).unwrap());
    }
    sim.flush();
    assert_eq!(sim.current_step(), 4);

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );

    let probe_for_cb = probe.clone();
    let mut callback_calls = 0usize;
    {
        let driver = CustomSimulationDriver::with_callback(
            "Python Callback Debug",
            SimulationRef::Borrowed(&mut sim),
            move |s, steps| {
                callback_calls += 1;
                if callback_calls >= 2 {
                    return Err("simulated python callback error".to_owned());
                }
                for _ in 0..steps {
                    s.step();
                    s.sample_probe(&probe_for_cb).map_err(|e| e.to_string())?;
                }
                Ok(())
            },
        );
        let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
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
    let _ = sim.flush_probes(&[&probe]).unwrap();
    let samples = probe.read_history().await.unwrap();
    assert_eq!(samples.len(), 7);
    assert!(samples[6].value > 0.0 && samples[6].value.is_finite());
}

#[pollster::test]
async fn custom_driver_constant_sources_and_read_only_modes() {
    let ctx = get_test_context().await;
    let mut sim = build_dipole_sim(ctx, &compact_dipole_cfg());
    let probe = sim
        .add_probe(ProbeSpec::domain_max_abs(
            "vz_max",
            FieldComponent::Voltage(Axis3D::Z),
        ))
        .unwrap();

    // ConstantSources mode steps, records probes, and resets cleanly.
    {
        let mut driver = CustomSimulationDriver::from_borrowed(
            "Constant Sources",
            &mut sim,
            StepAction::ConstantSources {
                sample_stride: Some(1),
            },
        );
        driver.step(5);
        assert_eq!(driver.status().current_step, 5);
        driver.reset();
        assert_eq!(driver.status().current_step, 0);
        driver.step(3);
    }
    let _ = sim.flush_probes(&[&probe]).unwrap();
    let samples = probe.read_history().await.unwrap();
    assert_eq!(samples.len(), 3);
    assert!(samples[2].value > 0.0);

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
async fn field_data_inspector_renders_both_viewer_modes() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let queue = ctx.queue.clone();
    let mut sim = build_dipole_sim(ctx, &compact_dipole_cfg());
    sim.step();
    sim.flush();
    let field_data = sim.field_data();

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );

    let inspector = FieldDataInspector::new("Detached FieldData", field_data);
    let mut ui_app = VisualiserUi::with_driver(device.clone(), inspector);
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
    assert!(!ui_app.driver().status().can_step);
    assert_eq!(ui_app.driver().status().current_step, 1);

    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);

    // Straight down Y is the orbit camera's pole.
    ui_app.snap_camera(CameraView::Axis(Axis3D::Y));
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
}

#[pollster::test]
async fn running_sim_driver_displays_setup_probes_overlays_and_swaps_grids() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let queue = ctx.queue.clone();

    let (mut setup_a, sources_a) = create_dipole(&compact_dipole_cfg()).unwrap();
    setup_a
        .add_pec_sheet(PecSheet::xy(5, 4..20, 4..20))
        .unwrap();
    setup_a
        .add_lumped_element(LumpedElement::resistor(
            Axis3D::Z,
            Vector3::new(16, 12, 8),
            Vector3::new(1, 1, 2),
            50.0,
        ))
        .unwrap();
    let mut sim_a = setup_a
        .bake_simulation(ctx.stream(Some("sim_a")))
        .unwrap();
    for s in sources_a {
        sim_a.add_source(s).unwrap();
    }
    let p0 = sim_a
        .add_probe(ProbeSpec::point(
            "near_vz",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(14, 12, 9),
        ))
        .unwrap();
    let p1 = sim_a
        .add_probe(ProbeSpec::line_voltage(
            "port_v",
            Axis3D::Z,
            Vector3::new(10, 12, 6),
            4,
        ))
        .unwrap();
    for _ in 0..4 {
        sim_a.step();
        let _ = sim_a.sample_probes(&[&p0, &p1]).unwrap();
    }
    let _ = sim_a.flush_probes(&[&p0, &p1]).unwrap();
    let _ = p0.read_history().await.unwrap();
    let _ = p1.read_history().await.unwrap();

    let mut cfg_b = compact_dipole_cfg();
    cfg_b.size = Vector3::new(20, 20, 14);
    let mut sim_b = build_dipole_sim(ctx, &cfg_b);
    for _ in 0..6 {
        sim_b.step();
    }
    sim_b.flush();

    let mut driver = RunningSimDriver::from_simulation("Running Dipole", &sim_a, Some(9));
    assert_eq!(driver.overlay().probes.len(), 2);
    assert_eq!(driver.overlay().pec_sheets.len(), 1);
    assert_eq!(driver.overlay().lumped_elements.len(), 1);
    assert_eq!(driver.overlay().sources.len(), 1);
    assert_eq!(driver.overlay().metadata.recorded_probe_samples, 4);
    assert!(driver.report().is_none());

    // Optional user diagnostics & plot
    driver.set_report(Report {
        summary: "Custom diagnostic".to_owned(),
        info: vec![InfoRow {
            label: "Mode".to_owned(),
            value: "Live".to_owned(),
        }],
        metrics: vec![MetricCheck {
            name: "Peak Vz".to_owned(),
            measured: "0.42 V".to_owned(),
            expected: "> 0".to_owned(),
            error: "0%".to_owned(),
            status: MetricStatus::Pass,
        }],
        plots: vec![PlotData {
            title: "V(t)".to_owned(),
            x_label: "Step".to_owned(),
            y_label: "V".to_owned(),
            series: vec![PlotSeries {
                name: "near_vz".to_owned(),
                points: vec![[0.0, 0.0], [1.0, 0.5], [2.0, 0.2]],
                dashed: false,
            }],
        }],
    });
    assert!(driver.report().is_some());

    let vis = OverlayVisibility {
        highlighted: Some(OverlayHighlight::Probe(1)),
        ..Default::default()
    };

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
    ui_app.set_overlay_visibility(vis);

    // The shell offers Setup for the overlay, and Metrics and Plots for the report.
    let docked = |ui_app: &VisualiserUi<RunningSimDriver>, dock| -> Vec<TabId> {
        ui_app.tabs().iter().filter(|t| t.dock == dock).map(|t| t.id).collect()
    };
    assert_eq!(docked(&ui_app, Dock::Right), [TabId::SETUP, TabId::METRICS]);
    assert_eq!(docked(&ui_app, Dock::Bottom), [TabId::PLOTS]);

    // Render 3D volume + 2D slice across every overlay highlight kind (Probe, Source, PecSheet, Lumped)
    for hl in [
        OverlayHighlight::Probe(1),
        OverlayHighlight::Source(0),
        OverlayHighlight::PecSheet(0),
        OverlayHighlight::Lumped(0),
    ] {
        let mut v = ui_app.overlay_visibility();
        v.highlighted = Some(hl);
        ui_app.set_overlay_visibility(v);
        ui_app.snap_camera(CameraView::Iso);
        run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
        ui_app.snap_camera(CameraView::Axis(Axis3D::Z));
        run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    }

    // Zero-copy swap to sim_b of different dimensions inside the same VisualiserUi
    ui_app
        .driver_mut()
        .set_simulation(&sim_b, Some("Sim B".to_owned()), Some(7));
    assert!(ui_app.driver_mut().poll().grid_replaced);
    ui_app.rebind_viewers();
    assert_eq!(ui_app.driver().status().grid_size, Vector3::new(20, 20, 14));
    assert_eq!(ui_app.driver().status().current_step, 6);
    assert_eq!(ui_app.driver().overlay().probes.len(), 0);

    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
}

/// A small FR-4 board with a PEC trace, meshed at `resolution` and baked on `ctx`.
fn meshed_board(
    ctx: &GpuContext,
    resolution: f64,
) -> (
    Simulation,
    std::sync::Arc<visualiser_ui::geometry_inspector::SceneGeometry>,
) {
    use ec_fdtd_3d::{ContinuousScene, Material, Mesher, Shape};
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [8e-3, 6e-3, 0.8e-3]));
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.8e-3, (1e-3, 7e-3), (2.5e-3, 3.5e-3)),
    );
    let (discrete, report) = Mesher::new(20e9)
        .resolution(resolution)
        .pml(4)
        .padding(1e-3)
        .mesh(&scene)
        .unwrap();
    let sim = discrete
        .bake_simulation(ctx.stream(Some("geometry_driver_test")))
        .unwrap();
    let geometry = visualiser_ui::geometry_inspector::SceneGeometry {
        scene,
        discrete,
        report,
    };
    (sim, std::sync::Arc::new(geometry))
}

#[pollster::test]
async fn running_sim_driver_shows_attached_scene_geometry_and_drops_it_on_swap() {
    let ctx = get_test_context().await;
    let (device, queue) = (ctx.device.clone(), ctx.queue.clone());
    let (sim, geometry) = meshed_board(&ctx, 0.4e-3);
    let (other_sim, other_geometry) = meshed_board(&ctx, 0.25e-3);

    let mut driver = RunningSimDriver::from_simulation("board", &sim, None);
    // Another mesh of the same board is not this simulation's grid.
    let err = driver
        .set_scene_geometry(Some(other_geometry.clone()))
        .unwrap_err();
    assert!(err.contains("cells"), "{err}");
    assert!(driver.scene_geometry_attached().is_none());
    driver.set_scene_geometry(Some(geometry.clone())).unwrap();

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    ui_app.set_inspector_gpu(ctx.clone());
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    assert!(
        ui_app
            .geometry_inspector()
            .geometry()
            .is_some_and(|g| std::sync::Arc::ptr_eq(g, &geometry))
    );

    // The left dock opens on the inspector, with the layer stack beside it rather than in the
    // viewport.
    assert!(ui_app.show_inspector());
    let left: Vec<TabId> = ui_app
        .tabs()
        .iter()
        .filter(|t| t.dock == Dock::Left)
        .map(|t| t.id)
        .collect();
    assert_eq!(left, [TabId::GEOMETRY, TabId::LAYERS]);

    // The camera starts isometric; snapping to an axis is remembered, orbiting freely forgets it.
    assert_eq!(ui_app.camera_view(), Some(CameraView::Iso));
    ui_app.snap_camera(CameraView::Axis(Axis3D::X));
    assert_eq!(ui_app.camera_view(), Some(CameraView::Axis(Axis3D::X)));
    assert_eq!(ui_app.scene_viewport_mut().snap_axis(), Axis3D::X);
    let camera = ui_app.scene_viewport_mut().composer().camera;
    ui_app.scene_viewport_mut().set_camera(camera);
    assert_eq!(ui_app.camera_view(), None);

    // Geometry shown by default, the mesh on request; the inspector settings round-trip.
    assert!(ui_app.geometry_layers().0);
    assert!(!ui_app.geometry_layers().1);
    ui_app.set_geometry_layers(None, Some(true), None);
    assert!(ui_app.geometry_layers().1);
    let mut display = ui_app.inspector_display();
    display.rulers = false;
    display.dielectrics = false;
    ui_app.set_inspector_display(display);
    assert_eq!(ui_app.inspector_display(), display);
    ui_app.set_show_inspector(false);
    assert!(!ui_app.show_inspector());
    ui_app.set_show_inspector(true);
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);

    // Showing another simulation drops the old geometry until the new one is attached.
    ui_app
        .driver_mut()
        .set_simulation(&other_sim, Some("finer board".into()), None);
    assert!(ui_app.driver().scene_geometry_attached().is_none());
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    assert!(ui_app.geometry_inspector().geometry().is_none());
    ui_app
        .driver_mut()
        .set_scene_geometry(Some(other_geometry.clone()))
        .unwrap();
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    assert!(
        ui_app
            .geometry_inspector()
            .geometry()
            .is_some_and(|g| std::sync::Arc::ptr_eq(g, &other_geometry))
    );
}

/// Labels of every widget in the frame's accessibility tree.
fn frame_labels<D: WorkbenchPage>(
    ctx: &egui::Context,
    ui_app: &mut VisualiserUi<D>,
) -> Vec<String> {
    let mut output = ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
    output.textures_delta.clear();
    output
        .platform_output
        .accesskit_update
        .map(|update| {
            update
                .nodes
                .iter()
                .filter_map(|(_, node)| node.label().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

#[pollster::test]
async fn profiler_tab_replaces_the_workspace_while_the_run_continues() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let sim = build_dipole_sim(ctx, &compact_dipole_cfg());

    let egui_ctx = egui::Context::default();
    egui_ctx.enable_accesskit();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let driver = CustomSimulationDriver::new(
        "Profiled dipole",
        SimulationRef::Owned(Box::new(sim)),
        StepAction::ConstantSources {
            sample_stride: None,
        },
    );
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    ui_app.set_steps_per_frame(2);
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
    let profiler = SharedProfiler::default();
    ui_app.set_profiler(profiler.clone());

    let labels = frame_labels(&egui_ctx, &mut ui_app);
    for expected in ["Workspace", "Profiler", "Panels"] {
        assert!(
            labels.iter().any(|l| l.contains(expected)),
            "no {expected} in {labels:?}"
        );
    }

    // Behind the profiler the workspace's menus are gone but the run keeps stepping.
    ui_app.driver_mut().set_running(true);
    profiler.show(true);
    let before = ui_app.driver().status().current_step;
    let mut labels = Vec::new();
    for _ in 0..3 {
        labels = frame_labels(&egui_ctx, &mut ui_app);
    }
    assert!(!labels.iter().any(|l| l == "Panels"), "{labels:?}");
    assert!(
        labels.iter().any(|l| l.contains("Flamegraph")),
        "{labels:?}"
    );
    assert_eq!(ui_app.driver().status().current_step, before + 6);

    profiler.show(false);
    let labels = frame_labels(&egui_ctx, &mut ui_app);
    assert!(labels.iter().any(|l| l == "Panels"), "{labels:?}");
}
