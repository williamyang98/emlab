use cgmath::Vector3;
use ec_fdtd_3d::cpml::PmlConfig;
use ec_fdtd_scenarios::{
    ScenarioId,
    setups::{DipoleConfig, MicrostripBoard, SingleEndedPairConfig, create_dipole},
};
use gpu_common::tests::{get_test_context, get_test_harness};
use page_tests::scenario_ui::{
    FAMILY_TAB, FOCUSED_TAB, MESH_TAB, PLOTS_TAB, SCENARIOS_VIEW, SUITE_TAB, ScenarioDriver,
    ScenarioRunState,
};
use visualiser_ui::{
    app::VisualiserUi,
    driver::SimSource,
    ec_fdtd_3d_viewer::GridViewer,
    ui::{Dock, ViewId},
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
    assert!(
        driver
            .built()
            .sim
            .probes()
            .iter()
            .all(|p| p.history().is_empty())
    );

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
        ScenarioId::PatchAntenna10Ghz,
        ScenarioId::SlotAntenna10Ghz,
    ] {
        driver
            .select_scenario(id)
            .unwrap_or_else(|e| panic!("failed to load {id:?}: {e}"));
        assert_eq!(driver.selected_id(), id);
        assert!(driver.poll().grid_replaced);
        let overlay = driver
            .scene_overlay()
            .expect("ScenarioDriver should expose SceneOverlay for 3D/2D viewers");
        assert_eq!(overlay.probes.len(), driver.built().sim.num_probes());
        assert_eq!(
            overlay.pec_sheets.len(),
            driver.built().sim.pec_sheets().len()
        );
        assert_eq!(
            overlay.lumped_elements.len(),
            driver.built().sim.lumped_elements().len()
        );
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
    let driver = ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::LumpedLcResonator)
        .expect("LC scenario driver");
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);

    // Step and pump the driver's non-blocking poll across frames until the GPU readback completes.
    ui_app.driver_mut().step(32);
    let mut got_samples = false;
    for _ in 0..64 {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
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
        "non-blocking ProbeTicket readback should populate egui_plot series"
    );
}

#[pollster::test]
async fn scenario_driver_run_all_executes_and_summarizes_every_scenario() {
    let (device, queue) = get_test_harness().await;
    let driver =
        ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::Microstrip50OhmFr4)
            .expect("scenario workbench driver");
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    ui_app.set_steps_per_frame(256);

    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);

    // The workbench opens on the Scenarios view: the suite in the left dock, the focused test in
    // the right and the live plots in the middle.
    let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
    out.textures_delta.clear();
    assert_eq!(ui_app.view(), SCENARIOS_VIEW);
    assert_eq!(ui_app.active_tab(Dock::Left), Some(SUITE_TAB));
    assert_eq!(ui_app.active_tab(Dock::Right), Some(FOCUSED_TAB));
    assert_eq!(ui_app.active_tab(Dock::Center), Some(PLOTS_TAB));
    assert_eq!(ui_app.active_tab(Dock::Bottom), None);
    assert_eq!(ui_app.driver().suite_summary().total, ScenarioId::ALL.len());
    assert_eq!(ui_app.driver().suite_summary().completed(), 0);

    // Trigger one-click Run All Tests and pump frames until the entire suite finishes.
    ui_app.driver_mut().start_run_all();
    assert!(ui_app.driver().is_suite_running());

    for _ in 0..4000 {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
        out.textures_delta.clear();

        if !ui_app.driver().is_suite_running() {
            break;
        }
    }

    assert!(
        !ui_app.driver().is_suite_running(),
        "Run All suite should complete within frame budget"
    );

    let summary = ui_app.driver().suite_summary();
    let mut failures = Vec::new();
    for rec in ui_app.driver().records() {
        assert!(
            rec.report.is_some(),
            "{:?} must store a cached Report after Run All",
            rec.id
        );
        if rec.state != ScenarioRunState::Passed {
            let detail = rec
                .report
                .as_ref()
                .map(|r| {
                    let failed_m: Vec<String> = r
                        .failed_metrics()
                        .iter()
                        .map(|m| {
                            format!("{}={} (exp {}, {})", m.name, m.measured, m.expected, m.error)
                        })
                        .collect();
                    format!("{} | failed: [{}]", r.summary, failed_m.join("; "))
                })
                .unwrap_or_else(|| format!("{:?}", rec.state));
            failures.push(format!("{:?}: {detail}", rec.id));
        }
    }
    assert!(
        failures.is_empty(),
        "Expected all {} scenarios to pass in Run All (got {} pass, {} fail):\n{}",
        summary.total,
        summary.passed,
        summary.failed,
        failures.join("\n")
    );
    assert_eq!(summary.passed, ScenarioId::ALL.len());
    assert_eq!(summary.failed, 0);

    // Focusing any completed test immediately restores its cached report & plots in FocusedTest view.
    ui_app
        .driver_mut()
        .focus_scenario(ScenarioId::SteppedImpedanceSParams)
        .expect("focus stepped S-param test");
    let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
    out.textures_delta.clear();
    assert!(ui_app.dock_open(Dock::Right));
    assert_eq!(ui_app.active_tab(Dock::Right), Some(FOCUSED_TAB));
    assert_eq!(
        ui_app.driver().selected_id(),
        ScenarioId::SteppedImpedanceSParams
    );
    assert!(ui_app.driver().report().all_passed());
    assert!(!ui_app.driver().report().plots.is_empty());

    // Render one final frame in FocusedTest mode to verify zero UI panics.
    let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
    out.textures_delta.clear();
}

#[pollster::test]
async fn grid_viewer_scales_camera_to_physical_extent_and_clamps_z_slice() {
    let ctx = get_test_context().await;
    let mut viewer = GridViewer::new(ctx.device.clone());

    let (dipole_setup, _) = create_dipole(&DipoleConfig {
        size: Vector3::new(32, 32, 24),
        cell_spacing: Vector3::new(1.0, 1.0, 1.0),
        pml: PmlConfig::uniform(4),
        source_length: 6,
        ..DipoleConfig::default()
    })
    .unwrap();
    let dipole_sim = dipole_setup
        .bake_simulation(ctx.stream(Some("dipole_viewer")))
        .unwrap();

    viewer.set_field_data(dipole_sim.field_data());
    viewer.set_z_slice(20);
    assert_eq!(viewer.z_slice(), 20);
    let dipole_zoom = viewer.camera_zoom();
    assert!((dipole_zoom - (2.0 / 32.0)).abs() < 1e-5);

    // Switching to a shorter, millimeter-scale microstrip grid clamps z_slice and rescales zoom
    // to the board's physical length. A 6.4 mm board meshed at 0.2 mm at the trace and graded
    // coarser along it, with 4 PML cells: fewer than the 40 uniform cells along x.
    let (_, pcb_setup, _) = SingleEndedPairConfig {
        board: MicrostripBoard {
            length_m: 6.4e-3,
            width_m: 3.2e-3,
            air_below_m: 0.2e-3,
            air_above_m: 0.4e-3,
            substrate_height_m: 0.6e-3,
            launch_x_m: 0.4e-3,
            pml_cells: [4; 3],
            ..MicrostripBoard::default()
        },
        trace_width_m: 0.4e-3,
        ..SingleEndedPairConfig::default()
    }
    .compile()
    .unwrap();
    let pcb_sim = pcb_setup
        .bake_simulation(ctx.stream(Some("pcb_viewer")))
        .unwrap();

    let pcb_size = pcb_sim.size();
    assert!(pcb_size.z < 20 && pcb_size.x < 40, "{pcb_size:?}");
    let pcb_data = pcb_sim.field_data();
    let length = pcb_data.x_lines_cpu[pcb_size.x] - pcb_data.x_lines_cpu[0];
    assert!(length > 8.0e-3 - 1e-6, "the board plus its PML: {length}");
    viewer.set_field_data(pcb_data);
    assert_eq!(viewer.z_slice(), pcb_size.z - 1);
    let expected_pcb_zoom = 2.0 / length;
    assert!(
        (viewer.camera_zoom() - expected_pcb_zoom).abs() < 1e-3 * expected_pcb_zoom,
        "expected zoom {expected_pcb_zoom}, got {}",
        viewer.camera_zoom()
    );
}

/// Declared scenarios hand the 3D scene their geometry (the grid they run on, compiled once per
/// config); scenarios built cell by cell have none.
#[pollster::test]
async fn scenario_driver_serves_cached_scene_geometry() {
    let (device, queue) = get_test_harness().await;
    let mut driver =
        ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::Microstrip50OhmFr4)
            .expect("microstrip scenario");
    let geometry = driver.scene_geometry().expect("a declared scenario");
    assert_eq!(geometry.discrete.size, driver.status().grid_size);
    let again = driver.scene_geometry().unwrap();
    assert!(std::sync::Arc::ptr_eq(&geometry, &again), "compiled once");

    let mut config = driver.active_config().clone();
    config = match config {
        ec_fdtd_scenarios::ScenarioConfig::MicrostripZ0(mut spec) => {
            spec.trace_width_m *= 1.5;
            ec_fdtd_scenarios::ScenarioConfig::MicrostripZ0(spec)
        }
        other => panic!("unexpected config {other:?}"),
    };
    driver.load_config(config).unwrap();
    let edited = driver.scene_geometry().unwrap();
    assert!(!std::sync::Arc::ptr_eq(&geometry, &edited), "a new config recompiles");

    let mut cells = ScenarioDriver::new(device, queue, ScenarioId::LumpedRcStep).unwrap();
    assert!(cells.scene_geometry().is_none());
}

#[pollster::test]
async fn mesh_comparison_runs_every_mesh_and_renders_the_table_and_charts() {
    use ec_fdtd_scenarios::{
        cases::terminated_line::mesh_convergence_checks, report::MetricStatus,
    };
    use page_tests::mesh_comparison;

    let (device, queue) = get_test_harness().await;
    let driver = ScenarioDriver::new(
        device.clone(),
        queue.clone(),
        ScenarioId::MeshConvergenceGraded,
    )
    .expect("mesh convergence driver");
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    ui_app.set_steps_per_frame(512);
    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);

    // From the workspace, starting the comparison brings up the Scenarios view on its tab.
    ui_app.set_view(ViewId::WORKSPACE);
    ui_app.driver_mut().start_mesh_comparison();
    assert!(ui_app.driver().is_suite_running());
    let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
    out.textures_delta.clear();
    assert_eq!(ui_app.view(), SCENARIOS_VIEW);
    assert_eq!(ui_app.active_tab(Dock::Center), Some(MESH_TAB));

    // Every frame draws the comparison tab (table, checks and chart) while the meshes run.
    for _ in 0..2000 {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
        out.textures_delta.clear();
        if !ui_app.driver().is_suite_running() {
            break;
        }
    }
    assert!(!ui_app.driver().is_suite_running(), "meshes should finish");
    assert_eq!(ui_app.active_tab(Dock::Center), Some(MESH_TAB));

    for id in mesh_comparison::mesh_scenarios() {
        let rec = ui_app.driver().record_for(id);
        assert_eq!(rec.state, ScenarioRunState::Passed, "{}", id.label());
    }
    let points = ui_app.driver().mesh_convergence_points();
    assert_eq!(points.len(), 5);
    assert!(points.iter().all(|p| p.measured_ohms.is_some()));
    let checks = mesh_convergence_checks(&points);
    assert!(
        checks.iter().all(|c| c.status == MetricStatus::Pass),
        "{checks:#?}"
    );

    // The spectrum chart draws too.
    ui_app
        .driver_mut()
        .set_mesh_chart(mesh_comparison::MeshChart::Spectrum);
    let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
    out.textures_delta.clear();
}

#[pollster::test]
async fn a_focused_run_is_one_profiler_session() {
    use gpu_common::profiler::{self, SessionEdge};

    let (device, queue) = get_test_harness().await;
    let mut driver = ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::LumpedRcStep)
        .expect("lumped RC scenario");
    // Session events are recorded only while profiling is on. Other tests may run meanwhile,
    // so only this run's session (by name) is looked at.
    profiler::set_enabled(true);
    driver
        .focus_and_run_scenario(ScenarioId::LumpedRcStep)
        .expect("start the run");
    let name = driver.status().title;
    let mut edges = Vec::new();
    for _ in 0..4000 {
        driver.step(256);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        driver.poll();
        edges.extend(
            profiler::collect()
                .sessions
                .into_iter()
                .filter(|e| *e.name == *name)
                .map(|e| e.edge),
        );
        if edges.contains(&SessionEdge::End) {
            break;
        }
    }
    profiler::set_enabled(false);
    assert_eq!(edges, [SessionEdge::Begin, SessionEdge::End]);
    assert!(!driver.status().is_running);
    assert!(driver.status().current_step >= driver.built().target_steps());
}

/// The lumped-load family declares its own tab: it sits in the middle of the Scenarios view, draws
/// before and after a run, and the workspace keeps only the 3D scene's tabs.
#[pollster::test]
async fn a_family_tab_sits_in_the_scenarios_view() {
    let (device, queue) = get_test_harness().await;
    let driver = ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::LumpedLoad150Ohm)
        .expect("lumped load driver");
    let mut ui_app = VisualiserUi::with_driver(device.clone(), driver);
    let egui_ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    ui_app.on_egui_init(&mut renderer, wgpu::TextureFormat::Bgra8Unorm);
    let frame = |ui_app: &mut VisualiserUi<ScenarioDriver>| {
        let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| ui_app.render_ui(ui));
        out.textures_delta.clear();
    };

    let family = ui_app
        .tabs()
        .into_iter()
        .find(|t| t.id == FAMILY_TAB)
        .expect("the lumped-load family offers its tab");
    assert_eq!((family.view, family.dock), (SCENARIOS_VIEW, Dock::Center));
    assert_eq!(family.title, "Load reflection");
    assert!(
        ui_app
            .tabs()
            .iter()
            .filter(|t| t.view == ViewId::WORKSPACE)
            .all(|t| ![SUITE_TAB, FOCUSED_TAB, PLOTS_TAB, FAMILY_TAB].contains(&t.id))
    );

    ui_app.focus_tab(FAMILY_TAB);
    frame(&mut ui_app);
    assert_eq!(ui_app.active_tab(Dock::Center), Some(FAMILY_TAB));

    // After a run the tab draws the measured reflection too.
    let target = ui_app.driver().built().scenario.recommended_steps();
    ui_app.driver_mut().step(target);
    let report = ui_app.driver_mut().refresh_report().await;
    report.assert_all_passed("LumpedLoad150Ohm");
    frame(&mut ui_app);

    // The workspace still has its 3D scene's tabs, and selecting another family drops the tab.
    ui_app.set_view(ViewId::WORKSPACE);
    frame(&mut ui_app);
    assert_eq!(ui_app.active_tab(Dock::Center), None);
    ui_app
        .driver_mut()
        .select_scenario(ScenarioId::LumpedRcStep)
        .expect("lumped RC");
    assert!(ui_app.tabs().iter().all(|t| t.id != FAMILY_TAB));
}
