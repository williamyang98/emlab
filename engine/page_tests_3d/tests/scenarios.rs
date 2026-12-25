use ec_fdtd_scenarios::{ScenarioId, StopRule};
use gpu_common::tests::{get_test_context, get_test_harness};
use page_tests_3d::scenario_ui::{
    FAMILY_TAB, FOCUSED_TAB, MESH_TAB, PLOTS_TAB, SCENARIOS_VIEW, SUITE_TAB, ScenarioDriver,
    ScenarioRunState,
};
use visualiser_ui::{
    app::VisualiserUi,
    driver::SimSource,
    ui::{Dock, ViewId},
};

#[pollster::test]
async fn gpu_scenario_driver_switches_across_scenario_families_and_evaluates_reports() {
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
        // The probe that tells when to stop has three parts, and isn't drawn
        let decays = matches!(driver.built().stop_rule, StopRule::EnergyDecay { .. });
        assert_eq!(overlay.probes.len() + if decays { 3 } else { 0 }, driver.built().sim.num_probes());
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
async fn gpu_scenario_driver_nonblocking_poll_updates_report_headlessly() {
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

/// However many steps a frame has, a run ends at the step its headless test does, with the same results.
#[pollster::test]
async fn gpu_a_run_is_the_same_as_its_headless_test() {
    let (device, queue) = get_test_harness().await;
    let mut driver = ScenarioDriver::new(device, queue, ScenarioId::LumpedRcStep).unwrap();
    for id in [ScenarioId::MicrostripAir, ScenarioId::SteppedImpedanceSParams, ScenarioId::LumpedLoad50Ohm] {
        let mut headless = id.default_config().build(get_test_context().await).unwrap();
        let (outcome, expected) = headless.run_to_stop().await;
        for steps_per_frame in [7, 64, 1000] {
            driver.focus_and_run_scenario(id).unwrap();
            let started = std::time::Instant::now();
            while driver.record_for(id).state != ScenarioRunState::Passed {
                assert!(started.elapsed().as_secs() < 20, "{id:?}: {:?}", driver.record_for(id).state);
                // As the app does: a step of a run that isn't going is one more by hand
                if driver.status().is_running {
                    driver.step(steps_per_frame);
                }
                driver.poll();
            }
            assert_eq!(driver.status().current_step, outcome.steps_run, "{id:?}");
            assert!(!driver.status().is_running);
            assert_eq!(driver.report().metrics, expected.metrics, "{id:?}");
        }
    }
}

/// A suite lets go of one simulation before it builds the next. Stopped in between, the selected one is back.
#[pollster::test]
async fn gpu_a_suite_stopped_between_two_scenarios_loads_the_selected_one_again() {
    let (device, queue) = get_test_harness().await;
    let id = ScenarioId::MicrostripAir;
    let mut driver = ScenarioDriver::new(device, queue, id).unwrap();
    let size = driver.status().grid_size;
    driver.start_run_all();
    assert!(driver.status().grid_size.x < size.x);
    driver.stop_suite();
    assert_eq!((driver.selected_id(), driver.status().grid_size), (id, size));
    assert_eq!(driver.record_for(id).state, ScenarioRunState::NotRun);
}

/// "Run all" queues every scenario and works through them. The first few are enough here.
#[pollster::test]
async fn gpu_run_all_works_through_the_queue_and_keeps_its_results_when_stopped() {
    let (device, queue) = get_test_harness().await;
    let mut driver =
        ScenarioDriver::new(device, queue, ScenarioId::Microstrip50OhmFr4).unwrap();
    driver.start_run_all();
    let total = ScenarioId::ALL.len();
    assert_eq!(driver.suite_progress(), Some((1, total, ScenarioId::ALL[0])));

    let started = std::time::Instant::now();
    while driver.suite_summary().completed() < 3 {
        assert!(started.elapsed().as_secs() < 120, "the queue is stuck");
        driver.step(256);
        driver.poll();
    }
    driver.stop_suite();
    assert!(!driver.is_suite_running() && !driver.status().is_running);
    let summary = driver.suite_summary();
    assert_eq!((summary.passed, summary.failed), (3, 0));
    assert_eq!(summary.not_run, total - 3, "{summary:?}");

    // Going back to one that ran shows its report again.
    let done = ScenarioId::ALL[1];
    driver.focus_scenario(done).unwrap();
    assert_eq!(driver.selected_id(), done);
    assert!(driver.report().all_passed() && !driver.report().metrics.is_empty());
}

/// Every scenario through the page's own stepping and readback, with the UI drawn each frame.
#[pollster::test]
#[ignore = "slow: 4 minutes"]
async fn gpu_scenario_driver_run_all_executes_and_summarizes_every_scenario() {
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

/// Declared scenarios hand the 3D scene their geometry (the grid they run on, compiled once per
/// config); scenarios built cell by cell have none.
#[pollster::test]
async fn gpu_scenario_driver_serves_cached_scene_geometry() {
    let (device, queue) = get_test_harness().await;
    let mut driver =
        ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::Microstrip50OhmFr4)
            .expect("microstrip scenario");
    let geometry = driver.scene_geometry().expect("a declared scenario");
    assert_eq!(geometry.discrete.size, driver.status().grid_size);
    let again = driver.scene_geometry().unwrap();
    assert!(std::sync::Arc::ptr_eq(&geometry, &again), "compiled once");

    let mut config = driver.active_config().clone();
    config
        .downcast_mut::<ec_fdtd_scenarios::cases::microstrip_z0::MicrostripZ0>()
        .expect("a microstrip spec")
        .trace_width_m *= 1.5;
    driver.load_config(config).unwrap();
    let edited = driver.scene_geometry().unwrap();
    assert!(!std::sync::Arc::ptr_eq(&geometry, &edited), "a new config recompiles");

    let mut cells = ScenarioDriver::new(device, queue, ScenarioId::LumpedRcStep).unwrap();
    assert!(cells.scene_geometry().is_none());
}

#[pollster::test]
async fn gpu_mesh_comparison_runs_every_mesh_and_renders_the_table_and_charts() {
    use ec_fdtd_scenarios::{
        cases::terminated_line::mesh_convergence_checks, report::MetricStatus,
    };
    use page_tests_3d::mesh_comparison;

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
    ui_app.set_view(ViewId::WORKBENCH);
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

/// The lumped-load family declares its own tab: it sits in the middle of the Scenarios view, draws
/// before and after a run, and the workspace keeps only the 3D scene's tabs.
#[pollster::test]
async fn gpu_a_family_tab_sits_in_the_scenarios_view() {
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
            .filter(|t| t.view == ViewId::WORKBENCH)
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
    ui_app.set_view(ViewId::WORKBENCH);
    frame(&mut ui_app);
    assert_eq!(ui_app.active_tab(Dock::Center), None);
    ui_app
        .driver_mut()
        .select_scenario(ScenarioId::LumpedRcStep)
        .expect("lumped RC");
    assert!(ui_app.tabs().iter().all(|t| t.id != FAMILY_TAB));
}
