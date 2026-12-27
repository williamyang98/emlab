use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    field_component::FieldComponent,
    grid::FieldData,
    probes::ProbeSpec,
    simulation::Simulation,
};
use ec_fdtd_scenarios::setups::{DipoleConfig, create_dipole};
use gpu_common::{GpuContext, primitives::Axis3D, tests::get_test_context};
use visualiser_ui::{
    app::VisualiserUi,
    camera::CameraView,
    driver::{
        CustomSimulationDriver, FieldDataInspector, SimSource, SimulationRef, SourceStatus, StepAction,
        WorkbenchPage,
    },
    profiler_panel::SharedProfiler,
    ui::{Dock, TabId, TabSpec, ViewId, ViewSpec, icons},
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
async fn gpu_custom_driver_borrows_simulation_runs_callback_and_surfaces_errors() {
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
async fn gpu_custom_driver_constant_sources_and_read_only_modes() {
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
async fn gpu_field_data_inspector_renders_both_viewer_modes() {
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
async fn gpu_profiler_tab_replaces_the_workbench_while_the_run_continues() {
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
    for expected in ["Workbench", "Profiler", "Panels", "Start", "Iso", "Not started"] {
        assert!(
            labels.iter().any(|l| l.contains(expected)),
            "no {expected} in {labels:?}"
        );
    }

    // Over the profiler the run keeps stepping, under the same controls.
    ui_app.driver_mut().set_running(true);
    profiler.show(true);
    let before = ui_app.driver().status().current_step;
    let mut labels = Vec::new();
    for _ in 0..3 {
        labels = frame_labels(&egui_ctx, &mut ui_app);
    }
    for expected in ["Pause", "Step", "Reset"] {
        assert!(labels.iter().any(|l| l.contains(expected)), "no {expected} in {labels:?}");
    }
    assert!(
        labels.iter().any(|l| l.contains("Flamegraph")),
        "{labels:?}"
    );
    assert_eq!(ui_app.driver().status().current_step, before + 6);

    profiler.show(false);
    let labels = frame_labels(&egui_ctx, &mut ui_app);
    assert!(labels.iter().any(|l| l == "Panels"), "{labels:?}");
}

/// A page with a view that is all main area, beside the workbench.
struct PlotsOnly(FieldDataInspector);

const PLOTS_VIEW: ViewId = ViewId("test:plots");

impl SimSource for PlotsOnly {
    fn field_data(&self) -> FieldData {
        self.0.field_data()
    }

    fn status(&self) -> SourceStatus {
        self.0.status()
    }
}

impl WorkbenchPage for PlotsOnly {
    fn views(&self) -> Vec<ViewSpec> {
        vec![ViewSpec::new(PLOTS_VIEW, icons::ICON_LAYERS, "Results")]
    }

    fn initial_view(&self) -> ViewId {
        PLOTS_VIEW
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![TabSpec::new(TabId("test:plot"), "Plot", Dock::Center).in_view(PLOTS_VIEW)]
    }
}

/// The Panels menu would be empty in a view without side panels.
#[pollster::test]
async fn gpu_the_panels_menu_is_disabled_without_side_panels() {
    use egui::accesskit::Role;
    use egui_kittest::{
        Harness,
        kittest::{By, NodeT as _, Queryable as _},
    };

    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let mut sim = build_dipole_sim(ctx, &compact_dipole_cfg());
    sim.step();
    sim.flush();
    let page = PlotsOnly(FieldDataInspector::new("One step", sim.field_data()));
    let mut h = Harness::builder()
        .with_size([1280.0, 800.0])
        .with_accessibility_check(false)
        .with_context_setup(visualiser_ui::ui::theme::install)
        .build_ui_state(
            |ui, app: &mut VisualiserUi<PlotsOnly>| app.render_ui(ui),
            VisualiserUi::with_driver(device, page),
        );
    let is_disabled = |h: &Harness<'_, VisualiserUi<PlotsOnly>>| {
        h.get(By::new().role(Role::Button).label("Panels")).accesskit_node().is_disabled()
    };
    h.run_steps(3);
    assert!(is_disabled(&h));
    h.get(By::new().role(Role::Tab).label_contains("Workbench")).click();
    h.run_steps(3);
    assert!(!is_disabled(&h));
}
