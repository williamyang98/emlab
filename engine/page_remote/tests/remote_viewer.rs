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
use page_remote::{OVERVIEW_TAB, PLOTS_TAB, REMOTE_VIEW, RemoteViewer, TABLES_TAB};
use visualiser_ui::{
    app::VisualiserUi,
    camera::CameraView,
    driver::{SimSource, WorkbenchPage},
    overlays::{OverlayHighlight, OverlayVisibility},
    report::{
        DescriptionSection, InfoRow, MetricCheck, MetricStatus, PlotData, PlotSeries, Report,
        TableData,
    },
    ui::{Dock, TabId, ViewId},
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
        .bake_simulation(ctx.stream(Some("remote_viewer_test")))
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
        label: Some("headless_remote_viewer_test_encoder"),
    });
    ui_app.on_command_encoder(&mut encoder, renderer);
    queue.submit([encoder.finish()]);
    needs_repaint
}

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
        .bake_simulation(ctx.stream(Some("geometry_remote_test")))
        .unwrap();
    let geometry = visualiser_ui::geometry_inspector::SceneGeometry {
        scene,
        discrete,
        report,
    };
    (sim, std::sync::Arc::new(geometry))
}

#[pollster::test]
async fn gpu_remote_viewer_starts_on_remote_view_and_separates_workbench() {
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

    let mut driver = RemoteViewer::from_simulation("Running Dipole", &sim_a, Some(9));
    assert_eq!(driver.overlay().probes.len(), 2);
    assert_eq!(driver.overlay().pec_sheets.len(), 1);
    assert_eq!(driver.overlay().lumped_elements.len(), 1);
    assert_eq!(driver.overlay().sources.len(), 1);
    assert_eq!(driver.overlay().metadata.recorded_probe_samples, 4);
    assert!(driver.report().is_none());

    driver.set_report(Report {
        summary: "Custom diagnostic".to_owned(),
        descriptions: vec![DescriptionSection::new("Notes", "Dipole near-field test.")],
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
        tables: vec![TableData::new(
            "Probes",
            ["Name", "Peak"],
            [["near_vz", "0.42 V"], ["port_v", "0.18 V"]],
        )],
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

    // Starts on Remote View with Overview on Right and Plots + Tables in Center.
    assert_eq!(ui_app.view(), REMOTE_VIEW);
    assert_eq!(ui_app.active_tab(Dock::Right), Some(OVERVIEW_TAB));
    assert_eq!(ui_app.active_tab(Dock::Center), Some(PLOTS_TAB));
    assert_eq!(ui_app.active_tab(Dock::Bottom), None);
    let center_tabs: Vec<TabId> = ui_app
        .tabs()
        .iter()
        .filter(|t| t.view == REMOTE_VIEW && t.dock == Dock::Center)
        .map(|t| t.id)
        .collect();
    assert_eq!(center_tabs, [PLOTS_TAB, TABLES_TAB]);

    // Render Remote View frames (Plots and Tables).
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    ui_app.focus_tab(TABLES_TAB);
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);

    // Workbench tab stays focused on the 3D scene (Search on Right, Layers on Left, no bottom dock).
    ui_app.set_view(ViewId::WORKBENCH);
    assert_eq!(ui_app.active_tab(Dock::Right), Some(TabId::SEARCH));
    assert_eq!(ui_app.active_tab(Dock::Left), Some(TabId::LAYERS));
    assert_eq!(ui_app.active_tab(Dock::Bottom), None);

    // Render 3D scene across every overlay highlight kind.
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

    // Zero-copy swap to sim_b of different dimensions inside the same VisualiserUi.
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

#[pollster::test]
async fn gpu_remote_viewer_shows_attached_scene_geometry_and_drops_it_on_swap() {
    let ctx = get_test_context().await;
    let (device, queue) = (ctx.device.clone(), ctx.queue.clone());
    let (sim, geometry) = meshed_board(&ctx, 0.4e-3);
    let (other_sim, other_geometry) = meshed_board(&ctx, 0.25e-3);

    let mut driver = RemoteViewer::from_simulation("board", &sim, None);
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
    ui_app.set_view(ViewId::WORKBENCH);
    run_headless_ui_frame(&egui_ctx, &mut ui_app, &device, &queue, &mut renderer);
    assert!(
        ui_app
            .geometry_inspector()
            .geometry()
            .is_some_and(|g| std::sync::Arc::ptr_eq(g, &geometry))
    );

    assert!(!ui_app.show_inspector());
    let left: Vec<TabId> = ui_app
        .tabs()
        .iter()
        .filter(|t| t.view == ViewId::WORKBENCH && t.dock == Dock::Left)
        .map(|t| t.id)
        .collect();
    let right: Vec<TabId> = ui_app
        .tabs()
        .iter()
        .filter(|t| t.view == ViewId::WORKBENCH && t.dock == Dock::Right)
        .map(|t| t.id)
        .collect();
    assert_eq!(left, [TabId::LAYERS]);
    assert_eq!(right, [TabId::SEARCH, TabId::MESH]);
    ui_app.set_show_inspector(true);
    assert!(ui_app.show_inspector());

    assert_eq!(ui_app.camera_view(), Some(CameraView::Iso));
    ui_app.snap_camera(CameraView::Axis(Axis3D::X));
    assert_eq!(ui_app.camera_view(), Some(CameraView::Axis(Axis3D::X)));
    assert_eq!(ui_app.scene_viewport_mut().snap_axis(), Axis3D::X);
    let camera = ui_app.scene_viewport_mut().composer().camera;
    ui_app.scene_viewport_mut().set_camera(camera);
    assert_eq!(ui_app.camera_view(), None);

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
