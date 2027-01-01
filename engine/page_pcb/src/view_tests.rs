//! Where the views of the board are, on a real board with a short trace.
//!
//! ```sh
//! cargo test --release -p page_pcb --lib -- gpu_a_new_trace
//! ```

use super::{board_canvas::ViewMode, *};
use pcb_import::geometry::hypot2;

fn calculate(page: &mut PcbImportPage) {
    let ctx = egui::Context::default();
    page.start_analysis(&ctx);
    while page.running.is_some() {
        page.poll_analysis(&ctx);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(page.profile_error, None);
}

fn show(page: &mut PcbImportPage, view_mode: ViewMode, name: &str) {
    page.canvas.view_mode = view_mode;
    visualiser_ui::kittest::render_to_png_with_setup(
        visualiser_ui::kittest::preview_dir().join(format!("pcb_new_trace_{name}.png")),
        [1400.0, 880.0],
        egui::Theme::Dark,
        crate::preview3d::install,
        |ui| page.impedance_tab_ui(ui),
    )
    .unwrap();
}

#[test]
fn gpu_a_new_trace_is_shown_in_full_and_the_view_then_stays() {
    let mut page = PcbImportPage::new(&visualiser_ui::kittest::shared_render_state());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    page.set_board(load_gerber_dir(&dir, None, BadFiles::Reject).unwrap(), "test");
    page.open_tab(Tool::Trace, ToolTab::Viewer);
    page.config.sample_step_m = 5.0e-3;
    page.set_mode(TraceMode::SingleEnded);
    page.net_primary = "/TD+".into();
    page.nets_changed();
    show(&mut page, ViewMode::View2d, "before");
    let board_scale = page.canvas.view_scale;

    calculate(&mut page);
    let (min, max) = page.solved().unwrap().bounds.unwrap();
    let middle = [0, 1].map(|k| 0.5 * (min[k] + max[k]));
    show(&mut page, ViewMode::View2d, "2d");
    assert_eq!(page.canvas.view_center, middle);
    assert!(page.canvas.view_scale > 4.0 * board_scale, "{} {board_scale}", page.canvas.view_scale);
    // The 3D view is there too, though it wasn't open
    let far = page.canvas.preview3d.camera.distance_factor;
    show(&mut page, ViewMode::View3d, "3d");
    let (low, high) = page.board.bounds_m().unwrap();
    let pan = page.canvas.preview3d.camera.pan;
    let off = [0, 1].map(|k| f64::from(pan[k]) - (middle[k] - 0.5 * (low[k] + high[k])));
    assert!(hypot2(off[0], off[1]) < 1.0e-6 && page.canvas.preview3d.camera.distance_factor < 0.5 * far, "{pan:?}");

    // With another setting, the view stays where it was moved to
    page.canvas.view_center = [1.0e-3, 2.0e-3];
    page.config.sample_step_m = 4.0e-3;
    calculate(&mut page);
    show(&mut page, ViewMode::View2d, "again");
    assert_eq!(page.canvas.view_center, [1.0e-3, 2.0e-3]);
    page.look_at_trace();
    show(&mut page, ViewMode::View2d, "button");
    assert_eq!(page.canvas.view_center, middle);

    page.net_primary = "/D+".into();
    page.nets_changed();
    calculate(&mut page);
    show(&mut page, ViewMode::View2d, "other");
    let (min, max) = page.solved().unwrap().bounds.unwrap();
    assert_eq!(page.canvas.view_center, [0, 1].map(|k| 0.5 * (min[k] + max[k])));
    assert_ne!(page.canvas.view_center, middle);

    page.set_board(PcbBoard::demo_4layer_single_ended(), "demo");
    show(&mut page, ViewMode::View3d, "other_board");
    assert_eq!(page.canvas.preview3d.camera.pan, [0.0; 3]);
}

#[test]
fn gpu_a_copied_impedance_plot_has_every_place_on_the_trace() {
    use egui_kittest::kittest::Queryable as _;

    let mut page = PcbImportPage::new(&visualiser_ui::kittest::shared_render_state());
    page.set_board(PcbBoard::demo_4layer_single_ended(), "Demo");
    page.open_tab(Tool::Trace, ToolTab::Viewer);
    page.canvas.view_mode = ViewMode::View2d;
    calculate(&mut page);
    let mut h = egui_kittest::Harness::builder()
        .with_size([1400.0, 880.0])
        .with_context_setup(visualiser_ui::ui::theme::install)
        .build_ui_state(|ui, page: &mut PcbImportPage| page.impedance_tab_ui(ui), page);
    h.run_steps(3);
    h.get_by_label("Copy data").click();
    h.run_steps(2);
    h.get_by_label("Copy as text").click();
    h.step();
    let commands = &h.output().platform_output.commands;
    let [egui::OutputCommand::CopyText(text)] = &commands[..] else { panic!("{commands:?}") };
    let places = h.state().solved().unwrap().results.samples.len();
    for part in [
        "Settings: as now\n".to_owned(),
        "\nTarget\ty\t50\n".to_owned(),
        "\nWithin tolerance\ty\t45\t55\n".to_owned(),
        format!("\nTrace\tCross-section {places}\t"),
        "\nTrace\tVia 1\t".to_owned(),
    ] {
        assert!(text.contains(&part), "{part} in {text}");
    }
}

#[test]
fn gpu_the_board_says_what_it_shows_in_2d_and_3d() {
    use visualiser_ui::kittest;

    let rs = kittest::shared_render_state();
    crate::preview3d::install(&rs);
    let mut page = PcbImportPage::new(&rs);
    page.set_board(PcbBoard::demo_4layer_single_ended(), "Demo");
    let mut h = egui_kittest::Harness::builder()
        .with_size([1400.0, 880.0])
        .with_context_setup(visualiser_ui::ui::theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui_state(|ui, page: &mut PcbImportPage| page.board_canvas_ui(ui, BoardTab::Inspector), page);
    for (mode, name) in [(ViewMode::View2d, "Board in 2D"), (ViewMode::View3d, "Board in 3D")] {
        h.state_mut().canvas.view_mode = mode;
        h.state_mut().canvas.layer_visible = vec![true, false, true, true];
        h.state_mut().highlight = Highlight::Nets(vec!["SIG1".to_owned()]);
        h.run_steps(3);
        assert_eq!(kittest::views_without_name(&h), [], "{name}");
        let text = kittest::description_of(&h, name);
        let hidden = &h.state().board.layers[1].name;
        assert!(text.contains("mm") && text.contains("SIG1") && !text.contains(hidden.as_str()), "{text}");
    }
}
