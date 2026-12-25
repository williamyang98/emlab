//! Where the views of the board are, on a real board with a short trace.
//!
//! ```sh
//! cargo test --release -p pcb_import --features screenshots --lib -- gpu_a_new_trace
//! ```

use super::*;
use crate::geometry::hypot2;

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
    page.view_mode = view_mode;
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
    page.sub_tab = PageSubTab::Impedance;
    page.config.sample_step_m = 5.0e-3;
    page.set_mode(TraceMode::SingleEnded);
    page.net_primary = "/TD+".into();
    page.nets_changed();
    show(&mut page, ViewMode::View2d, "before");
    let board_scale = page.view_scale;

    calculate(&mut page);
    let (min, max) = page.solved().unwrap().bounds.unwrap();
    let middle = [0, 1].map(|k| 0.5 * (min[k] + max[k]));
    show(&mut page, ViewMode::View2d, "2d");
    assert_eq!(page.view_center, middle);
    assert!(page.view_scale > 4.0 * board_scale, "{} {board_scale}", page.view_scale);
    // The 3D view is there too, though it wasn't open
    let far = page.preview3d.camera.distance_factor;
    show(&mut page, ViewMode::View3d, "3d");
    let (low, high) = page.board.bounds_m().unwrap();
    let pan = page.preview3d.camera.pan;
    let off = [0, 1].map(|k| f64::from(pan[k]) - (middle[k] - 0.5 * (low[k] + high[k])));
    assert!(hypot2(off[0], off[1]) < 1.0e-6 && page.preview3d.camera.distance_factor < 0.5 * far, "{pan:?}");

    // With another setting, the view stays where it was moved to
    page.view_center = [1.0e-3, 2.0e-3];
    page.config.sample_step_m = 4.0e-3;
    calculate(&mut page);
    show(&mut page, ViewMode::View2d, "again");
    assert_eq!(page.view_center, [1.0e-3, 2.0e-3]);
    page.look_at_trace();
    show(&mut page, ViewMode::View2d, "button");
    assert_eq!(page.view_center, middle);

    page.net_primary = "/D+".into();
    page.nets_changed();
    calculate(&mut page);
    show(&mut page, ViewMode::View2d, "other");
    let (min, max) = page.solved().unwrap().bounds.unwrap();
    assert_eq!(page.view_center, [0, 1].map(|k| 0.5 * (min[k] + max[k])));
    assert_ne!(page.view_center, middle);

    page.set_board(PcbBoard::demo_4layer_single_ended(), "demo");
    show(&mut page, ViewMode::View3d, "other_board");
    assert_eq!(page.preview3d.camera.pan, [0.0; 3]);
}
