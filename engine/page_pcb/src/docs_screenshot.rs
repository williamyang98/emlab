//! The picture of Trace Impedance in the design page of the trace impedance. Run after visual changes:
//!
//! ```sh
//! cargo test --release -p page_pcb --lib -- --ignored gpu_generate_impedance_tab
//! ```

use super::{board_canvas::ViewMode, *};

/// Places that still wait, so that the picture has solved ones and grey ones. Its caption has this number too. Equal
/// cuts are solved once, so many places are done at the same time, and few numbers are possible.
const WAITING: usize = 35;

#[test]
#[ignore = "docs: regenerate the screenshots of Trace Impedance"]
fn gpu_generate_impedance_tab_screenshots() {
    let mut page = PcbImportPage::new(&visualiser_ui::kittest::shared_render_state());
    page.set_board(PcbBoard::demo_4layer_single_ended(), "Demo");
    page.open_tab(Tool::Trace, ToolTab::Viewer);
    page.canvas.view_mode = ViewMode::View2d;
    let ctx = egui::Context::default();
    page.start_analysis(&ctx);
    let waiting = |running: &impedance::RunningProfile| running.partial().map_or(usize::MAX, |p| p.waiting.len());
    while page.running.as_ref().is_some_and(|running| waiting(running) > WAITING) {
        page.poll_analysis(&ctx);
        std::thread::yield_now();
    }
    assert_eq!(page.running.as_ref().map(waiting), Some(WAITING), "it failed, or went on before the picture");
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../web_app/docs/public/screenshots");
    for (theme, name) in [(egui::Theme::Light, "light"), (egui::Theme::Dark, "dark")] {
        visualiser_ui::kittest::render_to_png_with_setup(
            dir.join(format!("impedance_tab_{name}.png")),
            [1400.0, 880.0],
            theme,
            crate::preview3d::install,
            |ui| page.impedance_tab_ui(ui),
        )
        .unwrap();
    }
}
