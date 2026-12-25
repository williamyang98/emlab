//! Generates the Light and Dark README screenshots into `web_app/docs/public/screenshots/`.
//!
//! Run manually after visual changes:
//! ```bash
//! cargo test --release -p workbench_app --test readme_screenshots -- --ignored --nocapture
//! ```
#![cfg(not(target_arch = "wasm32"))]

use std::{
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use egui_kittest::{Harness, kittest::Queryable as _};
use page_via::{Tab, ViaPage};
use phased_array_3d::PhasedArray3dPage;
use transmission_line_2d::TransmissionLine2dPage;
use visualiser_ui::{kittest, ui::theme};

fn screenshots_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("web_app/docs/public/screenshots");
    std::fs::create_dir_all(&dir).expect("create screenshots directory");
    dir
}

fn save_both_themes<S: 'static>(
    name: &str,
    size: [f32; 2],
    rs: &egui_wgpu::RenderState,
    state: S,
    mut draw: impl FnMut(&mut egui::Ui, &mut S) + 'static,
    warmup: impl FnOnce(&mut Harness<'static, S>),
) {
    let dir = screenshots_dir();
    let mut h = Harness::builder()
        .with_size(size)
        .with_pixels_per_point(1.0)
        .with_theme(egui::Theme::Light)
        .with_accessibility_check(false)
        .with_context_setup(theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs.clone()))
        .build_ui_state(
            move |ui, s: &mut S| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| draw(ui, s));
            },
            state,
        );
    h.run_steps(3);
    warmup(&mut h);

    // Move cursor off any clicked button so it doesn't sit over the UI in screenshots.
    h.hover_at(egui::pos2(0.0, 0.0));

    // Light theme
    h.ctx.set_theme(egui::Theme::Light);
    h.run_steps(4);
    let light_path = dir.join(format!("{name}_light.png"));
    h.render().unwrap().save(&light_path).unwrap();
    eprintln!("saved {}", light_path.display());

    // Dark theme
    h.ctx.set_theme(egui::Theme::Dark);
    h.run_steps(4);
    let dark_path = dir.join(format!("{name}_dark.png"));
    h.render().unwrap().save(&dark_path).unwrap();
    eprintln!("saved {}", dark_path.display());
}

fn step_until(h: &mut Harness<'static, ViaPage>, is_done: impl Fn(&ViaPage) -> bool) {
    let start = Instant::now();
    while !is_done(h.state()) {
        assert!(start.elapsed() < Duration::from_secs(90), "it takes too long");
        h.step();
        thread::sleep(Duration::from_millis(1));
    }
    h.run_steps(3);
}

#[test]
#[ignore = "readme: regenerate README screenshots"]
fn gpu_generate_readme_screenshots() {
    // 1. Hero: the 3D Workbench of the Via page, with a wave travelling through the via.
    {
        let rs = kittest::shared_render_state();
        let page = ViaPage::new(&rs);
        let rs_draw = rs.clone();
        save_both_themes(
            "workbench_3d",
            [1920.0, 1020.0],
            &rs,
            page,
            move |ui, page| page.ui(ui, Some(&rs_draw)),
            |h| {
                step_until(h, ViaPage::is_25d_solved);
                h.state_mut().run_3d();
                h.state_mut().show(Tab::Workbench3d);
                // When the pulse is at the via
                step_until(h, |page| page.going_3d().is_some_and(|going| going.fraction > 0.15));
                // Pause so Light and Dark capture the exact same wave frame.
                if let Some(btn) = h.query_by_label_contains("Pause") {
                    btn.click();
                    h.run_steps(2);
                }
            },
        );
    }

    // 2. Via designer: the Calculator, with the results of both solvers.
    {
        let rs = kittest::shared_render_state();
        let page = ViaPage::new(&rs);
        let rs_draw = rs.clone();
        save_both_themes(
            "via",
            [1920.0, 1020.0],
            &rs,
            page,
            move |ui, page| page.ui(ui, Some(&rs_draw)),
            |h| {
                step_until(h, ViaPage::is_25d_solved);
                h.state_mut().run_3d();
                step_until(h, |page| page.going_3d().is_none());
            },
        );
    }

    // 3. 2D Transmission Line Designer: solved 2D cross-section field map in Workbench tab.
    {
        let rs = kittest::shared_render_state();
        let page = TransmissionLine2dPage::new();
        save_both_themes(
            "transmission_line_2d",
            [1920.0, 1020.0],
            &rs,
            page,
            |ui, page| page.ui(ui),
            |h| {
                if let Some(btn) = h.query(
                    egui_kittest::kittest::By::new()
                        .role(egui::accesskit::Role::Button)
                        .label_contains("Calculate"),
                ) {
                    btn.click();
                }
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(15) {
                    h.step();
                    if h.query_all_by_label_contains("Not calculated").next().is_none()
                        && h.query_all_by_label_contains("Solving").next().is_none()
                    {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                h.get_by_label_contains("Workbench").click();
                h.run_steps(4);
            },
        );
    }

    // 4. 3D Phased Array Designer: steered array radiation pattern & polar cuts.
    {
        let rs = kittest::shared_render_state();
        let page = PhasedArray3dPage::new(&rs).unwrap();
        let rs_draw = rs.clone();
        save_both_themes(
            "phased_array_3d",
            [1920.0, 1020.0],
            &rs,
            page,
            move |ui, page| page.ui(ui, Some(&rs_draw)),
            |h| {
                for _ in 0..35 {
                    h.step();
                }
                if let Some(btn) = h.query_by_label_contains("Pause") {
                    btn.click();
                    h.run_steps(2);
                }
            },
        );
    }
}
