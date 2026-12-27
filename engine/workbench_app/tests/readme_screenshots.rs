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
use page_line::LinePage;
use page_via::{Tab, ViaPage};
use phased_array_3d::PhasedArray3dPage;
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

fn step_until<S>(h: &mut Harness<'static, S>, is_done: impl Fn(&S) -> bool) {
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

    // 3. Transmission Line designer: the Calculator, with the results of both solvers.
    {
        let rs = kittest::shared_render_state();
        let page = LinePage::new(&rs);
        let rs_draw = rs.clone();
        save_both_themes(
            "transmission_line",
            [1920.0, 1020.0],
            &rs,
            page,
            move |ui, page| page.ui(ui, Some(&rs_draw)),
            |h| {
                step_until(h, LinePage::is_2d_solved);
                h.state_mut().run_3d();
                step_until(h, |page| page.going_3d().is_none());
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
