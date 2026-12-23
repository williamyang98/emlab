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
use phased_array_3d::PhasedArray3dPage;
use transmission_line_2d::TransmissionLine2dPage;
use via_3d::Via3dPage;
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

#[test]
#[ignore = "readme: regenerate README screenshots"]
fn gpu_generate_readme_screenshots() {
    // 1. Hero: 3D Workbench tab of Via3dPage with a live 3D FDTD wave propagating through the via.
    {
        let rs = kittest::shared_render_state();
        let page = Via3dPage::new(&rs).unwrap();
        let rs_draw = rs.clone();
        save_both_themes(
            "workbench_3d",
            [1920.0, 1020.0],
            &rs,
            page,
            move |ui, page| page.ui(ui, Some(&rs_draw)),
            |h| {
                // Switch to the 3D Workbench tab and start the simulation so the wave travels through the via.
                h.get_by_label_contains("Workbench").click();
                h.run_steps(3);
                if let Some(btn) = h.query_by_label_contains("Start") {
                    btn.click();
                }
                for _ in 0..35 {
                    h.step();
                }
                // Pause so Light and Dark capture the exact same wave frame.
                if let Some(btn) = h.query_by_label_contains("Pause") {
                    btn.click();
                    h.run_steps(2);
                }
            },
        );
    }

    // 2. 3D PCB Via Designer: Calculator tab with 3D via preview & solved 3D FDTD impedance.
    {
        let rs = kittest::shared_render_state();
        let page = Via3dPage::new(&rs).unwrap();
        let rs_draw = rs.clone();
        save_both_themes(
            "via_3d",
            [1920.0, 1020.0],
            &rs,
            page,
            move |ui, page| page.ui(ui, Some(&rs_draw)),
            |h| {
                // Wait for the background 2D BEM feed-width solve first.
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(15) {
                    h.step();
                    if h.query_by_label_contains("2D solving").is_none() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                // Trigger the 3D FDTD calculation so the Impedance panel is populated.
                if let Some(btn) = h.query(
                    egui_kittest::kittest::By::new()
                        .role(egui::accesskit::Role::Button)
                        .label_contains("Calculate"),
                ) {
                    btn.click();
                }
                let sim_start = Instant::now();
                while sim_start.elapsed() < Duration::from_secs(60) {
                    h.step();
                    // Both the panel and the toolbar's progress bar say these.
                    if h.query_all_by_label_contains("Not simulated").next().is_none()
                        && h.query_all_by_label_contains("Simulating").next().is_none()
                    {
                        break;
                    }
                }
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
