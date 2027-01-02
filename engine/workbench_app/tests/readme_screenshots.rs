//! Draws the pictures of the README into `web_app/docs/public/screenshots/`, each in the light and the dark theme. They
//! are made as a user would: with clicks on what the page shows.
//!
//! Run after visual changes, all of them or those with a word in their name:
//! ```bash
//! cargo test --release -p workbench_app --test readme_screenshots -- --ignored
//! cargo test --release -p workbench_app --test readme_screenshots -- --ignored dc_power
//! ```
#![cfg(not(target_arch = "wasm32"))]

use std::{
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use app_assistant::window::Agents;
use egui::{Rect, accesskit::Role, pos2};
use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use page_antenna::{AntennaPage, design::AntennaKind};
use page_line::LinePage;
use page_pcb::PcbImportPage;
use page_via::{Tab, ViaPage};
use visualiser_ui::{kittest, ui::{Palette, theme}};
use workbench_app::app::{PageId, WorkbenchApp};

/// Small enough that the text can still be read in the README.
const SIZE: [f32; 2] = [1600.0, 900.0];

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A page without a window. `draw` is its `ui`.
fn open<P: 'static>(
    page: impl FnOnce(&egui_wgpu::RenderState) -> P,
    draw: impl Fn(&mut P, &mut egui::Ui, Option<&egui_wgpu::RenderState>) + 'static,
) -> Harness<'static, P> {
    let rs = kittest::shared_render_state();
    let page = page(&rs);
    let mut h = Harness::builder()
        .with_size(SIZE)
        .with_pixels_per_point(1.0)
        .with_theme(egui::Theme::Light)
        .with_accessibility_check(false)
        .with_context_setup(theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs.clone()))
        .build_ui_state(
            move |ui, page: &mut P| {
                // `egui_kittest` leaves a margin around the page
                let all = ui.ctx().content_rect();
                let mut ui = ui.new_child(egui::UiBuilder::new().max_rect(all));
                ui.set_clip_rect(all);
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(&mut ui, |ui| draw(page, ui, Some(&rs)));
            },
            page,
        );
    h.set_render_cursor(false);
    h.run_steps(3);
    h
}

fn save<P>(h: Harness<'static, P>, name: &str) {
    save_part(h, name, Rect::EVERYTHING);
}

/// Only what is in `part` of the window.
fn save_part<P>(mut h: Harness<'static, P>, name: &str, part: Rect) {
    let part = part.intersect(h.ctx.content_rect()) * h.ctx.pixels_per_point();
    let (x, y, width, height) = (part.left() as u32, part.top() as u32, part.width() as u32, part.height() as u32);
    let dir = repository().join("web_app/docs/public/screenshots");
    // So that nothing looks as if the pointer was over it
    h.remove_cursor();
    for (theme, suffix) in [(egui::Theme::Light, "light"), (egui::Theme::Dark, "dark")] {
        h.ctx.set_theme(theme);
        h.run_steps(8);
        let picture = image::imageops::crop_imm(&h.render().unwrap(), x, y, width, height).to_image();
        picture.save(dir.join(format!("{name}_{suffix}.png"))).unwrap();
    }
}

fn step_until<P>(h: &mut Harness<'static, P>, is_done: impl Fn(&Harness<'static, P>) -> bool) {
    let start = Instant::now();
    while !is_done(h) {
        assert!(start.elapsed() < Duration::from_secs(90), "it takes too long");
        h.step();
        thread::sleep(Duration::from_millis(1));
    }
    h.run_steps(3);
}

/// Some have an icon before their name.
fn press<P>(h: &mut Harness<'static, P>, role: Role, name: &str) {
    let is_it = |label: String| label == name || label.ends_with(&format!("  {name}"));
    h.get_all_by_role(role).find(|node| node.accesskit_node().label().is_some_and(is_it)).expect(name).click();
    h.run_steps(3);
}

/// Opens a list and its lists within, and picks the last. It may have to be scrolled to.
fn pick<P>(h: &mut Harness<'static, P>, list: &str, entries: &[&str]) {
    press(h, Role::Button, list);
    for entry in entries {
        h.get_by_role_and_label(Role::Button, entry).click_accesskit();
        h.run_steps(3);
    }
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
}

/// Turns the wheel over the middle of a view, to zoom in.
fn zoom_in<P>(h: &mut Harness<'static, P>, view: &str, notches: f32) {
    h.hover_at(h.get_by_label(view).rect().center());
    h.event(egui::Event::MouseWheel {
        source: egui::MouseWheelSource::Wheel,
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, 50.0 * notches),
        phase: egui::TouchPhase::Move,
        modifiers: egui::Modifiers::NONE,
    });
    h.run_steps(30);
}

/// The PCB Import page with the Olimex board, which has four layers and real parts.
fn olimex(tool: &str) -> Harness<'static, PcbImportPage> {
    let mut h = open(PcbImportPage::new, PcbImportPage::ui);
    let path = repository().join("data/boards/olimex_esp32_poe_m2/gerbers");
    h.get_by_label("Path of the board").focus();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.get_by_label("Path of the board").type_text(path.to_str().unwrap());
    h.run_steps(2);
    press(&mut h, Role::Button, "Load");
    press(&mut h, Role::Tab, tool);
    h
}

/// The regulator of the board feeds a chip and a pin header. In 3D, the current spreads over its copper and vias.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_dc_power() {
    let mut h = olimex("DC Power");
    pick(&mut h, "Add a supply", &["+3.3V", "L2.2"]);
    pick(&mut h, "Add a load", &["U6.2  (+3.3V)"]);
    pick(&mut h, "Add a load", &["EXT1.2  (+3.3V)"]);
    press(&mut h, Role::Button, "Calculate");
    step_until(&mut h, |h| h.query_by_label_contains("Loads (2)").is_some());
    press(&mut h, Role::Button, "Current");
    press(&mut h, Role::Button, "3D");
    press(&mut h, Role::CheckBox, "Component Pad Labels (J1:2)");
    zoom_in(&mut h, "Board in 3D", 2.0);
    save(h, "dc_power");
}

/// The USB pair of the board, which the page picks by itself.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_trace_impedance() {
    let mut h = olimex("Trace Impedance");
    press(&mut h, Role::Button, "Calculate");
    step_until(&mut h, |h| h.query_by_label_contains("within ±10 %").is_some());
    save(h, "trace_impedance");
}

/// A design of a via, with the results of both solvers.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_via() {
    let mut h = open(ViaPage::new, ViaPage::ui);
    step_until(&mut h, |h| h.state().is_25d_solved());
    h.state_mut().run_3d();
    step_until(&mut h, |h| h.state().going_3d().is_none());
    save(h, "via");
}

/// A wave on its way through that via.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_workbench_3d() {
    let mut h = open(ViaPage::new, ViaPage::ui);
    step_until(&mut h, |h| h.state().is_25d_solved());
    h.state_mut().run_3d();
    h.state_mut().show(Tab::Workbench3d);
    h.run_steps(3);
    for shown in ["Show Labels", "Show Inspector Gizmos", "Show 3D Volume", "Show 2D X-Ray Slice"] {
        press(&mut h, Role::CheckBox, shown);
    }
    h.get_by_label("Opacity of Analytical Geometry").set_value_accesskit(0.15);
    h.get_by_label("Opacity of 2D X-Ray Slice").set_value_accesskit(1.0);

    // The field on a cut along the middle of the trace
    press(&mut h, Role::Button, "2D X-Ray Slice");
    press(&mut h, Role::CheckBox, "Border");
    h.get_all_by_role_and_label(Role::Button, "Y").next().unwrap().click();
    h.run_steps(3);
    h.get_by_role_and_label(Role::Slider, "Index").set_value_accesskit(47.0);
    h.get_by_role_and_label(Role::Slider, "Gain (dB)").set_value_accesskit(40.0);
    zoom_in(&mut h, "3D scene", 1.5);

    // When the pulse is at the via. Paused, so that both themes have the same wave.
    step_until(&mut h, |h| h.state().going_3d().is_some_and(|going| going.fraction > 0.1));
    press(&mut h, Role::Button, "Pause");
    save(h, "workbench_3d");
}

/// A design of a trace, with the results of both solvers.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_transmission_line() {
    let mut h = open(LinePage::new, LinePage::ui);
    step_until(&mut h, |h| h.state().is_2d_solved());
    h.state_mut().run_3d();
    step_until(&mut h, |h| h.state().going_3d().is_none());
    save(h, "transmission_line");
}

/// An antenna for Bluetooth, with its results.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_antenna() {
    let mut h = open(AntennaPage::new, AntennaPage::ui);
    h.state_mut().run_3d();
    step_until(&mut h, |h| h.state().going_3d().is_none());
    save(h, "antenna");
}

/// Where an array of 4 x 4 patches radiates to, as a lobe in 3D.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_phased_array() {
    let mut h = open(AntennaPage::new, AntennaPage::ui);
    h.state_mut().design_mut().kind = AntennaKind::Array;
    h.run_steps(3);
    press(&mut h, Role::Button, "30°, 45°");
    h.state_mut().run_3d();
    step_until(&mut h, |h| h.state().going_3d().is_none());
    h.state_mut().show(page_antenna::Tab::Workbench3d);
    h.run_steps(3);
    press(&mut h, Role::CheckBox, "Show Labels");
    press(&mut h, Role::CheckBox, "Show Inspector Gizmos");
    press(&mut h, Role::CheckBox, "Show 3D Volume");
    zoom_in(&mut h, "3D scene", 1.5);
    save(h, "phased_array");
}

/// The app, with a ring around something.
struct Ringed {
    app: WorkbenchApp,
    ring: Option<Rect>,
}

impl eframe::App for Ringed {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.app.ui(ui, frame);
        if let Some(around) = self.ring {
            let stroke = egui::Stroke::new(2.5, Palette::of_ui(ui).fail);
            let layer = egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("readme_ring"));
            ui.ctx().layer_painter(layer).circle_stroke(around.center(), around.width().max(around.height()) / 2.0 + 2.0, stroke);
        }
    }
}

/// The corner of the app with the robot, and how to connect an agent in its window.
#[test]
#[ignore = "readme: redraws a screenshot"]
fn gpu_ai_agents() {
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("readme-agents/assistant.json");
    let mut h = Harness::builder()
        .with_size([1280.0, 800.0])
        .with_pixels_per_point(2.0)
        .with_accessibility_check(false)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(kittest::shared_render_state()))
        .build_eframe(move |cc| {
            theme::install(&cc.egui_ctx);
            let mut agents = Agents::new(&cc.egui_ctx, file, |_| ());
            agents.set_program(r"C:\Tools\impedance-lab\workbench_app.exe");
            Ringed { app: WorkbenchApp::new(PageId::TransmissionLine, None).with_agents(agents), ring: None }
        });
    h.set_render_cursor(false);
    step_until(&mut h, |h| h.query_by_label("2D only").is_some());
    let robot = h.get_by_label_contains("AI agents:");
    let around = robot.rect();
    robot.click();
    h.run_steps(3);
    h.state_mut().ring = Some(around);
    save_part(h, "ai_agents", Rect::from_min_max(pos2(690.0, 0.0), pos2(1280.0, 476.0)));
}
