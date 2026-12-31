//! The Power tab on a real board: clicks on the pads and the maps that come of them.
//!
//! ```sh
//! cargo test --release -p pcb_import --features screenshots --lib -- gpu_power
//! ```

use egui_kittest::{Harness, kittest::Queryable as _};
use visualiser_ui::kittest;

use super::{power_map::PowerMap, *};

type Window<'a> = Harness<'a, PcbImportPage>;

fn window<'a>() -> Window<'a> {
    let rs = kittest::shared_render_state();
    preview3d::install(&rs);
    let mut page = PcbImportPage::new(&rs);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    page.set_board(load_gerber_dir(&dir, None, BadFiles::Reject).unwrap(), "test");
    page.sub_tab = PageSubTab::Power;
    Harness::builder()
        .with_size([1400.0, 880.0])
        .with_context_setup(ui::theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui_state(|ui, page: &mut PcbImportPage| page.ui(ui, None), page)
}

/// Clicks the pad on the board, after the view moved there.
fn click_pin(h: &mut Window<'_>, net: &str, pin: &str) {
    let (.., pad) = ports::pads(&h.state().board, net).find(|(name, ..)| name == pin).unwrap();
    let (min, max) = pad.shape.aabb();
    click_at(h, (min, max));
}

fn click_at(h: &mut Window<'_>, bounds: Bounds) {
    h.state_mut().focus = Some(bounds);
    h.run_steps(3);
    // The view is centred on it
    let at = h.get_by_label("Board in 2D").rect().center();
    h.hover_at(at);
    h.run_steps(2);
    h.drag_at(at);
    h.drop_at(at);
    h.run_steps(2);
}

fn calculate(h: &mut Window<'_>) {
    h.get_by_label_contains("Calculate").click();
    h.run_steps(2);
    assert!(h.state().power.is_running());
    while h.state().power.is_running() {
        std::thread::sleep(std::time::Duration::from_millis(5));
        h.step();
    }
    assert_eq!(h.state().power.error(), None);
    h.run_steps(3);
}

#[test]
fn gpu_power_goes_from_one_clicked_pin_to_another() {
    let mut h = window();
    h.run_steps(3);
    click_pin(&mut h, "+3.3V", "L2.2");
    assert!(kittest::description_of(&h, "Board in 2D").contains("in: L2.2, out: not picked yet"));
    click_pin(&mut h, "+3.3V", "EXT1.2");
    assert!(kittest::description_of(&h, "Board in 2D").contains("in: L2.2, out: EXT1.2"));
    calculate(&mut h);
    assert_eq!(kittest::views_without_name(&h), []);
    let results = &h.state().power.solved.as_ref().unwrap().results;
    assert!((results.terminals[0].current_a - 1.0).abs() < 1e-9);
    let milliohm = 1e3 * results.resistance_ohm(0, 1);
    assert!((1.0..100.0).contains(&milliohm), "{milliohm} mΩ");

    h.state_mut().needs_fit = true;
    for map in [PowerMap::Copper, PowerMap::Voltage, PowerMap::Current, PowerMap::Temperature] {
        h.get_by_role_and_label(egui::accesskit::Role::Button, map.label()).click();
        h.run_steps(3);
        assert_eq!(h.state().power.map, map);
        assert!(kittest::description_of(&h, "Board in 2D").contains(map.label()));
    }

    // Too much for the board
    h.state_mut().power.set_amps(8.0);
    h.run_steps(2);
    assert!(h.query_by_label("Outdated").is_some());
    calculate(&mut h);
    assert!(h.query_by_label("Outdated").is_none());
    let problems = h.state().power.solved.as_ref().unwrap().results.problems.len();
    assert!(problems > 0);
    h.get_all_by_label_contains("in a via, above").next().unwrap().click();
    h.run_steps(4);
    assert!(h.state().power.selected_via.is_some());
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert_eq!(h.state().power.selected_via, None);
}

#[test]
fn gpu_power_can_go_in_anywhere_on_the_copper() {
    let mut h = window();
    h.run_steps(3);
    // As in files that name nets, but no parts
    let mut board = h.state().board.clone();
    for feature in board.layers.iter_mut().flat_map(|layer| &mut layer.features) {
        (feature.refdes, feature.pin) = (None, None);
    }
    h.state_mut().set_board(board, "test");
    h.run_steps(2);
    let trace = |board: &PcbBoard| {
        let mut traces = board.layers[0].features.iter().filter(|f| f.role == FeatureRole::Trace);
        let long = |f: &&crate::CopperFeature| match f.shape {
            CopperShape::Segment { a, b, width_m } => f.net.is_some() && width_m > 0.2e-3 && (a[0] - b[0]).hypot(a[1] - b[1]) > 4e-3,
            _ => false,
        };
        let CopperShape::Segment { a, b, .. } = traces.find(long).unwrap().shape else { unreachable!() };
        [0.25, 0.75].map(|t| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
    };
    for at in trace(&h.state().board) {
        click_at(&mut h, (at, at));
    }
    calculate(&mut h);
    let results = &h.state().power.solved.as_ref().unwrap().results;
    assert!(results.resistance_ohm(0, 1) > 1e-4, "{:?}", results.terminals);
}
