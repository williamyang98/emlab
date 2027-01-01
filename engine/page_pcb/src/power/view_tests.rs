//! DC Power on a real board: clicks on the pads and the maps that come of them.
//!
//! ```sh
//! cargo test --release -p page_pcb --lib -- gpu_power
//! ```

use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use visualiser_ui::kittest;

use super::{map::PowerMap, outcome::ResultTab, setup::Task};
use crate::{
    board_canvas::ViewMode,
    search::Bounds,
    *,
};
use pcb_import::CopperShape;

type Window<'a> = Harness<'a, PcbImportPage>;

fn window<'a>(task: Task) -> Window<'a> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    window_of(load_gerber_dir(&dir, None, BadFiles::Reject).unwrap(), task)
}

fn window_of<'a>(board: PcbBoard, task: Task) -> Window<'a> {
    let rs = kittest::shared_render_state();
    preview3d::install(&rs);
    let mut page = PcbImportPage::new(&rs);
    page.set_board(board, "test");
    page.open_tab(Tool::Power, ToolTab::Viewer);
    page.power.task = task;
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
    h.state_mut().canvas.focus = Some(bounds);
    h.run_steps(3);
    // The view is centred on it
    let name = if h.state().canvas.is_3d() { "Board in 3D" } else { "Board in 2D" };
    let at = h.get_by_label(name).rect().center();
    h.hover_at(at);
    h.run_steps(2);
    h.drag_at(at);
    h.drop_at(at);
    h.run_steps(2);
}

/// One of the tabs at the top of the tool, or of a result.
fn open(h: &mut Window<'_>, tab: &str) {
    h.get_by_role_and_label(egui::accesskit::Role::Tab, tab).click();
    h.run_steps(3);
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
    let mut h = window(Task::Path);
    h.run_steps(3);
    click_pin(&mut h, "+3.3V", "L2.2");
    assert!(kittest::description_of(&h, "Board in 2D").contains("in: L2.2, out: not picked yet"));
    click_pin(&mut h, "+3.3V", "EXT1.2");
    assert!(kittest::description_of(&h, "Board in 2D").contains("in: L2.2, out: EXT1.2"));
    calculate(&mut h);
    assert_eq!(kittest::views_without_name(&h), []);
    let results = &h.state().power.solved.as_ref().unwrap().results;
    assert!((results.ports[0].current_a - 1.0).abs() < 1e-9);
    let milliohm = 1e3 * results.resistance_ohm(0);
    assert!((1.0..100.0).contains(&milliohm), "{milliohm} mΩ");

    h.state_mut().canvas.needs_fit = true;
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
    h.get_by_role_and_label(egui::accesskit::Role::Button, &format!("{problems} problems")).click();
    h.run_steps(2);
    h.get_all_by_label_contains("in the via of").next().unwrap().click();
    h.run_steps(4);
    assert!(h.state().power.selected_via.is_some());
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert_eq!(h.state().power.selected_via, None);
}

#[test]
fn gpu_power_can_go_in_anywhere_on_the_copper() {
    let mut h = window(Task::Path);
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
        let long = |f: &&pcb_import::CopperFeature| match f.shape {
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
    assert!(results.resistance_ohm(0) > 1e-4, "{:?}", results.ports);
}

fn pick_map(h: &mut Window<'_>, map: PowerMap) {
    h.get_by_role_and_label(egui::accesskit::Role::Button, map.label()).click();
    h.run_steps(3);
}

/// A current from one end of the board to the other, through vias and planes, which warms it by some 50 K.
fn solved<'a>() -> Window<'a> {
    let mut h = window(Task::Path);
    h.run_steps(3);
    click_pin(&mut h, "+3.3V", "L2.2");
    click_pin(&mut h, "+3.3V", "EXT1.2");
    h.state_mut().power.set_amps(15.0);
    calculate(&mut h);
    h.state_mut().canvas.needs_fit = true;
    h.run_steps(2);
    h
}

fn pixels_of(h: &mut Window<'_>, colors: impl Fn([u8; 4]) -> bool) -> usize {
    let board = h.get_by_label("Board in 3D").rect().shrink(4.0);
    let image = h.render().unwrap();
    // Left of the axes and the scale
    let inside = |x: u32, y: u32| board.contains(egui::pos2(x as f32, y as f32)) && (x as f32) < board.right() - 130.0;
    image.enumerate_pixels().filter(|(x, y, pixel)| inside(*x, *y) && colors(pixel.0)).count()
}

#[test]
fn gpu_power_maps_are_on_the_copper_in_3d() {
    let mut h = solved();
    h.state_mut().canvas.view_mode = ViewMode::View3d;
    // Those of the lower half of the scale are neither of the board nor of the copper
    let is_mapped = |[r, g, b, _]: [u8; 4]| b > 110 && b > r.saturating_add(25) && b.saturating_add(20) > g;
    pick_map(&mut h, PowerMap::Copper);
    let without = pixels_of(&mut h, is_mapped);
    for map in [PowerMap::Voltage, PowerMap::Current, PowerMap::Temperature] {
        pick_map(&mut h, map);
        let with = pixels_of(&mut h, is_mapped);
        assert!(with > without + 2000, "{map:?}: {with} pixels, {without} without a map");
        assert!(kittest::description_of(&h, "Board in 3D").contains(map.label()));
    }
    assert_eq!(kittest::views_without_name(&h), []);

    // It is used as from above
    h.state_mut().canvas.preview3d.set_top();
    click_pin(&mut h, "+3.3V", "L2.2");
    assert!(kittest::description_of(&h, "Board in 3D").contains("in: L2.2, out: not picked yet"));
    let via = h.state().power.solved.as_ref().unwrap().results.vias[0].clone();
    click_at(&mut h, (via.position_m, via.position_m));
    assert_eq!(h.state().power.selected_via, Some(0));
}

/// The pin has a pad on every layer, as in a KiCad file.
#[test]
fn gpu_power_still_shows_the_holes_of_pins_once_it_is_solved() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    let mut board = load_gerber_dir(&dir, None, BadFiles::Reject).unwrap();
    let (.., pad) = ports::pads(&board, "+3.3V").find(|(name, ..)| name == "EXT1.2").unwrap();
    let pad = pad.clone();
    for layer in &mut board.layers {
        layer.features.push(pad.clone());
    }
    let mut h = window_of(board, Task::Path);
    h.run_steps(3);
    click_pin(&mut h, "+3.3V", "L2.2");
    click_pin(&mut h, "+3.3V", "EXT1.2");
    calculate(&mut h);

    let page = h.state();
    let vias = &page.power.solved.as_ref().unwrap().results.vias;
    let (min, max) = pad.shape.aabb();
    let of_pin = |via: &&board_power::ViaResult| (0..2).all(|k| (min[k]..=max[k]).contains(&via.position_m[k]));
    let hole = vias.iter().position(|via| of_pin(&via)).unwrap();
    assert!(vias[hole].wall_share < 0.5 && !vias[hole].is_joined());
    let drill = vias[hole].drill.unwrap();
    let paints_of = |page: &PcbImportPage| {
        let mut paints = BTreeMap::new();
        egui::__run_test_ui(|ui| paints = page.via_paints(ui));
        paints
    };
    let paints = paints_of(page);
    assert_eq!(paints.len(), vias.len());
    assert!(paints.values().all(|paint| paint.color != layer_maps::UNKNOWN));
    let spans = page.board.stackup.z_spans_from_bottom();
    for (drill, paint) in &paints {
        // Without a gap from the top to the bottom
        let drill = &page.board.drills[*drill];
        assert_eq!(paint.parts[0].z_m[1], spans[drill.start_layer].1);
        assert_eq!(paint.parts.last().unwrap().z_m[0], spans[drill.end_layer].0);
        assert!(paint.parts.windows(2).all(|parts| parts[0].z_m[0] == parts[1].z_m[1]));
    }
    // Without a current of its own, it is neither within its limit nor above it, but still there
    h.state_mut().power.solved.as_mut().unwrap().results.vias[hole].stretches.clear();
    let joined = &paints_of(h.state())[&drill];
    assert_eq!(joined.color, layer_maps::UNKNOWN);
    assert_eq!(joined.parts.len(), paints[&drill].parts.len());
}

#[test]
fn gpu_power_shows_the_resistors_and_what_is_known_of_one() {
    let mut h = solved();
    open(&mut h, "Mesh");
    assert!(h.query_by_label_contains("Zoom in until").is_some());
    // In the plane or trace beside a via that carries a lot
    let via = h.state().power.solved.as_ref().unwrap().results.vias[0].clone();
    let at = [via.position_m[0] + 0.6e-3, via.position_m[1]];
    let around = (at.map(|x| x - 0.4e-3), at.map(|x| x + 0.4e-3));
    click_at(&mut h, around);
    let scale = h.state().canvas.view_scale;
    h.state_mut().canvas.view_scale = 6.0 * scale;
    h.state_mut().power.clear_selection();
    h.run_steps(2);
    let middle = h.get_by_label("Board in 2D").rect().center();
    for is_node in [false, true] {
        let solved = h.state().power.solved.as_ref().unwrap();
        let cell_px = solved.results.layers[0].sheet.grid.cell_m * h.state().canvas.view_scale;
        assert!(cell_px > 20.0, "{cell_px} pixels");
        // The nearest node to the middle, and half a cell to its right
        let grid = &solved.results.layers[0].sheet.grid;
        let [i, j] = [0, 1].map(|k| ((h.state().canvas.view_center[k] - grid.origin[k]) / grid.cell_m).round());
        let p = [i + if is_node { 0.0 } else { 0.5 }, j];
        let p = [0, 1].map(|k| grid.origin[k] + p[k] * grid.cell_m);
        let center = h.state().canvas.view_center;
        let off = [0, 1].map(|k| ((p[k] - center[k]) * h.state().canvas.view_scale) as f32);
        let at = middle + egui::vec2(off[0], -off[1]);
        h.hover_at(at);
        h.run_steps(2);
        h.drag_at(at);
        h.drop_at(at);
        h.run_steps(3);
        let title = if is_node { "Node on" } else { "Resistor on" };
        assert!(h.query_by_label_contains(title).is_some(), "{:?}", h.state().power.ends);
    }
    // The clicks didn't pick another place for the current
    assert!(h.state().power.ends.iter().all(Option::is_some));

    // The heat has a network of its own, where the nodes lead through the board too
    h.get_by_role_and_label(egui::accesskit::Role::Button, "Thermal").click();
    let start = std::time::Instant::now();
    while h.query_by_label_contains("K/W").is_none() && h.query_by_label_contains("Through the board").is_none() {
        assert!(start.elapsed().as_secs() < 60, "no part of the heat network was picked");
        h.run_steps(2);
        h.drag_at(middle);
        h.drop_at(middle);
        h.run_steps(2);
    }
    assert!(h.query_by_label("Cooler by").is_some() || h.query_by_label("Temperature").is_some());
    assert!(kittest::description_of(&h, "Board in 2D").contains("Heat mesh"));
    h.get_by_role_and_label(egui::accesskit::Role::Button, "Electrical").click();
    h.run_steps(2);
    h.drag_at(middle);
    h.drop_at(middle);
    h.run_steps(2);

    h.state_mut().canvas.view_mode = ViewMode::View3d;
    h.state_mut().canvas.focus = Some(around);
    h.run_steps(3);
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(h.query_by_label_contains("Node on").is_none() && h.query_by_label_contains("Resistor on").is_none());
}

/// All tables with their charts, and the way from a row to its place on the board.
#[test]
fn gpu_power_has_a_tab_for_all_results() {
    let mut h = supplied();
    open(&mut h, "Results");
    assert!(h.query_by_label_contains("on the Viewer tab first").is_some());
    open(&mut h, "Viewer");
    calculate(&mut h);
    open(&mut h, "Results");
    assert!(h.query_by_label_contains("Power in and out differ by").is_some() && h.query_by_label_contains("Heat in and out differ by").is_some());
    let solved = h.state().power.solved.as_ref().unwrap();
    let titles: Vec<String> = ResultTab::ALL.iter().map(|tab| tab.title(&solved.results)).collect();
    for title in &titles {
        open(&mut h, title);
        assert_eq!(kittest::views_without_name(&h), [], "{title}");
    }
    open(&mut h, &titles[2]);
    h.get_all_by_label_contains(", ").find(|row| row.accesskit_node().role() == egui::accesskit::Role::Button).unwrap().click();
    h.run_steps(3);
    assert!(h.state().nav.is_at(Tool::Power, ToolTab::Viewer));
    assert!(h.state().power.selected_via.is_some());
}

/// Which run it then shows isn't looked at: the tests that run beside this one share what is recorded.
#[test]
fn gpu_power_has_its_own_run_in_the_profiler() {
    let mut h = supplied();
    assert_eq!(h.state().nav.last_run(Tool::Power), None);
    calculate(&mut h);
    assert!(h.state().nav.last_run(Tool::Power).is_some());
    assert_eq!(h.state().nav.last_run(Tool::Trace), None);
    open(&mut h, "Profiler");
    assert!(h.state().profiler.showing());
    open(&mut h, "Results");
    assert!(!h.state().profiler.showing());
}

/// With little room above the board, the maps are in a list, and the tools stay in reach.
#[test]
fn gpu_power_has_all_tools_in_a_small_window() {
    let mut h = solved();
    h.set_size(egui::vec2(1010.0, 700.0));
    for (mode, name) in [(ViewMode::View2d, "Board in 2D"), (ViewMode::View3d, "Board in 3D")] {
        h.state_mut().canvas.view_mode = mode;
        h.run_steps(3);
        let board = h.get_by_label(name).rect();
        let tools: &[&str] = if mode == ViewMode::View2d { &["2D", "3D", "Flip", "Fit"] } else { &["2D", "3D", "Iso"] };
        for tool in tools {
            let place = h.get_by_role_and_label(egui::accesskit::Role::Button, tool).rect();
            assert!(place.left() >= board.left() && place.right() <= board.right(), "{tool} at {place}, board at {board}");
        }
        // The fields for the height and the dielectric, above the board
        let fields = h.get_all_by_role(egui::accesskit::Role::SpinButton).map(|field| field.rect());
        let above: Vec<_> = fields.filter(|at| at.bottom() <= board.top() && at.center().x < board.right()).collect();
        assert_eq!(above.len(), if mode == ViewMode::View3d { 2 } else { 0 });
        assert!(above.iter().all(|at| at.left() >= board.left()), "{above:?}, board at {board}");
    }
    assert!(h.query_by_role_and_label(egui::accesskit::Role::Button, "Voltage").is_none(), "it is in the list");
}

/// The 3.3 V of the board, from its regulator to the pin header and a chip, by clicks alone.
fn supplied<'a>() -> Window<'a> {
    let mut h = window(Task::Loads);
    h.run_steps(3);
    for pin in ["L2.2", "EXT1.2", "U6.2"] {
        click_pin(&mut h, "+3.3V", pin);
    }
    h
}

#[test]
fn gpu_power_feeds_loads_that_were_clicked() {
    let mut h = supplied();
    assert!(kittest::description_of(&h, "Board in 2D").contains("Supplies: L2.2. Loads: EXT1.2, U6.2"));
    // The regulator is at 3.3 V by the name of its net, and the header returns next to the pin
    let circuit = &h.state().power.circuit;
    assert_eq!((circuit.supplies[0].volts, circuit.loads[0].backs[0].name()), (3.3, "EXT1.3".to_owned()));
    assert_eq!(circuit.loads.iter().map(|load| load.heats_board).collect::<Vec<_>>(), [false, true]);

    // The inductors are offered before all the resistors, and no capacitor is
    h.get_by_label("Add a part that leads the current on").click();
    h.run_steps(4);
    let top = |h: &Window<'_>, part: &str| h.get_by_label_contains(part).rect().top();
    assert!(top(&h, "L5 to Net") < top(&h, "R16 to"));
    assert!(h.query_by_label_contains("C10 to").is_none());
    h.key_press(egui::Key::Escape);
    h.run_steps(3);

    calculate(&mut h);
    let results = &h.state().power.solved.as_ref().unwrap().results;
    assert!(results.loads().count() == 2 && results.loads().all(|(_, feed)| feed.lost_out_v > 0.0 && feed.lost_back_v > 0.0), "{:?}", results.ports);
    // The chip returns through all of its ground pins
    let returns: Vec<f64> = results.ports[2].minus.as_ref().unwrap().pins.iter().map(|pin| pin.current_a).collect();
    assert!(returns.len() == 4 && returns.iter().all(|&amps| amps > 0.0), "{returns:?}");
    assert!((returns.iter().sum::<f64>() - 0.5).abs() < 1e-6, "{returns:?}");
    let hottest = results.heat.as_ref().unwrap().hottest.celsius;
    assert!(hottest > 30.0, "{hottest}, with 1.65 W in the chip");
    for tab in ["Loads (2)", "Vias (", "Problems ("] {
        assert!(h.query_all_by_label_contains(tab).next().is_some(), "{tab}");
    }
    assert_eq!(h.state().power.tab, ResultTab::Loads);

    // Another current outdates it, and one load less is no longer on the board
    assert!(h.query_by_label("Outdated").is_none());
    h.get_by_label("Remove U6.2").click();
    h.run_steps(3);
    assert!(h.query_by_label("Outdated").is_some());
    assert_eq!(h.state().power.circuit.loads.len(), 1);
    assert_eq!(kittest::views_without_name(&h), []);
}

/// It is there before anything is calculated, and the result takes its place.
#[test]
fn gpu_power_shows_the_mesh_before_the_result() {
    let mut h = supplied();
    open(&mut h, "Mesh");
    let start = std::time::Instant::now();
    while h.query_by_label_contains("of GND on").is_none() {
        assert!(start.elapsed().as_secs() < 60, "no gap is listed");
        std::thread::sleep(std::time::Duration::from_millis(5));
        h.step();
    }
    assert!(h.state().power.solved.is_none());
    assert!(h.query_by_label_contains("In narrow copper").is_none(), "nobody knows that yet");
    for view_mode in [ViewMode::View2d, ViewMode::View3d] {
        h.state_mut().canvas.view_mode = view_mode;
        h.state_mut().canvas.needs_fit = true;
        h.state_mut().canvas.preview3d.set_iso();
        h.run_steps(3);
        assert!(!h.state().power.shows_resistors, "the whole board is in view");
        h.get_by_label("Zoom to cells").click();
        h.run_steps(4);
        assert!(h.state().power.shows_resistors, "{view_mode:?}");
        assert!(h.query_by_label("Zoom to cells").is_none());
    }
    // In 3D a part can be picked too, until it is too far away to see it
    let middle = h.get_by_label("Board in 3D").rect().center();
    for (is_far, is_picked) in [(false, true), (true, false)] {
        if is_far {
            h.state_mut().power.clear_selection();
            h.state_mut().canvas.preview3d.camera.distance_factor *= 10.0;
            h.run_steps(2);
        }
        h.hover_at(middle);
        h.run_steps(2);
        h.drag_at(middle);
        h.drop_at(middle);
        h.run_steps(3);
        assert_eq!(h.state().power.selected_part.is_some(), is_picked, "far away: {is_far}");
    }
    h.state_mut().canvas.view_mode = ViewMode::View2d;
    h.get_by_label_contains("of GND on").click();
    h.run_steps(4);
    h.state_mut().canvas.view_scale *= 4.0;
    h.run_steps(3);
    let at = h.get_by_label("Board in 2D").rect().center();
    h.hover_at(at);
    h.run_steps(2);
    h.drag_at(at);
    h.drop_at(at);
    h.run_steps(3);
    let shows = |h: &Window<'_>, text: &str| h.query_by_label_contains(text).is_some();
    assert!(shows(&h, "Resistor on") || shows(&h, "Node on"));
    assert!(!shows(&h, "Power lost"));

    open(&mut h, "Viewer");
    calculate(&mut h);
    open(&mut h, "Mesh");
    assert!(shows(&h, "In narrow copper"));
}

/// Automatic by default: it says what it will use before the result, what it used after it, and why. Each can be chosen.
#[test]
fn gpu_power_can_be_solved_in_each_way() {
    use board_power::Method;

    let mut h = window(Task::Path);
    h.run_steps(3);
    assert!(h.query_by_label_contains("known once something is put").is_some());
    click_pin(&mut h, "+3.3V", "L2.2");
    click_pin(&mut h, "+3.3V", "EXT1.2");
    let methods = |h: &Window<'_>| {
        let (title, both) = h.state().solved_by().unwrap();
        (title, both.map(|by| by.unwrap().method))
    };
    while h.state().solved_by().is_err() {
        std::thread::sleep(std::time::Duration::from_millis(5));
        h.step();
    }
    h.run_steps(2);
    let (title, expected) = methods(&h);
    assert_eq!(title, "For the next result");
    assert!(h.query_by_label(title).is_some());
    calculate(&mut h);
    assert_eq!(methods(&h), ("Used for this result", expected));
    assert!(h.get_all_by_label_contains("100,000").count() >= 2);
    let hottest = |h: &Window<'_>| {
        let results = &h.state().power.solved.as_ref().unwrap().results;
        results.heat.as_ref().unwrap().hottest.celsius
    };
    let automatic = hottest(&h);

    let pick = |h: &mut Window<'_>, name: &str| {
        h.get_by_role_and_label(egui::accesskit::Role::ComboBox, "Method").click();
        h.run_steps(3);
        h.get_by_role_and_label(egui::accesskit::Role::Button, name).click();
        h.run_steps(3);
    };
    for method in Method::ALL {
        pick(&mut h, method.label());
        // It is only outdated if something would be solved in another way
        let (_, before) = methods(&h);
        assert_eq!(before, [method; 2]);
        calculate(&mut h);
        assert_eq!(methods(&h), ("Used for this result", [method; 2]));
        assert!(h.get_all_by_label_contains("chosen by hand").count() >= 2);
        assert!((hottest(&h) - automatic).abs() < 1e-4, "{} and {automatic}", hottest(&h));
    }
    assert!(h.query_by_label("Outdated").is_none());

    // All sizes are above 0, so the last result still holds
    pick(&mut h, "Automatic");
    h.state_mut().power.settings.method.multigrid_from = 0;
    h.run_steps(2);
    assert_eq!(methods(&h), ("Used for this result", [Method::Multigrid; 2]));
    assert!(h.query_by_label_contains("chosen by hand").is_none() && h.query_all_by_label_contains("at least 0").count() >= 2);
    h.state_mut().power.settings.method.multigrid_from = 10_000_000;
    h.run_steps(2);
    assert!(h.query_by_label("Outdated").is_some());
    assert_eq!(methods(&h), ("For the next result", [Method::Direct; 2]));
    open(&mut h, "Results");
    assert!(h.get_all_by_label_contains("chosen by hand").count() >= 2, "what the result was solved by");
}
