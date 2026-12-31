//! The levels of a board on the page, with clicks as a user would make them.
//!
//! ```sh
//! cargo test --release -p page_pcb --features screenshots --lib -- level_tests
//! ```

use egui::{Event, Modifiers, PointerButton, Pos2, accesskit::Role};
use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use visualiser_ui::kittest;

use super::{elements::{Kind, Level}, *};

type Page<'a> = Harness<'a, PcbImportPage>;

/// The Board Inspector with the elements of `board`, once they are found.
fn elements_of<'a>(board: PcbBoard, view_mode: ViewMode) -> Page<'a> {
    level_of(board, view_mode, "Elements")
}

/// The same with one of the levels that need them.
fn level_of<'a>(board: PcbBoard, view_mode: ViewMode, level: &str) -> Page<'a> {
    let rs = kittest::shared_render_state();
    crate::preview3d::install(&rs);
    let mut page = PcbImportPage::new(&rs);
    page.set_board(board, "Test");
    page.left_tab = InspectorLeftTab::Levels;
    page.view_mode = view_mode;
    let mut h = Harness::builder()
        .with_size([1400.0, 880.0])
        .with_context_setup(visualiser_ui::ui::theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui_state(|ui, page: &mut PcbImportPage| page.standalone_inspector_ui(ui), page);
    h.run_steps(3);
    h.get_by_label(level).click();
    h.run_steps(2);
    while h.state().levels.found().is_none() {
        assert_eq!(h.state().levels.error, None);
        std::thread::sleep(std::time::Duration::from_millis(1));
        h.step();
    }
    h.run_steps(2);
    h
}

/// Where a place on the board is on the screen in 2D (mm).
fn on_screen(h: &Page<'_>, at_mm: [f64; 2]) -> Pos2 {
    let middle = h.get_by_role_and_label(Role::Image, "Board in 2D").rect().center();
    let page = h.state();
    let [x, y] = [0, 1].map(|i| ((at_mm[i] * 1e-3 - page.view_center[i]) * page.view_scale) as f32);
    middle + egui::vec2(x, -y)
}

fn click(h: &mut Page<'_>, pos: Pos2) {
    h.event(Event::PointerMoved(pos));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    // Off the board, so that what is selected is in the panel
    h.event(Event::PointerMoved(Pos2::new(700.0, 875.0)));
    h.run_steps(2);
}

/// The text of all rows and labels in the window.
fn texts(h: &Page<'_>) -> Vec<String> {
    let nodes = h.root().children_recursive();
    nodes.filter_map(|node| node.accesskit_node().label().or(node.accesskit_node().value())).collect()
}

fn assert_has(h: &Page<'_>, wanted: &[&str]) {
    let texts = texts(h);
    for text in wanted {
        assert!(texts.iter().any(|t| t == text), "'{text}' isn't in {texts:#?}");
    }
}

#[test]
fn gpu_a_click_on_an_opening_says_its_plane_and_size() {
    let mut h = elements_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    assert_eq!(kittest::views_without_name(&h), []);
    let text = kittest::description_of(&h, "Board in 2D");
    assert!(text.contains("3 openings, 2 planes, 2 pours, 3 vias, 4 trace segments, 2 pads"), "{text}");

    // Beside the trace over it
    let opening = on_screen(&h, [4.0, 1.4]);
    click(&mut h, opening);
    let cut = "Cut-out 1 · In1.Cu · 2.00 × 4.00 mm";
    assert_has(&h, &["Opening", "In1.Cu", "GND", "2.00 × 4.00 mm", "8.00 mm²", "(4.000, 0.000) mm", "Plane · GND · In1.Cu", cut]);
    // What is behind it, and then nothing
    click(&mut h, opening);
    assert_has(&h, &["Plane", "In2.Cu", "391.05 mm²", "Opening in GND · In1.Cu · 2.00 × 4.00 mm"]);
    click(&mut h, opening);
    assert_has(&h, &["Pour"]);
    click(&mut h, opening);
    assert_eq!(h.state().levels.selected, None);

    // What is hidden can't be picked
    h.get_by_role_and_label(Role::CheckBox, "Openings").click();
    h.run_steps(2);
    click(&mut h, opening);
    assert_has(&h, &["Plane", "In2.Cu"]);
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert_eq!(h.state().levels.selected, None);
}

/// From the via to its antipad, on to what cut that out of the plane, and to that copper in the file.
#[test]
fn gpu_the_details_lead_down_to_the_copper() {
    let mut h = elements_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    let via = on_screen(&h, [12.0, 2.0]);
    click(&mut h, via);
    assert_has(&h, &["Via", "SIG1", "Ø0.30 mm", "F.Cu, B.Cu", "Hole 0 · Ø0.30 mm"]);
    h.state_mut().levels.hidden.push(Kind::Opening);
    h.state_mut().layer_visible = vec![true, false, false, true];
    h.run_steps(2);
    h.get_by_label("Opening in GND · In1.Cu · 1.10 × 1.10 mm").click();
    h.run_steps(2);
    assert_has(&h, &["Opening", "Via · SIG1 · Ø0.30 mm"]);
    assert!(h.state().levels.hidden.is_empty(), "it is shown again");
    assert_eq!(h.state().layer_visible, [true, true, false, true], "and its layer too");

    h.get_by_label("Cut-out 2 · In1.Cu · 1.10 × 1.10 mm").click();
    h.run_steps(2);
    assert_eq!(h.state().levels.level, Level::Board);
    assert_eq!(h.state().selected_item, Some(HoveredItem::Feature { layer_idx: 1, feat_idx: 2 }));
    assert_has(&h, &["Selected Entity", "Cut-out"]);
}

/// Without a trace it says how to get one, and then where the trace is over the opening.
#[test]
fn gpu_an_opening_says_which_trace_goes_over_it() {
    let mut h = elements_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    let opening = on_screen(&h, [4.0, 1.4]);
    click(&mut h, opening);
    assert_has(&h, &["Calculate a trace on the Impedance tab to see where it uses this."]);
    let ctx = h.ctx.clone();
    let page = h.state_mut();
    page.start_analysis(&ctx);
    while page.running.is_some() {
        page.poll_analysis(&ctx);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(page.profile_error, None);
    page.focus = None;
    h.run_steps(2);
    // In steps of 0.05 mm
    assert_has(&h, &["SIG1: gap under it from 3.02 to 5.02 mm"]);
}

/// Another board has other elements, at the same level. In 3D, a click goes to the same ones.
#[test]
fn gpu_elements_are_of_the_board_in_the_view() {
    let mut h = elements_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View3d);
    h.state_mut().preview3d.set_top();
    h.run_steps(2);
    let text = kittest::description_of(&h, "Board in 3D");
    assert!(text.contains("3 openings"), "{text}");
    let middle = h.get_by_role_and_label(Role::Image, "Board in 3D").rect().center();
    // Of the board, which is on no trace
    click(&mut h, middle);
    assert_has(&h, &["Plane", "In1.Cu", "383.05 mm²"]);

    h.state_mut().set_board(PcbBoard::demo_4layer_differential(), "Test");
    assert_eq!(h.state().levels.selected, None);
    while h.state().levels.found().is_none() {
        std::thread::sleep(std::time::Duration::from_millis(1));
        h.step();
    }
    h.run_steps(2);
    let text = kittest::description_of(&h, "Board in 3D");
    assert!(text.contains("2 openings"), "{text}");
}

/// A click on a near miss moves the view to it, and a click beside the board clears all that is marked.
#[test]
fn gpu_a_near_miss_can_be_looked_at() {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.drills[1].plated = false;
    let mut h = elements_of(board, ViewMode::View2d);
    assert_has(&h, &["Near Misses (1)"]);
    let far = h.state().view_scale;
    h.get_by_label("No via · GND\nthe hole of Ø0.30 mm isn't plated").click();
    h.run_steps(3);
    let page = h.state();
    assert_eq!(page.levels.near_miss, Some(0));
    assert!((0..2).all(|i| (page.view_center[i] - [12.0e-3, 2.85e-3][i]).abs() < 1e-9), "{:?}", page.view_center);
    assert!(page.view_scale > 2.0 * far);

    let page = h.state_mut();
    page.highlight = Highlight::Nets(vec!["SIG1".to_owned()]);
    page.needs_fit = true;
    h.run_steps(2);
    let beside = on_screen(&h, [-5.0, 0.0]);
    click(&mut h, beside);
    let page = h.state();
    assert_eq!((page.levels.near_miss, page.levels.selected, &page.highlight), (None, None, &Highlight::None));
}

fn olimex() -> PcbBoard {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    load_gerber_dir(&dir, None, BadFiles::Reject).unwrap()
}

#[test]
fn gpu_a_click_on_a_pair_says_how_it_runs() {
    for view_mode in [ViewMode::View2d, ViewMode::View3d] {
        let mut h = level_of(PcbBoard::demo_4layer_differential(), view_mode, "Patterns");
        assert_eq!(kittest::views_without_name(&h), []);
        let view = if view_mode == ViewMode::View2d { "Board in 2D" } else { "Board in 3D" };
        let text = kittest::description_of(&h, view);
        assert!(text.contains("The 1 pair found on it: USB_DP / USB_DN"), "{text}");
        assert_has(&h, &["Pairs (1)", "Near Misses (0)"]);
        if view_mode == ViewMode::View2d {
            // Between the two traces
            let at = on_screen(&h, [4.0, 0.0]);
            click(&mut h, at);
        } else {
            h.get_by_label("USB_DP / USB_DN").click();
            h.run_steps(2);
        }
        assert_eq!(h.state().levels.patterns.selected, Some(0));
        assert_has(&h, &[
            "Pair", "USB_DP", "USB_DN", "16.00 mm of 20.02 mm", "0.180 mm", "The names match", "F.Cu · 8.00 mm · gap 0.180 mm",
        ]);
    }
    // Down to the elements
    let mut h = level_of(PcbBoard::demo_4layer_differential(), ViewMode::View2d, "Patterns");
    let at = on_screen(&h, [4.0, 0.0]);
    click(&mut h, at);
    let segment = "Trace Segment · USB_DP · F.Cu · 0.240 mm wide";
    h.get_all_by_label(segment).next().unwrap().click();
    h.run_steps(3);
    assert_eq!(h.state().levels.level, Level::Elements);
    assert_has(&h, &["Trace Segment", "USB_DP", "8.000 mm"]);
    // And back to the same pair
    h.get_by_label("Patterns").click();
    h.run_steps(2);
    assert_has(&h, &["Pair", "16.00 mm of 20.02 mm"]);
}

#[test]
fn gpu_nets_that_are_nearly_a_pair_say_why() {
    let mut h = level_of(olimex(), ViewMode::View2d, "Patterns");
    assert_has(&h, &["Pairs (3)", "/D+ / /D-", "/RD+ / /RD-", "/TD+ / /TD-", "Near Misses (11)"]);
    let miss = h.state().patterns.near_misses[1].clone();
    h.get_by_label(&format!("No pair · {}\n{}", miss.nets.join(" / "), miss.reason)).click();
    h.run_steps(3);
    let page = h.state();
    assert_eq!(page.levels.patterns.near_miss, Some(1));
    assert!((0..2).all(|i| (page.view_center[i] - miss.at[i]).abs() < 1e-9));
}

/// The trace to calculate is a pair if it runs as one, and not only by its names.
#[test]
fn gpu_the_impedance_tab_takes_its_pairs_from_how_they_run() {
    let rs = kittest::shared_render_state();
    crate::preview3d::install(&rs);
    let mut page = PcbImportPage::new(&rs);
    page.set_board(olimex(), "Test");
    assert_eq!((page.mode, &*page.net_primary, &*page.net_secondary), (TraceMode::Differential, "/D+", "/D-"));
    assert_eq!(page.nets_for("/TD-"), ["/TD+", "/TD-"]);
    assert_eq!(page.nets_for("/GPIO19\\EMAC_TXD0(RMII)"), ["/GPIO19\\EMAC_TXD0(RMII)"]);

    let mut board = PcbBoard::demo_4layer_differential();
    let rename = |net: &mut Option<String>, from: &str, to: &str| {
        if net.as_deref() == Some(from) {
            *net = Some(to.to_owned());
        }
    };
    let nets = board.layers.iter_mut().flat_map(|layer| &mut layer.features).map(|feature| &mut feature.net);
    for net in nets.chain(board.drills.iter_mut().map(|hole| &mut hole.net)) {
        rename(net, "USB_DP", "B");
        rename(net, "USB_DN", "A");
    }
    page.set_board(board, "Test");
    assert_eq!((page.mode, &*page.net_primary, &*page.net_secondary), (TraceMode::Differential, "A", "B"));

    // Names alone make no pair
    let mut board = PcbBoard::demo_4layer_differential();
    for layer in &mut board.layers {
        layer.features.retain(|feature| feature.net.as_deref() != Some("USB_DN") || layer.stackup_row != 0);
        for feature in &mut layer.features {
            if layer.stackup_row != 0 && feature.net.as_deref() == Some("USB_DP") {
                feature.net = None;
            }
        }
    }
    page.set_board(board, "Test");
    assert_eq!(page.mode, TraceMode::SingleEnded);
    assert_eq!(page.nets_for("USB_DP"), ["USB_DP"]);
    let reason = &page.patterns.near_misses[0].reason;
    assert_eq!(reason, "they have no traces on the same layer");
}

/// The Route level, once the route is found.
fn route_of<'a>(board: PcbBoard, view_mode: ViewMode) -> Page<'a> {
    let mut h = level_of(board, view_mode, "Route");
    wait_for_route(&mut h);
    h
}

fn wait_for_route(h: &mut Page<'_>) {
    h.step();
    while h.state().levels.route.found().is_none() {
        assert_eq!(h.state().levels.route.error(), None);
        std::thread::sleep(std::time::Duration::from_millis(1));
        h.step();
    }
    h.run_steps(2);
}

fn calculate(h: &mut Page<'_>) {
    let ctx = h.ctx.clone();
    let page = h.state_mut();
    page.start_analysis(&ctx);
    while page.running.is_some() {
        page.poll_analysis(&ctx);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(page.profile_error, None);
}

#[test]
fn gpu_a_route_says_what_the_signal_meets() {
    for view_mode in [ViewMode::View2d, ViewMode::View3d] {
        let mut h = route_of(PcbBoard::demo_4layer_single_ended(), view_mode);
        assert_eq!(kittest::views_without_name(&h), []);
        let view = if view_mode == ViewMode::View2d { "Board in 2D" } else { "Board in 3D" };
        let text = kittest::description_of(&h, view);
        assert!(text.contains("The route of SIG1, 22.53 mm long, meets 6 things. Port 1 is at 0.00 mm, and port 2 at 22.53 mm"), "{text}");
        assert_has(&h, &[
            "On the Way (6)",
            "3.02 to 5.02 mm · Opening in In1.Cu",
            "6.00 mm · Bend, 45° to the left",
            "12.83 to 14.53 mm · Via to B.Cu",
        ]);
        h.get_by_label("12.83 to 14.53 mm · Via to B.Cu").click();
        h.run_steps(3);
        assert_has(&h, &["Change of Layer", "F.Cu", "B.Cu", "Ø0.30 mm", "(12.000, 2.000) mm", "Via · SIG1 · Ø0.30 mm"]);
    }
    // On the board, and on to the elements
    let mut h = route_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    let bend = on_screen(&h, [6.0, 0.0]);
    click(&mut h, bend);
    assert_has(&h, &["Bend", "45.0° to the left", "(6.000, 0.000) mm"]);
    click(&mut h, bend);
    assert_has(&h, &["Place on the Trace"]);
    h.get_all_by_label("Trace Segment · SIG1 · F.Cu · 0.340 mm wide").next().unwrap().click();
    h.run_steps(3);
    assert_eq!(h.state().levels.level, Level::Elements);
    assert_has(&h, &["Trace Segment", "SIG1"]);
}

/// A port goes where it was clicked if it fits there, and the profile is of what is between the two.
#[test]
fn gpu_a_port_can_be_moved_along_the_route() {
    let mut h = route_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    // At the edge of the slot
    let edge = on_screen(&h, [3.0, 0.0]);
    click(&mut h, edge);
    assert_has(&h, &["Doesn't fit: the ground above or below ends too close to it"]);
    h.get_by_label("Port 1 Here").click();
    h.run_steps(2);
    assert_eq!(h.state().ports.range_m(), None);

    let bare = on_screen(&h, [2.0, 0.0]);
    click(&mut h, bare);
    assert_has(&h, &["Fits", "Its ground", "In1.Cu"]);
    h.get_by_label("Port 1 Here").click();
    h.run_steps(2);
    let [from, to] = h.state().ports.range_m().unwrap();
    assert!((from - 2.0e-3).abs() < 0.03e-3 && (to - 20.828e-3).abs() < 1e-6, "{from} {to}");
    // The other one can't go before it
    let before = on_screen(&h, [1.0, 0.0]);
    click(&mut h, before);
    h.get_by_label("Port 2 Here").click();
    h.run_steps(2);
    assert_eq!(h.state().ports.range_m(), Some([from, to]));

    calculate(&mut h);
    let page = h.state();
    let solved = page.solved().unwrap();
    assert!((solved.results.total_length_m - (22.5334e-3 - from)).abs() < 1e-6, "{}", solved.results.total_length_m);
    assert!(!page.is_outdated(solved));
    let places = page.moved_ports().unwrap();
    assert!((places[0].0[0] - from).abs() < 1e-9 && places[1].1 == 6, "{places:?}");

    h.get_by_label("Back to the Ends").click();
    h.run_steps(2);
    let page = h.state();
    assert_eq!(page.ports.range_m(), None);
    assert!(page.is_outdated(page.solved().unwrap()));
}

/// A click on another trace follows that one, with its partner if it has one.
#[test]
fn gpu_a_click_on_another_trace_follows_it() {
    let mut h = route_of(olimex(), ViewMode::View2d);
    assert_has(&h, &["/D+ / /D-", "Port 1 · 0.00 mm · U1.1", "Skew"]);
    h.state_mut().focus = Some(([18.0e-3, 14.0e-3], [22.0e-3, 18.0e-3]));
    h.run_steps(3);
    let on_td = on_screen(&h, [20.4, 16.3423]);
    click(&mut h, on_td);
    wait_for_route(&mut h);
    assert_eq!(h.state().profile_inputs().nets, ["/TD+", "/TD-"]);
    assert_has(&h, &["/TD+ / /TD-"]);
    assert!(h.state().levels.route.found().unwrap().route.stops().len() > 40);
}

/// The Structures level, once they are found.
fn structures_of<'a>(board: PcbBoard, view_mode: ViewMode) -> Page<'a> {
    let mut h = level_of(board, view_mode, "Structures");
    wait_for_structures(&mut h);
    h
}

fn wait_for_structures(h: &mut Page<'_>) {
    h.step();
    while h.state().levels.structures.found().is_none() {
        assert_eq!(h.state().levels.structures.error(), None);
        std::thread::sleep(std::time::Duration::from_millis(1));
        h.step();
    }
    h.run_steps(2);
}

/// From the list of a trace down to an antipad on the board.
#[test]
fn gpu_a_structure_says_what_it_was_made_from() {
    for view_mode in [ViewMode::View2d, ViewMode::View3d] {
        let mut h = structures_of(PcbBoard::demo_4layer_single_ended(), view_mode);
        assert_eq!(kittest::views_without_name(&h), []);
        let view = if view_mode == ViewMode::View2d { "Board in 2D" } else { "Board in 3D" };
        let text = kittest::description_of(&h, view);
        let expected = "The structures of SIG1, 22.53 mm long: 2 lines, 1 change of layer, 1 gap. 0 things in no structure";
        assert!(text.contains(expected), "{text}");
        assert_has(&h, &["Structures (4)", "3.02 to 5.02 mm · Gap in In1.Cu", "In No Structure (0)"]);
        h.get_by_label("12.83 to 14.53 mm · Via to B.Cu").click();
        h.run_steps(3);
        assert_has(&h, &[
            "Change of Layer",
            "Via · SIG1 · Ø0.30 mm",
            "In1.Cu · radius 0.55 mm",
            "In1.Cu to In2.Cu",
            "Return Vias",
            "GND · 0.85 mm away",
            "Plane · GND · In2.Cu",
            "SIG1 · F.Cu · 0.340 mm wide · 14 %",
        ]);
        h.get_by_label("In1.Cu · radius 0.55 mm").click();
        h.run_steps(3);
        assert_eq!(h.state().levels.level, Level::Elements);
        assert_has(&h, &["Opening", "Via · SIG1 · Ø0.30 mm"]);
    }
}

/// Ground vias that end at the first plane are named, but not as return vias.
#[test]
fn gpu_a_ground_via_that_is_not_used_says_so() {
    let mut board = PcbBoard::demo_4layer_single_ended();
    for hole in board.drills.iter_mut().filter(|hole| hole.net.as_deref() == Some("GND")) {
        hole.end_layer = 2;
    }
    let mut h = structures_of(board, ViewMode::View2d);
    h.get_by_label("12.83 to 14.53 mm · Via to B.Cu").click();
    h.run_steps(3);
    assert_has(&h, &["In1.Cu to In2.Cu", "Other Ground Vias", "GND · 0.85 mm away"]);
    assert!(h.query_by_label("Return Vias").is_none());
}

/// A click on the same segment is the line or the via, by which has that part of it.
#[test]
fn gpu_a_click_finds_the_structure_at_a_place() {
    let mut h = structures_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    for (at, title) in [([9.0, 2.0], "Line"), ([11.6, 2.0], "Change of Layer"), ([4.0, 1.4], "Gap"), ([12.0, 2.85], "Change of Layer")] {
        let pos = on_screen(&h, at);
        click(&mut h, pos);
        assert_has(&h, &[title, "From port 1"]);
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert_eq!(h.state().levels.structures.selected, None);
    }
    // The gap is behind the line
    let over = on_screen(&h, [4.0, 0.0]);
    click(&mut h, over);
    assert_has(&h, &["Line", "Width", "0.340 mm"]);
    click(&mut h, over);
    assert_has(&h, &["Gap", "Plane on", "In1.Cu"]);
}

/// What the impedance was solved without is in a list, with the reason, as long as it is of the settings of now.
#[test]
fn gpu_what_is_ignored_says_why() {
    let mut h = structures_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    assert_has(&h, &["Ignored (0)", "Everything is solved. Set Ignore below on the Impedance tab to leave out what hardly matters."]);
    h.state_mut().config.trace.tolerance = 0.01;
    h.run_steps(2);
    assert_has(&h, &["Calculate the impedance to see what it can do without."]);
    calculate(&mut h);
    h.run_steps(3);
    let row = "0.00 to 2.99 mm · GND on In2.Cu\nbehind the plane on In1.Cu, below 0.01 %";
    h.get_by_label(row).click();
    h.run_steps(3);
    assert_has(&h, &["Ignored", "Why", "behind the plane on In1.Cu, below 0.01 %", "GND on In2.Cu", "Layer"]);
    h.state_mut().config.trace.tolerance = 0.02;
    h.run_steps(2);
    assert_has(&h, &["Ignored (0)"]);
}

/// Between ports that were moved, and what is left over of a trace on a real board.
#[test]
fn gpu_what_no_structure_has_says_why() {
    let mut h = structures_of(PcbBoard::demo_4layer_single_ended(), ViewMode::View2d);
    h.state_mut().ports.set_range(Some([2.0e-3, 18.0e-3]));
    wait_for_structures(&mut h);
    assert_has(&h, &["In No Structure (2)", "Length", "17.70 mm"]);
    let cut_off = on_screen(&h, [1.0, 0.0]);
    click(&mut h, cut_off);
    assert_has(&h, &["In No Structure", "Why", "not between the ports"]);

    let mut h = structures_of(olimex(), ViewMode::View2d);
    assert_has(&h, &["/D+ / /D-", "In No Structure (2)"]);
    h.state_mut().focus = Some(([18.0e-3, 14.0e-3], [22.0e-3, 18.0e-3]));
    h.run_steps(3);
    let on_td = on_screen(&h, [20.4, 16.3423]);
    click(&mut h, on_td);
    wait_for_structures(&mut h);
    assert_eq!(h.state().profile_inputs().nets, ["/TD+", "/TD-"]);
    assert!(h.state().levels.structures.found().unwrap().structures.all.len() > 20);
}
