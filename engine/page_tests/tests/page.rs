//! The Tests page as a user has it: run tests from the summary, look at them, and open one.
#![cfg(not(target_arch = "wasm32"))]

use std::time::{Duration, Instant};

use egui_kittest::{Harness, kittest::Queryable as _};
use page_tests::{Part, TestsPage, rows::Verdict};
use test_catalog::TestId;
use visualiser_ui::{kittest, profiler_panel::SharedProfiler, ui::theme};

struct State {
    page: TestsPage,
    profiler: SharedProfiler,
}

fn harness() -> Harness<'static, State> {
    let rs = kittest::shared_render_state();
    let rs_draw = rs.clone();
    let profiler = SharedProfiler::default();
    let mut page = TestsPage::new(&rs, &egui::Context::default());
    page.set_profiler(profiler.clone());
    Harness::builder()
        .with_size([1440.0, 860.0])
        .with_step_dt(1.0 / 60.0)
        .with_context_setup(theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui_state(
            move |ui, state: &mut State| {
                state.profiler.collect();
                state.page.poll(ui.ctx());
                state.page.ui(ui, Some(&rs_draw));
            },
            State { page, profiler },
        )
}

fn run_to_end(h: &mut Harness<'static, State>) {
    let started = Instant::now();
    while h.state().page.is_running() {
        assert!(started.elapsed() < Duration::from_secs(60), "the tests are stuck");
        h.step();
        std::thread::sleep(Duration::from_millis(1));
    }
    h.run_steps(15);
}

fn id(slug: &str) -> TestId {
    TestId::from_slug(slug).unwrap()
}

const TABS: [&str; 6] = ["Summary", "3D FDTD", "3D Workbench", "2D", "2D Workbench", "Profiler"];

/// The left edges of the tabs in the bar at the top.
fn tab_places(h: &Harness<'static, State>) -> Vec<f32> {
    let place = |title: &str| {
        let in_bar = |rect: egui::Rect| rect.top() < 36.0;
        let tabs = h.query_all_by_label_contains(title).filter(|node| in_bar(node.rect()));
        // "2D" is in "2D Workbench" too
        tabs.min_by(|a, b| a.rect().width().total_cmp(&b.rect().width())).expect(title).rect().left()
    };
    TABS.map(place).to_vec()
}

#[test]
fn gpu_the_tabs_stay_where_they_are_in_every_part() {
    let mut h = harness();
    h.run_steps(3);
    let places = tab_places(&h);
    assert!(places.is_sorted(), "{places:?}");
    for part in Part::ALL {
        h.state_mut().page.show(part);
        h.run_steps(3);
        assert_eq!(tab_places(&h), places, "{part:?}");
    }
    // Back with a click, from a page with a shell of its own
    h.get_all_by_label_contains("Summary").next().unwrap().click();
    h.run_steps(3);
    assert_eq!(h.state().page.part(), Part::Summary);
}

#[test]
fn gpu_tests_run_from_the_summary_and_show_on_their_own_page() {
    let mut h = harness();
    let tests = ["lumped/rc_step", "analytical/parallel_plate", "pool_via/four_layer"].map(id);
    h.state_mut().page.run(tests);
    h.step();
    assert!(h.state().page.is_running());
    run_to_end(&mut h);

    for row in h.state().page.rows() {
        let expected = if tests.contains(&row.id) { Verdict::Passed } else { Verdict::NotRun };
        assert_eq!(row.verdict, expected, "{}", row.id.slug());
        assert_eq!(row.time_s().is_some(), tests.contains(&row.id));
    }

    // The page of the 3D tests is made after the run, and has the result
    h.state_mut().page.show(Part::Fdtd3d { is_workbench: false });
    h.run_steps(3);
    assert!(h.query_by_label_contains("PASS: 1").is_some());

    let ctx = h.ctx.clone();
    h.state_mut().page.open(tests[1], &ctx);
    h.run_steps(3);
    assert_eq!(h.state().page.part(), Part::Electrostatic2d { is_workbench: false });

    // One that runs on its own page counts in the summary, but its time is not that of the test alone
    let on_page = id("analytical/coax_cartesian");
    h.state_mut().page.open(on_page, &ctx);
    let verdict = |h: &Harness<'static, State>| {
        let rows = h.state().page.rows();
        let row = rows.iter().find(|row| row.id == on_page).unwrap();
        (row.verdict, row.time_s())
    };
    let started = Instant::now();
    while verdict(&h).0 == Verdict::NotRun {
        assert!(started.elapsed() < Duration::from_secs(20), "the page is stuck");
        h.step();
    }
    assert_eq!(verdict(&h), (Verdict::Passed, None));
}

#[test]
fn gpu_a_search_and_a_click_choose_what_runs() {
    let mut h = harness();
    h.run_steps(3);
    assert!(h.query_by_label_contains("Run all (").is_some());
    h.get_by_role(egui::accesskit::Role::TextInput).focus();
    h.run_steps(2);
    h.get_by_role(egui::accesskit::Role::TextInput).type_text("lumped/r");
    h.run_steps(3);
    h.get_by_label_contains("Run shown (").click();
    h.run_steps(3);
    run_to_end(&mut h);
    let ran: Vec<_> = h.state().page.rows().iter().filter(|row| row.result.is_some()).map(|row| row.id).collect();
    assert!(ran == [id("lumped/rc_step")], "{ran:?}");
}

#[test]
fn gpu_the_details_have_the_curves_of_a_test_without_a_page() {
    let mut h = harness();
    let pair = id("trace_3d/pair_over_gap");
    h.state_mut().page.run([pair]);
    run_to_end(&mut h);
    h.get_by_role(egui::accesskit::Role::TextInput).focus();
    h.run_steps(2);
    h.get_by_role(egui::accesskit::Role::TextInput).type_text("pair_over_gap");
    h.run_steps(3);
    assert!(h.query_by_label("TDR").is_none());
    h.get_by_label(pair.title()).click();
    h.run_steps(3);
    assert!(h.query_by_label("Largest TDR difference").is_some());
    assert!(h.query_by_role_and_label(egui::accesskit::Role::Image, "TDR").is_some());
    assert!(h.query_by_label_contains("Show fields").is_none());
}

#[test]
fn gpu_every_view_has_a_name() {
    let mut h = harness();
    for part in Part::ALL {
        h.state_mut().page.show(part);
        h.run_steps(5);
        assert_eq!(kittest::views_without_name(&h), [], "{part:?}");
    }
    h.state_mut().page.show(Part::Fdtd3d { is_workbench: true });
    h.run_steps(5);
    let scene = kittest::description_of(&h, "3D scene");
    assert!(scene.starts_with("View: Iso. ") && scene.contains("Analytical Geometry"), "{scene}");
    assert!(!scene.contains("Lobe"), "there is none to see: {scene}");
}
