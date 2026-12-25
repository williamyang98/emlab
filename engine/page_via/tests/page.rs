//! The Via page as a user has it: 2.5D follows the design, 3D runs when asked to, and both show what they are of.
#![cfg(not(target_arch = "wasm32"))]

use std::time::{Duration, Instant};

use egui_kittest::{Harness, kittest::Queryable as _};
use page_via::{Tab, ViaPage, status::Fit};
use via_design::ViaConfig;
use visualiser_ui::{kittest, profiler_panel::SharedProfiler, ui::theme};

struct State {
    page: ViaPage,
    profiler: SharedProfiler,
    now_s: f64,
}

impl State {
    fn chip(&self) -> String {
        self.page.status(self.now_s).chip().1
    }
}

type Page = Harness<'static, State>;

fn harness() -> Page {
    let rs = kittest::shared_render_state();
    let rs_draw = rs.clone();
    let profiler = SharedProfiler::default();
    let mut page = ViaPage::new(&rs);
    page.set_profiler(profiler.clone());
    // The coarsest cells: these tests are about the page, not the numbers
    page.design_mut().resolution_m = ViaConfig::SWEEP_M[0];
    Harness::builder()
        .with_size([1440.0, 900.0])
        // The fields of the shared designer have no names yet
        .with_accessibility_check(false)
        .with_step_dt(1.0 / 60.0)
        .with_context_setup(theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui_state(
            move |ui, state: &mut State| {
                state.profiler.collect();
                state.now_s = ui.input(|i| i.time);
                state.page.ui(ui, Some(&rs_draw));
            },
            State { page, profiler, now_s: 0.0 },
        )
}

fn step_until(h: &mut Page, what: &str, is_done: impl Fn(&State) -> bool) {
    let started = Instant::now();
    while !is_done(h.state()) {
        assert!(started.elapsed() < Duration::from_secs(60), "still not {what}: {}", h.state().chip());
        h.step();
        std::thread::sleep(Duration::from_millis(1));
    }
    h.run_steps(3);
}

fn wait_for_25d(h: &mut Page) {
    h.step();
    step_until(h, "solved in 2.5D", |s| s.page.is_25d_solved());
}

fn click(h: &mut Page, label: &str) {
    h.run_steps(2);
    h.get_by_label_contains(label).click();
    h.run_steps(3);
}

const TABS: [&str; 5] = ["Calculator", "Measurements", "2.5D Workbench", "3D Workbench", "Profiler"];

/// The left edges of the tabs in the bar at the top.
fn tab_places(h: &Page) -> Vec<f32> {
    let place = |title: &str| {
        let mut tabs = h.query_all_by_label_contains(title).filter(|node| node.rect().top() < 36.0);
        tabs.next().expect(title).rect().left()
    };
    TABS.map(place).to_vec()
}

#[test]
fn gpu_the_tabs_stay_where_they_are_in_every_part() {
    let mut h = harness();
    h.run_steps(3);
    let places = tab_places(&h);
    assert!(places.is_sorted(), "{places:?}");
    for tab in Tab::ALL {
        h.state_mut().page.show(tab);
        h.run_steps(3);
        assert_eq!(tab_places(&h), places, "{tab:?}");
    }
    // Back with a click, from the tab with a shell of its own
    click(&mut h, "Measurements");
    assert_eq!(h.state().page.tab(), Tab::Measurements);
}

#[test]
fn gpu_both_solvers_run_from_one_design_and_say_what_they_are_of() {
    let mut h = harness();

    // 1. 3D hasn't run
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "2.5D only");
    assert!(!h.state().page.has_3d(), "nothing is made for 3D before it is needed");
    let dashes = h.query_all_by_label("—").count();
    assert_eq!(dashes, 5, "one for each row of 3D");

    // 2. 3D is running, whichever tab shows
    click(&mut h, "Run 3D");
    assert!(h.state().chip().starts_with("3D: "), "{}", h.state().chip());
    // Not in every frame, as a run also waits for its samples to be read back
    let goes_on = |h: &mut Page, tab: &str| {
        let fraction = |s: &State| s.page.going_3d().expect("it is going").fraction;
        let before = fraction(h.state());
        step_until(h, tab, |s| fraction(s) > before);
    };
    for tab in [Tab::Measurements, Tab::Workbench25d, Tab::Workbench3d, Tab::Calculator] {
        h.state_mut().page.show(tab);
        goes_on(&mut h, &format!("{tab:?}"));
    }
    h.state_mut().profiler.show(true);
    goes_on(&mut h, "the profiler");
    h.state_mut().profiler.show(false);
    h.state_mut().page.show(Tab::Measurements);
    step_until(&mut h, "done in 3D", |s| s.page.going_3d().is_none());
    assert_eq!(h.state().chip(), "Both up to date");
    h.state_mut().page.show(Tab::Calculator);
    h.run_steps(3);
    assert_eq!(h.query_all_by_label("—").count(), 0);

    // 3. The design is changed: 2.5D follows, and the old 3D numbers stay
    let solved = h.state().page.design().clone();
    h.state_mut().page.design_mut().antipad_radius_m = 0.6e-3;
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "3D outdated");
    assert!(h.query_by_label_contains("3D is of the design before: Ra 0.50 → 0.60 mm").is_some());
    assert_eq!(h.query_all_by_label("—").count(), 0);

    click(&mut h, "Restore design");
    assert_eq!(*h.state().page.design(), solved);
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    // Going back by hand finds them too
    h.state_mut().page.design_mut().antipad_radius_m = 0.6e-3;
    h.run_steps(2);
    assert_eq!(h.state().page.status(0.0).fdtd, Fit::Outdated);
    h.state_mut().page.design_mut().antipad_radius_m = solved.antipad_radius_m;
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
}

#[test]
fn gpu_each_solver_has_its_own_settings() {
    let mut h = harness();
    wait_for_25d(&mut h);
    // Cells of 3D don't make 2.5D solve again
    h.state_mut().page.design_mut().board_width_m += 1e-3;
    h.run_steps(2);
    assert!(h.state().page.is_25d_solved());
}

#[test]
fn gpu_the_3d_workbench_shows_the_design_until_there_is_a_run() {
    let mut h = harness();
    wait_for_25d(&mut h);
    let edit = |h: &mut Page, radius_m: f64| {
        h.state_mut().page.show(Tab::Calculator);
        h.state_mut().page.design_mut().antipad_radius_m = radius_m;
        h.run_steps(2);
        h.state_mut().page.show(Tab::Workbench3d);
        h.run_steps(2);
        h.state().page.live_3d_design().unwrap().antipad_radius_m
    };
    assert_eq!(edit(&mut h, 0.55e-3), 0.55e-3);
    assert_eq!(edit(&mut h, 0.6e-3), 0.6e-3);
    h.state_mut().page.run_3d();
    h.run_steps(2);
    assert_eq!(edit(&mut h, 0.5e-3), 0.6e-3, "the run goes on");
    assert!(h.query_by_label_contains("Fields of the design before: Ra 0.60 → 0.50 mm").is_some());

    // An impossible design can't be started, and says why
    h.state_mut().page.show(Tab::Calculator);
    click(&mut h, "Cancel 3D");
    assert_eq!(h.state().page.going_3d(), None);
    h.state_mut().page.design_mut().antipad_radius_m = 1.0;
    h.run_steps(30);
    assert_eq!(h.state().chip(), "Not possible");
    let status = h.state().page.status(h.state().now_s);
    assert_eq!((status.cuts, status.fdtd), (Fit::Outdated, Fit::Missing));
    h.state_mut().page.run_3d();
    h.run_steps(2);
    assert_eq!(h.state().page.going_3d(), None);
}
