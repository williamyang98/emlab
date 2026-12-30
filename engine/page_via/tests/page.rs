//! The Via page as a user has it: 2.5D follows the design, 3D runs when asked to, and both show what they are of.
#![cfg(not(target_arch = "wasm32"))]

use std::time::{Duration, Instant};

use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use design_runs::Fit;
use page_via::{Tab, ViaPage, workbench_25d::FieldView};
use via_25d::{ViaField, ViaPartKind};
use via_design::{
    AntipadShape, FEED_WIDTH_TOLERANCE_OHMS, FeedEnd, TraceWidth, ViaConfig, ViaPreset, ViaSolver,
    preview3d::{self, Edited as _, Editing},
};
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
    harness_on(kittest::shared_render_state())
}

fn harness_on(rs: egui_wgpu::RenderState) -> Page {
    let rs_draw = rs.clone();
    let profiler = SharedProfiler::default();
    let mut page = ViaPage::new(&rs);
    page.set_profiler(profiler.clone());
    // The coarsest cells: these tests are about the page, not the numbers
    page.design_mut().resolution_m = ViaConfig::SWEEP_M[0];
    Harness::builder()
        .with_size([1440.0, 900.0])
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

const TABS: [&str; 6] = [
    "Calculator",
    "Optimiser",
    "Measurements",
    "2.5D Workbench",
    "3D Workbench",
    "Profiler",
];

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
    // With room for the tools of the 3D Workbench. In a narrower bar, some tabs are only icons
    h.set_size(egui::vec2(1700.0, 900.0));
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
    h.state_mut().page.design_mut().antipad_diameter_m = 1.2e-3;
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "3D outdated");
    assert!(h.query_by_label_contains("3D is of the design before: Da 1.00 → 1.20 mm").is_some());
    assert_eq!(h.query_all_by_label("—").count(), 0);

    click(&mut h, "Restore design");
    assert_eq!(*h.state().page.design(), solved);
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    // Going back by hand finds them too
    h.state_mut().page.design_mut().antipad_diameter_m = 1.2e-3;
    h.run_steps(2);
    assert_eq!(h.state().page.status(0.0).fdtd, Fit::Outdated);
    h.state_mut().page.design_mut().antipad_diameter_m = solved.antipad_diameter_m;
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");

    // 4. Both have the loss of the copper
    h.state_mut().page.design_mut().copper_roughness_m = Some(3e-6);
    h.run_steps(2);
    assert!(!h.state().page.is_25d_solved());
    wait_for_25d(&mut h);
    assert_eq!(h.state().page.status(0.0).fdtd, Fit::Outdated);
    assert!(h.query_by_label_contains("loss of the copper").is_some());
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
    let edit = |h: &mut Page, diameter_m: f64| {
        h.state_mut().page.show(Tab::Calculator);
        h.state_mut().page.design_mut().antipad_diameter_m = diameter_m;
        h.run_steps(2);
        h.state_mut().page.show(Tab::Workbench3d);
        h.run_steps(2);
        h.state().page.live_3d_design().unwrap().antipad_diameter_m
    };
    assert_eq!(edit(&mut h, 1.1e-3), 1.1e-3);
    assert_eq!(edit(&mut h, 1.2e-3), 1.2e-3);
    h.state_mut().page.run_3d();
    h.run_steps(2);
    assert_eq!(edit(&mut h, 1.0e-3), 1.2e-3, "the run goes on");
    assert!(h.query_by_label_contains("Fields of the design before: Da 1.20 → 1.00 mm").is_some());

    // An impossible design can't be started, and says why
    h.state_mut().page.show(Tab::Calculator);
    click(&mut h, "Cancel 3D");
    assert_eq!(h.state().page.going_3d(), None);
    h.state_mut().page.design_mut().antipad_diameter_m = 1.0;
    h.run_steps(30);
    assert_eq!(h.state().chip(), "Not possible");
    let status = h.state().page.status(h.state().now_s);
    assert_eq!((status.quick, status.fdtd), (Fit::Outdated, Fit::Missing));
    h.state_mut().page.run_3d();
    h.run_steps(2);
    assert_eq!(h.state().page.going_3d(), None);
}

fn is_optimising(s: &State) -> bool {
    s.page.optimiser_25d.is_running() || s.page.optimiser_3d.is_running()
}

/// One size at a time, beside its field. The runs are in the Optimiser, and the design takes the best.
#[test]
fn gpu_the_button_beside_a_size_tunes_it_and_says_how_it_ended() {
    let mut h = harness();
    wait_for_25d(&mut h);
    let first = h.state().page.design().clone();
    let tune = |h: &mut Page, label: &str| {
        h.run_steps(2);
        h.get_by_label(label).click();
        h.run_steps(2);
        step_until(h, "tuned", |s| !is_optimising(s));
        wait_for_25d(h);
    };
    tune(&mut h, "Tune Rc");
    assert_eq!(h.state().page.tab(), Tab::Calculator);
    assert!(!h.state().page.has_3d(), "2.5D needs nothing of 3D");
    let mut expected = first.clone();
    expected.return_vias.distance_m = h.state().page.design().return_vias.distance_m;
    assert!(expected.return_vias.distance_m < first.return_vias.distance_m);
    assert_eq!(*h.state().page.design(), expected, "the rest stays");
    h.get_by_label_contains("2.5D: Rc 1.00 mm → ");
    h.get_by_label_contains("Alone, it can't bring the via to 50 Ω: ");

    // The best run is the design now, so there is nothing else to look at
    h.state_mut().page.show(Tab::Measurements);
    h.run_steps(2);
    assert!(h.query_by_label("Back to the design").is_none());
    // Another one is shown in its place, also in the workbench, until the design is edited
    let look = |h: &mut Page| h.state_mut().page.optimiser_25d.runs.inspected = Some(0);
    look(&mut h);
    for tab in [Tab::Measurements, Tab::Workbench25d] {
        h.state_mut().page.show(tab);
        h.run_steps(2);
        assert!(h.query_by_label("2.5D optimiser run 1").is_some(), "{tab:?}");
        assert!(h.query_by_label_contains("Compared with the design: ").is_some(), "{tab:?}");
    }
    click(&mut h, "Back to the design");
    assert!(h.query_by_label("2.5D optimiser run 1").is_none());
    look(&mut h);
    h.state_mut().page.design_mut().drill_diameter_m *= 1.05;
    h.state_mut().page.show(Tab::Measurements);
    h.run_steps(2);
    assert!(h.query_by_label("2.5D optimiser run 1").is_none());
    h.state_mut().page.show(Tab::Calculator);
    h.run_steps(2);
    assert!(h.query_by_label_contains("Alone, it can't").is_none(), "it isn't about this design");
}

/// Short runs, as these tests are about the page.
fn harness_3d() -> Page {
    let mut h = harness();
    h.state_mut().page.design_mut().duration_s = 0.4e-9;
    // The loss of the copper makes these runs a quarter slower
    h.state_mut().page.design_mut().copper_roughness_m = None;
    h.state_mut().page.optimiser_solver = ViaSolver::Fdtd3d;
    wait_for_25d(&mut h);
    h
}

#[test]
fn gpu_the_optimiser_in_3d_goes_on_in_every_tab_until_it_is_reset() {
    let mut h = harness_3d();
    let first = h.state().page.design().clone();
    let optimiser = &mut h.state_mut().page.optimiser;
    (optimiser.max_runs, optimiser.confirm) = (3, false);
    let ctx = h.ctx.clone();
    h.state_mut().page.start_optimiser(&ctx);
    h.run_steps(2);
    assert_eq!(h.state().chip(), "Optimising in 3D");
    let runs = |s: &State| s.page.optimiser_3d.runs.points().len();

    // Paused in the workbench, it waits, also in other tabs
    h.state_mut().page.show(Tab::Workbench3d);
    click(&mut h, "Pause");
    assert_eq!(h.state().chip(), "3D optimiser paused");
    h.state_mut().page.show(Tab::Calculator);
    h.run_steps(30);
    assert_eq!(runs(h.state()), 0);
    click(&mut h, "Continue 3D");
    for (tab, count) in [(Tab::Calculator, 1), (Tab::Workbench3d, 2)] {
        h.state_mut().page.show(tab);
        step_until(&mut h, "at the next run", |s| runs(s) >= count || !is_optimising(s));
    }

    // Reset ends it, and keeps the design
    h.state_mut().page.show(Tab::Workbench3d);
    click(&mut h, "Reset");
    assert!(!is_optimising(h.state()) && h.state().page.going_3d().is_none());
    assert_eq!(*h.state().page.design(), first);
    // The design can be run again after it
    h.state_mut().page.design_mut().antipad_diameter_m = 1.2e-3;
    h.state_mut().page.run_3d();
    h.run_steps(2);
    assert!(h.state().page.going_3d().is_some_and(|going| !going.is_optimiser));
    assert_eq!(h.state().page.live_3d_design(), Some(h.state().page.design()));
}

#[test]
fn gpu_the_optimiser_in_3d_waits_for_its_result_to_be_applied() {
    let mut h = harness_3d();
    // High enough for all of the tab, as a click on what is scrolled out misses
    h.set_size(egui::vec2(1440.0, 1800.0));
    let first = h.state().page.design().clone();
    h.state_mut().page.show(Tab::Optimiser);
    let optimiser = &mut h.state_mut().page.optimiser;
    (optimiser.max_runs, optimiser.confirm) = (3, false);
    h.run_steps(2);
    // Its label has an icon before the word, and the titles around it have more words
    h.get_all_by_label_contains("Optimise")
        .find(|node| node.accesskit_node().label().is_some_and(|label| label.ends_with(" Optimise")))
        .expect("the button")
        .click();
    h.run_steps(3);
    assert!(is_optimising(h.state()));
    click(&mut h, "Cancel");
    assert!(!is_optimising(h.state()) && h.state().page.going_3d().is_none());

    let ctx = h.ctx.clone();
    h.state_mut().page.start_optimiser(&ctx);
    step_until(&mut h, "optimised", |s| !is_optimising(s));
    assert_eq!(*h.state().page.design(), first);
    let optimiser = &h.state().page.optimiser_3d.runs;
    assert_eq!(optimiser.points().len(), 4, "the original and three tuning runs");
    let best = optimiser.inspected_point().expect("the best is looked at").config.clone();
    assert_ne!(best, first);
    h.state_mut().page.show(Tab::Measurements);
    h.run_steps(2);
    h.get_by_label_contains("3D optimiser run ");
    h.state_mut().page.show(Tab::Workbench3d);
    h.run_steps(2);
    h.get_by_label_contains("The checks are of 3D optimiser run ");

    h.state_mut().page.show(Tab::Optimiser);
    for graph in ["S-parameters", "Score per Run", "TDR"] {
        h.run_steps(2);
        h.get_by_label(graph).click();
        h.run_steps(3);
    }
    assert!(h.query_by_label("vs best before").is_none(), "the details are there to be asked for");
    click(&mut h, "Detailed");
    for label in ["vs best before", "Port 2 Z", "Score", "Refine"] {
        assert!(h.query_by_label(label).is_some(), "no {label}");
    }
    click(&mut h, "Simple");
    click(&mut h, "1. Original");
    assert_eq!(h.state().page.optimiser_3d.runs.inspected, Some(0));
    click(&mut h, "Apply Best Design");
    assert_eq!(*h.state().page.design(), best);
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    h.state_mut().page.show(Tab::Workbench3d);
    h.run_steps(2);
    assert!(h.query_by_label_contains("The checks are of ").is_none(), "it is the design now");
    h.state_mut().page.show(Tab::Calculator);
    h.run_steps(2);
    h.get_by_label_contains("of the optimiser");
    // The original was simulated too, so another start doesn't run it again
    h.state_mut().page.show(Tab::Optimiser);
    click(&mut h, "Restore Original");
    assert_eq!(*h.state().page.design(), first);
    wait_for_25d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    h.state_mut().page.start_optimiser(&ctx);
    step_until(&mut h, "prepared", |s| !s.page.optimiser_3d.runs.is_starting());
    assert_eq!(h.state().page.optimiser_3d.runs.points().len(), 1);
    assert!(is_optimising(h.state()));
}

/// One form for both solvers: what is set in it stays, and each solver keeps its runs.
#[test]
fn gpu_the_optimiser_keeps_its_settings_and_the_runs_of_each_solver() {
    let choose = |h: &mut Page, solver| {
        h.run_steps(2);
        h.get_by_label(solver).click();
        h.run_steps(2);
    };
    let mut h = harness();
    // Tall enough for the buttons below the runs
    h.set_size(egui::vec2(1440.0, 2200.0));
    // A trace of the wrong width, which it corrects too
    h.state_mut().page.design_mut().trace_width = TraceWidth::FixedM(0.5e-3);
    wait_for_25d(&mut h);
    h.state_mut().page.show(Tab::Optimiser);
    click(&mut h, "Pad diameter Dp");
    choose(&mut h, "2.5D");
    assert!(h.query_by_label("Warm start").is_none(), "2.5D is what makes the first guess");
    let ctx = h.ctx.clone();
    h.state_mut().page.start_optimiser(&ctx);
    step_until(&mut h, "optimised", |s| !is_optimising(s));
    assert!(!h.state().page.has_3d(), "2.5D needs nothing of 3D");
    h.run_steps(2);
    h.get_by_label("4. Probe pad");
    let engine = h.state().page.optimiser_25d.runs.engine().unwrap();
    let (runs, best) = (engine.points().len(), engine.best().unwrap());
    assert!(best.metrics.score_ohms < 0.5 * engine.points()[0].metrics.score_ohms, "{:?}", best.metrics);
    let best = best.config.clone();

    choose(&mut h, "3D");
    h.get_by_label("Warm start");
    h.get_by_label("Probe pad");
    choose(&mut h, "2.5D");
    h.get_by_label(&format!("Optimiser ({runs})"));
    click(&mut h, "Apply Best Design");
    assert_eq!(*h.state().page.design(), best);
}

#[test]
fn gpu_trace_widths_are_solved_in_the_background() {
    let mut h = harness();
    // A target that no other test asks for, so nothing is cached yet
    let design = h.state_mut().page.design_mut();
    design.trace_width = TraceWidth::AutoTargetOhms(47.0);
    *design = design.clone().with_poured_feeds();
    assert!(design.solved_feed(FeedEnd::Entry).is_none());
    step_until(&mut h, "solved", |s| {
        let solved = |&end: &FeedEnd| matches!(s.page.design().solved_feed(end), Some(Ok(_)));
        FeedEnd::ALL.iter().all(solved)
    });
    let design = h.state().page.design();
    let entry = design.solved_feed(FeedEnd::Entry).unwrap().unwrap();
    assert!((entry.z_ohms - 47.0).abs() <= 2.0 * FEED_WIDTH_TOLERANCE_OHMS);
    assert_eq!(design.trace_width_at(FeedEnd::Entry).unwrap(), entry.width_m);
}

/// Pointing at a field marks its size in the preview, which stays as it is.
#[test]
fn gpu_pointing_at_a_field_marks_its_size_in_the_preview() {
    let mut h = harness();
    h.set_size(egui::vec2(1440.0, 1400.0));
    wait_for_25d(&mut h);
    let before = h.state().page.designer().preview3d.camera;
    let is_marked = |h: &Page| {
        let labels = h.state().page.designer().preview3d.drawn_labels();
        labels.iter().any(|label| label.starts_with("Dd 0."))
    };
    assert!(!is_marked(&h));
    h.get_by_label("Drill Ø, signal via").hover();
    h.run_steps(20);
    assert!(is_marked(&h));
    let designer = h.state().page.designer();
    assert_eq!((designer.spotlight.editing, designer.spotlight.pointed), (None, Some(Editing::DrillDiameter)));
    let after = designer.preview3d.camera;
    assert_eq!((after.yaw, after.pitch, after.zoom), (before.yaw, before.pitch, before.zoom));
    h.hover_at(egui::pos2(1.0, 1.0));
    h.run_steps(5);
    assert!(!is_marked(&h));
}

/// Dragging a field turns the preview to it, and letting go turns it back.
#[test]
fn gpu_dragging_a_field_puts_the_preview_on_it_and_back() {
    let mut h = harness();
    h.set_size(egui::vec2(1440.0, 1400.0));
    wait_for_25d(&mut h);
    let before = h.state().page.design().clone();
    let own = h.state().page.designer().preview3d.camera;
    for (title, editing) in [
        ("Height of L3", Editing::Dielectric { layer: 3 }),
        ("Drill Ø, signal via", Editing::DrillDiameter),
        ("Diameter, return vias", Editing::ReturnViaDiameter),
    ] {
        let at = h.get_by_label(title).rect().center();
        h.drag_at(at);
        h.run_steps(2);
        h.hover_at(at + egui::vec2(12.0, 0.0));
        // As long as the camera takes to turn
        h.run_steps(60);
        let designer = h.state().page.designer();
        assert_eq!(designer.spotlight.editing, Some(editing), "{title}");
        let (seen, view) = (designer.preview3d.camera, own.turned_to(editing.view()));
        assert_eq!((seen.yaw, seen.pitch), (view.yaw, view.pitch), "{title}");
        h.drop_at(at + egui::vec2(12.0, 0.0));
        h.run_steps(60);
        let designer = h.state().page.designer();
        assert_eq!(designer.spotlight.editing, None, "{title}");
        let back = designer.preview3d.camera;
        assert_eq!((back.yaw, back.pitch), (own.yaw, own.pitch), "{title}");
    }
    assert_ne!(*h.state().page.design(), before, "the drags changed the design");
}

/// The preset picker draws each preset in 3D, once, and starts the design from the one clicked.
#[test]
fn gpu_the_preset_picker_draws_every_preset_and_applies_the_one_clicked() {
    let rs = kittest::shared_render_state();
    let mut h = harness_on(rs.clone());
    h.run_steps(2);
    let presets = ViaConfig::presets();
    let design = h.state().page.design();
    let is_first = |preset: &ViaConfig| *design == ViaConfig { resolution_m: design.resolution_m, ..preset.clone() };
    let (first, _) = presets.iter().find(|(_, preset)| is_first(preset)).expect("the page starts with a preset");
    assert_eq!(h.get_by_label("Setup").value().as_deref(), Some(*first));
    h.get_by_label("Setup").click();
    h.run_steps(3);
    h.render().unwrap();
    let tiles = &h.state().page.designer().preset_tiles;
    assert_eq!(tiles.len(), presets.len(), "a picture per preset");
    for (tile, (name, _)) in tiles.iter().zip(&presets) {
        assert_eq!(preview3d::render_count(&rs, tile.id()), Some(1), "{name}");
        assert!(tile.preview().is_ok(), "{name}");
    }
    // Drawn again, unchanged: not rendered again
    h.run_steps(2);
    h.render().unwrap();
    let id = h.state().page.designer().preset_tiles[1].id();
    assert_eq!(preview3d::render_count(&rs, id), Some(1));

    let (name, preset) = &presets[5];
    h.get_by_label(name).click();
    h.run_steps(3);
    let design = h.state().page.design();
    assert_eq!(*design, ViaConfig { resolution_m: design.resolution_m, ..preset.clone() });
    // The picker closed, and its button names the preset now in use
    assert_eq!(h.get_by_label("Setup").value().as_deref(), Some(*name));
}

#[test]
fn gpu_the_tdr_stays_in_view_with_geometry_below_it() {
    let mut h = harness();
    wait_for_25d(&mut h);
    for size in [egui::vec2(1440.0, 900.0), egui::vec2(1280.0, 720.0)] {
        h.set_size(size);
        h.run_steps(3);
        // The title. The plot has the same name
        let tdr = h.get_by_role_and_label(egui::accesskit::Role::Label, "TDR").rect().bottom();
        // The panel after the plot starts at the lower edge of the window or above it, and is open
        let after = h.get_by_label("Geometry").rect().top();
        assert!(tdr + 130.0 < after && after < size.y + 10.0, "{size}: TDR to {tdr}, Geometry from {after}");
        assert!(h.query_by_label("Via Type").is_some(), "{size}");
    }

    // The legend has what is in the plot
    assert!(h.query_by_label("Target 50 Ω").is_some());
    h.state_mut().page.run_3d();
    step_until(&mut h, "done in 3D", |s| s.page.going_3d().is_none());
    // In the table and in the legend
    assert_eq!(h.query_all_by_label("3D").count(), 2);
    h.state_mut().page.design_mut().antipad_diameter_m = 1.2e-3;
    wait_for_25d(&mut h);
    assert!(h.query_by_label("3D, old design").is_some());
}

/// Clicks every part of the circuit. Each opens the field that its value is from, and marks its heights there.
#[test]
fn gpu_each_part_of_the_circuit_shows_its_field_and_working() {
    let mut h = harness();
    h.set_size(egui::vec2(1800.0, 1000.0));
    h.state_mut().page.show(Tab::Workbench25d);
    for preset in ViaPreset::ALL {
        *h.state_mut().page.design_mut() = ViaConfig::from_preset(preset);
        wait_for_25d(&mut h);
        let results = via_25d::run_sync(h.state().page.design_25d()).unwrap();
        let via = &results.config.via;
        for part in results.circuit() {
            let title = part.title(via);
            click(&mut h, &format!("{title} · "));
            step_until(&mut h, "showing the field", |s| s.page.workbench_25d().is_shown());
            let what = format!("{preset:?} {title}");
            let workbench = h.state().page.workbench_25d();
            let (view, heights) = (workbench.view(), workbench.marked_heights());
            match (&part.kind, part.field()) {
                (ViaPartKind::Trace { end, .. }, _) => assert_eq!((view, heights), (FieldView::Trace(*end), None), "{what}"),
                (_, Some(ViaField::Side)) => assert_eq!((view, heights), (FieldView::Side, part.z_m), "{what}"),
                (_, Some(_)) => assert_eq!((view, heights), (FieldView::Core, None), "{what}"),
                (_, None) => assert_eq!(heights, None, "{what}"),
            }
            assert!(h.query_by_label("In the circuit").is_some(), "{what}");
            for (name, value) in results.working(&part, pcb_stackup::LengthUnit::Mm).inputs {
                assert!(h.query_all_by_label(&name).next().is_some(), "{what}: {name}");
                assert!(h.query_all_by_label(&value).next().is_some(), "{what}: {value}");
            }
        }
    }
}

#[test]
fn gpu_only_a_pair_with_a_slot_has_the_view_of_its_antipad() {
    let mut h = harness();
    h.state_mut().page.show(Tab::Workbench25d);
    *h.state_mut().page.design_mut() = ViaConfig::from_preset(ViaPreset::FourLayerDifferential);
    wait_for_25d(&mut h);
    assert!(h.query_by_label("Core").is_some() && h.query_by_label("Antipad").is_none());

    h.state_mut().page.design_mut().edit_layer(4, |own| own.antipad_shape = Some(AntipadShape::Slot));
    wait_for_25d(&mut h);
    click(&mut h, "Antipad");
    assert_eq!(h.state().page.workbench_25d().view(), FieldView::Antipad);

    // Without the slot, there is another field in its place
    h.state_mut().page.design_mut().clear_slots();
    wait_for_25d(&mut h);
    h.run_steps(2);
    assert_eq!(h.state().page.workbench_25d().view(), FieldView::Side);
    assert!(h.query_by_label("Antipad").is_none());
}

#[test]
fn gpu_the_circuit_follows_the_keys_and_says_what_moves_a_part() {
    let mut h = harness();
    h.state_mut().page.show(Tab::Workbench25d);
    wait_for_25d(&mut h);
    let press = |h: &mut Page, key| {
        h.key_press(key);
        h.run_steps(3);
    };
    assert!(h.query_by_label_contains("Click a part of the circuit").is_some());
    press(&mut h, egui::Key::ArrowRight);
    press(&mut h, egui::Key::ArrowRight);
    let started = Instant::now();
    while h.query_by_label("Dp  Pad diameter").is_none() {
        assert!(started.elapsed() < Duration::from_secs(60), "the sizes are never measured");
        h.step();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(h.query_by_label_contains("at the start of the via").is_some(), "that is where the first pad shows");
    // A tab leaves the part selected, but its heights are only in the field from the side
    let marked = |h: &Page| h.state().page.workbench_25d().marked_heights();
    assert!(marked(&h).is_some());
    h.get_by_label("Core").click();
    h.run_steps(3);
    assert_eq!((h.state().page.workbench_25d().view(), marked(&h)), (FieldView::Core, None));
    assert!(h.query_by_label("In the circuit").is_some());
    press(&mut h, egui::Key::Escape);
    assert!(h.query_by_label("In the circuit").is_none());
}

#[test]
fn gpu_a_copied_tdr_has_its_sections_and_what_it_is_of() {
    let mut h = harness();
    wait_for_25d(&mut h);
    h.state_mut().page.show(Tab::Measurements);
    click(&mut h, "Copy data");
    h.get_by_label("Copy as text").click();
    h.step();
    let commands = &h.output().platform_output.commands;
    let [egui::OutputCommand::CopyText(text)] = &commands[..] else { panic!("{commands:?}") };
    for part in [
        "2.5D: 2D cuts",
        "\nDrill: through-hole",
        "\nTarget\ty\t50\n",
        "\n2.5D\tVia core\t",
        "\nIdeal sections\t",
    ] {
        assert!(text.contains(part), "{part} in {text}");
    }
    assert!(!text.contains("Mesh Density"), "2.5D has none: {text}");
}

#[test]
fn gpu_every_view_has_a_name_and_says_what_it_shows() {
    let mut h = harness();
    wait_for_25d(&mut h);
    for tab in Tab::ALL {
        h.state_mut().page.show(tab);
        h.run_steps(3);
        assert_eq!(kittest::views_without_name(&h), [], "{tab:?}");
    }
    h.state_mut().page.show(Tab::Calculator);
    h.run_steps(3);
    let preview = kittest::description_of(&h, "Design preview");
    for part in ["View: Iso", "Sizes: ", "Labels: "] {
        assert!(preview.contains(part), "{part} in {preview}");
    }
    h.state_mut().page.show(Tab::Workbench25d);
    h.run_steps(3);
    let field = kittest::description_of(&h, "Cross-section");
    assert!(field.contains("cells") && field.contains("Mesh"), "{field}");
}
