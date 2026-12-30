//! The Transmission Line page as a user has it: 2D follows the design, 3D runs when asked to, and both show what they
//! are of.
#![cfg(not(target_arch = "wasm32"))]

use std::time::{Duration, Instant};

use design_runs::Fit;
use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use line_design::{Broadside, CoplanarGuard, GuardStitchingVias, HatchAngle, LineConfig, LineTopology, PlaneHatch};
use page_line::{LinePage, MeasurementsView, Tab};
use rf_math::{LineParam, LineTarget};
use transmission_line_2d::Line2d;
use visualiser_ui::{kittest, profiler_panel::SharedProfiler, ui::theme};

struct State {
    page: LinePage,
    profiler: SharedProfiler,
    now_s: f64,
}

impl State {
    fn chip(&self) -> String {
        self.page.status(self.now_s).chip().1
    }
}

type Page = Harness<'static, State>;

/// A line with few cells: these tests are about the page, not the numbers.
fn coarse(topology: LineTopology) -> LineConfig {
    let mut line = LineConfig { topology, ..LineConfig::default() };
    line.stackup.set_all_copper_thickness_m(0.0);
    line.settings_2d.resolution_m = 0.1e-3;
    line.settings_3d.resolution_m = 0.4e-3;
    line
}

fn single() -> LineConfig {
    coarse(LineTopology::SingleEnded { width_m: 1.6e-3 })
}

fn harness(line: LineConfig) -> Page {
    let rs = kittest::shared_render_state();
    let rs_draw = rs.clone();
    let profiler = SharedProfiler::default();
    let mut page = LinePage::new(&rs);
    page.set_profiler(profiler.clone());
    *page.design_mut() = line;
    Harness::builder()
        .with_size([1440.0, 1000.0])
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

fn wait_for_2d(h: &mut Page) {
    h.step();
    step_until(h, "solved in 2D", |s| s.page.is_2d_solved());
}

fn run_3d(h: &mut Page) {
    click(h, "Run 3D");
    assert!(h.state().chip().starts_with("3D: "), "{}", h.state().chip());
    step_until(h, "done in 3D", |s| s.page.going_3d().is_none());
}

fn click(h: &mut Page, label: &str) {
    h.run_steps(2);
    h.get_by_label_contains(label).click();
    h.run_steps(3);
}

fn dashes(h: &Page) -> usize {
    h.query_all_by_label("—").count()
}

fn set_width(h: &mut Page, width_m: f64) {
    h.state_mut().page.design_mut().set_param(LineParam::TraceWidth, width_m);
}

#[test]
fn gpu_a_hatched_plane_is_solved_in_2d_and_3d() {
    let mut h = harness(LineConfig { copper_roughness_m: Some(0.0), ..single() });
    wait_for_2d(&mut h);
    let hatch = PlaneHatch { bar_m: 1.2e-3, gap_m: 1.2e-3, angle: HatchAngle::Straight, shift_m: 0.0 };
    h.state_mut().page.design_mut().hatch_below = Some(hatch);
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "2D only");
    h.get_by_label_contains("the hatch is much finer than the wave");
    // That of the copper, and with it the total, as this copper has no thickness
    assert_eq!(h.query_all_by_label("n/a").count(), 2);
    h.get_by_label_contains("only knows the loss of the copper if all of it has a thickness");
    h.state_mut().page.design_mut().stackup.set_all_copper_thickness_m(0.1e-3);
    wait_for_2d(&mut h);
    assert_eq!(h.query_all_by_label("n/a").count(), 0);
    h.state_mut().page.design_mut().stackup.set_all_copper_thickness_m(0.0);
    wait_for_2d(&mut h);
    h.state_mut().page.show(Tab::Calculator);
    h.run_steps(3);

    // A size can be found for it too, and is another one than over solid copper
    h.get_by_label("Find W").click();
    h.run_steps(2);
    assert!(h.state().page.searched().is_some());
    step_until(&mut h, "a width", |s| s.page.searched().is_none() && s.page.is_2d_solved());
    let width_m = h.state().page.design().trace_bottom_width_m();
    let z0 = |hatch_below| {
        let line = LineConfig { hatch_below, ..h.state().page.design().clone() };
        Line2d(line).solve().unwrap().modes().single.unwrap().z0_ohms
    };
    assert!((z0(Some(hatch)) - 50.0).abs() < 0.2 && z0(None) < 48.5, "{width_m}: {}, {}", z0(Some(hatch)), z0(None));

    run_3d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    assert_eq!(dashes(&h), 0);
    h.state_mut().page.design_mut().hatch_below = None;
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "3D outdated");
    h.get_by_label_contains("hatched planes");
}

#[test]
fn gpu_the_2d_workbench_shows_a_hatched_plane_from_above() {
    let mut h = harness(single());
    h.state_mut().page.show(Tab::Workbench2d);
    wait_for_2d(&mut h);
    h.get_by_label("The line is taken as endless, so every cut is the same");
    assert!(h.query_by_label("Hatched Planes").is_none());

    h.state_mut().page.design_mut().hatch_below = Some(PlaneHatch::default());
    wait_for_2d(&mut h);
    h.get_by_label("Hatched Planes");
    h.get_by_label("Solid planes");
    // Each step goes to the view that explains it
    click(&mut h, "Capacitance ×");
    assert!(kittest::description_of(&h, "Hatch from above").starts_with("Charge on "));
    h.get_by_label("Rounds of the solver");
    h.get_by_label("Solid").click();
    h.run_steps(2);
    click(&mut h, "Voltage error");
    assert!(kittest::description_of(&h, "Hatch from above").starts_with("Voltage error on "));
    h.key_press(egui::Key::ArrowRight);
    h.run_steps(3);
    assert!(kittest::description_of(&h, "Hatch from above").starts_with("Current on "));
    h.get_by_label("Rounds of the solver");
    // Only what is solved, until copies of it are asked for
    assert!(kittest::description_of(&h, "Hatch from above").contains("One period of the hatch"));
    h.get_by_label("Repeat along the line").click();
    h.run_steps(3);
    assert!(kittest::description_of(&h, "Hatch from above").contains("Many periods of the hatch"));
    h.key_press(egui::Key::ArrowRight);
    h.run_steps(3);
    assert!(kittest::description_of(&h, "Hatch from above").starts_with("Copper on "));
    assert!(h.query_by_label("Rounds of the solver").is_none() && h.query_by_label("Even").is_none());

    // A pair has two modes, and the line can lose its hatch while it shows
    let topology = LineTopology::DifferentialPair { width_m: 1.6e-3, gap_m: 0.8e-3 };
    *h.state_mut().page.design_mut() = LineConfig { hatch_below: Some(PlaneHatch::default()), ..coarse(topology) };
    wait_for_2d(&mut h);
    click(&mut h, "Capacitance ×");
    h.get_by_label("Odd mode");
    // Both modes are in the results, so this solves nothing
    h.get_by_label("Even").click();
    h.run_steps(2);
    h.get_by_label("Even mode");
    assert!(h.state().page.is_2d_solved());
    h.state_mut().page.design_mut().hatch_below = None;
    wait_for_2d(&mut h);
    h.get_by_label("The line is taken as endless, so every cut is the same");
}

#[test]
fn gpu_one_design_gives_both_results_and_they_say_what_they_are_of() {
    let mut h = harness(single());
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "2D only");
    assert!(!h.state().page.has_3d(), "nothing is made for 3D before it is needed");
    assert_eq!(dashes(&h), 8, "one for each row of 3D");

    // It goes on whichever tab shows. Not in every frame, as a run also waits for its samples to be read back
    click(&mut h, "Run 3D");
    let fraction = |s: &State| s.page.going_3d().map_or(1.0, |going| going.fraction);
    for tab in [Tab::Measurements, Tab::Workbench2d, Tab::Workbench3d, Tab::Calculator] {
        h.state_mut().page.show(tab);
        let before = fraction(h.state());
        step_until(&mut h, &format!("going on in {tab:?}"), |s| fraction(s) > before || before == 1.0);
    }
    step_until(&mut h, "done in 3D", |s| s.page.going_3d().is_none());
    assert_eq!(h.state().chip(), "Both up to date");
    assert_eq!(dashes(&h), 0);

    // 2D follows an edit, and the old numbers of 3D stay
    let solved = h.state().page.design().clone();
    set_width(&mut h, 2.0e-3);
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "3D outdated");
    h.get_by_label_contains("3D is of the design before: W 1.60 → 2.00 mm");
    click(&mut h, "Restore design");
    assert_eq!(*h.state().page.design(), solved);
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");

    // Each solver has its own cells
    h.state_mut().page.design_mut().settings_2d.max_ratio = 1.4;
    assert!(!h.state().page.is_2d_solved());
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    h.state_mut().page.design_mut().settings_3d.resolution_m = 0.3e-3;
    h.run_steps(2);
    assert!(h.state().page.is_2d_solved());
    assert_eq!(h.state().chip(), "3D outdated");
}

#[test]
fn gpu_a_line_that_3d_cant_do_says_why_and_still_has_2d() {
    let mut line = single();
    line.enable_broadside().unwrap();
    line.broadside = Some(Broadside { offset_m: 0.4e-3 });
    let mut h = harness(line);
    wait_for_2d(&mut h);
    assert_eq!(h.state().chip(), "2D only");
    h.get_by_label_contains("Not in 3D: 3D needs broadside traces right above each other");
    assert!(h.get_by_label_contains("Run 3D").accesskit_node().is_disabled());
    assert!(dashes(&h) > 0);
    assert!(h.query_by_label_contains("Zdiff (Ω)").is_some());

    // Neither does the 3D Workbench, until the line is another one
    h.state_mut().page.show(Tab::Workbench3d);
    h.run_steps(2);
    h.get_by_label("Try again");
    h.state_mut().page.show(Tab::Calculator);
    h.state_mut().page.design_mut().broadside = Some(Broadside::default());
    h.run_steps(2);
    assert!(h.query_by_label_contains("Not in 3D").is_none());
    assert!(!h.get_by_label_contains("Run 3D").accesskit_node().is_disabled());
}

#[test]
fn gpu_a_pair_has_all_its_modes_in_both_solvers() {
    let mut h = harness(coarse(LineTopology::DifferentialPair { width_m: 1.2e-3, gap_m: 0.8e-3 }));
    wait_for_2d(&mut h);
    run_3d(&mut h);
    assert_eq!(h.state().chip(), "Both up to date");
    assert_eq!((dashes(&h), h.query_all_by_label("n/a").count()), (0, 0));
    for label in ["Zdiff (Ω)", "Zcommon (Ω)", "Zeven (Ω)", "Zodd (Ω)", "Coupling (%)", "Odd εr", "Even C (pF/cm)"] {
        h.get_by_label(label);
    }

    // Another kind of line has no numbers in common with the old results of 2D
    h.state_mut().page.design_mut().topology = LineTopology::SingleEnded { width_m: 1.6e-3 };
    wait_for_2d(&mut h);
    h.get_by_label_contains("3D is of the design before: another kind of line");
    assert_eq!(dashes(&h), 8, "a pair has no Z0");
}

#[test]
fn gpu_the_button_beside_a_size_finds_it_in_2d() {
    let mut h = harness(single());
    wait_for_2d(&mut h);
    *h.state_mut().page.target_mut(LineTarget::Z0) = 70.0;
    click(&mut h, "Find W");
    step_until(&mut h, "found", |s| s.page.searched().is_none());
    wait_for_2d(&mut h);
    let width_m = h.state().page.design().trace_bottom_width_m();
    assert!(width_m < 1.2e-3, "a narrower trace has more impedance: {width_m}");
    h.get_by_label_contains(": Z0 70.");
    assert!(!h.state().page.has_3d());
    set_width(&mut h, 1.6e-3);
    h.run_steps(3);
    assert!(h.query_by_label_contains(": Z0 70.").is_none(), "the design is another one");
}

#[test]
fn gpu_the_measurements_show_one_size_and_what_3d_measured() {
    let mut h = harness(single());
    wait_for_2d(&mut h);
    h.state_mut().page.show(Tab::Measurements);
    h.run_steps(2);
    step_until(&mut h, "a curve", |s| s.page.is_curve_solved());
    h.get_by_label("Z0 by Trace width W");
    h.get_by_label("Copy data").click();
    h.run_steps(2);
    h.get_by_label("Copy as text").click();
    h.step();
    let commands = &h.output().platform_output.commands;
    let [egui::OutputCommand::CopyText(text)] = &commands[..] else { panic!("{commands:?}") };
    let has = [
        "Line: Single-ended\n",
        "Trace width W: 1.60 mm\n",
        "\nTarget\ty\t50\n",
        "\nDesign\tx\t1.6\n",
        "2D of the design\t1\t",
    ];
    assert!(has.iter().all(|line| text.contains(line)), "{text}");
    click(&mut h, "Use");
    let used = h.state().page.design().clone();
    assert_ne!(used, single());
    h.run_steps(3);
    assert!(h.state().page.is_curve_solved(), "it is a point of the same curve");
    wait_for_2d(&mut h);

    h.state_mut().page.show_measurements(MeasurementsView::Impedance);
    h.run_steps(2);
    h.get_by_label_contains("Run 3D in the Calculator");
    h.state_mut().page.show(Tab::Calculator);
    run_3d(&mut h);
    for view in [MeasurementsView::Impedance, MeasurementsView::Permittivity, MeasurementsView::Voltages] {
        h.state_mut().page.show_measurements(view);
        h.run_steps(2);
        assert!(h.query_by_label_contains("Run 3D in the Calculator").is_none(), "{view:?}");
    }
}

/// Of both solvers and every kind of line, each as soon as it has results.
#[test]
fn gpu_both_solvers_have_s_parameters() {
    let mut h = harness(single());
    wait_for_2d(&mut h);
    h.state_mut().page.show_measurements(MeasurementsView::SParameters);
    h.run_steps(2);
    h.get_by_label("Highest S11 (dB)");
    h.get_by_label_contains("Run 3D in the Calculator to add it here");
    assert_eq!(dashes(&h), 2, "3D has none yet");
    h.state_mut().page.run_3d();
    h.step();
    step_until(&mut h, "done in 3D", |s| s.page.going_3d().is_none());
    assert_eq!(dashes(&h), 0);

    // The results of a single trace say nothing about a pair
    h.state_mut().page.design_mut().topology = LineTopology::DifferentialPair { width_m: 1e-3, gap_m: 0.5e-3 };
    wait_for_2d(&mut h);
    h.get_by_label("Highest Sdd11 (dB)");
    assert_eq!(dashes(&h), 2);
    let hatch = PlaneHatch { bar_m: 1.2e-3, gap_m: 1.2e-3, angle: HatchAngle::Straight, shift_m: 0.0 };
    h.state_mut().page.design_mut().hatch_below = Some(hatch);
    wait_for_2d(&mut h);
    h.get_by_label("Highest Sdd11 (dB)");
}

/// The loss is worked out from the field that is there. So what only it uses starts no solver and outdates nothing.
#[test]
fn gpu_the_loss_follows_the_roughness_without_solving_again() {
    let mut line = single();
    line.stackup.set_all_copper_thickness_m(35e-6);
    line.stackup.set_loss_tangent(Some(0.02));
    line.copper_roughness_m = Some(0.0);
    let mut h = harness(line);
    wait_for_2d(&mut h);
    for label in ["Loss (dB/m)", "in dielectrics", "in copper"] {
        h.get_by_label(label);
    }
    h.state_mut().page.show(Tab::Measurements);
    h.run_steps(2);
    step_until(&mut h, "a curve", |s| s.page.is_curve_solved());
    h.state_mut().page.design_mut().copper_roughness_m = Some(3e-6);
    h.run_steps(1);
    assert!(h.state().page.is_2d_solved() && h.state().page.is_curve_solved());

    h.state_mut().page.show_measurements(MeasurementsView::Loss);
    h.run_steps(2);
    assert!(h.query_by_label_contains("2D has no results yet").is_none());
    assert!(h.query_by_label_contains("Run 3D in the Calculator").is_none() && !h.state().page.has_3d());
}

/// Of the dielectrics and the copper. As 3D simulates both, a change of either outdates it.
#[test]
fn gpu_the_loss_is_in_both_solvers() {
    let mut line = single();
    line.stackup.set_all_copper_thickness_m(0.1e-3);
    line.stackup.set_loss_tangent(Some(0.02));
    line.copper_roughness_m = Some(0.0);
    let mut h = harness(line);
    wait_for_2d(&mut h);
    run_3d(&mut h);
    assert_eq!((dashes(&h), h.query_all_by_label("n/a").count()), (0, 0));
    assert!(h.query_by_label_contains("copper without thickness").is_none());
    h.state_mut().page.show_measurements(MeasurementsView::Loss);
    h.run_steps(2);
    h.state_mut().page.show(Tab::Calculator);
    let smooth = h.state().page.design().clone();
    h.state_mut().page.design_mut().copper_roughness_m = Some(3e-6);
    h.run_steps(2);
    assert!(h.state().page.is_2d_solved());
    h.get_by_label_contains("3D is of the design before: Rz 0.0 → 3.0 µm");
    click(&mut h, "Restore design");
    assert_eq!(*h.state().page.design(), smooth);
    h.state_mut().page.design_mut().stackup.set_loss_tangent(Some(0.01));
    wait_for_2d(&mut h);
    h.get_by_label_contains("3D is of the design before: loss tangent of ");
}

/// What is only in 3D changes nothing in 2D, and an impossible design starts nothing.
#[test]
fn gpu_stitching_vias_only_outdate_3d_and_an_impossible_line_says_so() {
    let mut line = single();
    let guard = CoplanarGuard { gap_m: 0.4e-3, guard_width_m: None, stitching: None };
    line.coplanar_guard = Some(guard);
    let mut h = harness(line);
    wait_for_2d(&mut h);
    let vias = CoplanarGuard { stitching: Some(GuardStitchingVias::fitting(None)), ..guard };
    h.state_mut().page.design_mut().coplanar_guard = Some(vias);
    h.run_steps(2);
    assert!(h.state().page.is_2d_solved());
    assert_eq!(h.state().chip(), "2D only");

    // Vias that don't fit only stop 3D
    let huge = GuardStitchingVias { via_radius_m: 5e-3, ..GuardStitchingVias::fitting(None) };
    h.state_mut().page.design_mut().coplanar_guard = Some(CoplanarGuard { stitching: Some(huge), ..guard });
    h.run_steps(2);
    assert_eq!(h.state().chip(), "2D only");
    h.get_by_label_contains("Not in 3D: ");

    let line = h.state_mut().page.design_mut();
    line.coplanar_guard = None;
    line.stackup.layers.retain(|layer| !layer.is_ground());
    h.run_steps(30);
    assert_eq!(h.state().chip(), "Not possible");
    assert_eq!(h.state().page.status(0.0).fdtd, Fit::Missing);
    h.state_mut().page.run_3d();
    h.run_steps(2);
    assert_eq!(h.state().page.going_3d(), None);
}

#[test]
fn gpu_every_view_has_a_name() {
    let mut h = harness(single());
    wait_for_2d(&mut h);
    for tab in Tab::ALL {
        h.state_mut().page.show(tab);
        h.run_steps(3);
        assert_eq!(kittest::views_without_name(&h), [], "{tab:?}");
    }
}
