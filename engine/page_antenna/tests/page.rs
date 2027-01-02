//! The Antenna page as a user has it: each kind of antenna can be edited and simulated, and an array is steered live.
#![cfg(not(target_arch = "wasm32"))]

use std::time::{Duration, Instant};

use design_runs::Fit;
use egui_kittest::{Harness, kittest::Queryable as _};
use page_antenna::{
    AntennaPage, Tab,
    design::{AntennaKind, Setup},
};
use visualiser_ui::{driver::SimSource as _, kittest, ui::theme};

type Page = Harness<'static, AntennaPage>;

fn harness(kind: AntennaKind) -> Page {
    let rs = kittest::shared_render_state();
    let rs_draw = rs.clone();
    let mut page = AntennaPage::new(&rs);
    let design = page.design_mut();
    design.kind = kind;
    // Coarse cells and short runs: these tests are about the page, not the numbers
    design.patch.resolution_m = 0.45e-3;
    design.inverted_f.resolution_m = 1.5e-3;
    design.inverted_f.edge_cell_m = 0.5e-3;
    design.slot.resolution_m = 1.6e-3;
    design.array.nx_elements = 2;
    design.array.ny_elements = 2;
    let mut h = Harness::builder()
        .with_size([1440.0, 900.0])
        .with_step_dt(1.0 / 60.0)
        .with_context_setup(theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui_state(move |ui, page: &mut AntennaPage| page.ui(ui, Some(&rs_draw)), page);
    h.run_steps(3);
    h
}

fn chip(h: &Page) -> String {
    h.state().status().chip().1
}

fn step_until(h: &mut Page, what: &str, is_done: impl Fn(&AntennaPage) -> bool) {
    let started = Instant::now();
    while !is_done(h.state()) {
        assert!(started.elapsed() < Duration::from_secs(60), "still not {what}: {}", chip(h));
        h.step();
        std::thread::sleep(Duration::from_millis(1));
    }
    h.run_steps(3);
}

fn run(h: &mut Page) {
    click(h, "Run 3D");
    step_until(h, "simulated", |page| page.going_3d().is_none());
    assert_eq!(chip(h), "Up to date");
}

fn click(h: &mut Page, label: &str) {
    h.run_steps(2);
    h.get_by_label_contains(label).click();
    h.run_steps(3);
}

fn shows(h: &Page, text: &str) -> bool {
    h.query_all_by_label_contains(text).next().is_some()
}

#[test]
fn gpu_every_setup_can_be_opened_in_every_tab() {
    let mut h = harness(AntennaKind::Patch);
    for setup in Setup::all() {
        let name = setup.name;
        setup.apply_to(h.state_mut().design_mut());
        for tab in [Tab::Calculator, Tab::Measurements] {
            h.state_mut().show(tab);
            h.run_steps(3);
            assert_eq!(chip(&h), "Not simulated", "{name}");
        }
    }
    let page = h.state();
    assert!(page.single_driver().is_none() && page.array_driver().is_none(), "nothing is made for 3D before it is needed");
}

#[test]
fn gpu_an_edit_makes_the_results_outdated_and_they_can_be_restored() {
    let mut h = harness(AntennaKind::Patch);
    run(&mut h);
    let solved = h.state().design().patch.clone();
    let has_pattern = |page: &AntennaPage| page.single_driver().unwrap().radiation_pattern_3d().is_some();
    assert!(has_pattern(h.state()), "the shared driver works out the far field");
    assert!(shows(&h, "dBi"));

    // The target changes nothing that is simulated
    h.state_mut().design_mut().set_target_hz(10.0e9);
    h.run_steps(3);
    assert_eq!(chip(&h), "Up to date");

    h.state_mut().design_mut().patch.patch_length_m = 9.3e-3;
    h.run_steps(3);
    assert_eq!(chip(&h), "Outdated");
    assert!(shows(&h, "L 9.00 → 9.30 mm"));
    h.state_mut().show(Tab::Measurements);
    h.run_steps(3);
    assert!(shows(&h, "3D is of the design before"));
    h.state_mut().show(Tab::Calculator);
    click(&mut h, "Restore design");
    assert_eq!(h.state().design().patch.patch_length_m, solved.patch_length_m);
    assert_eq!(h.state().fit(), Fit::Current);

    // Another kind has no results yet, and doesn't show those of this one
    h.state_mut().design_mut().kind = AntennaKind::InvertedF;
    h.run_steps(3);
    assert_eq!(chip(&h), "Not simulated");
    assert!(!shows(&h, "dBi"));
    h.state_mut().design_mut().kind = AntennaKind::Patch;
    h.run_steps(3);
    assert_eq!(chip(&h), "Up to date");
}

#[test]
fn gpu_a_slot_is_simulated_and_its_feed_can_be_moved() {
    let mut h = harness(AntennaKind::Slot);
    run(&mut h);
    assert!(shows(&h, "dBi") && shows(&h, "Feed offset"));
    let antenna_3d::SlotFeed::Microstrip(line) = &mut h.state_mut().design_mut().slot.feed else { panic!() };
    line.feed_offset_m = 15.0e-3;
    h.run_steps(3);
    assert_eq!(chip(&h), "Outdated");
    assert!(shows(&h, "O 17.00 → 15.00 mm"));
}

#[test]
fn gpu_the_length_is_tuned_for_the_target_and_an_edit_ends_it() {
    let mut h = harness(AntennaKind::Patch);
    let first = h.state().design().patch.clone();
    h.state_mut().design_mut().set_target_hz(10.0e9);
    click(&mut h, "Tune length");
    assert_eq!(chip(&h), "Tuning in 3D");
    step_until(&mut h, "tuned", |page| !page.tuner().is_running());
    let tuned = h.state().design().patch.clone();
    assert!(tuned.patch_length_m > 1.03 * first.patch_length_m, "{}", tuned.patch_length_m);
    assert_eq!((tuned.target_hz, tuned.patch_width_m), (10.0e9, first.patch_width_m));
    // Its last results are those of the design, so there is nothing to run again
    assert_eq!(chip(&h), "Up to date");
    assert!(shows(&h, "L 9.00 mm →"), "{:?}", h.state().tuner().outcome());
    let found = h.state().tuner().outcome().unwrap().found.clone().unwrap();
    assert!(found.is_reached && (found.resonance_hz / 10.0e9 - 1.0).abs() < 0.005, "{found:?}");

    // What is known isn't simulated again
    click(&mut h, "Tune length");
    assert_eq!(chip(&h), "Up to date");
    assert!(shows(&h, "L stays at"));

    // An edit ends it, and so does the button
    for is_edited in [true, false] {
        h.state_mut().design_mut().set_target_hz(if is_edited { 10.8e9 } else { 9.3e9 });
        click(&mut h, "Tune length");
        assert!(h.state().tuner().is_running());
        // Another kind can be looked at meanwhile
        h.state_mut().design_mut().kind = AntennaKind::Slot;
        h.run_steps(3);
        h.state_mut().design_mut().kind = AntennaKind::Patch;
        h.run_steps(3);
        assert!(h.state().tuner().is_running());
        if is_edited {
            h.state_mut().design_mut().patch.patch_width_m = 11.0e-3;
            h.run_steps(3);
        } else {
            click(&mut h, "Cancel tuning");
        }
        assert!(!h.state().tuner().is_running() && h.state().going_3d().is_none(), "{}", chip(&h));
        assert_eq!(h.state().design().patch.patch_length_m, tuned.patch_length_m);
    }

    // A published antenna stays as it is
    let design = h.state_mut().design_mut();
    design.kind = AntennaKind::InvertedF;
    design.set_shape(antenna_3d::InvertedFShape::TiSwru120);
    click(&mut h, "Tune length");
    assert!(!h.state().tuner().is_running() && h.state().going_3d().is_none());
}

#[test]
fn gpu_a_folded_arm_is_simulated_and_tuned_by_the_depth_of_its_folds() {
    let mut h = harness(AntennaKind::InvertedF);
    let arm = antenna_3d::MeanderedArm { fold_depth_m: 2.4e-3, ..antenna_3d::MeanderedArm::bluetooth() };
    let design = h.state_mut().design_mut();
    design.set_single(antenna_3d::InvertedFConfig::meandered_bluetooth().into());
    design.set_shape(antenna_3d::InvertedFShape::Meandered(arm));
    (design.inverted_f.resolution_m, design.inverted_f.edge_cell_m) = (1.5e-3, 0.5e-3);
    h.run_steps(3);
    assert!(shows(&h, "Folds") && shows(&h, "Fold depth") && shows(&h, "Tip length"));
    click(&mut h, "Tune length");
    step_until(&mut h, "tuned", |page| page.tuner().outcome().is_some());
    let found = h.state().tuner().outcome().unwrap().found.clone().unwrap();
    assert!(found.is_reached, "{found:?}");
    assert!(shows(&h, "D 2.40 mm → "), "it says what it changed");
    let antenna_3d::InvertedFShape::Meandered(tuned) = h.state().design().inverted_f.shape else { panic!() };
    assert!((tuned.fold_depth_m - found.to_m).abs() < 0.005e-3, "{tuned:?} {found:?}");
    assert_eq!(antenna_3d::MeanderedArm { fold_depth_m: arm.fold_depth_m, ..tuned }, arm);
}

#[test]
fn gpu_losses_make_the_gain_less_than_the_directivity() {
    let mut h = harness(AntennaKind::Patch);
    h.state_mut().design_mut().patch.loss_tangent = 0.02;
    run(&mut h);
    assert!(shows(&h, "Efficiency") && shows(&h, "Gain"));
    let results = h.state().single_driver().unwrap().latest().unwrap().1.clone();
    let far_field = results.far_field.as_ref().unwrap();
    let (efficiency, lost_db) = (far_field.efficiency(), far_field.peak_dbi() - far_field.gain_dbi());
    assert!((0.5..0.8).contains(&efficiency) && lost_db > 1.0, "{efficiency}, {lost_db} dB");
    let shown = format!("{:.0} %", 100.0 * efficiency);
    assert!(shows(&h, &shown), "{shown}");

    click(&mut h, "Copper loss");
    assert_eq!(h.state().design().patch.copper_roughness_m, None);
    assert_eq!(chip(&h), "Outdated");
    assert!(shows(&h, "without copper loss"));
}

#[test]
fn gpu_a_run_that_was_too_short_says_so() {
    let mut h = harness(AntennaKind::InvertedF);
    h.state_mut().design_mut().inverted_f.run_duration_s = 1.0e-9;
    run(&mut h);
    assert!(shows(&h, "The antenna still rang"));
    click(&mut h, "Double the run time");
    assert_eq!(h.state().design().inverted_f.run_duration_s, 2.0e-9);
    assert_eq!(chip(&h), "Outdated");
}

#[test]
fn gpu_an_array_is_steered_while_it_runs_and_waits_for_a_start_otherwise() {
    let mut h = harness(AntennaKind::Array);
    h.state_mut().design_mut().array.steer_theta_deg = 0.0;
    h.run_steps(5);
    assert!(h.state().array_driver().is_none(), "it doesn't start by itself");
    run(&mut h);
    let step = |h: &Page| h.state().array_driver().unwrap().status().current_step;
    let beam = |h: &Page| h.state().array_driver().unwrap().results().unwrap().theta_peak_deg;
    let settled = step(&h);
    assert!(beam(&h) < 10.0, "{}", beam(&h));

    // Steering carries on from the same fields
    click(&mut h, "30°, 45°");
    assert!(h.state().going_3d().is_some(), "{}", chip(&h));
    step_until(&mut h, "settled", |page| page.going_3d().is_none());
    assert!(step(&h) > settled);
    assert!(beam(&h) > 12.0, "{}", beam(&h));
    assert_eq!(chip(&h), "Up to date");

    // So it does in the workbench, and the design follows
    h.state_mut().show(Tab::Workbench3d);
    click(&mut h, "Straight up");
    assert_eq!(h.state().design().array.steer_theta_deg, 0.0);
    step_until(&mut h, "settled", |page| page.going_3d().is_none());
    assert!(beam(&h) < 10.0, "{}", beam(&h));
    h.state_mut().show(Tab::Calculator);

    // Another size needs a start
    let before = step(&h);
    h.state_mut().design_mut().array.patch_width_m = 8.0e-3;
    h.run_steps(5);
    assert_eq!(chip(&h), "Outdated");
    assert_eq!(step(&h), before);
    assert!(shows(&h, "W 9.00 → 8.00 mm"));
    run(&mut h);
}

#[test]
fn gpu_a_hidden_antenna_goes_on_and_an_impossible_one_says_why() {
    let mut h = harness(AntennaKind::Patch);
    click(&mut h, "Run 3D");
    h.state_mut().design_mut().kind = AntennaKind::Array;
    h.run_steps(3);
    step_until(&mut h, "the patch is simulated", |page| {
        page.single_driver().is_some_and(|driver| driver.going().is_none())
    });
    h.state_mut().design_mut().kind = AntennaKind::Patch;
    h.run_steps(3);
    assert_eq!(chip(&h), "Up to date");

    let design = h.state_mut().design_mut();
    design.patch.inset_length_m = 2.0 * design.patch.patch_length_m;
    h.run_steps(3);
    assert_eq!(chip(&h), "Not possible");
    let why = h.state().design().validate().unwrap_err();
    assert!(shows(&h, &why), "{why}");
}
