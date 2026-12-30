use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use electrostatic_2d::{ContinuousScene2d, CsgOp2d, Shape2d};
use pcb_stackup::{CopperContent, DielectricKind, PcbStackup, StackupLayer, StackupLayerKind};
use rf_math::{C0_SI, DbPerM, LineAnalytics};
use transmission_line_2d::{
    Broadside, CoplanarGuard, Line2d, LineConfig, LineNumbers, LinePreset, LineTopology, Settings2d, TraceEtch,
};

// Lines without solder mask, so that the textbook formulas apply. The bare microstrip is
// `Line2d::default()`.

fn bare_etched_microstrip() -> Line2d {
    Line2d(LineConfig { trace_etch: TraceEtch::AngleDeg(60.0), ..Default::default() })
}

fn bare_pair() -> Line2d {
    Line2d(LineConfig {
        topology: LineTopology::DifferentialPair { width_m: 1.1e-3, gap_m: 0.8e-3 },
        settings_2d: Settings2d { side_margin_m: 3.5e-3, ..Settings2d::default() },
        ..Default::default()
    })
}

fn bare_gcpw() -> Line2d {
    Line2d(LineConfig {
        topology: LineTopology::SingleEnded { width_m: 0.90e-3 },
        coplanar_guard: Some(CoplanarGuard { gap_m: 0.25e-3, guard_width_m: None, stitching: None }),
        ..Default::default()
    })
}

fn bare_stripline() -> Line2d {
    Line2d(LineConfig {
        stackup: PcbStackup::stripline_3layer(0.4e-3, 4.4, 0.4e-3, 4.4, 0.035e-3),
        signal_layer_index: 2,
        topology: LineTopology::SingleEnded { width_m: 0.36e-3 },
        settings_2d: Settings2d {
            resolution_m: 0.025e-3,
            max_cell_m: 0.3e-3,
            air_below_m: 0.3e-3,
            air_above_m: 0.3e-3,
            side_margin_m: 2.0e-3,
            ..Settings2d::default()
        },
        ..Default::default()
    })
}

fn bare_stripline_pair() -> Line2d {
    Line2d(LineConfig {
        topology: LineTopology::DifferentialPair { width_m: 0.28e-3, gap_m: 0.30e-3 },
        ..bare_stripline().0
    })
}

#[test]
fn bare_microstrip_matches_hammerstad_jensen() {
    let cfg = Line2d::default();
    let res = cfg.solve().unwrap();

    let z0 = res.modes().single.unwrap().z0_ohms;
    let eps = res.modes().single.unwrap().eps_eff;
    let Some(LineAnalytics::Microstrip(ref_m)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected Microstrip analytics");
    };

    let z0_err = ((z0 - ref_m.z0_ohms) / ref_m.z0_ohms).abs();
    let eps_err = ((eps - ref_m.eps_eff) / ref_m.eps_eff).abs();
    assert!(
        z0_err < 0.06,
        "microstrip Z0={z0:.2} ohm vs H-J {:.2} ohm ({:.1}% err)",
        ref_m.z0_ohms,
        z0_err * 100.0
    );
    assert!(
        eps_err < 0.06,
        "microstrip eps_eff={eps:.3} vs H-J {:.3} ({:.1}% err)",
        ref_m.eps_eff,
        eps_err * 100.0
    );
    assert_eq!(res.solutions.len(), 1);
    assert!(res.solutions[0].1.max_residual() < 1e-10);
}

#[test]
fn bare_stripline_matches_cohn() {
    let cfg = bare_stripline();
    let res = cfg.solve().unwrap();

    let z0 = res.modes().single.unwrap().z0_ohms;
    let eps = res.modes().single.unwrap().eps_eff;
    let Some(LineAnalytics::Stripline(ref_s)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected Stripline analytics");
    };

    let z0_err = ((z0 - ref_s.z0_ohms) / ref_s.z0_ohms).abs();
    assert!(
        z0_err < 0.005,
        "stripline Z0={z0:.2} ohm vs Cohn {:.2} ohm ({:.1}% err)",
        ref_s.z0_ohms,
        z0_err * 100.0
    );
    // Stripline is embedded in uniform FR-4 (eps_r = 4.4)
    assert!(
        (eps - 4.4).abs() < 0.02,
        "stripline eps_eff={eps:.4} expected ~4.4"
    );
}

#[test]
fn bare_pair_matches_kirschning_jensen() {
    let cfg = bare_pair();
    let res = cfg.solve().unwrap();

    let z_diff = res.modes().differential().unwrap().z0_ohms;
    let z_even = res.modes().even.unwrap().z0_ohms;
    let z_odd = res.modes().odd.unwrap().z0_ohms;
    let Some(LineAnalytics::CoupledMicrostrip(ref_m)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected CoupledMicrostrip analytics");
    };

    assert!(z_odd < z_even, "expected Z_odd ({z_odd}) < Z_even ({z_even})");
    let z_diff_err = ((z_diff - ref_m.z_diff_ohms) / ref_m.z_diff_ohms).abs();
    assert!(
        z_diff_err < 0.07,
        "diff microstrip Z_diff={z_diff:.2} ohm vs K-J {:.2} ohm ({:.1}% err)",
        ref_m.z_diff_ohms,
        z_diff_err * 100.0
    );
    assert_eq!(res.solutions.len(), 2);
}

/// From narrow traces that are as thick as wide to wide ones, with 18 to 200 µm of copper.
#[test]
fn stripline_matches_its_formula_for_thick_copper() {
    let h = 0.4e-3;
    let mut failed = Vec::new();
    for (thickness_m, width_m, limit) in [
        (0.018e-3, 0.08e-3, 0.002),
        (0.018e-3, 0.2e-3, 0.002),
        (0.018e-3, 0.8e-3, 0.002),
        (0.035e-3, 0.1e-3, 0.002),
        (0.035e-3, 0.27e-3, 0.002),
        (0.035e-3, 0.29e-3, 0.002),
        (0.035e-3, 1.6e-3, 0.002),
        (0.1e-3, 0.1e-3, 0.002),
        (0.1e-3, 0.8e-3, 0.002),
        (0.2e-3, 0.2e-3, 0.002),
        (0.2e-3, 0.8e-3, 0.002),
    ] {
        let cfg = Line2d(LineConfig {
            stackup: PcbStackup::stripline_3layer(h, 4.4, h, 4.4, thickness_m),
            topology: LineTopology::SingleEnded { width_m },
            settings_2d: Settings2d { resolution_m: 0.008e-3, max_cell_m: 0.05e-3, ..bare_stripline().settings_2d },
            ..bare_stripline().0
        });
        let z0 = cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
        let formula = cfg.analytics().unwrap().unwrap().modes().single.unwrap().z0_ohms;
        println!("{thickness_m} {width_m}: {z0:.3} {formula:.3} {:+.3} %", 100.0 * (z0 / formula - 1.0));
        if (z0 / formula - 1.0).abs() > limit {
            failed.push(format!("{thickness_m} thick, {width_m} wide: {z0} and {formula}"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn bare_stripline_pair_matches_cohn() {
    let cfg = bare_stripline_pair();
    let res = cfg.solve().unwrap();

    let z_diff = res.modes().differential().unwrap().z0_ohms;
    let Some(LineAnalytics::CoupledStripline(ref_s)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected CoupledStripline analytics");
    };

    let z_diff_err = ((z_diff - ref_s.z_diff_ohms) / ref_s.z_diff_ohms).abs();
    assert!(
        // The formula leaves out the sides of the traces that face each other
        z_diff_err < 0.03,
        "diff stripline Z_diff={z_diff:.2} ohm vs Cohn {:.2} ohm ({:.1}% err)",
        ref_s.z_diff_ohms,
        z_diff_err * 100.0
    );
    assert!((res.modes().odd.unwrap().eps_eff - 4.4).abs() < 0.02);
    assert!((res.modes().even.unwrap().eps_eff - 4.4).abs() < 0.02);
}

#[test]
fn trapezoid_etch_increases_impedance_and_gcpw_lowers_impedance() {
    let rect_cfg = Line2d::default();
    let trap_cfg = bare_etched_microstrip();
    let z_rect = rect_cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    let z_trap = trap_cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    assert!(
        z_trap > z_rect,
        "narrower etched top should increase Z0: trap={z_trap:.2}, rect={z_rect:.2}"
    );

    // Coplanar ground flood adds lateral capacitance, lowering Z0 vs unguarded microstrip
    let gcpw_cfg = bare_gcpw();
    let mut unguarded = gcpw_cfg.clone();
    unguarded.coplanar_guard = None;
    let z_gcpw = gcpw_cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    let z_unguarded = unguarded.solve().unwrap().modes().single.unwrap().z0_ohms;
    assert!(
        z_gcpw < z_unguarded,
        "GCPW guard flood should lower Z0: gcpw={z_gcpw:.2}, unguarded={z_unguarded:.2}"
    );
}

#[test]
fn background_runner_completes_non_blockingly_and_matches_sync() {
    let cfg = Line2d::default();
    let expected = cfg.solve().unwrap();

    let notified = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&notified);
    let mut runner = cfg.prepare().unwrap().start(move || {
        flag.store(true, Ordering::SeqCst);
    });

    let res = loop {
        if let Some(r) = runner.poll() {
            break r.unwrap();
        }
        std::thread::yield_now();
    };

    assert!(notified.load(Ordering::SeqCst));
    assert!((res.modes().single.unwrap().z0_ohms - expected.modes().single.unwrap().z0_ohms).abs() < 1e-12);
    assert!((res.modes().single.unwrap().eps_eff - expected.modes().single.unwrap().eps_eff).abs() < 1e-12);
}

#[test]
fn rejects_invalid_signal_layer_index_and_missing_reference_plane() {
    // 1. signal_layer_index pointing to a Ground plane must be rejected
    let mut cfg = bare_stripline();
    cfg.signal_layer_index = 0; // L0 is Ground
    assert!(cfg.validate().is_err());
    assert!(cfg.build().is_err());

    // 2. signal_layer_index pointing to a Dielectric layer must be rejected
    cfg.signal_layer_index = 1;
    assert!(cfg.validate().is_err());
    assert!(cfg.build().is_err());

    // 3. signal_layer_index out of bounds must be rejected
    cfg.signal_layer_index = 99;
    assert!(cfg.validate().is_err());
    assert!(cfg.build().is_err());

    // 4. Signal layer with no reference Ground plane below it must be rejected
    let mut no_gnd = Line2d::default();
    let mut active = Some(no_gnd.signal_layer_index);
    no_gnd.stackup.set_copper_content(2, CopperContent::SIGNAL, &mut active);
    assert!(no_gnd.validate().is_err());
    assert!(no_gnd.build().is_err());
}

#[test]
fn stripline_continuous_scene_places_planes_trace_and_dielectrics_accurately() {
    let cfg = bare_stripline();
    let levels = cfg.levels().unwrap();
    let scene = cfg.build().unwrap();

    let gnd = scene.net_by_name("gnd").expect("gnd net");
    let sig = scene.net_by_name("sig").expect("sig net");
    let mid_y = |idx: usize| 0.5 * (levels.layer_spans[idx].0 + levels.layer_spans[idx].1);

    // Top ground plane (L0) and bottom ground plane (L4) must both be gnd conductors
    assert_eq!(scene.eval_conductor([0.0, mid_y(0)], 0.0, 0.0), Some(gnd));
    assert_eq!(scene.eval_conductor([0.0, mid_y(4)], 0.0, 0.0), Some(gnd));

    // Signal trace must sit at L2 (x = 0), and NOT outside the trace width
    assert_eq!(scene.eval_conductor([0.0, mid_y(2)], 0.0, 0.0), Some(sig));
    let x_beside_trace = 0.5e-3; // well outside 0.36 mm trace width, inside board
    assert_eq!(scene.eval_conductor([x_beside_trace, mid_y(2)], 0.0, 0.0), None);

    // Buried signal layer L2 must be backfilled with L1's dielectric (no accidental air slit)
    for idx in [1, 2, 3] {
        let mat_id = scene.eval_dielectric([x_beside_trace, mid_y(idx)]);
        let er = scene.material(mat_id).unwrap().epsilon_r;
        assert!(
            (er - 4.4).abs() < 1e-4,
            "layer L{idx} at x={x_beside_trace} expected er=4.4, got {er}"
        );
    }
}

#[test]
fn microstrip_edited_into_stripline_matches_stripline_preset_scene() {
    // Reproduce the user workflow: start from FR-4 Microstrip preset, edit layers into a
    // 5-layer stripline (L0 Ground, L1 Dielectric, L2 Signal, L3 Dielectric, L4 Ground).
    let mut edited = Line2d::default();
    let mut active_sig = Some(edited.signal_layer_index);
    assert!(edited.stackup.set_copper_content(0, CopperContent::GROUND, &mut active_sig));
    edited.stackup.insert_copper_safely(
        2,
        StackupLayer::signal("Signal", 0.035e-3),
        &mut active_sig,
    );
    edited.signal_layer_index = active_sig.unwrap();
    assert_eq!(edited.signal_layer_index, 2);

    // Match stripline_50ohm_fr4 physical parameters
    for idx in [1, 3] {
        edited.stackup.layers[idx].thickness_m = 0.4e-3;
        edited.stackup.layers[idx].kind = StackupLayerKind::Dielectric {
            material: "FR-4".to_owned(),
            epsilon_r: 4.4,
            loss_tangent: None,
            kind: DielectricKind::Dielectric,
        };
    }
    edited.topology = LineTopology::SingleEnded { width_m: 0.36e-3 };
    edited.settings_2d.side_margin_m = 2.0e-3;

    let preset = bare_stripline();
    let levels_edited = edited.levels().unwrap();
    let levels_preset = preset.levels().unwrap();
    assert_eq!(levels_edited, levels_preset);

    let scene_edited = edited.build().unwrap();
    let scene_preset = preset.build().unwrap();

    for (idx, &(y0, y1)) in levels_preset.layer_spans.iter().enumerate() {
        let y = 0.5 * (y0 + y1);
        for x in [0.0, 0.5e-3] {
            let c_e = scene_edited
                .eval_conductor([x, y], 0.0, 0.0)
                .and_then(|n| scene_edited.net_name(n));
            let c_p = scene_preset
                .eval_conductor([x, y], 0.0, 0.0)
                .and_then(|n| scene_preset.net_name(n));
            assert_eq!(c_e, c_p, "conductor net mismatch at L{idx} ({x}, {y})");

            let er_e = scene_edited.material(scene_edited.eval_dielectric([x, y])).unwrap().epsilon_r;
            let er_p = scene_preset.material(scene_preset.eval_dielectric([x, y])).unwrap().epsilon_r;
            assert!(
                (er_e - er_p).abs() < 1e-6,
                "dielectric er mismatch at L{idx} ({x}, {y}): edited={er_e}, preset={er_p}"
            );
        }
    }
}

#[test]
fn trace_etch_angle_and_polar_top_width_modes_match_and_validate() {
    let angle_cfg = bare_etched_microstrip();
    let w_bot = angle_cfg.trace_bottom_width_m();
    let w_top = angle_cfg.trace_top_width_m();
    assert!(w_top < w_bot, "60° etch should narrow top width");

    // Converting AngleDeg -> TopWidthM -> AngleDeg preserves geometry and solved Z0
    let mut polar_cfg = angle_cfg.clone();
    polar_cfg.trace_etch = TraceEtch::TopWidthM(w_top);
    assert!((polar_cfg.trace_etch_angle_deg() - 60.0).abs() < 1e-6);

    let z_angle = angle_cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    let z_polar = polar_cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    assert!(
        (z_angle - z_polar).abs() < 1e-6,
        "AngleDeg and equivalent TopWidthM must yield identical Z0: {z_angle:.4} vs {z_polar:.4}"
    );

    // Validation catches W0 > W and pinch-off angles
    let mut invalid_w2 = angle_cfg.clone();
    invalid_w2.trace_etch = TraceEtch::TopWidthM(w_bot * 1.2);
    assert!(invalid_w2.validate().is_err());

    let mut pinch_off = angle_cfg.clone();
    pinch_off.topology = LineTopology::SingleEnded { width_m: 0.04e-3 };
    pinch_off.trace_etch = TraceEtch::AngleDeg(30.0);
    assert!(pinch_off.validate().is_err());
}

#[test]
fn conformal_soldermask_tapers_over_etched_trace() {
    use pcb_stackup::{DielectricKind, PcbStackup};
    let mut cfg = bare_etched_microstrip();
    let h_mask = 0.015e-3;
    let er_mask = 3.5_f32;
    cfg.stackup = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, Some((h_mask, er_mask)));
    cfg.signal_layer_index = 1; // L0 = SolderMask, L1 = Signal
    cfg.trace_etch = TraceEtch::AngleDeg(55.0);

    let levels = cfg.levels().unwrap();
    let scene = cfg.build().unwrap();
    let y_above_trace = levels.signal.1 + 0.5 * h_mask;
    let y_base_coat = levels.signal.0 + 0.5 * h_mask;
    let w_bot = cfg.trace_bottom_width_m();

    // Directly above trace centre: coated by soldermask
    let er_center = scene
        .material(scene.eval_dielectric([0.0, y_above_trace]))
        .unwrap()
        .epsilon_r;
    assert!(
        (er_center - f64::from(er_mask)).abs() < 1e-6,
        "expected soldermask above trace centre, got er={er_center}"
    );

    // Just outside the tapered top hood (still inside w_bot/2 + h_mask): air, proving taper
    let x_outside_tapered_top = 0.5 * w_bot + 0.5 * h_mask;
    let er_taper_shoulder = scene
        .material(scene.eval_dielectric([x_outside_tapered_top, y_above_trace]))
        .unwrap()
        .epsilon_r;
    assert!(
        (er_taper_shoulder - 1.0).abs() < 1e-6,
        "expected air outside tapered soldermask hood at x={x_outside_tapered_top:.6}, got er={er_taper_shoulder}"
    );

    // Far outside trace on bare substrate: base coat at y_base_coat, air at y_above_trace
    let x_far = w_bot;
    let er_base = scene
        .material(scene.eval_dielectric([x_far, y_base_coat]))
        .unwrap()
        .epsilon_r;
    let er_air = scene
        .material(scene.eval_dielectric([x_far, y_above_trace]))
        .unwrap()
        .epsilon_r;
    assert!((er_base - f64::from(er_mask)).abs() < 1e-6);
    assert!((er_air - 1.0).abs() < 1e-6);

    // Verify DielectricKind import isn't unused
    let _ = DielectricKind::SolderMask;
}

/// A 70° etched line with 0.3 mm guards and a 20 µm mask, as fine as boards get.
fn guarded_line(guard_width_m: Option<f64>) -> Line2d {
    Line2d(LineConfig {
        stackup: PcbStackup::microstrip_2layer(0.1e-3, 4.2, 0.045e-3, Some((0.02e-3, 3.5))),
        signal_layer_index: 1,
        topology: LineTopology::SingleEnded { width_m: 0.15e-3 },
        trace_etch: TraceEtch::AngleDeg(70.0),
        coplanar_guard: Some(CoplanarGuard { gap_m: 0.125e-3, guard_width_m, stitching: None }),
        settings_2d: Settings2d { resolution_m: 0.01e-3, side_margin_m: 3.0e-3, ..Settings2d::default() },
        ..Default::default()
    })
}

/// Guards have the trace's slope on both sides, under an even coat of mask. A flood only has an
/// inner side.
#[test]
fn guards_and_their_mask_slope_like_the_trace() {
    let um = 1e-6;
    let material = |cfg: &Line2d, x: f64, y: f64| {
        let scene = cfg.build().unwrap();
        let er = scene.material(scene.eval_dielectric([x, y])).unwrap().epsilon_r;
        (scene.eval_conductor([x, y], 1e-12, 1e-12).is_some(), er)
    };
    let cfg = guarded_line(Some(0.3e-3));
    let levels = cfg.levels().unwrap();
    let lean = 45.0 * um / 70f64.to_radians().tan();
    assert!((cfg.side_lean_m() - lean).abs() < 1e-12);
    assert!((cfg.guard_top_width_m().unwrap() - (0.3e-3 - 2.0 * lean)).abs() < 1e-12);

    let just_below_top = levels.signal.1 - 0.5 * um;
    let just_above_bottom = levels.signal.0 + 0.5 * um;
    let (inner, outer) = (0.2e-3, 0.5e-3);
    for side in [-1.0, 1.0] {
        for (x, into_copper) in [(inner, 1.0), (outer, -1.0)] {
            let copper = |dx: f64, y| material(&cfg, side * (x + into_copper * dx), y).0;
            assert!(copper(1.0 * um, just_above_bottom));
            assert!(!copper(lean - 2.0 * um, just_below_top));
            assert!(copper(lean + 1.0 * um, just_below_top));
            // 20 µm of mask beside the copper, at its bottom and at its top
            let er = |dx: f64, y| material(&cfg, side * (x + into_copper * dx), y).1;
            assert_eq!(er(lean - 18.0 * um, just_below_top), 3.5);
            assert_eq!(er(lean - 22.0 * um, just_below_top), 1.0);
        }
    }

    let flood = guarded_line(None);
    let edge = 0.2e-3 + flood.settings_2d.side_margin_m - 1.0 * um;
    assert!(material(&flood, edge, just_below_top).0);
    assert!(!material(&flood, inner + 2.0 * um, just_below_top).0);
    assert_eq!(flood.guard_top_width_m(), None);

    // 2 × 16.4 µm of slope doesn't fit in 30 µm
    assert!(guarded_line(Some(0.03e-3)).validate().unwrap_err().contains("too narrow"));
}

/// The page doesn't show them, so they can't be what is wrong with a line.
#[test]
fn stitching_vias_do_not_matter_in_2d() {
    let mut line = Line2d(LineConfig::from_preset(LinePreset::MicrostripCoplanarSingle));
    let guard = line.coplanar_guard.as_mut().unwrap();
    assert!(guard.stitching.is_some());
    // Narrower than its vias
    guard.guard_width_m = Some(0.2e-3);
    line.validate().unwrap();
    assert!(line.0.validate().unwrap_err().contains("stitching"));
}

/// The setups that the page offers are what their impedance says, also on a finer mesh.
#[test]
fn every_preset_is_matched() {
    for setup in LineConfig::presets().into_iter().map(Line2d) {
        // Each net of a mirrored pair has two traces
        let is_mirrored = setup.broadside.is_some() && setup.has_pair_per_layer();
        let target = if setup.is_coupled() && !is_mirrored { 100.0 } else { 50.0 };
        let mut fine = setup.clone();
        fine.settings_2d.resolution_m *= 0.5;
        for config in [&setup, &fine] {
            let results = config.solve().unwrap();
            let modes = results.modes();
            let z0 = match modes.single {
                Some(single) => single.z0_ohms,
                None => modes.differential().unwrap().z0_ohms,
            };
            assert!((z0 / target - 1.0).abs() < 0.01, "{}: {z0:.2} ohm", setup.label);
        }
    }
}

/// Without an offset, no field crosses halfway between broadside traces, as if there were ground. So
/// each sees a line with half of the core, whether it is a microstrip or a stripline.
fn loss_at_10ghz(line: &Line2d) -> DbPerM {
    let numbers = LineNumbers::from(&line.solve().unwrap());
    numbers.loss(line).unwrap_or_else(|| panic!("{} has copper of an unknown loss", line.label)).db_per_m(10e9)
}

/// Every wave in one dielectric loses the same, whatever the traces are like.
#[test]
fn a_stripline_has_the_dielectric_loss_of_its_formula() {
    for mut line in [bare_stripline(), bare_stripline_pair()] {
        line.stackup.set_loss_tangent(Some(0.02));
        let loss = loss_at_10ghz(&line);
        let np_per_m = std::f64::consts::PI * 10e9 * 4.4_f64.sqrt() * 0.02 / C0_SI;
        let expected = np_per_m * 20.0 / std::f64::consts::LN_10;
        assert!((loss.dielectric / expected - 1.0).abs() < 1e-3, "{loss:?}, {expected}");
        assert_eq!(loss.copper, 0.0, "it is perfect unless it is given a roughness");
        assert_eq!(loss.total(), loss.dielectric);
    }
}

/// Also shows that the copper of every preset, with its slanted sides, is of a kind whose loss is known.
#[test]
fn the_loss_of_every_preset_hardly_depends_on_its_cells() {
    std::thread::scope(|scope| {
        for preset in LineConfig::presets() {
            scope.spawn(move || {
                let mut line = Line2d(preset);
                let usual = loss_at_10ghz(&line);
                line.settings_2d.resolution_m *= 0.5;
                let fine = loss_at_10ghz(&line);
                eprintln!("{}: {usual:.2?}, with cells half as big {fine:.2?}", line.label);
                assert!((usual.dielectric / fine.dielectric - 1.0).abs() < 0.01, "{}", line.label);
                assert!((usual.copper / fine.copper - 1.0).abs() < 0.03, "{}", line.label);
                line.copper_roughness_m = Some(5e-6);
                let rough = loss_at_10ghz(&line);
                assert!(rough.copper > 1.3 * fine.copper && rough.dielectric == fine.dielectric, "{rough:?}");
            });
        }
    });
}

/// It has no loss of its own: 2D then only gives that of the dielectrics.
#[test]
fn copper_without_thickness_has_no_loss() {
    let mut line = Line2d(LineConfig::from_preset(LinePreset::MicrostripSingle));
    line.stackup.set_all_copper_thickness_m(0.0);
    let loss = loss_at_10ghz(&line);
    assert!(loss.copper == 0.0 && loss.dielectric > 0.0, "{loss:?}");
}

#[test]
fn broadside_traces_see_ground_halfway_between_them() {
    let microstrip = |h| Line2d(LineConfig {
        stackup: PcbStackup::microstrip_2layer(h, 4.2, 0.035e-3, Some((0.02e-3, 3.5))),
        signal_layer_index: 1,
        topology: LineTopology::SingleEnded { width_m: 0.3e-3 },
        trace_etch: TraceEtch::AngleDeg(70.0),
        settings_2d: Settings2d { resolution_m: 0.01e-3, ..Settings2d::default() },
        ..Default::default()
    });
    let stripline = |h| Line2d(LineConfig {
        stackup: PcbStackup::stripline_3layer(h, 4.2, 0.3e-3, 4.2, 0.035e-3),
        topology: LineTopology::SingleEnded { width_m: 0.3e-3 },
        trace_etch: TraceEtch::AngleDeg(70.0),
        settings_2d: Settings2d { resolution_m: 0.01e-3, ..bare_stripline().settings_2d },
        ..bare_stripline().0
    });
    for (mut broadside, half, has_ground) in [
        (microstrip(0.4e-3), microstrip(0.2e-3), false),
        (stripline(0.4e-3), stripline(0.2e-3), true),
    ] {
        broadside.enable_broadside().unwrap();
        assert_eq!(broadside.plane_below_index().is_some(), has_ground);
        let results = broadside.solve().unwrap();
        let modes = results.modes();
        assert_eq!(modes.even.is_some(), has_ground);
        assert_eq!(results.solutions.len(), 1 + usize::from(has_ground));
        let odd = modes.odd.unwrap();
        let reference = half.solve().unwrap().modes().single.unwrap();
        let error = odd.z0_ohms / reference.z0_ohms - 1.0;
        assert!(error.abs() < 2e-3, "{} vs {}", odd.z0_ohms, reference.z0_ohms);
        assert!((odd.eps_eff / reference.eps_eff - 1.0).abs() < 2e-3);

        // Moving them apart uncouples them
        broadside.broadside.as_mut().unwrap().offset_m = 0.4e-3;
        let apart = broadside.solve().unwrap().modes().odd.unwrap();
        assert!(apart.z0_ohms > 1.1 * odd.z0_ohms);
    }
}

/// The lower layer is upside down, moved by the offset, and (with a pair) has the polarities swapped.
#[test]
fn broadside_copper_and_mask_face_the_core() {
    let um = 1e-6;
    let mut cfg = guarded_line(Some(0.3e-3));
    cfg.topology = LineTopology::DifferentialPair { width_m: 0.15e-3, gap_m: 0.1e-3 };
    cfg.enable_broadside().unwrap();
    cfg.broadside.as_mut().unwrap().offset_m = 0.2e-3;
    let layers = cfg.signal_layers().unwrap();
    let levels = cfg.levels().unwrap();
    let ((up_lo, up_hi), (low_lo, low_hi)) =
        (levels.layer_spans[layers[0]], levels.layer_spans[layers[1]]);
    assert_eq!(low_hi, 0.0);

    let scene = cfg.build().unwrap();
    let net = |x: f64, y: f64| scene.eval_conductor([x, y], 1e-12, 1e-12);
    let named = |name: &str| scene.net_by_name(name);
    let (p, n, gnd) = (named("sig_p"), named("sig_n"), named("gnd"));
    let xc = 0.125e-3;
    let (up_y, low_y) = (0.5 * (up_lo + up_hi), 0.5 * (low_lo + low_hi));
    for (x, upper, lower) in [(-xc, p, n), (xc, n, p), (0.5e-3, gnd, gnd), (-0.5e-3, gnd, gnd)] {
        assert_eq!((net(x - 0.1e-3, up_y), net(x + 0.1e-3, low_y)), (upper, lower), "{x}");
    }
    // Wide at the core, narrow away from it
    let edge = 0.1e-3 + xc + 0.075e-3 - 2.0 * um;
    assert_eq!((net(edge, low_hi - um), net(edge, low_lo + um)), (p, None));
    let er = |x: f64, y: f64| scene.material(scene.eval_dielectric([x, y])).unwrap().epsilon_r;
    assert_eq!(er(0.1e-3 + xc, low_lo - 10.0 * um), 3.5);
    assert_eq!(er(0.1e-3 + xc, low_lo - 30.0 * um), 1.0);
    assert_eq!(er(0.0, low_hi - 10.0 * um), 3.5);

    let modes = cfg.solve().unwrap().modes();
    assert!(modes.odd.unwrap().z0_ohms < modes.even.unwrap().z0_ohms);
}

/// Broadside traces in round numbers: 100 um wide at the core and 80 um away from it, 35 um thick, on
/// both sides of a 200 um core, with the lower layer moved by 60 um. A pair has a gap of 80 um, and
/// guards are 120 um away.
///
/// A microstrip has 20 um of solder mask. A stripline has planes 150 um from its traces.
fn round_broadside(
    is_stripline: bool,
    is_mirrored_pair: bool,
    guard: Option<Option<f64>>,
) -> Line2d {
    let (stackup, signal_layer_index) = if is_stripline {
        (PcbStackup::stripline_3layer(200e-6, 4.0, 150e-6, 3.0, 35e-6), 2)
    } else {
        (PcbStackup::microstrip_2layer(200e-6, 4.0, 35e-6, Some((20e-6, 3.5))), 1)
    };
    let mut config = Line2d(LineConfig {
        stackup,
        signal_layer_index,
        topology: if is_mirrored_pair {
            LineTopology::DifferentialPair { width_m: 100e-6, gap_m: 80e-6 }
        } else {
            LineTopology::SingleEnded { width_m: 100e-6 }
        },
        trace_etch: TraceEtch::TopWidthM(80e-6),
        coplanar_guard: guard.map(|guard_width_m| CoplanarGuard { gap_m: 120e-6, guard_width_m, stitching: None }),
        settings_2d: Settings2d { side_margin_m: 2000e-6, ..Settings2d::default() },
        ..Default::default()
    });
    config.enable_broadside().unwrap();
    config.broadside = Some(Broadside { offset_m: 60e-6 });
    config
}

/// Label, net and corners in nanometres of every conductor except the planes, sorted by label.
fn copper_nm(scene: &ContinuousScene2d) -> Vec<(String, String, Vec<[i64; 2]>)> {
    let mut copper: Vec<_> = scene
        .shapes()
        .filter_map(|(id, op)| {
            let CsgOp2d::AddConductor { shape, net } = op else { return None };
            let corners = match shape {
                Shape2d::Polygon { vertices } => vertices.clone(),
                Shape2d::Segment { a, b } => vec![*a, *b],
                _ => return None,
            };
            let corners = corners.iter().map(|p| p.map(|x| (x * 1e9).round() as i64)).collect();
            let label = scene.label_of(id).unwrap().to_owned();
            Some((label, scene.net_name(*net).unwrap().to_owned(), corners))
        })
        .collect();
    copper.sort();
    copper
}

/// Where each piece of copper is, for every broadside structure. The numbers were worked out by hand
/// from [`round_broadside`].
#[test]
fn broadside_scenes_have_the_right_copper() {
    // Label, net, and the left and right edge at the core, in um
    type Piece = (&'static str, &'static str, [i64; 2]);
    const PAIR: &[Piece] = &[("trace_n_lower", "sig_n", [-20, 80]), ("trace_p", "sig_p", [-80, 20])];
    const PAIR_GUARDS: &[Piece] = &[
        ("guard_left", "gnd", [-400, -200]),
        ("guard_left_lower", "gnd", [-340, -140]),
        ("guard_right", "gnd", [140, 340]),
        ("guard_right_lower", "gnd", [200, 400]),
    ];
    const PAIR_FLOOD: &[Piece] = &[
        ("guard_left", "gnd", [-2200, -200]),
        ("guard_left_lower", "gnd", [-2200, -140]),
        ("guard_right", "gnd", [140, 2200]),
        ("guard_right_lower", "gnd", [200, 2200]),
    ];
    const MIRRORED: &[Piece] = &[
        ("trace_n", "sig_n", [10, 110]),
        ("trace_n_lower", "sig_n", [-110, -10]),
        ("trace_p", "sig_p", [-170, -70]),
        ("trace_p_lower", "sig_p", [70, 170]),
    ];
    const MIRRORED_GUARDS: &[Piece] = &[
        ("guard_left", "gnd", [-490, -290]),
        ("guard_left_lower", "gnd", [-430, -230]),
        ("guard_right", "gnd", [230, 430]),
        ("guard_right_lower", "gnd", [290, 490]),
    ];
    let guards = Some(Some(200e-6));
    for (is_mirrored_pair, guard, traces, guards) in [
        (false, None, PAIR, &[][..]),
        (false, guards, PAIR, PAIR_GUARDS),
        (false, Some(None), PAIR, PAIR_FLOOD),
        (true, None, MIRRORED, &[][..]),
        (true, guards, MIRRORED, MIRRORED_GUARDS),
    ] {
        // Height of the copper at the core and away from it: the lower layer is upside down
        for (is_stripline, upper_y, lower_y) in
            [(false, [200, 235], [0, -35]), (true, [385, 420], [185, 150])]
        {
            let scene = round_broadside(is_stripline, is_mirrored_pair, guard).build().unwrap();
            scene.validate().unwrap();
            let expected: Vec<_> = guards
                .iter()
                .chain(traces)
                .map(|&(label, net, [x0, x1])| {
                    let [y_base, y_top] = if label.ends_with("_lower") { lower_y } else { upper_y };
                    // Only the edge of the board is not etched
                    let lean = |x: i64| if x.abs() == 2200 { 0 } else { 10 };
                    let corners = [
                        [x0, y_base],
                        [x1, y_base],
                        [x1 - lean(x1), y_top],
                        [x0 + lean(x0), y_top],
                    ];
                    let corners = corners.map(|p| p.map(|x| 1000 * x)).to_vec();
                    (label.to_owned(), net.to_owned(), corners)
                })
                .collect();
            assert_eq!(copper_nm(&scene), expected, "stripline: {is_stripline}");
        }
    }
}

/// The materials and planes of both kinds of broadside line, from below the board to above it.
#[test]
fn broadside_scenes_have_the_right_layers() {
    // On the bare board, and over or under the middle of a trace
    let bare_x = 1000.0;
    let microstrip: &[(f64, f64, f64)] = &[
        (-60.0, 1.0, 1.0),
        (-50.0, 1.0, 3.5),
        (-25.0, 1.0, 3.5),
        (-10.0, 3.5, 3.5),
        (10.0, 4.0, 4.0),
        (190.0, 4.0, 4.0),
        (210.0, 3.5, 3.5),
        (225.0, 1.0, 3.5),
        (250.0, 1.0, 3.5),
        (260.0, 1.0, 1.0),
    ];
    // The outer dielectrics fill the space beside the copper
    let stripline: &[(f64, f64, f64)] = &[
        (10.0, 3.0, 3.0),
        (140.0, 3.0, 3.0),
        (160.0, 3.0, 3.0),
        (180.0, 3.0, 3.0),
        (190.0, 4.0, 4.0),
        (380.0, 4.0, 4.0),
        (390.0, 3.0, 3.0),
        (560.0, 3.0, 3.0),
    ];
    for (is_stripline, heights) in [(false, microstrip), (true, stripline)] {
        let scene = round_broadside(is_stripline, false, None).build().unwrap();
        let er = |x: f64, y: f64| {
            scene.material(scene.eval_dielectric([x * 1e-6, y * 1e-6])).unwrap().epsilon_r
        };
        for &(y, bare, at_trace) in heights {
            let trace_x = if y > if is_stripline { 285.0 } else { 100.0 } { -30.0 } else { 30.0 };
            assert_eq!((er(bare_x, y), er(trace_x, y)), (bare, at_trace), "{is_stripline} at {y}");
        }
        let net = |y: f64| {
            let net = scene.eval_conductor([bare_x * 1e-6, y * 1e-6], 1e-12, 1e-12)?;
            scene.net_name(net)
        };
        let planes = [-40.0, -17.5, 5.0, 565.0, 587.5, 610.0].map(net);
        let gnd = is_stripline.then_some("gnd");
        assert_eq!(planes, [None, gnd, None, None, gnd, None]);
    }
}

#[test]
fn broadside_sheets_lie_on_the_core() {
    let mut config = round_broadside(false, false, None);
    config.stackup.set_all_copper_thickness_m(0.0);
    let copper = copper_nm(&config.build().unwrap());
    let lines: Vec<_> = copper.into_iter().map(|(label, _, corners)| (label, corners)).collect();
    let expected = [
        ("trace_n_lower".to_owned(), vec![[-20_000, 0], [80_000, 0]]),
        ("trace_p".to_owned(), vec![[-80_000, 200_000], [20_000, 200_000]]),
    ];
    assert_eq!(lines, expected);
    assert!(config.solve().unwrap().modes().odd.is_some());
}

/// Every setup meshes without warnings. Both polarities are alike, except in a mirrored pair with an
/// offset: that moves the traces of one polarity together and those of the other apart.
#[test]
fn broadside_meshes_resolve_every_conductor() {
    for setup in LineConfig::presets().into_iter().map(Line2d) {
        if setup.broadside.is_none() {
            continue;
        }
        for offset_m in [0.0, 0.15e-3] {
            let mut config = setup.clone();
            config.broadside = Some(Broadside { offset_m });
            let (scene, discrete, report) = config.mesh().unwrap();
            assert!(report.warnings.is_empty(), "{}: {:?}", setup.label, report.warnings);
            for (net, name) in scene.nets().iter().enumerate() {
                let count = discrete.net_nodes(electrostatic_2d::NetId(net as u32)).len();
                let is_empty = name == "gnd" && !config.has_ground();
                assert_eq!(count == 0, is_empty, "{}: {count} nodes of {name}", setup.label);
            }
            let tem = config.solve().unwrap().cut.tem;
            let c = [0, 1].map(|i| tem.capacitance.get(i, i));
            if offset_m == 0.0 || !config.has_pair_per_layer() {
                assert!((c[0] / c[1] - 1.0).abs() < 1e-3, "{}: {c:?}", setup.label);
            }
        }
    }
}

#[test]
fn broadside_needs_two_signal_layers_that_face_each_other() {
    let setups = LineConfig::presets().into_iter().map(Line2d);
    for setup in setups.filter(|setup| setup.broadside.is_none()) {
        let mut broadside = setup.clone();
        broadside.enable_broadside().unwrap();
        broadside.validate().unwrap();
        let mut back = broadside.clone();
        back.disable_broadside();
        assert_eq!((back.broadside, &back.topology), (None, &setup.topology));
        let z0 = |cfg: &Line2d| {
            let modes = cfg.solve().unwrap().modes();
            modes.single.or(modes.odd).unwrap().z0_ohms
        };
        assert!((z0(&back) / z0(&setup) - 1.0).abs() < 2e-3, "{}", setup.label);

        let signal = pcb_stackup::StackupLayer::signal("Extra", 0.035e-3);
        broadside.stackup.insert_copper_safely(0, signal, &mut None);
        assert!(broadside.validate().unwrap_err().contains("two signal layers"));
    }
    let mut shielded = Line2d(LineConfig {
        stackup: PcbStackup::standard_4layer(0.2e-3, 4.2, 0.8e-3, 4.4, 0.035e-3),
        ..Default::default()
    });
    assert!(shielded.enable_broadside().unwrap_err().contains("no ground between"));
    assert_eq!(shielded.broadside, None);
}

/// A wide guard is as good as a flood. A narrower one holds less of the field, and no guard none.
#[test]
fn impedance_falls_towards_a_flood_as_guards_widen() {
    let z0 = |cfg: &Line2d| cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    let flood = z0(&guarded_line(None));
    let wide = z0(&guarded_line(Some(0.9e-3)));
    let narrow = z0(&guarded_line(Some(0.05e-3)));
    let bare = z0(&Line2d(LineConfig { coplanar_guard: None, ..guarded_line(None).0 }));
    assert!((wide / flood - 1.0).abs() < 1e-3, "wide {wide:.3}, flood {flood:.3}");
    assert!(flood < narrow && narrow < bare, "{flood:.3} < {narrow:.3} < {bare:.3}");
}

#[test]
fn a_changed_scene_solves_alike_here_and_in_the_background() {
    let cfg = Line2d::default();
    let mut scene = cfg.build().unwrap();
    let gnd = scene.net_by_name("gnd").unwrap();
    let (levels, edge) = (cfg.levels().unwrap(), 0.5 * cfg.trace_bottom_width_m());
    let beside =
        Shape2d::rect([edge + 0.2e-3, levels.signal.0], [edge + 0.8e-3, levels.signal.1]);
    scene.add_conductor(gnd, beside);
    let (discrete, report) = cfg.mesher().unwrap().mesh(&scene).unwrap();
    let meshed = (scene, discrete, report);

    let here = cfg.prepare_meshed(meshed.clone()).unwrap().run().unwrap();
    let mut running = cfg.prepare_meshed(meshed).unwrap().start(|| ());
    let there = loop {
        if let Some(results) = running.poll() {
            break results.unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(here.modes(), there.modes());
    assert!(running.poll().is_none(), "the results are handed out once");
    let unchanged = cfg.solve().unwrap().modes().single.unwrap().z0_ohms;
    assert!(here.modes().single.unwrap().z0_ohms < unchanged - 0.1);

    // A pair's config needs a pair's nets
    let pair = bare_pair();
    let error = pair.prepare_meshed(cfg.mesh().unwrap()).err().unwrap();
    assert_eq!(error, "the scene has no net 'sig_p'");
}

#[test]
fn bare_lines_are_accurate_at_their_own_resolution() {
    for preset in [
        Line2d::default(),
        bare_etched_microstrip(),
        bare_pair(),
        bare_stripline(),
        bare_stripline_pair(),
        bare_gcpw(),
    ] {
        let impedance = |config: &Line2d| {
            let modes = config.solve().unwrap().modes();
            modes.single.or(modes.differential()).unwrap().z0_ohms
        };
        let mut fine = preset.clone();
        fine.settings_2d.resolution_m *= 0.25;
        fine.settings_2d.max_cell_m *= 0.5;
        let error = impedance(&preset) / impedance(&fine) - 1.0;
        assert!(error.abs() < 0.004, "{}: {:.2}% off a fine grid", preset.label, error * 100.0);
    }
}

#[test]
fn a_hatched_line_solves_the_same_here_and_on_the_pool() {
    let hatch_below = Some(line_design::PlaneHatch::default());
    let line = Line2d(LineConfig { hatch_below, ..LineConfig::from_preset(LinePreset::MicrostripDifferential) });
    let here = line.solve().unwrap().modes();
    let mut running = line.prepare().unwrap().start(|| ());
    let there = loop {
        if let Some(results) = running.poll() {
            break results.unwrap().modes();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert_eq!(here, there);
    assert!(running.poll().is_none(), "the results are only given once");
}
