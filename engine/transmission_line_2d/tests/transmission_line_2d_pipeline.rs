use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use electrostatic_2d::Shape2d;
use pcb_stackup::{CopperRole, DielectricKind, StackupLayer, StackupLayerKind};
use rf_math::LineAnalytics;
use transmission_line_2d::{
    SignalTopology2d, TransmissionLine2dConfig,  run_sync,
};

#[test]
fn microstrip_50ohm_fr4_matches_hammerstad_jensen() {
    let cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let res = run_sync(&cfg).unwrap();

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
fn stripline_50ohm_fr4_matches_cohn() {
    let cfg = TransmissionLine2dConfig::stripline_50ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z0 = res.modes().single.unwrap().z0_ohms;
    let eps = res.modes().single.unwrap().eps_eff;
    let Some(LineAnalytics::Stripline(ref_s)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected Stripline analytics");
    };

    let z0_err = ((z0 - ref_s.z0_ohms) / ref_s.z0_ohms).abs();
    assert!(
        z0_err < 0.06,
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
fn diff_microstrip_100ohm_fr4_matches_kirschning_jensen() {
    let cfg = TransmissionLine2dConfig::diff_microstrip_100ohm_fr4();
    let res = run_sync(&cfg).unwrap();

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

#[test]
fn diff_stripline_100ohm_fr4_matches_cohn() {
    let cfg = TransmissionLine2dConfig::diff_stripline_100ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z_diff = res.modes().differential().unwrap().z0_ohms;
    let Some(LineAnalytics::CoupledStripline(ref_s)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected CoupledStripline analytics");
    };

    let z_diff_err = ((z_diff - ref_s.z_diff_ohms) / ref_s.z_diff_ohms).abs();
    assert!(
        z_diff_err < 0.07,
        "diff stripline Z_diff={z_diff:.2} ohm vs Cohn {:.2} ohm ({:.1}% err)",
        ref_s.z_diff_ohms,
        z_diff_err * 100.0
    );
    assert!((res.modes().odd.unwrap().eps_eff - 4.4).abs() < 0.02);
    assert!((res.modes().even.unwrap().eps_eff - 4.4).abs() < 0.02);
}

#[test]
fn trapezoid_etch_increases_impedance_and_gcpw_lowers_impedance() {
    let rect_cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let trap_cfg = TransmissionLine2dConfig::microstrip_trapezoid_50ohm_fr4();
    let z_rect = run_sync(&rect_cfg).unwrap().modes().single.unwrap().z0_ohms;
    let z_trap = run_sync(&trap_cfg).unwrap().modes().single.unwrap().z0_ohms;
    assert!(
        z_trap > z_rect,
        "narrower etched top should increase Z0: trap={z_trap:.2}, rect={z_rect:.2}"
    );

    // Coplanar ground flood adds lateral capacitance, lowering Z0 vs unguarded microstrip
    let gcpw_cfg = TransmissionLine2dConfig::gcpw_50ohm_fr4();
    let mut unguarded = gcpw_cfg.clone();
    unguarded.coplanar_guard = None;
    let z_gcpw = run_sync(&gcpw_cfg).unwrap().modes().single.unwrap().z0_ohms;
    let z_unguarded = run_sync(&unguarded).unwrap().modes().single.unwrap().z0_ohms;
    assert!(
        z_gcpw < z_unguarded,
        "GCPW guard flood should lower Z0: gcpw={z_gcpw:.2}, unguarded={z_unguarded:.2}"
    );
}

#[test]
fn background_runner_completes_non_blockingly_and_matches_sync() {
    let cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let expected = run_sync(&cfg).unwrap();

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
    let mut cfg = TransmissionLine2dConfig::stripline_50ohm_fr4();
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
    let mut no_gnd = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let mut active = Some(no_gnd.signal_layer_index);
    no_gnd.stackup.set_copper_role(2, CopperRole::Signal, &mut active);
    assert!(no_gnd.validate().is_err());
    assert!(no_gnd.build().is_err());
}

#[test]
fn stripline_continuous_scene_places_planes_trace_and_dielectrics_accurately() {
    let cfg = TransmissionLine2dConfig::stripline_50ohm_fr4();
    let levels = cfg.stack_y_levels().unwrap();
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
    let mut edited = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let mut active_sig = Some(edited.signal_layer_index);
    assert!(edited.stackup.set_copper_role(0, CopperRole::Plane, &mut active_sig));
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
            kind: DielectricKind::Dielectric,
        };
    }
    edited.topology = SignalTopology2d::SingleEnded { width_m: 0.36e-3 };
    edited.side_margin_m = 2.0e-3;

    let preset = TransmissionLine2dConfig::stripline_50ohm_fr4();
    let levels_edited = edited.stack_y_levels().unwrap();
    let levels_preset = preset.stack_y_levels().unwrap();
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
    use transmission_line_2d::TraceEtch;

    let angle_cfg = TransmissionLine2dConfig::microstrip_trapezoid_50ohm_fr4();
    let w_bot = angle_cfg.trace_bottom_width_m();
    let t_cu = angle_cfg.signal_thickness_m();
    let w_top = angle_cfg.trace_top_width_m();
    assert!(w_top < w_bot, "60° etch should narrow top width");

    // Converting AngleDeg -> TopWidthM -> AngleDeg preserves geometry and solved Z0
    let mut polar_cfg = angle_cfg.clone();
    polar_cfg.trace_etch = angle_cfg.trace_etch.to_top_width_mode(w_bot, t_cu);
    assert!((polar_cfg.trace_etch_angle_deg() - 60.0).abs() < 1e-6);

    let z_angle = run_sync(&angle_cfg).unwrap().modes().single.unwrap().z0_ohms;
    let z_polar = run_sync(&polar_cfg).unwrap().modes().single.unwrap().z0_ohms;
    assert!(
        (z_angle - z_polar).abs() < 1e-6,
        "AngleDeg and equivalent TopWidthM must yield identical Z0: {z_angle:.4} vs {z_polar:.4}"
    );

    // Validation catches W0 > W and pinch-off angles
    let mut invalid_w2 = angle_cfg.clone();
    invalid_w2.trace_etch = TraceEtch::TopWidthM(w_bot * 1.2);
    assert!(invalid_w2.validate().is_err());

    let mut pinch_off = angle_cfg.clone();
    pinch_off.topology = SignalTopology2d::SingleEnded { width_m: 0.04e-3 };
    pinch_off.trace_etch = TraceEtch::AngleDeg(30.0);
    assert!(pinch_off.validate().is_err());
}

#[test]
fn conformal_soldermask_tapers_over_etched_trace() {
    use pcb_stackup::{DielectricKind, PcbStackup};
    use transmission_line_2d::TraceEtch;

    let mut cfg = TransmissionLine2dConfig::microstrip_trapezoid_50ohm_fr4();
    let h_mask = 0.015e-3;
    let er_mask = 3.5_f32;
    cfg.stackup = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, Some((h_mask, er_mask)));
    cfg.signal_layer_index = 1; // L0 = SolderMask, L1 = Signal
    cfg.trace_etch = TraceEtch::AngleDeg(55.0);

    let levels = cfg.stack_y_levels().unwrap();
    let scene = cfg.build().unwrap();
    let y_above_trace = levels.y_sig_hi + 0.5 * h_mask;
    let y_base_coat = levels.y_sig_lo + 0.5 * h_mask;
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
fn guarded_line(guard_width_m: Option<f64>) -> TransmissionLine2dConfig {
    use pcb_stackup::PcbStackup;
    use transmission_line_2d::{CoplanarGuard2d, TraceEtch};

    TransmissionLine2dConfig {
        stackup: PcbStackup::microstrip_2layer(0.1e-3, 4.2, 0.045e-3, Some((0.02e-3, 3.5))),
        signal_layer_index: 1,
        topology: SignalTopology2d::SingleEnded { width_m: 0.15e-3 },
        trace_etch: TraceEtch::AngleDeg(70.0),
        coplanar_guard: Some(CoplanarGuard2d { gap_m: 0.125e-3, guard_width_m }),
        resolution_m: 0.01e-3,
        side_margin_m: 3.0e-3,
        ..TransmissionLine2dConfig::microstrip_50ohm_fr4()
    }
}

/// Guards have the trace's slope on both sides, under an even coat of mask. A flood only has an
/// inner side.
#[test]
fn guards_and_their_mask_slope_like_the_trace() {
    let um = 1e-6;
    let material = |cfg: &TransmissionLine2dConfig, x: f64, y: f64| {
        let scene = cfg.build().unwrap();
        let er = scene.material(scene.eval_dielectric([x, y])).unwrap().epsilon_r;
        (scene.eval_conductor([x, y], 1e-12, 1e-12).is_some(), er)
    };
    let cfg = guarded_line(Some(0.3e-3));
    let levels = cfg.stack_y_levels().unwrap();
    let lean = 45.0 * um / 70f64.to_radians().tan();
    assert!((cfg.side_lean_m() - lean).abs() < 1e-12);
    assert!((cfg.guard_top_width_m().unwrap() - (0.3e-3 - 2.0 * lean)).abs() < 1e-12);

    let just_below_top = levels.y_sig_hi - 0.5 * um;
    let just_above_bottom = levels.y_sig_lo + 0.5 * um;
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
    let edge = 0.2e-3 + flood.side_margin_m - 1.0 * um;
    assert!(material(&flood, edge, just_below_top).0);
    assert!(!material(&flood, inner + 2.0 * um, just_below_top).0);
    assert_eq!(flood.guard_top_width_m(), None);

    // 2 × 16.4 µm of slope doesn't fit in 30 µm
    assert!(guarded_line(Some(0.03e-3)).validate().unwrap_err().contains("too narrow"));
}

/// The setups that the page offers are what their impedance says, also on a finer mesh.
#[test]
fn common_setups_are_matched() {
    for setup in TransmissionLine2dConfig::common_setups() {
        let target = if setup.is_coupled() { 100.0 } else { 50.0 };
        let fine = TransmissionLine2dConfig {
            resolution_m: 0.5 * setup.resolution_m,
            ..setup.clone()
        };
        for config in [&setup, &fine] {
            let results = run_sync(config).unwrap();
            let modes = results.modes();
            let z0 = match modes.single {
                Some(single) => single.z0_ohms,
                None => modes.differential().unwrap().z0_ohms,
            };
            assert!((z0 / target - 1.0).abs() < 0.01, "{}: {z0:.2} ohm", setup.label);
        }
    }
}

/// A wide guard is as good as a flood. A narrower one holds less of the field, and no guard none.
#[test]
fn impedance_falls_towards_a_flood_as_guards_widen() {
    let z0 = |cfg: &TransmissionLine2dConfig| run_sync(cfg).unwrap().modes().single.unwrap().z0_ohms;
    let flood = z0(&guarded_line(None));
    let wide = z0(&guarded_line(Some(0.9e-3)));
    let narrow = z0(&guarded_line(Some(0.05e-3)));
    let bare = z0(&TransmissionLine2dConfig { coplanar_guard: None, ..guarded_line(None) });
    assert!((wide / flood - 1.0).abs() < 1e-3, "wide {wide:.3}, flood {flood:.3}");
    assert!(flood < narrow && narrow < bare, "{flood:.3} < {narrow:.3} < {bare:.3}");
}

#[test]
fn a_changed_scene_solves_alike_here_and_in_the_background() {
    let cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let mut scene = cfg.build().unwrap();
    let gnd = scene.net_by_name("gnd").unwrap();
    let (levels, edge) = (cfg.stack_y_levels().unwrap(), 0.5 * cfg.trace_bottom_width_m());
    let beside =
        Shape2d::rect([edge + 0.2e-3, levels.y_sig_lo], [edge + 0.8e-3, levels.y_sig_hi]);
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
    let unchanged = run_sync(&cfg).unwrap().modes().single.unwrap().z0_ohms;
    assert!(here.modes().single.unwrap().z0_ohms < unchanged - 0.1);

    // A pair's config needs a pair's nets
    let pair = TransmissionLine2dConfig::diff_microstrip_100ohm_fr4();
    let error = pair.prepare_meshed(cfg.mesh().unwrap()).err().unwrap();
    assert_eq!(error, "the scene has no net 'sig_p'");
}

#[test]
fn presets_are_accurate_at_their_own_resolution() {
    use TransmissionLine2dConfig as Config;
    for preset in [
        Config::microstrip_50ohm_fr4(),
        Config::microstrip_trapezoid_50ohm_fr4(),
        Config::diff_microstrip_100ohm_fr4(),
        Config::stripline_50ohm_fr4(),
        Config::diff_stripline_100ohm_fr4(),
        Config::gcpw_50ohm_fr4(),
    ] {
        let impedance = |config: &Config| {
            let modes = run_sync(config).unwrap().modes();
            modes.single.or(modes.differential()).unwrap().z0_ohms
        };
        let mut fine = preset.clone();
        fine.resolution_m *= 0.25;
        fine.max_cell_m *= 0.5;
        let error = impedance(&preset) / impedance(&fine) - 1.0;
        assert!(error.abs() < 0.004, "{}: {:.2}% off a fine grid", preset.label, error * 100.0);
    }
}
