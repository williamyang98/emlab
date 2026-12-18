use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use pcb_stackup::{CopperContent, StackupLayer, StackupLayerKind};
use single_ended_via_side_2d::{
    InductanceModel, SingleEndedVia2dConfig, run_sync,
};

#[test]
fn standard_3layer_via_solves_consistently_and_satisfies_energy_identity() {
    let cfg = SingleEndedVia2dConfig::standard_3layer_fr4();
    let res = run_sync(&cfg).unwrap();

    assert!(res.solution.max_residual() < 1e-10);
    assert!(res.capacitance_f > 5e-15 && res.capacitance_f < 1e-12);
    assert!(res.inductance_h > 50e-12 && res.inductance_h < 1e-9);
    assert!(res.z0_ohms > 10.0 && res.z0_ohms < 150.0);
    assert!(res.eps_eff > 1.5 && res.eps_eff < 4.2);

    // Exact consistency between charge-derived C and cylindrical field energy 2*W / V^2
    let c_energy = 2.0 * res.solution.field_energy();
    assert!(
        ((res.capacitance_f - c_energy) / res.capacitance_f).abs() < 1e-10,
        "charge C={} vs energy C={c_energy}",
        res.capacitance_f
    );

    // Exact identity checks on derived metrics
    assert!((res.z0_ohms - (res.inductance_h / res.capacitance_f).sqrt()).abs() < 1e-12);
    assert!((res.propagation_delay_s - (res.inductance_h * res.capacitance_f).sqrt()).abs() < 1e-18);
    assert!(
        (res.resonant_freq_hz - 1.0 / (2.0 * std::f64::consts::PI * res.propagation_delay_s)).abs()
            < 1.0
    );
    // For DB=0.15mm, TB=0.5oz (17.5um), h=0.405mm, copper sigma=5.96e7 S/m => R_DC ~ 933 uOhm
    assert!(
        (res.dc_resistance_ohms - 933e-6).abs() < 20e-6,
        "R_DC = {:.2} uOhm",
        res.dc_resistance_ohms * 1e6
    );
}

#[test]
fn via_geometry_sensitivity_trends() {
    let base = SingleEndedVia2dConfig::standard_3layer_fr4();
    let base_res = run_sync(&base).unwrap();

    // 1. Larger antipad -> lower capacitance -> higher Z0
    let mut wide_antipad = base.clone();
    wide_antipad.copper_specs[1].antipad_diameter_m = 0.55e-3;
    let wide_res = run_sync(&wide_antipad).unwrap();
    assert!(
        wide_res.capacitance_f < base_res.capacitance_f,
        "larger antipad should reduce C: {} vs {}",
        wide_res.capacitance_f,
        base_res.capacitance_f
    );
    assert!(wide_res.z0_ohms > base_res.z0_ohms);

    // 2. Larger pads -> higher capacitance -> lower Z0
    let mut big_pads = base.clone();
    big_pads.copper_specs[0].pad_diameter_m = Some(0.35e-3);
    big_pads.copper_specs[1].pad_diameter_m = Some(0.30e-3);
    big_pads.copper_specs[2].pad_diameter_m = Some(0.35e-3);
    let pad_res = run_sync(&big_pads).unwrap();
    assert!(pad_res.capacitance_f > base_res.capacitance_f);
    assert!(pad_res.z0_ohms < base_res.z0_ohms);

    // 3. Higher dielectric er -> higher C and higher eps_eff
    let mut high_er = base;
    for l in &mut high_er.stackup.layers {
        if let StackupLayerKind::Dielectric { epsilon_r, .. } = &mut l.kind {
            *epsilon_r = 8.0;
        }
    }
    let er_res = run_sync(&high_er).unwrap();
    assert!(er_res.capacitance_f > base_res.capacitance_f);
    assert!(er_res.eps_eff > base_res.eps_eff);
}

#[test]
fn four_layer_via_and_inductance_models() {
    let mut cfg = SingleEndedVia2dConfig::standard_4layer_fr4();
    for model in InductanceModel::ALL {
        cfg.inductance_model = model;
        let res = run_sync(&cfg).unwrap();
        assert!(res.inductance_h > 0.0 && res.inductance_h.is_finite());
        assert!(res.z0_ohms > 0.0 && res.z0_ohms.is_finite());
    }
}

#[test]
fn background_runner_completes_non_blockingly_and_matches_sync() {
    let cfg = SingleEndedVia2dConfig::standard_3layer_fr4();
    let expected = run_sync(&cfg).unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let c_clone = Arc::clone(&calls);
    let mut runner = cfg.prepare().unwrap().start(move || {
        c_clone.fetch_add(1, Ordering::SeqCst);
    });

    let res = loop {
        if let Some(r) = runner.poll() {
            break r.unwrap();
        }
        std::thread::yield_now();
    };

    assert!(calls.load(Ordering::SeqCst) >= 2);
    assert!((res.capacitance_f - expected.capacitance_f).abs() < 1e-24);
    assert!((res.z0_ohms - expected.z0_ohms).abs() < 1e-12);
}

#[test]
fn via_rejects_invalid_stackup_and_preserves_scene_geometry() {
    // Negative validation: no Ground plane -> rejected
    let mut no_plane = SingleEndedVia2dConfig::standard_3layer_fr4();
    let mut active = None;
    no_plane.stackup.set_copper_content(3, CopperContent::SIGNAL, &mut active);
    assert!(no_plane.validate().is_err());

    // Negative validation: antipad <= pad -> rejected
    let mut bad_anti = SingleEndedVia2dConfig::standard_3layer_fr4();
    bad_anti.copper_specs[1].antipad_diameter_m = 0.20e-3;
    assert!(bad_anti.validate().is_err());

    // ContinuousScene2d geometric invariants on standard_3layer_fr4:
    let cfg = SingleEndedVia2dConfig::standard_3layer_fr4();
    let spans = cfg.layer_z_spans().unwrap();
    let scene = cfg.build().unwrap();
    let gnd = scene.net_by_name("gnd").unwrap();
    let via = scene.net_by_name("via").unwrap();
    let mid_z = |idx: usize| 0.5 * (spans[idx].0 + spans[idx].1);

    // Barrel wall at r = 0.068 mm (between r_in=0.0575 and r_out=0.075) is `via` across height
    assert_eq!(scene.eval_conductor([0.068e-3, mid_z(3)], 0.0, 0.0), Some(via));
    // Inner plane (L3): inside antipad (r=0.15 mm) is dielectric (no conductor), outside (r=0.5 mm) is `gnd`
    assert_eq!(scene.eval_conductor([0.15e-3, mid_z(3)], 0.0, 0.0), None);
    assert_eq!(scene.eval_conductor([0.50e-3, mid_z(3)], 0.0, 0.0), Some(gnd));
    let er_antipad = scene.material(scene.eval_dielectric([0.15e-3, mid_z(3)])).unwrap().epsilon_r;
    assert!((er_antipad - 4.1).abs() < 1e-4, "antipad void must be filled with dielectric, got {er_antipad}");

    // Structural edit: insert another Ground plane and sync_copper_specs -> still valid and builds cleanly
    let mut edited = cfg.clone();
    edited
        .stackup
        .insert_copper_safely(4, StackupLayer::plane("GND Plane", 0.035e-3), &mut active);
    edited.sync_copper_specs();
    assert!(edited.validate().is_ok());
    assert!(edited.build().is_ok());
}

#[test]
fn presets_are_accurate_at_their_own_resolution() {
    use SingleEndedVia2dConfig as Config;
    for preset in [Config::standard_3layer_fr4(), Config::standard_4layer_fr4()] {
        let mut fine = preset.clone();
        fine.resolution_m *= 0.25;
        fine.max_cell_m *= 0.5;
        let capacitance = |config| run_sync(config).unwrap().capacitance_f;
        let error = capacitance(&preset) / capacitance(&fine) - 1.0;
        assert!(error.abs() < 0.004, "{}: {:.2}% off a fine grid", preset.label, error * 100.0);
    }
}
