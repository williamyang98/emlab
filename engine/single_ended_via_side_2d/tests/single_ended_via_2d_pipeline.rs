use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use single_ended_via_side_2d::{
    InductanceModel, SingleEndedVia2dConfig, SingleEndedVia2dRunner, ViaLayerKind, run_sync,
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
    if let ViaLayerKind::Plane {
        antipad_diameter_m, ..
    } = &mut wide_antipad.copper_layers[1].kind
    {
        *antipad_diameter_m = 0.55e-3;
    }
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
    for layer in &mut big_pads.copper_layers {
        match &mut layer.kind {
            ViaLayerKind::Pad { pad_diameter_m, .. } => *pad_diameter_m = 0.35e-3,
            ViaLayerKind::Plane {
                pad_diameter_m: Some(dp),
                ..
            } => *dp = 0.30e-3,
            _ => {}
        }
    }
    let pad_res = run_sync(&big_pads).unwrap();
    assert!(pad_res.capacitance_f > base_res.capacitance_f);
    assert!(pad_res.z0_ohms < base_res.z0_ohms);

    // 3. Higher dielectric er -> higher C and higher eps_eff
    let mut high_er = base;
    for d in &mut high_er.dielectrics {
        d.epsilon_r = 8.0;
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
    let mut runner = SingleEndedVia2dRunner::start(&cfg, move || {
        c_clone.fetch_add(1, Ordering::SeqCst);
    })
    .unwrap();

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
