use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use transmission_line_2d::{
    LineAnalytics2d, TransmissionLine2dConfig, TransmissionLine2dRunner, run_sync,
};

#[test]
fn microstrip_50ohm_fr4_matches_hammerstad_jensen() {
    let cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z0 = res.z0_ohms().unwrap();
    let eps = res.eps_eff().unwrap();
    let Some(LineAnalytics2d::Microstrip(ref_m)) = res.analytics else {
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

    let z0 = res.z0_ohms().unwrap();
    let eps = res.eps_eff().unwrap();
    let Some(LineAnalytics2d::Stripline(ref_s)) = res.analytics else {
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

    let z_diff = res.z_diff_ohms().unwrap();
    let z_even = res.z_even_ohms().unwrap();
    let z_odd = res.z_odd_ohms().unwrap();
    let Some(LineAnalytics2d::CoupledMicrostrip(ref_m)) = res.analytics else {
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

    let z_diff = res.z_diff_ohms().unwrap();
    let Some(LineAnalytics2d::CoupledStripline(ref_s)) = res.analytics else {
        panic!("expected CoupledStripline analytics");
    };

    let z_diff_err = ((z_diff - ref_s.z_diff_ohms) / ref_s.z_diff_ohms).abs();
    assert!(
        z_diff_err < 0.07,
        "diff stripline Z_diff={z_diff:.2} ohm vs Cohn {:.2} ohm ({:.1}% err)",
        ref_s.z_diff_ohms,
        z_diff_err * 100.0
    );
    assert!((res.eps_eff_odd().unwrap() - 4.4).abs() < 0.02);
    assert!((res.eps_eff_even().unwrap() - 4.4).abs() < 0.02);
}

#[test]
fn trapezoid_etch_increases_impedance_and_gcpw_lowers_impedance() {
    let rect_cfg = TransmissionLine2dConfig::microstrip_50ohm_fr4();
    let trap_cfg = TransmissionLine2dConfig::microstrip_trapezoid_50ohm_fr4();
    let z_rect = run_sync(&rect_cfg).unwrap().z0_ohms().unwrap();
    let z_trap = run_sync(&trap_cfg).unwrap().z0_ohms().unwrap();
    assert!(
        z_trap > z_rect,
        "narrower etched top should increase Z0: trap={z_trap:.2}, rect={z_rect:.2}"
    );

    // Coplanar ground flood adds lateral capacitance, lowering Z0 vs unguarded microstrip
    let gcpw_cfg = TransmissionLine2dConfig::gcpw_50ohm_fr4();
    let mut unguarded = gcpw_cfg.clone();
    unguarded.coplanar_guard = None;
    let z_gcpw = run_sync(&gcpw_cfg).unwrap().z0_ohms().unwrap();
    let z_unguarded = run_sync(&unguarded).unwrap().z0_ohms().unwrap();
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
    let mut runner = TransmissionLine2dRunner::start(&cfg, move || {
        flag.store(true, Ordering::SeqCst);
    })
    .unwrap();

    let res = loop {
        if let Some(r) = runner.poll() {
            break r.unwrap();
        }
        std::thread::yield_now();
    };

    assert!(notified.load(Ordering::SeqCst));
    assert!((res.z0_ohms().unwrap() - expected.z0_ohms().unwrap()).abs() < 1e-12);
    assert!((res.eps_eff().unwrap() - expected.eps_eff().unwrap()).abs() < 1e-12);
}
