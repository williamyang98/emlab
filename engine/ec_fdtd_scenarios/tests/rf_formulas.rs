//! Unit tests for analytical RF microstrip and S-parameter reference formulas (ported from
//! `test_rf_formulas.py`).

use ec_fdtd_scenarios::rf_math::{
    C0_SI, ETA_0_SI, cascaded_line_sparams, microstrip_hammerstad_jensen, microstrip_wheeler,
    parallel_plate_impedance,
};

#[test]
fn hammerstad_jensen_and_wheeler_agree_on_standard_microstrips() {
    // Classic zero-thickness 50-ohm FR-4 (eps_r = 4.4) microstrip has W/h ~= 1.92
    let hj_50 = microstrip_hammerstad_jensen(1.92e-3, 1.0e-3, 4.4, 0.0).unwrap();
    let wh_50 = microstrip_wheeler(1.92e-3, 1.0e-3, 4.4, 0.0).unwrap();
    assert!((hj_50.z0_ohms - 50.0).abs() < 0.5, "got {}", hj_50.z0_ohms);
    assert!((wh_50.z0_ohms - hj_50.z0_ohms).abs() / hj_50.z0_ohms < 0.02);
    assert!((hj_50.eps_eff - wh_50.eps_eff).abs() / wh_50.eps_eff < 0.02);
    assert!(hj_50.eps_eff > 1.0 && hj_50.eps_eff < 4.4);

    // Air microstrip must have eps_eff == 1.0 and v_phase == c0
    let hj_air = microstrip_hammerstad_jensen(2.0e-3, 1.0e-3, 1.0, 0.0).unwrap();
    assert!((hj_air.eps_eff - 1.0).abs() < 1e-9);
    assert!((hj_air.phase_velocity_m_s - C0_SI).abs() / C0_SI < 1e-9);

    // Wider traces decrease impedance monotonically; nonzero copper thickness lowers Z0 slightly
    let z_narrow = microstrip_hammerstad_jensen(0.5e-3, 1.0e-3, 4.4, 0.0)
        .unwrap()
        .z0_ohms;
    let z_mid = microstrip_hammerstad_jensen(1.86e-3, 1.0e-3, 4.4, 0.0)
        .unwrap()
        .z0_ohms;
    let z_wide = microstrip_hammerstad_jensen(4.0e-3, 1.0e-3, 4.4, 0.0)
        .unwrap()
        .z0_ohms;
    assert!(z_narrow > z_mid && z_mid > z_wide);

    let z_thick = microstrip_hammerstad_jensen(1.86e-3, 1.0e-3, 4.4, 0.1e-3)
        .unwrap()
        .z0_ohms;
    assert!(z_thick < z_mid);
}

#[test]
fn parallel_plate_impedance_exact() {
    let z_air = parallel_plate_impedance(2.0e-3, 1.0e-3, 1.0, 1.0).unwrap();
    assert!((z_air - 0.5 * ETA_0_SI).abs() / (0.5 * ETA_0_SI) < 1e-9);
    let z_fr4 = parallel_plate_impedance(2.0e-3, 1.0e-3, 4.0, 1.0).unwrap();
    assert!((z_fr4 - 0.25 * ETA_0_SI).abs() / (0.25 * ETA_0_SI) < 1e-9);
}

#[test]
fn cascaded_line_sparams_passivity_and_resonances() {
    let z_port = 50.0;
    let z_sec = 25.0;
    let eps_eff: f64 = 4.0;
    let length = 5.0e-3;
    let f_quarter = C0_SI / (4.0 * eps_eff.sqrt() * length);
    let f_half = 2.0 * f_quarter;

    let freqs = [0.0, f_quarter, f_half, 1.5 * f_quarter];
    let (s11, s21) = cascaded_line_sparams(&freqs, z_port, z_sec, eps_eff, length, 0.0, None);

    // Lossless energy conservation: |S11|^2 + |S21|^2 == 1 at every frequency
    for k in 0..freqs.len() {
        let p = s11[k].norm_sqr() + s21[k].norm_sqr();
        assert!((p - 1.0).abs() < 1e-12, "passivity failed at bin {k}: {p}");
    }
    // DC and half-wave resonance: zero reflection, full transmission
    assert!(s11[0].norm() < 1e-12);
    assert!(s11[2].norm() < 1e-12);
    assert!((s21[2].norm() - 1.0).abs() < 1e-12);

    // Quarter-wave peak reflection magnitude
    let expected_peak = (z_sec / z_port - z_port / z_sec).abs() / (z_sec / z_port + z_port / z_sec);
    assert!((s11[1].norm() - expected_peak).abs() / expected_peak < 1e-12);
}
