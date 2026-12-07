//! Unit tests for analytical RF microstrip and S-parameter reference formulas (ported from
//! `test_rf_formulas.py`).

use ec_fdtd_scenarios::rf_math::{
    C0_SI, Complex64, ETA_0_SI, cascaded_line_sparams, coupled_microstrip_kirschning_jensen,
    fft_inplace, ifft_inplace, irfft_real, microstrip_hammerstad_jensen, microstrip_wheeler,
    parallel_plate_impedance, rfft_real,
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

#[test]
fn kirschning_jensen_coupled_microstrip_limits_and_trends() {
    // 1. Large gap limit: Z0e and Z0o must converge to isolated single-strip Z0, k -> 0
    let single = microstrip_hammerstad_jensen(1.5e-3, 0.8e-3, 4.4, 0.0).unwrap();
    let far = coupled_microstrip_kirschning_jensen(1.5e-3, 40.0e-3, 0.8e-3, 4.4, 0.0).unwrap();
    assert!((far.z0_even_ohms - single.z0_ohms).abs() / single.z0_ohms < 0.01);
    assert!((far.z0_odd_ohms - single.z0_ohms).abs() / single.z0_ohms < 0.01);
    assert!(far.coupling_k < 0.005);

    // 2. Air substrate (eps_r = 1.0): both modes must have eps_eff == 1.0 and zero velocity skew
    let air = coupled_microstrip_kirschning_jensen(1.0e-3, 0.5e-3, 0.8e-3, 1.0, 0.0).unwrap();
    assert!((air.eps_eff_even - 1.0).abs() < 1e-9);
    assert!((air.eps_eff_odd - 1.0).abs() < 1e-9);
    assert!(air.modal_velocity_skew.abs() < 1e-9);
    assert!(air.z0_even_ohms > air.z0_odd_ohms);

    // 3. Monotonic coupling & modal impedance split as gap narrows on FR-4
    let tight = coupled_microstrip_kirschning_jensen(1.2e-3, 0.4e-3, 0.8e-3, 4.4, 0.0).unwrap();
    let mid = coupled_microstrip_kirschning_jensen(1.2e-3, 0.8e-3, 0.8e-3, 4.4, 0.0).unwrap();
    let loose = coupled_microstrip_kirschning_jensen(1.2e-3, 1.6e-3, 0.8e-3, 4.4, 0.0).unwrap();

    assert!(tight.z0_even_ohms > mid.z0_even_ohms && mid.z0_even_ohms > loose.z0_even_ohms);
    assert!(tight.z0_odd_ohms < mid.z0_odd_ohms && mid.z0_odd_ohms < loose.z0_odd_ohms);
    assert!(tight.z_diff_ohms < mid.z_diff_ohms && mid.z_diff_ohms < loose.z_diff_ohms);
    assert!(tight.coupling_k > mid.coupling_k && mid.coupling_k > loose.coupling_k);

    // 4. Inhomogeneous FR-4 microstrip: odd mode travels faster than even mode (eps_eff_o < eps_eff_e)
    for m in [tight, mid, loose] {
        assert!(m.eps_eff_odd < m.eps_eff_even);
        assert!(m.vp_odd_m_s > m.vp_even_m_s);
        assert!(m.modal_velocity_skew > 0.0);
        assert!((m.z_diff_ohms - 2.0 * m.z0_odd_ohms).abs() < 1e-12);
        assert!((m.z_common_ohms - 0.5 * m.z0_even_ohms).abs() < 1e-12);
    }
}

#[test]
fn rustfft_forward_inverse_and_real_roundtrip() {
    // Test both power-of-two and non-power-of-two arbitrary lengths
    for n in [17usize, 64, 100] {
        let orig: Vec<Complex64> = (0..n)
            .map(|k| Complex64::new((0.37 * k as f64).sin(), (0.21 * k as f64).cos()))
            .collect();
        let time_energy: f64 = orig.iter().map(|c| c.norm_sqr()).sum();

        let mut buf = orig.clone();
        fft_inplace(&mut buf);

        // Parseval's theorem: sum |X[k]|^2 == N * sum |x[n]|^2
        let freq_energy: f64 = buf.iter().map(|c| c.norm_sqr()).sum();
        assert!(
            (freq_energy / (n as f64) - time_energy).abs() < 1e-10,
            "Parseval mismatch for n={n}"
        );

        ifft_inplace(&mut buf);
        for (k, (a, b)) in orig.iter().zip(buf.iter()).enumerate() {
            assert!(
                (*a - *b).norm() < 1e-12,
                "roundtrip mismatch at n={n}, k={k}: {a:?} vs {b:?}"
            );
        }
    }

    // Real single-sided rfft -> irfft round-trip (with zero-padding)
    let signal: Vec<f64> = (0..37)
        .map(|k| (2.0 * std::f64::consts::PI * 3.0 * (k as f64) / 64.0).cos() + 0.5)
        .collect();
    let (nfft, spec) = rfft_real(&signal, 64);
    assert_eq!(nfft, 64);
    assert_eq!(spec.len(), 33);
    let recovered = irfft_real(&spec, nfft);
    assert_eq!(recovered.len(), nfft);
    for (k, &orig_v) in signal.iter().enumerate() {
        assert!((recovered[k] - orig_v).abs() < 1e-12, "rfft/irfft mismatch at {k}");
    }
    for &pad_v in &recovered[signal.len()..] {
        assert!(pad_v.abs() < 1e-12, "zero-padded tail non-zero: {pad_v}");
    }
}
