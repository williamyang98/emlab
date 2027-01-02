//! Unit tests for analytical RF microstrip and S-parameter reference formulas.

use std::f64::consts::PI;

use rf_math::{
    C0_SI, Complex64, ETA_0_SI, box_resonance_hz, cascaded_line_sparams, coupled_microstrip_kirschning_jensen,
    fft_inplace, ifft_inplace, irfft_real, microstrip_hammerstad_jensen, microstrip_wheeler,
    disc_over_plane_capacitance_f, extract_two_port_network, offset_coax_z0, parallel_plate_impedance, rfft_real, round_coax_z0,
    spheres_capacitance_f, square_coax_z0, two_layer_coax, wire_over_plane_z0,
};

/// What comes back from the end of the line changes `V / I` at a port, but not what is between the two.
#[test]
fn a_section_between_two_ports_is_measured_whatever_the_line_ends_in() {
    const Z0: f64 = 57.0;
    const EPS: f64 = 3.4;
    const SEPARATION_M: f64 = 2.0e-3;
    const DT: f64 = 5.0e-14;
    // A pulse, and 30 % of it that comes back from 5 mm behind the second port
    let delay = |m: f64| m * EPS.sqrt() / C0_SI;
    let pulse = |t: f64| (-((t - 60e-12) / 12e-12).powi(2)).exp();
    let at = |x: f64, half_step: f64| {
        let back = 2.0 * (SEPARATION_M + 5.0e-3) - x;
        let wave = |step: i32, sign: f64| {
            let t = (f64::from(step) + half_step) * DT;
            pulse(t - delay(x)) + sign * 0.3 * pulse(t - delay(back))
        };
        (0..6000).map(|step| if half_step == 0.0 { wave(step, 1.0) } else { wave(step, -1.0) / Z0 }).collect::<Vec<_>>()
    };
    // Currents are half a step later than voltages in FDTD
    let [v1, i1, v2, i2] = [at(0.0, 0.0), at(0.0, 0.5), at(SEPARATION_M, 0.0), at(SEPARATION_M, 0.5)];
    let raw = extract_two_port_network(&v1, &i1, &v2, &i2, DT, SEPARATION_M, Some(50.0), 1, 1 << 16);
    let section = raw.clone().as_symmetric_section(SEPARATION_M);
    let band: Vec<usize> = (0..raw.freqs_hz.len()).filter(|&k| (2e9..25e9).contains(&raw.freqs_hz[k])).collect();
    let furthest = |z: &[Complex64]| band.iter().map(|&k| (z[k].re / Z0 - 1.0).abs()).fold(0.0, f64::max);
    assert!(furthest(&raw.z0_port1) > 0.2, "one port alone also sees the end");
    assert!(furthest(&section.z0_port1) < 1e-3, "{}", furthest(&section.z0_port1));
    for &k in &band {
        assert!((section.eps_eff[k] / EPS - 1.0).abs() < 1e-3);
        // Nothing is lost
        let power = section.s11[k].norm_sqr() + section.s21[k].norm_sqr();
        assert!((power - 1.0).abs() < 1e-9 && section.s11[k].norm() < 0.14);
    }
}

/// `exp(-t / tau)` with a record that ends long before it is over, against its spectrum.
#[test]
fn the_tail_of_a_record_is_added_to_its_spectrum() {
    let (dt, tau) = (1e-12, 1e-9);
    let samples: Vec<f64> = (0..1000).map(|n| (-(n as f64) * dt / tau).exp()).collect();
    let (freqs, v, i) = rf_math::compute_port_spectrum_with_tail(&samples, &samples, dt, 1 << 14);
    let (_, cut_off, _) = rf_math::compute_port_spectrum(&samples, &samples, dt, 1, 1 << 14);
    let error = |found: Complex64, hz: f64| {
        let turn = Complex64::cis(-2.0 * PI * hz * dt) * (-dt / tau).exp();
        (found * (1.0 - turn) - 1.0).norm()
    };
    for k in (0..freqs.len()).filter(|&k| (2e9..100e9).contains(&freqs[k])) {
        assert!(error(v[k], freqs[k]) < 0.006, "{} at {}", error(v[k], freqs[k]), freqs[k]);
        assert!(error(cut_off[k], freqs[k]) > 0.3);
        let aligned = v[k] * Complex64::cis(-PI * freqs[k] * dt);
        assert!((i[k] - aligned).norm() < 1e-9 * aligned.norm());
    }
    assert_eq!(v[0], cut_off[0]);
}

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

#[test]
fn coax_cage_impedance_matches_coax_and_two_wire_limits_and_the_2d_solve() {
    use rf_math::{coax_cage_impedance, coax_cage_impedance_2d};
    let er: f64 = 4.4;
    // Many thin return vias: a solid coaxial outer conductor of radius R.
    let coax = ETA_0_SI / (2.0 * std::f64::consts::PI * er.sqrt()) * (1.0f64 / 0.2).ln();
    let many = coax_cage_impedance(0.2e-3, 1.0e-3, 1.0e-6, 400, er).unwrap();
    assert!((many - coax).abs() / coax < 0.02, "{many} vs {coax}");

    // One return via: the two-wire line, Z0 = (eta / pi sqrt(er)) acosh((d^2 - a^2 - b^2) / 2ab).
    let (a, b, d): (f64, f64, f64) = (0.1e-3, 0.1e-3, 2.0e-3);
    let two_wire = ETA_0_SI / (2.0 * std::f64::consts::PI * er.sqrt())
        * ((d * d - a * a - b * b) / (2.0 * a * b)).acosh();
    let one = coax_cage_impedance(a, d, b, 1, er).unwrap();
    assert!((one - two_wire).abs() / two_wire < 0.01, "{one} vs {two_wire}");

    // The 2D solve converges, agrees with the closed form for thin vias, and reads lower for
    // fat ones (charge crowds onto the facing surfaces).
    let solve = |b: f64, pts| coax_cage_impedance_2d(0.2e-3, 1.15e-3, b, 8, er, pts).unwrap();
    assert!((solve(0.15e-3, 48) - solve(0.15e-3, 128)).abs() < 0.01);
    let thin = coax_cage_impedance(0.2e-3, 2.0e-3, 0.05e-3, 8, er).unwrap();
    let thin_2d = coax_cage_impedance_2d(0.2e-3, 2.0e-3, 0.05e-3, 8, er, 64).unwrap();
    assert!((thin - thin_2d).abs() / thin_2d < 0.005, "{thin} vs {thin_2d}");
    let fat = coax_cage_impedance(0.2e-3, 1.15e-3, 0.15e-3, 8, er).unwrap();
    let fat_2d = solve(0.15e-3, 64);
    assert!(fat > fat_2d && (fat - fat_2d) / fat_2d < 0.05, "{fat} vs {fat_2d}");

    assert!(coax_cage_impedance(0.2e-3, 0.3e-3, 0.15e-3, 8, er).is_err());
    assert!(coax_cage_impedance(0.2e-3, 1.0e-3, 0.5e-3, 8, er).is_err());
}

#[test]
fn tdr_step_impedance_reads_matched_short_and_stepped_loads() {
    use rf_math::tdr_step_impedance;
    let pulse: Vec<f64> = (0..400)
        .map(|n| (-0.5 * ((n as f64 - 40.0) / 6.0).powi(2)).exp())
        .collect();
    let delayed = |gamma: f64, delay: usize| -> Vec<f64> {
        (0..pulse.len())
            .map(|n| n.checked_sub(delay).map_or(0.0, |m| gamma * pulse[m]))
            .collect()
    };
    // Matched: no reflection, 50 ohm throughout.
    let (_, z) = tdr_step_impedance(&pulse, &vec![0.0; pulse.len()], 50.0);
    assert!(z.iter().all(|&z| (z - 50.0).abs() < 1e-9));
    // A 75 ohm section 100 samples down the line: 50 before it, 75 after.
    let gamma = (75.0 - 50.0) / (75.0 + 50.0);
    let (rho, z) = tdr_step_impedance(&pulse, &delayed(gamma, 100), 50.0);
    assert!((z[100] - 50.0).abs() < 1e-6);
    assert!((z[300] - 75.0).abs() < 1e-6, "{}", z[300]);
    assert!((rho[300] - gamma).abs() < 1e-9);
    // A short clamps instead of dividing by zero.
    let (_, z) = tdr_step_impedance(&pulse, &delayed(-1.0, 50), 50.0);
    assert!(z[300] > 0.0 && z[300] < 0.1);
}

#[test]
fn balanis_planar_array_and_patch_formulas_match_textbook_identities() {
    use rf_math::{
        ArrayTaper, array_taper_weights, pearson_correlation, planar_array_factor_power,
        planar_array_progressive_phases, rectangular_patch_efficiency, rectangular_patch_element_factor_power,
        rectangular_patch_resonance_hz, wrap_angle_diff_deg,
    };

    assert_eq!(array_taper_weights(4, ArrayTaper::Uniform), vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(array_taper_weights(4, ArrayTaper::Binomial), vec![1.0, 3.0, 3.0, 1.0]);

    // Steered planar array factor must attain its exact maximum (sum(wx)*sum(wy))^2 at (theta_0, phi_0)
    let k0 = 2.0 * std::f64::consts::PI / 0.03;
    let d = 0.015;
    let th0 = 30.0_f64.to_radians();
    let ph0 = 45.0_f64.to_radians();
    let (bx, by) = planar_array_progressive_phases(k0, d, d, th0, ph0);
    let w = array_taper_weights(4, ArrayTaper::Uniform);
    let af_peak = planar_array_factor_power(d, d, k0, bx, by, &w, &w, th0, ph0);
    assert!((af_peak - 256.0).abs() < 1e-9, "got {af_peak}");

    // Patch element factor is 1.0 at broadside (theta = 0) and 0.0 in the lower hemisphere
    assert!((rectangular_patch_element_factor_power(7.5e-3, 9.0e-3, k0, 0.0, 0.0) - 1.0).abs() < 1e-12);
    assert_eq!(rectangular_patch_element_factor_power(7.5e-3, 9.0e-3, k0, std::f64::consts::PI, 0.0), 0.0);

    // Example 14.1 of Balanis: designed for 10 GHz on RT/duroid 5880, with its rounded dimensions
    let example = rectangular_patch_resonance_hz(9.06e-3, 11.86e-3, 1.588e-3, 2.2);
    assert!((example / 10.0e9 - 1.0).abs() < 0.005, "got {example}");
    // By hand for the patch of the scenarios: Q is 17.3 for what it radiates, 50 for its board and 1410 for its copper
    let efficiency = |tan, ohms| rectangular_patch_efficiency([9.0e-3, 11.4e-3, 0.9e-3], 2.2, tan, ohms, 10.59e9);
    assert!((efficiency(0.0, 0.0) - 1.0).abs() < 1e-12);
    assert!((efficiency(0.02, 0.0) - 1.0 / (1.0 + 17.4 / 50.0)).abs() < 0.005);
    assert!((efficiency(0.0, 0.027) - 1.0 / (1.0 + 17.4 / 1400.0)).abs() < 0.001);
    // A thin patch on air is half a wave long
    let on_air = rectangular_patch_resonance_hz(15.0e-3, 15.0e-3, 1.0e-6, 1.0);
    assert!((on_air / (rf_math::C0_SI / 30.0e-3) - 1.0).abs() < 1e-3, "got {on_air}");

    assert!((pearson_correlation(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-12);
    assert!((wrap_angle_diff_deg(350.0, 10.0) - 20.0).abs() < 1e-12);
}

#[test]
fn cohn_stripline_and_coupled_stripline_match_textbook_limits() {
    use rf_math::{coupled_stripline_cohn, stripline_cohn};

    // Classic 50-ohm zero-thickness FR-4 (er = 4.4) symmetric stripline: W/b ~= 0.456 -> Z0 ~= 50 ohm
    let b = 1.6e-3;
    let sl = stripline_cohn(0.456 * b, 0.5 * b, 4.4, 0.5 * b, 4.4, 0.0).unwrap();
    assert!((sl.z0_ohms - 50.0).abs() < 0.5, "got {}", sl.z0_ohms);
    assert!((sl.eps_eff - 4.4).abs() < 1e-12);

    // Offset stripline has lower Z0 than symmetric stripline of the same total b (closer to one plane)
    let sl_off = stripline_cohn(0.456 * b, 0.25 * b, 4.4, 0.75 * b, 4.4, 0.0).unwrap();
    assert!(sl_off.z0_ohms < sl.z0_ohms);

    // Coupled stripline converges to isolated single stripline at large gap, and Z0e > Z0o at small gap
    let far = coupled_stripline_cohn(0.456 * b, 20.0 * b, b, 4.4, 0.0).unwrap();
    assert!((far.z0_even_ohms - sl.z0_ohms).abs() / sl.z0_ohms < 1e-4);
    assert!((far.z0_odd_ohms - sl.z0_ohms).abs() / sl.z0_ohms < 1e-4);
    assert!(far.coupling_k < 1e-4);

    let tight = coupled_stripline_cohn(0.456 * b, 0.25 * b, b, 4.4, 0.0).unwrap();
    assert!(tight.z0_even_ohms > sl.z0_ohms && tight.z0_odd_ohms < sl.z0_ohms);
    assert!((tight.z_diff_ohms - 2.0 * tight.z0_odd_ohms).abs() < 1e-12);
    assert!((tight.z_common_ohms - 0.5 * tight.z0_even_ohms).abs() < 1e-12);
}

/// H. A. Wheeler, "Transmission-Line Properties of a Strip Line Between Parallel Planes", 1978. It is for any thickness,
/// and shares nothing with Cohn's formula.
fn stripline_wheeler_air(w: f64, b: f64, t: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let x = t / b;
    let m = 2.0 / (1.0 + 2.0 / 3.0 * x / (1.0 - x));
    let edges = (x / (2.0 - x)).powi(2) + (0.0796 * x / (w / b + 1.1 * x)).powf(m);
    let widening = x / (pi * (1.0 - x)) * (1.0 - 0.5 * edges.ln());
    let q = 8.0 / pi / (w / (b - t) + widening);
    30.0 * (1.0 + 0.5 * q * (q + (q * q + 6.27).sqrt())).ln()
}

/// In air, with a plane spacing of 1.
fn stripline_air(w: f64, t: f64) -> f64 {
    let half = 0.5 * (1.0 - t);
    rf_math::stripline_cohn(w, half, 1.0, half, 1.0, t).unwrap().z0_ohms
}

#[test]
fn stripline_matches_wheeler_and_a_fine_2d_solve_for_thick_copper() {
    for t in [0.01, 0.04, 0.1, 0.2] {
        for w in [0.1, 0.2, 0.3, 0.45, 0.7, 1.0, 2.0] {
            let (z0, wheeler) = (stripline_air(w, t), stripline_wheeler_air(w, 1.0, t));
            assert!((z0 / wheeler - 1.0).abs() < 0.006, "w {w} t {t}: {z0} and {wheeler}");
        }
    }
    // From `electrostatic_2d` with cells of 0.0001 at the corners, good to 0.05 %
    for (w, t, solved, limit) in [
        (0.1, 0.02, 176.57, 0.002),
        (0.1, 0.1, 142.63, 0.003),
        (0.3, 0.1, 103.90, 0.001),
        (0.1, 0.2, 118.56, 0.0035),
        (0.45, 0.4, 56.46, 0.001),
        (0.2, 0.4, 75.48, 0.0075),
    ] {
        let z0 = stripline_air(w, t);
        assert!((z0 / solved - 1.0).abs() < limit, "w {w} t {t}: {z0} and {solved}");
    }
}

/// The formula used to change to another one at a width of 0.35 times the gap. A search for a width needs one that only
/// falls.
#[test]
fn stripline_impedance_falls_steadily_with_width_and_thickness() {
    for t in [0.0, 1e-13, 0.01, 0.04, 0.1, 0.2, 0.4] {
        let mut last = stripline_air(0.03, t);
        for k in 1..900 {
            let z0 = stripline_air(0.03 * 1.01f64.powi(k), t);
            // 1 % wider is at most 1 % lower
            assert!((0.989..1.0).contains(&(z0 / last)), "t {t}, step {k}: {last} to {z0}");
            last = z0;
        }
    }
    for w in [0.05, 0.3, 2.0] {
        let z0 = [0.0, 1e-6, 1e-3, 0.01, 0.1, 0.3].map(|t| stripline_air(w, t));
        assert!(z0.is_sorted_by(|a, b| a > b), "{w}: {z0:?}");
        assert!((z0[1] / z0[0] - 1.0).abs() < 1e-3, "{w}: {z0:?}");
    }
}

#[test]
fn box_and_coax_formulas_match_textbook_values() {
    // The standing wave of a cube is as long as the diagonal of its face
    let cube = box_resonance_hz([0.01; 3], [1, 1, 0], 1.0, 1.0);
    assert!((cube / (C0_SI / (0.01 * 2f64.sqrt())) - 1.0).abs() < 1e-12);
    assert!((box_resonance_hz([0.01; 3], [1, 1, 0], 2.0, 2.0) / cube - 0.5).abs() < 1e-12);

    // About 60 ln(b / a)
    assert!((round_coax_z0(1.0, std::f64::consts::E, 1.0) - 59.958).abs() < 1e-3);
    // The square in a square of twice its size has a capacitance of 10.2341 ε per metre
    let capacitance = ETA_0_SI / square_coax_z0(1.0, 2.0, 1.0);
    assert!((capacitance / 10.2341 - 1.0).abs() < 1.5e-4, "{capacitance}");
}

#[test]
fn offset_and_layered_coax_become_the_plain_one_and_a_wire_over_a_plane() {
    let close = |a: f64, b: f64, tol: f64| assert!((a / b - 1.0).abs() < tol, "{a} is not {b}");
    let plain = round_coax_z0(0.5, 1.8, 2.25);
    close(offset_coax_z0(0.5, 1.8, 0.0, 2.25), plain, 1e-12);
    assert!(offset_coax_z0(0.5, 1.8, 0.8, 2.25) < plain);
    // The wall of a huge cable looks flat from a wire that is 3 from it
    let outer = 1e6;
    close(offset_coax_z0(1.0, outer, outer - 3.0, 1.0), wire_over_plane_z0(1.0, 3.0, 1.0), 1e-5);
    // The textbook approximation 60 ln(2 h / a) for a thin wire
    close(wire_over_plane_z0(1.0, 1000.0, 1.0), 59.958 * 2000f64.ln(), 1e-5);

    // The same dielectric twice is one, and the same thickness (as a ratio) of each puts them in series
    let same = two_layer_coax([0.5, 1.0, 1.8], [2.25, 2.25]);
    close(same.z0_ohms, plain, 1e-12);
    close(same.eps_eff, 2.25, 1e-12);
    close(two_layer_coax([1.0, 2.0, 4.0], [3.0, 1.0]).eps_eff, 1.5, 1e-12);
}

#[test]
fn sphere_and_disc_capacitances_match_textbook_values() {
    // A sphere of 1 m on its own has 111.27 pF
    let alone = spheres_capacitance_f(1.0, 1e9, 1.0);
    assert!((alone * 1e12 - 111.265).abs() < 1e-3, "{alone}");
    assert!((spheres_capacitance_f(1.0, 2.0, 3.0) / alone - 6.0).abs() < 1e-6);
    // Far from the plane, a disc has 8 ε a
    let disc = |height: f64| disc_over_plane_capacitance_f(1.0, height, 1.0) * ETA_0_SI * C0_SI;
    assert!((disc(1e4) / 8.0 - 1.0).abs() < 1e-3, "{}", disc(1e4));
    // Near it, it has what Kirchhoff's formula says, which is for low discs
    for (height, tol) in [(0.1, 0.025), (0.05, 0.01), (0.02, 0.004)] {
        let pi = std::f64::consts::PI;
        let kirchhoff = pi / height * (1.0 + 2.0 * height / pi * ((8.0 * pi / height).ln() - 1.0));
        let above = disc(height) / kirchhoff - 1.0;
        assert!((0.0..tol).contains(&above), "{height}: {above}");
    }
}
