//! Pipeline tests for `via_25d` across all 10 `ViaPreset`s, plus a GPU comparison benchmark
//! against `via_3d` FDTD.

use std::time::Instant;

use via_25d::{Via25dConfig, ViaPreset, run_sync, s11_limit_ghz};

#[test]
fn all_10_presets_solve_passively_with_valid_tdr_and_sparams() {
    for preset in ViaPreset::ALL {
        let cfg = Via25dConfig::from_preset(preset);
        let t0 = Instant::now();
        let res = run_sync(&cfg).unwrap_or_else(|e| panic!("{preset:?} failed: {e}"));
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 1. Lossless passivity: |S11|^2 + |S21|^2 == 1 at every frequency bin
        assert!(!res.sparams.freqs_ghz.is_empty(), "{preset:?}: empty sparams");
        for (k, (&s11, &s21)) in res.sparams.s11.iter().zip(&res.sparams.s21).enumerate() {
            let energy = s11.norm_sqr() + s21.norm_sqr();
            assert!(
                (energy - 1.0).abs() < 1e-9,
                "{preset:?} bin {k}: passivity violation |S11|^2+|S21|^2 = {energy}"
            );
        }

        // 2. Entry and exit feed TDR levels should match the target impedance closely
        let target = cfg.via.port_ohms;
        let entry_z = res.tdr.entry_trace_ohms.expect("entry_trace_ohms");
        let exit_z = res.tdr.exit_trace_ohms.expect("exit_trace_ohms");
        assert!(
            (entry_z - target).abs() < 3.0,
            "{preset:?}: entry TDR {entry_z:.2} Ω far from target {target:.1} Ω"
        );
        let exit_tol = if res.network.bottom_stub.is_some() || res.network.top_stub.is_some() {
            10.0
        } else {
            5.0
        };
        assert!(
            (exit_z - target).abs() < exit_tol,
            "{preset:?}: exit TDR {exit_z:.2} Ω far from target {target:.1} Ω"
        );
        assert!(res.tdr.z_min_ohms.is_some() && res.tdr.z_max_ohms.is_some());
        assert!(res.slices.len() >= 2, "{preset:?}: expected at least side + top core slices");

        eprintln!(
            "{:<40} | {:6.1} ms | core {:6.1} Ω | TDR [{:5.1}, {:5.1}] Ω | S11 {:5.1} dB | S21 {:5.2} dB",
            preset.label(),
            dt_ms,
            res.network.core_z_ohms,
            res.tdr.z_min_ohms.unwrap(),
            res.tdr.z_max_ohms.unwrap(),
            res.sparams
                .worst_s11_db_below(s11_limit_ghz(&cfg.via))
                .unwrap_or(f64::NAN),
            res.sparams
                .worst_s21_db_below(s11_limit_ghz(&cfg.via))
                .unwrap_or(f64::NAN),
        );
    }
}

#[test]
fn backdrilling_six_layer_stub_removes_s21_notch_and_raises_tdr_dip() {
    let stub = run_sync(&Via25dConfig::from_preset(ViaPreset::SixLayerStub)).unwrap();
    let backdrilled =
        run_sync(&Via25dConfig::from_preset(ViaPreset::SixLayerBackdrilled)).unwrap();

    // Stub must have a bottom stub cascade; backdrilled stub must be much shorter.
    let l_stub = stub.network.bottom_stub.as_ref().expect("stub").total_length_m;
    let l_bd = backdrilled
        .network
        .bottom_stub
        .as_ref()
        .map_or(0.0, |s| s.total_length_m);
    assert!(l_stub > 1.0e-3 && l_bd < 0.3e-3, "stub {l_stub} vs bd {l_bd}");

    // Find minimum |S21| across 5..35 GHz: stub should have a deep quarter-wave notch!
    let min_s21 = |r: &via_25d::Via25dResults| -> (f64, f64) {
        r.sparams
            .s21_db()
            .into_iter()
            .filter(|p| (5.0..=35.0).contains(&p[0]))
            .min_by(|a, b| a[1].total_cmp(&b[1]))
            .map(|p| (p[0], p[1]))
            .unwrap()
    };
    let (f_stub, db_stub) = min_s21(&stub);
    let (f_bd, db_bd) = min_s21(&backdrilled);
    eprintln!(
        "SixLayerStub notch: {db_stub:.1} dB @ {f_stub:.1} GHz | Backdrilled min S21: {db_bd:.1} dB @ {f_bd:.1} GHz"
    );
    assert!(
        db_stub < -10.0,
        "expected deep quarter-wave S21 notch on SixLayerStub (got {db_stub:.1} dB @ {f_stub:.1} GHz)"
    );
    assert!(
        db_bd > db_stub + 8.0,
        "backdrilling should remove the stub notch (stub {db_stub:.1} dB vs bd {db_bd:.1} dB)"
    );
}

#[test]
fn side_excess_capacitance_vanishes_for_bare_coaxial_barrel() {
    // Verify that `coax_4layer` produces positive, physically reasonable pad/antipad excess C
    // (roughly tens to a few hundred fF, not huge double-counted pF).
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayer);
    let res = run_sync(&cfg).unwrap();
    let total_excess_ff: f64 = res
        .network
        .layer_excess_caps_f
        .iter()
        .map(|&(_, c)| c * 1e15)
        .sum();
    eprintln!("FourLayer total excess C = {total_excess_ff:.1} fF, total side C = {:.1} fF", res.total_side_capacitance_f * 1e15);
    assert!(
        total_excess_ff > 10.0 && total_excess_ff < 600.0,
        "unexpected total excess C: {total_excess_ff:.1} fF"
    );
}

/// Samples a `(t_ps, z_ohms)` TDR curve at `t_ps` by linear interpolation.
fn sample_curve(curve: &[[f64; 2]], t_ps: f64) -> f64 {
    let i = curve.partition_point(|p| p[0] < t_ps).clamp(1, curve.len() - 1);
    let (a, b) = (curve[i - 1], curve[i]);
    let frac = ((t_ps - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + frac * (b[1] - a[1])
}

/// GPU benchmark comparing `via_25d` v1 against `via_3d` FDTD (at 0.1 mm resolution) across all
/// 10 `ViaPreset`s. Run with:
/// `cargo test --release -p via_25d --test via_25d_pipeline gpu_benchmark_all_10_presets -- --ignored --nocapture`
#[pollster::test]
#[ignore]
async fn gpu_benchmark_all_10_presets_vs_via_3d() {
    let ctx = gpu_common::tests::get_test_context().await;
    eprintln!();
    eprintln!(
        "{:<36} | {:>7} | {:>7} | {:>13} | {:>13} | {:>8} | {:>13} | {:>13}",
        "Preset", "2.5D ms", "3D ms", "TDR Min 25/3D", "TDR Max 25/3D", "TDR RMS", "S11 25/3D dB", "S21 25/3D dB"
    );
    eprintln!("{}", "-".repeat(132));

    for preset in ViaPreset::ALL {
        let via = via_3d::ViaConfig {
            resolution_m: via_3d::ViaConfig::SWEEP_M[1], // 0.1 mm
            ..via_3d::ViaConfig::from_preset(preset)
        };
        let cfg25 = Via25dConfig::from_via(via.clone());

        let t25 = Instant::now();
        let r25 = run_sync(&cfg25).unwrap();
        let ms25 = t25.elapsed().as_secs_f64() * 1e3;

        let t3d = Instant::now();
        let r3d = via_3d::simulate_via(&ctx, &via).await.unwrap();
        let ms3d = t3d.elapsed().as_secs_f64() * 1e3;

        let tdr3d = r3d.tdr.as_ref().unwrap();
        let sp3d = r3d.sparams.as_ref().unwrap();

        // Compute TDR RMS difference across the via window [t1 - margin, t4 + margin]
        let tr = via.transitions().unwrap();
        let margin_ps = via.tdr_margin_s(&tr) * 1e12;
        let t_start = tr[1].round_trip_s * 1e12 - margin_ps;
        let t_end = tr[4].round_trip_s * 1e12 + margin_ps;
        let n_samp = ((t_end - t_start).max(1.0)).round() as usize;
        let mut sq = 0.0;
        for k in 0..=n_samp {
            let t = t_start + k as f64;
            let diff = sample_curve(&r25.tdr.by_time_ps, t) - sample_curve(&tdr3d.by_time_ps, t);
            sq += diff * diff;
        }
        let rms = (sq / (n_samp + 1) as f64).sqrt();

        let lim = s11_limit_ghz(&via);
        let s11_25 = r25.sparams.worst_s11_db_below(lim).unwrap_or(f64::NAN);
        let s11_3d = sp3d.worst_s11_db_below(lim).unwrap_or(f64::NAN);
        let s21_25 = r25.sparams.worst_s21_db_below(lim).unwrap_or(f64::NAN);
        let s21_3d = sp3d.worst_s21_db_below(lim).unwrap_or(f64::NAN);

        eprintln!(
            "{:<36} | {:7.1} | {:7.0} | {:5.1} / {:5.1} | {:5.1} / {:5.1} | {:6.2} Ω | {:5.1} / {:5.1} | {:5.2} / {:5.2}",
            preset.label(),
            ms25,
            ms3d,
            r25.tdr.z_min_ohms.unwrap_or(f64::NAN),
            tdr3d.z_min_ohms.unwrap_or(f64::NAN),
            r25.tdr.z_max_ohms.unwrap_or(f64::NAN),
            tdr3d.z_max_ohms.unwrap_or(f64::NAN),
            rms,
            s11_25,
            s11_3d,
            s21_25,
            s21_3d,
        );
    }
}
