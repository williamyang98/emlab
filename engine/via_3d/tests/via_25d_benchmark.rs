//! GPU comparison benchmark: `via_25d` v1 vs `via_3d` FDTD (0.1 mm mesh) across all 10 `ViaPreset`s.
//!
//! Run with:
//! `cargo test --release -p via_3d --test via_25d_benchmark -- --ignored --nocapture`

use std::time::Instant;

use via_25d::{Via25dConfig, ViaPreset, run_sync, s11_limit_ghz};

fn sample_curve(curve: &[[f64; 2]], t_ps: f64) -> f64 {
    let i = curve.partition_point(|p| p[0] < t_ps).clamp(1, curve.len() - 1);
    let (a, b) = (curve[i - 1], curve[i]);
    let frac = ((t_ps - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + frac * (b[1] - a[1])
}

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
            resolution_m: via_3d::ViaConfig::SWEEP_M[1],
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
