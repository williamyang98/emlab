//! Pure-CPU result post-processing (TDR, two-plane via `Z0(f)`, and 2-port S-parameters) for a
//! 3D via simulation.

use std::f64::consts::PI;

use ec_fdtd_3d::MeshSummary;
use rf_math::{C0_SI, Complex64, TdrProfile, compute_port_spectrum, median, rfft_real, rfftfreq};
pub use via_design::results::{
    PortVoltages, SParamResult, TdrResult, ViaImpedanceResult, ViaResults,
};

use crate::config::{FeedEnd, ViaConfig};

/// Weight on each record's last quarter: a cosine taper to zero, so residual core parallel-plate
/// ringing does not leak across the spectrum.
pub(crate) fn tail_taper(n: usize) -> impl Fn(usize) -> f64 {
    let start = n - n / 4;
    let len = (n - start).max(1) as f64;
    move |k| {
        if k < start {
            1.0
        } else {
            0.5 * (1.0 + (PI * (k - start) as f64 / len).cos())
        }
    }
}

/// Zero-padded FFT length for the two-plane core spectra: bins at most 0.25 GHz apart at any
/// `dt`, so finer meshes keep enough points in the narrow valid band for a median.
fn core_spectrum_nfft(dt_s: f64) -> usize {
    const MAX_BIN_HZ: f64 = 0.25e9;
    ((1.0 / (dt_s * MAX_BIN_HZ)).ceil() as usize)
        .next_power_of_two()
        .max(1 << 15)
}

/// One core voltage path's legs, each as (sign, samples).
pub(crate) type PathSamples = Vec<(f64, Vec<f64>)>;

pub(crate) enum RawCoaxSamples {
    /// Per measurement plane, each voltage path's legs, then the current loop.
    SingleEnded([Vec<PathSamples>; 2], [Vec<f64>; 2]),
    Differential {
        v_diff: [Vec<f64>; 2],
        i_p: [Vec<f64>; 2],
        i_n: [Vec<f64>; 2],
    },
}

/// Raw probe samples extracted from a [`ViaSimulation`](crate::ViaSimulation) for pure-CPU
/// post-processing.
pub(crate) struct RawViaSamples {
    pub v1: Vec<f64>,
    pub i1: Vec<f64>,
    pub v2: Vec<f64>,
    pub i2: Vec<f64>,
    /// Optional two-plane core probes.
    pub coax: Option<RawCoaxSamples>,
}

/// Whether the ports measure in opposite directions. Each measures upwards, which is from the plane to the trace if the
/// plane is below, and from the trace to the plane if it is above.
fn are_ports_opposite(config: &ViaConfig) -> bool {
    let is_plane_above = |end| config.feed(end).is_some_and(|feed| feed.ref_z_m > feed.z_m);
    is_plane_above(FeedEnd::Entry) != is_plane_above(FeedEnd::Exit)
}

/// Computes [`ViaResults`] from raw port/probe histories and the originating [`ViaConfig`].
pub(crate) fn compute_results(
    config: &ViaConfig,
    mesh: MeshSummary,
    pulse: &[f32],
    pulse_delay_s: f64,
    steps_completed: usize,
    mut raw: RawViaSamples,
) -> ViaResults {
    if are_ports_opposite(config) {
        raw.v2.iter_mut().chain(&mut raw.i2).for_each(|value| *value = -*value);
    }
    let dt = mesh.dt_s;
    let total_steps = pulse.len();
    let n = raw.v1.len().min(raw.v2.len()).min(total_steps);
    let t_ps = |k: usize| (k as f64 * dt - pulse_delay_s) * 1e12;

    let time_ps: Vec<f64> = (0..n).map(t_ps).collect();
    // Single-ended: V_inc = 0.5 * V_open.
    // Differential (+V_open on P, -V_open on N): V_inc_diff = V_inc_p - V_inc_n = 1.0 * V_open.
    let inc_scale = if config.is_differential() { 1.0 } else { 0.5 };
    let incident: Vec<f64> = pulse[..n]
        .iter()
        .map(|&v| inc_scale * f64::from(v))
        .collect();
    let reflected: Vec<f64> = (0..n).map(|k| raw.v1[k] - incident[k]).collect();
    let port_voltages = PortVoltages {
        time_ps,
        v1: raw.v1[..n].to_vec(),
        i1: raw.i1[..raw.i1.len().min(n)].to_vec(),
        v2: raw.v2[..n].to_vec(),
        i2: raw.i2[..raw.i2.len().min(n)].to_vec(),
        incident,
        reflected,
    };

    let microstrip_z0_ohms = config.feed_impedance_ohms().ok();
    let core_cutoff_hz = config.core_cutoff_hz();
    let complete = n >= total_steps && total_steps > 0;

    if !complete {
        return ViaResults {
            dt_s: dt,
            steps_completed,
            total_steps,
            complete: false,
            mesh,
            port_voltages,
            tdr: None,
            via_impedance: None,
            sparams: None,
            tail_pct_of_peak: None,
            microstrip_z0_ohms,
            core_cutoff_hz,
        };
    }

    // 1. TDR along the entire path from port 1
    let path = config.tdr_path().unwrap_or_default();
    let transitions = config.transitions().unwrap_or_default();
    let profile = TdrProfile::new(
        &port_voltages.incident,
        &port_voltages.reflected,
        dt,
        pulse_delay_s,
        config.port_ohms,
        &path,
    );
    let tdr = TdrResult::from_profile(
        config,
        profile,
        &path,
        transitions,
        t_ps(n.saturating_sub(1)),
        microstrip_z0_ohms,
    );

    let theory_2d = config.coax_z0_2d().and_then(Result::ok);
    let theory_cf = config.coax_z0_closed_form().and_then(Result::ok);

    // 2. Two-plane core impedance Z0(f) (or Z_diff(f)), when core probes were present
    let via_impedance = raw.coax.map(|coax_raw| {
        let taper = tail_taper(n);
        let tapered_pair = match coax_raw {
            RawCoaxSamples::SingleEnded([p1, p2], [i1, i2]) => {
                let short = p1
                    .iter()
                    .chain(&p2)
                    .flatten()
                    .map(|(_, v)| v)
                    .chain([&i1, &i2])
                    .any(|s| s.len() < n);
                let ok = !short && !p1.is_empty() && p1.len() == p2.len();
                ok.then(|| {
                    // Each path's legs sum to the barrel-to-via voltage; average the paths.
                    let average = |p: &[Vec<(f64, Vec<f64>)>]| -> Vec<f64> {
                        let scale = 1.0 / p.len() as f64;
                        (0..n)
                            .map(|t| {
                                let sum: f64 =
                                    p.iter().flatten().map(|(sign, v)| sign * v[t]).sum();
                                scale * sum * taper(t)
                            })
                            .collect()
                    };
                    let tapered = |i: &[f64]| -> Vec<f64> { (0..n).map(|t| i[t] * taper(t)).collect() };
                    (average(&p1), average(&p2), tapered(&i1), tapered(&i2))
                })
            }
            RawCoaxSamples::Differential { v_diff, i_p, i_n } => {
                let ok = ![&v_diff[0], &v_diff[1], &i_p[0], &i_p[1], &i_n[0], &i_n[1]]
                    .into_iter()
                    .any(|s| s.len() < n);
                ok.then(|| {
                    let v1: Vec<f64> = (0..n).map(|t| -v_diff[0][t] * taper(t)).collect();
                    let v2: Vec<f64> = (0..n).map(|t| -v_diff[1][t] * taper(t)).collect();
                    let i1: Vec<f64> = (0..n)
                        .map(|t| 0.5 * (i_p[0][t] - i_n[0][t]) * taper(t))
                        .collect();
                    let i2: Vec<f64> = (0..n)
                        .map(|t| 0.5 * (i_p[1][t] - i_n[1][t]) * taper(t))
                        .collect();
                    (v1, v2, i1, i2)
                })
            }
        };

        let (curve_ghz_ohms, median_z0_ohms) = if let Some((v1, v2, i1, i2)) = tapered_pair {
            let nfft = core_spectrum_nfft(dt);
            let (freqs, v1f, i1f) = compute_port_spectrum(&v1, &i1, dt, 1, nfft);
            let (_, v2f, i2f) = compute_port_spectrum(&v2, &i2, dt, 1, nfft);
            let separation = config.core_thickness_m() / 2.0;
            let beta_l = |f: f64| {
                2.0 * PI * f * f64::from(config.core_er()).sqrt() * separation / C0_SI
            };
            let band = 0.05 * config.f_max_hz..=0.85 * core_cutoff_hz;
            let sq = |c: Complex64| c * c;
            let curve: Vec<[f64; 2]> = (0..freqs.len())
                .filter(|&k| band.contains(&freqs[k]) && beta_l(freqs[k]).sin().abs() >= 0.7)
                .map(|k| {
                    let z0 = ((sq(v1f[k]) - sq(v2f[k])) / (sq(i1f[k]) - sq(i2f[k])))
                        .sqrt()
                        .re;
                    [freqs[k] * 1e-9, z0]
                })
                .collect();
            let values: Vec<f64> = curve.iter().map(|p| p[1]).collect();
            let z0 = (values.len() >= 8).then(|| median(&values));
            (curve, z0)
        } else {
            (Vec::new(), None)
        };
        ViaImpedanceResult {
            curve_ghz_ohms,
            median_z0_ohms,
            theory_2d_ohms: theory_2d,
            theory_closed_form_ohms: theory_cf,
            core_cutoff_hz,
        }
    });

    // 3. 2-port S-parameters over the pulse band
    let taper = tail_taper(n);
    let tapered =
        |x: &[f64]| -> Vec<f64> { x.iter().enumerate().map(|(t, &v)| v * taper(t)).collect() };
    let (nfft, a) = rfft_real(&port_voltages.incident, 1 << 14);
    let (_, b1) = rfft_real(&tapered(&port_voltages.reflected), nfft);
    let (_, b2) = rfft_real(&tapered(&port_voltages.v2), nfft);
    let freqs = rfftfreq(nfft, dt);
    let band = |f: f64| (0.25e9..=config.f_max_hz).contains(&f);
    let (mut freqs_ghz, mut s11, mut s21) = (Vec::new(), Vec::new(), Vec::new());
    for k in (0..freqs.len()).filter(|&k| band(freqs[k])) {
        freqs_ghz.push(freqs[k] * 1e-9);
        s11.push(b1[k] / a[k]);
        s21.push(b2[k] / a[k]);
    }
    let sparams = SParamResult {
        freqs_ghz,
        s11,
        s21,
        port_ohms: config.port_ohms,
    };

    // 4. Ring-down check
    let peak = port_voltages
        .v1
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let tail = port_voltages.v1[n * 9 / 10..n]
        .iter()
        .chain(&port_voltages.v2[n * 9 / 10..n])
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let tail_pct_of_peak = 100.0 * tail / peak.max(f64::MIN_POSITIVE);

    ViaResults {
        dt_s: dt,
        steps_completed,
        total_steps,
        complete: true,
        mesh,
        port_voltages,
        tdr: Some(tdr),
        via_impedance,
        sparams: Some(sparams),
        tail_pct_of_peak: Some(tail_pct_of_peak),
        microstrip_z0_ohms,
        core_cutoff_hz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_spectrum_bins_stay_fine_as_dt_shrinks() {
        for dt in [6.5e-14, 3.269e-14, 2.540e-14, 0.8e-14] {
            let nfft = core_spectrum_nfft(dt);
            assert!(nfft.is_power_of_two() && nfft >= 1 << 15);
            assert!(1.0 / (nfft as f64 * dt) <= 0.25e9, "dt {dt}");
        }
    }

    /// What arrives at port 2 has the sign of what was sent, on whichever side of the traces their planes are.
    #[test]
    fn port_2_has_the_sign_of_port_1() {
        use crate::ViaPreset;
        let pulse: Vec<f32> = (0..4096).map(|k| (-0.5 * ((k as f32 - 1000.0) / 200.0).powi(2)).exp()).collect();
        let sent: Vec<f64> = pulse.iter().map(|&p| f64::from(p)).collect();
        for (preset, measured) in [
            // From a plane below the trace to one above it
            (ViaPreset::FourLayer, -1.0),
            (ViaPreset::FourLayerDifferential, -1.0),
            // Both below
            (ViaPreset::FourLayerToInner, 1.0),
            // From above to below
            (ViaPreset::SixLayerStriplineToStripline, -1.0),
        ] {
            let config = ViaConfig::from_preset(preset);
            let upwards: Vec<f64> = sent.iter().map(|v| measured * v).collect();
            let raw =
                RawViaSamples { v1: sent.clone(), i1: sent.clone(), v2: upwards.clone(), i2: upwards, coax: None };
            let mesh = MeshSummary {
                grid_size: [1; 3],
                cells: 1,
                min_cell_m: 1e-4,
                max_cell_m: 1e-4,
                dt_s: 5e-14,
                warnings: Vec::new(),
            };
            let results = compute_results(&config, mesh, &pulse, 1000.0 * 5e-14, pulse.len(), raw);
            assert_eq!(results.port_voltages.v2, sent, "{preset:?}");
            assert_eq!(results.port_voltages.i2, sent, "{preset:?}");
            assert!(results.sparams.unwrap().s21[0].re > 0.0, "{preset:?}");
        }
    }

    /// The ideal sections only step to the 2D model's core where it describes one.
    #[test]
    fn ideal_core_needs_two_planes() {
        use crate::ViaPreset;
        let steps = 8192;
        let dt_s = 5e-14;
        let pulse: Vec<f32> =
            (0..steps).map(|k| (-0.5 * ((k as f32 - 1000.0) / 200.0).powi(2)).exp()).collect();
        for (preset, has_model) in
            [(ViaPreset::FourLayerDifferential, true), (ViaPreset::TwoLayerDifferential, false)]
        {
            let config = ViaConfig::from_preset(preset);
            // A matched pair: nothing comes back.
            let v1: Vec<f64> = pulse.iter().map(|&p| f64::from(p)).collect();
            let i1 = v1.iter().map(|v| v / config.port_ohms).collect();
            let raw = RawViaSamples { v1, i1, v2: vec![0.0; steps], i2: vec![0.0; steps], coax: None };
            let mesh = MeshSummary {
                grid_size: [1; 3],
                cells: 1,
                min_cell_m: 1e-4,
                max_cell_m: 1e-4,
                dt_s,
                warnings: Vec::new(),
            };
            let results = compute_results(&config, mesh, &pulse, 1000.0 * dt_s, steps, raw);
            let tdr = results.tdr.unwrap();
            let model = config.coax_z0_2d().unwrap().unwrap();
            for ideal in [&tdr.ideal_profile, &tdr.ideal_profile_distance_mm] {
                assert!(!ideal.is_empty());
                assert_eq!(ideal.iter().any(|p| p[1] == model), has_model, "{preset:?}: {ideal:?}");
            }
        }
    }
}
