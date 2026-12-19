//! Pure-CPU result structures and post-processing (TDR, two-plane via `Z0(f)`, and 2-port
//! S-parameters) for a 3D via simulation.

use std::f64::consts::PI;

use ec_fdtd_3d::MeshSummary;
use rf_math::{
    C0_SI, Complex64, TdrProfile, compute_port_spectrum, median, rfft_real, rfftfreq,
    tdr_distance_m,
};

use crate::config::{TransitionMarker, ViaConfig};

/// Time-domain port waveforms referenced to the pulse peak (`t = 0 ps`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PortVoltages {
    pub time_ps: Vec<f64>,
    pub v1: Vec<f64>,
    pub i1: Vec<f64>,
    pub v2: Vec<f64>,
    pub i2: Vec<f64>,
    pub incident: Vec<f64>,
    pub reflected: Vec<f64>,
}

impl PortVoltages {
    pub fn v1_trace(&self) -> Vec<[f64; 2]> {
        self.time_ps
            .iter()
            .zip(&self.v1)
            .map(|(&t, &v)| [t, v])
            .collect()
    }

    pub fn v2_trace(&self) -> Vec<[f64; 2]> {
        self.time_ps
            .iter()
            .zip(&self.v2)
            .map(|(&t, &v)| [t, v])
            .collect()
    }
}

/// Port-1 Time-Domain Reflectometry (TDR) profile along the entire signal path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TdrResult {
    /// The whole record, with the impedance of each section of [`ViaConfig::tdr_path`].
    pub profile: TdrProfile,
    /// `(round_trip_time_ps, Z_ohms)` cropped to the active window `[-60 ps, t_end_ps]`.
    pub by_time_ps: Vec<[f64; 2]>,
    /// `(distance_mm, Z_ohms)` along the path from port 1, mapped via piecewise phase velocity.
    pub by_distance_mm: Vec<[f64; 2]>,
    /// Ideal piecewise-constant impedance profile `(round_trip_time_ps, Z_ohms)`.
    pub ideal_profile: Vec<[f64; 2]>,
    /// Ideal piecewise-constant impedance profile `(distance_mm, Z_ohms)`.
    pub ideal_profile_distance_mm: Vec<[f64; 2]>,
    /// Predicted discontinuity markers along the path.
    pub transitions: Vec<TransitionMarker>,
    pub t_end_ps: f64,
    /// Median TDR levels in the mid-section windows (entry trace, via core, exit trace).
    pub entry_trace_ohms: Option<f64>,
    pub via_core_ohms: Option<f64>,
    pub exit_trace_ohms: Option<f64>,
    /// Lowest and highest impedance between the ports, traces included, clear of the spikes where
    /// the signal enters and leaves the board.
    pub z_min_ohms: Option<f64>,
    pub z_max_ohms: Option<f64>,
}

/// Two-plane core impedance `Z0(f)` isolated inside the coaxial section.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaImpedanceResult {
    /// `(freq_ghz, Z0_ohms)` over the valid measurement band below core parallel-plate cutoff.
    pub curve_ghz_ohms: Vec<[f64; 2]>,
    /// Median `Z0` across the valid band (requires at least 8 frequency points).
    pub median_z0_ohms: Option<f64>,
    /// Analytical 2D quasi-static cross-section impedance (ohms), when available.
    pub theory_2d_ohms: Option<f64>,
    /// Analytical closed-form impedance of an even return via ring (ohms), when available.
    pub theory_closed_form_ohms: Option<f64>,
    /// Core parallel-plate cutoff frequency (Hz).
    pub core_cutoff_hz: f64,
}

/// 2-port S-parameters referenced to `port_ohms` over the excited pulse bandwidth.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SParamResult {
    pub freqs_ghz: Vec<f64>,
    pub s11: Vec<Complex64>,
    pub s21: Vec<Complex64>,
    pub port_ohms: f64,
}

impl SParamResult {
    pub fn s11_db(&self) -> Vec<[f64; 2]> {
        self.freqs_ghz
            .iter()
            .zip(&self.s11)
            .map(|(&f, &c)| [f, 20.0 * c.norm().max(1e-12).log10()])
            .collect()
    }

    pub fn s21_db(&self) -> Vec<[f64; 2]> {
        self.freqs_ghz
            .iter()
            .zip(&self.s21)
            .map(|(&f, &c)| [f, 20.0 * c.norm().max(1e-12).log10()])
            .collect()
    }

    /// Worst (highest) `|S11|` in dB below `max_freq_ghz`.
    pub fn worst_s11_db_below(&self, max_freq_ghz: f64) -> Option<f64> {
        self.freqs_ghz
            .iter()
            .zip(&self.s11)
            .filter(|&(&f, _)| f <= max_freq_ghz)
            .map(|(_, &c)| 20.0 * c.norm().max(1e-12).log10())
            .reduce(f64::max)
    }

    /// Worst (lowest) `|S21|` in dB below `max_freq_ghz`.
    pub fn worst_s21_db_below(&self, max_freq_ghz: f64) -> Option<f64> {
        self.freqs_ghz
            .iter()
            .zip(&self.s21)
            .filter(|&(&f, _)| f <= max_freq_ghz)
            .map(|(_, &c)| 20.0 * c.norm().max(1e-12).log10())
            .reduce(f64::min)
    }
}

/// Complete post-processed output of a 3D via simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaResults {
    pub dt_s: f64,
    pub steps_completed: usize,
    pub total_steps: usize,
    pub complete: bool,
    pub mesh: MeshSummary,
    pub port_voltages: PortVoltages,
    pub tdr: Option<TdrResult>,
    pub via_impedance: Option<ViaImpedanceResult>,
    pub sparams: Option<SParamResult>,
    /// Largest port voltage over the run's last tenth, as a percentage of the peak.
    pub tail_pct_of_peak: Option<f64>,
    /// Expected impedance of the entry trace (ohms), if available.
    pub microstrip_z0_ohms: Option<f64>,
    pub core_cutoff_hz: f64,
}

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

/// Computes [`ViaResults`] from raw port/probe histories and the originating [`ViaConfig`].
pub(crate) fn compute_results(
    config: &ViaConfig,
    mesh: MeshSummary,
    pulse: &[f32],
    pulse_delay_s: f64,
    steps_completed: usize,
    raw: RawViaSamples,
) -> ViaResults {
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
    let at = |k: usize| transitions[k].round_trip_s * 1e12;
    // Median over the middle `keep` of a section, clear of the steps at its ends
    let section_ohms = |k: usize, keep: f64| {
        let (a, b) = (transitions.get(k)?.round_trip_s, transitions.get(k + 1)?.round_trip_s);
        let (centre, half) = (0.5 * (a + b), 0.5 * keep * (b - a));
        profile.median_ohms(centre - half, centre + half)
    };
    let entry_trace_ohms = section_ohms(0, 0.4);
    let via_core_ohms = section_ohms(2, 0.3);
    let exit_trace_ohms = section_ohms(4, 0.4);

    let t_end_ps = if transitions.len() >= 6 {
        at(5) + 120.0
    } else {
        t_ps(n.saturating_sub(1))
    };
    let by_time_ps: Vec<[f64; 2]> = profile
        .samples()
        .map(|(t, z)| [t * 1e12, z])
        .filter(|p| (-60.0..=t_end_ps).contains(&p[0]))
        .collect();
    let by_distance_mm: Vec<[f64; 2]> = by_time_ps
        .iter()
        .filter(|p| p[0] >= 0.0)
        .map(|&[tp, z]| [tdr_distance_m(&path, tp * 1e-12) * 1e3, z])
        .collect();
    let (z_min_ohms, z_max_ohms) = (transitions.len() >= 6)
        .then(|| {
            let margin = config.tdr_margin_s(&transitions);
            let clear = margin..=transitions[5].round_trip_s - margin;
            let z = profile.samples().filter(|(t, z)| clear.contains(t) && z.is_finite());
            z.fold(None, |range: Option<(f64, f64)>, (_, z)| {
                Some(range.map_or((z, z), |(lo, hi)| (lo.min(z), hi.max(z))))
            })
        })
        .flatten()
        .unzip();

    let theory_2d = config.coax_z0_2d().and_then(Result::ok);
    let theory_cf = config.coax_z0_closed_form().and_then(Result::ok);
    let ms_z = microstrip_z0_ohms.unwrap_or(config.port_ohms);
    let exit_z = config.exit_feed_impedance_ohms().unwrap_or(ms_z);
    // The 2D model only describes a core between two planes, though it has a number for any pair.
    let core_z = theory_2d.filter(|_| config.core_planes().is_some()).unwrap_or(ms_z);
    let ideal_profile = if transitions.len() >= 6 {
        vec![
            [-60.0, config.port_ohms],
            [at(0), config.port_ohms],
            [at(0), ms_z],
            [at(2), ms_z],
            [at(2), core_z],
            [at(3), core_z],
            [at(3), exit_z],
            [at(5), exit_z],
            [at(5), config.port_ohms],
            [t_end_ps, config.port_ohms],
        ]
    } else {
        Vec::new()
    };

    let ideal_profile_distance_mm = if transitions.len() >= 6 {
        let d_at = |k: usize| transitions[k].distance_m * 1e3;
        let d_end = tdr_distance_m(&path, t_end_ps * 1e-12) * 1e3;
        vec![
            [d_at(0), ms_z],
            [d_at(2), ms_z],
            [d_at(2), core_z],
            [d_at(3), core_z],
            [d_at(3), exit_z],
            [d_at(5), exit_z],
            [d_at(5), config.port_ohms],
            [d_end, config.port_ohms],
        ]
    } else {
        Vec::new()
    };

    let tdr = TdrResult {
        profile,
        by_time_ps,
        by_distance_mm,
        ideal_profile,
        ideal_profile_distance_mm,
        transitions,
        t_end_ps,
        entry_trace_ohms,
        via_core_ohms,
        exit_trace_ohms,
        z_min_ohms,
        z_max_ohms,
    };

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
