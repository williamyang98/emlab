//! Pure-CPU result structures and post-processing (TDR, two-plane via `Z0(f)`, and 2-port
//! S-parameters) for a 3D via simulation.

use std::f64::consts::PI;

use ec_fdtd_3d::MeshReport;
use rf_math::{
    C0_SI, Complex64, compute_port_spectrum, median, rfft_real, rfftfreq, tdr_step_impedance,
};

use crate::config::{TransitionMarker, VOLTAGE_PATHS, ViaConfig};

/// Mesh statistics recorded when the [`DiscreteScene`](ec_fdtd_3d::DiscreteScene) was built.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaMeshSummary {
    pub grid_size: [usize; 3],
    pub cells: usize,
    pub min_cell_m: f64,
    pub max_cell_m: f64,
    pub dt_s: f64,
    pub warnings: Vec<String>,
}

impl ViaMeshSummary {
    pub fn from_report(report: &MeshReport, dt_s: f64) -> Self {
        let spacing = &report.grid.spacing;
        let (min_cell_m, max_cell_m) = spacing
            .x
            .iter()
            .chain(&spacing.y)
            .chain(&spacing.z)
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), &d| {
                (lo.min(d), hi.max(d))
            });
        let s = report.grid.size;
        Self {
            grid_size: [s.x, s.y, s.z],
            cells: s.x * s.y * s.z,
            min_cell_m,
            max_cell_m,
            dt_s,
            warnings: report.warnings.clone(),
        }
    }
}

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

/// Post-processed TDR impedance statistics for one physical section along the via path.
#[derive(Clone, Debug, PartialEq)]
pub struct TdrRegionStats {
    pub name: &'static str,
    pub t_start_ps: f64,
    pub t_end_ps: f64,
    pub d_start_mm: f64,
    pub d_end_mm: f64,
    pub sample_count: usize,
    pub min_ohms: f64,
    pub mean_ohms: f64,
    pub max_ohms: f64,
    pub std_ohms: f64,
}

impl TdrRegionStats {
    #[inline]
    pub fn x_range(&self, by_distance: bool) -> (f64, f64) {
        if by_distance {
            (self.d_start_mm, self.d_end_mm)
        } else {
            (self.t_start_ps, self.t_end_ps)
        }
    }
}

/// Port-1 Time-Domain Reflectometry (TDR) profile along the entire signal path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TdrResult {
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
    /// Post-processed impedance statistics for each physical section between transitions.
    pub regions: Vec<TdrRegionStats>,
    /// Post-processed impedance statistics across the entire port-1 to port-2 path.
    pub overall_stats: Option<TdrRegionStats>,
    pub t_end_ps: f64,
    /// Median TDR levels in the mid-section windows (top microstrip, core, bottom microstrip).
    pub top_microstrip_ohms: Option<f64>,
    pub coax_section_ohms: Option<f64>,
    pub bottom_microstrip_ohms: Option<f64>,
    /// Minimum and maximum impedance observed between port 1 and port 2.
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
    /// Analytical closed-form cage impedance (ohms), when available.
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
    pub mesh: ViaMeshSummary,
    pub port_voltages: PortVoltages,
    pub tdr: Option<TdrResult>,
    pub via_impedance: Option<ViaImpedanceResult>,
    pub sparams: Option<SParamResult>,
    /// Largest port voltage over the run's last tenth, as a percentage of the peak.
    pub tail_pct_of_peak: Option<f64>,
    /// Expected microstrip impedance from Hammerstad–Jensen (ohms), if available.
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

/// Median of the `[from_ps, to_ps)` part of a `(ps, value)` trace.
pub(crate) fn window_median(trace: &[[f64; 2]], from_ps: f64, to_ps: f64) -> Option<f64> {
    let values: Vec<f64> = trace
        .iter()
        .filter(|p| (from_ps..to_ps).contains(&p[0]))
        .map(|p| p[1])
        .collect();
    (!values.is_empty()).then(|| median(&values))
}

fn compute_region_stats(
    name: &'static str,
    full_tdr: &[[f64; 2]],
    t_start_ps: f64,
    t_end_ps: f64,
    d_start_mm: f64,
    d_end_mm: f64,
) -> Option<TdrRegionStats> {
    let mut count = 0usize;
    let mut sum = 0.0f64;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for &[tp, z] in full_tdr {
        if tp >= t_start_ps && tp <= t_end_ps && z.is_finite() {
            count += 1;
            sum += z;
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
    }
    if count == 0 {
        return None;
    }
    let mean_z = sum / count as f64;
    let var_sum: f64 = full_tdr
        .iter()
        .filter(|&&[tp, z]| tp >= t_start_ps && tp <= t_end_ps && z.is_finite())
        .map(|&[_, z]| {
            let d = z - mean_z;
            d * d
        })
        .sum();
    let std_z = (var_sum / count as f64).sqrt();
    Some(TdrRegionStats {
        name,
        t_start_ps,
        t_end_ps,
        d_start_mm,
        d_end_mm,
        sample_count: count,
        min_ohms: min_z,
        mean_ohms: mean_z,
        max_ohms: max_z,
        std_ohms: std_z,
    })
}

pub(crate) enum RawCoaxSamples {
    SingleEnded([[Vec<f64>; 4]; 2], [Vec<f64>; 2]),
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
    mesh: ViaMeshSummary,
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
    let (_, z_tdr) = tdr_step_impedance(
        &port_voltages.incident,
        &port_voltages.reflected,
        config.port_ohms,
    );
    let full_tdr: Vec<[f64; 2]> = z_tdr
        .iter()
        .enumerate()
        .map(|(k, &z)| [t_ps(k), z])
        .collect();

    let transitions = config.transitions().unwrap_or_default();
    let at = |k: usize| transitions.get(k).map_or(0.0, |m| m.round_trip_s * 1e12);
    let mid = |a: f64, b: f64, keep: f64| {
        let c = 0.5 * (a + b);
        let half = 0.5 * keep * (b - a);
        (c - half, c + half)
    };
    let top_microstrip_ohms = (transitions.len() >= 2)
        .then(|| window_median(&full_tdr, mid(at(0), at(1), 0.4).0, mid(at(0), at(1), 0.4).1))
        .flatten();
    let coax_section_ohms = (transitions.len() >= 4)
        .then(|| window_median(&full_tdr, mid(at(2), at(3), 0.3).0, mid(at(2), at(3), 0.3).1))
        .flatten();
    let bottom_microstrip_ohms = (transitions.len() >= 6)
        .then(|| window_median(&full_tdr, mid(at(4), at(5), 0.4).0, mid(at(4), at(5), 0.4).1))
        .flatten();

    let t_end_ps = if transitions.len() >= 6 {
        at(5) + 120.0
    } else {
        t_ps(n.saturating_sub(1))
    };
    let by_time_ps: Vec<[f64; 2]> = full_tdr
        .iter()
        .copied()
        .filter(|p| (-60.0..=t_end_ps).contains(&p[0]))
        .collect();
    let by_distance_mm: Vec<[f64; 2]> = by_time_ps
        .iter()
        .filter(|p| p[0] >= 0.0)
        .map(|&[tp, z]| {
            [
                ViaConfig::round_trip_time_to_distance_m(&transitions, tp * 1e-12) * 1e3,
                z,
            ]
        })
        .collect();

    let (z_min_ohms, z_max_ohms) = if transitions.len() >= 6 {
        let (t0, t5) = (at(0), at(5));
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &[tp, z] in &by_time_ps {
            if (t0..=t5).contains(&tp) && z.is_finite() {
                lo = lo.min(z);
                hi = hi.max(z);
            }
        }
        (lo.is_finite().then_some(lo), hi.is_finite().then_some(hi))
    } else {
        (None, None)
    };

    let theory_2d = config.coax_z0_2d().and_then(Result::ok);
    let theory_cf = config.coax_z0_closed_form().and_then(Result::ok);
    let ideal_profile = if transitions.len() >= 6 {
        let ms_z = microstrip_z0_ohms.unwrap_or(config.port_ohms);
        let core_z = theory_2d.unwrap_or(ms_z);
        vec![
            [-60.0, config.port_ohms],
            [at(0), config.port_ohms],
            [at(0), ms_z],
            [at(2), ms_z],
            [at(2), core_z],
            [at(3), core_z],
            [at(3), ms_z],
            [at(5), ms_z],
            [at(5), config.port_ohms],
            [t_end_ps, config.port_ohms],
        ]
    } else {
        Vec::new()
    };

    let ideal_profile_distance_mm = if transitions.len() >= 6 {
        let d_at = |k: usize| transitions[k].distance_m * 1e3;
        let d_end = ViaConfig::round_trip_time_to_distance_m(&transitions, t_end_ps * 1e-12) * 1e3;
        let ms_z = microstrip_z0_ohms.unwrap_or(config.port_ohms);
        let core_z = theory_2d.unwrap_or(ms_z);
        vec![
            [d_at(0), ms_z],
            [d_at(2), ms_z],
            [d_at(2), core_z],
            [d_at(3), core_z],
            [d_at(3), ms_z],
            [d_at(5), ms_z],
            [d_at(5), config.port_ohms],
            [d_end, config.port_ohms],
        ]
    } else {
        Vec::new()
    };

    const REGION_NAMES: [&str; 5] = [
        "Entry microstrip",
        "Top transition",
        "Via core",
        "Bottom transition",
        "Exit microstrip",
    ];
    let regions: Vec<TdrRegionStats> = if transitions.len() >= 6 {
        REGION_NAMES
            .iter()
            .enumerate()
            .filter_map(|(idx, &name)| {
                let a = &transitions[idx];
                let b = &transitions[idx + 1];
                compute_region_stats(
                    name,
                    &full_tdr,
                    a.round_trip_s * 1e12,
                    b.round_trip_s * 1e12,
                    a.distance_m * 1e3,
                    b.distance_m * 1e3,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let overall_stats = if transitions.len() >= 6 {
        let a = &transitions[0];
        let b = &transitions[5];
        compute_region_stats(
            "Entire path",
            &full_tdr,
            a.round_trip_s * 1e12,
            b.round_trip_s * 1e12,
            a.distance_m * 1e3,
            b.distance_m * 1e3,
        )
    } else {
        None
    };

    let tdr = TdrResult {
        by_time_ps,
        by_distance_mm,
        ideal_profile,
        ideal_profile_distance_mm,
        transitions,
        regions,
        overall_stats,
        t_end_ps,
        top_microstrip_ohms,
        coax_section_ohms,
        bottom_microstrip_ohms,
        z_min_ohms,
        z_max_ohms,
    };

    // 2. Two-plane core impedance Z0(f) (or Z_diff(f)), when core probes were present
    let via_impedance = raw.coax.map(|coax_raw| {
        let taper = tail_taper(n);
        let tapered_pair = match coax_raw {
            RawCoaxSamples::SingleEnded([p1, p2], [i1, i2]) => {
                let ok = !p1.iter().chain(&p2).chain([&i1, &i2]).any(|s| s.len() < n);
                ok.then(|| {
                    let average = |p: &[Vec<f64>; 4]| -> Vec<f64> {
                        (0..n)
                            .map(|t| {
                                let sum: f64 = VOLTAGE_PATHS
                                    .iter()
                                    .zip(p)
                                    .map(|(&(_, sign), v)| sign * v[t])
                                    .sum();
                                0.25 * sum * taper(t)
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
    fn compute_region_stats_computes_min_mean_max_std() {
        let trace = vec![
            [0.0, 50.0],
            [1.0, 48.0],
            [2.0, 52.0],
            [3.0, 46.0],
            [4.0, 54.0],
            [5.0, 99.0], // outside window
        ];
        let stats = compute_region_stats("Via core", &trace, 1.0, 4.0, 0.5, 2.0).unwrap();
        assert_eq!(stats.name, "Via core");
        assert_eq!(stats.sample_count, 4);
        assert!((stats.min_ohms - 46.0).abs() < 1e-12);
        assert!((stats.mean_ohms - 50.0).abs() < 1e-12);
        assert!((stats.max_ohms - 54.0).abs() < 1e-12);
        // Variance of [-2, +2, -4, +4] = (4 + 4 + 16 + 16) / 4 = 10 -> std = sqrt(10)
        assert!((stats.std_ohms - 10.0f64.sqrt()).abs() < 1e-12);
        assert_eq!(stats.x_range(false), (1.0, 4.0));
        assert_eq!(stats.x_range(true), (0.5, 2.0));
    }

    #[test]
    fn core_spectrum_bins_stay_fine_as_dt_shrinks() {
        for dt in [6.5e-14, 3.269e-14, 2.540e-14, 0.8e-14] {
            let nfft = core_spectrum_nfft(dt);
            assert!(nfft.is_power_of_two() && nfft >= 1 << 15);
            assert!(1.0 / (nfft as f64 * dt) <= 0.25e9, "dt {dt}");
        }
    }

    #[test]
    fn compute_region_stats_returns_none_when_empty() {
        let trace = vec![[0.0, 50.0], [1.0, 50.0]];
        assert!(compute_region_stats("Empty", &trace, 5.0, 10.0, 1.0, 2.0).is_none());
    }
}
