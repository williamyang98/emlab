//! Analytical RF transmission-line formulas, SIMD-accelerated `rustfft` FFT/IFFT helpers, and
//! 2-port S-parameter extraction shared by Rust integration tests and the interactive visualiser
//! (native & WASM).

use std::cell::RefCell;
use std::f64::consts::{E, PI};

pub mod copper;
pub mod dielectric;
pub mod line;
pub mod line_loss;
pub mod line_search;
pub mod param_search;
pub mod search;
pub mod tdr;
pub use copper::{CopperSurface, SKIN_TERMS, SkinCircuit, SkinTerm};
pub use dielectric::{
    DebyeTerm, LOSS_REFERENCE_HZ, LOSS_SHAPE_AT_INFINITY, LOSS_TERMS, loss_shape, max_loss_tangent,
    permittivity_with_loss,
};
pub use line::{LineAnalytics, LineMode, LineModes};
pub use line_loss::{DbPerM, LineCopper, LineLoss, loss_factors};
pub use line_search::{LineParam, LinePlanes, LineTarget};
pub use param_search::{
    ParamSearch, SearchDesign, SearchEstimate, SearchPoint, SearchSpec, SpecOf,
};
pub use search::{
    DomainSpace, Monotonicity, SearchStatus, WeightedBinarySearch,
};

use rustfft::FftPlanner;
pub use tdr::{
    TdrProfile, TdrRegion, TdrSection, tdr_distance_m, tdr_step_impedance,
};
pub use rustfft::num_complex::Complex64;

/// Exact SI electromagnetic constants matching `kernel_bake_rlc.wgsl` and `cpml.rs` in `f32`.
pub const EPSILON_0_SI: f64 = 8.854_187_812_8e-12;
pub const MU_0_SI: f64 = 4.0 * PI * 1.0e-7;
pub const C0_SI: f64 = 299_792_458.0;
pub const ETA_0_SI: f64 = 376.730_313_668;

thread_local! {
    static FFT_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

/// In-place SIMD-accelerated forward FFT of arbitrary length backed by [`rustfft`].
pub fn fft_inplace(buf: &mut [Complex64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let fft = FFT_PLANNER.with(|planner| planner.borrow_mut().plan_fft_forward(n));
    let mut scratch = vec![Complex64::ZERO; fft.get_inplace_scratch_len()];
    fft.process_with_scratch(buf, &mut scratch);
}

/// In-place SIMD-accelerated inverse FFT of arbitrary length backed by [`rustfft`], normalized by
/// `1 / buf.len()` so `ifft_inplace(&mut fft_inplace(x)) == x`.
pub fn ifft_inplace(buf: &mut [Complex64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let ifft = FFT_PLANNER.with(|planner| planner.borrow_mut().plan_fft_inverse(n));
    let mut scratch = vec![Complex64::ZERO; ifft.get_inplace_scratch_len()];
    ifft.process_with_scratch(buf, &mut scratch);
    let inv_n = 1.0 / (n as f64);
    for c in buf.iter_mut() {
        *c = c.scale(inv_n);
    }
}

/// Single-sided real-input FFT matching `numpy.fft.rfft(x, n=nfft)` (`nfft` rounded up to a power
/// of two >= `x.len()`).
pub fn rfft_real(x: &[f64], min_nfft: usize) -> (usize, Vec<Complex64>) {
    let nfft = min_nfft.max(x.len()).max(2).next_power_of_two();
    let mut buf = vec![Complex64::ZERO; nfft];
    for (dst, &val) in buf.iter_mut().zip(x.iter()) {
        dst.re = val;
    }
    fft_inplace(&mut buf);
    buf.truncate(nfft / 2 + 1);
    (nfft, buf)
}

/// Inverse single-sided real FFT matching `numpy.fft.irfft(spectrum, n=nfft)`.
///
/// Reconstructs the Hermitian-symmetric full spectrum of length `nfft` from the `nfft / 2 + 1`
/// non-negative frequency bins and returns the real time-domain samples.
pub fn irfft_real(spectrum: &[Complex64], nfft: usize) -> Vec<f64> {
    if nfft == 0 {
        return Vec::new();
    }
    let expected_bins = nfft / 2 + 1;
    assert!(
        spectrum.len() >= expected_bins,
        "irfft_real expects at least {} bins for nfft={} (got {})",
        expected_bins,
        nfft,
        spectrum.len()
    );
    let mut buf = vec![Complex64::ZERO; nfft];
    buf[..expected_bins].copy_from_slice(&spectrum[..expected_bins]);
    for k in 1..nfft.div_ceil(2) {
        buf[nfft - k] = spectrum[k].conj();
    }
    ifft_inplace(&mut buf);
    buf.into_iter().map(|c| c.re).collect()
}

/// Positive frequency axis for `rfft_real` (`0 ..= 1/(2*dt)`).
pub fn rfftfreq(nfft: usize, dt: f64) -> Vec<f64> {
    let bins = nfft / 2 + 1;
    let df = 1.0 / ((nfft as f64) * dt);
    (0..bins).map(|k| (k as f64) * df).collect()
}

/// Unwraps a 1D phase sequence in radians (matching `numpy.unwrap`).
pub fn unwrap_phase(angles: &[f64]) -> Vec<f64> {
    if angles.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(angles.len());
    out.push(angles[0]);
    let mut offset = 0.0f64;
    for i in 1..angles.len() {
        let mut diff = angles[i] - angles[i - 1];
        while diff > PI {
            diff -= 2.0 * PI;
            offset -= 2.0 * PI;
        }
        while diff < -PI {
            diff += 2.0 * PI;
            offset += 2.0 * PI;
        }
        out.push(angles[i] + offset);
    }
    out
}

/// Computes the median of a finite `f64` slice (returns `f64::NAN` if empty).
pub fn median(values: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Analytical quasi-static microstrip transmission-line parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicrostripAnalytics {
    pub z0_ohms: f64,
    pub eps_eff: f64,
    pub phase_velocity_m_s: f64,
    pub effective_width_m: f64,
    pub width_over_height: f64,
}

fn hammerstad_z0_air(u: f64) -> f64 {
    let f_u = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    (ETA_0_SI / (2.0 * PI)) * (f_u / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln()
}

fn hammerstad_eps_eff(u: f64, epsilon_r: f64) -> f64 {
    let u4 = u.powi(4);
    let a = 1.0
        + (1.0 / 49.0) * ((u4 + (u / 52.0).powi(2)) / (u4 + 0.432)).ln()
        + (1.0 / 18.7) * (1.0 + (u / 18.1).powi(3)).ln();
    let b = 0.564 * ((epsilon_r - 0.9) / (epsilon_r + 3.0)).powf(0.053);
    0.5 * (epsilon_r + 1.0) + 0.5 * (epsilon_r - 1.0) * (1.0 + 10.0 / u).powf(-a * b)
}

/// Hammerstad & Jensen (1980) microstrip impedance & effective permittivity model, including
/// finite strip-thickness correction (Eq. 6–9) when `thickness_m > 0.0`.
pub fn microstrip_hammerstad_jensen(
    width_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> Result<MicrostripAnalytics, String> {
    if width_m <= 0.0 || height_m <= 0.0 {
        return Err("width_m and height_m must be positive".to_owned());
    }
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    if thickness_m < 0.0 {
        return Err("thickness_m must be >= 0.0".to_owned());
    }

    let u = width_m / height_m;
    let (u_1, u_r) = if thickness_m > 0.0 {
        let t_h = thickness_m / height_m;
        let coth_term = 1.0 / (6.517 * u).sqrt().tanh();
        let delta_u1 = (t_h / PI) * (1.0 + (4.0 * E) / (t_h * coth_term * coth_term)).ln();
        let delta_ur = 0.5 * delta_u1 * (1.0 + 1.0 / (epsilon_r - 1.0).sqrt().cosh());
        (u + delta_u1, u + delta_ur)
    } else {
        (u, u)
    };

    let mut eps_eff = hammerstad_eps_eff(u_r, epsilon_r);
    if thickness_m > 0.0 {
        let ratio = hammerstad_z0_air(u_1) / hammerstad_z0_air(u_r);
        eps_eff *= ratio * ratio;
    }
    let z0_ohms = hammerstad_z0_air(u_r) / eps_eff.sqrt();
    let phase_velocity_m_s = C0_SI / eps_eff.sqrt();

    Ok(MicrostripAnalytics {
        z0_ohms,
        eps_eff,
        phase_velocity_m_s,
        effective_width_m: u_r * height_m,
        width_over_height: u,
    })
}

/// Analytical quasi-static edge-coupled microstrip (differential pair) parameters from
/// Kirschning & Jansen (IEEE Trans. MTT-32, Jan. 1984, pp. 83–90).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledMicrostripAnalytics {
    /// Isolated single-strip baseline impedance (`Z0_single`).
    pub z0_single_ohms: f64,
    /// Isolated single-strip effective permittivity (`eps_eff_0`).
    pub eps_eff_single: f64,
    /// Even-mode characteristic impedance (`Z0e`).
    pub z0_even_ohms: f64,
    /// Odd-mode characteristic impedance (`Z0o`).
    pub z0_odd_ohms: f64,
    /// Differential impedance (`Z_diff = 2 * Z0o`).
    pub z_diff_ohms: f64,
    /// Common-mode impedance (`Z_comm = Z0e / 2`).
    pub z_common_ohms: f64,
    /// Geometric mean impedance (`sqrt(Z0e * Z0o)`).
    pub z0_geom_mean_ohms: f64,
    /// Voltage coupling coefficient `k = (Z0e - Z0o) / (Z0e + Z0o)` (also saturated NEXT).
    pub coupling_k: f64,
    /// Coupling coefficient in dB (`20 * log10(k)`).
    pub coupling_db: f64,
    /// Even-mode effective permittivity (`eps_eff_e`).
    pub eps_eff_even: f64,
    /// Odd-mode effective permittivity (`eps_eff_o`).
    pub eps_eff_odd: f64,
    /// Even-mode phase velocity (`c0 / sqrt(eps_eff_e)`).
    pub vp_even_m_s: f64,
    /// Odd-mode phase velocity (`c0 / sqrt(eps_eff_o)`).
    pub vp_odd_m_s: f64,
    /// Relative modal velocity mismatch `(vp_odd - vp_even) / vp_even`.
    pub modal_velocity_skew: f64,
    pub width_over_height: f64,
    pub gap_over_height: f64,
}

fn log_g10_over_1_plus_g_over_c_10(g: f64, c: f64) -> f64 {
    let ratio = g / c;
    if ratio > 30.0 {
        10.0 * c.ln()
    } else {
        10.0 * g.ln() - (1.0 + ratio.powi(10)).ln()
    }
}

/// Kirschning & Jansen (1984) closed-form static model for symmetric edge-coupled microstrip
/// lines (differential pairs) of trace width `width_m`, edge-to-edge spacing `gap_m`, substrate
/// height `height_m`, relative permittivity `epsilon_r`, and conductor thickness `thickness_m`.
pub fn coupled_microstrip_kirschning_jensen(
    width_m: f64,
    gap_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> Result<CoupledMicrostripAnalytics, String> {
    if width_m <= 0.0 || gap_m <= 0.0 || height_m <= 0.0 {
        return Err("width_m, gap_m, and height_m must be positive".to_owned());
    }
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    if thickness_m < 0.0 {
        return Err("thickness_m must be >= 0.0".to_owned());
    }

    let single = microstrip_hammerstad_jensen(width_m, height_m, epsilon_r, thickness_m)?;
    let u0 = width_m / height_m;
    let g0 = gap_m / height_m;
    // Apply effective width / gap adjustment when finite copper thickness is present.
    let delta_w = single.effective_width_m - width_m;
    let u = single.effective_width_m / height_m;
    let g = ((gap_m - delta_w) / height_m).max(1e-3);

    let z0 = single.z0_ohms;
    let eps0 = single.eps_eff;

    // Even-mode effective permittivity (Kirschning & Jansen 1984, Eq. 3)
    let v = u * (20.0 + g * g) / (10.0 + g * g) + g * (-g).exp();
    let v4 = v.powi(4);
    let a_e = 1.0
        + (1.0 / 49.0) * ((v4 + (v / 52.0).powi(2)) / (v4 + 0.432)).ln()
        + (1.0 / 18.7) * (1.0 + (v / 18.1).powi(3)).ln();
    let b_e = 0.564 * ((epsilon_r - 0.9) / (epsilon_r + 3.0)).powf(0.053);
    let eps_eff_even =
        0.5 * (epsilon_r + 1.0) + 0.5 * (epsilon_r - 1.0) * (1.0 + 10.0 / v).powf(-a_e * b_e);

    // Odd-mode effective permittivity (Kirschning & Jansen 1984, Eq. 4)
    let a_o = 0.7287 * (eps0 - 0.5 * (epsilon_r + 1.0)) * (1.0 - (-0.179 * u).exp());
    let b_o = 0.747 * epsilon_r / (0.15 + epsilon_r);
    let c_o = b_o - (b_o - 0.207) * (-0.414 * u).exp();
    let d_o = 0.593 + 0.694 * (-0.562 * u).exp();
    let eps_eff_odd =
        (0.5 * (epsilon_r + 1.0) + a_o - eps0) * (-c_o * g.powf(d_o)).exp() + eps0;

    // Even-mode impedance (Kirschning & Jansen 1984, Eq. 5-9)
    let q1 = 0.8695 * u.powf(0.194);
    let q2 = 1.0 + 0.7519 * g + 0.189 * g.powf(2.31);
    let q3 = 0.1975
        + (16.6 + (8.4 / g).powi(6)).powf(-0.387)
        + (1.0 / 241.0) * log_g10_over_1_plus_g_over_c_10(g, 3.4);
    let exp_neg_g = (-g).exp();
    let q4 = (2.0 * q1) / (q2 * (exp_neg_g * u.powf(q3) + (2.0 - exp_neg_g) * u.powf(-q3)));
    let z0_norm = (z0 / ETA_0_SI) * eps0.sqrt();
    let z0_even_ohms = (z0 * (eps0 / eps_eff_even).sqrt()) / (1.0 - z0_norm * q4);

    // Odd-mode impedance (Kirschning & Jansen 1984, Eq. 10-16)
    let q5 = 1.794 + 1.14 * (1.0 + 0.638 / (g + 0.517 * g.powf(2.43))).ln();
    let q6 = 0.2305
        + (1.0 / 281.3) * log_g10_over_1_plus_g_over_c_10(g, 5.8)
        + (1.0 / 5.1) * (1.0 + 0.598 * g.powf(1.154)).ln();
    let q7 = (10.0 + 190.0 * g * g) / (1.0 + 82.3 * g.powi(3));
    let q8_exp = -6.5 - 0.95 * g.ln() - (g / 0.15).powi(5).min(700.0);
    let q8 = q8_exp.exp();
    let q9 = q7.ln() * (q8 + 1.0 / 16.5);
    let q10 = (q2 * q4 - q5 * (u.ln() * q6 * u.powf(-q9)).exp()) / q2;
    let z0_odd_ohms = (z0 * (eps0 / eps_eff_odd).sqrt()) / (1.0 - z0_norm * q10);

    let z_diff_ohms = 2.0 * z0_odd_ohms;
    let z_common_ohms = 0.5 * z0_even_ohms;
    let z0_geom_mean_ohms = (z0_even_ohms * z0_odd_ohms).sqrt();
    let coupling_k = (z0_even_ohms - z0_odd_ohms) / (z0_even_ohms + z0_odd_ohms);
    let coupling_db = 20.0 * coupling_k.abs().max(1e-12).log10();
    let vp_even_m_s = C0_SI / eps_eff_even.sqrt();
    let vp_odd_m_s = C0_SI / eps_eff_odd.sqrt();
    let modal_velocity_skew = (vp_odd_m_s - vp_even_m_s) / vp_even_m_s;

    Ok(CoupledMicrostripAnalytics {
        z0_single_ohms: z0,
        eps_eff_single: eps0,
        z0_even_ohms,
        z0_odd_ohms,
        z_diff_ohms,
        z_common_ohms,
        z0_geom_mean_ohms,
        coupling_k,
        coupling_db,
        eps_eff_even,
        eps_eff_odd,
        vp_even_m_s,
        vp_odd_m_s,
        modal_velocity_skew,
        width_over_height: u0,
        gap_over_height: g0,
    })
}

/// Wheeler (1977) closed-form microstrip model.
pub fn microstrip_wheeler(
    width_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> Result<MicrostripAnalytics, String> {
    if width_m <= 0.0 || height_m <= 0.0 {
        return Err("width_m and height_m must be positive".to_owned());
    }
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    if thickness_m < 0.0 {
        return Err("thickness_m must be >= 0.0".to_owned());
    }

    let w_eff = if thickness_m > 0.0 {
        let t = thickness_m;
        if width_m / height_m > 0.5 / PI {
            width_m + (t / PI) * (1.0 + (2.0 * height_m / t).ln())
        } else {
            width_m + (t / PI) * (1.0 + (4.0 * PI * width_m / t).ln())
        }
    } else {
        width_m
    };

    let u = w_eff / height_m;
    let c1 = (14.0 + 8.0 / epsilon_r) / 11.0 * (4.0 / u);
    let term_a = (4.0 / u)
        * (c1 + (c1 * c1 + ((1.0 + 1.0 / epsilon_r) / 2.0) * PI * PI).sqrt());
    let z0_ohms =
        (ETA_0_SI / (2.0 * PI * (2.0 * (epsilon_r + 1.0)).sqrt())) * (1.0 + term_a).ln();

    let term_air = (4.0 / u) * (2.0 * (4.0 / u) + ((2.0 * (4.0 / u)).powi(2) + PI * PI).sqrt());
    let z0_air = (ETA_0_SI / (4.0 * PI)) * (1.0 + term_air).ln();
    let eps_eff = (z0_air / z0_ohms).powi(2);

    Ok(MicrostripAnalytics {
        z0_ohms,
        eps_eff,
        phase_velocity_m_s: C0_SI / eps_eff.sqrt(),
        effective_width_m: w_eff,
        width_over_height: width_m / height_m,
    })
}

/// Exact TEM characteristic impedance `Z0 = (h / W) * eta_0 * sqrt(mu_r / eps_r)`.
pub fn parallel_plate_impedance(
    width_m: f64,
    height_m: f64,
    epsilon_r: f64,
    mu_r: f64,
) -> Result<f64, String> {
    if width_m <= 0.0 || height_m <= 0.0 {
        return Err("width_m and height_m must be positive".to_owned());
    }
    Ok((height_m / width_m) * ETA_0_SI * (mu_r / epsilon_r).sqrt())
}

/// Analytical lossless 2-port `(S11(f), S21(f))` of a transmission-line section `z_section`
/// embedded between reference feeds `z_port` (ABCD matrix closed form).
pub fn cascaded_line_sparams(
    freqs_hz: &[f64],
    z_port: f64,
    z_section: f64,
    eps_eff_section: f64,
    length_m: f64,
    feed_length_m: f64,
    eps_eff_feed: Option<f64>,
) -> (Vec<Complex64>, Vec<Complex64>) {
    let ratio = z_section / z_port;
    let inv_ratio = z_port / z_section;
    let eps_f = eps_eff_feed.unwrap_or(eps_eff_section);

    let mut s11 = Vec::with_capacity(freqs_hz.len());
    let mut s21 = Vec::with_capacity(freqs_hz.len());

    for &f in freqs_hz {
        let beta_sec = 2.0 * PI * f * eps_eff_section.sqrt() / C0_SI;
        let theta = beta_sec * length_m;
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        let denom = Complex64::new(2.0 * cos_t, (ratio + inv_ratio) * sin_t);
        let mut s11_val = Complex64::new(0.0, (ratio - inv_ratio) * sin_t) / denom;
        let mut s21_val = Complex64::new(2.0, 0.0) / denom;

        if feed_length_m > 0.0 {
            let beta_feed = 2.0 * PI * f * eps_f.sqrt() / C0_SI;
            let phase = Complex64::cis(-beta_feed * feed_length_m);
            s11_val *= phase;
            s21_val *= phase;
        }
        s11.push(s11_val);
        s21.push(s21_val);
    }
    (s11, s21)
}

/// Smooth DC-coupled Gaussian pulse whose spectrum drops by `attenuation_db` (default 20 dB) at
/// `f_max_hz`.
pub fn recommended_gaussian_pulse(
    dt: f64,
    f_max_hz: f64,
    num_steps: usize,
    amplitude: f64,
    attenuation_db_at_fmax: f64,
    delay_sigmas: f64,
) -> Vec<f32> {
    let ln_factor = (attenuation_db_at_fmax / 20.0) * 10.0f64.ln();
    let sigma_t = (2.0 * ln_factor).sqrt() / (2.0 * PI * f_max_hz);
    let t0 = delay_sigmas * sigma_t;

    (0..num_steps)
        .map(|n| {
            let t = (n as f64) * dt;
            let arg = (t - t0) / sigma_t;
            (amplitude * (-0.5 * arg * arg).exp()) as f32
        })
        .collect()
}

/// How long a [`recommended_gaussian_pulse`] takes to rise from zero and fall back: twice its
/// delay, `2 * delay_sigmas * sigma_t` (seconds). Size pulses with this, not a step count, so a
/// finer mesh (a smaller `dt`) never cuts the pulse short.
pub fn gaussian_pulse_window_s(
    f_max_hz: f64,
    attenuation_db_at_fmax: f64,
    delay_sigmas: f64,
) -> f64 {
    let ln_factor = (attenuation_db_at_fmax / 20.0) * 10.0f64.ln();
    let sigma_t = (2.0 * ln_factor).sqrt() / (2.0 * PI * f_max_hz);
    2.0 * delay_sigmas * sigma_t
}

/// [`gaussian_pulse_window_s`] in steps of `dt` (at least 2).
pub fn gaussian_pulse_steps(
    dt: f64,
    f_max_hz: f64,
    attenuation_db_at_fmax: f64,
    delay_sigmas: f64,
) -> usize {
    let window = gaussian_pulse_window_s(f_max_hz, attenuation_db_at_fmax, delay_sigmas);
    ((window / dt).ceil() as usize + 1).max(2)
}

/// Zero-DC-mean differentiated Gaussian pulse (normalized to peak 1.0) avoiding CFS-CPML
/// ultra-low-frequency crawl during long decay-stop runs, `num_steps` long.
pub fn bipolar_gaussian_pulse(dt: f64, f_max_hz: f64, num_steps: usize) -> Vec<f32> {
    let gauss = recommended_gaussian_pulse(dt, f_max_hz, num_steps, 1.0, 20.0, 5.0);
    if num_steps < 2 {
        return vec![0.0; num_steps];
    }
    let mut diff = vec![0.0f64; num_steps];
    diff[0] = (gauss[1] - gauss[0]) as f64;
    for i in 1..(num_steps - 1) {
        diff[i] = 0.5 * ((gauss[i + 1] - gauss[i - 1]) as f64);
    }
    diff[num_steps - 1] = (gauss[num_steps - 1] - gauss[num_steps - 2]) as f64;

    let mean = diff.iter().sum::<f64>() / (num_steps as f64);
    let mut peak = 0.0f64;
    for v in &mut diff {
        *v -= mean;
        peak = peak.max(v.abs());
    }
    let inv_peak = if peak > 0.0 { 1.0 / peak } else { 1.0 };
    diff.into_iter().map(|v| (v * inv_peak) as f32).collect()
}

/// [`bipolar_gaussian_pulse`] over exactly its window ([`gaussian_pulse_steps`] at 20 dB and 5
/// sigmas), whatever `dt` is.
pub fn bipolar_gaussian_pulse_timed(dt: f64, f_max_hz: f64) -> Vec<f32> {
    bipolar_gaussian_pulse(dt, f_max_hz, gaussian_pulse_steps(dt, f_max_hz, 20.0, 5.0))
}

/// Extracted frequency-domain transmission-line parameters and 2-port S-parameters.
#[derive(Clone, Debug)]
pub struct TwoPortNetworkResult {
    pub freqs_hz: Vec<f64>,
    pub z0_port1: Vec<Complex64>,
    pub z0_port2: Vec<Complex64>,
    pub eps_eff: Vec<f64>,
    pub s11: Vec<Complex64>,
    pub s21: Vec<Complex64>,
    pub v1_f: Vec<Complex64>,
    pub i1_f: Vec<Complex64>,
    pub v2_f: Vec<Complex64>,
    pub i2_f: Vec<Complex64>,
    pub z_ref_ohms: f64,
}

impl TwoPortNetworkResult {
    /// The impedance, permittivity and S-parameters of what is between the ports, if that has no loss and is the same
    /// from both ends. `V / I` at one port is only the impedance while nothing comes back from behind the other one.
    /// This uses both, so it holds whatever the line ends in.
    ///
    /// The ports have to be less than half a wavelength apart: above that, the permittivity is wrong. Right at half a
    /// wavelength, the impedance is too.
    ///
    /// @design(solver/transmission_line#hatched-planes-in-3d)
    pub fn as_symmetric_section(mut self, port_separation_m: f64) -> Self {
        let j = Complex64::new(0.0, 1.0);
        for k in 0..self.freqs_hz.len() {
            let [v1, i1, v2, i2] = [self.v1_f[k], self.i1_f[k], self.v2_f[k], self.i2_f[k]];
            let z = safe_div(v1 * v1 - v2 * v2, i1 * i1 - i2 * i2).sqrt().re.abs();
            let cos = safe_div(v1 * i1 + v2 * i2, v1 * i2 + v2 * i1).re.clamp(-1.0, 1.0);
            let angle = cos.acos();
            self.z0_port1[k] = Complex64::new(z, 0.0);
            self.z0_port2[k] = Complex64::new(z, 0.0);
            let to_eps = C0_SI / (2.0 * PI * self.freqs_hz[k] * port_separation_m);
            self.eps_eff[k] = if self.freqs_hz[k] > 0.0 { (angle * to_eps).powi(2) } else { 0.0 };

            let (series, shunt) = (j * angle.sin() * z / self.z_ref_ohms, j * angle.sin() * self.z_ref_ohms / z);
            let sum = series + shunt + 2.0 * cos;
            self.s11[k] = safe_div(series - shunt, sum);
            self.s21[k] = safe_div(Complex64::new(2.0, 0.0), sum);
        }
        self
    }
}

/// Computes single-sided FFT spectra `(freqs_hz, V(f), I_aligned(f))` with Yee half-step phase
/// alignment `exp(-j * pi * f * dt)`.
pub fn compute_port_spectrum(
    v_t: &[f64],
    i_t: &[f64],
    dt: f64,
    record_stride: usize,
    min_nfft: usize,
) -> (Vec<f64>, Vec<Complex64>, Vec<Complex64>) {
    assert_eq!(v_t.len(), i_t.len());
    let sample_dt = dt * (record_stride.max(1) as f64);
    let (nfft, v_f) = rfft_real(v_t, min_nfft);
    let (_, mut i_f) = rfft_real(i_t, nfft);
    let freqs = rfftfreq(nfft, sample_dt);

    for (k, &f) in freqs.iter().enumerate() {
        i_f[k] *= Complex64::cis(-PI * f * dt);
    }
    (freqs, v_f, i_f)
}

/// The same for a record that ends before the signal does. Copper keeps a small current that fades ever more slowly, and
/// where the record cuts it off, there would be a step that is in all of the spectrum.
///
/// The rest is taken to go on as straight as the end of the record. That is right for all frequencies at which it takes
/// much longer than a wave to fade. The one at 0 Hz stays as it is.
///
/// @design(solver/transmission_line#loss-in-3d)
pub fn compute_port_spectrum_with_tail(
    v_t: &[f64],
    i_t: &[f64],
    dt: f64,
    min_nfft: usize,
) -> (Vec<f64>, Vec<Complex64>, Vec<Complex64>) {
    let (freqs, mut v_f, mut i_f) = compute_port_spectrum(v_t, i_t, dt, 1, min_nfft);
    let [v_end, i_end] = [v_t, i_t].map(end_of_record);
    for (k, &f) in freqs.iter().enumerate().skip(1) {
        let turn = -2.0 * PI * f * dt;
        let z = Complex64::cis(turn);
        // Sums of `z^n` and `n z^n` over all samples that are missing
        let tail = |[next, slope]: [f64; 2]| {
            Complex64::cis(turn * v_t.len() as f64) / (1.0 - z) * (next + slope * z / (1.0 - z))
        };
        v_f[k] += tail(v_end);
        i_f[k] += tail(i_end) * Complex64::cis(-PI * f * dt);
    }
    (freqs, v_f, i_f)
}

/// What comes after the last sample, and how much each one after that adds: a line through the means of the last two
/// twentieths, so that noise doesn't matter.
fn end_of_record(samples: &[f64]) -> [f64; 2] {
    let count = samples.len() / 20;
    if count == 0 {
        return [0.0; 2];
    }
    let mean = |part: &[f64]| part.iter().sum::<f64>() / count as f64;
    let (before, late) = samples[samples.len() - 2 * count..].split_at(count);
    let slope = (mean(late) - mean(before)) / count as f64;
    [mean(late) + 0.5 * slope * (count + 1) as f64, slope]
}

fn safe_div(num: Complex64, den: Complex64) -> Complex64 {
    if den.norm() > 1e-30 {
        num / den
    } else {
        num / Complex64::new(1e-30, 0.0)
    }
}

/// Extracts `Z0(f)`, `eps_eff(f)`, `S11(f)`, and `S21(f)` from two spatially co-located `(V, I)`
/// port traces.
#[allow(clippy::too_many_arguments)]
pub fn extract_two_port_network(
    v1_t: &[f64],
    i1_t: &[f64],
    v2_t: &[f64],
    i2_t: &[f64],
    dt: f64,
    port_separation_m: f64,
    z_ref_ohms: Option<f64>,
    record_stride: usize,
    min_nfft: usize,
) -> TwoPortNetworkResult {
    let spectrum = |v: &[f64], i: &[f64]| compute_port_spectrum(v, i, dt, record_stride, min_nfft);
    let sample_dt = dt * record_stride.max(1) as f64;
    two_port_network([v1_t, v2_t], [spectrum(v1_t, i1_t), spectrum(v2_t, i2_t)], sample_dt, port_separation_m, z_ref_ohms)
}

/// The same for records with every step that end before the signals do, see [`compute_port_spectrum_with_tail`].
pub fn extract_two_port_network_with_tail(
    [v1_t, i1_t, v2_t, i2_t]: [&[f64]; 4],
    dt: f64,
    port_separation_m: f64,
    z_ref_ohms: Option<f64>,
    min_nfft: usize,
) -> TwoPortNetworkResult {
    let spectrum = |v: &[f64], i: &[f64]| compute_port_spectrum_with_tail(v, i, dt, min_nfft);
    two_port_network([v1_t, v2_t], [spectrum(v1_t, i1_t), spectrum(v2_t, i2_t)], dt, port_separation_m, z_ref_ohms)
}

/// Frequencies, and the voltage and current of a port at each.
type PortSpectrum = (Vec<f64>, Vec<Complex64>, Vec<Complex64>);

fn two_port_network(
    [v1_t, v2_t]: [&[f64]; 2],
    [(freqs, v1_f, i1_f), (_, v2_f, i2_f)]: [PortSpectrum; 2],
    sample_dt: f64,
    port_separation_m: f64,
    z_ref_ohms: Option<f64>,
) -> TwoPortNetworkResult {
    let bins = freqs.len();
    let mut z0_port1 = Vec::with_capacity(bins);
    let mut z0_port2 = Vec::with_capacity(bins);
    for k in 0..bins {
        z0_port1.push(safe_div(v1_f[k], i1_f[k]));
        z0_port2.push(safe_div(v2_f[k], i2_f[k]));
    }

    let z_ref = match z_ref_ohms {
        Some(z) => z,
        None => {
            let max_v = v1_f.iter().map(|c| c.norm()).fold(0.0f64, f64::max);
            let strong_z: Vec<f64> = (0..bins)
                .filter(|&k| freqs[k] > 0.0 && v1_f[k].norm() >= 0.25 * max_v)
                .map(|k| z0_port1[k].re)
                .collect();
            let med = median(&strong_z);
            if med.is_finite() && med > 0.0 {
                med
            } else {
                50.0
            }
        }
    };

    let inv_2sqrtz = 1.0 / (2.0 * z_ref.sqrt());
    let mut s11 = Vec::with_capacity(bins);
    let mut s21 = Vec::with_capacity(bins);
    let mut raw_angles = Vec::with_capacity(bins);

    for k in 0..bins {
        let a1 = (v1_f[k] + i1_f[k].scale(z_ref)).scale(inv_2sqrtz);
        let b1 = (v1_f[k] - i1_f[k].scale(z_ref)).scale(inv_2sqrtz);
        let b2 = (v2_f[k] + i2_f[k].scale(z_ref)).scale(inv_2sqrtz);
        s11.push(safe_div(b1, a1));
        s21.push(safe_div(b2, a1));
        raw_angles.push(safe_div(v2_f[k], v1_f[k]).arg());
    }

    // Unwrap phase outward from the peak spectral bin and anchor the 2*pi branch via
    // linear phase intercept across the energetic passband so zero-DC (bipolar / bandpass)
    // pulses are immune to DC-bin phase noise.
    let mut unwrapped = vec![0.0f64; bins];
    if bins > 1 {
        let mut k_peak = 1usize;
        let mut peak_mag = 0.0f64;
        for (k, c) in v1_f.iter().enumerate().skip(1) {
            let m = c.norm();
            if m > peak_mag {
                peak_mag = m;
                k_peak = k;
            }
        }
        if peak_mag > 1e-30 {
            unwrapped[k_peak] = raw_angles[k_peak];
            for k in (k_peak + 1)..bins {
                let mut diff = raw_angles[k] - raw_angles[k - 1];
                while diff > PI {
                    diff -= 2.0 * PI;
                }
                while diff < -PI {
                    diff += 2.0 * PI;
                }
                unwrapped[k] = unwrapped[k - 1] + diff;
            }
            for k in (0..k_peak).rev() {
                let mut diff = raw_angles[k] - raw_angles[k + 1];
                while diff > PI {
                    diff -= 2.0 * PI;
                }
                while diff < -PI {
                    diff += 2.0 * PI;
                }
                unwrapped[k] = unwrapped[k + 1] + diff;
            }
            // Anchor the 2*pi branch at `k_peak` using the unambiguous time-domain cross-correlation
            // propagation delay `tau_delay` between port 1 and port 2 (immune to dispersion curvature
            // or bipolar pulse DC-bin noise).
            let n_t = v1_t.len().min(v2_t.len());
            let mut best_lag: isize = 0;
            let mut best_corr = f64::NEG_INFINITY;
            // Search causal lags [0 .. n_t/2] for forward-travelling wave from port 1 to port 2.
            let max_lag = n_t / 2;
            for lag in 0..=max_lag {
                let mut acc = 0.0f64;
                for t in 0..(n_t - lag) {
                    acc += v1_t[t] * v2_t[t + lag];
                }
                if acc > best_corr {
                    best_corr = acc;
                    best_lag = lag as isize;
                }
            }
            let tau_delay = (best_lag as f64) * sample_dt;
            let expected_phi_peak = -2.0 * PI * freqs[k_peak] * tau_delay;
            let shift = ((unwrapped[k_peak] - expected_phi_peak) / (2.0 * PI)).round() * (2.0 * PI);
            for p in &mut unwrapped {
                *p -= shift;
            }
        } else {
            unwrapped = unwrap_phase(&raw_angles);
            let phi0 = unwrapped.first().copied().unwrap_or(0.0);
            for p in &mut unwrapped {
                *p -= phi0;
            }
        }
    }
    let sep = port_separation_m.max(1e-18);
    let mut eps_eff = Vec::with_capacity(bins);
    for k in 0..bins {
        let f = freqs[k];
        if f > 0.0 {
            let beta = -unwrapped[k] / sep;
            let val = (C0_SI * beta / (2.0 * PI * f)).powi(2);
            eps_eff.push(val);
        } else {
            eps_eff.push(0.0);
        }
    }

    TwoPortNetworkResult {
        freqs_hz: freqs,
        z0_port1,
        z0_port2,
        eps_eff,
        s11,
        s21,
        v1_f,
        i1_f,
        v2_f,
        i2_f,
        z_ref_ohms: z_ref,
    }
}

/// Thru-deembedded incident-subtraction `(S11, S21)` using a uniform feed reference run.
pub fn extract_thru_deembedded_sparams(
    dut: &TwoPortNetworkResult,
    thru: &TwoPortNetworkResult,
) -> (Vec<Complex64>, Vec<Complex64>) {
    assert_eq!(dut.freqs_hz.len(), thru.freqs_hz.len());
    let mut s11 = Vec::with_capacity(dut.freqs_hz.len());
    let mut s21 = Vec::with_capacity(dut.freqs_hz.len());
    for k in 0..dut.freqs_hz.len() {
        let inc = thru.v1_f[k];
        s11.push(safe_div(dut.v1_f[k] - inc, inc));
        s21.push(safe_div(dut.v2_f[k], inc));
    }
    (s11, s21)
}

/// Validates a coaxial via cage: a barrel of radius `barrel_radius_m` centred in `rods`
/// return vias of radius `rod_radius_m` on a circle of radius `cage_radius_m`.
fn validate_coax_cage(
    barrel_radius_m: f64,
    cage_radius_m: f64,
    rod_radius_m: f64,
    rods: usize,
) -> Result<(), String> {
    if barrel_radius_m <= 0.0 || cage_radius_m <= 0.0 || rod_radius_m <= 0.0 {
        return Err("radii must be positive".to_owned());
    }
    if rods == 0 {
        return Err("the cage needs at least one return via".to_owned());
    }
    if barrel_radius_m + rod_radius_m >= cage_radius_m {
        return Err("the barrel touches the return vias".to_owned());
    }
    if rods > 1 && rod_radius_m >= cage_radius_m * (PI / rods as f64).sin() {
        return Err("neighbouring return vias overlap".to_owned());
    }
    Ok(())
}

/// Resonance of a closed metal box of `size_m`, filled with one lossless material (Hz). Exact. `mode` has the half waves
/// along each axis, of which at most one can be 0.
pub fn box_resonance_hz(size_m: [f64; 3], mode: [u32; 3], epsilon_r: f64, mu_r: f64) -> f64 {
    let half_waves_per_m = size_m.iter().zip(mode).map(|(size, n)| (f64::from(n) / size).powi(2)).sum::<f64>().sqrt();
    0.5 * C0_SI / (epsilon_r * mu_r).sqrt() * half_waves_per_m
}

/// Impedance of a coaxial line between circles of radius `inner_m` and `outer_m`. Exact.
pub fn round_coax_z0(inner_m: f64, outer_m: f64, epsilon_r: f64) -> f64 {
    ETA_0_SI / (2.0 * PI * epsilon_r.sqrt()) * (outer_m / inner_m).ln()
}

/// Impedance of a coaxial line like that of [`round_coax_z0`], with the centres of its circles `offset_m` apart. Exact.
pub fn offset_coax_z0(inner_m: f64, outer_m: f64, offset_m: f64, epsilon_r: f64) -> f64 {
    let ratio = (inner_m.powi(2) + outer_m.powi(2) - offset_m.powi(2)) / (2.0 * inner_m * outer_m);
    ETA_0_SI / (2.0 * PI * epsilon_r.sqrt()) * ratio.acosh()
}

/// A coaxial line with two dielectrics. `radii_m` are those of the inner conductor, of where the dielectrics meet, and
/// of the outer conductor, and `epsilon_r` has the inner dielectric first. Exact at low frequencies.
pub fn two_layer_coax(radii_m: [f64; 3], epsilon_r: [f64; 2]) -> LineMode {
    let logs = [(radii_m[1] / radii_m[0]).ln(), (radii_m[2] / radii_m[1]).ln()];
    let eps_eff = (logs[0] + logs[1]) / (logs[0] / epsilon_r[0] + logs[1] / epsilon_r[1]);
    LineMode { z0_ohms: round_coax_z0(radii_m[0], radii_m[2], eps_eff), eps_eff }
}

/// Impedance of a round wire whose centre is `height_m` over a plane. Exact. Two wires that are twice as far apart have
/// twice the impedance.
pub fn wire_over_plane_z0(radius_m: f64, height_m: f64, epsilon_r: f64) -> f64 {
    ETA_0_SI / (2.0 * PI * epsilon_r.sqrt()) * (height_m / radius_m).acosh()
}

/// Capacitance between two spheres with the same centre (F). Exact.
pub fn spheres_capacitance_f(inner_m: f64, outer_m: f64, epsilon_r: f64) -> f64 {
    let epsilon = epsilon_r / (ETA_0_SI * C0_SI);
    4.0 * PI * epsilon * inner_m * outer_m / (outer_m - inner_m)
}

/// Capacitance of a thin disc over a plane, with the same material all around (F). Solves Love's integral equation for
/// two discs, of which the second is the reflection of the first (E. R. Love, 1949). Exact for any height, but here it
/// is for heights over a hundredth of the radius: lower discs need more `POINTS`.
pub fn disc_over_plane_capacitance_f(radius_m: f64, height_m: f64, epsilon_r: f64) -> f64 {
    const POINTS: usize = 400;
    let distance = 2.0 * height_m / radius_m;
    // f(x) = 1 + 1/pi ∫ f(t) distance / (distance² + (x - t)²) dt, for x and t from -1 to 1
    let step = 2.0 / POINTS as f64;
    let kernel: Vec<f64> = (0..POINTS)
        .map(|i| step / PI * distance / (distance.powi(2) + (i as f64 * step).powi(2)))
        .collect();
    let mut f = vec![1.0; POINTS];
    loop {
        let next: Vec<f64> = (0..POINTS)
            .map(|i| 1.0 + f.iter().enumerate().map(|(j, f)| f * kernel[i.abs_diff(j)]).sum::<f64>())
            .collect();
        let change = f.iter().zip(&next).map(|(a, b)| (b / a - 1.0).abs()).fold(0.0, f64::max);
        f = next;
        if change < 1e-9 {
            break;
        }
    }
    let epsilon = epsilon_r / (ETA_0_SI * C0_SI);
    4.0 * epsilon * radius_m * step * f.iter().sum::<f64>()
}

/// Impedance of a coaxial line between squares with sides of `inner_m` and `outer_m`. Each side of the inner one has the
/// field of a parallel plate capacitor, and each corner adds as much as `1 - 2 ln(2) / pi` of a square piece of it
/// (from conformal mapping). That is exact when the sides are long compared with the gap. When they are twice the gap,
/// it is 0.01 % off.
pub fn square_coax_z0(inner_m: f64, outer_m: f64, epsilon_r: f64) -> f64 {
    let gap_m = 0.5 * (outer_m - inner_m);
    let corner = 1.0 - 2.0 * std::f64::consts::LN_2 / PI;
    ETA_0_SI / epsilon_r.sqrt() / (4.0 * (inner_m / gap_m + corner))
}

/// Closed-form TEM impedance of a coaxial via: a barrel of radius `a` inside `N` return vias of
/// radius `b` on a circle of radius `R`, in a dielectric of `epsilon_r`:
///
/// `Z0 = (60 / sqrt(epsilon_r)) * [ln(R / a) - ln(N b / R) / N]`
///
/// It treats each conductor as a line charge and averages the potential over its surface, which
/// is exact for that model (the mean-value property of `ln|z^N - R^N|`). It ignores the
/// proximity crowding of charge on facing surfaces, so it reads a few percent high when the
/// return vias are fat or close to the barrel; [`coax_cage_impedance_2d`] solves that exactly.
/// As `N -> inf` it becomes the coaxial line `60 ln(R/a) / sqrt(epsilon_r)`, and at `N = 1` the
/// two-wire line.
pub fn coax_cage_impedance(
    barrel_radius_m: f64,
    cage_radius_m: f64,
    rod_radius_m: f64,
    rods: usize,
    epsilon_r: f64,
) -> Result<f64, String> {
    validate_coax_cage(barrel_radius_m, cage_radius_m, rod_radius_m, rods)?;
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    let n = rods as f64;
    let geometry = (cage_radius_m / barrel_radius_m).ln()
        - (n * rod_radius_m / cage_radius_m).ln() / n;
    Ok(ETA_0_SI / (2.0 * PI * epsilon_r.sqrt()) * geometry)
}

/// Analytical 2D quasi-static TEM parameters for a differential via pair (optionally enclosed by
/// a ground stitching cage of arbitrary rod positions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffCoaxAnalytics {
    /// Differential characteristic impedance (`Z_diff = 2 * Z0_odd`).
    pub z_diff_ohms: f64,
    /// Common-mode characteristic impedance (`Z_comm = Z0_even / 2`), `None` if unstitched.
    pub z_common_ohms: Option<f64>,
    /// Odd-mode per-leg impedance (`Z0_odd`).
    pub z0_odd_ohms: f64,
    /// Even-mode per-leg impedance (`Z0_even`), `None` if unstitched.
    pub z0_even_ohms: Option<f64>,
    /// Voltage coupling coefficient `k = (Z0_even - Z0_odd) / (Z0_even + Z0_odd)`, `None` if
    /// unstitched.
    pub coupling_k: Option<f64>,
}

/// 2D point-matched line-charge solver for circular conductors `(x, y, radius)` at `n_rhs`
/// sets of conductor potentials. Returns, for each RHS, the per-conductor charge per unit length
/// in free space (C/m).
fn solve_2d_circular_charges(
    conductors: &[(f64, f64, f64)],
    potentials: &[Vec<f64>],
    points: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if points < 4 {
        return Err("needs at least 4 points per conductor".to_owned());
    }
    if conductors.len() < 2 {
        return Err("needs at least 2 conductors".to_owned());
    }
    let mut charges = Vec::with_capacity(conductors.len() * points);
    let mut match_xy = Vec::with_capacity(conductors.len() * points);
    for &(x, y, r) in conductors {
        for m in 0..points {
            let t = 2.0 * PI * m as f64 / points as f64;
            let (st, ct) = t.sin_cos();
            charges.push((x + 0.85 * r * ct, y + 0.85 * r * st));
            match_xy.push((x + r * ct, y + r * st));
        }
    }
    let n = charges.len();
    let dim = n + 1;
    let mut a = vec![0.0f64; dim * dim];
    for (i, &(px, py)) in match_xy.iter().enumerate() {
        for (j, &(qx, qy)) in charges.iter().enumerate() {
            a[i * dim + j] = -(px - qx).hypot(py - qy).ln();
        }
        a[i * dim + n] = 1.0;
    }
    for j in 0..n {
        a[n * dim + j] = 1.0;
    }

    let mut rhs_cols: Vec<Vec<f64>> = potentials
        .iter()
        .map(|vs| {
            let mut rhs = vec![0.0f64; dim];
            for (c_idx, &v) in vs.iter().enumerate() {
                for m in 0..points {
                    rhs[c_idx * points + m] = v;
                }
            }
            rhs
        })
        .collect();

    let sols = solve_dense_multi(&mut a, &mut rhs_cols, dim)?;
    let scale = 2.0 * PI * EPSILON_0_SI;
    Ok(sols
        .into_iter()
        .map(|sol| {
            (0..conductors.len())
                .map(|c| sol[c * points..(c + 1) * points].iter().sum::<f64>() * scale)
                .collect()
        })
        .collect())
}

/// TEM impedance of the coaxial via of [`coax_cage_impedance`], solved numerically in 2D: the
/// capacitance per unit length of the barrel against the grounded return vias, by point-matched
/// line charges (`points` per conductor, set just inside each surface and matched on it), then
/// `Z0 = sqrt(epsilon_r) / (c0 C_air)`. Converged to 0.01% by 48 points for practical cages.
pub fn coax_cage_impedance_2d(
    barrel_radius_m: f64,
    cage_radius_m: f64,
    rod_radius_m: f64,
    rods: usize,
    epsilon_r: f64,
    points: usize,
) -> Result<f64, String> {
    validate_coax_cage(barrel_radius_m, cage_radius_m, rod_radius_m, rods)?;
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    let mut conductors = vec![(0.0, 0.0, barrel_radius_m)];
    let mut pots = vec![1.0];
    for k in 0..rods {
        let phi = 2.0 * PI * k as f64 / rods as f64;
        conductors.push((
            cage_radius_m * phi.cos(),
            cage_radius_m * phi.sin(),
            rod_radius_m,
        ));
        pots.push(0.0);
    }
    let qs = solve_2d_circular_charges(&conductors, &[pots], points)?;
    let barrel_charge = qs[0][0];
    if !(barrel_charge.is_finite() && barrel_charge > 0.0) {
        return Err("the 2D solve gave no barrel charge".to_owned());
    }
    Ok(1.0 / (C0_SI * barrel_charge * epsilon_r.sqrt()))
}

/// TEM impedance of a single via barrel (centred on the origin) against grounded return vias of
/// radius `rod_radius_m` at any `rod_positions`, solved as in [`coax_cage_impedance_2d`]. For an
/// even ring it gives the same answer; it also covers rings with gaps, such as through-hole
/// return vias kept clear of the traces.
pub fn coax_rods_impedance_2d(
    barrel_radius_m: f64,
    rod_positions: &[(f64, f64)],
    rod_radius_m: f64,
    epsilon_r: f64,
    points: usize,
) -> Result<f64, String> {
    if !(barrel_radius_m.is_finite() && barrel_radius_m > 0.0)
        || !(rod_radius_m.is_finite() && rod_radius_m > 0.0)
    {
        return Err("barrel_radius_m and rod_radius_m must be positive".to_owned());
    }
    if rod_positions.is_empty() {
        return Err("a single via needs at least one return via".to_owned());
    }
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    let mut conductors = vec![(0.0, 0.0, barrel_radius_m)];
    for (i, &(x, y)) in rod_positions.iter().enumerate() {
        if x.hypot(y) <= barrel_radius_m + rod_radius_m {
            return Err("a return via touches the barrel".to_owned());
        }
        if rod_positions[..i]
            .iter()
            .any(|&(px, py)| (px - x).hypot(py - y) <= 2.0 * rod_radius_m)
        {
            return Err("return vias overlap".to_owned());
        }
        conductors.push((x, y, rod_radius_m));
    }
    let mut pots = vec![0.0; conductors.len()];
    pots[0] = 1.0;
    let qs = solve_2d_circular_charges(&conductors, &[pots], points)?;
    let barrel_charge = qs[0][0];
    if !(barrel_charge.is_finite() && barrel_charge > 0.0) {
        return Err("the 2D solve gave no barrel charge".to_owned());
    }
    Ok(1.0 / (C0_SI * barrel_charge * epsilon_r.sqrt()))
}

/// 2D quasi-static TEM modal impedances of a differential via pair of barrel radius
/// `barrel_radius_m` separated centre-to-centre by `via_pitch_m` along `Y` (`±via_pitch_m / 2`),
/// optionally surrounded by grounded stitching rods at `rod_positions` (relative to the pair
/// midpoint) of radius `rod_radius_m`, in a dielectric of `epsilon_r`.
///
/// When `rod_positions` is empty (unstitched twin-lead via pair), odd-mode / differential
/// impedance is still solved exactly; even-mode / common-mode fields are `None`.
pub fn diff_coax_cage_impedance_2d(
    barrel_radius_m: f64,
    via_pitch_m: f64,
    rod_positions: &[(f64, f64)],
    rod_radius_m: f64,
    epsilon_r: f64,
    points: usize,
) -> Result<DiffCoaxAnalytics, String> {
    if !(barrel_radius_m.is_finite() && barrel_radius_m > 0.0)
        || !(via_pitch_m.is_finite() && via_pitch_m > 0.0)
    {
        return Err("barrel_radius_m and via_pitch_m must be positive".to_owned());
    }
    if via_pitch_m <= 2.0 * barrel_radius_m {
        return Err("differential via barrels overlap (via_pitch_m <= 2 * barrel_radius_m)".to_owned());
    }
    if epsilon_r < 1.0 {
        return Err("epsilon_r must be >= 1.0".to_owned());
    }
    let half_p = 0.5 * via_pitch_m;
    let mut conductors = vec![
        (0.0, half_p, barrel_radius_m),
        (0.0, -half_p, barrel_radius_m),
    ];
    if !rod_positions.is_empty() {
        if !(rod_radius_m.is_finite() && rod_radius_m > 0.0) {
            return Err("rod_radius_m must be positive".to_owned());
        }
        for &(rx, ry) in rod_positions {
            let d_p = rx.hypot(ry - half_p);
            let d_n = rx.hypot(ry + half_p);
            if d_p <= barrel_radius_m + rod_radius_m || d_n <= barrel_radius_m + rod_radius_m {
                return Err("stitching rod touches a differential via barrel".to_owned());
            }
            conductors.push((rx, ry, rod_radius_m));
        }
        for i in 0..rod_positions.len() {
            for j in (i + 1)..rod_positions.len() {
                let d = (rod_positions[i].0 - rod_positions[j].0)
                    .hypot(rod_positions[i].1 - rod_positions[j].1);
                if d <= 2.0 * rod_radius_m {
                    return Err("stitching rods overlap".to_owned());
                }
            }
        }
    }

    let n_cond = conductors.len();
    let mut odd_pots = vec![0.0; n_cond];
    odd_pots[0] = 1.0;
    odd_pots[1] = -1.0;

    let mut rhs_list = vec![odd_pots];
    let has_ground = !rod_positions.is_empty();
    if has_ground {
        let mut even_pots = vec![0.0; n_cond];
        even_pots[0] = 1.0;
        even_pots[1] = 1.0;
        rhs_list.push(even_pots);
    }

    let qs = solve_2d_circular_charges(&conductors, &rhs_list, points)?;
    let q_odd = qs[0][0];
    if !(q_odd.is_finite() && q_odd > 0.0) {
        return Err("the 2D differential solve gave no odd-mode barrel charge".to_owned());
    }
    let sqrt_er = epsilon_r.sqrt();
    let z0_odd_ohms = 1.0 / (C0_SI * q_odd * sqrt_er);
    let z_diff_ohms = 2.0 * z0_odd_ohms;

    let (z0_even_ohms, z_common_ohms, coupling_k) = if has_ground {
        let q_even = qs[1][0];
        if q_even.is_finite() && q_even > 0.0 {
            let z0e = 1.0 / (C0_SI * q_even * sqrt_er);
            let k = (z0e - z0_odd_ohms) / (z0e + z0_odd_ohms);
            (Some(z0e), Some(0.5 * z0e), Some(k))
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };

    Ok(DiffCoaxAnalytics {
        z_diff_ohms,
        z_common_ohms,
        z0_odd_ohms,
        z0_even_ohms,
        coupling_k,
    })
}

/// Solves the dense `dim x dim` row-major system `a x_k = rhs_k` for multiple right-hand sides
/// by Gaussian elimination with partial pivoting, overwriting `a` and `rhs_cols`.
fn solve_dense_multi(
    a: &mut [f64],
    rhs_cols: &mut [Vec<f64>],
    dim: usize,
) -> Result<Vec<Vec<f64>>, String> {
    for col in 0..dim {
        let pivot = (col..dim)
            .max_by(|&i, &j| a[i * dim + col].abs().total_cmp(&a[j * dim + col].abs()))
            .unwrap_or(col);
        if a[pivot * dim + col].abs() < 1e-300 {
            return Err("singular system".to_owned());
        }
        if pivot != col {
            for k in 0..dim {
                a.swap(col * dim + k, pivot * dim + k);
            }
            for rhs in rhs_cols.iter_mut() {
                rhs.swap(col, pivot);
            }
        }
        let inv = 1.0 / a[col * dim + col];
        for row in col + 1..dim {
            let factor = a[row * dim + col] * inv;
            if factor == 0.0 {
                continue;
            }
            for k in col..dim {
                a[row * dim + k] -= factor * a[col * dim + k];
            }
            for rhs in rhs_cols.iter_mut() {
                rhs[row] -= factor * rhs[col];
            }
        }
    }
    let mut sols = Vec::with_capacity(rhs_cols.len());
    for rhs in rhs_cols.iter() {
        let mut x = vec![0.0f64; dim];
        for row in (0..dim).rev() {
            let tail: f64 = (row + 1..dim).map(|k| a[row * dim + k] * x[k]).sum();
            x[row] = (rhs[row] - tail) / a[row * dim + row];
        }
        sols.push(x);
    }
    Ok(sols)
}

/// The trace width giving a Hammerstad-Jensen impedance of `z0_ohms`, by bisection over
/// `W / h` in `0.01..100` (the impedance falls monotonically with width).
pub fn microstrip_width_for_z0(
    z0_ohms: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> Result<f64, String> {
    let z = |w: f64| microstrip_hammerstad_jensen(w, height_m, epsilon_r, thickness_m);
    let (mut lo, mut hi) = (0.01 * height_m, 100.0 * height_m);
    if !(z(hi)?.z0_ohms..=z(lo)?.z0_ohms).contains(&z0_ohms) {
        return Err(format!("{z0_ohms} ohm is out of reach for W/h in 0.01..100"));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if z(mid)?.z0_ohms > z0_ohms {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// The trace width giving a Kirschning-Jensen differential impedance of `z_diff_ohms` for a
/// fixed edge-to-edge gap `gap_m`, by bisection over `W / h` in `0.01..50`.
pub fn coupled_microstrip_width_for_zdiff(
    z_diff_ohms: f64,
    gap_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> Result<f64, String> {
    let z = |w: f64| coupled_microstrip_kirschning_jensen(w, gap_m, height_m, epsilon_r, thickness_m);
    let (mut lo, mut hi) = (0.01 * height_m, 50.0 * height_m);
    if !(z(hi)?.z_diff_ohms..=z(lo)?.z_diff_ohms).contains(&z_diff_ohms) {
        return Err(format!(
            "{z_diff_ohms} ohm differential is out of reach for W/h in 0.01..50 at gap {:.3} mm",
            gap_m * 1e3
        ));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if z(mid)?.z_diff_ohms > z_diff_ohms {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

// ---------------------------------------------------------------------------------------------
// Antenna array & microstrip patch analytical formulas (Balanis 4e Ch. 6 & Ch. 14)
// ---------------------------------------------------------------------------------------------

/// Amplitude excitation taper across an antenna array axis.
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 6.8.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayTaper {
    /// Equal excitation amplitude across all elements.
    Uniform,
    /// Binomial (Pascal's triangle) weights: `C(N - 1, k)` for zero sidelobes at `d <= lambda/2`.
    Binomial,
}

/// Computes the unnormalized element amplitude weights along one axis of length `n` for `taper`.
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 6.8.2
/// ("Binomial Array").
pub fn array_taper_weights(n: usize, taper: ArrayTaper) -> Vec<f64> {
    let n = n.max(1);
    match taper {
        ArrayTaper::Uniform => vec![1.0; n],
        ArrayTaper::Binomial => {
            let mut row = vec![1.0; n];
            let mut c = 1.0f64;
            for (k, slot) in row.iter_mut().enumerate().skip(1) {
                c = c * ((n - k) as f64) / (k as f64);
                *slot = c;
            }
            row
        }
    }
}

/// Progressive inter-element phase shifts `(beta_x, beta_y)` (radians) to steer a 2D planar array
/// with spacings `(dx_m, dy_m)` and free-space wavenumber `k0 = 2 * pi / lambda_0` toward
/// `(theta_0_rad, phi_0_rad)`.
///
/// ```text
/// beta_x = -k0 * dx * sin(theta_0) * cos(phi_0)
/// beta_y = -k0 * dy * sin(theta_0) * sin(phi_0)
/// ```
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 6.10.1,
/// Eq. (6-88a)–(6-88b).
pub fn planar_array_progressive_phases(
    k0: f64,
    dx_m: f64,
    dy_m: f64,
    theta_0_rad: f64,
    phi_0_rad: f64,
) -> (f64, f64) {
    let st = theta_0_rad.sin();
    let (sp, cp) = phi_0_rad.sin_cos();
    (-k0 * dx_m * st * cp, -k0 * dy_m * st * sp)
}

/// Separable 2D planar array factor power `|AF_x(theta, phi)|^2 * |AF_y(theta, phi)|^2` for an
/// `Mx × My` rectangular lattice with spacings `(dx_m, dy_m)`, progressive phases `(beta_x, beta_y)`,
/// and per-axis amplitude weights `(weights_x, weights_y)`.
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 6.10.1,
/// Eq. (6-85)–(6-87).
#[allow(clippy::too_many_arguments)]
pub fn planar_array_factor_power(
    dx_m: f64,
    dy_m: f64,
    k0: f64,
    beta_x: f64,
    beta_y: f64,
    weights_x: &[f64],
    weights_y: &[f64],
    theta_rad: f64,
    phi_rad: f64,
) -> f64 {
    let st = theta_rad.sin();
    let (sp, cp) = phi_rad.sin_cos();
    let cx = 0.5 * ((weights_x.len() as f64) - 1.0);
    let cy = 0.5 * ((weights_y.len() as f64) - 1.0);

    let psi_x = k0 * dx_m * st * cp + beta_x;
    let psi_y = k0 * dy_m * st * sp + beta_y;

    let mut af_x = Complex64::ZERO;
    for (m, &w) in weights_x.iter().enumerate() {
        af_x += Complex64::from_polar(w, ((m as f64) - cx) * psi_x);
    }
    let mut af_y = Complex64::ZERO;
    for (n, &w) in weights_y.iter().enumerate() {
        af_y += Complex64::from_polar(w, ((n as f64) - cy) * psi_y);
    }
    af_x.norm_sqr() * af_y.norm_sqr()
}

/// Resonant frequency (Hz) of a rectangular microstrip patch of resonant length `length_m` and width `width_m`, on a
/// substrate `height_m` thick with `epsilon_r`. The fields reach past both ends, so the patch acts as if it were longer.
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 14.2.1,
/// Eq. (14-1)–(14-4).
pub fn rectangular_patch_resonance_hz(length_m: f64, width_m: f64, height_m: f64, epsilon_r: f64) -> f64 {
    let (w, h, er) = (width_m, height_m, epsilon_r);
    let eps_reff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / (1.0 + 12.0 * h / w).sqrt();
    let dl_over_h = 0.412 * ((eps_reff + 0.3) * (w / h + 0.264))
        / ((eps_reff - 0.258) * (w / h + 0.8));
    let l_eff = length_m + 2.0 * dl_over_h * h;
    C0_SI / (2.0 * l_eff * eps_reff.sqrt())
}

/// Radiation efficiency of a rectangular microstrip patch at its resonance, for a thin substrate: how much of the power it
/// takes in gets away from it. `size_m` is its resonant length, its width and the height of the substrate, and
/// `surface_ohms` the resistance of a square of the copper.
///
/// Waves along the substrate count as radiated, as they leave at the edges of a board that isn't endless.
///
/// Reference: D. R. Jackson, *ECE 6345*, University of Houston, Notes 16, "CAD for Gain and Efficiency", after D. R. Jackson
/// and N. G. Alexopoulos, "Simple approximate formulas for input resistance, bandwidth, and efficiency of a resonant
/// rectangular patch", *IEEE Trans. Antennas Propag.*, 1991.
pub fn rectangular_patch_efficiency(
    size_m: [f64; 3],
    epsilon_r: f64,
    loss_tangent: f64,
    surface_ohms: f64,
    freq_hz: f64,
) -> f64 {
    const A2: f64 = -0.16605;
    const A4: f64 = 0.00761;
    const C2: f64 = -0.0914153;
    // In radians at the speed of light
    let [length, width, height] = size_m.map(|m| 2.0 * PI * freq_hz / C0_SI * m);
    let (l2, w2) = (length * length, width * width);
    let c1 = 1.0 - 1.0 / epsilon_r + 0.4 / (epsilon_r * epsilon_r);
    // What a patch radiates over what a small dipole with its current does
    let p = 1.0 + A2 / 10.0 * w2 + (A2 * A2 + 2.0 * A4) * (3.0 / 560.0) * w2 * w2 + C2 / 5.0 * l2 + A2 * C2 / 70.0 * w2 * l2;
    let space = 8.0 / (3.0 * PI) / epsilon_r * (width / length) * height * c1 * p;
    let along_board = space * height * (3.0 * PI / 4.0) / c1 * (1.0 - 1.0 / epsilon_r).powi(3);
    let radiated = space + along_board;
    let lost = loss_tangent + 2.0 * surface_ohms / (ETA_0_SI * height);
    radiated / (radiated + lost)
}

/// Two-slot cavity-model element factor (linear power) for a rectangular microstrip patch of
/// resonant length `length_m` (along `X`, E-plane) and width `width_m` (along `Y`, H-plane) over
/// an infinite ground plane (`+Z` upper hemisphere, `0` for `cos(theta) <= 0`).
///
/// ```text
/// EF^2(theta, phi) = cos^2((k0 L / 2) sin(theta) cos(phi))
///                  * sinc^2((k0 W / 2) sin(theta) sin(phi))
///                  * (cos^2(theta) cos^2(phi) + sin^2(phi))
/// ```
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 14.2.2,
/// Eq. (14-43)–(14-50).
pub fn rectangular_patch_element_factor_power(
    length_m: f64,
    width_m: f64,
    k0: f64,
    theta_rad: f64,
    phi_rad: f64,
) -> f64 {
    let ct = theta_rad.cos();
    if ct <= 0.0 {
        return 0.0;
    }
    let st = theta_rad.sin();
    let (sp, cp) = phi_rad.sin_cos();
    let u_x = 0.5 * k0 * length_m * st * cp;
    let u_y = 0.5 * k0 * width_m * st * sp;
    let sinc_y = if u_y.abs() < 1e-9 {
        1.0
    } else {
        u_y.sin() / u_y
    };
    u_x.cos().powi(2) * sinc_y.powi(2) * (ct * ct * cp * cp + sp * sp)
}

/// Sample Pearson correlation coefficient between `a` and `b` (`0.0` if fewer than 2 samples or
/// zero variance).
pub fn pearson_correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let mean_a = a[..n].iter().sum::<f64>() / (n as f64);
    let mean_b = b[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut den_a = 0.0;
    let mut den_b = 0.0;
    for i in 0..n {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        num += da * db;
        den_a += da * da;
        den_b += db * db;
    }
    let denom = (den_a * den_b).sqrt();
    if denom > 1e-15 { num / denom } else { 0.0 }
}

/// Shortest unsigned angular separation between `a_deg` and `b_deg` in `[0°, 180°]`.
pub fn wrap_angle_diff_deg(a_deg: f64, b_deg: f64) -> f64 {
    let mut d = (a_deg - b_deg) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

// ---------------------------------------------------------------------------------------------
// Stripline & Coupled Stripline analytical formulas (Cohn 1954 / 1955; Wadell 1991 Ch. 3.5)
// ---------------------------------------------------------------------------------------------

/// Exact ratio `K(k) / K(sqrt(1 - k^2))` of complete elliptic integrals of the first kind via
/// the Arithmetic-Geometric Mean (AGM): `K(k) = pi / (2 * AGM(1, sqrt(1 - k^2)))`, so
/// `K(k) / K(k') = AGM(1, k) / AGM(1, k')`.
fn elliptic_k_ratio(k: f64) -> f64 {
    fn agm(mut a: f64, mut b: f64) -> f64 {
        for _ in 0..32 {
            let next_a = 0.5 * (a + b);
            let next_b = (a * b).sqrt();
            if (next_a - next_b).abs() <= 1e-15 * next_a {
                return next_a;
            }
            a = next_a;
            b = next_b;
        }
        0.5 * (a + b)
    }
    let k = k.clamp(f64::MIN_POSITIVE, 1.0 - 1e-15);
    let kp = (1.0 - k * k).max(1e-30).sqrt();
    agm(1.0, k) / agm(1.0, kp)
}

/// Grounded (conductor-backed) coplanar waveguide of zero thickness: a strip `w_m` wide with
/// coplanar ground `s_m` from each edge, reaching far out, and a ground plane `h_m` below
/// through a substrate of `epsilon_r`, air above. Returns `(Z0, ε_eff)` by conformal mapping.
///
/// Reference: B. C. Wadell, *Transmission Line Design Handbook* (1991), §3.4.3.
pub fn grounded_cpw_z0(w_m: f64, s_m: f64, h_m: f64, epsilon_r: f64) -> Result<(f64, f64), String> {
    if !(w_m > 0.0 && s_m > 0.0 && h_m > 0.0 && epsilon_r >= 1.0) {
        return Err(format!(
            "grounded CPW needs positive sizes and εr ≥ 1 (w {w_m}, s {s_m}, h {h_m}, εr {epsilon_r})"
        ));
    }
    let b = w_m + 2.0 * s_m;
    let k = w_m / b;
    let k3 = (PI * w_m / (4.0 * h_m)).tanh() / (PI * b / (4.0 * h_m)).tanh();
    // K(k)/K(k') for the coplanar slots and for the plane below.
    let (r, r3) = (elliptic_k_ratio(k), elliptic_k_ratio(k3));
    let x = r3 / r;
    let e_eff = (1.0 + epsilon_r * x) / (1.0 + x);
    let z0 = (ETA_0_SI / 2.0) / e_eff.sqrt() / (r + r3);
    Ok((z0, e_eff))
}

/// Cohn's exact single-edge fringing capacitance factor `C_f(t / b) / epsilon` for a strip of
/// thickness `t` centered between ground planes spaced by `b`.
///
/// Reference: S. B. Cohn, *IRE Trans. MTT-2*, July 1954, Eq. (6).
fn cohn_fringing_cf(t_over_b: f64) -> f64 {
    if t_over_b <= 1e-12 {
        return (2.0 / PI) * 2.0_f64.ln();
    }
    // b / (b - t)
    let x = 1.0 / (1.0 - t_over_b.clamp(1e-12, 0.999));
    (2.0 * x * (x + 1.0).ln() - (x - 1.0) * (x * x - 1.0).ln()) / PI
}

/// Air-filled symmetric stripline impedance `Z0_air` for width `w`, total plane spacing `b`, and
/// strip thickness `t`.
///
/// Without thickness, it is exact. Thick copper is like a wider strip of no thickness between planes that are nearer to
/// each other, and Wheeler has how much wider. Cohn's formula for wide strips is better for very thick copper. It
/// ignores that the two edges share their field, so it is never too high, and the higher of the two is the closer one.
/// Within 0.35 % of a fine 2D solve for `w >= 0.1 b` and `t <= 0.2 b`, and within 1 % up to `t = 0.4 b`.
///
/// References: S. B. Cohn, *IRE Trans. MTT-2*, July 1954, Eq. (1) and (5); H. A. Wheeler, *"Transmission-Line Properties
/// of a Strip Line Between Parallel Planes"*, IEEE Trans. MTT-26, Nov. 1978.
fn symmetric_stripline_z0_air(w: f64, b: f64, t: f64) -> f64 {
    let gap = (b - t).max(1e-15);
    let without_thickness = |w: f64| (ETA_0_SI / 4.0) * elliptic_k_ratio(1.0 / (0.5 * PI * w / gap).cosh());
    let x = t / b;
    if x <= 1e-12 {
        return without_thickness(w);
    }
    // t / (b - t)
    let steps = t / gap;
    let m = 2.0 / (1.0 + 2.0 / 3.0 * steps);
    let edges = (x / (2.0 - x)).powi(2) + (0.0796 * x / (w / b + 1.1 * x)).powf(m);
    let wider = t / PI * (1.0 - 0.5 * edges.ln());
    let wide = (ETA_0_SI / 4.0) / (w / gap + cohn_fringing_cf(x));
    without_thickness(w + wider).max(wide)
}

/// Analytical quasi-TEM stripline parameters (symmetric or offset, homogeneous or dual-dielectric).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StriplineAnalytics {
    pub z0_ohms: f64,
    pub eps_eff: f64,
    pub phase_velocity_m_s: f64,
    pub total_plate_spacing_m: f64,
}

/// Analytical impedance of a symmetric or offset stripline of width `width_m`, thickness
/// `thickness_m`, dielectric height `height_below_m` (with `er_below`) below the trace, and
/// dielectric height `height_above_m` (with `er_above`) above the trace.
///
/// For symmetric homogeneous stripline (`height_below == height_above`, `er_below == er_above`),
/// this is Cohn's formula with `eps_eff = epsilon_r`, or Wheeler's for a narrow trace of thick copper. For offset
/// or dual-dielectric striplines, top and bottom half-space capacitances are superposed
/// (Shelton 1966 / Wadell Ch. 3.5.3).
///
/// References:
/// - S. B. Cohn, *"Characteristic Impedance of the Shielded-Strip Transmission Line"*,
///   IRE Trans. MTT-2, July 1954, pp. 52–57.
/// - H. A. Wheeler, *"Transmission-Line Properties of a Strip Line Between Parallel Planes"*,
///   IEEE Trans. MTT-26, Nov. 1978, pp. 866–876.
/// - B. C. Wadell, *Transmission Line Design Handbook*, 1991, Ch. 3.5.1–3.5.3.
pub fn stripline_cohn(
    width_m: f64,
    height_below_m: f64,
    er_below: f64,
    height_above_m: f64,
    er_above: f64,
    thickness_m: f64,
) -> Result<StriplineAnalytics, String> {
    if width_m <= 0.0 || height_below_m <= 0.0 || height_above_m <= 0.0 {
        return Err("width_m, height_below_m, and height_above_m must be positive".to_owned());
    }
    if er_below < 1.0 || er_above < 1.0 {
        return Err("er_below and er_above must be >= 1.0".to_owned());
    }
    if thickness_m < 0.0 {
        return Err("thickness_m must be >= 0.0".to_owned());
    }

    let b1 = 2.0 * height_below_m + thickness_m;
    let b2 = 2.0 * height_above_m + thickness_m;
    let z_air_1 = symmetric_stripline_z0_air(width_m, b1, thickness_m);
    let z_air_2 = symmetric_stripline_z0_air(width_m, b2, thickness_m);

    // Per-unit-length capacitances in air and in dielectric (split between lower and upper halves)
    let c_air_1 = 1.0 / (C0_SI * z_air_1);
    let c_air_2 = 1.0 / (C0_SI * z_air_2);
    let c_air = 0.5 * (c_air_1 + c_air_2);
    let c_diel = 0.5 * (er_below * c_air_1 + er_above * c_air_2);

    let eps_eff = c_diel / c_air;
    let z0_ohms = 1.0 / (C0_SI * (c_diel * c_air).sqrt());
    let phase_velocity_m_s = C0_SI / eps_eff.sqrt();

    Ok(StriplineAnalytics {
        z0_ohms,
        eps_eff,
        phase_velocity_m_s,
        total_plate_spacing_m: height_below_m + height_above_m + thickness_m,
    })
}

/// Analytical even/odd/differential/common-mode parameters for a symmetric edge-coupled stripline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledStriplineAnalytics {
    pub z0_even_ohms: f64,
    pub z0_odd_ohms: f64,
    pub z_diff_ohms: f64,
    pub z_common_ohms: f64,
    pub coupling_k: f64,
    pub coupling_db: f64,
    pub eps_eff: f64,
    pub phase_velocity_m_s: f64,
}

/// Symmetric edge-coupled stripline modal impedances (`Z0e`, `Z0o`, `Z_diff = 2 Z0o`,
/// `Z_comm = Z0e / 2`, coupling `k`) for trace width `width_m`, edge-to-edge spacing `gap_m`,
/// ground-to-ground spacing `b_m = 2 h + t`, relative permittivity `epsilon_r`, and strip
/// thickness `thickness_m`.
///
/// Reference: S. B. Cohn, *"Shielded Coupled-Strip Transmission Line"*, IRE Trans. MTT-3,
/// Oct. 1955, pp. 29–38.
pub fn coupled_stripline_cohn(
    width_m: f64,
    gap_m: f64,
    b_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> Result<CoupledStriplineAnalytics, String> {
    if width_m <= 0.0 || gap_m <= 0.0 || b_m <= thickness_m {
        return Err("width_m > 0, gap_m > 0, and b_m > thickness_m are required".to_owned());
    }
    if epsilon_r < 1.0 || thickness_m < 0.0 {
        return Err("epsilon_r >= 1.0 and thickness_m >= 0.0 are required".to_owned());
    }

    let tanh_w = (0.5 * PI * width_m / b_m).tanh();
    let tanh_ws = (0.5 * PI * (width_m + gap_m) / b_m).tanh();
    let ke = tanh_w * tanh_ws;
    let ko = (tanh_w / tanh_ws).min(1.0 - 1e-15);

    // Zero-thickness exact conformal mapping: Z0 = (eta0 / (4 sqrt(er))) * K(k') / K(k)
    let mut z0e = (ETA_0_SI / (4.0 * epsilon_r.sqrt())) / elliptic_k_ratio(ke);
    let mut z0o = (ETA_0_SI / (4.0 * epsilon_r.sqrt())) / elliptic_k_ratio(ko);

    // Finite-thickness correction (Cohn 1955): scale by single-strip thickness ratio
    if thickness_m > 1e-12 * b_m {
        let ratio = symmetric_stripline_z0_air(width_m, b_m, thickness_m)
            / symmetric_stripline_z0_air(width_m, b_m, 0.0);
        z0e *= ratio;
        z0o *= ratio;
    }

    let z_diff_ohms = 2.0 * z0o;
    let z_common_ohms = 0.5 * z0e;
    let coupling_k = (z0e - z0o) / (z0e + z0o);
    let coupling_db = 20.0 * coupling_k.abs().max(1e-15).log10();

    Ok(CoupledStriplineAnalytics {
        z0_even_ohms: z0e,
        z0_odd_ohms: z0o,
        z_diff_ohms,
        z_common_ohms,
        coupling_k,
        coupling_db,
        eps_eff: epsilon_r,
        phase_velocity_m_s: C0_SI / epsilon_r.sqrt(),
    })
}

#[cfg(test)]
mod diff_coax_tests {
    use super::*;

    #[test]
    fn grounded_cpw_reduces_to_cpw_far_from_the_plane_and_sits_near_50_ohms_on_2_layers() {
        // The plane far below: plain CPW, half in the substrate and half in air.
        let (_, e_eff) = grounded_cpw_z0(0.5e-3, 0.2e-3, 1.0, 4.4).unwrap();
        assert!((e_eff - 2.7).abs() < 0.01, "{e_eff}");
        // A 1.6 mm two-layer board: about 1.4 mm with 0.25 mm gaps is 50 ohm.
        let (z0, _) = grounded_cpw_z0(1.4e-3, 0.25e-3, 1.6e-3, 4.4).unwrap();
        assert!((45.0..56.0).contains(&z0), "{z0}");
        // Narrower gaps couple harder to the coplanar ground: lower impedance.
        let (tight, _) = grounded_cpw_z0(1.4e-3, 0.1e-3, 1.6e-3, 4.4).unwrap();
        assert!(tight < z0);
        assert!(grounded_cpw_z0(0.0, 0.1e-3, 1.6e-3, 4.4).is_err());
    }

    #[test]
    fn rods_solve_matches_the_even_ring_and_rises_with_gaps() {
        let (rb, rc, rr, er) = (0.2e-3, 1.15e-3, 0.15e-3, 4.4);
        let ring = |n: usize, keep: &dyn Fn(usize) -> bool| -> Vec<(f64, f64)> {
            (0..n)
                .filter(|&k| keep(k))
                .map(|k| {
                    let phi = 2.0 * PI * k as f64 / n as f64;
                    (rc * phi.cos(), rc * phi.sin())
                })
                .collect()
        };
        let even = coax_cage_impedance_2d(rb, rc, rr, 8, er, 48).unwrap();
        let rods = coax_rods_impedance_2d(rb, &ring(8, &|_| true), rr, er, 48).unwrap();
        assert!((rods / even - 1.0).abs() < 1e-9, "{rods} vs {even}");
        // Dropping the rods on the X axis (where through-hole traces run) raises Z.
        let gapped = coax_rods_impedance_2d(rb, &ring(8, &|k| k % 4 != 0), rr, er, 48).unwrap();
        assert!(gapped > rods, "{gapped} vs {rods}");
        assert!(coax_rods_impedance_2d(rb, &[], rr, er, 48).is_err());
    }

    #[test]
    fn unstitched_diff_via_matches_twin_lead_closed_form() {
        let rb = 0.2e-3;
        let pitch = 1.0e-3;
        let er = 4.4;
        let res = diff_coax_cage_impedance_2d(rb, pitch, &[], 0.0, er, 32)
            .expect("twin-lead 2D solve");
        let exact = (ETA_0_SI / (PI * er.sqrt())) * (pitch / (2.0 * rb)).acosh();
        assert!(
            (res.z_diff_ohms - exact).abs() / exact < 1e-3,
            "got {}, exact {}",
            res.z_diff_ohms,
            exact
        );
        assert!(res.z_common_ohms.is_none());
    }

    #[test]
    fn stitched_diff_via_lowers_zdiff_and_computes_even_mode() {
        let rb = 0.2e-3;
        let pitch = 1.0e-3;
        let rc = 1.0e-3;
        let rr = 0.15e-3;
        let er = 4.4;
        let unstitched = diff_coax_cage_impedance_2d(rb, pitch, &[], 0.0, er, 24).unwrap();
        // Place 4 rods per arc on the two outer arcs
        let alpha = (0.5 * pitch / rc).asin();
        let n_per_arc = 4usize;
        let span = PI + 2.0 * alpha;
        let mut rods = Vec::new();
        for k in 0..n_per_arc {
            let frac = (k as f64 + 0.5) / n_per_arc as f64;
            let phi_p = -alpha + frac * span;
            rods.push((rc * phi_p.cos(), 0.5 * pitch + rc * phi_p.sin()));
            let phi_n = PI - alpha + frac * span;
            rods.push((rc * phi_n.cos(), -0.5 * pitch + rc * phi_n.sin()));
        }
        let stitched = diff_coax_cage_impedance_2d(rb, pitch, &rods, rr, er, 24).unwrap();
        assert!(stitched.z_diff_ohms < unstitched.z_diff_ohms);
        assert!(stitched.z_common_ohms.is_some());
        assert!(stitched.coupling_k.unwrap() > 0.0 && stitched.coupling_k.unwrap() < 1.0);
    }

    #[test]
    fn coupled_microstrip_width_solver_hits_100ohm() {
        let w = coupled_microstrip_width_for_zdiff(100.0, 0.25e-3, 0.4e-3, 4.4, 0.0).unwrap();
        let res = coupled_microstrip_kirschning_jensen(w, 0.25e-3, 0.4e-3, 4.4, 0.0).unwrap();
        assert!((res.z_diff_ohms - 100.0).abs() < 1e-3);
    }

    #[test]
    fn stripline_cohn_is_continuous_at_zero_thickness() {
        let z_zero = stripline_cohn(0.5e-3, 0.4e-3, 4.4, 0.4e-3, 4.4, 0.0).unwrap().z0_ohms;
        let z_tiny = stripline_cohn(0.5e-3, 0.4e-3, 4.4, 0.4e-3, 4.4, 1e-9).unwrap().z0_ohms;
        assert!(
            ((z_tiny - z_zero) / z_zero).abs() < 0.005,
            "discontinuity at t->0: z_zero={z_zero:.3}, z_tiny={z_tiny:.3}"
        );
    }
}
