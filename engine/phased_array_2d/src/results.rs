//! Post-processed radiation pattern cuts, 3D directivity sphere, and Balanis theoretical
//! comparison metrics for a 2D planar microstrip patch phased array.

use std::f64::consts::PI;

use ec_fdtd_3d::FarFieldResult;
use rf_math::{
    pearson_correlation, planar_array_factor_power, rectangular_patch_element_factor_power,
    wrap_angle_diff_deg,
};

use crate::config::PhasedArrayConfig;

/// Floor (dBi) used for plotting and pattern correlation comparisons.
pub const PATTERN_FLOOR_DB: f64 = -35.0;

/// Analytical Balanis planar Array Factor × rectangular patch Element Factor (linear power).
///
/// Reference: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 6.10 & Ch. 14.2.
pub fn analytical_planar_pattern_linear(
    config: &PhasedArrayConfig,
    theta_rad: f64,
    phi_rad: f64,
) -> f64 {
    let ef_pow = rectangular_patch_element_factor_power(
        config.patch_length_m,
        config.patch_width_m,
        2.0 * PI / config.wavelength_m(),
        theta_rad,
        phi_rad,
    );
    if ef_pow <= 0.0 {
        return 0.0;
    }
    let k0 = 2.0 * PI / config.wavelength_m();
    let d_m = config.spacing_m();
    let (beta_x, beta_y) = config.progressive_phases_rad();
    let wx = config.axis_weights(config.nx_elements);
    let wy = config.axis_weights(config.ny_elements);
    let af_pow =
        planar_array_factor_power(d_m, d_m, k0, beta_x, beta_y, &wx, &wy, theta_rad, phi_rad);
    af_pow * ef_pow
}

/// Evaluates the normalized Balanis pattern in dBi along `(theta_rad, phi_rad)`, anchored to
/// `peak_ref_dbi` and clamped at [`PATTERN_FLOOR_DB`].
pub fn analytical_cut_dbi(
    config: &PhasedArrayConfig,
    theta_rad: &[f64],
    phi_rad: &[f64],
    peak_ref_dbi: f64,
) -> Vec<f64> {
    let lin: Vec<f64> = theta_rad
        .iter()
        .zip(phi_rad.iter())
        .map(|(&th, &ph)| analytical_planar_pattern_linear(config, th, ph))
        .collect();
    let max_lin = lin.iter().copied().fold(1e-18_f64, f64::max);
    lin.into_iter()
        .map(|v| {
            let rel_db = 10.0 * (v / max_lin).max(1e-12).log10();
            (peak_ref_dbi + rel_db).max(PATTERN_FLOOR_DB)
        })
        .collect()
}

/// Evaluated 2D cuts, 3D sphere, and error metrics for a 2D planar phased array run.
#[derive(Clone, Debug)]
pub struct PhasedArrayResults {
    /// Elevation cut in the `+Z` hemisphere (`[-90°, +90°]` at `phi = steer_phi_deg`).
    pub elevation_deg: Vec<f64>,
    pub elevation_dbi: Vec<f64>,
    pub elevation_ref_dbi: Vec<f64>,
    /// Azimuth cone cut (`[0°, 360°]` at `theta = azimuth_cut_theta_deg`).
    pub azimuth_deg: Vec<f64>,
    pub azimuth_dbi: Vec<f64>,
    pub azimuth_ref_dbi: Vec<f64>,
    /// Measured peak elevation angle (deg) in the `+Z` hemisphere.
    pub theta_peak_deg: f64,
    /// Measured peak azimuth angle (deg).
    pub phi_peak_deg: f64,
    /// Unsigned angular error between `phi_peak_deg` and `config.steer_phi_deg` (deg).
    pub phi_peak_error_deg: f64,
    /// Peak directivity in the `+Z` hemisphere (dBi).
    pub d_max_dbi: f64,
    /// Front-to-back ratio `+Z` vs `-Z` (dB).
    pub front_to_back_db: f64,
    /// Pearson correlation between linear-amplitude FDTD elevation cut and Balanis reference.
    pub elevation_corr: f64,
    /// Raw NTFF results for polar/3D rendering.
    pub elev_cut: FarFieldResult,
    pub azim_cut: FarFieldResult,
    pub sphere: FarFieldResult,
    pub sphere_n_theta: usize,
    pub sphere_n_phi: usize,
}

impl PhasedArrayResults {
    /// Computes [`PhasedArrayResults`] from the three NTFF reductions (`elev_cut`, `azim_cut`,
    /// `sphere`) evaluated at `config`'s steering plane.
    pub fn from_ntff(
        config: &PhasedArrayConfig,
        elev_cut: FarFieldResult,
        azim_cut: FarFieldResult,
        sphere: FarFieldResult,
        cut_samples: usize,
        sphere_n_theta: usize,
        sphere_n_phi: usize,
    ) -> Self {
        let elev_dbi = &elev_cut.directivity_dbi;
        let elev_th = &elev_cut.theta_rad;
        let elev_ph = &elev_cut.phi_rad;

        // Signed elevation cut in +Z hemisphere: [-90°, 0°) from phi0+180° half, [0°, +90°] from +phi0 half
        let mut signed_th_deg = Vec::with_capacity(cut_samples);
        let mut signed_th_rad = Vec::with_capacity(cut_samples);
        let mut signed_ph_rad = Vec::with_capacity(cut_samples);
        let mut signed_sim_dbi = Vec::with_capacity(cut_samples);

        let total_elev = elev_dbi.len();
        let half_90 = (cut_samples - 1) / 2;
        for k in (1..=half_90).rev() {
            let idx = total_elev.saturating_sub(k);
            if idx < total_elev {
                signed_th_deg.push(-elev_th[idx].to_degrees());
                signed_th_rad.push(elev_th[idx]);
                signed_ph_rad.push(elev_ph[idx]);
                signed_sim_dbi.push(elev_dbi[idx].max(PATTERN_FLOOR_DB));
            }
        }
        for idx in 0..=half_90 {
            if idx < total_elev {
                signed_th_deg.push(elev_th[idx].to_degrees());
                signed_th_rad.push(elev_th[idx]);
                signed_ph_rad.push(elev_ph[idx]);
                signed_sim_dbi.push(elev_dbi[idx].max(PATTERN_FLOOR_DB));
            }
        }

        let elev_peak_idx = signed_sim_dbi
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        let theta_peak_deg = signed_th_deg.get(elev_peak_idx).copied().unwrap_or(0.0);
        let elev_peak_dbi = signed_sim_dbi
            .get(elev_peak_idx)
            .copied()
            .unwrap_or(PATTERN_FLOOR_DB);

        let elev_ref_dbi =
            analytical_cut_dbi(config, &signed_th_rad, &signed_ph_rad, elev_peak_dbi);
        let sim_lin: Vec<f64> = signed_sim_dbi
            .iter()
            .map(|&d| 10.0_f64.powf((d - elev_peak_dbi) / 20.0))
            .collect();
        let ref_lin: Vec<f64> = elev_ref_dbi
            .iter()
            .map(|&d| 10.0_f64.powf((d - elev_peak_dbi) / 20.0))
            .collect();
        let elevation_corr = pearson_correlation(&sim_lin, &ref_lin);

        // Azimuth cone cut at theta = azimuth_cut_theta_deg
        let az_dbi: Vec<f64> = azim_cut
            .directivity_dbi
            .iter()
            .map(|&d| d.max(PATTERN_FLOOR_DB))
            .collect();
        let az_ph_deg: Vec<f64> = azim_cut
            .phi_rad
            .iter()
            .map(|&p| p.to_degrees())
            .collect();
        let az_peak_idx = az_dbi
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        let phi_peak_deg = az_ph_deg.get(az_peak_idx).copied().unwrap_or(0.0);
        let az_peak_dbi = az_dbi.get(az_peak_idx).copied().unwrap_or(PATTERN_FLOOR_DB);
        let az_ref_dbi = analytical_cut_dbi(
            config,
            &azim_cut.theta_rad,
            &azim_cut.phi_rad,
            az_peak_dbi,
        );

        // Global 3D sphere peak directivity and Front-to-Back Ratio (+Z vs -Z hemisphere)
        let mut d_max_front = f64::NEG_INFINITY;
        let mut d_max_back = f64::NEG_INFINITY;
        for (it, &d) in sphere.directivity_dbi.iter().enumerate() {
            let row = it / sphere_n_phi;
            if row <= sphere_n_theta / 2 {
                d_max_front = d_max_front.max(d);
            } else if row > (sphere_n_theta * 3) / 4 {
                d_max_back = d_max_back.max(d);
            }
        }
        let d_max_dbi = if d_max_front.is_finite() {
            d_max_front
        } else {
            elev_peak_dbi
        };
        let front_to_back_db = if d_max_back.is_finite() {
            d_max_dbi - d_max_back
        } else {
            30.0
        };

        Self {
            elevation_deg: signed_th_deg,
            elevation_dbi: signed_sim_dbi,
            elevation_ref_dbi: elev_ref_dbi,
            azimuth_deg: az_ph_deg,
            azimuth_dbi: az_dbi,
            azimuth_ref_dbi: az_ref_dbi,
            theta_peak_deg,
            phi_peak_deg,
            phi_peak_error_deg: wrap_angle_diff_deg(phi_peak_deg, config.steer_phi_deg),
            d_max_dbi,
            front_to_back_db,
            elevation_corr,
            elev_cut,
            azim_cut,
            sphere,
            sphere_n_theta,
            sphere_n_phi,
        }
    }
}
