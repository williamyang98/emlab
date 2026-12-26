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

/// Elevations further than this from +z are left out of `elevation_rms_error_db`: the finite ground
/// plane lifts the pattern near the horizon, which the analytical one knows nothing about.
const RMS_ERROR_RANGE_DEG: f64 = 75.0 + 1e-6;

/// Levels further than this below the peak count as equal in `elevation_rms_error_db`. The analytical pattern goes to
/// zero in its nulls, but the edges of a real ground plane fill them a little. In decibels, such a null would count for
/// more than the whole beam.
const RMS_ERROR_DEPTH_DB: f64 = 20.0;

/// The highest `elevation_rms_error_db` of a pattern that is as it should be. All presets are below it, and most are
/// above it when compared with a pattern of another taper, or steered 5° away.
pub const MAX_RMS_ERROR_DB: f64 = 2.0;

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

/// The analytical elevation (`[-90°, +90°]`) and azimuth (`[0°, 360°]`) cuts as `[degrees, dBi]`
/// points with their peaks at `peak_ref_dbi`, for showing before anything has been simulated.
pub fn analytical_cuts(
    config: &PhasedArrayConfig,
    samples: usize,
    peak_ref_dbi: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let cut = |first_deg: f64, last_deg: f64, direction: &dyn Fn(f64) -> (f64, f64)| {
        let step = (last_deg - first_deg) / (samples.max(2) - 1) as f64;
        let angles: Vec<f64> = (0..samples.max(2)).map(|i| first_deg + step * i as f64).collect();
        let (theta, phi): (Vec<f64>, Vec<f64>) = angles.iter().map(|&a| direction(a)).unzip();
        let dbi = analytical_cut_dbi(config, &theta, &phi, peak_ref_dbi);
        angles.into_iter().zip(dbi).map(|(a, d)| [a, d]).collect()
    };
    let steer_phi = config.steer_phi_deg.to_radians();
    let cone_theta = config.azimuth_cut_theta_deg().to_radians();
    (
        cut(-90.0, 90.0, &|a| {
            (a.abs().to_radians(), if a < 0.0 { steer_phi + PI } else { steer_phi })
        }),
        cut(0.0, 360.0, &|a| (cone_theta, a.to_radians())),
    )
}

/// The samples of a full elevation cut as `(signed theta in degrees, index)`, from behind the array
/// over +z (0°) and down the steered side to behind it again (180°).
fn signed_elevation(cut: &FarFieldResult) -> impl Iterator<Item = (f64, usize)> + '_ {
    // `eval_ntff_full_phi_cut` goes down the steered side first, then back up the other to +z
    let total = cut.theta_rad.len();
    let steered = total.div_ceil(2);
    let other = (steered..total.saturating_sub(1)).map(|i| (-cut.theta_rad[i].to_degrees(), i));
    other.chain((0..steered).map(|i| (cut.theta_rad[i].to_degrees(), i)))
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
    /// RMS difference (dB) between the FDTD elevation cut and the Balanis reference, up to 75° from
    /// +Z. Levels more than 20 dB below the peak count as equal.
    pub elevation_rms_error_db: f64,
    /// Raw NTFF results for polar/3D rendering.
    pub elev_cut: FarFieldResult,
    pub azim_cut: FarFieldResult,
    pub sphere: FarFieldResult,
    pub sphere_n_theta: usize,
    pub sphere_n_phi: usize,
}

/// The +Z hemisphere, with room for rounding at its edge.
const FRONT_DEG: f64 = 90.0 + 1e-6;

/// The angle and level of the strongest sample.
fn peak(angles_deg: &[f64], dbi: &[f64]) -> (f64, f64) {
    angles_deg
        .iter()
        .copied()
        .zip(dbi.iter().copied())
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap_or((0.0, PATTERN_FLOOR_DB))
}

impl PhasedArrayResults {
    /// Computes [`PhasedArrayResults`] from the three NTFF reductions (`elev_cut`, `azim_cut`,
    /// `sphere`) evaluated at `config`'s steering plane.
    pub fn from_ntff(
        config: &PhasedArrayConfig,
        elev_cut: FarFieldResult,
        azim_cut: FarFieldResult,
        sphere: FarFieldResult,
        sphere_n_theta: usize,
        sphere_n_phi: usize,
    ) -> Self {
        let (elevation_deg, elevation_dbi): (Vec<f64>, Vec<f64>) = signed_elevation(&elev_cut)
            .filter(|(deg, _)| deg.abs() <= FRONT_DEG)
            .map(|(deg, i)| (deg, elev_cut.directivity_dbi[i].max(PATTERN_FLOOR_DB)))
            .unzip();
        let (theta_peak_deg, elev_peak_dbi) = peak(&elevation_deg, &elevation_dbi);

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
        let (phi_peak_deg, _) = peak(&az_ph_deg, &az_dbi);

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

        let mut results = Self {
            elevation_deg,
            elevation_dbi,
            elevation_ref_dbi: Vec::new(),
            azimuth_deg: az_ph_deg,
            azimuth_dbi: az_dbi,
            azimuth_ref_dbi: Vec::new(),
            theta_peak_deg,
            phi_peak_deg,
            phi_peak_error_deg: 0.0,
            d_max_dbi,
            front_to_back_db,
            elevation_corr: 0.0,
            elevation_rms_error_db: 0.0,
            elev_cut,
            azim_cut,
            sphere,
            sphere_n_theta,
            sphere_n_phi,
        };
        results.compare_with(config);
        results
    }

    /// Compares the measured pattern with the analytical one of `config`, replacing the previous
    /// comparison: `*_ref_dbi`, `elevation_corr` and the two errors. [`Self::from_ntff`] does this
    /// already. Call it again when the array has been steered since.
    pub fn compare_with(&mut self, config: &PhasedArrayConfig) {
        let (theta, phi): (Vec<f64>, Vec<f64>) = signed_elevation(&self.elev_cut)
            .filter(|(deg, _)| deg.abs() <= FRONT_DEG)
            .map(|(_, i)| (self.elev_cut.theta_rad[i], self.elev_cut.phi_rad[i]))
            .unzip();
        let (_, elev_peak_dbi) = peak(&self.elevation_deg, &self.elevation_dbi);
        self.elevation_ref_dbi = analytical_cut_dbi(config, &theta, &phi, elev_peak_dbi);
        let amplitudes = |dbi: &[f64]| -> Vec<f64> {
            dbi.iter()
                .map(|&d| 10.0_f64.powf((d - elev_peak_dbi) / 20.0))
                .collect()
        };
        self.elevation_corr = pearson_correlation(
            &amplitudes(&self.elevation_dbi),
            &amplitudes(&self.elevation_ref_dbi),
        );
        let lowest_dbi = elev_peak_dbi - RMS_ERROR_DEPTH_DB;
        let squares: Vec<f64> = self
            .elevation_deg
            .iter()
            .zip(self.elevation_dbi.iter().zip(&self.elevation_ref_dbi))
            .filter(|(deg, _)| deg.abs() <= RMS_ERROR_RANGE_DEG)
            .map(|(_, (measured, reference))| (measured.max(lowest_dbi) - reference.max(lowest_dbi)).powi(2))
            .collect();
        self.elevation_rms_error_db =
            (squares.iter().sum::<f64>() / squares.len().max(1) as f64).sqrt();

        let (_, az_peak_dbi) = peak(&self.azimuth_deg, &self.azimuth_dbi);
        self.azimuth_ref_dbi = analytical_cut_dbi(
            config,
            &self.azim_cut.theta_rad,
            &self.azim_cut.phi_rad,
            az_peak_dbi,
        );
        self.phi_peak_error_deg = wrap_angle_diff_deg(self.phi_peak_deg, config.steer_phi_deg);
    }

    /// The whole elevation cut, including behind the ground plane, as `[degrees, dBi]` points.
    pub fn full_elevation_cut(&self) -> Vec<[f64; 2]> {
        signed_elevation(&self.elev_cut)
            .map(|(deg, i)| [deg, self.elev_cut.directivity_dbi[i].max(PATTERN_FLOOR_DB)])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use rf_math::ArrayTaper;

    use super::*;

    /// A far field that is exactly the analytical pattern of `config`.
    fn analytical_far_field(
        config: &PhasedArrayConfig,
        theta_rad: Vec<f64>,
        phi_rad: Vec<f64>,
    ) -> FarFieldResult {
        FarFieldResult {
            freqs_hz: vec![config.freq_hz],
            directivity_dbi: analytical_cut_dbi(config, &theta_rad, &phi_rad, 15.0),
            theta_rad,
            phi_rad,
            e_theta: Vec::new(),
            e_phi: Vec::new(),
            u_intensity: Vec::new(),
            directivity: Vec::new(),
            radiated_power: Vec::new(),
        }
    }

    /// The angles of `Simulation::eval_ntff_full_phi_cut` and `eval_ntff_theta_cut`.
    fn results(config: &PhasedArrayConfig) -> PhasedArrayResults {
        let steer = config.steer_phi_deg.to_radians();
        let half: Vec<f64> = (0..=180).map(|d| f64::from(d).to_radians()).collect();
        let theta: Vec<f64> = half.iter().chain(half.iter().rev().skip(1)).copied().collect();
        let phi = (0..361).map(|i| if i <= 180 { steer } else { steer + PI }).collect();
        let cone = config.azimuth_cut_theta_deg().to_radians();
        let turn: Vec<f64> = (0..=360).map(|d| f64::from(d).to_radians()).collect();
        let sphere = analytical_far_field(config, vec![0.0; 12], vec![0.0; 12]);
        PhasedArrayResults::from_ntff(
            config,
            analytical_far_field(config, theta, phi),
            analytical_far_field(config, vec![cone; 361], turn),
            sphere,
            3,
            4,
        )
    }

    #[test]
    fn elevation_runs_from_one_horizon_to_the_other_without_repeats() {
        let r = results(&PhasedArrayConfig::steered_30_45_4x4());
        assert_eq!(r.elevation_deg.len(), 181);
        for (i, deg) in r.elevation_deg.iter().enumerate() {
            assert!((deg - (i as f64 - 90.0)).abs() < 1e-9, "sample {i} is at {deg}");
        }
        let full = r.full_elevation_cut();
        assert_eq!(full.len(), 360);
        assert!(full.windows(2).all(|w| w[1][0] - w[0][0] > 0.9));
    }

    #[test]
    fn the_analytical_pattern_matches_itself_until_the_array_is_steered_away() {
        let mut config = PhasedArrayConfig::steered_30_45_4x4();
        let mut r = results(&config);
        assert!(r.elevation_corr > 1.0 - 1e-9 && r.elevation_rms_error_db < 1e-9);
        assert!((r.theta_peak_deg - 30.0).abs() < 3.0, "peak at {}", r.theta_peak_deg);

        config.steer_theta_deg = 0.0;
        config.steer_phi_deg = -45.0;
        r.compare_with(&config);
        assert!(r.elevation_corr < 0.5 && r.elevation_rms_error_db > 3.0);
        // The patches pull the beam itself a few degrees off its azimuth
        assert!((r.phi_peak_error_deg - 90.0).abs() < 5.0, "error {}", r.phi_peak_error_deg);
    }

    #[test]
    fn a_filled_null_is_no_error_but_another_pattern_is() {
        let config = PhasedArrayConfig::broadside_4x4();
        let mut r = results(&config);
        let (_, peak_dbi) = peak(&r.elevation_deg, &r.elevation_dbi);
        let nulls = r.elevation_dbi.iter().filter(|&&dbi| dbi < peak_dbi - 25.0).count();
        assert!(nulls > 0, "the pattern has no null");
        r.elevation_dbi.iter_mut().for_each(|dbi| *dbi = dbi.max(peak_dbi - 25.0));
        r.compare_with(&config);
        assert!(r.elevation_rms_error_db < 1e-9, "{} dB", r.elevation_rms_error_db);

        let another_taper = PhasedArrayConfig { taper: ArrayTaper::Binomial, ..config.clone() };
        let steered_away = PhasedArrayConfig { steer_theta_deg: 5.0, ..config };
        for wrong in [another_taper, steered_away] {
            r.compare_with(&wrong);
            assert!(r.elevation_rms_error_db > MAX_RMS_ERROR_DB, "{} dB", r.elevation_rms_error_db);
        }
    }
}
