//! [`AntennaResults`]: the match of an antenna at its port, and its far field.

use ec_fdtd_3d::{FarFieldResult, MeshSummary};
use rf_math::{Complex64, compute_port_spectrum};

use crate::PatchConfig;

/// Directions in each half of a cut, from straight up to straight down.
pub const CUT_HALF_SAMPLES: usize = 181;
/// Directions over the sphere.
pub const SPHERE_N_THETA: usize = 49;
pub const SPHERE_N_PHI: usize = 97;

/// S11 isn't shown below this (dB).
const S11_FLOOR_DB: f64 = -45.0;
/// An antenna is matched where its S11 is below this (dB).
const MATCHED_DB: f64 = -10.0;
/// Largest distance between the frequencies, well inside the patch's ~0.3 GHz resonance.
const S11_BIN_HZ: f64 = 25.0e6;
/// Fewer samples than this say nothing yet.
const MIN_SAMPLES: usize = 32;

/// Where the antenna takes in the most power.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resonance {
    pub freq_hz: f64,
    pub s11_db: f64,
    /// The band around it in which S11 is below -10 dB. `None` if it isn't that low, or still is at the end of the
    /// frequencies.
    pub bandwidth_hz: Option<f64>,
}

/// What a run has measured so far.
#[derive(Clone, Debug)]
pub struct AntennaResults {
    pub mesh: MeshSummary,
    /// Whether the run has covered [`PatchConfig::run_duration_s`]. Before that, the curves still change.
    pub complete: bool,
    /// The voltage and the current into the antenna at its port, a sample for each step of [`MeshSummary::dt_s`].
    pub port_voltage_v: Vec<f64>,
    pub port_current_a: Vec<f64>,
    /// The frequencies of [`Self::s11`] and [`Self::z_in_ohms`], in [`PatchConfig::band_hz`]. Empty at the start of a run.
    pub freqs_hz: Vec<f64>,
    /// At the port, which for a patch is halfway along its feed.
    pub s11: Vec<Complex64>,
    /// At the port too. The rest of the feed turns it, unless the antenna is matched.
    pub z_in_ohms: Vec<Complex64>,
    /// At the recorded frequency nearest to the resonance. `None` until it has been evaluated at the end of a run.
    pub far_field: Option<AntennaFarField>,
}

impl AntennaResults {
    /// The results from the samples of the port.
    pub(crate) fn new(
        config: &PatchConfig,
        mesh: MeshSummary,
        complete: bool,
        (port_voltage_v, port_current_a): (Vec<f64>, Vec<f64>),
        far_field: Option<AntennaFarField>,
    ) -> Self {
        let (freqs_hz, s11, z_in_ohms) = match_at_port(config, mesh.dt_s, &port_voltage_v, &port_current_a);
        Self { mesh, complete, port_voltage_v, port_current_a, freqs_hz, s11, z_in_ohms, far_field }
    }

    /// |S11| at [`Self::freqs_hz`], not below -45 dB.
    pub fn s11_db(&self) -> Vec<f64> {
        self.s11.iter().map(|s| (20.0 * s.norm().max(1e-12).log10()).max(S11_FLOOR_DB)).collect()
    }

    /// The lowest point of S11. `None` at the start of a run.
    pub fn resonance(&self) -> Option<Resonance> {
        let s11_db = self.s11_db();
        let (at, &lowest_db) = s11_db.iter().enumerate().min_by(|(_, a), (_, b)| a.total_cmp(b))?;
        Some(Resonance {
            freq_hz: self.freqs_hz[at],
            s11_db: lowest_db,
            bandwidth_hz: matched_band_hz(&self.freqs_hz, &s11_db, at),
        })
    }
}

/// The frequencies in the band of `config`, with S11 and the impedance there.
fn match_at_port(config: &PatchConfig, dt: f64, v_t: &[f64], i_t: &[f64]) -> (Vec<f64>, Vec<Complex64>, Vec<Complex64>) {
    let (mut freqs, mut s11, mut z_in) = (Vec::new(), Vec::new(), Vec::new());
    if v_t.len() < MIN_SAMPLES {
        return (freqs, s11, z_in);
    }
    // Zero-pad by frequency resolution: bins are `1 / (nfft * sample_dt)` apart, so a fixed
    // length gets coarser as the mesh gets finer and can step over the resonance. A live
    // page re-reads this as samples arrive, so thin the record to 8 samples per period at
    // `f_max` first, far above anything in the pulse, to keep the FFT short.
    let stride = ((1.0 / (8.0 * config.f_max_hz * dt)) as usize).max(1);
    let thin = |x: &[f64]| x.iter().copied().step_by(stride).collect::<Vec<f64>>();
    let min_nfft = (1.0 / (stride as f64 * dt * S11_BIN_HZ)).ceil() as usize;
    let (all_freqs, v_f, i_f) = compute_port_spectrum(&thin(v_t), &thin(i_t), dt, stride, min_nfft);

    let (lowest, highest) = config.band_hz();
    for ((f, v), i) in all_freqs.into_iter().zip(v_f).zip(i_f) {
        if f < lowest || f > highest {
            continue;
        }
        let incident = v + i.scale(config.z_ref_ohms);
        let reflected = v - i.scale(config.z_ref_ohms);
        freqs.push(f);
        // Without a signal, nothing is known to go in
        s11.push(if incident.norm() > 1e-30 { reflected / incident } else { Complex64::ONE });
        z_in.push(if i.norm() > 1e-30 { v / i } else { Complex64::new(f64::INFINITY, 0.0) });
    }
    (freqs, s11, z_in)
}

/// How wide the band around `at` is in which `s11_db` is below -10 dB.
fn matched_band_hz(freqs_hz: &[f64], s11_db: &[f64], at: usize) -> Option<f64> {
    if s11_db[at] >= MATCHED_DB {
        return None;
    }
    // Where it crosses -10 dB between two neighbours, the first of which is outside of the band
    let crossing = |outside: usize, inside: usize| {
        let part = (MATCHED_DB - s11_db[outside]) / (s11_db[inside] - s11_db[outside]);
        freqs_hz[outside] + part * (freqs_hz[inside] - freqs_hz[outside])
    };
    let lower = (1..=at).rev().find(|&i| s11_db[i - 1] > MATCHED_DB).map(|i| crossing(i - 1, i))?;
    let upper = (at + 1..s11_db.len()).find(|&i| s11_db[i] > MATCHED_DB).map(|i| crossing(i, i - 1))?;
    Some(upper - lower)
}

/// The far field at one frequency.
#[derive(Clone, Debug)]
pub struct AntennaFarField {
    /// Once round over `z`, along the feed (`phi = 0°`, then `180°`), as
    /// [`Simulation::eval_ntff_full_phi_cut`](ec_fdtd_3d::Simulation::eval_ntff_full_phi_cut) orders it.
    pub e_plane: FarFieldResult,
    /// The same across the feed (`phi = 90°`, then `270°`).
    pub h_plane: FarFieldResult,
    /// [`SPHERE_N_THETA`] rows of [`SPHERE_N_PHI`] directions.
    pub sphere: FarFieldResult,
}

impl AntennaFarField {
    /// From the evaluations that a run queues, in their order. `None` if there aren't three.
    pub(crate) fn new(evaluated: Vec<FarFieldResult>) -> Option<Self> {
        let [e_plane, h_plane, sphere] = <[FarFieldResult; 3]>::try_from(evaluated).ok()?;
        Some(Self { e_plane, h_plane, sphere })
    }

    pub fn freq_hz(&self) -> f64 {
        self.sphere.freqs_hz[0]
    }

    /// What the antenna radiates in all directions, as [`FarFieldResult::radiated_power`] gives it.
    pub fn radiated_power(&self) -> f64 {
        self.sphere.radiated_power[0]
    }

    /// The highest directivity above the board in either plane. That is the peak of an antenna that radiates upwards,
    /// like a patch.
    pub fn peak_dbi(&self) -> f64 {
        let above = CUT_HALF_SAMPLES / 2 + 1;
        let planes = [&self.e_plane, &self.h_plane];
        let levels = planes.iter().flat_map(|plane| plane.directivity_dbi.iter().take(above));
        levels.copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// How much more goes straight up than straight down (dB).
    pub fn front_to_back_db(&self) -> f64 {
        self.e_plane.directivity_dbi[0] - self.e_plane.directivity_dbi[CUT_HALF_SAMPLES - 1]
    }

    /// The width of the beam between its half-power points in the E and the H plane (degrees), if it points straight up.
    pub fn beamwidths_deg(&self) -> [Option<f64>; 2] {
        [&self.e_plane, &self.h_plane].map(|plane| {
            let n = CUT_HALF_SAMPLES;
            beamwidth_deg(&plane.theta_rad[..n], &plane.directivity_dbi[..n])
        })
    }
}

/// Twice the angle at which `dbi` has fallen by 3 dB from its first value.
fn beamwidth_deg(theta_rad: &[f64], dbi: &[f64]) -> Option<f64> {
    let target = dbi.first()? - 3.0;
    let i = (1..dbi.len()).find(|&i| dbi[i - 1] >= target && dbi[i] < target)?;
    let part = (target - dbi[i - 1]) / (dbi[i] - dbi[i - 1]);
    Some(2.0 * (theta_rad[i - 1] + part * (theta_rad[i] - theta_rad[i - 1])).to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_band_ends_between_the_points_around_minus_10_db() {
        let freqs = [1.0, 2.0, 3.0, 4.0, 5.0];
        let band = matched_band_hz(&freqs, &[0.0, -5.0, -15.0, -20.0, 0.0], 3).unwrap();
        // From 2.5 to 4.5
        assert!((band - 2.0).abs() < 1e-12, "{band}");
        assert_eq!(matched_band_hz(&freqs, &[0.0, -5.0, -9.0, -5.0, 0.0], 2), None, "it is never matched");
        assert_eq!(matched_band_hz(&freqs, &[0.0, -5.0, -15.0, -20.0, -12.0], 3), None, "it goes on past the end");
        assert_eq!(matched_band_hz(&freqs, &[-20.0, -5.0, 0.0, 0.0, 0.0], 0), None, "it began before the start");
    }

    #[test]
    fn the_beam_ends_3_db_below_its_middle() {
        let theta: Vec<f64> = [0.0_f64, 10.0, 20.0].map(f64::to_radians).to_vec();
        let width = beamwidth_deg(&theta, &[7.0, 6.0, 2.0]).unwrap();
        assert!((width - 30.0).abs() < 1e-9, "{width}");
        assert_eq!(beamwidth_deg(&theta, &[7.0, 6.0, 5.0]), None);
    }

    /// The port sees 100 Ω at all frequencies, so a third of the wave comes back from it.
    #[test]
    fn a_resistor_at_the_port_reflects_what_it_should() {
        let config = PatchConfig::rogers_10ghz();
        let dt = 0.2e-12;
        let i_t = rf_math::recommended_gaussian_pulse(dt, config.f_max_hz, 4000, 1.0, 15.0, 5.0);
        // The voltage is half a step ahead of the current, which the spectrum corrects
        let i_t: Vec<f64> = i_t.into_iter().map(f64::from).collect();
        let v_t: Vec<f64> = i_t.iter().map(|i| 100.0 * i).collect();
        let (freqs, s11, z_in) = match_at_port(&config, dt, &v_t, &i_t);
        let (lowest, highest) = config.band_hz();
        assert!(freqs.len() > 100 && freqs.iter().all(|f| (lowest..=highest).contains(f)));
        for (s11, z_in) in s11.iter().zip(&z_in) {
            assert!((s11.norm() - 1.0 / 3.0).abs() < 1e-3 && (z_in.norm() - 100.0).abs() < 0.1, "{s11} {z_in}");
        }
        assert!(match_at_port(&config, dt, &v_t[..10], &i_t[..10]).0.is_empty());
    }
}
