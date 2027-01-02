//! [`AntennaResults`]: the match of an antenna at its port, and its far field.

use std::f64::consts::PI;

use ec_fdtd_3d::{FarFieldResult, MeshSummary};
use rf_math::{Complex64, compute_port_spectrum};

use crate::AntennaRunSettings;

/// Directions in each half of a cut, from straight up to straight down.
pub const CUT_HALF_SAMPLES: usize = 181;
/// Directions over the sphere.
pub const SPHERE_N_THETA: usize = 49;
pub const SPHERE_N_PHI: usize = 97;

/// S11 isn't shown below this (dB).
const S11_FLOOR_DB: f64 = -45.0;
/// How much S11 has to rise again after a dip (dB). Less can be a ripple of the run.
const MIN_DIP_DB: f64 = 0.3;
/// An antenna is matched where its S11 is below this (dB).
const MATCHED_DB: f64 = -10.0;
/// Largest distance between the frequencies, as a part of the resonance. Even a narrow band is some 2 % wide.
const S11_BIN: f64 = 1.0 / 420.0;
/// The part of a run that [`AntennaResults::s11_drift`] leaves out.
const DRIFT_PART: f64 = 0.15;
/// Fewer samples than this say nothing yet.
const MIN_SAMPLES: usize = 32;

/// Where the antenna takes in the most power.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resonance {
    pub freq_hz: f64,
    pub s11_db: f64,
    /// The ends of the band around it in which S11 is below -10 dB. `None` if it isn't that low, or still is at the end
    /// of the frequencies.
    pub band_hz: Option<(f64, f64)>,
}

impl Resonance {
    pub fn bandwidth_hz(&self) -> Option<f64> {
        self.band_hz.map(|(lowest, highest)| highest - lowest)
    }
}

/// What a run has measured so far.
#[derive(Clone, Debug)]
pub struct AntennaResults {
    pub mesh: MeshSummary,
    /// Whether the run has covered [`AntennaRunSettings::run_duration_s`]. Before that, the curves still change.
    pub complete: bool,
    /// The voltage and the current into the antenna at its port, a sample for each step of [`MeshSummary::dt_s`].
    pub port_voltage_v: Vec<f64>,
    pub port_current_a: Vec<f64>,
    /// The frequencies of [`Self::s11`] and [`Self::z_in_ohms`], in [`AntennaRunSettings::band_hz`]. Empty at the start of a run.
    pub freqs_hz: Vec<f64>,
    /// At the port. For a patch that is halfway along its feed, for an inverted-F where the feed meets the ground,
    /// and for a slot halfway along the trace that leads to it, or in its middle if it has none.
    pub s11: Vec<Complex64>,
    /// At the port too. The rest of the trace turns it, unless the antenna is matched.
    pub z_in_ohms: Vec<Complex64>,
    /// What S11 is relative to: the resistance of the source.
    pub z_ref_ohms: f64,
    /// How much S11 still changed in the last 15 % of the run: the largest difference at any frequency, where 1 is all of
    /// the wave. `None` until the run is complete.
    pub s11_drift: Option<f64>,
    /// At the recorded frequency nearest to the resonance. `None` until it has been evaluated at the end of a run.
    pub far_field: Option<AntennaFarField>,
    /// See [`AntennaRunSettings::resonance_range_hz`].
    pub resonance_range_hz: (f64, f64),
}

impl AntennaResults {
    /// The largest [`Self::s11_drift`] of a run that was long enough.
    pub const MAX_DRIFT: f64 = 0.02;

    /// The results from the samples of the port.
    pub(crate) fn new(
        settings: &AntennaRunSettings,
        z_ref_ohms: f64,
        mesh: MeshSummary,
        complete: bool,
        (port_voltage_v, port_current_a): (Vec<f64>, Vec<f64>),
        far_field: Option<AntennaFarField>,
    ) -> Self {
        let (freqs_hz, s11, z_in_ohms) = match_at_port(settings, z_ref_ohms, mesh.dt_s, &port_voltage_v, &port_current_a);
        let s11_drift = complete.then(|| {
            let kept = ((1.0 - DRIFT_PART) * port_voltage_v.len() as f64) as usize;
            // As long as the whole, so that the frequencies are the same
            let without_end = |samples: &[f64]| {
                samples.iter().enumerate().map(|(i, v)| if i < kept { *v } else { 0.0 }).collect::<Vec<_>>()
            };
            let (voltage, current) = (without_end(&port_voltage_v), without_end(&port_current_a));
            let (_, before, _) = match_at_port(settings, z_ref_ohms, mesh.dt_s, &voltage, &current);
            s11.iter().zip(&before).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max)
        });
        Self {
            mesh,
            complete,
            port_voltage_v,
            port_current_a,
            freqs_hz,
            s11,
            z_in_ohms,
            z_ref_ohms,
            s11_drift,
            far_field,
            resonance_range_hz: settings.resonance_range_hz,
        }
    }

    /// Whether the antenna had died down at the end of the run. If not, it resonates more sharply than the results say, and
    /// [`AntennaRunSettings::run_duration_s`] should be longer. `None` until the run is complete.
    pub fn was_long_enough(&self) -> Option<bool> {
        self.s11_drift.map(|drift| drift <= Self::MAX_DRIFT)
    }

    /// S11 in dB and the impedance at `freq_hz`. `None` if that isn't in [`AntennaRunSettings::band_hz`].
    pub fn match_at(&self, freq_hz: f64) -> Option<(f64, Complex64)> {
        let s11_db = self.worst_s11_db(freq_hz, freq_hz)?;
        let part = |of: fn(&Complex64) -> f64| {
            interpolated(&self.freqs_hz, &self.z_in_ohms.iter().map(of).collect::<Vec<_>>(), freq_hz)
        };
        Some((s11_db, Complex64::new(part(|z| z.re), part(|z| z.im))))
    }

    /// |S11| at [`Self::freqs_hz`], not below -45 dB.
    pub fn s11_db(&self) -> Vec<f64> {
        self.s11.iter().map(|s| (20.0 * s.norm().max(1e-12).log10()).max(S11_FLOOR_DB)).collect()
    }

    /// The lowest point of S11 in [`Self::resonance_range_hz`]. `None` at the start of a run.
    pub fn resonance(&self) -> Option<Resonance> {
        let s11_db = self.s11_db();
        let (from, to) = self.resonance_range_hz;
        let first = self.freqs_hz.partition_point(|f| *f < from);
        let at = first + dip(&s11_db[first..self.freqs_hz.partition_point(|f| *f <= to)])?;
        Some(Resonance {
            freq_hz: self.freqs_hz[at],
            s11_db: s11_db[at],
            band_hz: matched_band_hz(&self.freqs_hz, &s11_db, at),
        })
    }

    /// The highest S11 between two frequencies (dB), which says if an antenna covers a band. `None` if they aren't both
    /// in [`AntennaRunSettings::band_hz`].
    pub fn worst_s11_db(&self, lowest_hz: f64, highest_hz: f64) -> Option<f64> {
        worst_between(&self.freqs_hz, &self.s11_db(), lowest_hz, highest_hz)
    }
}

/// Where the power goes at [`AntennaFarField::freq_hz`], in the units of [`FarFieldResult::radiated_power`] (W s²). It is
/// measured at the source, where the grid gets all of its power. A port on the feed is a few percent off, as its voltage and
/// current are only those of a line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntennaPower {
    /// What the source would give to a matched load.
    pub available: f64,
    /// The part of it that goes into the antenna and its feed, and doesn't come back.
    pub accepted: f64,
    /// The part of that which gets away from the board. The rest becomes heat.
    pub radiated: f64,
}

impl AntennaPower {
    /// From the voltage and the current of a source of `z_ohms`, sampled every `dt` seconds.
    pub(crate) fn new(freq_hz: f64, z_ohms: f64, dt: f64, (v_t, i_t): (&[f64], &[f64]), radiated: f64) -> Self {
        let at = |samples: &[f64], first_s: f64| {
            let turn = -2.0 * PI * freq_hz;
            let sum = |(i, v): (usize, &f64)| Complex64::cis(turn * (first_s + i as f64 * dt)).scale(*v * dt);
            samples.iter().enumerate().map(sum).sum::<Complex64>()
        };
        // The current is sampled half a step after the voltage
        let (voltage, current) = (at(v_t, 0.0), at(i_t, 0.5 * dt));
        let available = (voltage + current.scale(z_ohms)).norm_sqr() / (8.0 * z_ohms);
        Self { available, accepted: 0.5 * (voltage * current.conj()).re, radiated }
    }
}

/// The highest of `s11_db` between two frequencies. `None` if they aren't both within `freqs_hz`.
fn worst_between(freqs_hz: &[f64], s11_db: &[f64], lowest_hz: f64, highest_hz: f64) -> Option<f64> {
    if lowest_hz > highest_hz || lowest_hz < *freqs_hz.first()? || highest_hz > *freqs_hz.last()? {
        return None;
    }
    let inside = freqs_hz.iter().zip(s11_db).filter(|(f, _)| (lowest_hz..=highest_hz).contains(*f));
    let ends = [lowest_hz, highest_hz].map(|f| interpolated(freqs_hz, s11_db, f));
    Some(inside.map(|(_, db)| *db).chain(ends).fold(f64::NEG_INFINITY, f64::max))
}

/// `values` at `freq_hz`, which has to be one of `freqs_hz` or between two of them.
fn interpolated(freqs_hz: &[f64], values: &[f64], freq_hz: f64) -> f64 {
    let next = freqs_hz.partition_point(|f| *f < freq_hz).clamp(1, freqs_hz.len() - 1);
    let part = (freq_hz - freqs_hz[next - 1]) / (freqs_hz[next] - freqs_hz[next - 1]);
    values[next - 1] + part * (values[next] - values[next - 1])
}

/// The frequencies in the band of `settings`, with S11 and the impedance there.
fn match_at_port(
    settings: &AntennaRunSettings,
    z_ref: f64,
    dt: f64,
    v_t: &[f64],
    i_t: &[f64],
) -> (Vec<f64>, Vec<Complex64>, Vec<Complex64>) {
    let (mut freqs, mut s11, mut z_in) = (Vec::new(), Vec::new(), Vec::new());
    if v_t.len() < MIN_SAMPLES {
        return (freqs, s11, z_in);
    }
    // Zero-pad by frequency resolution: bins are `1 / (nfft * sample_dt)` apart, so a fixed
    // length gets coarser as the mesh gets finer and can step over the resonance. A live
    // page re-reads this as samples arrive, so thin the record to 8 samples per period at
    // `f_max` first, far above anything in the pulse, to keep the FFT short.
    let stride = ((1.0 / (8.0 * settings.f_max_hz * dt)) as usize).max(1);
    let thin = |x: &[f64]| x.iter().copied().step_by(stride).collect::<Vec<f64>>();
    let min_nfft = (1.0 / (stride as f64 * dt * S11_BIN * settings.expected_resonance_hz)).ceil() as usize;
    let (all_freqs, v_f, i_f) = compute_port_spectrum(&thin(v_t), &thin(i_t), dt, stride, min_nfft);

    let (lowest, highest) = settings.band_hz;
    for ((f, v), i) in all_freqs.into_iter().zip(v_f).zip(i_f) {
        if f < lowest || f > highest {
            continue;
        }
        let incident = v + i.scale(z_ref);
        let reflected = v - i.scale(z_ref);
        freqs.push(f);
        // Without a signal, nothing is known to go in
        s11.push(if incident.norm() > 1e-30 { reflected / incident } else { Complex64::ONE });
        z_in.push(if i.norm() > 1e-30 { v / i } else { Complex64::new(f64::INFINITY, 0.0) });
    }
    (freqs, s11, z_in)
}

/// Where `s11_db` is lowest. At an end it may only fall towards the resonance of something else, so a real dip goes first.
fn dip(s11_db: &[f64]) -> Option<usize> {
    let lowest = |indices: &mut dyn Iterator<Item = usize>| indices.min_by(|&a, &b| s11_db[a].total_cmp(&s11_db[b]));
    let (last, at) = (s11_db.len().checked_sub(1)?, lowest(&mut (0..s11_db.len()))?);
    if at != 0 && at != last {
        return Some(at);
    }
    let is_dip = |&i: &usize| {
        let to_end = if at == 0 { &s11_db[..i] } else { &s11_db[i..] };
        let highest = to_end.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        s11_db[i] <= s11_db[i - 1] && s11_db[i] <= s11_db[i + 1] && highest > s11_db[i] + MIN_DIP_DB
    };
    lowest(&mut (1..last).filter(is_dip)).or(Some(at))
}

/// The ends of the band around `at` in which `s11_db` is below -10 dB.
fn matched_band_hz(freqs_hz: &[f64], s11_db: &[f64], at: usize) -> Option<(f64, f64)> {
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
    Some((lower, upper))
}

/// The far field at one frequency.
#[derive(Clone, Debug)]
pub struct AntennaFarField {
    /// Once round from straight up, over `x` (`phi = 0°`, then `180°`), as
    /// [`Simulation::eval_ntff_full_phi_cut`](ec_fdtd_3d::Simulation::eval_ntff_full_phi_cut) orders it. This is the
    /// E plane of a patch and the H plane of a slot, and holds the arm of an inverted-F.
    pub xz_plane: FarFieldResult,
    /// The same over `y` (`phi = 90°`, then `270°`). This is the H plane of a patch and the E plane of a slot, and goes
    /// along the board of an inverted-F.
    pub yz_plane: FarFieldResult,
    /// [`SPHERE_N_THETA`] rows of [`SPHERE_N_PHI`] directions.
    pub sphere: FarFieldResult,
    pub power: AntennaPower,
}

impl AntennaFarField {
    /// From the evaluations that a run queues, in their order. `None` if there aren't three. `power` is given a frequency and
    /// what is radiated.
    pub(crate) fn new(evaluated: Vec<FarFieldResult>, power: impl FnOnce(f64, f64) -> AntennaPower) -> Option<Self> {
        let [xz_plane, yz_plane, sphere] = <[FarFieldResult; 3]>::try_from(evaluated).ok()?;
        let power = power(sphere.freqs_hz[0], sphere.radiated_power[0]);
        Some(Self { xz_plane, yz_plane, sphere, power })
    }

    pub fn freq_hz(&self) -> f64 {
        self.sphere.freqs_hz[0]
    }

    /// What the antenna radiates in all directions, as [`FarFieldResult::radiated_power`] gives it.
    pub fn radiated_power(&self) -> f64 {
        self.power.radiated
    }

    /// The part of the power it takes in that the antenna radiates: 1 without losses.
    pub fn efficiency(&self) -> f64 {
        self.power.radiated / self.power.accepted
    }

    /// How much stronger the best direction is than an antenna that radiates all it takes in, and the same everywhere.
    pub fn gain_dbi(&self) -> f64 {
        self.peak_dbi() + 10.0 * self.efficiency().log10()
    }

    /// The gain with what comes back to the source counted as lost too. [`FarFieldResult::realized_gain_dbi`] has it for
    /// every direction, if it is given [`AntennaPower::available`].
    pub fn realized_gain_dbi(&self) -> f64 {
        self.peak_dbi() + 10.0 * (self.power.radiated / self.power.available).log10()
    }

    /// The highest directivity in any direction. Losses don't count, so the gain is less.
    pub fn peak_dbi(&self) -> f64 {
        let levels = [&self.xz_plane, &self.yz_plane, &self.sphere].into_iter().flat_map(|cut| &cut.directivity_dbi);
        levels.copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// How much more goes straight up than straight down (dB).
    pub fn front_to_back_db(&self) -> f64 {
        self.xz_plane.directivity_dbi[0] - self.xz_plane.directivity_dbi[CUT_HALF_SAMPLES - 1]
    }

    /// The width of the beam between its half-power points in the two planes (degrees), if it points straight up.
    pub fn beamwidths_deg(&self) -> [Option<f64>; 2] {
        [&self.xz_plane, &self.yz_plane].map(|plane| {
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
    use crate::{AntennaDesign as _, PatchConfig};

    #[test]
    fn a_band_is_as_good_as_its_worst_frequency() {
        let (freqs, s11_db) = ([1.0, 2.0, 3.0], [-20.0, -40.0, -20.0]);
        let worst = |lowest, highest| worst_between(&freqs, &s11_db, lowest, highest);
        assert_eq!(worst(1.0, 3.0), Some(-20.0));
        assert_eq!(worst(1.5, 2.25), Some(-30.0), "at the lower end, between two points");
        assert_eq!(worst(2.0, 2.0), Some(-40.0));
        assert_eq!([worst(0.5, 2.0), worst(2.0, 3.5), worst(3.0, 1.0)], [None; 3]);
        assert_eq!(worst_between(&[], &[], 1.0, 2.0), None, "nothing is measured yet");
    }

    #[test]
    fn a_real_dip_goes_before_the_end_of_the_range() {
        assert_eq!(dip(&[-1.0, -3.0, -9.0, -2.0, -1.0]), Some(2));
        assert_eq!(dip(&[-1.0, -3.0, -1.0, -5.0, -9.0]), Some(1), "it only falls towards something else");
        assert_eq!(dip(&[-9.0, -5.0, -1.0, -3.0, -1.0]), Some(3));
        assert_eq!(dip(&[-1.0, -2.1, -2.0, -5.0, -9.0]), Some(4), "a ripple is no dip");
        assert_eq!((dip(&[]), dip(&[-1.0])), (None, Some(0)));
    }

    #[test]
    fn the_band_ends_between_the_points_around_minus_10_db() {
        let freqs = [1.0, 2.0, 3.0, 4.0, 5.0];
        let band = matched_band_hz(&freqs, &[0.0, -5.0, -15.0, -20.0, 0.0], 3).unwrap();
        assert!((band.0 - 2.5).abs() < 1e-12 && (band.1 - 4.5).abs() < 1e-12, "{band:?}");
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
        let settings = PatchConfig::rogers_10ghz().run_settings();
        let dt = 0.2e-12;
        let i_t = rf_math::recommended_gaussian_pulse(dt, settings.f_max_hz, 4000, 1.0, 15.0, 5.0);
        // The voltage is half a step ahead of the current, which the spectrum corrects
        let i_t: Vec<f64> = i_t.into_iter().map(f64::from).collect();
        let v_t: Vec<f64> = i_t.iter().map(|i| 100.0 * i).collect();
        let (freqs, s11, z_in) = match_at_port(&settings, 50.0, dt, &v_t, &i_t);
        let (lowest, highest) = settings.band_hz;
        assert!(freqs.len() > 100 && freqs.iter().all(|f| (lowest..=highest).contains(f)));
        for (s11, z_in) in s11.iter().zip(&z_in) {
            assert!((s11.norm() - 1.0 / 3.0).abs() < 1e-3 && (z_in.norm() - 100.0).abs() < 0.1, "{s11} {z_in}");
        }
        assert!(match_at_port(&settings, 50.0, dt, &v_t[..10], &i_t[..10]).0.is_empty());

        // So 8/9 of the power goes in
        let power = AntennaPower::new(10.0e9, 50.0, dt, (&v_t, &i_t), 0.0);
        assert!((power.accepted / power.available - 8.0 / 9.0).abs() < 1e-3, "{power:?}");
    }
}
