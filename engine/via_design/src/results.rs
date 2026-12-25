//! Pure-CPU result structures (port waveforms, TDR, two-plane via `Z0(f)`, and 2-port
//! S-parameters) shared by via solvers (`via_25d` and `via_3d`).

use ec_fdtd_3d::MeshSummary;
use rf_math::{Complex64, TdrProfile, TdrSection, tdr_distance_m};

use crate::{
    config::{TransitionMarker, ViaConfig},
    measurements::{ViaMeasurements, ViaSolver},
};

/// Time-domain port waveforms referenced to the pulse peak (`t = 0 ps`). Both ports have the same sign: what is positive
/// on the entry trace is positive on the exit trace, each against its own plane.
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

impl TdrResult {
    /// Builds a [`TdrResult`] from a solved [`TdrProfile`], the path sections and transition
    /// markers of `config`, and the fallback end time `fallback_end_ps` when fewer than 6
    /// transitions are present.
    pub fn from_profile(
        config: &ViaConfig,
        profile: TdrProfile,
        path: &[TdrSection],
        transitions: Vec<TransitionMarker>,
        fallback_end_ps: f64,
        microstrip_z0_ohms: Option<f64>,
    ) -> Self {
        let at = |k: usize| transitions[k].round_trip_s * 1e12;
        // Median over the middle `keep` of a section, clear of the steps at its ends
        let section_ohms = |k: usize, keep: f64| {
            let (a, b) = (
                transitions.get(k)?.round_trip_s,
                transitions.get(k + 1)?.round_trip_s,
            );
            let (centre, half) = (0.5 * (a + b), 0.5 * keep * (b - a));
            profile.median_ohms(centre - half, centre + half)
        };
        let entry_trace_ohms = section_ohms(0, 0.4);
        let via_core_ohms = section_ohms(2, 0.3);
        let exit_trace_ohms = section_ohms(4, 0.4);

        let t_end_ps = if transitions.len() >= 6 {
            at(5) + 120.0
        } else {
            fallback_end_ps
        };
        let by_time_ps: Vec<[f64; 2]> = profile
            .samples()
            .map(|(t, z)| [t * 1e12, z])
            .filter(|p| (-60.0..=t_end_ps).contains(&p[0]))
            .collect();
        let by_distance_mm: Vec<[f64; 2]> = by_time_ps
            .iter()
            .filter(|p| p[0] >= 0.0)
            .map(|&[tp, z]| [tdr_distance_m(path, tp * 1e-12) * 1e3, z])
            .collect();
        let (z_min_ohms, z_max_ohms) = (transitions.len() >= 6)
            .then(|| {
                let margin = config.tdr_margin_s(&transitions);
                let clear = margin..=transitions[5].round_trip_s - margin;
                let z = profile
                    .samples()
                    .filter(|(t, z)| clear.contains(t) && z.is_finite());
                z.fold(None, |range: Option<(f64, f64)>, (_, z)| {
                    Some(range.map_or((z, z), |(lo, hi)| (lo.min(z), hi.max(z))))
                })
            })
            .flatten()
            .unzip();

        let theory_2d = config.coax_z0_2d().and_then(Result::ok);
        let ms_z = microstrip_z0_ohms.unwrap_or(config.port_ohms);
        let exit_z = config.exit_feed_impedance_ohms().unwrap_or(ms_z);
        // The 2D model only describes a core between two planes, though it has a number for any pair.
        let core_z = theory_2d
            .filter(|_| config.core_planes().is_some())
            .unwrap_or(ms_z);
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
            let d_end = tdr_distance_m(path, t_end_ps * 1e-12) * 1e3;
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

        Self {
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
        }
    }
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

impl ViaResults {
    /// `config` is the via that was simulated.
    pub fn measurements<'a>(&'a self, config: &'a ViaConfig) -> ViaMeasurements<'a> {
        ViaMeasurements {
            solver: ViaSolver::Fdtd3d,
            config,
            port_voltages: &self.port_voltages,
            tdr: self.tdr.as_ref(),
            via_impedance: self.via_impedance.as_ref(),
            sparams: self.sparams.as_ref(),
        }
    }
}

/// Upper frequency (GHz) of the worst-case S-parameters: half of the lower of `f_max` and the
/// core's parallel-plate cutoff, above which plane resonances dominate `S11`.
pub fn s11_limit_ghz(config: &ViaConfig) -> f64 {
    0.5e-9 * config.f_max_hz.min(config.core_cutoff_hz())
}
