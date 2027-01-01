//! Pure-CPU result structures and frequency-domain extraction (`Z0(f)`, `Z_diff(f)`, `Z_comm(f)`,
//! `eps_eff(f)`, coupling `k`, modal skew, and 2-port S-parameters) for `transmission_line_3d`.
//!
//! @design(solver/transmission_line)

use ec_fdtd_3d::MeshSummary;
use rf_math::{
    Complex64, CopperSurface, LineAnalytics, LineCopper, LineLoss, LineMode, LineModes, TwoPortNetworkResult,
    extract_two_port_network, extract_two_port_network_with_tail, median,
};

use crate::{CoupledExcitationMode, Line3d};

/// Extracted single-ended 2-port transmission-line result.
#[derive(Clone, Debug)]
pub struct SingleEndedLineResult {
    pub network: TwoPortNetworkResult,
    pub time_ns: Vec<f64>,
    pub v1: Vec<f64>,
    pub i1: Vec<f64>,
    pub v2: Vec<f64>,
    pub i2: Vec<f64>,
    /// In-band `(freq_ghz, Z0_ohms)` curve.
    pub z0_curve: Vec<[f64; 2]>,
    /// In-band `(freq_ghz, eps_eff)` curve.
    pub eps_eff_curve: Vec<[f64; 2]>,
    /// In-band `(freq_ghz, |S11| dB)` and `(freq_ghz, |S21| dB)`.
    pub s11_db: Vec<[f64; 2]>,
    pub s21_db: Vec<[f64; 2]>,
    pub median_z0_ohms: Option<f64>,
    pub median_eps_eff: Option<f64>,
    pub max_s11_db: Option<f64>,
    pub min_s21_db: Option<f64>,
}

/// Extracted even/odd/differential/common-mode result for a coupled pair.
#[derive(Clone, Debug)]
pub struct CoupledLineResult {
    pub excitation: CoupledExcitationMode,
    pub time_ns: Vec<f64>,
    pub v1_a: Vec<f64>,
    pub v1_b: Vec<f64>,
    pub v2_a: Vec<f64>,
    pub v2_b: Vec<f64>,
    pub even_network: Option<TwoPortNetworkResult>,
    pub odd_network: Option<TwoPortNetworkResult>,
    pub z0e_curve: Vec<[f64; 2]>,
    pub z0o_curve: Vec<[f64; 2]>,
    pub z_diff_curve: Vec<[f64; 2]>,
    pub z_comm_curve: Vec<[f64; 2]>,
    pub eps_eff_e_curve: Vec<[f64; 2]>,
    pub eps_eff_o_curve: Vec<[f64; 2]>,
    pub median_z0e_ohms: Option<f64>,
    pub median_z0o_ohms: Option<f64>,
    pub median_z_diff_ohms: Option<f64>,
    pub median_z_comm_ohms: Option<f64>,
    pub median_eps_eff_e: Option<f64>,
    pub median_eps_eff_o: Option<f64>,
    pub coupling_k: Option<f64>,
    pub modal_velocity_skew: Option<f64>,
    /// Suppression ratio of the unexcited mode (for pure Odd or pure Even excitation).
    pub mode_balance_ratio: Option<f64>,
}

/// Topology-specific extracted results.
#[derive(Clone, Debug)]
pub enum LineResultKind {
    SingleEnded(Box<SingleEndedLineResult>),
    Coupled(Box<CoupledLineResult>),
}

/// Complete post-processed output of a 3D transmission-line simulation.
///
/// The impedances and permittivities are those of the line without loss. The waveforms, networks and S-parameters have
/// the loss of the dielectrics and the copper.
#[derive(Clone, Debug)]
pub struct TransmissionLineResults {
    /// The frequencies that the impedances and permittivities are of: the part of the pulse's band that measures them well.
    /// Hatched planes have a lower one than solid planes, and the impedance rises with frequency. So to compare two lines,
    /// give them the same `f_max_hz`, and read them with [`Self::modes_between`].
    pub band_hz: (f64, f64),
    pub dt_s: f64,
    pub steps_completed: usize,
    pub total_steps: usize,
    pub complete: bool,
    pub mesh: MeshSummary,
    pub analytics: Option<LineAnalytics>,
    /// In-band `(freq_ghz, loss tangent)` of the dielectrics and the air as a whole, for the mode that carries a signal.
    /// See [`LineLoss::loss_tangent`]. 0 without loss, and empty if it wasn't measured.
    pub loss_tangent_curve: Vec<[f64; 2]>,
    pub median_loss_tangent: Option<f64>,
    /// `None` for perfect copper.
    pub copper_surface: Option<CopperSurface>,
    /// In-band `(freq_ghz, squares per metre)` of the copper, for the same mode. See [`LineCopper::squares_per_m`]. 0 for
    /// perfect copper, and empty if it wasn't measured.
    pub squares_per_m_curve: Vec<[f64; 2]>,
    pub median_squares_per_m: Option<f64>,
    pub kind: LineResultKind,
}

/// The impedance and permittivity of each mode over frequency, in [`TransmissionLineResults::band_hz`].
#[derive(Clone, Debug)]
pub struct ModeCurves {
    band_hz: (f64, f64),
    single: [Vec<[f64; 2]>; 2],
    odd: [Vec<[f64; 2]>; 2],
    even: [Vec<[f64; 2]>; 2],
}

impl ModeCurves {
    /// The medians from one frequency to the other (Hz), without what is outside of the band. Refuses frequencies that
    /// are all outside.
    pub fn between(&self, from_hz: f64, to_hz: f64) -> Result<LineModes, String> {
        let (low, high) = self.band_hz;
        let overlaps = from_hz <= to_hz && from_hz <= high && to_hz >= low;
        if !overlaps {
            let [from, to, low, high] = [from_hz, to_hz, low, high].map(|hz| hz * 1e-9);
            return Err(format!(
                "the line was measured from {low:.1} to {high:.1} GHz, and not from {from:.1} to {to:.1} GHz: to compare \
                 two lines, give both the same f_max_hz"
            ));
        }
        let median_of = |curve: &Vec<[f64; 2]>| {
            let is_in = |&&[ghz, _]: &&[f64; 2]| (from_hz..=to_hz).contains(&(ghz * 1e9));
            let values: Vec<f64> = curve.iter().filter(is_in).map(|point| point[1]).collect();
            (!values.is_empty()).then(|| median(&values))
        };
        let mode = |[z0, eps]: &[Vec<[f64; 2]>; 2]| Some(LineMode { z0_ohms: median_of(z0)?, eps_eff: median_of(eps)? });
        Ok(LineModes { single: mode(&self.single), odd: mode(&self.odd), even: mode(&self.even) })
    }
}

impl TransmissionLineResults {
    pub fn mode_curves(&self) -> ModeCurves {
        let none = ModeCurves {
            band_hz: self.band_hz,
            single: Default::default(),
            odd: Default::default(),
            even: Default::default(),
        };
        match &self.kind {
            LineResultKind::SingleEnded(line) => {
                ModeCurves { single: [line.z0_curve.clone(), line.eps_eff_curve.clone()], ..none }
            }
            LineResultKind::Coupled(pair) => ModeCurves {
                odd: [pair.z0o_curve.clone(), pair.eps_eff_o_curve.clone()],
                even: [pair.z0e_curve.clone(), pair.eps_eff_e_curve.clone()],
                ..none
            },
        }
    }

    /// [`Self::modes`] over other frequencies (Hz), such as the [`Self::band_hz`] of the line to compare with. See
    /// [`ModeCurves::between`].
    pub fn modes_between(&self, from_hz: f64, to_hz: f64) -> Result<LineModes, String> {
        self.mode_curves().between(from_hz, to_hz)
    }

    /// The modes that were excited, from the medians over [`Self::band_hz`]. A mode needs both its
    /// impedance and its permittivity.
    pub fn modes(&self) -> LineModes {
        let mode = |z0_ohms: Option<f64>, eps_eff: Option<f64>| {
            Some(LineMode { z0_ohms: z0_ohms?, eps_eff: eps_eff? })
        };
        match &self.kind {
            LineResultKind::SingleEnded(line) => LineModes {
                single: mode(line.median_z0_ohms, line.median_eps_eff),
                ..LineModes::default()
            },
            LineResultKind::Coupled(pair) => LineModes {
                single: None,
                even: mode(pair.median_z0e_ohms, pair.median_eps_eff_e),
                odd: mode(pair.median_z0o_ohms, pair.median_eps_eff_o),
            },
        }
    }
}

/// `curve` at `x`, between its points. `None` outside of them.
fn between_points(curve: &[[f64; 2]], x: f64) -> Option<f64> {
    let after = curve.partition_point(|point| point[0] < x);
    let &[x1, y1] = curve.get(after)?;
    if x1 == x {
        return Some(y1);
    }
    let [x0, y0] = curve[after.checked_sub(1)?];
    Some(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
}

impl TransmissionLineResults {
    /// The impedance and permittivity that carry a signal: those of the only mode, or of the differential one. Both over
    /// frequency (GHz), and empty if a pair wasn't driven that way.
    fn signal_curves(&self) -> [&[[f64; 2]]; 2] {
        match &self.kind {
            LineResultKind::SingleEnded(line) => [&line.z0_curve, &line.eps_eff_curve],
            LineResultKind::Coupled(pair) => [&pair.z_diff_curve, &pair.eps_eff_o_curve],
        }
    }

    /// The mode that carries a signal, as measured at a frequency. `None` outside of [`Self::signal_band_hz`].
    pub fn signal_mode_at(&self, freq_hz: f64) -> Option<LineMode> {
        let [z0_ohms, eps_eff] = self.signal_curves().map(|curve| between_points(curve, freq_hz * 1e-9));
        Some(LineMode { z0_ohms: z0_ohms?, eps_eff: eps_eff? })
    }

    /// The same mode with its loss.
    pub fn signal_loss_at(&self, freq_hz: f64) -> Option<LineLoss> {
        let loss_tangent = between_points(&self.loss_tangent_curve, freq_hz * 1e-9)?;
        let squares_per_m = between_points(&self.squares_per_m_curve, freq_hz * 1e-9)?;
        Some(LineLoss { mode: self.signal_mode_at(freq_hz)?, loss_tangent, copper: self.copper_of(squares_per_m) })
    }

    /// The same from the medians over the pulse's band, for any frequency.
    pub fn signal_loss(&self) -> Option<LineLoss> {
        let modes = self.modes();
        let mode = modes.single.or_else(|| modes.differential())?;
        let copper = self.copper_of(self.median_squares_per_m?);
        Some(LineLoss { mode, loss_tangent: self.median_loss_tangent?, copper })
    }

    fn copper_of(&self, squares_per_m: f64) -> Option<LineCopper> {
        self.copper_surface.map(|surface| LineCopper { surface, squares_per_m })
    }

    /// The network of the mode that carries a signal.
    fn signal_network(&self) -> Option<&TwoPortNetworkResult> {
        match &self.kind {
            LineResultKind::SingleEnded(line) => Some(&line.network),
            LineResultKind::Coupled(pair) => pair.odd_network.as_ref(),
        }
    }

    /// Measures the loss with other runs of the same line: `without_copper` has perfect copper, and `reference` has no
    /// loss at all. `None` for one that would be the same as the run before it.
    ///
    /// How much a wave fades between the ports of one run says little: the waves that the launch sends beside the line,
    /// and what the sides of the grid leave of them, change it by up to 40 % of the loss of a microstrip. They are the
    /// same in all runs.
    ///
    /// @design(solver/transmission_line#loss-in-3d)
    pub(crate) fn compared_with(self, without_copper: Option<Self>, reference: Option<Self>, config: &Line3d) -> Self {
        let losses = {
            let without_copper = without_copper.as_ref().unwrap_or(&self);
            let reference = reference.as_ref().unwrap_or(without_copper);
            Extraction::new(config, self.complete).losses([&self, without_copper, reference], self.copper_surface)
        };
        let curve = |read: fn(&LineLoss) -> f64| -> Vec<[f64; 2]> {
            losses.iter().map(|(hz, loss)| [hz * 1e-9, read(loss)]).collect()
        };
        let loss_tangent_curve = curve(|loss| loss.loss_tangent);
        let squares_per_m_curve = curve(|loss| loss.copper.map_or(0.0, |copper| copper.squares_per_m));
        let median_of = |curve: &[[f64; 2]]| {
            let values: Vec<f64> = curve.iter().map(|point| point[1]).collect();
            (!values.is_empty()).then(|| median(&values))
        };
        let measured = Self {
            median_loss_tangent: median_of(&loss_tangent_curve),
            loss_tangent_curve,
            median_squares_per_m: median_of(&squares_per_m_curve),
            squares_per_m_curve,
            ..self
        };
        match reference.or(without_copper) {
            Some(reference) => measured.with_modes_of(reference),
            None => measured,
        }
    }

    /// With the impedances and permittivities of `reference`.
    fn with_modes_of(self, reference: Self) -> Self {
        let kind = match (self.kind, reference.kind) {
            (LineResultKind::SingleEnded(line), LineResultKind::SingleEnded(reference)) => {
                LineResultKind::SingleEnded(Box::new(SingleEndedLineResult {
                    z0_curve: reference.z0_curve,
                    eps_eff_curve: reference.eps_eff_curve,
                    median_z0_ohms: reference.median_z0_ohms,
                    median_eps_eff: reference.median_eps_eff,
                    ..*line
                }))
            }
            (LineResultKind::Coupled(pair), LineResultKind::Coupled(reference)) => {
                let pair = *pair;
                LineResultKind::Coupled(Box::new(CoupledLineResult {
                    time_ns: pair.time_ns,
                    v1_a: pair.v1_a,
                    v1_b: pair.v1_b,
                    v2_a: pair.v2_a,
                    v2_b: pair.v2_b,
                    even_network: pair.even_network,
                    odd_network: pair.odd_network,
                    mode_balance_ratio: pair.mode_balance_ratio,
                    ..*reference
                }))
            }
            (kind, _) => kind,
        };
        Self { kind, ..self }
    }

    /// The frequencies that [`Self::signal_mode_at`] was measured at.
    pub fn signal_band_hz(&self) -> Option<(f64, f64)> {
        let [z0, eps] = self.signal_curves().map(|curve| Some((curve.first()?[0], curve.last()?[0])));
        let (z0, eps) = (z0?, eps?);
        let (from, to) = (z0.0.max(eps.0), z0.1.min(eps.1));
        (from < to).then_some((from * 1e9, to * 1e9))
    }
}

/// How the network between the ports is worked out, and over which frequencies.
struct Extraction {
    port_separation_m: f64,
    band_hz: (f64, f64),
    /// Along a hatched plane, waves come back from where the hatch ends. See
    /// [`TwoPortNetworkResult::as_symmetric_section`].
    is_symmetric_section: bool,
    /// Whether the records are as long as they get. Before that, how they go on isn't known.
    is_complete: bool,
}

impl Extraction {
    fn new(config: &Line3d, is_complete: bool) -> Self {
        let run = config.run_settings();
        // The part of the pulse's band to use for solid planes
        let highest = if config.is_coupled() { 0.65 } else { 0.70 };
        let hatch_band_hz = config.hatch_band_hz();
        Self {
            port_separation_m: run.port_separation_m,
            band_hz: hatch_band_hz.unwrap_or((0.05 * run.f_max_hz, highest * run.f_max_hz)),
            is_symmetric_section: hatch_band_hz.is_some(),
            is_complete,
        }
    }

    fn network(&self, [v1, i1, v2, i2]: [&[f64]; 4], dt: f64, z_ref_ohms: Option<f64>) -> TwoPortNetworkResult {
        // The band of a hatched line is lower, so it needs closer frequencies
        let min_nfft = if self.is_symmetric_section { 1 << 17 } else { 1 << 14 };
        let apart_m = self.port_separation_m;
        let network = if self.is_complete {
            extract_two_port_network_with_tail([v1, i1, v2, i2], dt, apart_m, z_ref_ohms, min_nfft)
        } else {
            extract_two_port_network(v1, i1, v2, i2, dt, apart_m, z_ref_ohms, 1, min_nfft)
        };
        if self.is_symmetric_section { network.as_symmetric_section(self.port_separation_m) } else { network }
    }

    /// How much a wave fades from the first port to the second, for each metre.
    fn nepers_per_m(&self, network: &TwoPortNetworkResult, k: usize) -> f64 {
        let ports = [(network.v1_f[k], network.i1_f[k]), (network.v2_f[k], network.i2_f[k])];
        let [first, second] = if self.is_symmetric_section {
            // Without the waves that come back
            ports.map(|(v, i)| (v + network.z0_port1[k] * i).norm())
        } else {
            ports.map(|(v, i): (Complex64, Complex64)| (v * i.conj()).re.max(0.0).sqrt())
        };
        (first / second).ln() / self.port_separation_m
    }

    /// The line at each frequency (Hz) that it was measured at. The runs are those of
    /// [`TransmissionLineResults::compared_with`].
    fn losses(&self, runs: [&TransmissionLineResults; 3], surface: Option<CopperSurface>) -> Vec<(f64, LineLoss)> {
        let [Some(with), Some(without_copper), Some(reference)] = runs.map(|run| run.signal_network()) else {
            return Vec::new();
        };
        if with.freqs_hz != reference.freqs_hz || without_copper.freqs_hz != reference.freqs_hz {
            return Vec::new();
        }
        // The network of a pair is of one trace against the middle, and the signal is between both
        let impedances = if matches!(runs[0].kind, LineResultKind::Coupled(_)) { 2.0 } else { 1.0 };
        let (from, to) = self.band_hz;
        let in_band = reference.freqs_hz.iter().copied().enumerate().filter(|(_, hz)| (from..=to).contains(hz));
        let point = |(k, hz): (usize, f64)| {
            let mode = LineMode { z0_ohms: impedances * reference.z0_port1[k].re, eps_eff: reference.eps_eff[k] };
            let [all, others, none] = [with, without_copper, reference].map(|network| self.nepers_per_m(network, k));
            let (by_copper, by_dielectrics) = (all - others, others - none);
            let is_measured = mode.eps_eff.is_finite() && mode.eps_eff >= 0.9 && (all - none).is_finite();
            let line = LineLoss::fading_by(mode, by_dielectrics, hz);
            is_measured.then(|| {
                (hz, surface.map_or(line, |surface| line.with_copper_fading_by(surface, by_copper, hz)))
            })
        };
        in_band.filter_map(point).collect()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_single_ended(
    config: &Line3d,
    mesh: MeshSummary,
    steps_completed: usize,
    total_steps: usize,
    v1: Vec<f64>,
    i1: Vec<f64>,
    v2: Vec<f64>,
    i2: Vec<f64>,
) -> TransmissionLineResults {
    let dt = mesh.dt_s;
    let n = v1.len().min(i1.len()).min(v2.len()).min(i2.len());
    let time_ns: Vec<f64> = (0..n).map(|k| (k as f64) * dt * 1e9).collect();
    let complete = n >= total_steps && total_steps > 0;
    let extraction = Extraction::new(config, complete);
    let analytics = config.analytics().and_then(Result::ok);
    let z_ref = analytics.map_or(50.0, |a| a.nominal_z0_ohms());

    let network = if n >= 32 {
        extraction.network([&v1[..n], &i1[..n], &v2[..n], &i2[..n]], dt, Some(z_ref))
    } else {
        TwoPortNetworkResult {
            freqs_hz: Vec::new(),
            z0_port1: Vec::new(),
            z0_port2: Vec::new(),
            eps_eff: Vec::new(),
            s11: Vec::new(),
            s21: Vec::new(),
            v1_f: Vec::new(),
            i1_f: Vec::new(),
            v2_f: Vec::new(),
            i2_f: Vec::new(),
            z_ref_ohms: z_ref,
        }
    };

    let (f_lo, f_hi) = extraction.band_hz;
    let mut z0_curve = Vec::new();
    let mut eps_eff_curve = Vec::new();
    let mut s11_db = Vec::new();
    let mut s21_db = Vec::new();
    let mut z0_vals = Vec::new();
    let mut eps_vals = Vec::new();

    for (k, &f) in network.freqs_hz.iter().enumerate() {
        if !(f_lo..=f_hi).contains(&f) {
            continue;
        }
        let f_ghz = f * 1e-9;
        let z = network.z0_port1[k].re;
        let e = network.eps_eff[k];
        if z.is_finite() && z > 0.0 {
            z0_curve.push([f_ghz, z]);
            z0_vals.push(z);
        }
        if e.is_finite() && e >= 0.9 {
            eps_eff_curve.push([f_ghz, e]);
            eps_vals.push(e);
        }
        let s11 = 20.0 * network.s11[k].norm().max(1e-12).log10();
        let s21 = 20.0 * network.s21[k].norm().max(1e-12).log10();
        s11_db.push([f_ghz, s11]);
        s21_db.push([f_ghz, s21]);
    }

    let median_z0_ohms = (!z0_vals.is_empty()).then(|| median(&z0_vals));
    let median_eps_eff = (!eps_vals.is_empty()).then(|| median(&eps_vals));
    let max_s11_db = s11_db.iter().map(|p| p[1]).reduce(f64::max);
    let min_s21_db = s21_db.iter().map(|p| p[1]).reduce(f64::min);

    TransmissionLineResults {
        band_hz: extraction.band_hz,
        dt_s: dt,
        steps_completed,
        total_steps,
        complete,
        mesh,
        analytics,
        loss_tangent_curve: Vec::new(),
        median_loss_tangent: None,
        copper_surface: config.copper_surface(),
        squares_per_m_curve: Vec::new(),
        median_squares_per_m: None,
        kind: LineResultKind::SingleEnded(Box::new(SingleEndedLineResult {
            network,
            time_ns,
            v1,
            i1,
            v2,
            i2,
            z0_curve,
            eps_eff_curve,
            s11_db,
            s21_db,
            median_z0_ohms,
            median_eps_eff,
            max_s11_db,
            min_s21_db,
        })),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_coupled(
    config: &Line3d,
    mesh: MeshSummary,
    steps_completed: usize,
    total_steps: usize,
    v1_a: Vec<f64>,
    i1_a: Vec<f64>,
    v1_b: Vec<f64>,
    i1_b: Vec<f64>,
    v2_a: Vec<f64>,
    i2_a: Vec<f64>,
    v2_b: Vec<f64>,
    i2_b: Vec<f64>,
) -> TransmissionLineResults {
    let dt = mesh.dt_s;
    let n = [
        v1_a.len(),
        i1_a.len(),
        v1_b.len(),
        i1_b.len(),
        v2_a.len(),
        i2_a.len(),
        v2_b.len(),
        i2_b.len(),
    ]
    .into_iter()
    .min()
    .unwrap_or(0);
    let time_ns: Vec<f64> = (0..n).map(|k| (k as f64) * dt * 1e9).collect();
    let complete = n >= total_steps && total_steps > 0;
    let extraction = Extraction::new(config, complete);
    let analytics = config.analytics().and_then(Result::ok);
    // Without ground there is only one mode
    let excitation = if config.has_ground() {
        config.settings_3d.excitation
    } else {
        CoupledExcitationMode::OddDifferential
    };

    // Modal decomposition: even = 0.5 * (A + B), odd = 0.5 * (A - B)
    let v1_e: Vec<f64> = (0..n).map(|k| 0.5 * (v1_a[k] + v1_b[k])).collect();
    let i1_e: Vec<f64> = (0..n).map(|k| 0.5 * (i1_a[k] + i1_b[k])).collect();
    let v2_e: Vec<f64> = (0..n).map(|k| 0.5 * (v2_a[k] + v2_b[k])).collect();
    let i2_e: Vec<f64> = (0..n).map(|k| 0.5 * (i2_a[k] + i2_b[k])).collect();

    let v1_o: Vec<f64> = (0..n).map(|k| 0.5 * (v1_a[k] - v1_b[k])).collect();
    let i1_o: Vec<f64> = (0..n).map(|k| 0.5 * (i1_a[k] - i1_b[k])).collect();
    let v2_o: Vec<f64> = (0..n).map(|k| 0.5 * (v2_a[k] - v2_b[k])).collect();
    let i2_o: Vec<f64> = (0..n).map(|k| 0.5 * (i2_a[k] - i2_b[k])).collect();

    let peak_e = v1_e.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let peak_o = v1_o.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mode_balance_ratio = match excitation {
        CoupledExcitationMode::OddDifferential if peak_o > 1e-12 => Some(peak_e / peak_o),
        CoupledExcitationMode::EvenCommon if peak_e > 1e-12 => Some(peak_o / peak_e),
        _ => None,
    };

    let want_even = matches!(
        excitation,
        CoupledExcitationMode::SingleEndedModal | CoupledExcitationMode::EvenCommon
    );
    let want_odd = matches!(
        excitation,
        CoupledExcitationMode::SingleEndedModal | CoupledExcitationMode::OddDifferential
    );

    let network = |waves: [&[f64]; 4]| extraction.network(waves, dt, None);
    let even_network = (n >= 32 && want_even).then(|| network([&v1_e, &i1_e, &v2_e, &i2_e]));
    let odd_network = (n >= 32 && want_odd).then(|| network([&v1_o, &i1_o, &v2_o, &i2_o]));

    let (f_lo, f_hi) = extraction.band_hz;
    let mut z0e_curve = Vec::new();
    let mut z_comm_curve = Vec::new();
    let mut eps_eff_e_curve = Vec::new();
    let mut z0e_vals = Vec::new();
    let mut eps_e_vals = Vec::new();

    if let Some(net) = &even_network {
        for (k, &f) in net.freqs_hz.iter().enumerate() {
            if !(f_lo..=f_hi).contains(&f) {
                continue;
            }
            let fg = f * 1e-9;
            let z = net.z0_port1[k].re;
            let e = net.eps_eff[k];
            if z.is_finite() && z > 0.0 {
                z0e_curve.push([fg, z]);
                z_comm_curve.push([fg, 0.5 * z]);
                z0e_vals.push(z);
            }
            if e.is_finite() && e >= 0.9 {
                eps_eff_e_curve.push([fg, e]);
                eps_e_vals.push(e);
            }
        }
    }

    let mut z0o_curve = Vec::new();
    let mut z_diff_curve = Vec::new();
    let mut eps_eff_o_curve = Vec::new();
    let mut z0o_vals = Vec::new();
    let mut eps_o_vals = Vec::new();

    if let Some(net) = &odd_network {
        for (k, &f) in net.freqs_hz.iter().enumerate() {
            if !(f_lo..=f_hi).contains(&f) {
                continue;
            }
            let fg = f * 1e-9;
            let z = net.z0_port1[k].re;
            let e = net.eps_eff[k];
            if z.is_finite() && z > 0.0 {
                z0o_curve.push([fg, z]);
                z_diff_curve.push([fg, 2.0 * z]);
                z0o_vals.push(z);
            }
            if e.is_finite() && e >= 0.9 {
                eps_eff_o_curve.push([fg, e]);
                eps_o_vals.push(e);
            }
        }
    }

    let median_z0e_ohms = (!z0e_vals.is_empty()).then(|| median(&z0e_vals));
    let median_z0o_ohms = (!z0o_vals.is_empty()).then(|| median(&z0o_vals));
    let median_z_diff_ohms = median_z0o_ohms.map(|z| 2.0 * z);
    let median_z_comm_ohms = median_z0e_ohms.map(|z| 0.5 * z);
    let median_eps_eff_e = (!eps_e_vals.is_empty()).then(|| median(&eps_e_vals));
    let median_eps_eff_o = (!eps_o_vals.is_empty()).then(|| median(&eps_o_vals));
    let coupling_k = match (median_z0e_ohms, median_z0o_ohms) {
        (Some(ze), Some(zo)) if (ze + zo).abs() > 1e-12 => Some((ze - zo) / (ze + zo)),
        _ => None,
    };
    let modal_velocity_skew = match (median_eps_eff_e, median_eps_eff_o) {
        (Some(ee), Some(eo)) if ee > 0.0 && eo > 0.0 => Some((ee / eo).sqrt() - 1.0),
        _ => None,
    };

    TransmissionLineResults {
        band_hz: extraction.band_hz,
        dt_s: dt,
        steps_completed,
        total_steps,
        complete,
        mesh,
        analytics,
        loss_tangent_curve: Vec::new(),
        median_loss_tangent: None,
        copper_surface: config.copper_surface(),
        squares_per_m_curve: Vec::new(),
        median_squares_per_m: None,
        kind: LineResultKind::Coupled(Box::new(CoupledLineResult {
            excitation,
            time_ns,
            v1_a,
            v1_b,
            v2_a,
            v2_b,
            even_network,
            odd_network,
            z0e_curve,
            z0o_curve,
            z_diff_curve,
            z_comm_curve,
            eps_eff_e_curve,
            eps_eff_o_curve,
            median_z0e_ohms,
            median_z0o_ohms,
            median_z_diff_ohms,
            median_z_comm_ohms,
            median_eps_eff_e,
            median_eps_eff_o,
            coupling_k,
            modal_velocity_skew,
            mode_balance_ratio,
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LineConfig;

    #[test]
    fn modes_can_be_read_over_a_part_of_the_band() {
        let z0 = vec![[1.0, 50.0], [2.0, 51.0], [3.0, 54.0], [4.0, 58.0]];
        let eps = vec![[1.0, 3.0], [2.0, 3.1], [3.0, 3.2], [4.0, 3.4]];
        let curves =
            ModeCurves { band_hz: (1.0e9, 4.0e9), single: Default::default(), odd: [z0, eps], even: Default::default() };
        assert_eq!(curves.between(0.0, 3.0e9).unwrap().odd, Some(LineMode { z0_ohms: 51.0, eps_eff: 3.1 }));
        assert_eq!(curves.between(3.5e9, 9.0e9).unwrap().odd, Some(LineMode { z0_ohms: 58.0, eps_eff: 3.4 }));
        assert!(curves.between(5.0e9, 9.0e9).unwrap_err().contains("f_max_hz"));
    }

    #[test]
    fn a_curve_has_values_between_its_points_only() {
        let curve = [[1.0, 50.0], [2.0, 52.0], [4.0, 48.0]];
        let found = [0.9, 1.0, 1.5, 3.0, 4.0, 4.1].map(|x| between_points(&curve, x));
        assert_eq!(found, [None, Some(50.0), Some(51.0), Some(50.0), Some(48.0), None]);
        assert_eq!(between_points(&[], 1.0), None);
    }

    #[test]
    fn a_run_is_complete_only_once_every_sample_has_arrived() {
        let total_steps = 400;
        let mesh = MeshSummary {
            grid_size: [1; 3],
            cells: 1,
            min_cell_m: 1e-4,
            max_cell_m: 1e-4,
            dt_s: 1e-13,
            warnings: Vec::new(),
        };
        let complete = |config: &Line3d, n: usize| {
            let x = || (0..n).map(|k| (-(k as f64 - 60.0).powi(2) / 400.0).exp()).collect();
            let mesh = mesh.clone();
            if config.is_coupled() {
                #[rustfmt::skip]
                let results = extract_coupled(
                    config, mesh, n, total_steps, x(), x(), x(), x(), x(), x(), x(), x(),
                );
                results.complete
            } else {
                extract_single_ended(config, mesh, n, total_steps, x(), x(), x(), x()).complete
            }
        };
        for config in [
            LineConfig::microstrip_50ohm_fr4(),
            LineConfig::diff_microstrip_100ohm_fr4(),
        ].map(Line3d) {
            for (n, expected) in [(0, false), (200, false), (399, false), (400, true)] {
                assert_eq!(complete(&config, n), expected, "{n} of {total_steps} samples");
            }
        }
    }
}
