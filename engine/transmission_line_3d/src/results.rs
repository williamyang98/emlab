//! Pure-CPU result structures and frequency-domain extraction (`Z0(f)`, `Z_diff(f)`, `Z_comm(f)`,
//! `eps_eff(f)`, coupling `k`, modal skew, and 2-port S-parameters) for `transmission_line_3d`.

use ec_fdtd_3d::MeshSummary;
use rf_math::{
    LineAnalytics, LineMode, LineModes, TwoPortNetworkResult, extract_two_port_network, median,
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
#[derive(Clone, Debug)]
pub struct TransmissionLineResults {
    pub dt_s: f64,
    pub steps_completed: usize,
    pub total_steps: usize,
    pub complete: bool,
    pub mesh: MeshSummary,
    pub analytics: Option<LineAnalytics>,
    pub kind: LineResultKind,
}

impl TransmissionLineResults {
    /// The modes that were excited, from the medians over the pulse's band. A mode needs both its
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
}

impl Extraction {
    /// `highest` is the part of the pulse's band to use for solid planes.
    fn new(config: &Line3d, highest: f64) -> Self {
        let run = config.run_settings();
        let hatch_band_hz = config.hatch_band_hz();
        Self {
            port_separation_m: run.port_separation_m,
            band_hz: hatch_band_hz.unwrap_or((0.05 * run.f_max_hz, highest * run.f_max_hz)),
            is_symmetric_section: hatch_band_hz.is_some(),
        }
    }

    fn network(&self, [v1, i1, v2, i2]: [&[f64]; 4], dt: f64, z_ref_ohms: Option<f64>) -> TwoPortNetworkResult {
        // The band of a hatched line is lower, so it needs closer frequencies
        let min_nfft = if self.is_symmetric_section { 1 << 17 } else { 1 << 14 };
        let network = extract_two_port_network(v1, i1, v2, i2, dt, self.port_separation_m, z_ref_ohms, 1, min_nfft);
        if self.is_symmetric_section { network.as_symmetric_section(self.port_separation_m) } else { network }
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
    let extraction = Extraction::new(config, 0.70);
    let analytics = config.analytics().and_then(Result::ok);
    let z_ref = analytics.map_or(50.0, |a| a.nominal_z0_ohms());

    let complete = n >= total_steps && total_steps > 0;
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
        dt_s: dt,
        steps_completed,
        total_steps,
        complete,
        mesh,
        analytics,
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
    let extraction = Extraction::new(config, 0.65);
    let analytics = config.analytics().and_then(Result::ok);
    // Without ground there is only one mode
    let excitation = if config.has_ground() {
        config.settings_3d.excitation
    } else {
        CoupledExcitationMode::OddDifferential
    };
    let complete = n >= total_steps && total_steps > 0;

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
        dt_s: dt,
        steps_completed,
        total_steps,
        complete,
        mesh,
        analytics,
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
