//! Edge-coupled differential microstrip pair validation scenarios.
//!
//! Validates even-mode impedance (`Z0e`), odd-mode impedance (`Z0o`), differential impedance
//! (`Z_diff = 2 * Z0o`), common-mode impedance (`Z_comm = Z0e / 2`), voltage coupling coefficient
//! (`k = (Z0e - Z0o) / (Z0e + Z0o)`), modal effective permittivities (`eps_eff_e`, `eps_eff_o`),
//! modal velocity skew, and mode-balance symmetry against the Kirschning & Jansen (1984)
//! theoretical coupled-microstrip model.

use std::ops::Range;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    lumped::PecSheet,
    probes::{MicrostripPortSpec, PortProbe},
    runner::{CurrentSource, GpuCurrentSource, Setup},
    simulation::{Simulation, StopCondition},
};
use gpu_common::primitives::Axis3D;
use ndarray::{Array2, s};

use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    rf_math::{
        C0_SI, CoupledMicrostripAnalytics, TwoPortNetworkResult,
        coupled_microstrip_kirschning_jensen, extract_two_port_network, median,
        recommended_gaussian_pulse,
    },
};

/// Excitation mode for a symmetric edge-coupled microstrip pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoupledExcitationMode {
    /// Drives Trace A only (`+I(t)` on A, `0` on B). By symmetry & superposition, modal
    /// decomposition of `(V_A ± V_B, I_A ± I_B)` extracts BOTH even and odd modes, `Z_diff`,
    /// `Z_comm`, coupling coefficient `k`, and modal velocity skew in a single FDTD run.
    SingleEndedModal,
    /// Drives Trace A (`+I(t)`) and Trace B (`-I(t)`) out of phase to excite the pure odd
    /// (differential) mode directly and verify common-mode balance symmetry.
    OddDifferential,
    /// Drives Trace A (`+I(t)`) and Trace B (`+I(t)`) in phase to excite the pure even
    /// (common) mode directly and verify differential-mode balance symmetry.
    EvenCommon,
}

impl CoupledExcitationMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SingleEndedModal => "Single-Ended Modal Decomposition (Even + Odd)",
            Self::OddDifferential => "Pure Odd / Differential (+I / -I)",
            Self::EvenCommon => "Pure Even / Common (+I / +I)",
        }
    }
}

/// Geometric, material, and excitation specification for a symmetric edge-coupled microstrip pair.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledMicrostripSpec {
    pub label: String,
    pub trace_width_cells: usize,
    pub trace_gap_cells: usize,
    pub substrate_height_cells: usize,
    pub cell_size_m: f32,
    pub use_pec_sheets: bool,
    pub metal_thickness_cells: usize,
    pub epsilon_r: f32,
    pub conductor_sigma: f32,
    pub excitation_mode: CoupledExcitationMode,
    pub pml_x_cells: usize,
    pub pml_y_cells: usize,
    pub pml_z_cells: usize,
    pub bottom_air_cells: usize,
    pub top_air_cells: usize,
    pub side_margin_cells: usize,
    pub source_margin_x: usize,
    pub port1_from_source_cells: usize,
    pub port_separation_cells: usize,
    pub port2_to_pml_cells: usize,
    pub loop_margin_z: usize,
    /// Number of full round-trip line reflections (`2 * max_reflections` one-way transits) to
    /// simulate after the excitation pulse completes.
    pub max_reflections: f64,
}

impl Default for CoupledMicrostripSpec {
    fn default() -> Self {
        Self::fr4_100ohm_modal()
    }
}

impl CoupledMicrostripSpec {
    pub fn new(
        label: impl Into<String>,
        trace_width_cells: usize,
        trace_gap_cells: usize,
        substrate_height_cells: usize,
        cell_size_m: f32,
        epsilon_r: f32,
        excitation_mode: CoupledExcitationMode,
    ) -> Self {
        Self {
            label: label.into(),
            trace_width_cells,
            trace_gap_cells,
            substrate_height_cells,
            cell_size_m,
            use_pec_sheets: true,
            metal_thickness_cells: 0,
            epsilon_r,
            conductor_sigma: COPPER_SIGMA,
            excitation_mode,
            pml_x_cells: 10,
            pml_y_cells: 10,
            pml_z_cells: 8,
            bottom_air_cells: 2,
            top_air_cells: 12,
            side_margin_cells: 10,
            source_margin_x: 4,
            port1_from_source_cells: 14,
            port_separation_cells: 20,
            port2_to_pml_cells: 12,
            loop_margin_z: 2,
            max_reflections: 2.0,
        }
    }

    /// Standard ~100 Ω FR-4 differential pair (`W/h = 1.33`, `S/h = 1.0`, `eps_r = 4.4`, modal).
    pub fn fr4_100ohm_modal() -> Self {
        Self::new(
            "FR-4 ~100 Ω Diff Pair (Modal)",
            8,
            6,
            6,
            0.15e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::SingleEndedModal,
        )
    }

    /// Tightly coupled ~85 Ω FR-4 differential pair (`W/h = 1.67`, `S/h = 0.67`, stronger coupling `k`).
    pub fn fr4_85ohm_tight_modal() -> Self {
        Self::new(
            "FR-4 ~85 Ω Tight Coupled (Modal)",
            10,
            4,
            6,
            0.15e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::SingleEndedModal,
        )
    }

    /// Loosely coupled ~120 Ω FR-4 differential pair (`W/h = 1.0`, `S/h = 1.67`, weak coupling `k`).
    pub fn fr4_120ohm_loose_modal() -> Self {
        Self::new(
            "FR-4 ~120 Ω Loose Coupled (Modal)",
            6,
            10,
            6,
            0.15e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::SingleEndedModal,
        )
    }

    /// Pure odd-mode (`+I / -I`) differential excitation on the ~100 Ω FR-4 pair.
    pub fn fr4_100ohm_odd_mode() -> Self {
        Self::new(
            "FR-4 ~100 Ω Pure Odd Mode (+I/-I)",
            8,
            6,
            6,
            0.15e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::OddDifferential,
        )
    }

    pub fn width_m(&self) -> f64 {
        (self.trace_width_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn gap_m(&self) -> f64 {
        (self.trace_gap_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn height_m(&self) -> f64 {
        (self.substrate_height_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn thickness_m(&self) -> f64 {
        if self.use_pec_sheets {
            0.0
        } else {
            (self.metal_thickness_cells as f64) * (self.cell_size_m as f64)
        }
    }

    pub fn port_separation_m(&self) -> f64 {
        (self.port_separation_cells as f64) * (self.cell_size_m as f64)
    }

    /// Physical propagation length from launch source through Port 2 to the far-end CPML boundary.
    pub fn line_length_m(&self) -> f64 {
        ((self.port1_from_source_cells + self.port_separation_cells + self.port2_to_pml_cells)
            as f64)
            * (self.cell_size_m as f64)
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        let nx = self.pml_x_cells
            + self.source_margin_x
            + self.port1_from_source_cells
            + self.port_separation_cells
            + self.port2_to_pml_cells
            + self.pml_x_cells;
        let pair_span = 2 * self.trace_width_cells + self.trace_gap_cells;
        let ny = 2 * self.pml_y_cells + 2 * self.side_margin_cells + pair_span;
        let metal_t = if self.use_pec_sheets {
            0
        } else {
            self.metal_thickness_cells
        };
        let nz = 2 * self.pml_z_cells
            + self.bottom_air_cells
            + metal_t
            + self.substrate_height_cells
            + metal_t
            + self.top_air_cells;
        Vector3::new(nx, ny, nz)
    }

    pub fn substrate_z_range(&self) -> Range<usize> {
        let metal_t = if self.use_pec_sheets {
            0
        } else {
            self.metal_thickness_cells
        };
        let start = self.pml_z_cells + self.bottom_air_cells + metal_t;
        start..(start + self.substrate_height_cells)
    }

    pub fn ground_z_range(&self) -> Range<usize> {
        let metal_t = if self.use_pec_sheets {
            0
        } else {
            self.metal_thickness_cells
        };
        let start = self.pml_z_cells + self.bottom_air_cells;
        start..(start + metal_t)
    }

    pub fn trace_z_range(&self) -> Range<usize> {
        let sub = self.substrate_z_range();
        let metal_t = if self.use_pec_sheets {
            0
        } else {
            self.metal_thickness_cells
        };
        sub.end..(sub.end + metal_t)
    }

    pub fn trace_y_ranges(&self) -> (Range<usize>, Range<usize>) {
        let ny = self.grid_size().y;
        let y_mid = ny / 2;
        let gap_neg = self.trace_gap_cells / 2;
        let gap_pos = self.trace_gap_cells - gap_neg;
        let a_end = y_mid - gap_neg;
        let a_start = a_end - self.trace_width_cells;
        let b_start = y_mid + gap_pos;
        let b_end = b_start + self.trace_width_cells;
        (a_start..a_end, b_start..b_end)
    }

    /// Magnetic-loop Y margin chosen so Trace A and Trace B Ampère loops stop cleanly at the
    /// symmetry midplane without overlapping the adjacent trace.
    pub fn safe_loop_margin_y(&self) -> usize {
        (self.trace_gap_cells / 2).clamp(1, 2)
    }

    pub fn source_x(&self) -> usize {
        self.pml_x_cells + self.source_margin_x
    }

    pub fn port1_x(&self) -> usize {
        self.source_x() + self.port1_from_source_cells
    }

    pub fn port2_x(&self) -> usize {
        self.port1_x() + self.port_separation_cells
    }

    pub fn quasi_static_fmax_hz(&self) -> f64 {
        C0_SI / (20.0 * (self.epsilon_r as f64).sqrt() * (self.cell_size_m as f64))
    }

    pub fn expected_analytics(&self) -> Result<CoupledMicrostripAnalytics, String> {
        coupled_microstrip_kirschning_jensen(
            self.width_m(),
            self.gap_m(),
            self.height_m(),
            self.epsilon_r as f64,
            self.thickness_m(),
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.trace_width_cells == 0 || self.substrate_height_cells == 0 {
            return Err("trace_width_cells and substrate_height_cells must be >= 1".to_owned());
        }
        if self.trace_gap_cells < 2 {
            return Err(
                "trace_gap_cells must be >= 2 so port Ampère loops stay separated on each trace"
                    .to_owned(),
            );
        }
        if !self.cell_size_m.is_finite() || self.cell_size_m <= 0.0 {
            return Err("cell_size_m must be finite and > 0".to_owned());
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r < 1.0 {
            return Err("epsilon_r must be finite and >= 1.0".to_owned());
        }
        if !self.use_pec_sheets && self.metal_thickness_cells == 0 {
            return Err(
                "metal_thickness_cells must be >= 1 when use_pec_sheets is false".to_owned(),
            );
        }
        let _ = self.expected_analytics()?;
        Ok(())
    }
}

/// Extracted passband summary for a coupled microstrip differential pair.
#[derive(Clone, Debug)]
pub struct CoupledExtractionSummary {
    pub z0_even_ohms: Option<f64>,
    pub z0_odd_ohms: Option<f64>,
    pub z_diff_ohms: Option<f64>,
    pub z_common_ohms: Option<f64>,
    pub coupling_k: Option<f64>,
    pub eps_eff_even: Option<f64>,
    pub eps_eff_odd: Option<f64>,
    pub modal_velocity_skew: Option<f64>,
    pub balance_ratio: Option<f64>,
    pub victim_peak_ratio: Option<f64>,
    pub even_net: Option<TwoPortNetworkResult>,
    pub odd_net: Option<TwoPortNetworkResult>,
}

/// Edge-coupled differential microstrip scenario with live modal impedance, coupling, and
/// permittivity curves compared against Kirschning & Jansen (1984).
pub struct CoupledMicrostripScenario {
    spec: CoupledMicrostripSpec,
    expected: CoupledMicrostripAnalytics,
    port_a1: PortProbe,
    port_b1: PortProbe,
    port_a2: PortProbe,
    port_b2: PortProbe,
    dt: f64,
    f_max_hz: f64,
    pulse: Vec<f32>,
}

impl CoupledMicrostripScenario {
    pub fn build(
        ctx: gpu_common::GpuContext,
        spec: CoupledMicrostripSpec,
    ) -> Result<(Simulation, Self), String> {
        let device = ctx.device.clone();
        spec.validate()?;
        let expected = spec.expected_analytics()?;
        let size = spec.grid_size();
        let mut setup = Setup::new(device.clone(), size);
        setup
            .grid
            .init_uniform_empty(Vector3::new(spec.cell_size_m, spec.cell_size_m, spec.cell_size_m));
        setup.grid.pml = PmlConfig {
            thickness: Vector3::new(
                PmlFaceThickness::uniform(spec.pml_x_cells),
                PmlFaceThickness::uniform(spec.pml_y_cells),
                PmlFaceThickness::uniform(spec.pml_z_cells),
            ),
            epsilon_r_eff: (0.5 * (spec.epsilon_r + 1.0)).max(1.0),
            ..PmlConfig::default()
        };

        let sub_z = spec.substrate_z_range();
        let gnd_z = spec.ground_z_range();
        let tr_z = spec.trace_z_range();
        let (tr_a_y, tr_b_y) = spec.trace_y_ranges();

        setup
            .grid
            .epsilon_r
            .cpu
            .slice_mut(s![sub_z.clone(), .., ..])
            .fill(spec.epsilon_r);

        if spec.use_pec_sheets {
            setup.add_pec_sheet(PecSheet::xy(sub_z.start, 0..size.x, 0..size.y))?;
            setup.add_pec_sheet(PecSheet::xy(sub_z.end, 0..size.x, tr_a_y.clone()))?;
            setup.add_pec_sheet(PecSheet::xy(sub_z.end, 0..size.x, tr_b_y.clone()))?;
        } else {
            setup
                .grid
                .sigma_k
                .cpu
                .slice_mut(s![gnd_z.clone(), .., ..])
                .fill(spec.conductor_sigma);
            setup
                .grid
                .sigma_k
                .cpu
                .slice_mut(s![tr_z.clone(), tr_a_y.clone(), ..])
                .fill(spec.conductor_sigma);
            setup
                .grid
                .sigma_k
                .cpu
                .slice_mut(s![tr_z.clone(), tr_b_y.clone(), ..])
                .fill(spec.conductor_sigma);
        }

        // Source 0 on Trace A, Source 1 on Trace B (used for Odd/Even modes; kept 0 in SingleEndedModal).
        let mut src_a = GpuCurrentSource::new(device.clone(), Some("trace_a_launch"));
        src_a.cpu = CurrentSource {
            offset: Vector3::new(
                spec.source_x() as u32,
                tr_a_y.start as u32,
                sub_z.start as u32,
            ),
            size: Vector3::new(
                1,
                (spec.trace_width_cells + 1) as u32,
                spec.substrate_height_cells as u32,
            ),
            direction: Axis3D::Z,
            value: 1.0,
        };
        setup.sources.push(src_a);

        let mut src_b = GpuCurrentSource::new(device.clone(), Some("trace_b_launch"));
        src_b.cpu = CurrentSource {
            offset: Vector3::new(
                spec.source_x() as u32,
                tr_b_y.start as u32,
                sub_z.start as u32,
            ),
            size: Vector3::new(
                1,
                (spec.trace_width_cells + 1) as u32,
                spec.substrate_height_cells as u32,
            ),
            direction: Axis3D::Z,
            value: 0.0,
        };
        setup.sources.push(src_b);

        let mut sim = Simulation::new_baked(ctx, setup);
        let dt = sim.setup().grid.dt as f64;
        let f_max_hz = spec.quasi_static_fmax_hz();
        let loop_y = spec.safe_loop_margin_y();

        let make_port = |sim: &mut Simulation,
                         label: &str,
                         x_idx: usize,
                         y_range: Range<usize>|
         -> Result<PortProbe, String> {
            let mut ps = MicrostripPortSpec::new(label, x_idx, y_range, sub_z.clone(), tr_z.end);
            ps.loop_margin_y = loop_y;
            ps.loop_margin_z = spec.loop_margin_z;
            sim.add_microstrip_port(&ps)
        };

        let port_a1 = make_port(&mut sim, "A1", spec.port1_x(), tr_a_y.clone())?;
        let port_b1 = make_port(&mut sim, "B1", spec.port1_x(), tr_b_y.clone())?;
        let port_a2 = make_port(&mut sim, "A2", spec.port2_x(), tr_a_y)?;
        let port_b2 = make_port(&mut sim, "B2", spec.port2_x(), tr_b_y)?;

        // Size the pulse array to cover the full 10*sigma_t smooth Gaussian pulse without truncation.
        // A DC-coupled Gaussian concentrates spectral energy in the quasi-static band where static
        // Kirschning & Jansen (1984) formulas are most accurate.
        let sigma_t = (2.0 * 10.0_f64.ln()).sqrt() / (2.0 * std::f64::consts::PI * f_max_hz);
        let pulse_steps = ((10.0 * sigma_t / dt).ceil() as usize).max(260);
        let pulse = recommended_gaussian_pulse(dt, f_max_hz, pulse_steps, 1.0, 20.0, 5.0);

        Ok((
            sim,
            Self {
                spec,
                expected,
                port_a1,
                port_b1,
                port_a2,
                port_b2,
                dt,
                f_max_hz,
                pulse,
            },
        ))
    }

    pub fn spec(&self) -> &CoupledMicrostripSpec {
        &self.spec
    }

    pub fn expected(&self) -> &CoupledMicrostripAnalytics {
        &self.expected
    }

    /// Builds the `(2, total_steps)` waveform matrix for Sources A and B.
    pub fn waveform_matrix(&self, total_steps: usize) -> Array2<f32> {
        let mut wf = Array2::<f32>::zeros((2, total_steps));
        for step in 0..total_steps {
            wf[[0, step]] = self.source_sample(step, 0);
            wf[[1, step]] = self.source_sample(step, 1);
        }
        wf
    }

    fn valid_bin(net: &TwoPortNetworkResult, k: usize, peak_v1: f64) -> bool {
        peak_v1 > 1e-12
            && net.v1_f[k].norm() >= 0.05 * peak_v1
            && net.z0_port1[k].re.is_finite()
            && net.eps_eff[k].is_finite()
            && net.eps_eff[k] > 0.5
    }

    fn peak_v1_mag(net: &TwoPortNetworkResult) -> f64 {
        net.v1_f.iter().fold(0.0_f64, |acc, c| acc.max(c.norm()))
    }

    fn passband_indices(&self, net: &TwoPortNetworkResult) -> Vec<usize> {
        let f_lo = 0.03 * self.f_max_hz;
        let f_hi = 0.12 * self.f_max_hz;
        let peak = Self::peak_v1_mag(net);
        net.freqs_hz
            .iter()
            .enumerate()
            .filter(|&(k, &f)| f >= f_lo && f <= f_hi && Self::valid_bin(net, k, peak))
            .map(|(k, _)| k)
            .collect()
    }

    /// Extracts modal networks and passband medians (`Z0e`, `Z0o`, `Z_diff`, `Z_comm`, `k`,
    /// `eps_eff_e`, `eps_eff_o`, velocity skew, and mode-balance symmetry) from `raw_probes`.
    pub fn extract_summary(
        &self,
        raw_probes: &Array2<f32>,
        dt: f64,
        min_nfft: usize,
    ) -> CoupledExtractionSummary {
        let (va1, ia1) = self.port_a1.extract_vi(raw_probes);
        let (vb1, ib1) = self.port_b1.extract_vi(raw_probes);
        let (va2, ia2) = self.port_a2.extract_vi(raw_probes);
        let (vb2, ib2) = self.port_b2.extract_vi(raw_probes);

        let add = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
        };
        let sub = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
        };

        let v_even1 = add(&va1, &vb1);
        let i_even1 = add(&ia1, &ib1);
        let v_even2 = add(&va2, &vb2);
        let i_even2 = add(&ia2, &ib2);

        let v_odd1 = sub(&va1, &vb1);
        let i_odd1 = sub(&ia1, &ib1);
        let v_odd2 = sub(&va2, &vb2);
        let i_odd2 = sub(&ia2, &ib2);

        let peak_va1 = va1.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let peak_vb1 = vb1.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let rms_even = (v_even1.iter().map(|v| v * v).sum::<f64>() / (v_even1.len().max(1) as f64)).sqrt();
        let rms_odd = (v_odd1.iter().map(|v| v * v).sum::<f64>() / (v_odd1.len().max(1) as f64)).sqrt();

        let (even_net, odd_net, balance_ratio, victim_peak_ratio) = match self.spec.excitation_mode {
            CoupledExcitationMode::SingleEndedModal => {
                let even = extract_two_port_network(
                    &v_even1,
                    &i_even1,
                    &v_even2,
                    &i_even2,
                    dt,
                    self.spec.port_separation_m(),
                    Some(self.expected.z0_even_ohms),
                    1,
                    min_nfft,
                );
                let odd = extract_two_port_network(
                    &v_odd1,
                    &i_odd1,
                    &v_odd2,
                    &i_odd2,
                    dt,
                    self.spec.port_separation_m(),
                    Some(self.expected.z0_odd_ohms),
                    1,
                    min_nfft,
                );
                let victim = (peak_va1 > 1e-12).then_some(peak_vb1 / peak_va1);
                (Some(even), Some(odd), None, victim)
            }
            CoupledExcitationMode::OddDifferential => {
                let odd = extract_two_port_network(
                    &v_odd1,
                    &i_odd1,
                    &v_odd2,
                    &i_odd2,
                    dt,
                    self.spec.port_separation_m(),
                    Some(self.expected.z0_odd_ohms),
                    1,
                    min_nfft,
                );
                let bal = (rms_odd > 1e-12).then_some(rms_even / rms_odd);
                (None, Some(odd), bal, None)
            }
            CoupledExcitationMode::EvenCommon => {
                let even = extract_two_port_network(
                    &v_even1,
                    &i_even1,
                    &v_even2,
                    &i_even2,
                    dt,
                    self.spec.port_separation_m(),
                    Some(self.expected.z0_even_ohms),
                    1,
                    min_nfft,
                );
                let bal = (rms_even > 1e-12).then_some(rms_odd / rms_even);
                (Some(even), None, bal, None)
            }
        };

        let z0_even_ohms = even_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.z0_port1[k].re).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });
        let eps_eff_even = even_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.eps_eff[k]).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });

        let z0_odd_ohms = odd_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.z0_port1[k].re).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });
        let eps_eff_odd = odd_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.eps_eff[k]).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });

        let z_diff_ohms = z0_odd_ohms.map(|zo| 2.0 * zo);
        let z_common_ohms = z0_even_ohms.map(|ze| 0.5 * ze);
        let coupling_k = match (z0_even_ohms, z0_odd_ohms) {
            (Some(ze), Some(zo)) if (ze + zo).abs() > 1e-9 => Some((ze - zo) / (ze + zo)),
            _ => None,
        };
        let modal_velocity_skew = match (eps_eff_even, eps_eff_odd) {
            (Some(ee), Some(eo)) if ee > 0.0 && eo > 0.0 => Some((ee / eo).sqrt() - 1.0),
            _ => None,
        };

        CoupledExtractionSummary {
            z0_even_ohms,
            z0_odd_ohms,
            z_diff_ohms,
            z_common_ohms,
            coupling_k,
            eps_eff_even,
            eps_eff_odd,
            modal_velocity_skew,
            balance_ratio,
            victim_peak_ratio,
            even_net,
            odd_net,
        }
    }
}

impl Scenario for CoupledMicrostripScenario {
    fn title(&self) -> String {
        format!("Differential Pair: {}", self.spec.label)
    }

    fn description(&self) -> &'static str {
        "Edge-coupled differential microstrip pair validating Z0e, Z0o, Z_diff, Z_comm, coupling coefficient k, and modal eps_eff against Kirschning & Jansen (1984)."
    }

    fn suggested_z_slice(&self) -> usize {
        let sub = self.spec.substrate_z_range();
        (sub.start + sub.end) / 2
    }

    fn recommended_steps(&self) -> usize {
        self.stop_condition(self.dt).max_steps(self.dt)
    }

    fn stop_condition(&self, dt: f64) -> StopCondition {
        // Run for the full excitation pulse duration plus `max_reflections` round-trip transits
        // of the slower even mode along the full source-to-CPML line length.
        let pulse_duration_s = (self.pulse.len() as f64) * dt;
        StopCondition::reflections(
            self.spec.line_length_m(),
            self.expected.eps_eff_even,
            self.spec.max_reflections,
            pulse_duration_s,
        )
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let base = self.pulse.get(step).copied().unwrap_or(0.0);
        match (self.spec.excitation_mode, source_idx) {
            (CoupledExcitationMode::SingleEndedModal, 0) => base,
            (CoupledExcitationMode::SingleEndedModal, _) => 0.0,
            (CoupledExcitationMode::OddDifferential, 0) => base,
            (CoupledExcitationMode::OddDifferential, 1) => -base,
            (CoupledExcitationMode::EvenCommon, 0 | 1) => base,
            _ => 0.0,
        }
    }

    fn evaluate(&self, raw_probes: &Array2<f32>, dt: f64) -> ScenarioReport {
        let n = raw_probes.nrows();
        let size = self.spec.grid_size();
        let exp = &self.expected;

        let info = vec![
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new("Excitation", self.spec.excitation_mode.label().to_owned()),
            InfoRow::new(
                "Geometry",
                format!(
                    "W={:.2} mm, S={:.2} mm, h={:.2} mm (W/h={:.2}, S/h={:.2})",
                    self.spec.width_m() * 1e3,
                    self.spec.gap_m() * 1e3,
                    self.spec.height_m() * 1e3,
                    exp.width_over_height,
                    exp.gap_over_height,
                ),
            ),
            InfoRow::new("Substrate", format!("eps_r = {:.2}", self.spec.epsilon_r)),
            InfoRow::new(
                "KJ Expected Z",
                format!(
                    "Z0e={:.1} Ω, Z0o={:.1} Ω, Zdiff={:.1} Ω, Zcomm={:.1} Ω",
                    exp.z0_even_ohms, exp.z0_odd_ohms, exp.z_diff_ohms, exp.z_common_ohms
                ),
            ),
            InfoRow::new(
                "KJ Expected k & eps",
                format!(
                    "k={:.3} ({:.1} dB), eps_e={:.3}, eps_o={:.3}, skew={:+.2}%",
                    exp.coupling_k,
                    exp.coupling_db,
                    exp.eps_eff_even,
                    exp.eps_eff_odd,
                    exp.modal_velocity_skew * 100.0,
                ),
            ),
        ];

        let (va1, _) = self.port_a1.extract_vi(raw_probes);
        let (vb1, _) = self.port_b1.extract_vi(raw_probes);
        let (va2, _) = self.port_a2.extract_vi(raw_probes);
        let (vb2, _) = self.port_b2.extract_vi(raw_probes);

        let to_pts = |arr: &[f64]| -> Vec<[f64; 2]> {
            arr.iter()
                .enumerate()
                .map(|(k, &v)| [(k as f64) * dt * 1e9, v])
                .collect()
        };

        let mut plots = vec![PlotData {
            title: "Port Voltages V(t)".to_owned(),
            x_label: "Time (ns)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V_A1 (port 1)", to_pts(&va1)),
                PlotSeries::solid("V_B1 (port 1)", to_pts(&vb1)),
                PlotSeries::dashed("V_A2 (port 2)", to_pts(&va2)),
                PlotSeries::dashed("V_B2 (port 2)", to_pts(&vb2)),
            ],
        }];

        if n < 180 {
            return ScenarioReport {
                summary: format!(
                    "Collecting coupled-line waveforms ({n}/{} steps)...",
                    self.recommended_steps()
                ),
                info,
                metrics: vec![
                    MetricCheck::pending("Z_diff (2*Z0o)", format!("{:.1} Ω", exp.z_diff_ohms)),
                    MetricCheck::pending("Z0e (even)", format!("{:.1} Ω", exp.z0_even_ohms)),
                    MetricCheck::pending("Coupling k", format!("{:.3}", exp.coupling_k)),
                ],
                plots,
            };
        }

        let summary = self.extract_summary(raw_probes, dt, 4096);
        let mut metrics = Vec::new();
        let z_tol = 0.08; // 8% tolerance vs static Kirschning-Jansen on coarse FDTD mesh
        let eps_tol = 0.12; // 12% tolerance accounting for finite-frequency FR-4 dispersion vs static KJ

        if let Some(ze) = summary.z0_even_ohms {
            let err = (ze - exp.z0_even_ohms).abs() / exp.z0_even_ohms;
            metrics.push(MetricCheck::evaluated(
                "Z0e (even)",
                format!("{ze:.2} Ω"),
                format!("{:.2} Ω", exp.z0_even_ohms),
                format!("{:.2}%", err * 100.0),
                err < z_tol,
            ));
        }
        if let Some(zo) = summary.z0_odd_ohms {
            let err = (zo - exp.z0_odd_ohms).abs() / exp.z0_odd_ohms;
            metrics.push(MetricCheck::evaluated(
                "Z0o (odd)",
                format!("{zo:.2} Ω"),
                format!("{:.2} Ω", exp.z0_odd_ohms),
                format!("{:.2}%", err * 100.0),
                err < z_tol,
            ));
        }
        if let Some(zd) = summary.z_diff_ohms {
            let err = (zd - exp.z_diff_ohms).abs() / exp.z_diff_ohms;
            metrics.push(MetricCheck::evaluated(
                "Z_diff (2*Z0o)",
                format!("{zd:.2} Ω"),
                format!("{:.2} Ω", exp.z_diff_ohms),
                format!("{:.2}%", err * 100.0),
                err < z_tol,
            ));
        }
        if let Some(zc) = summary.z_common_ohms {
            let err = (zc - exp.z_common_ohms).abs() / exp.z_common_ohms;
            metrics.push(MetricCheck::evaluated(
                "Z_comm (Z0e/2)",
                format!("{zc:.2} Ω"),
                format!("{:.2} Ω", exp.z_common_ohms),
                format!("{:.2}%", err * 100.0),
                err < z_tol,
            ));
        }
        if let Some(k_meas) = summary.coupling_k {
            let abs_err = (k_meas - exp.coupling_k).abs();
            let k_tol = (0.20 * exp.coupling_k).max(0.025);
            metrics.push(MetricCheck::evaluated(
                "Coupling k",
                format!("{k_meas:.4} ({:.1} dB)", 20.0 * k_meas.abs().max(1e-12).log10()),
                format!("{:.4} ({:.1} dB)", exp.coupling_k, exp.coupling_db),
                format!("{:+.4}", k_meas - exp.coupling_k),
                k_meas > 0.0 && abs_err < k_tol,
            ));
        }
        if let Some(ee) = summary.eps_eff_even {
            let err = (ee - exp.eps_eff_even).abs() / exp.eps_eff_even;
            metrics.push(MetricCheck::evaluated(
                "eps_eff (even)",
                format!("{ee:.3}"),
                format!("{:.3}", exp.eps_eff_even),
                format!("{:.2}%", err * 100.0),
                err < eps_tol,
            ));
        }
        if let Some(eo) = summary.eps_eff_odd {
            let err = (eo - exp.eps_eff_odd).abs() / exp.eps_eff_odd;
            metrics.push(MetricCheck::evaluated(
                "eps_eff (odd)",
                format!("{eo:.3}"),
                format!("{:.3}", exp.eps_eff_odd),
                format!("{:.2}%", err * 100.0),
                err < eps_tol,
            ));
        }
        if let (Some(ee), Some(eo), Some(skew)) = (
            summary.eps_eff_even,
            summary.eps_eff_odd,
            summary.modal_velocity_skew,
        ) && self.spec.epsilon_r > 1.05
        {
            metrics.push(MetricCheck::evaluated(
                "Modal skew (vp_o > vp_e)",
                format!("{:+.2}% (eo={eo:.2} < ee={ee:.2})", skew * 100.0),
                format!("{:+.2}% (> 0)", exp.modal_velocity_skew * 100.0),
                format!("{:+.2}%", (skew - exp.modal_velocity_skew) * 100.0),
                eo < ee && skew > 0.0,
            ));
        }
        if let Some(bal) = summary.balance_ratio {
            metrics.push(MetricCheck::evaluated(
                "Mode Balance",
                format!("{bal:.2e}"),
                "< 1e-3".to_owned(),
                if bal < 1e-3 { "exact" } else { "asymmetric" }.to_owned(),
                bal < 1e-3,
            ));
        }

        // Frequency-domain plots across the valid passband
        let f_lo = 0.05 * self.f_max_hz;
        let f_hi = 0.70 * self.f_max_hz;
        let mut z_series = Vec::new();
        let mut k_series = Vec::new();
        let mut eps_series = Vec::new();

        if let Some(even) = &summary.even_net {
            let peak_e = Self::peak_v1_mag(even);
            let pts_ze: Vec<[f64; 2]> = even
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && Self::valid_bin(even, k, peak_e))
                .map(|(k, &f)| [f * 1e-9, even.z0_port1[k].re])
                .collect();
            let pts_ee: Vec<[f64; 2]> = even
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && Self::valid_bin(even, k, peak_e))
                .map(|(k, &f)| [f * 1e-9, even.eps_eff[k]])
                .collect();
            if !pts_ze.is_empty() {
                let x0 = pts_ze[0][0];
                let x1 = pts_ze[pts_ze.len() - 1][0];
                z_series.push(PlotSeries::solid("FDTD Z0e(f)", pts_ze));
                z_series.push(PlotSeries::dashed(
                    "KJ Z0e",
                    vec![[x0, exp.z0_even_ohms], [x1, exp.z0_even_ohms]],
                ));
            }
            if !pts_ee.is_empty() {
                let x0 = pts_ee[0][0];
                let x1 = pts_ee[pts_ee.len() - 1][0];
                eps_series.push(PlotSeries::solid("FDTD eps_eff_e(f)", pts_ee));
                eps_series.push(PlotSeries::dashed(
                    "KJ eps_eff_e",
                    vec![[x0, exp.eps_eff_even], [x1, exp.eps_eff_even]],
                ));
            }
        }

        if let Some(odd) = &summary.odd_net {
            let peak_o = Self::peak_v1_mag(odd);
            let pts_zo: Vec<[f64; 2]> = odd
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && Self::valid_bin(odd, k, peak_o))
                .map(|(k, &f)| [f * 1e-9, odd.z0_port1[k].re])
                .collect();
            let pts_zd: Vec<[f64; 2]> = pts_zo.iter().map(|&[f, z]| [f, 2.0 * z]).collect();
            let pts_eo: Vec<[f64; 2]> = odd
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && Self::valid_bin(odd, k, peak_o))
                .map(|(k, &f)| [f * 1e-9, odd.eps_eff[k]])
                .collect();
            if !pts_zo.is_empty() {
                let x0 = pts_zo[0][0];
                let x1 = pts_zo[pts_zo.len() - 1][0];
                z_series.push(PlotSeries::solid("FDTD Z0o(f)", pts_zo));
                z_series.push(PlotSeries::dashed(
                    "KJ Z0o",
                    vec![[x0, exp.z0_odd_ohms], [x1, exp.z0_odd_ohms]],
                ));
                z_series.push(PlotSeries::solid("FDTD Z_diff(f)", pts_zd));
                z_series.push(PlotSeries::dashed(
                    "KJ Z_diff",
                    vec![[x0, exp.z_diff_ohms], [x1, exp.z_diff_ohms]],
                ));
            }
            if !pts_eo.is_empty() {
                let x0 = pts_eo[0][0];
                let x1 = pts_eo[pts_eo.len() - 1][0];
                eps_series.push(PlotSeries::solid("FDTD eps_eff_o(f)", pts_eo));
                eps_series.push(PlotSeries::dashed(
                    "KJ eps_eff_o",
                    vec![[x0, exp.eps_eff_odd], [x1, exp.eps_eff_odd]],
                ));
            }
        }

        if let (Some(even), Some(odd)) = (&summary.even_net, &summary.odd_net) {
            let peak_e = Self::peak_v1_mag(even);
            let peak_o = Self::peak_v1_mag(odd);
            let pts_k: Vec<[f64; 2]> = even
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| {
                    f >= f_lo
                        && f <= f_hi
                        && Self::valid_bin(even, k, peak_e)
                        && Self::valid_bin(odd, k, peak_o)
                })
                .filter_map(|(k, &f)| {
                    let ze = even.z0_port1[k].re;
                    let zo = odd.z0_port1[k].re;
                    ((ze + zo).abs() > 1e-6).then_some([f * 1e-9, (ze - zo) / (ze + zo)])
                })
                .collect();
            if !pts_k.is_empty() {
                let x0 = pts_k[0][0];
                let x1 = pts_k[pts_k.len() - 1][0];
                k_series.push(PlotSeries::solid("FDTD k(f)", pts_k));
                k_series.push(PlotSeries::dashed(
                    "KJ k",
                    vec![[x0, exp.coupling_k], [x1, exp.coupling_k]],
                ));
            }
        }

        if !z_series.is_empty() {
            plots.push(PlotData {
                title: "Modal & Diff Impedance Z(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Impedance (Ω)".to_owned(),
                series: z_series,
            });
        }
        if !k_series.is_empty() {
            plots.push(PlotData {
                title: "Coupling Coefficient k(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Coupling k".to_owned(),
                series: k_series,
            });
        }
        if !eps_series.is_empty() {
            plots.push(PlotData {
                title: "Modal Effective Permittivity".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "eps_eff".to_owned(),
                series: eps_series,
            });
        }

        let summary_text = match (
            summary.z0_even_ohms,
            summary.z0_odd_ohms,
            summary.coupling_k,
        ) {
            (Some(ze), Some(zo), Some(k)) => format!(
                "Z0e={ze:.1} Ω (KJ {:.1}), Z0o={zo:.1} Ω (KJ {:.1}), Zdiff={:.1} Ω, k={k:.3} (KJ {:.3})",
                exp.z0_even_ohms,
                exp.z0_odd_ohms,
                2.0 * zo,
                exp.coupling_k,
            ),
            (None, Some(zo), _) => format!(
                "Pure odd mode: Z0o={zo:.1} Ω (KJ {:.1}), Zdiff={:.1} Ω (KJ {:.1})",
                exp.z0_odd_ohms,
                2.0 * zo,
                exp.z_diff_ohms,
            ),
            (Some(ze), None, _) => format!(
                "Pure even mode: Z0e={ze:.1} Ω (KJ {:.1}), Zcomm={:.1} Ω (KJ {:.1})",
                exp.z0_even_ohms,
                0.5 * ze,
                exp.z_common_ohms,
            ),
            _ => "Awaiting sufficient spectral energy in passband...".to_owned(),
        };

        ScenarioReport {
            summary: summary_text,
            info,
            metrics,
            plots,
        }
    }
}
