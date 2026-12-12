//! Uniform Linear Phased Array (ULA) antenna validation scenarios (Balanis 4e Ch. 6; Mailloux 2e).
//!
//! Ported from `engine/ec_fdtd_py/examples/demo_phased_array.py` into the unified `ec_fdtd_scenarios`
//! catalog so all 5 canonical phased-array benchmarks run in both headless Rust E2E tests and the
//! interactive `workbench_app` (`page_tests`) workbench (desktop and browser WebGPU).

use std::{f64::consts::PI, sync::Mutex};

use cgmath::Vector3;
use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, NtffProbeHandle, NtffProbeSpec,
    cpml::{PmlConfig, PmlFaceThickness},
    field_component::FieldComponent,
    probes::{ProbeHandle, ProbeSample, ProbeSpec},
    runner::{DiscreteScene, SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};
use ndarray::Array2;

use crate::{
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{
        InfoRow, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D,
    },
    rf_math::{C0_SI, Complex64},
};

pub const DEFAULT_FREQ_HZ: f64 = 10.0e9;
pub const DEFAULT_CELLS_PER_LAMBDA: usize = 20;
pub const DEFAULT_PML_XY: usize = 10;
pub const DEFAULT_PML_Z: usize = 8;
pub const DEFAULT_ARC_RADIUS_CELLS: usize = 72; // 3.6 * lambda_0
pub const DEFAULT_NUM_PROBES: usize = 37; // -90 deg to +90 deg in 5 deg increments
pub const DIPOLE_LEN_CELLS: usize = 2;
pub const RAMP_CYCLES: f64 = 2.0;
pub const TOTAL_CYCLES: f64 = 12.0;
pub const STEADY_CYCLES: f64 = 4.0;
const PATTERN_FLOOR_DB: f64 = -40.0;
const ARRAY_SPHERE_N_THETA: usize = 49;
const ARRAY_SPHERE_N_PHI: usize = 97;

/// Amplitude taper preset for editing in the visualiser UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayTaper {
    Uniform,
    Binomial,
}

/// Editable specification for a Uniform Linear Phased Array (ULA) in free space.
#[derive(Clone, Debug, PartialEq)]
pub struct PhasedArraySpec {
    pub label: String,
    pub reference: String,
    pub freq_hz: f64,
    pub cells_per_lambda: usize,
    pub num_elements: usize,
    pub spacing_wavelengths: f64,
    pub taper: ArrayTaper,
    pub steer_deg: f64,
    pub arc_radius_cells: usize,
    pub num_probes: usize,
    pub expected_main_deg: f64,
    pub expected_hpbw_deg: Option<f64>,
    pub expected_grating_deg: Option<f64>,
    pub expected_sll_db_max: Option<f64>,
    pub expected_fbr_db_min: Option<f64>,
}

impl PhasedArraySpec {
    /// 4-element uniform broadside ULA, `d = lambda/2`, `beta = 0 deg` (Balanis 4e Ch. 6.3.1).
    pub fn broadside() -> Self {
        Self {
            label: "4-Element Broadside ULA (d = λ/2, β = 0°)".to_owned(),
            reference: "Balanis 4e Ch. 6.3.1 (Uniform Broadside Array)".to_owned(),
            freq_hz: DEFAULT_FREQ_HZ,
            cells_per_lambda: DEFAULT_CELLS_PER_LAMBDA,
            num_elements: 4,
            spacing_wavelengths: 0.5,
            taper: ArrayTaper::Uniform,
            steer_deg: 0.0,
            arc_radius_cells: DEFAULT_ARC_RADIUS_CELLS,
            num_probes: DEFAULT_NUM_PROBES,
            expected_main_deg: 0.0,
            expected_hpbw_deg: Some(26.3),
            expected_grating_deg: None,
            expected_sll_db_max: None,
            expected_fbr_db_min: None,
        }
    }

    /// 4-element steered ULA, `d = lambda/2`, `theta_0 = +30 deg` (Balanis 4e Ch. 6.3.3).
    pub fn steered30() -> Self {
        Self {
            label: "4-Element Steered ULA (d = λ/2, θ₀ = +30°)".to_owned(),
            reference: "Balanis 4e Ch. 6.3.3 (Phased Scanning Array)".to_owned(),
            freq_hz: DEFAULT_FREQ_HZ,
            cells_per_lambda: DEFAULT_CELLS_PER_LAMBDA,
            num_elements: 4,
            spacing_wavelengths: 0.5,
            taper: ArrayTaper::Uniform,
            steer_deg: 30.0,
            arc_radius_cells: DEFAULT_ARC_RADIUS_CELLS,
            num_probes: DEFAULT_NUM_PROBES,
            expected_main_deg: 30.0,
            expected_hpbw_deg: Some(30.6),
            expected_grating_deg: None,
            expected_sll_db_max: None,
            expected_fbr_db_min: None,
        }
    }

    /// 4-element ordinary end-fire ULA, `d = lambda/4`, `theta_0 = +90 deg` (Balanis 4e Ch. 6.3.2).
    pub fn endfire() -> Self {
        Self {
            label: "4-Element Ordinary End-Fire ULA (d = λ/4, θ₀ = +90°)".to_owned(),
            reference: "Balanis 4e Ch. 6.3.2 (Unidirectional End-Fire Array)".to_owned(),
            freq_hz: DEFAULT_FREQ_HZ,
            cells_per_lambda: DEFAULT_CELLS_PER_LAMBDA,
            num_elements: 4,
            spacing_wavelengths: 0.25,
            taper: ArrayTaper::Uniform,
            steer_deg: 90.0,
            arc_radius_cells: DEFAULT_ARC_RADIUS_CELLS,
            num_probes: DEFAULT_NUM_PROBES,
            expected_main_deg: 90.0,
            expected_hpbw_deg: None,
            expected_grating_deg: None,
            expected_sll_db_max: None,
            expected_fbr_db_min: Some(15.0),
        }
    }

    /// 4-element binomial broadside array, `d = lambda/2`, weights `[1, 3, 3, 1]` (Balanis 6.8.2).
    pub fn binomial() -> Self {
        Self {
            label: "4-Element Binomial Array (d = λ/2, w = [1,3,3,1])".to_owned(),
            reference: "Balanis 4e Ch. 6.8.2 (Binomial Zero-Sidelobe Array)".to_owned(),
            freq_hz: DEFAULT_FREQ_HZ,
            cells_per_lambda: DEFAULT_CELLS_PER_LAMBDA,
            num_elements: 4,
            spacing_wavelengths: 0.5,
            taper: ArrayTaper::Binomial,
            steer_deg: 0.0,
            arc_radius_cells: DEFAULT_ARC_RADIUS_CELLS,
            num_probes: DEFAULT_NUM_PROBES,
            expected_main_deg: 0.0,
            expected_hpbw_deg: Some(34.9),
            expected_grating_deg: None,
            expected_sll_db_max: Some(-16.0),
            expected_fbr_db_min: None,
        }
    }

    /// 3-element sparse array with grating lobe, `d = lambda`, `theta_0 = +20 deg` (Mailloux 1.3).
    pub fn grating_lobe() -> Self {
        let grating_deg = (20.0_f64.to_radians().sin() - 1.0).asin().to_degrees();
        Self {
            label: "3-Element Sparse Array w/ Grating Lobe (d = λ, θ₀ = +20°)".to_owned(),
            reference: "Balanis 4e Ch. 6.3.3 / Mailloux Ch. 1.3 (Grating Lobe Condition)".to_owned(),
            freq_hz: DEFAULT_FREQ_HZ,
            cells_per_lambda: DEFAULT_CELLS_PER_LAMBDA,
            num_elements: 3,
            spacing_wavelengths: 1.0,
            taper: ArrayTaper::Uniform,
            steer_deg: 20.0,
            arc_radius_cells: DEFAULT_ARC_RADIUS_CELLS,
            num_probes: DEFAULT_NUM_PROBES,
            expected_main_deg: 20.0,
            expected_hpbw_deg: None,
            expected_grating_deg: Some(grating_deg),
            expected_sll_db_max: None,
            expected_fbr_db_min: None,
        }
    }

    pub fn wavelength_m(&self) -> f64 {
        C0_SI / self.freq_hz
    }

    pub fn dx_m(&self) -> f64 {
        self.wavelength_m() / (self.cells_per_lambda as f64)
    }

    pub fn spacing_cells(&self) -> usize {
        (self.spacing_wavelengths * (self.cells_per_lambda as f64))
            .round()
            .max(1.0) as usize
    }

    /// Progressive phase shift `beta = -k * d * sin(theta_0)` (Balanis Ch. 6.3.3).
    pub fn progressive_phase_rad(&self) -> f64 {
        -2.0 * PI * self.spacing_wavelengths * self.steer_deg.to_radians().sin()
    }

    /// Element excitation weights (`Uniform` = all 1s, `Binomial` = Pascal's triangle row).
    pub fn weights(&self) -> Vec<f64> {
        let n = self.num_elements.max(1);
        match self.taper {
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

    pub fn validate(&self) -> Result<(), String> {
        if !self.freq_hz.is_finite() || self.freq_hz <= 0.0 {
            return Err("freq_hz must be finite and > 0".to_owned());
        }
        if self.cells_per_lambda < 8 {
            return Err("cells_per_lambda must be >= 8".to_owned());
        }
        if self.num_elements < 2 || self.num_elements > 16 {
            return Err("num_elements must be in 2..=16".to_owned());
        }
        if !self.spacing_wavelengths.is_finite() || self.spacing_wavelengths < 0.1 {
            return Err("spacing_wavelengths must be >= 0.1".to_owned());
        }
        if !self.steer_deg.is_finite() || self.steer_deg.abs() > 90.0 {
            return Err("steer_deg must be in [-90, +90]".to_owned());
        }
        if self.arc_radius_cells < 24 {
            return Err("arc_radius_cells must be >= 24".to_owned());
        }
        if self.num_probes < 7 {
            return Err("num_probes must be >= 7".to_owned());
        }
        Ok(())
    }

    pub fn grid_dims(&self) -> (Vector3<usize>, usize, usize, usize) {
        let x_array = DEFAULT_PML_XY + 22;
        let y_margin = 14usize;
        let span_half = ((self.num_elements.saturating_sub(1) * self.spacing_cells()) / 2) + 8;
        let half_y_span = self.arc_radius_cells.max(span_half);
        let y_center = DEFAULT_PML_XY + y_margin + half_y_span;
        let nx = x_array + self.arc_radius_cells + 16 + DEFAULT_PML_XY;
        let ny = 2 * y_center;
        let nz = 2 * DEFAULT_PML_Z + 12;
        (Vector3::new(nx, ny, nz), x_array, y_center, nz / 2)
    }
}

/// Discrete grid coordinates for the phased-array elements and H-plane probe arc.
#[derive(Clone, Debug)]
pub struct ArrayGeometry {
    pub element_xy: Vec<(usize, usize)>,
    pub probe_xy: Vec<(usize, usize)>,
    pub probe_angles_deg: Vec<f64>,
    pub probe_radii_m: Vec<f64>,
}

/// Normalized far-field Balanis Array Factor `|AF(theta)|` in dB.
pub fn analytical_array_factor_db(spec: &PhasedArraySpec, angles_deg: &[f64]) -> Vec<f64> {
    let k0 = 2.0 * PI / spec.wavelength_m();
    let d_m = (spec.spacing_cells() as f64) * spec.dx_m();
    let beta = spec.progressive_phase_rad();
    let weights = spec.weights();
    let n = weights.len();
    let center = 0.5 * ((n as f64) - 1.0);

    let af: Vec<f64> = angles_deg
        .iter()
        .map(|&ang| {
            let sin_t = ang.to_radians().sin();
            let mut sum = Complex64::ZERO;
            for (m, &w) in weights.iter().enumerate() {
                let c = (m as f64) - center;
                let phase = c * (k0 * d_m * sin_t + beta);
                sum += Complex64::from_polar(w, phase);
            }
            sum.norm_sqr().sqrt()
        })
        .collect();

    let peak = af.iter().copied().fold(1e-12_f64, f64::max);
    af.into_iter()
        .map(|v| (20.0_f64 * (v / peak).max(1e-12).log10()).max(PATTERN_FLOOR_DB))
        .collect()
}

/// Exact finite-distance 3D Hertzian-dipole H-plane superposition at the discrete probe coordinates.
pub fn exact_finite_distance_pattern_db(
    spec: &PhasedArraySpec,
    geom: &ArrayGeometry,
) -> Vec<f64> {
    let k0 = 2.0 * PI / spec.wavelength_m();
    let dx_m = spec.dx_m();
    let beta = spec.progressive_phase_rad();
    let weights = spec.weights();
    let center = 0.5 * ((weights.len() as f64) - 1.0);

    let exc: Vec<Complex64> = weights
        .iter()
        .enumerate()
        .map(|(m, &w)| Complex64::from_polar(w, ((m as f64) - center) * beta))
        .collect();

    let mut mag_comp = Vec::with_capacity(geom.probe_xy.len());
    for (p_idx, &(px, py)) in geom.probe_xy.iter().enumerate() {
        let mut field = Complex64::ZERO;
        for (m, &(ex, ey)) in geom.element_xy.iter().enumerate() {
            let dx = ((px as f64) - (ex as f64)) * dx_m;
            let dy = ((py as f64) - (ey as f64)) * dx_m;
            let r = dx.hypot(dy).max(1e-12);
            let kr = k0 * r;
            let radial =
                Complex64::new(1.0 / r - 1.0 / (k0 * k0 * r * r * r), -1.0 / (k0 * r * r));
            let green = radial * Complex64::cis(-kr);
            field += exc[m] * green;
        }
        mag_comp.push(field.norm_sqr().sqrt() * geom.probe_radii_m[p_idx]);
    }

    let peak = mag_comp.iter().copied().fold(1e-12_f64, f64::max);
    mag_comp
        .into_iter()
        .map(|v| (20.0_f64 * (v / peak).max(1e-12).log10()).max(PATTERN_FLOOR_DB))
        .collect()
}

/// Extracts steady-state Hann-windowed single-frequency DFT radiation pattern `|E_z(theta)|` in dB
/// from the per-probe histories.
pub fn extract_probe_pattern_db(
    histories: &[Vec<ProbeSample<f32>>],
    dt: f64,
    freq_hz: f64,
    geom: &ArrayGeometry,
) -> Option<Vec<f64>> {
    let n_probes = histories.len();
    if n_probes != geom.probe_radii_m.len() || n_probes == 0 {
        return None;
    }
    let n_samples = histories.iter().map(Vec::len).min().unwrap_or(0);
    let steps_per_cycle = (1.0 / freq_hz) / dt;
    let min_samples = ((1.5 * steps_per_cycle).round() as usize).max(16);
    if n_samples < min_samples {
        return None;
    }

    let win_len = (STEADY_CYCLES * steps_per_cycle).round() as usize;
    let use_len = n_samples.min(win_len).max(2);
    let start = n_samples - use_len;

    let mut carrier = Vec::with_capacity(use_len);
    let denom = (use_len - 1) as f64;
    for k in 0..use_len {
        let t = (k as f64) * dt;
        let hann = 0.5 * (1.0 - (2.0 * PI * (k as f64) / denom).cos());
        carrier.push(Complex64::from_polar(hann, -2.0 * PI * freq_hz * t));
    }

    let mut mag = Vec::with_capacity(n_probes);
    for (p, hist) in histories.iter().enumerate() {
        let mut phasor = Complex64::ZERO;
        for (k, &c) in carrier.iter().enumerate() {
            let v = hist[start + k].value as f64;
            phasor += Complex64::new(c.re * v, c.im * v);
        }
        mag.push(phasor.norm_sqr().sqrt() * geom.probe_radii_m[p]);
    }

    let peak = mag.iter().copied().fold(0.0_f64, f64::max);
    if peak <= 1e-12 {
        return None;
    }
    Some(
        mag.into_iter()
            .map(|v| (20.0_f64 * (v / peak).max(1e-12).log10()).max(PATTERN_FLOOR_DB))
            .collect(),
    )
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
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
    let den = (den_a * den_b).sqrt();
    if den <= 1e-30 { 0.0 } else { num / den }
}

fn quadratic_peak_angle(angles_deg: &[f64], pattern_db: &[f64], idx: usize) -> f64 {
    if idx == 0 || idx + 1 >= angles_deg.len() {
        return angles_deg[idx];
    }
    let y0 = pattern_db[idx - 1];
    let y1 = pattern_db[idx];
    let y2 = pattern_db[idx + 1];
    let denom = y0 - 2.0 * y1 + y2;
    if denom.abs() < 1e-12 {
        return angles_deg[idx];
    }
    let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
    let step = 0.5 * (angles_deg[idx + 1] - angles_deg[idx - 1]);
    angles_deg[idx] + delta * step
}

fn measure_hpbw(angles_deg: &[f64], pattern_db: &[f64], peak_idx: usize) -> Option<f64> {
    let target = -3.0;
    let mut left_deg = None;
    for i in (1..=peak_idx).rev() {
        if pattern_db[i] >= target && pattern_db[i - 1] < target {
            let frac = (target - pattern_db[i - 1]) / (pattern_db[i] - pattern_db[i - 1]);
            left_deg = Some(angles_deg[i - 1] + frac * (angles_deg[i] - angles_deg[i - 1]));
            break;
        }
    }
    let mut right_deg = None;
    for i in peak_idx..angles_deg.len().saturating_sub(1) {
        if pattern_db[i] >= target && pattern_db[i + 1] < target {
            let frac = (target - pattern_db[i]) / (pattern_db[i + 1] - pattern_db[i]);
            right_deg = Some(angles_deg[i] + frac * (angles_deg[i + 1] - angles_deg[i]));
            break;
        }
    }
    Some(right_deg? - left_deg?)
}

/// Live phased-array validation scenario.
pub struct PhasedArrayScenario {
    spec: PhasedArraySpec,
    geom: ArrayGeometry,
    sources: Vec<SourceHandle>,
    arc_probes: Vec<ProbeHandle>,
    ntff_probe: NtffProbeHandle,
    cached_sphere: Mutex<Option<FarFieldResult>>,
    z_mid: usize,
    total_steps: usize,
    waveforms: Array2<f32>,
}

impl PhasedArrayScenario {
    pub fn build(stream: GpuStream, spec: PhasedArraySpec) -> Result<(Simulation, Self), String> {
        spec.validate()?;
        let (size, x_array, y_center, z_mid) = spec.grid_dims();
        let dx_m = spec.dx_m();

        let mut setup =
            DiscreteScene::uniform(size, Vector3::new(dx_m as f32, dx_m as f32, dx_m as f32))?;
        setup.pml = PmlConfig {
            thickness: Vector3::new(
                PmlFaceThickness::uniform(DEFAULT_PML_XY),
                PmlFaceThickness::uniform(DEFAULT_PML_XY),
                PmlFaceThickness::uniform(DEFAULT_PML_Z),
            ),
            ..PmlConfig::uniform(DEFAULT_PML_XY)
        };

        let mut sim = setup.bake_simulation(stream)?;

        let z0 = z_mid - DIPOLE_LEN_CELLS / 2;
        let d_cells = spec.spacing_cells();
        let total_span = (spec.num_elements - 1) * d_cells;
        let y_start = y_center - total_span / 2;

        let mut element_xy = Vec::with_capacity(spec.num_elements);
        let mut sources = Vec::with_capacity(spec.num_elements);
        for m in 0..spec.num_elements {
            let ym = y_start + m * d_cells;
            element_xy.push((x_array, ym));
            let src = sim.add_source(SourceSpec::new(
                format!("elem_{m}"),
                Vector3::new(x_array as u32, ym as u32, z0 as u32),
                Vector3::new(1, 1, DIPOLE_LEN_CELLS as u32),
                Axis3D::Z,
                0.0,
            ))?;
            sources.push(src);
        }

        let mut probe_xy = Vec::with_capacity(spec.num_probes);
        let mut probe_angles_deg = Vec::with_capacity(spec.num_probes);
        let mut probe_radii_m = Vec::with_capacity(spec.num_probes);
        let mut arc_probes = Vec::with_capacity(spec.num_probes);
        let r_cells = spec.arc_radius_cells as f64;
        for idx in 0..spec.num_probes {
            let frac = (idx as f64) / ((spec.num_probes - 1) as f64);
            let nom_deg = -90.0 + 180.0 * frac;
            let rad = nom_deg.to_radians();
            let px = ((x_array as f64) + r_cells * rad.cos()).round() as usize;
            let py = ((y_center as f64) + r_cells * rad.sin()).round() as usize;
            probe_xy.push((px, py));
            probe_angles_deg.push(
                ((py as f64) - (y_center as f64))
                    .atan2((px as f64) - (x_array as f64))
                    .to_degrees(),
            );
            probe_radii_m.push(
                ((px as f64) - (x_array as f64)).hypot((py as f64) - (y_center as f64)) * dx_m,
            );
            let probe = sim.add_probe(ProbeSpec::point(
                format!("arc_{:+03}deg", nom_deg.round() as i32),
                FieldComponent::Voltage(Axis3D::Z),
                Vector3::new(px as u32, py as u32, z_mid as u32),
            ))?;
            arc_probes.push(probe);
        }

        let dt = sim.dt();
        let steps_per_cycle = (1.0 / spec.freq_hz) / dt;
        let total_steps = (TOTAL_CYCLES * steps_per_cycle).ceil() as usize;
        let t_ramp = RAMP_CYCLES / spec.freq_hz;
        let omega = 2.0 * PI * spec.freq_hz;
        let beta = spec.progressive_phase_rad();
        let weights = spec.weights();
        let w_max = weights.iter().copied().fold(1e-12_f64, f64::max);
        let center = 0.5 * ((spec.num_elements as f64) - 1.0);

        let mut waveforms = Array2::<f32>::zeros((spec.num_elements, total_steps));
        for step in 0..total_steps {
            let t = (step as f64) * dt;
            let ramp = 0.5 * (1.0 - (PI * (t / t_ramp).min(1.0)).cos());
            for (m, &w) in weights.iter().enumerate() {
                let phase_m = ((m as f64) - center) * beta;
                waveforms[[m, step]] = ((w / w_max) * ramp * (omega * t + phase_m).sin()) as f32;
            }
        }

        // Closed NTFF Huygens surface tightly enclosing all array elements inside the PML.
        let y_end = y_start + total_span;
        let ntff_x0 = x_array.saturating_sub(8).max(DEFAULT_PML_XY + 2);
        let ntff_x1 = (x_array + 8).min(size.x - DEFAULT_PML_XY - 2);
        let ntff_y0 = y_start.saturating_sub(8).max(DEFAULT_PML_XY + 2);
        let ntff_y1 = (y_end + 8).min(size.y - DEFAULT_PML_XY - 2);
        let ntff_z0 = (DEFAULT_PML_Z + 2).min(z0.saturating_sub(1));
        let ntff_z1 = (size.z - DEFAULT_PML_Z - 2).max(z0 + DIPOLE_LEN_CELLS + 1);
        let ntff_probe = sim.add_probe(NtffProbeSpec::box_region(
            "phased_array_ntff",
            Vector3::new(ntff_x0 as u32, ntff_y0 as u32, ntff_z0 as u32),
            Vector3::new(
                (ntff_x1 - ntff_x0) as u32,
                (ntff_y1 - ntff_y0) as u32,
                (ntff_z1 - ntff_z0) as u32,
            ),
            vec![spec.freq_hz],
        ))?;

        let geom = ArrayGeometry {
            element_xy,
            probe_xy,
            probe_angles_deg,
            probe_radii_m,
        };

        Ok((
            sim,
            Self {
                spec,
                geom,
                sources,
                arc_probes,
                ntff_probe,
                cached_sphere: Mutex::new(None),
                z_mid,
                total_steps,
                waveforms,
            },
        ))
    }

    pub fn spec(&self) -> &PhasedArraySpec {
        &self.spec
    }

    pub fn geometry(&self) -> &ArrayGeometry {
        &self.geom
    }

    pub fn waveforms(&self) -> &Array2<f32> {
        &self.waveforms
    }
}

impl LiveRun for PhasedArrayScenario {
    fn suggested_z_slice(&self) -> usize {
        self.z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.total_steps
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.arc_probes.iter().collect()
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        vec![&self.ntff_probe]
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        if sim.current_step() == 0 {
            return Vec::new();
        }
        match sim.eval_ntff_sphere(
            &self.ntff_probe,
            ARRAY_SPHERE_N_THETA,
            ARRAY_SPHERE_N_PHI,
            Some(&[0]),
        ) {
            Ok(ticket) => vec![ticket],
            Err(_) => Vec::new(),
        }
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        if let Some(sphere) = results.into_iter().next() {
            *self
                .cached_sphere
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(sphere);
        }
    }

    fn on_reset(&self) {
        *self
            .cached_sphere
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        if source_idx < self.waveforms.nrows() && step < self.waveforms.ncols() {
            self.waveforms[[source_idx, step]]
        } else {
            0.0
        }
    }
}

impl PhasedArrayScenario {
    pub(crate) fn polar_plots_now(&self) -> Vec<PolarPlotData> {
        let guard = self
            .cached_sphere
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ref sphere) = *guard else {
            return Vec::new();
        };
        if sphere.directivity_dbi.len() < ARRAY_SPHERE_N_THETA * ARRAY_SPHERE_N_PHI {
            return Vec::new();
        }
        // Extract the equatorial H-plane (theta = 90 deg, XY azimuth phi in [0, 360 deg]).
        let eq_row = (ARRAY_SPHERE_N_THETA - 1) / 2;
        let row_start = eq_row * ARRAY_SPHERE_N_PHI;
        let row = &sphere.directivity_dbi[row_start..row_start + ARRAY_SPHERE_N_PHI];
        let points_deg_dbi: Vec<[f64; 2]> = (0..ARRAY_SPHERE_N_PHI)
            .map(|ip| {
                let phi_deg = 360.0 * (ip as f64) / ((ARRAY_SPHERE_N_PHI - 1) as f64);
                [phi_deg, row[ip]]
            })
            .collect();
        vec![PolarPlotData {
            title: format!(
                "H-Plane (XY) Polar Directivity @ {:.1} GHz (dBi)",
                self.spec.freq_hz * 1e-9
            ),
            series: vec![PolarPlotSeries::solid(
                "H-plane (θ = 90°, NTFF)",
                points_deg_dbi,
            )],
            floor_db: -30.0,
            ceil_db: None,
            unit_label: "dBi".to_owned(),
        }]
    }

    pub(crate) fn radiation_pattern_3d_now(&self) -> Option<RadiationPattern3D> {
        let guard = self
            .cached_sphere
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sphere = guard.as_ref()?;
        let na = ARRAY_SPHERE_N_THETA * ARRAY_SPHERE_N_PHI;
        if sphere.directivity_dbi.len() < na {
            return None;
        }
        let theta_rad: Vec<f64> = (0..ARRAY_SPHERE_N_THETA)
            .map(|it| PI * (it as f64) / ((ARRAY_SPHERE_N_THETA - 1) as f64))
            .collect();
        let phi_rad: Vec<f64> = (0..ARRAY_SPHERE_N_PHI)
            .map(|ip| 2.0 * PI * (ip as f64) / ((ARRAY_SPHERE_N_PHI - 1) as f64))
            .collect();
        Some(RadiationPattern3D {
            title: format!(
                "{} — 3D Lobe @ {:.1} GHz",
                self.spec.label,
                self.spec.freq_hz * 1e-9
            ),
            freq_hz: self.spec.freq_hz,
            n_theta: ARRAY_SPHERE_N_THETA,
            n_phi: ARRAY_SPHERE_N_PHI,
            theta_rad,
            phi_rad,
            directivity_dbi: sphere.directivity_dbi[..na].to_vec(),
            radiated_power_w: sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some(self.ntff_probe.center_cells()),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A line of z-directed dipoles, its H-plane pattern read against Balanis' array factor.
pub struct PhasedArray;

macro_rules! array_variant {
    ($name:ident, $slug:literal, $label:literal, $brief:literal, $spec:path) => {
        pub static $name: Variant<PhasedArray> = Variant {
            slug: $slug,
            label: $label,
            brief: $brief,
            spec: $spec,
        };
    };
}

array_variant!(
    BROADSIDE,
    "phased_array/broadside",
    "Phased Array: Broadside (4-Elem, λ/2)",
    "4-element broadside ULA (d=λ/2, β=0°): main 0°, HPBW ~26.3°",
    PhasedArraySpec::broadside
);
array_variant!(
    STEERED_30,
    "phased_array/steered_30",
    "Phased Array: Steered +30° (4-Elem, λ/2)",
    "4-element steered ULA (d=λ/2, θ₀=+30°): beam scan + broadening",
    PhasedArraySpec::steered30
);
array_variant!(
    END_FIRE,
    "phased_array/end_fire",
    "Phased Array: End-Fire +90° (4-Elem, λ/4)",
    "4-element ordinary end-fire ULA (d=λ/4, θ₀=+90°): front-to-back ratio",
    PhasedArraySpec::endfire
);
array_variant!(
    BINOMIAL,
    "phased_array/binomial",
    "Phased Array: Binomial [1,3,3,1]",
    "4-element binomial array ([1,3,3,1]): zero sidelobes, HPBW ~34.9°",
    PhasedArraySpec::binomial
);
array_variant!(
    GRATING_LOBE,
    "phased_array/grating_lobe",
    "Phased Array: Grating Lobe (3-Elem, λ)",
    "3-element sparse array (d=λ, θ₀=+20°): grating lobe at -41.1°",
    PhasedArraySpec::grating_lobe
);

/// The FDTD H-plane pattern and what the checks read off it. A value the variant does not
/// check is NaN.
#[derive(Clone, Debug)]
pub struct PhasedArrayMeasured {
    /// Normalised pattern (dB), one value per arc probe.
    pub pattern_db: Vec<f64>,
    pub main_deg: f64,
    /// Pearson correlation of the linear pattern with the exact finite-distance one.
    pub corr_exact: f64,
    pub corr_far_field: f64,
    pub end_fire_gain_db: f64,
    pub broadside_null_db: f64,
    pub hpbw_deg: f64,
    /// Highest level 45° or more from the expected main beam.
    pub outer_level_db: f64,
    pub front_to_back_db: f64,
    pub grating_deg: f64,
    pub grating_level_db: f64,
    pub samples: usize,
}

impl PhasedArrayScenario {
    fn histories(&self) -> Vec<Vec<ProbeSample<f32>>> {
        self.arc_probes.iter().map(ProbeHandle::history).collect()
    }
}

impl ScenarioFamily for PhasedArray {
    type Spec = PhasedArraySpec;
    type Run = PhasedArrayScenario;
    type Measured = PhasedArrayMeasured;

    const NAMESPACE: &'static str = "phased_array";
    const CATEGORY: &'static str = "6. Phased Array Antennas";
    const DESCRIPTION: &'static str = "3D Uniform Linear Phased Array (z-directed dipoles, 37-probe H-plane arc) validated against far-field Balanis Array Factor & exact 3D Hertzian-dipole superposition.";

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<PhasedArray>; 5] =
            [&BROADSIDE, &STEERED_30, &END_FIRE, &BINOMIAL, &GRATING_LOBE];
        &VARIANTS
    }

    fn title(spec: &PhasedArraySpec) -> String {
        spec.label.clone()
    }

    fn build(
        spec: &PhasedArraySpec,
        stream: GpuStream,
    ) -> Result<(Simulation, PhasedArrayScenario), String> {
        PhasedArrayScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let spec = cx.spec;
        vec![
            InfoRow::new("Reference", spec.reference.clone()),
            InfoRow::new(
                "Frequency",
                format!(
                    "{:.1} GHz (λ = {:.1} mm)",
                    spec.freq_hz * 1e-9,
                    spec.wavelength_m() * 1e3
                ),
            ),
            InfoRow::new(
                "Array",
                format!(
                    "N={}, d={:.2}λ, β={:+.1}°",
                    spec.num_elements,
                    spec.spacing_wavelengths,
                    spec.progressive_phase_rad().to_degrees()
                ),
            ),
            InfoRow::new(
                "Probe Arc",
                format!(
                    "{} probes @ R = {:.1}λ",
                    spec.num_probes,
                    (spec.arc_radius_cells as f64) / (spec.cells_per_lambda as f64)
                ),
            ),
        ]
    }

    /// The main beam where Balanis puts it (or, end-fire, the peak at +90° over a broadside
    /// null), the pattern's shape against the exact superposition, and whichever of beamwidth,
    /// sidelobe level, front-to-back ratio and grating lobe the variant declares.
    fn expectations(spec: &PhasedArraySpec) -> Vec<Expect<PhasedArrayMeasured>> {
        type M = PhasedArrayMeasured;
        let mut checks = Vec::new();
        if spec.expected_fbr_db_min.is_some() {
            checks.push(
                Expect::above("End-Fire Gain (+90°)", |m: &M| m.end_fire_gain_db, -0.5)
                    .digits(2)
                    .unit("dB"),
            );
            checks.push(
                Expect::below("Broadside Null (0°)", |m: &PhasedArrayMeasured| m.broadside_null_db, -15.0).unit("dB"),
            );
        } else {
            checks.push(
                Expect::near("Main Beam Angle", |m: &M| m.main_deg, spec.expected_main_deg, 3.5)
                    .unit("°"),
            );
        }
        checks.push(Expect::above("Pattern Corr (Exact 3D)", |m: &PhasedArrayMeasured| m.corr_exact, 0.98).digits(4));
        if let Some(hpbw) = spec.expected_hpbw_deg {
            checks.push(Expect::near("Half-Power Beamwidth", |m: &PhasedArrayMeasured| m.hpbw_deg, hpbw, 5.0).unit("°"));
        }
        if let Some(sll) = spec.expected_sll_db_max {
            checks.push(
                Expect::below("Outer Level (|θ|>=45°)", |m: &PhasedArrayMeasured| m.outer_level_db, sll).unit("dB"),
            );
        }
        if let Some(fbr) = spec.expected_fbr_db_min {
            checks.push(Expect::above("Front-to-Back Ratio", |m: &PhasedArrayMeasured| m.front_to_back_db, fbr).unit("dB"));
        }
        if let Some(g) = spec.expected_grating_deg {
            checks.push(Expect::near("Grating Lobe Angle", |m: &PhasedArrayMeasured| m.grating_deg, g, 4.0).unit("°"));
            checks.push(
                Expect::above("Grating Lobe Level", |m: &PhasedArrayMeasured| m.grating_level_db, -3.0).unit("dB"),
            );
        }
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<PhasedArrayMeasured, Pending> {
        let (spec, run, dt) = (cx.spec, cx.run, cx.dt);
        let histories = run.histories();
        let samples = histories.iter().map(Vec::len).min().unwrap_or(0);
        let angles = &run.geom.probe_angles_deg;
        let Some(sim_db) = extract_probe_pattern_db(&histories, dt, spec.freq_hz, &run.geom)
        else {
            return Err(Pending(format!(
                "Collecting steady-state cycles ({samples}/{} steps)…",
                run.total_steps
            )));
        };
        let ff_db = analytical_array_factor_db(spec, angles);
        let ex_db = exact_finite_distance_pattern_db(spec, &run.geom);
        let lin = |db: &[f64]| -> Vec<f64> { db.iter().map(|&d| 10.0_f64.powf(d / 20.0)).collect() };
        let sim_lin = lin(&sim_db);

        let peak_idx = if spec.expected_grating_deg.is_some() {
            angles
                .iter()
                .enumerate()
                .filter(|(_, a)| **a >= 0.0)
                .max_by(|(i, _), (j, _)| sim_db[*i].total_cmp(&sim_db[*j]))
                .map_or(0, |(i, _)| i)
        } else {
            sim_db
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i)
        };
        let idx_0 = angles
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map_or(0, |(i, _)| i);
        let first = *sim_db.first().unwrap_or(&PATTERN_FLOOR_DB);
        let last = *sim_db.last().unwrap_or(&PATTERN_FLOOR_DB);
        let g_idx = angles
            .iter()
            .enumerate()
            .filter(|(_, a)| **a < -10.0)
            .max_by(|(i, _), (j, _)| sim_db[*i].total_cmp(&sim_db[*j]))
            .map_or(0, |(i, _)| i);
        let outer_level_db = angles
            .iter()
            .zip(sim_db.iter())
            .filter(|&(&a, _)| (a - spec.expected_main_deg).abs() >= 45.0)
            .map(|(_, &g)| g)
            .fold(PATTERN_FLOOR_DB, f64::max);

        Ok(PhasedArrayMeasured {
            main_deg: quadratic_peak_angle(angles, &sim_db, peak_idx),
            corr_exact: pearson_corr(&sim_lin, &lin(&ex_db)),
            corr_far_field: pearson_corr(&sim_lin, &lin(&ff_db)),
            end_fire_gain_db: last,
            broadside_null_db: sim_db[idx_0],
            hpbw_deg: measure_hpbw(angles, &sim_db, peak_idx).unwrap_or(f64::NAN),
            outer_level_db,
            front_to_back_db: last - first,
            grating_deg: quadratic_peak_angle(angles, &sim_db, g_idx),
            grating_level_db: sim_db[g_idx],
            pattern_db: sim_db,
            samples,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&PhasedArrayMeasured>) -> Vec<PlotData> {
        let (spec, run, dt) = (cx.spec, cx.run, cx.dt);
        let angles = &run.geom.probe_angles_deg;
        let curve = |db: &[f64]| -> Vec<[f64; 2]> {
            angles.iter().copied().zip(db.iter().copied()).map(|(a, g)| [a, g]).collect()
        };
        let mut pattern_series = Vec::new();
        if let Some(m) = measured {
            pattern_series.push(PlotSeries::solid("FDTD Simulated", curve(&m.pattern_db)));
        }
        pattern_series.push(PlotSeries::dashed(
            "Balanis Far-Field AF",
            curve(&analytical_array_factor_db(spec, angles)),
        ));
        pattern_series.push(PlotSeries::dashed(
            "Exact 3D Finite-R Ref",
            curve(&exact_finite_distance_pattern_db(spec, &run.geom)),
        ));
        let mut plots = vec![PlotData {
            title: "Normalized H-Plane Radiation Pattern".to_owned(),
            x_label: "Azimuth Angle (deg)".to_owned(),
            y_label: "Gain (dB)".to_owned(),
            series: pattern_series,
        }];

        let histories = run.histories();
        let n_samples = histories.iter().map(Vec::len).min().unwrap_or(0);
        if n_samples >= 2 && histories.len() == angles.len() {
            let nearest = |target_deg: f64| -> usize {
                angles
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (*a - target_deg).abs().total_cmp(&(*b - target_deg).abs())
                    })
                    .map_or(0, |(i, _)| i)
            };
            let idx_target = nearest(spec.expected_main_deg);
            let make_wave = |col: usize| -> Vec<[f64; 2]> {
                histories[col]
                    .iter()
                    .enumerate()
                    .map(|(k, s)| [(k as f64) * dt * 1e9, s.value as f64])
                    .collect()
            };
            plots.push(PlotData {
                title: "Streamed Probe Waveforms Vz(t)".to_owned(),
                x_label: "Time (ns)".to_owned(),
                y_label: "Voltage (V)".to_owned(),
                series: vec![
                    PlotSeries::solid(
                        format!("Target ({:+.0}°)", angles[idx_target]),
                        make_wave(idx_target),
                    ),
                    PlotSeries::solid("Broadside (0°)", make_wave(nearest(0.0))),
                    PlotSeries::solid("-30°", make_wave(nearest(-30.0))),
                ],
            });
        }
        plots
    }

    fn polar_plots(cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        cx.run.polar_plots_now()
    }

    fn radiation_pattern_3d(cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        cx.run.radiation_pattern_3d_now()
    }

    fn summary(cx: Cx<'_, Self>, m: &PhasedArrayMeasured) -> String {
        format!(
            "{} ({} steps, main {:+.1}°, r_exact={:.4}, r_ff={:.4})",
            cx.spec.label, m.samples, m.main_deg, m.corr_exact, m.corr_far_field
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut PhasedArraySpec, ui: &mut egui::Ui) {
        editor::render_phased_array_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_phased_array_editor(ui: &mut egui::Ui, cfg: &mut PhasedArraySpec) {
        egui::Grid::new("cfg:phased_array")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Elements (N)");
                ui.add(egui::DragValue::new(&mut cfg.num_elements).range(2..=12));
                ui.end_row();

                ui.label("Spacing (d / λ)");
                ui.add(
                    egui::DragValue::new(&mut cfg.spacing_wavelengths)
                        .speed(0.05)
                        .range(0.15..=1.5),
                );
                ui.end_row();

                ui.label("Steer Angle θ₀ (deg)");
                if ui
                    .add(
                        egui::DragValue::new(&mut cfg.steer_deg)
                            .speed(1.0)
                            .range(-90.0..=90.0),
                    )
                    .changed()
                {
                    cfg.expected_main_deg = cfg.steer_deg;
                }
                ui.end_row();

                ui.label("Amplitude Taper");
                egui::ComboBox::from_id_salt("cfg:phased_array:taper")
                    .selected_text(match cfg.taper {
                        ArrayTaper::Uniform => "Uniform",
                        ArrayTaper::Binomial => "Binomial",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut cfg.taper, ArrayTaper::Uniform, "Uniform");
                        ui.selectable_value(&mut cfg.taper, ArrayTaper::Binomial, "Binomial");
                    });
                ui.end_row();

                ui.label("Cells / λ");
                ui.add(egui::DragValue::new(&mut cfg.cells_per_lambda).range(10..=30));
                ui.end_row();

                ui.label("Arc Radius (cells)");
                ui.add(egui::DragValue::new(&mut cfg.arc_radius_cells).range(32..=96));
                ui.end_row();
            });
    }
}
