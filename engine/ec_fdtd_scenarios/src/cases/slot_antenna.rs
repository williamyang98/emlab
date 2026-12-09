//! 10 GHz half-wave rectangular slot antenna scenario (Babinet dual of a half-wave dipole) with
//! broadband Norton-fed `S11(f)` / `Z_in(f)` extraction and full-GPU NTFF far-field radiation
//! pattern validation.
//!
//! Validates:
//! - Fundamental half-wave slot resonant frequency `f_r` against `c0 / (2 L)`
//! - Input return loss `|S11(f_r)| <= -10 dB` referenced to Booker's Babinet impedance (~500 Ω)
//! - Input resistance `Re(Z_in(f_r))` consistent with Booker's relation `eta0^2 / (4 * 73) ≈ 486 Ω`
//! - Bidirectional broadside directivity from the 6-face GPU NTFF Huygens-box probe
//! - Exact `+Z` / `-Z` bidirectional symmetry (`|D(+Z) - D(-Z)| <= 0.5 dB`)
//! - Deep H-plane (XZ, φ=0°) end-fire null along the slot axis (`theta = 90°`)

use std::f64::consts::PI;
use std::ops::Range;
use std::sync::Mutex;

use cgmath::Vector3;
use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, LumpedKind, Material, NtffProbeHandle, NtffProbeSpec,
    ProbeHandle, ProbeSpec, Simulation, SourceHandle, SourceSpec, cpml::PmlConfig,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::uniform_scene::UniformScene;
use crate::{
    Scenario,
    report::{
        InfoRow, MetricCheck, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D, ScenarioReport,
    },
    rf_math::{C0_SI, Complex64, ETA_0_SI, recommended_gaussian_pulse, rfft_real, rfftfreq},
};

/// Editable geometry and excitation specification for the center-fed half-wave slot antenna.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotAntennaSpec {
    pub cell_size_m: f64,
    pub slot_length_cells: usize,
    pub slot_width_cells: usize,
    pub plate_margin_x: usize,
    pub plate_margin_y: usize,
    pub air_xy_cells: usize,
    pub air_z_cells: usize,
    pub pml_cells: usize,
    pub ntff_pml_margin: u32,
    /// Matched Norton source shunt resistance & S11 reference impedance (Booker ≈ 486 Ω).
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    pub recommended_steps: usize,
}

impl Default for SlotAntennaSpec {
    fn default() -> Self {
        Self::free_space_10ghz()
    }
}

impl SlotAntennaSpec {
    /// 10 GHz half-wave rectangular slot (`L = 15.0 mm = λ0/2`, `W = 0.5 mm`) in a finite XY PEC
    /// sheet (`27 mm x 18.5 mm`) suspended symmetrically in free space.
    pub fn free_space_10ghz() -> Self {
        Self {
            cell_size_m: 0.5e-3,
            slot_length_cells: 30,
            slot_width_cells: 1,
            plate_margin_x: 12,
            plate_margin_y: 18,
            air_xy_cells: 8,
            air_z_cells: 12,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 500.0,
            f_max_hz: 16.0e9,
            recommended_steps: 1200,
        }
    }

    pub fn slot_length_m(&self) -> f64 {
        (self.slot_length_cells as f64) * self.cell_size_m
    }

    pub fn slot_width_m(&self) -> f64 {
        (self.slot_width_cells as f64) * self.cell_size_m
    }

    /// Ideal half-wave slot resonant frequency `f_0 = c0 / (2 L)`.
    pub fn half_wave_fr_hz(&self) -> f64 {
        C0_SI / (2.0 * self.slot_length_m())
    }

    /// Booker's Babinet-dual resistance for a half-wave slot (`eta0^2 / (4 * 73.13) ≈ 485 Ω`).
    pub fn booker_resistance_ohms(&self) -> f64 {
        (ETA_0_SI * ETA_0_SI) / (4.0 * 73.13)
    }

    pub fn plate_x_len(&self) -> usize {
        self.slot_length_cells + 2 * self.plate_margin_x
    }

    pub fn plate_y_len(&self) -> usize {
        self.slot_width_cells + 2 * self.plate_margin_y
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        let nx = 2 * (self.pml_cells + self.air_xy_cells) + self.plate_x_len();
        let ny = 2 * (self.pml_cells + self.air_xy_cells) + self.plate_y_len();
        let nz = 2 * (self.pml_cells + self.air_z_cells) + 1;
        Vector3::new(nx, ny, nz)
    }

    pub fn plate_x_range(&self) -> Range<usize> {
        let x0 = self.pml_cells + self.air_xy_cells;
        x0..(x0 + self.plate_x_len())
    }

    pub fn plate_y_range(&self) -> Range<usize> {
        let y0 = self.pml_cells + self.air_xy_cells;
        y0..(y0 + self.plate_y_len())
    }

    pub fn slot_x_range(&self) -> Range<usize> {
        let px = self.plate_x_range();
        let sx0 = px.start + self.plate_margin_x;
        sx0..(sx0 + self.slot_length_cells)
    }

    pub fn slot_y_range(&self) -> Range<usize> {
        let py = self.plate_y_range();
        let sy0 = py.start + self.plate_margin_y;
        sy0..(sy0 + self.slot_width_cells)
    }

    pub fn z_plate(&self) -> usize {
        self.pml_cells + self.air_z_cells
    }

    pub fn feed_x(&self) -> usize {
        let sx = self.slot_x_range();
        (sx.start + sx.end) / 2
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.cell_size_m.is_finite() || self.cell_size_m <= 0.0 {
            return Err("cell_size_m must be finite and > 0".into());
        }
        if self.slot_length_cells < 8 {
            return Err("slot_length_cells must be >= 8".into());
        }
        if self.slot_width_cells < 1 {
            return Err("slot_width_cells must be >= 1".into());
        }
        if self.plate_margin_x < 4 || self.plate_margin_y < 4 {
            return Err("plate margins must be >= 4 cells".into());
        }
        if self.air_xy_cells < 4 || self.air_z_cells < 6 {
            return Err("air margins must leave room for the Huygens box".into());
        }
        if self.pml_cells < 4 {
            return Err("pml_cells must be >= 4".into());
        }
        if !self.z_ref_ohms.is_finite() || self.z_ref_ohms <= 0.0 {
            return Err("z_ref_ohms must be finite and > 0".into());
        }
        Ok(())
    }
}

const SLOT_SPHERE_N_THETA: usize = 49;
const SLOT_SPHERE_N_PHI: usize = 97;
const SLOT_CUT_HALF_SAMPLES: usize = 181;

/// Live 10 GHz half-wave slot antenna scenario with Norton-fed `S11(f)`/`Z_in(f)` and GPU NTFF
/// radiation cuts.
pub struct SlotAntennaScenario {
    spec: SlotAntennaSpec,
    dt: f64,
    waveform: Vec<f32>,
    sources: Vec<SourceHandle>,
    v_probe: ProbeHandle,
    ntff_probe: NtffProbeHandle,
    ntff_freqs_hz: Vec<f64>,
    /// Cached `(h_plane_xz_full, e_plane_yz_full, sphere_3d)` GPU far-field cuts from the latest NTFF eval.
    cached_cuts: Mutex<Option<(FarFieldResult, FarFieldResult, Option<FarFieldResult>)>>,
}

impl SlotAntennaSpec {
    /// The antenna as a [`UniformScene`]: a PEC plate with a rectangular slot (four sheets around
    /// the open aperture) and the matched Norton feed resistor across the slot at its centre.
    pub fn scene(&self) -> Result<UniformScene, String> {
        self.validate()?;
        let mut u = UniformScene::cubic(
            self.grid_size(),
            self.cell_size_m as f32,
            PmlConfig::uniform(self.pml_cells),
        )?;
        u.courant_number = Some(0.99);
        let px = self.plate_x_range();
        let py = self.plate_y_range();
        let sx = self.slot_x_range();
        let sy = self.slot_y_range();
        let zp = self.z_plate();

        let sheets = [
            (
                "plate_neg_y",
                u.sheet_xy(zp, px.clone(), py.start..sy.start),
            ),
            ("plate_pos_y", u.sheet_xy(zp, px.clone(), sy.end..py.end)),
            (
                "plate_neg_x",
                u.sheet_xy(zp, px.start..sx.start, sy.clone()),
            ),
            ("plate_pos_x", u.sheet_xy(zp, sx.end..px.end, sy.clone())),
        ];
        for (label, sheet) in sheets {
            let id = u.scene.add(Material::pec(), sheet);
            u.scene.label(id, label);
        }

        let region = u.edge_region(
            Axis3D::Y,
            [self.feed_x(), sy.start, zp],
            [1, self.slot_width_cells, 1],
        )?;
        let id = u.scene.add_load(
            region,
            Axis3D::Y,
            LumpedKind::Resistor(self.z_ref_ohms as f32),
        );
        u.scene.label(id, "feed_resistor");
        Ok(u)
    }
}

impl SlotAntennaScenario {
    pub fn build(spec: SlotAntennaSpec, stream: GpuStream) -> Result<(Simulation, Self), String> {
        spec.validate()?;

        let sy = spec.slot_y_range();
        let zp = spec.z_plate();
        let feed_off = Vector3::new(spec.feed_x() as u32, sy.start as u32, zp as u32);
        let feed_sz = Vector3::new(1u32, spec.slot_width_cells as u32, 1u32);

        let (setup, _) = spec.scene()?.mesh()?;
        let dt = setup.dt;
        let mut sim = setup
            .bake_simulation(stream)
            .map_err(|e| e.to_string())?;

        let src = sim
            .add_source(SourceSpec::new(
                "slot_feed",
                feed_off,
                feed_sz,
                Axis3D::Y,
                0.0,
            ))
            .map_err(|e| e.to_string())?;

        // Line-voltage probe summing V_y across the feed gap (identical to the feed edges).
        let v_probe = sim
            .add_probe(
                ProbeSpec::line_voltage(
                    "slot_v",
                    Axis3D::Y,
                    feed_off,
                    spec.slot_width_cells as u32,
                )
                .with_batch_size(32),
            )
            .map_err(|e| e.to_string())?;

        // 17 NTFF frequencies spanning +/- 25% around half-wave f_0
        let f_center = spec.half_wave_fr_hz();
        let f_lo = (0.75 * f_center).max(1.0e9);
        let f_hi = 1.25 * f_center;
        let n_ntff = 17usize;
        let ntff_freqs_hz: Vec<f64> = (0..n_ntff)
            .map(|i| f_lo + (f_hi - f_lo) * (i as f64) / ((n_ntff - 1) as f64))
            .collect();

        let ntff_probe = sim
            .add_probe(NtffProbeSpec::inset_from_pml(
                "slot_ntff",
                spec.ntff_pml_margin,
                ntff_freqs_hz.clone(),
            ))
            .map_err(|e| e.to_string())?;

        // Broadband Gaussian pulse (amplitude 1.0 A; zero DC tail after ~120 steps)
        let n_wf = spec.recommended_steps.max(400);
        let waveform: Vec<f32> = recommended_gaussian_pulse(dt, spec.f_max_hz, n_wf, 1.0, 20.0, 4.5);

        Ok((
            sim,
            Self {
                spec,
                dt,
                waveform,
                sources: vec![src],
                v_probe,
                ntff_probe,
                ntff_freqs_hz,
                cached_cuts: Mutex::new(None),
            },
        ))
    }

    /// Computes broadband Norton-port `S11(f)` and `Z_in(f)` from `V_slot(t)` and the known
    /// `I_src(t)` drive waveform.
    ///
    /// On the lumped resistive feed edge(s), the discrete Yee voltage update satisfies:
    ///   `C (V^{n+1} - V^n)/dt + (V^{n+1} + V^n)/(2 R_s) + I_curl^{n+1/2} = I_src^n`
    /// Using the exact mid-step voltage `V_mid(w) = 0.5 * (1 + exp(-j w dt)) * V(w)` aligned with
    /// `I_src(w)`, the Norton current entering the slot antenna is `I_in = I_src - V_mid / R_s`,
    /// giving `Z_in = V_mid / I_in` and `S11 = (Z_in - R_s) / (Z_in + R_s) = 2 V_mid / (R_s I_src) - 1`.
    fn extract_impedance_spectrum(&self, dt: f64) -> Option<SlotSpectrum> {
        let hist = self.v_probe.history();
        let n = hist.len();
        if n < 64 {
            return None;
        }
        let v_t: Vec<f64> = hist.iter().map(|s| s.value as f64).collect();
        let mut i_src_t = vec![0.0f64; n];
        for (k, slot) in i_src_t.iter_mut().enumerate() {
            *slot = self.waveform.get(k).copied().unwrap_or(0.0) as f64;
        }

        let min_nfft = (n * 4).max(4096);
        let (nfft, v_f) = rfft_real(&v_t, min_nfft);
        let (_, i_src_f) = rfft_real(&i_src_t, nfft);
        let freqs = rfftfreq(nfft, dt);

        let f_center = self.spec.half_wave_fr_hz();
        let f_lo = (0.55 * f_center).max(1.0e9);
        let f_hi = 1.45 * f_center;
        let r_s = self.spec.z_ref_ohms;

        let mut freqs_ghz = Vec::new();
        let mut s11_db = Vec::new();
        let mut r_in_ohms = Vec::new();
        let mut x_in_ohms = Vec::new();

        for (k, &f) in freqs.iter().enumerate() {
            if f < f_lo || f > f_hi {
                continue;
            }
            let isrc = i_src_f[k];
            if isrc.norm() < 1e-18 {
                continue;
            }
            // Exact half-step alignment of V_mid = (V^{n+1} + V^n)/2 with I_src^n
            let omega_dt = 2.0 * PI * f * dt;
            let mid_factor = Complex64::new(0.5 * (1.0 + omega_dt.cos()), -0.5 * omega_dt.sin());
            let v_mid = v_f[k] * mid_factor;

            let i_in = isrc - v_mid / r_s;
            let z_in = if i_in.norm() > 1e-18 {
                v_mid / i_in
            } else {
                Complex64::new(1e6, 0.0)
            };
            let s11 = (z_in - r_s) / (z_in + r_s);
            let mag_db = 20.0 * s11.norm().max(1e-12).log10();

            freqs_ghz.push(f * 1e-9);
            s11_db.push(mag_db);
            r_in_ohms.push(z_in.re);
            x_in_ohms.push(z_in.im);
        }

        if freqs_ghz.len() < 8 {
            return None;
        }

        // Locate fundamental half-wave resonance dip in [0.75 f_0, 1.25 f_0]
        let f_srch_lo = 0.75 * f_center * 1e-9;
        let f_srch_hi = 1.25 * f_center * 1e-9;
        let mut best_idx = 0usize;
        let mut best_s11 = f64::INFINITY;
        for (idx, (&fg, &sdb)) in freqs_ghz.iter().zip(s11_db.iter()).enumerate() {
            if fg >= f_srch_lo && fg <= f_srch_hi && sdb < best_s11 {
                best_s11 = sdb;
                best_idx = idx;
            }
        }
        if !best_s11.is_finite() {
            return None;
        }

        let f_res_ghz = freqs_ghz[best_idx];
        let r_res_ohms = r_in_ohms[best_idx];
        let x_res_ohms = x_in_ohms[best_idx];
        let bw_10db_mhz = measure_bandwidth_mhz(&freqs_ghz, &s11_db, best_idx, -10.0);

        Some(SlotSpectrum {
            freqs_ghz,
            s11_db,
            r_in_ohms,
            x_in_ohms,
            f_res_ghz,
            s11_min_db: best_s11,
            r_res_ohms,
            x_res_ohms,
            bw_10db_mhz,
        })
    }

    fn resonant_ntff_index(&self, dt: f64) -> usize {
        let target_hz = self
            .extract_impedance_spectrum(dt)
            .map(|s| s.f_res_ghz * 1e9)
            .unwrap_or_else(|| self.spec.half_wave_fr_hz());
        self.ntff_freqs_hz
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (*a - target_hz)
                    .abs()
                    .partial_cmp(&(*b - target_hz).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(self.ntff_freqs_hz.len() / 2)
    }
}

struct SlotSpectrum {
    freqs_ghz: Vec<f64>,
    s11_db: Vec<f64>,
    r_in_ohms: Vec<f64>,
    x_in_ohms: Vec<f64>,
    f_res_ghz: f64,
    s11_min_db: f64,
    r_res_ohms: f64,
    x_res_ohms: f64,
    bw_10db_mhz: Option<f64>,
}

fn measure_bandwidth_mhz(
    freqs_ghz: &[f64],
    s11_db: &[f64],
    res_idx: usize,
    threshold_db: f64,
) -> Option<f64> {
    if s11_db[res_idx] > threshold_db {
        return None;
    }
    let mut f_low = None;
    for i in (0..res_idx).rev() {
        if s11_db[i] >= threshold_db && s11_db[i + 1] < threshold_db {
            let frac = (threshold_db - s11_db[i]) / (s11_db[i + 1] - s11_db[i]);
            f_low = Some(freqs_ghz[i] + frac * (freqs_ghz[i + 1] - freqs_ghz[i]));
            break;
        }
    }
    let mut f_high = None;
    for i in res_idx..(s11_db.len() - 1) {
        if s11_db[i] < threshold_db && s11_db[i + 1] >= threshold_db {
            let frac = (threshold_db - s11_db[i]) / (s11_db[i + 1] - s11_db[i]);
            f_high = Some(freqs_ghz[i] + frac * (freqs_ghz[i + 1] - freqs_ghz[i]));
            break;
        }
    }
    Some((f_high? - f_low?) * 1e3)
}

impl Scenario for SlotAntennaScenario {
    fn title(&self) -> String {
        format!(
            "Half-Wave Slot Antenna ({:.1} GHz, L={:.1} mm, W={:.2} mm)",
            self.spec.half_wave_fr_hz() * 1e-9,
            self.spec.slot_length_m() * 1e3,
            self.spec.slot_width_m() * 1e3
        )
    }

    fn description(&self) -> &'static str {
        "10 GHz center-fed half-wave rectangular slot antenna in a finite XY PEC sheet (Babinet dual of a half-wave dipole), validating broadband S11(f)/Z_in(f) against Booker's relation and bidirectional GPU NTFF radiation patterns."
    }

    fn suggested_z_slice(&self) -> usize {
        self.spec.z_plate()
    }

    fn recommended_steps(&self) -> usize {
        self.spec.recommended_steps
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.v_probe]
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        vec![&self.ntff_probe]
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        if sim.current_step() == 0 {
            return Vec::new();
        }
        let k_res = self.resonant_ntff_index(self.dt);
        let mut tickets = Vec::with_capacity(3);
        // H-plane (XZ, phi=0/180): along the slot axis X -> figure-8 with nulls at theta=90 deg
        if let Ok(h_t) = sim.eval_ntff_full_phi_cut(
            &self.ntff_probe,
            0.0,
            SLOT_CUT_HALF_SAMPLES,
            Some(&[k_res]),
        ) {
            tickets.push(h_t);
        }
        // E-plane (YZ, phi=90/270): perpendicular to the slot axis -> broadside lobes in +/-Z
        if let Ok(e_t) = sim.eval_ntff_full_phi_cut(
            &self.ntff_probe,
            0.5 * PI,
            SLOT_CUT_HALF_SAMPLES,
            Some(&[k_res]),
        ) {
            tickets.push(e_t);
        }
        if let Ok(s_t) = sim.eval_ntff_sphere(
            &self.ntff_probe,
            SLOT_SPHERE_N_THETA,
            SLOT_SPHERE_N_PHI,
            Some(&[k_res]),
        ) {
            tickets.push(s_t);
        }
        tickets
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        if results.len() >= 2 {
            let mut iter = results.into_iter();
            let h_cut = iter.next().unwrap();
            let e_cut = iter.next().unwrap();
            let sphere = iter.next();
            *self
                .cached_cuts
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some((h_cut, e_cut, sphere));
        }
    }

    fn on_reset(&self) {
        *self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        self.waveform.get(step).copied().unwrap_or(0.0)
    }

    fn evaluate(&self, current_step: usize, dt: f64) -> ScenarioReport {
        let f_theory_ghz = self.spec.half_wave_fr_hz() * 1e-9;
        let booker_r = self.spec.booker_resistance_ohms();
        let sz = self.spec.grid_size();

        let info = vec![
            InfoRow::new(
                "Grid / dx / dt",
                format!(
                    "{}×{}×{}, dx = {:.2} mm, dt = {:.3} ps",
                    sz.x,
                    sz.y,
                    sz.z,
                    self.spec.cell_size_m * 1e3,
                    dt * 1e12
                ),
            ),
            InfoRow::new(
                "Slot Geometry",
                format!(
                    "L = {:.1} mm ({} cells), W = {:.2} mm ({} cells), Plate = {:.1}×{:.1} mm",
                    self.spec.slot_length_m() * 1e3,
                    self.spec.slot_length_cells,
                    self.spec.slot_width_m() * 1e3,
                    self.spec.slot_width_cells,
                    (self.spec.plate_x_len() as f64) * self.spec.cell_size_m * 1e3,
                    (self.spec.plate_y_len() as f64) * self.spec.cell_size_m * 1e3,
                ),
            ),
            InfoRow::new(
                "Babinet / Booker Theory",
                format!(
                    "f0 = c0/(2L) = {:.2} GHz, R_slot ≈ {:.0} Ω, Z_ref = {:.0} Ω",
                    f_theory_ghz, booker_r, self.spec.z_ref_ohms
                ),
            ),
        ];

        let Some(spec_data) = self.extract_impedance_spectrum(dt) else {
            return ScenarioReport {
                summary: format!(
                    "Step {current_step}/{}: collecting slot voltage waveform...",
                    self.spec.recommended_steps
                ),
                info,
                metrics: vec![
                    MetricCheck::pending("Resonant Freq f_r", format!("{:.2} GHz (±8%)", f_theory_ghz)),
                    MetricCheck::pending("Return Loss |S11(f_r)|", "<= -10.0 dB"),
                    MetricCheck::pending(
                        "Input Resistance Re(Z_in)",
                        format!("250..750 Ω (Booker {:.0} Ω)", booker_r),
                    ),
                    MetricCheck::pending("Peak Directivity D_max", "1.5 .. 6.0 dBi (Babinet 2.15)"),
                    MetricCheck::pending("Bidirectional Symmetry |D(+Z)-D(-Z)|", "<= 0.5 dB"),
                    MetricCheck::pending("H-Plane End-Fire Null (θ=90°)", ">= 15.0 dB"),
                ],
                plots: Vec::new(),
            };
        };

        let fr_err_pct =
            ((spec_data.f_res_ghz - f_theory_ghz) / f_theory_ghz).abs() * 100.0;
        let fr_pass = fr_err_pct <= 8.0;
        let s11_pass = spec_data.s11_min_db <= -10.0;
        let r_in_pass = (250.0..=750.0).contains(&spec_data.r_res_ohms);

        let mut metrics = vec![
            MetricCheck::evaluated(
                "Resonant Freq f_r",
                format!("{:.3} GHz", spec_data.f_res_ghz),
                format!("{:.2} GHz (±8%)", f_theory_ghz),
                format!("{:.2}%", fr_err_pct),
                fr_pass,
            ),
            MetricCheck::evaluated(
                "Return Loss |S11(f_r)|",
                format!("{:.2} dB", spec_data.s11_min_db),
                "<= -10.0 dB",
                spec_data
                    .bw_10db_mhz
                    .map(|bw| format!("BW={bw:.0} MHz"))
                    .unwrap_or_else(|| "narrow".to_owned()),
                s11_pass,
            ),
            MetricCheck::evaluated(
                "Input Resistance Re(Z_in)",
                format!(
                    "{:.0} {:+.0}j Ω",
                    spec_data.r_res_ohms, spec_data.x_res_ohms
                ),
                format!("250..750 Ω (Booker {:.0} Ω)", booker_r),
                format!(
                    "{:.1}%",
                    ((spec_data.r_res_ohms - booker_r) / booker_r).abs() * 100.0
                ),
                r_in_pass,
            ),
        ];

        // Plot 1: Broadband |S11(f)| (dB)
        let s11_pts: Vec<[f64; 2]> = spec_data
            .freqs_ghz
            .iter()
            .zip(spec_data.s11_db.iter())
            .map(|(&f, &s)| [f, s.max(-40.0)])
            .collect();
        let ref_10db = vec![
            [spec_data.freqs_ghz[0], -10.0],
            [*spec_data.freqs_ghz.last().unwrap(), -10.0],
        ];
        let mut plots = vec![PlotData {
            title: format!(
                "Slot Input Return Loss |S11(f)| (Z0 = {:.0} Ω)",
                self.spec.z_ref_ohms
            ),
            x_label: "Frequency (GHz)".into(),
            y_label: "|S11| (dB)".into(),
            series: vec![
                PlotSeries::solid("|S11| (FDTD)", s11_pts),
                PlotSeries::dashed("-10 dB match", ref_10db),
            ],
        }];

        // Plot 2: Input Impedance Re(Z_in) and Im(Z_in)
        let r_pts: Vec<[f64; 2]> = spec_data
            .freqs_ghz
            .iter()
            .zip(spec_data.r_in_ohms.iter())
            .map(|(&f, &r)| [f, r.clamp(-100.0, 1200.0)])
            .collect();
        let x_pts: Vec<[f64; 2]> = spec_data
            .freqs_ghz
            .iter()
            .zip(spec_data.x_in_ohms.iter())
            .map(|(&f, &x)| [f, x.clamp(-600.0, 600.0)])
            .collect();
        plots.push(PlotData {
            title: "Slot Input Impedance Z_in(f)".into(),
            x_label: "Frequency (GHz)".into(),
            y_label: "Impedance (Ω)".into(),
            series: vec![
                PlotSeries::solid("Re(Z_in)", r_pts),
                PlotSeries::dashed("Im(Z_in)", x_pts),
            ],
        });

        // Plot 3 + NTFF metrics (from cached GPU far-field cuts)
        let cached = self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut ntff_summary = "NTFF pending".to_owned();

        if let Some((h_cut, e_cut, _)) = cached
            && !h_cut.freqs_hz.is_empty()
            && !e_cut.freqs_hz.is_empty()
        {
            let n_half = SLOT_CUT_HALF_SAMPLES
                .min(h_cut.directivity_dbi.len())
                .min(e_cut.directivity_dbi.len());
            let h_dbi = &h_cut.directivity_dbi[..n_half];
            let e_dbi = &e_cut.directivity_dbi[..n_half];
            let theta_deg: Vec<f64> = h_cut.theta_rad[..n_half]
                .iter()
                .map(|t| t.to_degrees())
                .collect();

            if !h_dbi.is_empty() && !e_dbi.is_empty() {
                let d_pos_z = h_dbi[0];
                let d_neg_z = *h_dbi.last().unwrap_or(&-30.0);
                let d_max = h_dbi
                    .iter()
                    .chain(e_dbi.iter())
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let sym_err_db = (d_pos_z - d_neg_z).abs();

                // H-plane (XZ, phi=0) end-fire null at theta = 90 deg (middle sample of 0..=180)
                let mid = h_dbi.len() / 2;
                let h_null_db = d_pos_z - h_dbi[mid];

                let d_pass = (1.5..=6.0).contains(&d_max);
                let sym_pass = sym_err_db <= 0.5;
                let null_pass = h_null_db >= 15.0;

                metrics.push(MetricCheck::evaluated(
                    "Peak Directivity D_max",
                    format!("{d_max:.2} dBi"),
                    "1.5 .. 6.0 dBi (Babinet 2.15)",
                    format!("f={:.2} GHz", h_cut.freqs_hz[0] * 1e-9),
                    d_pass,
                ));
                metrics.push(MetricCheck::evaluated(
                    "Bidirectional Symmetry |D(+Z)-D(-Z)|",
                    format!("{sym_err_db:.3} dB"),
                    "<= 0.5 dB",
                    format!("+Z={d_pos_z:.2}, -Z={d_neg_z:.2} dBi"),
                    sym_pass,
                ));
                metrics.push(MetricCheck::evaluated(
                    "H-Plane End-Fire Null (θ=90°)",
                    format!("{h_null_db:.1} dB"),
                    ">= 15.0 dB",
                    format!("D(90°)={:.1} dBi", h_dbi[mid]),
                    null_pass,
                ));

                let h_pts: Vec<[f64; 2]> = theta_deg
                    .iter()
                    .zip(h_dbi.iter())
                    .map(|(&t, &d)| [t, d.max(-30.0)])
                    .collect();
                let e_pts: Vec<[f64; 2]> = theta_deg
                    .iter()
                    .zip(e_dbi.iter())
                    .map(|(&t, &d)| [t, d.max(-30.0)])
                    .collect();
                plots.push(PlotData {
                    title: format!(
                        "GPU NTFF Directivity @ {:.2} GHz (Bidirectional ±Z)",
                        h_cut.freqs_hz[0] * 1e-9
                    ),
                    x_label: "θ (deg, 0°=+Z, 90°=plate, 180°=-Z)".into(),
                    y_label: "Directivity (dBi)".into(),
                    series: vec![
                        PlotSeries::solid("H-plane (XZ, φ=0°)", h_pts),
                        PlotSeries::dashed("E-plane (YZ, φ=90°)", e_pts),
                    ],
                });

                ntff_summary = format!(
                    "D_max = {d_max:.2} dBi, |D(+Z)-D(-Z)| = {sym_err_db:.2} dB, H-null = {h_null_db:.1} dB"
                );
            }
        }

        ScenarioReport {
            summary: format!(
                "Step {current_step}/{}: f_r = {:.3} GHz (|S11| = {:.1} dB, Z_in = {:.0} Ω) | {ntff_summary}",
                self.spec.recommended_steps,
                spec_data.f_res_ghz,
                spec_data.s11_min_db,
                spec_data.r_res_ohms,
            ),
            info,
            metrics,
            plots,
        }
    }

    fn polar_plots(&self) -> Vec<PolarPlotData> {
        let cached = self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some((h_cut, e_cut, _)) = cached else {
            return Vec::new();
        };
        let f_ntff_ghz = h_cut.freqs_hz.first().copied().unwrap_or(0.0) * 1e-9;
        let to_polar = |res: &FarFieldResult| -> Vec<[f64; 2]> {
            let n = res.directivity_dbi.len();
            if n < 2 {
                return Vec::new();
            }
            let step = 360.0 / ((n - 1) as f64);
            res.directivity_dbi
                .iter()
                .enumerate()
                .map(|(i, &d)| [(i as f64) * step, d])
                .collect()
        };
        vec![PolarPlotData {
            title: format!("Polar Radiation Pattern @ {f_ntff_ghz:.2} GHz"),
            unit_label: "dBi".to_owned(),
            floor_db: -30.0,
            ceil_db: None,
            series: vec![
                PolarPlotSeries::solid("H-Plane (XZ, φ=0°/180°)", to_polar(&h_cut)),
                PolarPlotSeries::dashed("E-Plane (YZ, φ=90°/270°)", to_polar(&e_cut)),
            ],
        }]
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        let cached = self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let (_, _, Some(sphere)) = cached? else {
            return None;
        };
        if sphere.directivity_dbi.len() != SLOT_SPHERE_N_THETA * SLOT_SPHERE_N_PHI {
            return None;
        }
        let freq_hz = sphere.freqs_hz.first().copied().unwrap_or(0.0);
        let theta_rad: Vec<f64> = (0..SLOT_SPHERE_N_THETA)
            .map(|it| PI * (it as f64) / ((SLOT_SPHERE_N_THETA - 1) as f64))
            .collect();
        let phi_rad: Vec<f64> = (0..SLOT_SPHERE_N_PHI)
            .map(|ip| 2.0 * PI * (ip as f64) / ((SLOT_SPHERE_N_PHI - 1) as f64))
            .collect();
        Some(RadiationPattern3D {
            title: format!("Slot Antenna 3D Lobe @ {:.2} GHz", freq_hz * 1e-9),
            freq_hz,
            n_theta: SLOT_SPHERE_N_THETA,
            n_phi: SLOT_SPHERE_N_PHI,
            theta_rad,
            phi_rad,
            directivity_dbi: sphere.directivity_dbi,
            radiated_power_w: sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some(self.ntff_probe.center_cells()),
        })
    }
}
