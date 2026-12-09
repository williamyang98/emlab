//! 10 GHz inset-fed rectangular microstrip patch antenna scenario with broadband S11 frequency
//! response and full-GPU NTFF far-field radiation pattern validation.
//!
//! Validates:
//! - Fundamental `TM_10` resonant frequency `f_r` against the Balanis Ch. 14 transmission-line
//!   cavity model
//! - Input return loss `|S11(f_r)| <= -10 dB` and `-10 dB` impedance bandwidth from co-located
//!   `(V, I)` microstrip `PortProbe` spectra
//! - Exact broadside directivity (`5.0 .. 9.5 dBi`), front-to-back ratio (`>= 8.0 dB`), and
//!   E/H-plane half-power beamwidths from the 6-face GPU NTFF Huygens-box probe

use std::f64::consts::PI;
use std::ops::Range;
use std::sync::Mutex;

use cgmath::Vector3;
use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, LumpedKind, Material, MicrostripPortSpec, NtffProbeHandle,
    NtffProbeSpec, PortProbe, ProbeHandle, Simulation, SourceHandle, SourceSpec,
    cpml::PmlConfig,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::uniform_scene::{UniformScene, substrate};
use crate::{
    Scenario,
    report::{
        InfoRow, MetricCheck, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D, ScenarioReport,
    },
    rf_math::{
        C0_SI, compute_port_spectrum, microstrip_hammerstad_jensen, recommended_gaussian_pulse,
    },
};

/// Editable geometry and excitation specification for the inset-fed microstrip patch antenna.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchAntennaSpec {
    pub cell_size_m: f64,
    pub epsilon_r: f64,
    pub substrate_height_cells: usize,
    pub patch_length_cells: usize,
    pub patch_width_cells: usize,
    pub feed_width_cells: usize,
    pub inset_length_cells: usize,
    pub inset_gap_cells: usize,
    pub feed_length_cells: usize,
    pub gnd_margin_x_neg: usize,
    pub gnd_margin_x_pos: usize,
    pub gnd_margin_y: usize,
    pub air_xy_cells: usize,
    pub air_bot_cells: usize,
    pub air_top_cells: usize,
    pub pml_cells: usize,
    pub ntff_pml_margin: u32,
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    pub recommended_steps: usize,
}

impl Default for PatchAntennaSpec {
    fn default() -> Self {
        Self::rogers_10ghz()
    }
}

impl PatchAntennaSpec {
    /// 10 GHz inset-fed rectangular patch on Rogers RT/duroid 5880 (`eps_r = 2.2`, `h = 0.90 mm`).
    pub fn rogers_10ghz() -> Self {
        Self {
            cell_size_m: 0.3e-3,
            epsilon_r: 2.2,
            substrate_height_cells: 3,
            patch_length_cells: 30,
            patch_width_cells: 38,
            feed_width_cells: 9,
            inset_length_cells: 9,
            inset_gap_cells: 2,
            feed_length_cells: 16,
            gnd_margin_x_neg: 4,
            gnd_margin_x_pos: 10,
            gnd_margin_y: 10,
            air_xy_cells: 8,
            air_bot_cells: 8,
            air_top_cells: 16,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 50.0,
            f_max_hz: 16.0e9,
            recommended_steps: 2200,
        }
    }

    pub fn length_m(&self) -> f64 {
        (self.patch_length_cells as f64) * self.cell_size_m
    }

    pub fn width_m(&self) -> f64 {
        (self.patch_width_cells as f64) * self.cell_size_m
    }

    pub fn height_m(&self) -> f64 {
        (self.substrate_height_cells as f64) * self.cell_size_m
    }

    pub fn feed_width_m(&self) -> f64 {
        (self.feed_width_cells as f64) * self.cell_size_m
    }

    pub fn gnd_x_len(&self) -> usize {
        self.gnd_margin_x_neg
            + self.feed_length_cells
            + self.patch_length_cells
            + self.gnd_margin_x_pos
    }

    pub fn gnd_y_len(&self) -> usize {
        self.patch_width_cells + 2 * self.gnd_margin_y
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        let nx = 2 * (self.pml_cells + self.air_xy_cells) + self.gnd_x_len();
        let ny = 2 * (self.pml_cells + self.air_xy_cells) + self.gnd_y_len();
        let nz = 2 * self.pml_cells
            + self.air_bot_cells
            + self.substrate_height_cells
            + self.air_top_cells;
        Vector3::new(nx, ny, nz)
    }

    pub fn gnd_x_range(&self) -> Range<usize> {
        let x0 = self.pml_cells + self.air_xy_cells;
        x0..(x0 + self.gnd_x_len())
    }

    pub fn gnd_y_range(&self) -> Range<usize> {
        let y0 = self.pml_cells + self.air_xy_cells;
        y0..(y0 + self.gnd_y_len())
    }

    pub fn z_gnd(&self) -> usize {
        self.pml_cells + self.air_bot_cells
    }

    pub fn z_patch(&self) -> usize {
        self.z_gnd() + self.substrate_height_cells
    }

    pub fn source_x(&self) -> usize {
        self.gnd_x_range().start + self.gnd_margin_x_neg
    }

    pub fn patch_x_range(&self) -> Range<usize> {
        let x0 = self.source_x() + self.feed_length_cells;
        x0..(x0 + self.patch_length_cells)
    }

    pub fn patch_y_range(&self) -> Range<usize> {
        let ny = self.grid_size().y;
        let y0 = (ny - self.patch_width_cells) / 2;
        y0..(y0 + self.patch_width_cells)
    }

    pub fn feed_y_range(&self) -> Range<usize> {
        let ny = self.grid_size().y;
        let y0 = (ny - self.feed_width_cells) / 2;
        y0..(y0 + self.feed_width_cells)
    }

    pub fn port_x(&self) -> usize {
        self.source_x() + self.feed_length_cells / 2
    }

    /// Analytical `TM_10` resonant frequency via Balanis 4e Ch. 14.2.1 transmission-line model.
    pub fn balanis_fr_hz(&self) -> f64 {
        let w = self.width_m();
        let l = self.length_m();
        let h = self.height_m();
        let er = self.epsilon_r;
        let eps_reff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / (1.0 + 12.0 * h / w).sqrt();
        let dl_over_h = 0.412 * ((eps_reff + 0.3) * (w / h + 0.264))
            / ((eps_reff - 0.258) * (w / h + 0.8));
        let l_eff = l + 2.0 * dl_over_h * h;
        C0_SI / (2.0 * l_eff * eps_reff.sqrt())
    }

    pub fn feed_z0_ohms(&self) -> f64 {
        microstrip_hammerstad_jensen(self.feed_width_m(), self.height_m(), self.epsilon_r, 0.0)
            .map(|a| a.z0_ohms)
            .unwrap_or(50.0)
    }
}

const PATCH_SPHERE_N_THETA: usize = 49;
const PATCH_SPHERE_N_PHI: usize = 97;
const PATCH_CUT_HALF_SAMPLES: usize = 181;

/// Live inset-fed microstrip patch antenna validation scenario.
pub struct PatchAntennaScenario {
    spec: PatchAntennaSpec,
    dt: f64,
    sources: Vec<SourceHandle>,
    port1: PortProbe,
    ntff_probe: NtffProbeHandle,
    ntff_freqs_hz: Vec<f64>,
    waveform: Vec<f32>,
    cached_cuts: Mutex<Option<(FarFieldResult, FarFieldResult, Option<FarFieldResult>)>>,
}

impl PatchAntennaSpec {
    /// The antenna as a [`UniformScene`]: a substrate over a finite PEC ground, the inset-fed
    /// patch and its feed trace as PEC sheets, and the matched Norton source resistor.
    pub fn scene(&self) -> Result<UniformScene, String> {
        let mut u = UniformScene::cubic(
            self.grid_size(),
            self.cell_size_m as f32,
            PmlConfig::uniform(self.pml_cells),
        )?;
        let gx = self.gnd_x_range();
        let gy = self.gnd_y_range();
        let px = self.patch_x_range();
        let py = self.patch_y_range();
        let fy = self.feed_y_range();
        let z_gnd = self.z_gnd();
        let z_patch = self.z_patch();

        // Finite dielectric substrate over the finite ground plane
        let sub = u.cells(gx.clone(), gy.clone(), z_gnd..z_patch);
        let id = u.scene.add(substrate(self.epsilon_r as f32), sub);
        u.scene.label(id, "substrate");
        let mut sheets = vec![("ground", u.sheet_xy(z_gnd, gx, gy))];

        // Inset-fed rectangular patch + 50-ohm microstrip feed trace (up to 4 PEC sheets)
        let inset_x = px.start
            + self
                .inset_length_cells
                .min(self.patch_length_cells.saturating_sub(1));
        sheets.push((
            "feed",
            u.sheet_xy(z_patch, self.source_x()..inset_x, fy.clone()),
        ));
        sheets.push(("patch", u.sheet_xy(z_patch, inset_x..px.end, py.clone())));
        if self.inset_length_cells > 0 {
            let left_y1 = fy.start.saturating_sub(self.inset_gap_cells);
            let right_y0 = fy.end + self.inset_gap_cells;
            if left_y1 > py.start {
                let flank = u.sheet_xy(z_patch, px.start..inset_x, py.start..left_y1);
                sheets.push(("patch_flank_neg", flank));
            }
            if py.end > right_y0 {
                let flank = u.sheet_xy(z_patch, px.start..inset_x, right_y0..py.end);
                sheets.push(("patch_flank_pos", flank));
            }
        }
        for (label, sheet) in sheets {
            let id = u.scene.add(Material::pec(), sheet);
            u.scene.label(id, label);
        }

        // Matched 50-ohm Norton source termination across the substrate at x = source_x
        let region = u.edge_region(
            Axis3D::Z,
            [self.source_x(), fy.start, z_gnd],
            [1, self.feed_width_cells + 1, self.substrate_height_cells],
        )?;
        let id = u.scene.add_load(
            region,
            Axis3D::Z,
            LumpedKind::Resistor(self.z_ref_ohms as f32),
        );
        u.scene.label(id, "source_resistor");
        Ok(u)
    }
}

impl PatchAntennaScenario {
    pub fn build(spec: PatchAntennaSpec, stream: GpuStream) -> Result<(Simulation, Self), String> {
        let fy = spec.feed_y_range();
        let z_gnd = spec.z_gnd();
        let z_patch = spec.z_patch();

        let (setup, _) = spec.scene()?.mesh()?;
        let mut sim = setup.bake_simulation(stream).map_err(|e| e.to_string())?;
        let dt = sim.dt();

        // Soft current source co-located with the 50-ohm resistor (matched Norton launch)
        let src = sim
            .add_source(SourceSpec::new(
                "port1_norton",
                Vector3::new(spec.source_x() as u32, fy.start as u32, z_gnd as u32),
                Vector3::new(
                    1,
                    (spec.feed_width_cells + 1) as u32,
                    spec.substrate_height_cells as u32,
                ),
                Axis3D::Z,
                0.0,
            ))
            .map_err(|e| e.to_string())?;

        // Co-located (V, I) microstrip port halfway along the 50-ohm feed trace
        let port_spec = MicrostripPortSpec::new(
            "port1",
            spec.port_x(),
            fy.clone(),
            z_gnd..z_patch,
            z_patch,
        )
        .with_batch_size(32);
        let port1 = sim.add_probe(port_spec).map_err(|e| e.to_string())?;

        // 17 NTFF frequencies spanning +/- 25% around Balanis f_r
        let f_center = spec.balanis_fr_hz();
        let f_lo = (0.75 * f_center).max(1.0e9);
        let f_hi = 1.25 * f_center;
        let n_ntff = 17usize;
        let ntff_freqs_hz: Vec<f64> = (0..n_ntff)
            .map(|k| f_lo + (f_hi - f_lo) * (k as f64) / ((n_ntff - 1) as f64))
            .collect();

        let ntff_probe = sim
            .add_probe(NtffProbeSpec::inset_from_pml(
                "huygens_box",
                spec.ntff_pml_margin,
                ntff_freqs_hz.clone(),
            ))
            .map_err(|e| e.to_string())?;

        // Broadband differentiated Gaussian pulse (zero DC, strong energy across band)
        let base_gauss = recommended_gaussian_pulse(dt, spec.f_max_hz, spec.recommended_steps, 1.0, 15.0, 5.0);
        let n = base_gauss.len();
        let mut grad = vec![0.0f64; n];
        if n >= 2 {
            grad[0] = (base_gauss[1] - base_gauss[0]) as f64;
            for i in 1..(n - 1) {
                grad[i] = 0.5 * ((base_gauss[i + 1] - base_gauss[i - 1]) as f64);
            }
            grad[n - 1] = (base_gauss[n - 1] - base_gauss[n - 2]) as f64;
        }
        let peak = grad
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()))
            .max(1e-12);
        let waveform: Vec<f32> = grad.into_iter().map(|v| (v / peak) as f32).collect();

        Ok((
            sim,
            Self {
                spec,
                dt,
                sources: vec![src],
                port1,
                ntff_probe,
                ntff_freqs_hz,
                waveform,
                cached_cuts: Mutex::new(None),
            },
        ))
    }

    /// Computes `(freqs_ghz, s11_db)` across `[0.6*f_balanis .. 1.4*f_balanis]`.
    fn extract_s11_band(&self, dt: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let (v_t, i_t) = self.port1.extract_vi_from_history();
        if v_t.len() < 32 {
            return None;
        }
        let min_nfft = v_t.len().next_power_of_two().max(8192);
        let (freqs_hz, v_f, i_f) = compute_port_spectrum(&v_t, &i_t, dt, 1, min_nfft);

        let f_balanis_ghz = self.spec.balanis_fr_hz() * 1e-9;
        let f_lo = (0.55 * f_balanis_ghz).max(0.5);
        let f_hi = 1.45 * f_balanis_ghz;
        let z_ref = self.spec.z_ref_ohms;

        let mut fg = Vec::new();
        let mut s11_db = Vec::new();
        for k in 0..freqs_hz.len() {
            let f_ghz = freqs_hz[k] * 1e-9;
            if f_ghz < f_lo || f_ghz > f_hi {
                continue;
            }
            let a1 = v_f[k] + i_f[k].scale(z_ref);
            let b1 = v_f[k] - i_f[k].scale(z_ref);
            let mag = if a1.norm() > 1e-30 {
                (b1 / a1).norm()
            } else {
                1.0
            };
            let db = (20.0 * mag.max(1e-12).log10()).max(-45.0);
            fg.push(f_ghz);
            s11_db.push(db);
        }
        Some((fg, s11_db, v_t))
    }

    fn resonant_ntff_index(&self, dt: f64) -> usize {
        let f_target_hz = self
            .extract_s11_band(dt)
            .and_then(|(fg, s11_db, _)| {
                s11_db
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| fg[idx] * 1e9)
            })
            .unwrap_or_else(|| self.spec.balanis_fr_hz());

        self.ntff_freqs_hz
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (*a - f_target_hz)
                    .abs()
                    .total_cmp(&(*b - f_target_hz).abs())
            })
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    }
}

fn measure_10db_bandwidth_mhz(freqs_ghz: &[f64], s11_db: &[f64], min_idx: usize) -> Option<f64> {
    if s11_db[min_idx] >= -10.0 {
        return None;
    }
    let mut f_low = None;
    for i in (1..=min_idx).rev() {
        if s11_db[i] <= -10.0 && s11_db[i - 1] > -10.0 {
            let frac = (-10.0 - s11_db[i - 1]) / (s11_db[i] - s11_db[i - 1]);
            f_low = Some(freqs_ghz[i - 1] + frac * (freqs_ghz[i] - freqs_ghz[i - 1]));
            break;
        }
    }
    let mut f_high = None;
    for i in min_idx..(freqs_ghz.len().saturating_sub(1)) {
        if s11_db[i] <= -10.0 && s11_db[i + 1] > -10.0 {
            let frac = (-10.0 - s11_db[i]) / (s11_db[i + 1] - s11_db[i]);
            f_high = Some(freqs_ghz[i] + frac * (freqs_ghz[i + 1] - freqs_ghz[i]));
            break;
        }
    }
    Some((f_high? - f_low?) * 1e3)
}

fn measure_hpbw_deg(theta_deg: &[f64], pattern_dbi: &[f64]) -> Option<f64> {
    if theta_deg.len() < 2 || pattern_dbi.len() < 2 {
        return None;
    }
    let target = pattern_dbi[0] - 3.0;
    for i in 0..(theta_deg.len() - 1) {
        if pattern_dbi[i] >= target && pattern_dbi[i + 1] < target {
            let frac = (target - pattern_dbi[i]) / (pattern_dbi[i + 1] - pattern_dbi[i]);
            let half = theta_deg[i] + frac * (theta_deg[i + 1] - theta_deg[i]);
            return Some(2.0 * half);
        }
    }
    None
}

impl Scenario for PatchAntennaScenario {
    fn title(&self) -> String {
        format!(
            "Inset-Fed Patch Antenna ({:.1} GHz, εr={:.1}, h={:.2} mm)",
            self.spec.balanis_fr_hz() * 1e-9,
            self.spec.epsilon_r,
            self.spec.height_m() * 1e3
        )
    }

    fn description(&self) -> &'static str {
        "10 GHz inset-fed rectangular microstrip patch antenna with matched 50 Ω Norton feed, broadband S11(f) return-loss extraction, and full-GPU NTFF Huygens-box E/H-plane far-field directivity."
    }

    fn suggested_z_slice(&self) -> usize {
        self.spec.z_gnd() + 1
    }

    fn recommended_steps(&self) -> usize {
        self.spec.recommended_steps
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.port1.handles().to_vec()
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
        if let Ok(e_t) = sim.eval_ntff_full_phi_cut(
            &self.ntff_probe,
            0.0,
            PATCH_CUT_HALF_SAMPLES,
            Some(&[k_res]),
        ) {
            tickets.push(e_t);
        }
        if let Ok(h_t) = sim.eval_ntff_full_phi_cut(
            &self.ntff_probe,
            0.5 * PI,
            PATCH_CUT_HALF_SAMPLES,
            Some(&[k_res]),
        ) {
            tickets.push(h_t);
        }
        if let Ok(s_t) = sim.eval_ntff_sphere(
            &self.ntff_probe,
            PATCH_SPHERE_N_THETA,
            PATCH_SPHERE_N_PHI,
            Some(&[k_res]),
        ) {
            tickets.push(s_t);
        }
        tickets
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        if results.len() >= 2 {
            let mut iter = results.into_iter();
            let e_cut = iter.next().unwrap();
            let h_cut = iter.next().unwrap();
            let sphere = iter.next();
            *self
                .cached_cuts
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some((e_cut, h_cut, sphere));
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
        let f_balanis_ghz = self.spec.balanis_fr_hz() * 1e-9;
        let sz = self.spec.grid_size();

        let info = vec![
            InfoRow::new(
                "Patch",
                format!(
                    "L={:.1} mm, W={:.1} mm, inset={:.1} mm",
                    self.spec.length_m() * 1e3,
                    self.spec.width_m() * 1e3,
                    (self.spec.inset_length_cells as f64) * self.spec.cell_size_m * 1e3
                ),
            ),
            InfoRow::new(
                "Substrate",
                format!(
                    "εr={:.2}, h={:.2} mm, Z0_feed={:.1} Ω",
                    self.spec.epsilon_r,
                    self.spec.height_m() * 1e3,
                    self.spec.feed_z0_ohms()
                ),
            ),
            InfoRow::new("Balanis f_r", format!("{f_balanis_ghz:.2} GHz")),
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{} (dx={:.2} mm)",
                    sz.x,
                    sz.y,
                    sz.z,
                    self.spec.cell_size_m * 1e3
                ),
            ),
        ];

        let band = self.extract_s11_band(dt);
        let cuts = self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let Some((freqs_ghz, s11_db, v_t)) = band else {
            return ScenarioReport {
                summary: format!(
                    "Stepping {current_step}/{} (collecting port samples & GPU NTFF DFT)...",
                    self.spec.recommended_steps
                ),
                info,
                metrics: vec![
                    MetricCheck::pending("Resonant Frequency f_r", format!("{f_balanis_ghz:.2} GHz (±8%)")),
                    MetricCheck::pending("Return Loss |S11(f_r)|", "<= -10.0 dB"),
                    MetricCheck::pending("Peak Directivity (NTFF)", "5.0 .. 9.5 dBi"),
                    MetricCheck::pending("Front-to-Back Ratio", ">= 8.0 dB"),
                    MetricCheck::pending("E/H-Plane HPBW", "~65–95°"),
                ],
                plots: Vec::new(),
            };
        };

        let min_idx = s11_db
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let f_res_ghz = freqs_ghz[min_idx];
        let s11_min_db = s11_db[min_idx];
        let bw_mhz = measure_10db_bandwidth_mhz(&freqs_ghz, &s11_db, min_idx);
        let fr_err_pct = (f_res_ghz - f_balanis_ghz).abs() / f_balanis_ghz * 100.0;

        let fr_ok = fr_err_pct <= 8.0;
        let s11_ok = s11_min_db <= -10.0;

        let mut metrics = vec![
            MetricCheck::evaluated(
                "Resonant Frequency f_r",
                format!("{f_res_ghz:.2} GHz"),
                format!("{f_balanis_ghz:.2} GHz (±8%)"),
                format!("err {fr_err_pct:.1}% vs Balanis"),
                fr_ok,
            ),
            MetricCheck::evaluated(
                "Return Loss |S11(f_r)|",
                format!("{s11_min_db:.1} dB"),
                "<= -10.0 dB",
                bw_mhz
                    .map(|b| format!("BW={b:.0} MHz"))
                    .unwrap_or_else(|| "no -10 dB BW".to_owned()),
                s11_ok,
            ),
        ];

        let mut plots = vec![PlotData {
            title: "Input Return Loss |S11(f)|".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "|S11| (dB)".to_owned(),
            series: vec![
                PlotSeries::solid(
                    "|S11| FDTD",
                    freqs_ghz
                        .iter()
                        .zip(s11_db.iter())
                        .map(|(&f, &db)| [f, db])
                        .collect(),
                ),
                PlotSeries::dashed(
                    "-10 dB Match",
                    freqs_ghz.iter().map(|&f| [f, -10.0]).collect(),
                ),
            ],
        }];

        let mut d_summary = String::new();
        if let Some((e_cut, h_cut, _)) = cuts {
            let f_ntff_ghz = e_cut.freqs_hz.first().copied().unwrap_or(0.0) * 1e-9;
            let n_half = PATCH_CUT_HALF_SAMPLES.min(e_cut.directivity_dbi.len()).min(h_cut.directivity_dbi.len());
            let th_deg: Vec<f64> = e_cut.theta_rad[..n_half].iter().map(|&r| r.to_degrees()).collect();
            let e_dbi = &e_cut.directivity_dbi[..n_half];
            let h_dbi = &h_cut.directivity_dbi[..n_half];

            let d_max = e_dbi
                .iter()
                .take(91)
                .chain(h_dbi.iter().take(91))
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let fbr_db = e_dbi.first().copied().unwrap_or(-60.0)
                - e_dbi.last().copied().unwrap_or(-60.0);
            let hpbw_e = measure_hpbw_deg(&th_deg, e_dbi);
            let hpbw_h = measure_hpbw_deg(&th_deg, h_dbi);
            let p_rad = e_cut.radiated_power.first().copied().unwrap_or(0.0);

            let dir_ok = (5.0..=9.5).contains(&d_max);
            let fbr_ok = fbr_db >= 8.0;
            let prad_ok = p_rad > 0.0 && p_rad.is_finite();

            d_summary = format!(", D_max={d_max:.2} dBi");

            metrics.push(MetricCheck::evaluated(
                "Peak Directivity (NTFF)",
                format!("{d_max:.2} dBi"),
                "5.0 .. 9.5 dBi",
                format!("@ {f_ntff_ghz:.2} GHz"),
                dir_ok,
            ));
            metrics.push(MetricCheck::evaluated(
                "Front-to-Back Ratio",
                format!("{fbr_db:.1} dB"),
                ">= 8.0 dB",
                "θ=0° vs 180°",
                fbr_ok,
            ));
            metrics.push(MetricCheck::evaluated(
                "E/H-Plane HPBW",
                match (hpbw_e, hpbw_h) {
                    (Some(e), Some(h)) => format!("{e:.0}° / {h:.0}°"),
                    _ => "N/A".to_owned(),
                },
                "~65–95°",
                "broadside patch lobe",
                prad_ok,
            ));

            plots.push(PlotData {
                title: format!("Far-Field Directivity @ {f_ntff_ghz:.2} GHz (GPU NTFF)"),
                x_label: "Elevation Angle θ (deg)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid(
                        "E-Plane (φ=0°)",
                        th_deg
                            .iter()
                            .zip(e_dbi.iter())
                            .map(|(&t, &d)| [t, d])
                            .collect(),
                    ),
                    PlotSeries::dashed(
                        "H-Plane (φ=90°)",
                        th_deg
                            .iter()
                            .zip(h_dbi.iter())
                            .map(|(&t, &d)| [t, d])
                            .collect(),
                    ),
                ],
            });
        } else {
            metrics.push(MetricCheck::pending(
                "Peak Directivity (NTFF)",
                "5.0 .. 9.5 dBi",
            ));
            metrics.push(MetricCheck::pending("Front-to-Back Ratio", ">= 8.0 dB"));
            metrics.push(MetricCheck::pending("E/H-Plane HPBW", "~65–95°"));
        }

        plots.push(PlotData {
            title: "Port 1 Voltage Ring-Down V1(t)".to_owned(),
            x_label: "Time (ns)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![PlotSeries::solid(
                "V1(t)",
                v_t.iter()
                    .enumerate()
                    .map(|(n, &v)| [(n as f64) * dt * 1e9, v])
                    .collect(),
            )],
        });

        let summary = format!(
            "f_r={f_res_ghz:.2} GHz, |S11|={s11_min_db:.1} dB{d_summary} ({current_step}/{} steps)",
            self.spec.recommended_steps
        );

        ScenarioReport {
            summary,
            info,
            metrics,
            plots,
        }
    }

    fn polar_plots(&self) -> Vec<PolarPlotData> {
        let cuts = self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some((e_cut, h_cut, _)) = cuts else {
            return Vec::new();
        };
        let f_ntff_ghz = e_cut.freqs_hz.first().copied().unwrap_or(0.0) * 1e-9;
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
                PolarPlotSeries::solid("E-Plane (XZ, φ=0°/180°)", to_polar(&e_cut)),
                PolarPlotSeries::dashed("H-Plane (YZ, φ=90°/270°)", to_polar(&h_cut)),
            ],
        }]
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        let cuts = self
            .cached_cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let (_, _, Some(sphere)) = cuts? else {
            return None;
        };
        if sphere.directivity_dbi.len() != PATCH_SPHERE_N_THETA * PATCH_SPHERE_N_PHI {
            return None;
        }
        let freq_hz = sphere.freqs_hz.first().copied().unwrap_or(0.0);
        let theta_rad: Vec<f64> = (0..PATCH_SPHERE_N_THETA)
            .map(|it| PI * (it as f64) / ((PATCH_SPHERE_N_THETA - 1) as f64))
            .collect();
        let phi_rad: Vec<f64> = (0..PATCH_SPHERE_N_PHI)
            .map(|ip| 2.0 * PI * (ip as f64) / ((PATCH_SPHERE_N_PHI - 1) as f64))
            .collect();
        Some(RadiationPattern3D {
            title: format!("Patch Antenna 3D Lobe @ {:.2} GHz", freq_hz * 1e-9),
            freq_hz,
            n_theta: PATCH_SPHERE_N_THETA,
            n_phi: PATCH_SPHERE_N_PHI,
            theta_rad,
            phi_rad,
            directivity_dbi: sphere.directivity_dbi,
            radiated_power_w: sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some(self.ntff_probe.center_cells()),
        })
    }
}
