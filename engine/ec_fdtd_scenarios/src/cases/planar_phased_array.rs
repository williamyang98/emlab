//! 2D Planar Microstrip Patch Phased Array (`M × N`) validation scenario with finite ground plane,
//! Rogers RO4350B dielectric substrate, coaxial probe feeds, near-field wavefront probes, and
//! full-GPU NTFF 3D sphere + elevation (`phi_cut`) + azimuth (`theta_cut`) far-field validation.
//!
//! Validates 2D electronic beam steering in both elevation (`theta_0`) and azimuth (`phi_0`)
//! against the closed-form Balanis planar Array Factor × rectangular patch Element Factor
//! (C. A. Balanis, *Antenna Theory*, 4th ed., Ch. 6.10 & Ch. 14.2).

use std::{f64::consts::PI, ops::Range, sync::Mutex};

use cgmath::Vector3;
use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, LumpedKind, Material, NtffProbeHandle, NtffProbeSpec,
    cpml::PmlConfig,
    field_component::FieldComponent,
    probes::{ProbeHandle, ProbeSpec},
    runner::{SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};
use ndarray::Array2;

use crate::uniform_scene::{UniformScene, substrate};
use crate::{
    Scenario,
    cases::phased_array::ArrayTaper,
    report::{
        InfoRow, MetricCheck, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D, ScenarioReport,
    },
    rf_math::{C0_SI, Complex64},
};

const PLANAR_CUT_SAMPLES: usize = 181;
const PLANAR_SPHERE_N_THETA: usize = 49;
const PLANAR_SPHERE_N_PHI: usize = 97;
const RAMP_CYCLES: f64 = 2.0;
const TOTAL_CYCLES: f64 = 14.0;
const PATTERN_FLOOR_DB: f64 = -35.0;

/// Editable specification for a 2D `M × N` planar microstrip patch phased array in the XY plane.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarPhasedArraySpec {
    pub label: String,
    pub freq_hz: f64,
    pub cell_size_m: f64,
    pub epsilon_r: f64,
    pub substrate_height_cells: usize,
    pub patch_length_cells: usize,
    pub patch_width_cells: usize,
    pub nx_elements: usize,
    pub ny_elements: usize,
    pub spacing_wavelengths: f64,
    pub taper: ArrayTaper,
    /// Target elevation steering angle from `+Z` in degrees (`[0, 60]`).
    pub steer_theta_deg: f64,
    /// Target azimuth steering angle from `+X` toward `+Y` in degrees (`[-180, 180]`).
    pub steer_phi_deg: f64,
    pub gnd_margin_xy: usize,
    pub air_xy_cells: usize,
    pub air_bot_cells: usize,
    pub air_top_cells: usize,
    pub pml_cells: usize,
    pub ntff_pml_margin: u32,
}

impl PlanarPhasedArraySpec {
    /// 4×4 broadside planar patch array on Rogers RO4350B (`ε_r = 3.55`, `d = λ/2`, `θ₀ = 0°`).
    pub fn broadside_4x4() -> Self {
        Self {
            label: "4×4 Planar Patch Array — Broadside (θ₀ = 0°)".to_owned(),
            freq_hz: 10.0e9,
            cell_size_m: 0.75e-3,
            epsilon_r: 3.55,
            substrate_height_cells: 2,
            patch_length_cells: 10,
            patch_width_cells: 12,
            nx_elements: 4,
            ny_elements: 4,
            spacing_wavelengths: 0.5,
            taper: ArrayTaper::Uniform,
            steer_theta_deg: 0.0,
            steer_phi_deg: 0.0,
            gnd_margin_xy: 8,
            air_xy_cells: 6,
            air_bot_cells: 6,
            air_top_cells: 14,
            pml_cells: 8,
            ntff_pml_margin: 2,
        }
    }

    /// 4×4 2D diagonally steered planar patch array (`d = λ/2`, `θ₀ = 30°`, `φ₀ = 45°`).
    pub fn steered_30_45_4x4() -> Self {
        Self {
            label: "4×4 Planar Patch Array — 2D Steered (θ₀ = 30°, φ₀ = 45°)".to_owned(),
            steer_theta_deg: 30.0,
            steer_phi_deg: 45.0,
            ..Self::broadside_4x4()
        }
    }

    pub fn wavelength_m(&self) -> f64 {
        C0_SI / self.freq_hz
    }

    pub fn spacing_cells(&self) -> usize {
        (self.spacing_wavelengths * self.wavelength_m() / self.cell_size_m)
            .round()
            .max((self.patch_length_cells.max(self.patch_width_cells) + 2) as f64) as usize
    }

    /// Progressive phase shifts `(beta_x, beta_y)` in radians for steering to `(steer_theta_deg, steer_phi_deg)`.
    pub fn progressive_phases_rad(&self) -> (f64, f64) {
        let k0 = 2.0 * PI / self.wavelength_m();
        let d_m = (self.spacing_cells() as f64) * self.cell_size_m;
        let th = self.steer_theta_deg.to_radians();
        let ph = self.steer_phi_deg.to_radians();
        let beta_x = -k0 * d_m * th.sin() * ph.cos();
        let beta_y = -k0 * d_m * th.sin() * ph.sin();
        (beta_x, beta_y)
    }

    pub fn axis_weights(&self, n: usize) -> Vec<f64> {
        let n = n.max(1);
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
        if !self.cell_size_m.is_finite() || self.cell_size_m <= 0.0 {
            return Err("cell_size_m must be finite and > 0".to_owned());
        }
        if self.nx_elements < 2 || self.nx_elements > 6 || self.ny_elements < 2 || self.ny_elements > 6 {
            return Err("nx_elements and ny_elements must be in 2..=6".to_owned());
        }
        if !self.steer_theta_deg.is_finite() || !(0.0..=60.0).contains(&self.steer_theta_deg) {
            return Err("steer_theta_deg must be in [0, 60]".to_owned());
        }
        if !self.steer_phi_deg.is_finite() || !(-180.0..=180.0).contains(&self.steer_phi_deg) {
            return Err("steer_phi_deg must be in [-180, 180]".to_owned());
        }
        if self.epsilon_r < 1.0 {
            return Err("epsilon_r must be >= 1.0".to_owned());
        }
        Ok(())
    }

    pub fn grid_dims(&self) -> (Vector3<usize>, usize, usize, usize, usize, usize, usize) {
        let d = self.spacing_cells();
        let span_x = (self.nx_elements - 1) * d + self.patch_length_cells;
        let span_y = (self.ny_elements - 1) * d + self.patch_width_cells;
        let gnd_x_len = span_x + 2 * self.gnd_margin_xy;
        let gnd_y_len = span_y + 2 * self.gnd_margin_xy;
        let pad_xy = self.pml_cells + self.air_xy_cells;
        let nx = gnd_x_len + 2 * pad_xy;
        let ny = gnd_y_len + 2 * pad_xy;
        let z_gnd = self.pml_cells + self.air_bot_cells;
        let z_patch = z_gnd + self.substrate_height_cells;
        let nz = z_patch + self.air_top_cells + self.pml_cells;
        (
            Vector3::new(nx, ny, nz),
            pad_xy,
            pad_xy + gnd_x_len,
            pad_xy,
            pad_xy + gnd_y_len,
            z_gnd,
            z_patch,
        )
    }

    /// Elevation angle `theta` used for the azimuth cone cut (`eval_ntff_theta_cut`).
    pub fn azimuth_cut_theta_deg(&self) -> f64 {
        if self.steer_theta_deg >= 8.0 {
            self.steer_theta_deg
        } else {
            25.0
        }
    }
}

/// Analytical Balanis planar Array Factor × rectangular patch Element Factor (linear power, normalized).
fn analytical_planar_pattern_linear(
    spec: &PlanarPhasedArraySpec,
    theta_rad: f64,
    phi_rad: f64,
) -> f64 {
    let ct = theta_rad.cos();
    if ct <= 0.0 {
        return 0.0;
    }
    let st = theta_rad.sin();
    let (sp, cp) = phi_rad.sin_cos();

    let k0 = 2.0 * PI / spec.wavelength_m();
    let d_m = (spec.spacing_cells() as f64) * spec.cell_size_m;
    let (beta_x, beta_y) = spec.progressive_phases_rad();
    let wx = spec.axis_weights(spec.nx_elements);
    let wy = spec.axis_weights(spec.ny_elements);
    let cx = 0.5 * ((spec.nx_elements as f64) - 1.0);
    let cy = 0.5 * ((spec.ny_elements as f64) - 1.0);

    let psi_x = k0 * d_m * st * cp + beta_x;
    let psi_y = k0 * d_m * st * sp + beta_y;

    let mut af_x = Complex64::ZERO;
    for (m, &w) in wx.iter().enumerate() {
        af_x += Complex64::from_polar(w, ((m as f64) - cx) * psi_x);
    }
    let mut af_y = Complex64::ZERO;
    for (n, &w) in wy.iter().enumerate() {
        af_y += Complex64::from_polar(w, ((n as f64) - cy) * psi_y);
    }
    let af_pow = af_x.norm_sqr() * af_y.norm_sqr();

    // Rectangular patch cavity-model element factor (E-plane along X, H-plane along Y)
    let l_m = (spec.patch_length_cells as f64) * spec.cell_size_m;
    let w_m = (spec.patch_width_cells as f64) * spec.cell_size_m;
    let u_x = 0.5 * k0 * l_m * st * cp;
    let u_y = 0.5 * k0 * w_m * st * sp;
    let sinc_y = if u_y.abs() < 1e-9 {
        1.0
    } else {
        u_y.sin() / u_y
    };
    let ef_pow = u_x.cos().powi(2) * sinc_y.powi(2) * (ct * ct * cp * cp + sp * sp);

    af_pow * ef_pow
}

fn analytical_cut_dbi(
    spec: &PlanarPhasedArraySpec,
    theta_rad: &[f64],
    phi_rad: &[f64],
    peak_ref_dbi: f64,
) -> Vec<f64> {
    let lin: Vec<f64> = theta_rad
        .iter()
        .zip(phi_rad.iter())
        .map(|(&th, &ph)| analytical_planar_pattern_linear(spec, th, ph))
        .collect();
    let max_lin = lin.iter().copied().fold(1e-18_f64, f64::max);
    lin.into_iter()
        .map(|v| {
            let rel_db = 10.0 * (v / max_lin).max(1e-12).log10();
            (peak_ref_dbi + rel_db).max(PATTERN_FLOOR_DB)
        })
        .collect()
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
    let denom = (den_a * den_b).sqrt();
    if denom > 1e-15 { num / denom } else { 0.0 }
}

fn wrap_angle_diff_deg(a: f64, b: f64) -> f64 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

struct CachedNtffCuts {
    /// Full-360° elevation cut at `phi = steer_phi_deg` (361 points: `[0..181]` is `+phi0`, `[180..361]` is `phi0 + 180°`).
    elev_cut: FarFieldResult,
    /// Full-360° azimuth cone cut at `theta = azimuth_cut_theta_deg` (181 points, `phi in [0, 360°]`).
    azim_cut: FarFieldResult,
    /// Full 3D sphere (`49 × 97`) for 3D lobe overlay and global directivity.
    sphere: FarFieldResult,
}

/// Live 2D planar microstrip patch phased array validation scenario.
pub struct PlanarPhasedArrayScenario {
    spec: PlanarPhasedArraySpec,
    sources: Vec<SourceHandle>,
    nf_probes: Vec<ProbeHandle>,
    ntff_probe: NtffProbeHandle,
    cached_ntff: Mutex<Option<CachedNtffCuts>>,
    z_patch: usize,
    total_steps: usize,
    waveforms: Array2<f32>,
}

/// One patch of the planar array, in cells.
struct ArrayElement {
    mx: usize,
    my: usize,
    x: Range<usize>,
    y: Range<usize>,
    /// The (x, y) node of the vertical feed.
    feed: [usize; 2],
}

impl PlanarPhasedArraySpec {
    /// The patches row by row (`my` outer), each fed a quarter-length in from its `-x` edge.
    fn elements(&self) -> impl Iterator<Item = ArrayElement> + '_ {
        let (_, gnd_x0, _, gnd_y0, _, _, _) = self.grid_dims();
        let d = self.spacing_cells();
        let x_start = gnd_x0 + self.gnd_margin_xy;
        let y_start = gnd_y0 + self.gnd_margin_xy;
        let feed_dx = (self.patch_length_cells / 4).max(1);
        let feed_dy = self.patch_width_cells / 2;
        (0..self.ny_elements).flat_map(move |my| {
            (0..self.nx_elements).map(move |mx| {
                let x0 = x_start + mx * d;
                let y0 = y_start + my * d;
                ArrayElement {
                    mx,
                    my,
                    x: x0..x0 + self.patch_length_cells,
                    y: y0..y0 + self.patch_width_cells,
                    feed: [x0 + feed_dx, y0 + feed_dy],
                }
            })
        })
    }

    /// The array as a [`UniformScene`]: a substrate over a finite PEC ground, PEC patches, and a
    /// 50 Ω feed resistor across the substrate under each patch.
    pub fn scene(&self) -> Result<UniformScene, String> {
        self.validate()?;
        let (size, gnd_x0, gnd_x1, gnd_y0, gnd_y1, z_gnd, z_patch) = self.grid_dims();
        let mut u = UniformScene::cubic(
            size,
            self.cell_size_m as f32,
            PmlConfig::uniform(self.pml_cells),
        )?;

        let sub = u.cells(gnd_x0..gnd_x1, gnd_y0..gnd_y1, z_gnd..z_patch);
        let id = u.scene.add(substrate(self.epsilon_r as f32), sub);
        u.scene.label(id, "substrate");
        let ground = u.sheet_xy(z_gnd, gnd_x0..gnd_x1, gnd_y0..gnd_y1);
        let id = u.scene.add(Material::pec(), ground);
        u.scene.label(id, "ground");

        for e in self.elements() {
            let patch = u.sheet_xy(z_patch, e.x, e.y);
            let id = u.scene.add(Material::pec(), patch);
            u.scene.label(id, format!("patch_{}_{}", e.mx, e.my));
            let region = u.edge_region(
                Axis3D::Z,
                [e.feed[0], e.feed[1], z_gnd],
                [1, 1, self.substrate_height_cells],
            )?;
            let id = u
                .scene
                .add_load(region, Axis3D::Z, LumpedKind::Resistor(50.0));
            u.scene.label(id, format!("feed_{}_{}", e.mx, e.my));
        }
        Ok(u)
    }
}

impl PlanarPhasedArrayScenario {
    pub fn build(
        stream: GpuStream,
        spec: PlanarPhasedArraySpec,
    ) -> Result<(Simulation, Self), String> {
        spec.validate()?;
        let (size, gnd_x0, gnd_x1, gnd_y0, gnd_y1, z_gnd, z_patch) = spec.grid_dims();
        let d = spec.spacing_cells();
        let feed_coords: Vec<_> = spec
            .elements()
            .map(|e| (e.mx, e.my, e.feed[0], e.feed[1]))
            .collect();

        let (setup, _) = spec.scene()?.mesh()?;
        let mut sim = setup.bake_simulation(stream)?;

        let mut sources = Vec::with_capacity(feed_coords.len());
        for (mx, my, fx, fy) in &feed_coords {
            let src = sim.add_source(SourceSpec::new(
                format!("patch_{mx}_{my}"),
                Vector3::new(*fx as u32, *fy as u32, z_gnd as u32),
                Vector3::new(1, 1, spec.substrate_height_cells as u32),
                Axis3D::Z,
                0.0,
            ))?;
            sources.push(src);
        }

        // Distributed near-field co-pol (Vx) probes in the radiating +Z air region above the array
        let z_probe = (z_patch + 8).min(size.z - spec.pml_cells - 3);
        let xc = (gnd_x0 + gnd_x1) / 2;
        let yc = (gnd_y0 + gnd_y1) / 2;
        let probe_span_x = ((spec.nx_elements - 1) * d / 2).max(4);
        let probe_span_y = ((spec.ny_elements - 1) * d / 2).max(4);
        let probe_defs = [
            ("nf_center", xc, yc),
            ("nf_pos_x", (xc + probe_span_x).min(gnd_x1 - 2), yc),
            ("nf_neg_x", xc.saturating_sub(probe_span_x).max(gnd_x0 + 2), yc),
            ("nf_pos_y", xc, (yc + probe_span_y).min(gnd_y1 - 2)),
            ("nf_neg_y", xc, yc.saturating_sub(probe_span_y).max(gnd_y0 + 2)),
        ];
        let mut nf_probes = Vec::with_capacity(probe_defs.len());
        for (label, px, py) in probe_defs {
            nf_probes.push(sim.add_probe(ProbeSpec::point(
                label,
                FieldComponent::Voltage(Axis3D::X),
                Vector3::new(px as u32, py as u32, z_probe as u32),
            ))?);
        }

        // Closed 6-face GPU NTFF Huygens box enclosing the entire ground plane, dielectric, and patches
        let ntff_probe = sim.add_probe(NtffProbeSpec::inset_from_pml(
            "planar_array_ntff",
            spec.ntff_pml_margin,
            vec![spec.freq_hz],
        ))?;

        let dt = sim.dt();
        let steps_per_cycle = (1.0 / spec.freq_hz) / dt;
        let total_steps = (TOTAL_CYCLES * steps_per_cycle).ceil() as usize;
        let t_ramp = RAMP_CYCLES / spec.freq_hz;
        let omega = 2.0 * PI * spec.freq_hz;
        let (beta_x, beta_y) = spec.progressive_phases_rad();
        let wx = spec.axis_weights(spec.nx_elements);
        let wy = spec.axis_weights(spec.ny_elements);
        let cx = 0.5 * ((spec.nx_elements as f64) - 1.0);
        let cy = 0.5 * ((spec.ny_elements as f64) - 1.0);
        let w_max = wx
            .iter()
            .copied()
            .fold(1e-12_f64, f64::max)
            * wy.iter().copied().fold(1e-12_f64, f64::max);

        let mut waveforms = Array2::<f32>::zeros((sources.len(), total_steps));
        for step in 0..total_steps {
            let t = (step as f64) * dt;
            let ramp = 0.5 * (1.0 - (PI * (t / t_ramp).min(1.0)).cos());
            for (idx, &(mx, my, _, _)) in feed_coords.iter().enumerate() {
                let w = (wx[mx] * wy[my]) / w_max;
                let phase = ((mx as f64) - cx) * beta_x + ((my as f64) - cy) * beta_y;
                waveforms[[idx, step]] = (w * ramp * (omega * t + phase).sin()) as f32;
            }
        }

        Ok((
            sim,
            Self {
                spec,
                sources,
                nf_probes,
                ntff_probe,
                cached_ntff: Mutex::new(None),
                z_patch,
                total_steps,
                waveforms,
            },
        ))
    }

    pub fn spec(&self) -> &PlanarPhasedArraySpec {
        &self.spec
    }
}

impl Scenario for PlanarPhasedArrayScenario {
    fn title(&self) -> String {
        self.spec.label.clone()
    }

    fn description(&self) -> &'static str {
        "2D planar M×N microstrip patch phased array on a Rogers RO4350B dielectric + finite PEC ground plane with coaxial probe feeds and full-GPU NTFF elevation/azimuth/3D far-field validation."
    }

    fn suggested_z_slice(&self) -> usize {
        self.z_patch + 2
    }

    fn recommended_steps(&self) -> usize {
        self.total_steps
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.nf_probes.iter().collect()
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        vec![&self.ntff_probe]
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        if sim.current_step() == 0 {
            return Vec::new();
        }
        let phi0_rad = self.spec.steer_phi_deg.to_radians();
        let theta_cut_rad = self.spec.azimuth_cut_theta_deg().to_radians();
        let mut tickets = Vec::with_capacity(3);
        if let Ok(e_t) = sim.eval_ntff_full_phi_cut(
            &self.ntff_probe,
            phi0_rad,
            PLANAR_CUT_SAMPLES,
            Some(&[0]),
        ) {
            tickets.push(e_t);
        }
        if let Ok(a_t) = sim.eval_ntff_theta_cut(
            &self.ntff_probe,
            theta_cut_rad,
            PLANAR_CUT_SAMPLES,
            Some(&[0]),
        ) {
            tickets.push(a_t);
        }
        if let Ok(s_t) = sim.eval_ntff_sphere(
            &self.ntff_probe,
            PLANAR_SPHERE_N_THETA,
            PLANAR_SPHERE_N_PHI,
            Some(&[0]),
        ) {
            tickets.push(s_t);
        }
        tickets
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        if results.len() >= 3 {
            let mut it = results.into_iter();
            let elev_cut = it.next().unwrap();
            let azim_cut = it.next().unwrap();
            let sphere = it.next().unwrap();
            *self
                .cached_ntff
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(CachedNtffCuts {
                elev_cut,
                azim_cut,
                sphere,
            });
        }
    }

    fn on_reset(&self) {
        *self
            .cached_ntff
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

    fn evaluate(&self, current_step: usize, dt: f64) -> ScenarioReport {
        let (size, ..) = self.spec.grid_dims();
        let (bx, by) = self.spec.progressive_phases_rad();
        let info = vec![
            InfoRow::new(
                "Array",
                format!(
                    "{}×{} patches, d={:.2}λ ({} cells), β=({:+.1}°, {:+.1}°)",
                    self.spec.nx_elements,
                    self.spec.ny_elements,
                    self.spec.spacing_wavelengths,
                    self.spec.spacing_cells(),
                    bx.to_degrees(),
                    by.to_degrees()
                ),
            ),
            InfoRow::new(
                "Target Beam",
                format!(
                    "θ₀ = {:.1}°, φ₀ = {:.1}°",
                    self.spec.steer_theta_deg, self.spec.steer_phi_deg
                ),
            ),
            InfoRow::new(
                "Substrate",
                format!(
                    "ε_r = {:.2}, h = {:.2} mm, patch {}×{} cells",
                    self.spec.epsilon_r,
                    (self.spec.substrate_height_cells as f64) * self.spec.cell_size_m * 1e3,
                    self.spec.patch_length_cells,
                    self.spec.patch_width_cells
                ),
            ),
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{} (dx = {:.2} mm, f₀ = {:.1} GHz)",
                    size.x,
                    size.y,
                    size.z,
                    self.spec.cell_size_m * 1e3,
                    self.spec.freq_hz * 1e-9
                ),
            ),
        ];

        // Near-field wavefront probe waveforms (always available while stepping)
        let mut plots = Vec::new();
        let mut wave_series = Vec::new();
        let wave_labels = ["Center", "+X", "-X", "+Y", "-Y"];
        for (p, &lbl) in self.nf_probes.iter().zip(wave_labels.iter()) {
            let hist = p.history();
            if hist.len() >= 2 {
                let pts: Vec<[f64; 2]> = hist
                    .iter()
                    .enumerate()
                    .map(|(k, s)| [(k as f64) * dt * 1e9, s.value as f64])
                    .collect();
                wave_series.push(PlotSeries::solid(lbl, pts));
            }
        }

        let guard = self
            .cached_ntff
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ref ntff) = *guard else {
            if !wave_series.is_empty() {
                plots.push(PlotData {
                    title: "Near-Field Wavefront Probes Vx(t) Above Array".to_owned(),
                    x_label: "Time (ns)".to_owned(),
                    y_label: "Voltage (V)".to_owned(),
                    series: wave_series,
                });
            }
            let mut metrics = vec![
                MetricCheck::pending(
                    "Elevation Peak θ_peak",
                    format!("{:.1}° (±4.0°)", self.spec.steer_theta_deg),
                ),
                MetricCheck::pending("Peak Directivity D_max", "12.0 .. 20.5 dBi"),
                MetricCheck::pending("Front-to-Back Ratio", ">= 10.0 dB"),
                MetricCheck::pending("Elevation Pattern Corr", ">= 0.94"),
            ];
            if self.spec.steer_theta_deg >= 8.0 {
                metrics.insert(
                    1,
                    MetricCheck::pending(
                        "Azimuth Peak φ_peak",
                        format!("{:.1}° (±5.0°)", self.spec.steer_phi_deg),
                    ),
                );
            }
            return ScenarioReport {
                summary: format!(
                    "Stepping {current_step}/{} (accumulating GPU NTFF 3D/cut phasors)…",
                    self.total_steps
                ),
                info,
                metrics,
                plots,
            };
        };

        // 1. Elevation cut at phi = steer_phi_deg: first 181 samples are theta in [0°, 180°] at +phi0,
        //    next 180 samples are theta in (180°, 0°] at phi0 + 180°. Build signed theta in [-90°, +90°]
        //    for the +Z hemisphere comparison and Cartesian plot.
        let n_half = PLANAR_CUT_SAMPLES;
        let elev_dbi = &ntff.elev_cut.directivity_dbi;
        let elev_th = &ntff.elev_cut.theta_rad;
        let elev_ph = &ntff.elev_cut.phi_rad;

        // Signed elevation cut in +Z hemisphere: [-90°, 0°) from phi0+180° half, [0°, +90°] from +phi0 half
        let mut signed_th_deg = Vec::with_capacity(n_half);
        let mut signed_th_rad = Vec::with_capacity(n_half);
        let mut signed_ph_rad = Vec::with_capacity(n_half);
        let mut signed_sim_dbi = Vec::with_capacity(n_half);

        // Negative side (-90° .. -1°) from the second half (phi = phi0 + pi)
        let total_elev = elev_dbi.len();
        let half_90 = (n_half - 1) / 2;
        for k in (1..=half_90).rev() {
            let idx = total_elev.saturating_sub(k);
            if idx < total_elev {
                signed_th_deg.push(-elev_th[idx].to_degrees());
                signed_th_rad.push(elev_th[idx]);
                signed_ph_rad.push(elev_ph[idx]);
                signed_sim_dbi.push(elev_dbi[idx].max(PATTERN_FLOOR_DB));
            }
        }
        // Positive side (0° .. +90°) from the first half (phi = phi0)
        for idx in 0..=half_90 {
            if idx < total_elev {
                signed_th_deg.push(elev_th[idx].to_degrees());
                signed_th_rad.push(elev_th[idx]);
                signed_ph_rad.push(elev_ph[idx]);
                signed_sim_dbi.push(elev_dbi[idx].max(PATTERN_FLOOR_DB));
            }
        }

        let elev_peak_idx = signed_sim_dbi
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        let theta_peak_deg = signed_th_deg.get(elev_peak_idx).copied().unwrap_or(0.0);
        let elev_peak_dbi = signed_sim_dbi
            .get(elev_peak_idx)
            .copied()
            .unwrap_or(PATTERN_FLOOR_DB);

        let elev_ref_dbi =
            analytical_cut_dbi(&self.spec, &signed_th_rad, &signed_ph_rad, elev_peak_dbi);
        let sim_lin: Vec<f64> = signed_sim_dbi
            .iter()
            .map(|&d| 10.0_f64.powf((d - elev_peak_dbi) / 20.0))
            .collect();
        let ref_lin: Vec<f64> = elev_ref_dbi
            .iter()
            .map(|&d| 10.0_f64.powf((d - elev_peak_dbi) / 20.0))
            .collect();
        let elev_corr = pearson_corr(&sim_lin, &ref_lin);

        // 2. Azimuth cone cut at theta = azimuth_cut_theta_deg (phi in [0°, 360°])
        let az_dbi: Vec<f64> = ntff
            .azim_cut
            .directivity_dbi
            .iter()
            .map(|&d| d.max(PATTERN_FLOOR_DB))
            .collect();
        let az_ph_deg: Vec<f64> = ntff
            .azim_cut
            .phi_rad
            .iter()
            .map(|&p| p.to_degrees())
            .collect();
        let az_peak_idx = az_dbi
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        let phi_peak_deg = az_ph_deg.get(az_peak_idx).copied().unwrap_or(0.0);
        let az_peak_dbi = az_dbi.get(az_peak_idx).copied().unwrap_or(PATTERN_FLOOR_DB);
        let az_ref_dbi = analytical_cut_dbi(
            &self.spec,
            &ntff.azim_cut.theta_rad,
            &ntff.azim_cut.phi_rad,
            az_peak_dbi,
        );

        // 3. Global 3D sphere peak directivity and Front-to-Back Ratio (+Z vs -Z hemisphere)
        let mut d_max_front = f64::NEG_INFINITY;
        let mut d_max_back = f64::NEG_INFINITY;
        for (it, &d) in ntff.sphere.directivity_dbi.iter().enumerate() {
            let row = it / PLANAR_SPHERE_N_PHI;
            if row <= PLANAR_SPHERE_N_THETA / 2 {
                d_max_front = d_max_front.max(d);
            } else if row > (PLANAR_SPHERE_N_THETA * 3) / 4 {
                d_max_back = d_max_back.max(d);
            }
        }
        let d_max = if d_max_front.is_finite() {
            d_max_front
        } else {
            elev_peak_dbi
        };
        let fbr_db = if d_max_back.is_finite() {
            d_max - d_max_back
        } else {
            30.0
        };

        // Cartesian plots
        plots.push(PlotData {
            title: format!(
                "Elevation Cut (φ = {:.0}°, +Z Hemisphere)",
                self.spec.steer_phi_deg
            ),
            x_label: "Elevation θ (deg)".to_owned(),
            y_label: "Directivity (dBi)".to_owned(),
            series: vec![
                PlotSeries::solid(
                    "FDTD NTFF (GPU)",
                    signed_th_deg
                        .iter()
                        .copied()
                        .zip(signed_sim_dbi.iter().copied())
                        .map(|(a, d)| [a, d])
                        .collect(),
                ),
                PlotSeries::dashed(
                    "Balanis Planar AF×EF",
                    signed_th_deg
                        .iter()
                        .copied()
                        .zip(elev_ref_dbi.iter().copied())
                        .map(|(a, d)| [a, d])
                        .collect(),
                ),
            ],
        });
        plots.push(PlotData {
            title: format!(
                "Azimuth Cone Cut (θ = {:.0}°)",
                self.spec.azimuth_cut_theta_deg()
            ),
            x_label: "Azimuth φ (deg)".to_owned(),
            y_label: "Directivity (dBi)".to_owned(),
            series: vec![
                PlotSeries::solid(
                    "FDTD NTFF (GPU)",
                    az_ph_deg
                        .iter()
                        .copied()
                        .zip(az_dbi.iter().copied())
                        .map(|(a, d)| [a, d])
                        .collect(),
                ),
                PlotSeries::dashed(
                    "Balanis Planar AF×EF",
                    az_ph_deg
                        .iter()
                        .copied()
                        .zip(az_ref_dbi.iter().copied())
                        .map(|(a, d)| [a, d])
                        .collect(),
                ),
            ],
        });
        if !wave_series.is_empty() {
            plots.push(PlotData {
                title: "Near-Field Wavefront Probes Vx(t) Above Array".to_owned(),
                x_label: "Time (ns)".to_owned(),
                y_label: "Voltage (V)".to_owned(),
                series: wave_series,
            });
        }

        // Validation metrics
        let th_err = (theta_peak_deg - self.spec.steer_theta_deg).abs();
        let mut metrics = vec![MetricCheck::evaluated(
            "Elevation Peak θ_peak",
            format!("{theta_peak_deg:+.1}°"),
            format!("{:+.1}° (±4.0°)", self.spec.steer_theta_deg),
            format!("err {th_err:.1}° on φ={:.0}° cut", self.spec.steer_phi_deg),
            th_err <= 4.0,
        )];

        if self.spec.steer_theta_deg >= 8.0 {
            let ph_err = wrap_angle_diff_deg(phi_peak_deg, self.spec.steer_phi_deg);
            metrics.push(MetricCheck::evaluated(
                "Azimuth Peak φ_peak",
                format!("{phi_peak_deg:.1}°"),
                format!("{:.1}° (±5.0°)", self.spec.steer_phi_deg),
                format!("err {ph_err:.1}° on θ={:.0}° cone", self.spec.azimuth_cut_theta_deg()),
                ph_err <= 5.0,
            ));
        }

        let n_el = (self.spec.nx_elements * self.spec.ny_elements) as f64;
        let expected_d_min = (10.0 * n_el.log10() + 1.0).max(8.0);
        let expected_d_max = 10.0 * n_el.log10() + 9.5;
        metrics.push(MetricCheck::evaluated(
            "Peak Directivity D_max",
            format!("{d_max:.2} dBi"),
            format!("{expected_d_min:.1} .. {expected_d_max:.1} dBi"),
            format!("{}×{} planar patch array", self.spec.nx_elements, self.spec.ny_elements),
            (expected_d_min..=expected_d_max).contains(&d_max),
        ));
        metrics.push(MetricCheck::evaluated(
            "Front-to-Back Ratio",
            format!("{fbr_db:.1} dB"),
            ">= 10.0 dB",
            "ground plane +Z reflection",
            fbr_db >= 10.0,
        ));
        metrics.push(MetricCheck::evaluated(
            "Elevation Pattern Corr",
            format!("{elev_corr:.4}"),
            ">= 0.9400",
            "vs Balanis AF×EF",
            elev_corr >= 0.94,
        ));

        let summary = format!(
            "{} ({current_step} steps | θ_peak={theta_peak_deg:+.1}°, φ_peak={phi_peak_deg:.1}°, D_max={d_max:.2} dBi, FBR={fbr_db:.1} dB)",
            self.spec.label
        );
        ScenarioReport {
            summary,
            info,
            metrics,
            plots,
        }
    }

    fn polar_plots(&self) -> Vec<PolarPlotData> {
        let guard = self
            .cached_ntff
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ref ntff) = *guard else {
            return Vec::new();
        };

        // Polar Plot 1: Full 360° Elevation Cut at phi = steer_phi_deg
        let n_half = PLANAR_CUT_SAMPLES;
        let mut elev_pts = Vec::with_capacity(ntff.elev_cut.directivity_dbi.len());
        for (i, &d) in ntff.elev_cut.directivity_dbi.iter().enumerate() {
            let th_deg = ntff.elev_cut.theta_rad[i].to_degrees();
            let ang = if i < n_half { th_deg } else { 360.0 - th_deg };
            elev_pts.push([ang, d]);
        }

        // Polar Plot 2: Full 360° Azimuth Cone Cut at theta = azimuth_cut_theta_deg
        let az_pts: Vec<[f64; 2]> = ntff
            .azim_cut
            .phi_rad
            .iter()
            .zip(ntff.azim_cut.directivity_dbi.iter())
            .map(|(&p, &d)| [p.to_degrees(), d])
            .collect();

        vec![
            PolarPlotData {
                title: format!(
                    "Elevation Polar Cut (φ = {:.0}°, 0° = +Z)",
                    self.spec.steer_phi_deg
                ),
                unit_label: "dBi".to_owned(),
                floor_db: -30.0,
                ceil_db: None,
                series: vec![PolarPlotSeries::solid("FDTD NTFF (Elevation)", elev_pts)],
            },
            PolarPlotData {
                title: format!(
                    "Azimuth Cone Polar Cut (θ = {:.0}°, 0° = +X)",
                    self.spec.azimuth_cut_theta_deg()
                ),
                unit_label: "dBi".to_owned(),
                floor_db: -30.0,
                ceil_db: None,
                series: vec![PolarPlotSeries::solid("FDTD NTFF (Azimuth)", az_pts)],
            },
        ]
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        let guard = self
            .cached_ntff
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ntff = guard.as_ref()?;
        let na = PLANAR_SPHERE_N_THETA * PLANAR_SPHERE_N_PHI;
        if ntff.sphere.directivity_dbi.len() < na {
            return None;
        }
        let theta_rad: Vec<f64> = (0..PLANAR_SPHERE_N_THETA)
            .map(|it| PI * (it as f64) / ((PLANAR_SPHERE_N_THETA - 1) as f64))
            .collect();
        let phi_rad: Vec<f64> = (0..PLANAR_SPHERE_N_PHI)
            .map(|ip| 2.0 * PI * (ip as f64) / ((PLANAR_SPHERE_N_PHI - 1) as f64))
            .collect();
        Some(RadiationPattern3D {
            title: format!(
                "{} — 3D Lobe @ {:.1} GHz",
                self.spec.label,
                self.spec.freq_hz * 1e-9
            ),
            freq_hz: self.spec.freq_hz,
            n_theta: PLANAR_SPHERE_N_THETA,
            n_phi: PLANAR_SPHERE_N_PHI,
            theta_rad,
            phi_rad,
            directivity_dbi: ntff.sphere.directivity_dbi[..na].to_vec(),
            radiated_power_w: ntff.sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some(self.ntff_probe.center_cells()),
        })
    }
}
