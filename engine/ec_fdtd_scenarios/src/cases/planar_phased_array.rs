//! 2D Planar Microstrip Patch Phased Array (`M × N`) validation scenario with finite ground plane,
//! Rogers RO4350B dielectric substrate, coaxial probe feeds, near-field wavefront probes, and
//! full-GPU NTFF 3D sphere + elevation (`phi_cut`) + azimuth (`theta_cut`) far-field validation.
//!
//! Validates 2D electronic beam steering in both elevation (`theta_0`) and azimuth (`phi_0`)
//! against the closed-form Balanis planar Array Factor × rectangular patch Element Factor
//! (C. A. Balanis, *Antenna Theory*, 4th ed., Ch. 6.10 & Ch. 14.2).

use std::{f64::consts::PI, sync::Mutex};

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FarFieldId, FarFieldRegion, FarFieldResult,
    FarFieldTicket, Material, Measure, MeshReport, Mesher, NtffProbeHandle, ProbeId,
    ProbeReduction, ScaledProbe, Shape, SourceId,
    probes::ProbeHandle,
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};
use ndarray::Array2;

use crate::materials::substrate;
use crate::{
    CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    cases::phased_array::ArrayTaper,
    report::{
        InfoRow, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D,
    },
    rf_math::{C0_SI, Complex64},
};

const PLANAR_CUT_SAMPLES: usize = 181;
const PLANAR_SPHERE_N_THETA: usize = 49;
const PLANAR_SPHERE_N_PHI: usize = 97;
const RAMP_CYCLES: f64 = 2.0;
const TOTAL_CYCLES: f64 = 14.0;
const PATTERN_FLOOR_DB: f64 = -35.0;

/// Editable specification for a 2D `M × N` planar microstrip patch phased array in the XY plane,
/// in metres: probe-fed patches on a finite grounded substrate, centred in air.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarPhasedArraySpec {
    pub label: String,
    pub freq_hz: f64,
    /// Cell width in the substrate; the air is graded coarser.
    pub resolution_m: f64,
    pub epsilon_r: f64,
    pub substrate_height_m: f64,
    pub patch_length_m: f64,
    pub patch_width_m: f64,
    /// Probe feed position from each patch's `-x` edge, on its centreline.
    pub feed_inset_m: f64,
    pub nx_elements: usize,
    pub ny_elements: usize,
    pub spacing_wavelengths: f64,
    pub taper: ArrayTaper,
    /// Target elevation steering angle from `+Z` in degrees (`[0, 60]`).
    pub steer_theta_deg: f64,
    /// Target azimuth steering angle from `+X` toward `+Y` in degrees (`[-180, 180]`).
    pub steer_phi_deg: f64,
    /// Ground and substrate beyond the outer patches.
    pub gnd_margin_m: f64,
    /// Air between the board and the PML in `x` and `y`.
    pub air_side_m: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub pml_cells: usize,
    /// Cells between the PML and the far-field box.
    pub ntff_pml_margin: usize,
}

impl PlanarPhasedArraySpec {
    pub fn broadside_4x4() -> Self {
        Self {
            label: "4×4 Planar Patch Array — Broadside (θ₀ = 0°)".to_owned(),
            freq_hz: 10.0e9,
            resolution_m: 0.75e-3,
            epsilon_r: 3.55,
            substrate_height_m: 1.5e-3,
            patch_length_m: 7.5e-3,
            patch_width_m: 9.0e-3,
            feed_inset_m: 1.5e-3,
            nx_elements: 4,
            ny_elements: 4,
            spacing_wavelengths: 0.5,
            taper: ArrayTaper::Uniform,
            steer_theta_deg: 0.0,
            steer_phi_deg: 0.0,
            gnd_margin_m: 6.0e-3,
            air_side_m: 4.5e-3,
            air_below_m: 4.5e-3,
            air_above_m: 10.5e-3,
            pml_cells: 8,
            ntff_pml_margin: 2,
        }
    }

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

    /// Element pitch on both axes: `spacing_wavelengths` free-space wavelengths, but at least
    /// two cells wider than a patch.
    pub fn spacing_m(&self) -> f64 {
        (self.spacing_wavelengths * self.wavelength_m())
            .max(self.patch_length_m.max(self.patch_width_m) + 2.0 * self.resolution_m)
    }

    /// Progressive phase shifts `(beta_x, beta_y)` in radians for steering to `(steer_theta_deg, steer_phi_deg)`.
    pub fn progressive_phases_rad(&self) -> (f64, f64) {
        let k0 = 2.0 * PI / self.wavelength_m();
        let d_m = self.spacing_m();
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
        let positive = [
            ("resolution_m", self.resolution_m),
            ("substrate_height_m", self.substrate_height_m),
            ("patch_length_m", self.patch_length_m),
            ("patch_width_m", self.patch_width_m),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if !(0.0..self.patch_length_m).contains(&self.feed_inset_m) {
            return Err("feed_inset_m must be in 0..patch_length_m".to_owned());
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

    /// Ground (and substrate) extent along `x` and `y`.
    pub fn ground_size_m(&self) -> (f64, f64) {
        let d = self.spacing_m();
        let span = |n: usize, size: f64| ((n - 1) as f64) * d + size + 2.0 * self.gnd_margin_m;
        (
            span(self.nx_elements, self.patch_length_m),
            span(self.ny_elements, self.patch_width_m),
        )
    }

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
    let d_m = spec.spacing_m();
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
    let l_m = spec.patch_length_m;
    let w_m = spec.patch_width_m;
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
    /// Co-polar `Ex` above the array: centre, `+x`, `-x`, `+y`, `-y`.
    nf_probes: Vec<ScaledProbe>,
    ntff_probe: NtffProbeHandle,
    cached_ntff: Mutex<Option<CachedNtffCuts>>,
    z_patch: usize,
    grid_size: Vector3<usize>,
    total_steps: usize,
    waveforms: Array2<f32>,
}

/// One patch of the planar array, in cells.
/// The planar array declared in metres, with the ids of its feeds, probes and far-field box.
pub struct PlanarPhasedArrayGeometry {
    pub scene: ContinuousScene,
    /// `(mx, my, feed source)` per element, row by row.
    pub feeds: Vec<(usize, usize, SourceId)>,
    /// Near-field `Ex` probes: centre, `+x`, `-x`, `+y`, `-y`.
    pub near_field: Vec<ProbeId>,
    pub far_field: FarFieldId,
}

impl PlanarPhasedArraySpec {
    /// The array in metres: a ground sheet at `z = 0` under a substrate of the same footprint,
    /// a patch sheet per element on top with a 50 Ω probe feed (a resistor and a source on the
    /// same edges) through the substrate, the near-field probes above, and a far-field box just
    /// inside the PML.
    pub fn geometry(&self) -> Result<PlanarPhasedArrayGeometry, String> {
        self.validate()?;
        let h = self.substrate_height_m;
        let d = self.spacing_m();
        let (gx, gy) = self.ground_size_m();
        let m = self.gnd_margin_m;

        let mut scene = ContinuousScene::new();
        let id = scene.add(
            substrate(self.epsilon_r as f32),
            Shape::cuboid([0.0; 3], [gx, gy, h]),
        );
        scene.label(id, "substrate");
        let id = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, gx), (0.0, gy)));
        scene.label(id, "ground");

        let mut feeds = Vec::with_capacity(self.nx_elements * self.ny_elements);
        for my in 0..self.ny_elements {
            for mx in 0..self.nx_elements {
                let x0 = m + (mx as f64) * d;
                let y0 = m + (my as f64) * d;
                let patch = Shape::sheet_xy(
                    h,
                    (x0, x0 + self.patch_length_m),
                    (y0, y0 + self.patch_width_m),
                );
                let id = scene.add(Material::pec(), patch);
                scene.label(id, format!("patch_{mx}_{my}"));
                let (fx, fy) = (x0 + self.feed_inset_m, y0 + 0.5 * self.patch_width_m);
                let probe = Aabb::cuboid([fx, fy, 0.0], [fx, fy, h]);
                let id = scene.add_resistor(probe, Axis3D::Z, 50.0);
                scene.label(id, format!("feed_{mx}_{my}"));
                let src = scene.add_source(probe, Axis3D::Z);
                scene.label(src, format!("patch_{mx}_{my}"));
                feeds.push((mx, my, src));
            }
        }

        // Distributed near-field co-pol (Ex) probes in the radiating +Z air region above the array
        let r = self.resolution_m;
        let z = (h + 8.0 * r).min(h + self.air_above_m - 3.0 * r);
        let (xc, yc) = (0.5 * gx, 0.5 * gy);
        let span_x = (0.5 * ((self.nx_elements - 1) as f64) * d).max(4.0 * r);
        let span_y = (0.5 * ((self.ny_elements - 1) as f64) * d).max(4.0 * r);
        let probes = [
            ("nf_center", xc, yc),
            ("nf_pos_x", (xc + span_x).min(gx - 2.0 * r), yc),
            ("nf_neg_x", (xc - span_x).max(2.0 * r), yc),
            ("nf_pos_y", xc, (yc + span_y).min(gy - 2.0 * r)),
            ("nf_neg_y", xc, (yc - span_y).max(2.0 * r)),
        ];
        let near_field = probes
            .into_iter()
            .map(|(label, x, y)| {
                let id = scene.add_probe(
                    Aabb::cuboid([x, y, z], [x, y, z]),
                    Measure::Electric(Axis3D::X, ProbeReduction::Mean),
                );
                scene.label(id, label);
                id
            })
            .collect();

        // Closed 6-face GPU NTFF Huygens box enclosing the entire ground plane, dielectric, and patches
        let far_field = scene.add_far_field(
            FarFieldRegion::Inset(self.ntff_pml_margin),
            vec![self.freq_hz],
        );
        scene.label(far_field, "planar_array_ntff");
        Ok(PlanarPhasedArrayGeometry {
            scene,
            feeds,
            near_field,
            far_field,
        })
    }

    /// `resolution_m` cells in the substrate, air graded coarser around the board, and PML on
    /// every face. The air is at least a quarter wavelength deep at the array's frequency, and
    /// the patches' edges get straddling cells by the thirds rule (@pitfall(PIT-007)).
    pub fn mesher(&self) -> Mesher {
        Mesher::new(self.freq_hz)
            .min_frequency(self.freq_hz)
            .resolution(self.resolution_m)
            .pml(self.pml_cells)
            .padding(self.air_side_m)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    /// The geometry, meshed.
    pub fn compile(
        &self,
    ) -> Result<(PlanarPhasedArrayGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry()?;
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

impl PlanarPhasedArrayScenario {
    pub fn build(
        stream: GpuStream,
        spec: PlanarPhasedArraySpec,
    ) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream)?;
        let sources = geom
            .feeds
            .iter()
            .map(|&(_, _, id)| sim.source(id).ok_or("a feed was not baked"))
            .collect::<Result<Vec<_>, _>>()?;
        let feed_coords: Vec<_> = geom.feeds.iter().map(|&(mx, my, _)| (mx, my)).collect();
        let nf_probes = geom
            .near_field
            .iter()
            .map(|&id| sim.probe(id).cloned().ok_or("a near-field probe was not baked"))
            .collect::<Result<Vec<_>, _>>()?;
        let ntff_probe = sim
            .far_field(geom.far_field)
            .cloned()
            .ok_or("far-field box was not baked")?;
        let z_patch = report.grid.nearest_line(Axis3D::Z, spec.substrate_height_m).0;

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
            for (idx, &(mx, my)) in feed_coords.iter().enumerate() {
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
                grid_size: report.grid.size,
                total_steps,
                waveforms,
            },
        ))
    }

    pub fn spec(&self) -> &PlanarPhasedArraySpec {
        &self.spec
    }
}

impl LiveRun for PlanarPhasedArrayScenario {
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
        self.nf_probes.iter().map(|p| &p.handle).collect()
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
}

impl PlanarPhasedArrayScenario {
    pub(crate) fn polar_plots_now(&self) -> Vec<PolarPlotData> {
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

    pub(crate) fn radiation_pattern_3d_now(&self) -> Option<RadiationPattern3D> {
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

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A 4×4 patch array over a ground plane, its NTFF cuts read against Balanis' planar AF×EF.
pub struct PlanarPhasedArray;

pub static PLANAR_BROADSIDE: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/planar_broadside",
    label: "2D Planar Patch Array: Broadside (4×4)",
    brief: "4×4 horizontal microstrip patch array on Rogers RO4350B + ground plane: broadside +Z pencil beam",
    spec: PlanarPhasedArraySpec::broadside_4x4,
};

pub static PLANAR_STEERED_30X45: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/planar_steered_30x45",
    label: "2D Planar Patch Array: Steered (30°, 45°)",
    brief: "4×4 horizontal microstrip patch array on Rogers RO4350B + ground plane: 2D steered (θ₀=30°, φ₀=45°)",
    spec: PlanarPhasedArraySpec::steered_30_45_4x4,
};

/// The array's NTFF cuts and the beam read off them.
#[derive(Clone, Debug)]
pub struct PlanarPhasedArrayMeasured {
    pub theta_peak_deg: f64,
    pub phi_peak_deg: f64,
    /// `|φ_peak - φ₀|`, wrapped.
    pub phi_peak_error_deg: f64,
    pub d_max_dbi: f64,
    pub front_to_back_db: f64,
    /// Pearson correlation of the elevation cut with Balanis' AF×EF.
    pub elevation_corr: f64,
    /// Elevation cut over the +Z hemisphere: signed θ (deg), FDTD and reference (dBi).
    pub elevation_deg: Vec<f64>,
    pub elevation_dbi: Vec<f64>,
    pub elevation_ref_dbi: Vec<f64>,
    /// Azimuth cone cut: φ (deg), FDTD and reference (dBi).
    pub azimuth_deg: Vec<f64>,
    pub azimuth_dbi: Vec<f64>,
    pub azimuth_ref_dbi: Vec<f64>,
}

impl PlanarPhasedArraySpec {
    /// The directivity band a `nx × ny` patch array should land in.
    fn directivity_band_dbi(&self) -> (f64, f64) {
        let n_el = (self.nx_elements * self.ny_elements) as f64;
        (
            (10.0 * n_el.log10() + 1.0).max(8.0),
            10.0 * n_el.log10() + 9.5,
        )
    }
}

impl ScenarioFamily for PlanarPhasedArray {
    type Spec = PlanarPhasedArraySpec;
    type Run = PlanarPhasedArrayScenario;
    type Measured = PlanarPhasedArrayMeasured;

    const NAMESPACE: &'static str = "phased_array";
    const CATEGORY: &'static str = "6. Phased Array Antennas";
    const DESCRIPTION: &'static str = "2D planar M×N microstrip patch phased array on a Rogers RO4350B dielectric + finite PEC ground plane with coaxial probe feeds and full-GPU NTFF elevation/azimuth/3D far-field validation.";

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<PlanarPhasedArray>; 2] =
            [&PLANAR_BROADSIDE, &PLANAR_STEERED_30X45];
        &VARIANTS
    }

    fn title(spec: &PlanarPhasedArraySpec) -> String {
        spec.label.clone()
    }

    fn compile_scene(spec: &PlanarPhasedArraySpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &PlanarPhasedArraySpec,
        stream: GpuStream,
    ) -> Result<(Simulation, PlanarPhasedArrayScenario), String> {
        PlanarPhasedArrayScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, size) = (cx.spec, cx.run.grid_size);
        let (bx, by) = spec.progressive_phases_rad();
        vec![
            InfoRow::new(
                "Array",
                format!(
                    "{}×{} patches, d={:.2}λ ({:.1} mm), β=({:+.1}°, {:+.1}°)",
                    spec.nx_elements,
                    spec.ny_elements,
                    spec.spacing_wavelengths,
                    spec.spacing_m() * 1e3,
                    bx.to_degrees(),
                    by.to_degrees()
                ),
            ),
            InfoRow::new(
                "Target Beam",
                format!(
                    "θ₀ = {:.1}°, φ₀ = {:.1}°",
                    spec.steer_theta_deg, spec.steer_phi_deg
                ),
            ),
            InfoRow::new(
                "Substrate",
                format!(
                    "ε_r = {:.2}, h = {:.2} mm, patch {:.1}×{:.1} mm",
                    spec.epsilon_r,
                    spec.substrate_height_m * 1e3,
                    spec.patch_length_m * 1e3,
                    spec.patch_width_m * 1e3
                ),
            ),
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{} (dx = {:.2} mm in the substrate, f₀ = {:.1} GHz)",
                    size.x,
                    size.y,
                    size.z,
                    spec.resolution_m * 1e3,
                    spec.freq_hz * 1e-9
                ),
            ),
        ]
    }

    /// The beam where it was steered (azimuth only when tilted far enough to have one), a
    /// directivity in the array's band, the ground plane's front-to-back ratio, and the
    /// elevation cut's shape against Balanis.
    fn expectations(spec: &PlanarPhasedArraySpec) -> Vec<Expect<PlanarPhasedArrayMeasured>> {
        type M = PlanarPhasedArrayMeasured;
        let (d_lo, d_hi) = spec.directivity_band_dbi();
        let mut checks = vec![
            Expect::near(
                "Elevation Peak θ_peak",
                |m: &M| m.theta_peak_deg,
                spec.steer_theta_deg,
                4.0,
            )
            .unit("°"),
        ];
        if spec.steer_theta_deg >= 8.0 {
            checks.push(
                Expect::below("Azimuth Peak φ_peak error", |m: &PlanarPhasedArrayMeasured| m.phi_peak_error_deg, 5.0)
                    .unit("°"),
            );
        }
        checks.extend([
            Expect::within("Peak Directivity D_max", |m: &M| m.d_max_dbi, d_lo, d_hi)
                .digits(2)
                .unit("dBi"),
            Expect::above("Front-to-Back Ratio", |m: &PlanarPhasedArrayMeasured| m.front_to_back_db, 10.0).unit("dB"),
            Expect::above("Elevation Pattern Corr", |m: &PlanarPhasedArrayMeasured| m.elevation_corr, 0.94).digits(4),
        ]);
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<PlanarPhasedArrayMeasured, Pending> {
        let (spec, run) = (cx.spec, cx.run);
        let guard = run.cached_ntff.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref ntff) = *guard else {
            return Err(Pending(format!(
                "Stepping {}/{} (accumulating GPU NTFF 3D/cut phasors)…",
                cx.step, run.total_steps
            )));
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
            analytical_cut_dbi(spec, &signed_th_rad, &signed_ph_rad, elev_peak_dbi);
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
            spec,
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

        Ok(PlanarPhasedArrayMeasured {
            theta_peak_deg,
            phi_peak_deg,
            phi_peak_error_deg: wrap_angle_diff_deg(phi_peak_deg, spec.steer_phi_deg),
            d_max_dbi: d_max,
            front_to_back_db: fbr_db,
            elevation_corr: elev_corr,
            elevation_deg: signed_th_deg,
            elevation_dbi: signed_sim_dbi,
            elevation_ref_dbi: elev_ref_dbi,
            azimuth_deg: az_ph_deg,
            azimuth_dbi: az_dbi,
            azimuth_ref_dbi: az_ref_dbi,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&PlanarPhasedArrayMeasured>) -> Vec<PlotData> {
        let (spec, run, dt) = (cx.spec, cx.run, cx.dt);
        let zip = |x: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
            x.iter().copied().zip(y.iter().copied()).map(|(a, d)| [a, d]).collect()
        };
        let mut plots = Vec::new();
        if let Some(m) = measured {
            plots.push(PlotData {
                title: format!("Elevation Cut (φ = {:.0}°, +Z Hemisphere)", spec.steer_phi_deg),
                x_label: "Elevation θ (deg)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD NTFF (GPU)", zip(&m.elevation_deg, &m.elevation_dbi)),
                    PlotSeries::dashed(
                        "Balanis Planar AF×EF",
                        zip(&m.elevation_deg, &m.elevation_ref_dbi),
                    ),
                ],
            });
            plots.push(PlotData {
                title: format!("Azimuth Cone Cut (θ = {:.0}°)", spec.azimuth_cut_theta_deg()),
                x_label: "Azimuth φ (deg)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD NTFF (GPU)", zip(&m.azimuth_deg, &m.azimuth_dbi)),
                    PlotSeries::dashed(
                        "Balanis Planar AF×EF",
                        zip(&m.azimuth_deg, &m.azimuth_ref_dbi),
                    ),
                ],
            });
        }
        // Near-field wavefront probe waveforms (always available while stepping)
        let wave_labels = ["Center", "+X", "-X", "+Y", "-Y"];
        let wave_series: Vec<PlotSeries> = run
            .nf_probes
            .iter()
            .zip(wave_labels.iter())
            .filter_map(|(p, &lbl)| {
                let hist = p.history();
                (hist.len() >= 2).then(|| {
                    PlotSeries::solid(
                        lbl,
                        hist.iter()
                            .enumerate()
                            .map(|(k, &(_, v))| [(k as f64) * dt * 1e9, v])
                            .collect(),
                    )
                })
            })
            .collect();
        if !wave_series.is_empty() {
            plots.push(PlotData {
                title: "Near-Field Wavefront Probes Ex(t) Above Array".to_owned(),
                x_label: "Time (ns)".to_owned(),
                y_label: "Ex (V/m)".to_owned(),
                series: wave_series,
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

    fn summary(cx: Cx<'_, Self>, m: &PlanarPhasedArrayMeasured) -> String {
        format!(
            "{} ({} steps | θ_peak={:+.1}°, φ_peak={:.1}°, D_max={:.2} dBi, FBR={:.1} dB)",
            cx.spec.label,
            cx.step,
            m.theta_peak_deg,
            m.phi_peak_deg,
            m.d_max_dbi,
            m.front_to_back_db
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut PlanarPhasedArraySpec, ui: &mut egui::Ui) {
        editor::render_planar_phased_array_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_planar_phased_array_editor(ui: &mut egui::Ui, spec: &mut PlanarPhasedArraySpec) {
        egui::Grid::new("cfg:planar_array")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Array (Nx × Ny)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut spec.nx_elements)
                            .range(2..=6)
                            .prefix("x:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut spec.ny_elements)
                            .range(2..=6)
                            .prefix("y:"),
                    );
                });
                ui.end_row();

                ui.label("Steer θ₀ (deg)");
                ui.add(egui::Slider::new(&mut spec.steer_theta_deg, 0.0..=55.0).fixed_decimals(1));
                ui.end_row();

                ui.label("Steer φ₀ (deg)");
                ui.add(egui::Slider::new(&mut spec.steer_phi_deg, -180.0..=180.0).fixed_decimals(1));
                ui.end_row();

                ui.label("Pitch d (λ)");
                ui.add(
                    egui::DragValue::new(&mut spec.spacing_wavelengths)
                        .speed(0.05)
                        .range(0.35..=1.0),
                );
                ui.end_row();

                ui.label("Dielectric ε_r");
                ui.add(
                    egui::DragValue::new(&mut spec.epsilon_r)
                        .speed(0.05)
                        .range(1.0..=12.0),
                );
                ui.end_row();

                ui.label("Taper");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut spec.taper, ArrayTaper::Uniform, "Uniform");
                    ui.selectable_value(&mut spec.taper, ArrayTaper::Binomial, "Binomial");
                });
                ui.end_row();
            });
    }
}
