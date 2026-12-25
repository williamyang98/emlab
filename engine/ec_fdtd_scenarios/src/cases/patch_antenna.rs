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
use std::sync::Mutex;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FarFieldId, FarFieldRegion, FarFieldResult,
    FarFieldTicket, LinePort, LinePortId, Material, MeshReport, Mesher, NtffProbeHandle,
    PortProbe, ProbeHandle, Shape, Simulation, SourceHandle, SourceId,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::materials::substrate;
use crate::{
    ComparedWith, CompiledScene, StopRule, Tier, steps_for,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{
        InfoRow, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D,
    },
    rf_math::{
        C0_SI, compute_port_spectrum, gaussian_pulse_steps, microstrip_hammerstad_jensen,
        recommended_gaussian_pulse,
    },
};

/// Editable geometry and excitation specification for the inset-fed microstrip patch antenna.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchAntennaSpec {
    /// Cell width in the substrate; the air around is graded coarser.
    pub resolution_m: f64,
    pub epsilon_r: f64,
    pub substrate_height_m: f64,
    pub patch_length_m: f64,
    pub patch_width_m: f64,
    pub feed_width_m: f64,
    /// How far the feed reaches into the patch.
    pub inset_length_m: f64,
    /// Clearance either side of the feed inside the inset notch.
    pub inset_gap_m: f64,
    /// Feed length from the launch to the patch edge.
    pub feed_length_m: f64,
    /// Ground and substrate behind the launch.
    pub gnd_margin_x_neg_m: f64,
    /// Ground and substrate past the patch's radiating edge.
    pub gnd_margin_x_pos_m: f64,
    /// Ground and substrate either side of the patch.
    pub gnd_margin_y_m: f64,
    /// Air between the board and the PML, either side in `x` and `y`.
    pub air_side_m: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub pml_cells: usize,
    /// Cells between the PML and the far-field box.
    pub ntff_pml_margin: usize,
    /// Matched Norton source resistance & S11 reference impedance.
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    /// Simulated time a run covers (seconds), whatever the mesh's time step.
    pub run_duration_s: f64,
}

impl Default for PatchAntennaSpec {
    fn default() -> Self {
        Self::rogers_10ghz()
    }
}

impl PatchAntennaSpec {
    /// 10 GHz inset-fed patch (`L = 9.0 mm`, `W = 11.4 mm`) on 0.9 mm RT/duroid 5880 (`eps_r = 2.2`)
    /// with a 50 Ω feed, meshed at 0.3 mm in the substrate.
    pub fn rogers_10ghz() -> Self {
        Self {
            resolution_m: 0.3e-3,
            epsilon_r: 2.2,
            substrate_height_m: 0.9e-3,
            patch_length_m: 9.0e-3,
            patch_width_m: 11.4e-3,
            feed_width_m: 2.7e-3,
            inset_length_m: 2.7e-3,
            inset_gap_m: 0.6e-3,
            feed_length_m: 4.8e-3,
            gnd_margin_x_neg_m: 1.2e-3,
            gnd_margin_x_pos_m: 3.0e-3,
            gnd_margin_y_m: 3.0e-3,
            air_side_m: 2.4e-3,
            air_below_m: 2.4e-3,
            air_above_m: 4.8e-3,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 50.0,
            f_max_hz: 16.0e9,
            run_duration_s: 0.71e-9,
        }
    }

    /// Ground (and substrate) extent along `x` and `y`.
    pub fn ground_size_m(&self) -> (f64, f64) {
        (
            self.gnd_margin_x_neg_m
                + self.feed_length_m
                + self.patch_length_m
                + self.gnd_margin_x_pos_m,
            self.patch_width_m + 2.0 * self.gnd_margin_y_m,
        )
    }

    /// The launch plane along `x`.
    pub fn launch_x_m(&self) -> f64 {
        self.gnd_margin_x_neg_m
    }

    /// The port plane, halfway along the feed.
    pub fn port_x_m(&self) -> f64 {
        self.launch_x_m() + 0.5 * self.feed_length_m
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("resolution_m", self.resolution_m),
            ("substrate_height_m", self.substrate_height_m),
            ("patch_length_m", self.patch_length_m),
            ("patch_width_m", self.patch_width_m),
            ("feed_width_m", self.feed_width_m),
            ("feed_length_m", self.feed_length_m),
            ("f_max_hz", self.f_max_hz),
            ("z_ref_ohms", self.z_ref_ohms),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if !(0.0..self.patch_length_m).contains(&self.inset_length_m) {
            return Err("inset_length_m must be in 0..patch_length_m".to_owned());
        }
        if self.feed_width_m > self.patch_width_m {
            return Err("feed_width_m must not exceed patch_width_m".to_owned());
        }
        if self.epsilon_r < 1.0 {
            return Err("epsilon_r must be >= 1.0".to_owned());
        }
        Ok(())
    }

    /// The antenna in metres, centred across `y`: a finite ground sheet at `z = 0` under a
    /// substrate of the same footprint, the feed and inset patch (up to four sheets) on top, the
    /// matched launch (a resistor and a source sharing the feed's edges), the measurement plane
    /// halfway along the feed, and a far-field box just inside the PML.
    pub fn geometry(&self) -> Result<PatchAntennaGeometry, String> {
        self.validate()?;
        let h = self.substrate_height_m;
        let (gx, gy) = self.ground_size_m();
        let yc = 0.5 * gy;
        let half = |w: f64| (yc - 0.5 * w, yc + 0.5 * w);
        let feed_y = half(self.feed_width_m);
        let patch_y = half(self.patch_width_m);
        let x0 = self.launch_x_m();
        let px = (x0 + self.feed_length_m, x0 + self.feed_length_m + self.patch_length_m);
        let inset_x = px.0 + self.inset_length_m;

        let mut scene = ContinuousScene::new();
        let id = scene.add(
            substrate(self.epsilon_r as f32),
            Shape::cuboid([0.0; 3], [gx, gy, h]),
        );
        scene.label(id, "substrate");
        let ground = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, gx), (0.0, gy)));
        scene.label(ground, "ground");
        let sheet = |x, y| Shape::sheet_xy(h, x, y);
        let feed = scene.add(Material::pec(), sheet((x0, inset_x), feed_y));
        let patch = scene.add(Material::pec(), sheet((inset_x, px.1), patch_y));
        scene.label(feed, "feed").label(patch, "patch");
        if self.inset_length_m > 0.0 {
            let flanks = [
                ("patch_flank_neg", (patch_y.0, feed_y.0 - self.inset_gap_m)),
                ("patch_flank_pos", (feed_y.1 + self.inset_gap_m, patch_y.1)),
            ];
            for (label, y) in flanks {
                if y.1 > y.0 {
                    let id = scene.add(Material::pec(), sheet((px.0, inset_x), y));
                    scene.label(id, label);
                }
            }
        }

        // Matched Norton launch: the 50 Ω termination and the soft current source share edges.
        let launch_gap = Aabb::cuboid([x0, feed_y.0, 0.0], [x0, feed_y.1, h]);
        let id = scene.add_resistor(launch_gap, Axis3D::Z, self.z_ref_ohms as f32);
        scene.label(id, "source_resistor");
        let launch = scene.add_source(launch_gap, Axis3D::Z);
        scene.label(launch, "port1_norton");
        let port = scene.add_line_port(LinePort::new(Axis3D::X, self.port_x_m(), feed, ground));
        scene.label(port, "port1");

        let far_field = scene.add_far_field(
            FarFieldRegion::Inset(self.ntff_pml_margin),
            self.ntff_freqs_hz(),
        );
        scene.label(far_field, "huygens_box");
        Ok(PatchAntennaGeometry {
            scene,
            launch,
            port,
            far_field,
        })
    }

    /// `resolution_m` cells in the substrate, air graded coarser around the board, and PML on
    /// every face. The air is at least a quarter wavelength deep at the lowest far-field
    /// frequency, and the patch's edges get straddling cells by the thirds rule
    /// (@pitfall(PIT-007)).
    pub fn mesher(&self) -> Mesher {
        Mesher::new(self.f_max_hz)
            .min_frequency(self.ntff_freqs_hz()[0])
            .resolution(self.resolution_m)
            .pml(self.pml_cells)
            .padding(self.air_side_m)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    /// The geometry, meshed.
    pub fn compile(&self) -> Result<(PatchAntennaGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry()?;
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }

    /// 17 far-field frequencies spanning +/- 25% around the Balanis `f_r`.
    pub fn ntff_freqs_hz(&self) -> Vec<f64> {
        let f_center = self.balanis_fr_hz();
        let f_lo = (0.75 * f_center).max(1.0e9);
        let f_hi = 1.25 * f_center;
        let n = 17usize;
        (0..n)
            .map(|k| f_lo + (f_hi - f_lo) * (k as f64) / ((n - 1) as f64))
            .collect()
    }

    pub fn balanis_fr_hz(&self) -> f64 {
        let w = self.patch_width_m;
        let l = self.patch_length_m;
        let h = self.substrate_height_m;
        let er = self.epsilon_r;
        let eps_reff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / (1.0 + 12.0 * h / w).sqrt();
        let dl_over_h = 0.412 * ((eps_reff + 0.3) * (w / h + 0.264))
            / ((eps_reff - 0.258) * (w / h + 0.8));
        let l_eff = l + 2.0 * dl_over_h * h;
        C0_SI / (2.0 * l_eff * eps_reff.sqrt())
    }

    pub fn feed_z0_ohms(&self) -> f64 {
        microstrip_hammerstad_jensen(self.feed_width_m, self.substrate_height_m, self.epsilon_r, 0.0)
            .map(|a| a.z0_ohms)
            .unwrap_or(50.0)
    }
}

const PATCH_SPHERE_N_THETA: usize = 49;
const PATCH_SPHERE_N_PHI: usize = 97;
const PATCH_CUT_HALF_SAMPLES: usize = 181;
/// Widest `S11` FFT bin, well inside the patch's ~0.3 GHz resonance.
const PATCH_S11_BIN_HZ: f64 = 25.0e6;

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
    grid_size: Vector3<usize>,
    sub_z_mid: usize,
}

/// The patch antenna declared in metres, with the ids of its launch, port and far-field box.
pub struct PatchAntennaGeometry {
    pub scene: ContinuousScene,
    pub launch: SourceId,
    pub port: LinePortId,
    pub far_field: FarFieldId,
}

impl PatchAntennaScenario {
    pub fn build(spec: PatchAntennaSpec, stream: GpuStream) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream).map_err(|e| e.to_string())?;
        let dt = sim.dt();
        let src = sim.source(geom.launch).ok_or("launch was not baked")?;
        let port1 = sim.line_port(geom.port).cloned().ok_or("port1 was not baked")?;
        let ntff_probe = sim
            .far_field(geom.far_field)
            .cloned()
            .ok_or("far-field box was not baked")?;
        let ntff_freqs_hz = spec.ntff_freqs_hz();
        let sub_z_mid = report
            .grid
            .cell_at(Vector3::new(
                spec.port_x_m(),
                0.5 * spec.ground_size_m().1,
                0.5 * spec.substrate_height_m,
            ))?
            .z;

        // Broadband differentiated Gaussian pulse (zero DC, strong energy across band)
        let base_gauss = recommended_gaussian_pulse(
            dt,
            spec.f_max_hz,
            gaussian_pulse_steps(dt, spec.f_max_hz, 15.0, 5.0),
            1.0,
            15.0,
            5.0,
        );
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
                grid_size: report.grid.size,
                sub_z_mid,
            },
        ))
    }

    /// Computes `(freqs_ghz, s11_db)` across `[0.6*f_balanis .. 1.4*f_balanis]`.
    fn extract_s11_band(&self, dt: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let (v_t, i_t) = self.port1.extract_vi_from_history();
        if v_t.len() < 32 {
            return None;
        }
        // Zero-pad by frequency resolution: bins are `1 / (nfft * sample_dt)` apart, so a fixed
        // length gets coarser as the mesh gets finer and can step over the resonance. The live
        // page re-reads this as samples arrive, so thin the record to 8 samples per period at
        // `f_max` first, far above anything in the pulse, to keep the FFT short.
        let stride = ((1.0 / (8.0 * self.spec.f_max_hz * dt)) as usize).max(1);
        let thin = |x: &[f64]| x.iter().copied().step_by(stride).collect::<Vec<f64>>();
        let min_nfft = (1.0 / (stride as f64 * dt * PATCH_S11_BIN_HZ)).ceil() as usize;
        let (freqs_hz, v_f, i_f) =
            compute_port_spectrum(&thin(&v_t), &thin(&i_t), dt, stride, min_nfft);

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

impl LiveRun for PatchAntennaScenario {
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        // The window the antenna tests have always waited out.
        Some(crate::rf_math::gaussian_pulse_window_s(self.spec.f_max_hz, 15.0, 5.0))
    }

    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        steps_for(self.spec.run_duration_s, self.dt)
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
}

impl PatchAntennaScenario {
    pub(crate) fn polar_plots_now(&self) -> Vec<PolarPlotData> {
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

    pub(crate) fn radiation_pattern_3d_now(&self) -> Option<RadiationPattern3D> {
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

// ---------------------------------------------------------------------------------------------
// The family: its variant, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// An inset-fed patch: its match against Balanis' resonance and its NTFF far field.
pub struct PatchAntenna;

pub static PATCH_10GHZ: Variant<PatchAntenna> = Variant {
    slug: "antenna/patch_10ghz",
    label: "Patch Antenna: 10 GHz Inset-Fed (NTFF)",
    brief: "10 GHz inset-fed patch (εr=2.2): S11 <= -10 dB & GPU NTFF directivity ~7.5 dBi",
    spec: PatchAntennaSpec::rogers_10ghz,
};

/// The port's match and, once the NTFF cuts are in, the far field. Far-field values are NaN
/// until then.
#[derive(Clone, Debug)]
pub struct PatchAntennaMeasured {
    pub f_res_ghz: f64,
    pub s11_min_db: f64,
    pub bandwidth_10db_mhz: Option<f64>,
    pub freqs_ghz: Vec<f64>,
    pub s11_db: Vec<f64>,
    pub d_max_dbi: f64,
    pub front_to_back_db: f64,
    pub hpbw_e_deg: Option<f64>,
    pub hpbw_h_deg: Option<f64>,
    pub radiated_power_w: f64,
    pub ntff_ghz: f64,
    /// E- and H-plane cuts over θ: θ (deg), dBi.
    pub cut_theta_deg: Vec<f64>,
    pub e_plane_dbi: Vec<f64>,
    pub h_plane_dbi: Vec<f64>,
}

impl ScenarioFamily for PatchAntenna {
    type Spec = PatchAntennaSpec;
    type Run = PatchAntennaScenario;
    type Measured = PatchAntennaMeasured;

    const NAMESPACE: &'static str = "antenna";
    const CATEGORY: &'static str = "7. Antennas (NTFF)";
    const DESCRIPTION: &'static str = "10 GHz inset-fed rectangular microstrip patch antenna with matched 50 Ω Norton feed, broadband S11(f) return-loss extraction, and full-GPU NTFF Huygens-box E/H-plane far-field directivity.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<PatchAntenna>; 1] = [&PATCH_10GHZ];
        &VARIANTS
    }

    fn tier(_spec: &PatchAntennaSpec) -> Tier {
        Tier::Standard
    }

    fn title(spec: &PatchAntennaSpec) -> String {
        format!(
            "Inset-Fed Patch Antenna ({:.1} GHz, εr={:.1}, h={:.2} mm)",
            spec.balanis_fr_hz() * 1e-9,
            spec.epsilon_r,
            spec.substrate_height_m * 1e3
        )
    }

    fn stop_rule(_spec: &PatchAntennaSpec) -> StopRule {
        StopRule::EnergyDecay {
            decay_db: -40.0,
            max_time_s: 3.0e-9,
        }
    }

    fn compile_scene(spec: &PatchAntennaSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &PatchAntennaSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, PatchAntennaScenario), String> {
        PatchAntennaScenario::build(spec.clone(), stream)
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, sz) = (cx.spec, cx.run.grid_size);
        vec![
            InfoRow::new(
                "Patch",
                format!(
                    "L={:.1} mm, W={:.1} mm, inset={:.1} mm",
                    spec.patch_length_m * 1e3,
                    spec.patch_width_m * 1e3,
                    spec.inset_length_m * 1e3
                ),
            ),
            InfoRow::new(
                "Substrate",
                format!(
                    "εr={:.2}, h={:.2} mm, Z0_feed={:.1} Ω",
                    spec.epsilon_r,
                    spec.substrate_height_m * 1e3,
                    spec.feed_z0_ohms()
                ),
            ),
            InfoRow::new(
                "Balanis f_r",
                format!("{:.2} GHz", spec.balanis_fr_hz() * 1e-9),
            ),
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{} (dx={:.2} mm in the substrate)",
                    sz.x,
                    sz.y,
                    sz.z,
                    spec.resolution_m * 1e3
                ),
            ),
        ]
    }

    /// Resonance within 8% of Balanis and matched below -10 dB, read as the port fills; then,
    /// from the NTFF cuts, a patch's directivity, front-to-back ratio and a radiated power.
    fn expectations(spec: &PatchAntennaSpec) -> Vec<Expect<PatchAntennaMeasured>> {
        type M = PatchAntennaMeasured;
        let f_balanis_ghz = spec.balanis_fr_hz() * 1e-9;
        vec![
            Expect::near(
                "Resonant Frequency f_r",
                |m: &M| m.f_res_ghz,
                f_balanis_ghz,
                0.08 * f_balanis_ghz,
            )
            .digits(2)
            .unit("GHz")
            .live(),
            Expect::below("Return Loss |S11(f_r)|", |m: &PatchAntennaMeasured| m.s11_min_db, -10.0)
                .unit("dB")
                .live(),
            Expect::within("Peak Directivity (NTFF)", |m: &PatchAntennaMeasured| m.d_max_dbi, 5.0, 9.5)
                .digits(2)
                .unit("dBi"),
            Expect::above("Front-to-Back Ratio", |m: &PatchAntennaMeasured| m.front_to_back_db, 8.0).unit("dB"),
            Expect::holds("Radiated power (NTFF) positive", |m| {
                m.radiated_power_w > 0.0 && m.radiated_power_w.is_finite()
            }),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<PatchAntennaMeasured, Pending> {
        let run = cx.run;
        let Some((freqs_ghz, s11_db, _)) = run.extract_s11_band(cx.dt) else {
            return Err(Pending(format!(
                "Stepping {}/{} (collecting port samples & GPU NTFF DFT)...",
                cx.step,
                run.recommended_steps()
            )));
        };
        let min_idx = s11_db
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        let mut m = PatchAntennaMeasured {
            f_res_ghz: freqs_ghz[min_idx],
            s11_min_db: s11_db[min_idx],
            bandwidth_10db_mhz: measure_10db_bandwidth_mhz(&freqs_ghz, &s11_db, min_idx),
            freqs_ghz,
            s11_db,
            d_max_dbi: f64::NAN,
            front_to_back_db: f64::NAN,
            hpbw_e_deg: None,
            hpbw_h_deg: None,
            radiated_power_w: f64::NAN,
            ntff_ghz: f64::NAN,
            cut_theta_deg: Vec::new(),
            e_plane_dbi: Vec::new(),
            h_plane_dbi: Vec::new(),
        };
        let cuts = run.cached_cuts.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((e_cut, h_cut, _)) = cuts {
            let n_half = PATCH_CUT_HALF_SAMPLES
                .min(e_cut.directivity_dbi.len())
                .min(h_cut.directivity_dbi.len());
            let th_deg: Vec<f64> = e_cut.theta_rad[..n_half]
                .iter()
                .map(|&r| r.to_degrees())
                .collect();
            let e_dbi = &e_cut.directivity_dbi[..n_half];
            let h_dbi = &h_cut.directivity_dbi[..n_half];
            m.d_max_dbi = e_dbi
                .iter()
                .take(91)
                .chain(h_dbi.iter().take(91))
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            m.front_to_back_db =
                e_dbi.first().copied().unwrap_or(-60.0) - e_dbi.last().copied().unwrap_or(-60.0);
            m.hpbw_e_deg = measure_hpbw_deg(&th_deg, e_dbi);
            m.hpbw_h_deg = measure_hpbw_deg(&th_deg, h_dbi);
            m.radiated_power_w = e_cut.radiated_power.first().copied().unwrap_or(0.0);
            m.ntff_ghz = e_cut.freqs_hz.first().copied().unwrap_or(0.0) * 1e-9;
            m.e_plane_dbi = e_dbi.to_vec();
            m.h_plane_dbi = h_dbi.to_vec();
            m.cut_theta_deg = th_deg;
        }
        Ok(m)
    }

    /// The far-field checks wait for the NTFF cuts.
    fn settled(_cx: Cx<'_, Self>, m: &PatchAntennaMeasured) -> bool {
        !m.cut_theta_deg.is_empty()
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&PatchAntennaMeasured>) -> Vec<PlotData> {
        let mut plots = Vec::new();
        let Some(m) = measured else {
            return plots;
        };
        let zip = |x: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
            x.iter().zip(y.iter()).map(|(&a, &b)| [a, b]).collect()
        };
        plots.push(PlotData {
            title: "Input Return Loss |S11(f)|".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "|S11| (dB)".to_owned(),
            series: vec![
                PlotSeries::solid("|S11| FDTD", zip(&m.freqs_ghz, &m.s11_db)),
                PlotSeries::dashed(
                    "-10 dB Match",
                    m.freqs_ghz.iter().map(|&f| [f, -10.0]).collect(),
                ),
            ],
        });
        if !m.cut_theta_deg.is_empty() {
            plots.push(PlotData {
                title: format!("Far-Field Directivity @ {:.2} GHz (GPU NTFF)", m.ntff_ghz),
                x_label: "Elevation Angle θ (deg)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid("E-Plane (φ=0°)", zip(&m.cut_theta_deg, &m.e_plane_dbi)),
                    PlotSeries::dashed("H-Plane (φ=90°)", zip(&m.cut_theta_deg, &m.h_plane_dbi)),
                ],
            });
        }
        let (v_t, _) = cx.run.port1.extract_vi_from_history();
        plots.push(PlotData {
            title: "Port 1 Voltage Ring-Down V1(t)".to_owned(),
            x_label: "Time (ns)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![PlotSeries::solid(
                "V1(t)",
                v_t.iter()
                    .enumerate()
                    .map(|(n, &v)| [(n as f64) * cx.dt * 1e9, v])
                    .collect(),
            )],
        });
        plots
    }

    fn polar_plots(cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        cx.run.polar_plots_now()
    }

    fn radiation_pattern_3d(cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        cx.run.radiation_pattern_3d_now()
    }

    fn summary(cx: Cx<'_, Self>, m: &PatchAntennaMeasured) -> String {
        let bw = m
            .bandwidth_10db_mhz
            .map_or_else(|| "no -10 dB BW".to_owned(), |b| format!("BW={b:.0} MHz"));
        let far = if m.d_max_dbi.is_finite() {
            let hpbw = match (m.hpbw_e_deg, m.hpbw_h_deg) {
                (Some(e), Some(h)) => format!(", HPBW E/H={e:.0}°/{h:.0}°"),
                _ => String::new(),
            };
            format!(", D_max={:.2} dBi{hpbw}", m.d_max_dbi)
        } else {
            String::new()
        };
        format!(
            "f_r={:.2} GHz, |S11|={:.1} dB ({bw}){far} ({}/{} steps)",
            m.f_res_ghz,
            m.s11_min_db,
            cx.step,
            cx.run.recommended_steps()
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut PatchAntennaSpec, ui: &mut egui::Ui) {
        editor::render_patch_antenna_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_patch_antenna_editor(ui: &mut egui::Ui, cfg: &mut PatchAntennaSpec) {
        egui::Grid::new("cfg:patch_antenna")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Substrate εr");
                ui.add(
                    egui::DragValue::new(&mut cfg.epsilon_r)
                        .speed(0.05)
                        .range(1.0..=12.0),
                );
                ui.end_row();

                let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                    ui.label(label);
                    let mut v = *m * 1e3;
                    if ui
                        .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
                        .changed()
                    {
                        *m = v * 1e-3;
                    }
                    ui.end_row();
                };
                mm(ui, "Patch Length (mm)", &mut cfg.patch_length_m, 3.0..=20.0);
                mm(ui, "Patch Width (mm)", &mut cfg.patch_width_m, 3.0..=25.0);
                mm(ui, "Inset Depth (mm)", &mut cfg.inset_length_m, 0.0..=6.0);
                mm(
                    ui,
                    "Substrate Height (mm)",
                    &mut cfg.substrate_height_m,
                    0.2..=3.0,
                );
                mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.1..=1.0);

                run_time_ns(ui, &mut cfg.run_duration_s);
            });
    }
}
