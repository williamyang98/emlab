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
use std::sync::Mutex;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FarFieldId, FarFieldRegion, FarFieldResult,
    FarFieldTicket, Material, Measure, MeshReport, Mesher, NtffProbeHandle, ProbeHandle, ProbeId,
    ScaledProbe, Shape, Simulation, SourceHandle, SourceId,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    Scenario, steps_for,
    report::{
        InfoRow, MetricCheck, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D, Report,
    },
    rf_math::{
        C0_SI, Complex64, ETA_0_SI, gaussian_pulse_steps, recommended_gaussian_pulse, rfft_real,
        rfftfreq,
    },
};

/// The center-fed half-wave slot antenna, in metres: a rectangular slot in a finite PEC plate on
/// `z = 0`, suspended in free space.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotAntennaSpec {
    /// Cell width; the scene is all air, so this is the cell everywhere.
    pub resolution_m: f64,
    pub slot_length_m: f64,
    pub slot_width_m: f64,
    /// Plate beyond each end of the slot.
    pub plate_margin_x_m: f64,
    /// Plate either side of the slot.
    pub plate_margin_y_m: f64,
    /// Air between the plate and the PML in `x` and `y`.
    pub air_side_m: f64,
    /// Air between the plate and the PML above and below.
    pub air_z_m: f64,
    pub pml_cells: usize,
    /// Cells between the PML and the far-field box.
    pub ntff_pml_margin: usize,
    /// Matched Norton source shunt resistance & S11 reference impedance (Booker ≈ 486 Ω).
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    /// Simulated time a run covers (seconds), whatever the mesh's time step.
    pub run_duration_s: f64,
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
            resolution_m: 0.5e-3,
            slot_length_m: 15.0e-3,
            slot_width_m: 0.5e-3,
            plate_margin_x_m: 6.0e-3,
            plate_margin_y_m: 9.0e-3,
            air_side_m: 4.0e-3,
            air_z_m: 6.0e-3,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 500.0,
            f_max_hz: 16.0e9,
            run_duration_s: 0.66e-9,
        }
    }

    /// Ideal half-wave slot resonant frequency `f_0 = c0 / (2 L)`.
    pub fn half_wave_fr_hz(&self) -> f64 {
        C0_SI / (2.0 * self.slot_length_m)
    }

    /// Booker's Babinet-dual resistance for a half-wave slot (`eta0^2 / (4 * 73.13) ≈ 485 Ω`).
    pub fn booker_resistance_ohms(&self) -> f64 {
        (ETA_0_SI * ETA_0_SI) / (4.0 * 73.13)
    }

    /// Plate extent along `x` and `y`.
    pub fn plate_size_m(&self) -> (f64, f64) {
        (
            self.slot_length_m + 2.0 * self.plate_margin_x_m,
            self.slot_width_m + 2.0 * self.plate_margin_y_m,
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("resolution_m", self.resolution_m),
            ("slot_length_m", self.slot_length_m),
            ("slot_width_m", self.slot_width_m),
            ("plate_margin_x_m", self.plate_margin_x_m),
            ("plate_margin_y_m", self.plate_margin_y_m),
            ("air_side_m", self.air_side_m),
            ("air_z_m", self.air_z_m),
            ("f_max_hz", self.f_max_hz),
            ("z_ref_ohms", self.z_ref_ohms),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if self.pml_cells < 4 {
            return Err("pml_cells must be >= 4".into());
        }
        Ok(())
    }

    /// The plate with the slot carved out of it, the matched Norton feed (a resistor and a
    /// source on the same edges) across the slot at its centre, a voltage probe on those edges,
    /// and a far-field box just inside the PML.
    pub fn geometry(&self) -> Result<SlotAntennaGeometry, String> {
        self.validate()?;
        let (px, py) = self.plate_size_m();
        let slot_x = (self.plate_margin_x_m, self.plate_margin_x_m + self.slot_length_m);
        let slot_y = (self.plate_margin_y_m, self.plate_margin_y_m + self.slot_width_m);

        let mut scene = ContinuousScene::new();
        let plate = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, px), (0.0, py)));
        let slot = scene.remove(Shape::sheet_xy(0.0, slot_x, slot_y));
        scene.label(plate, "plate").label(slot, "slot");

        let xc = 0.5 * (slot_x.0 + slot_x.1);
        let gap = Aabb::cuboid([xc, slot_y.0, 0.0], [xc, slot_y.1, 0.0]);
        let id = scene.add_resistor(gap, Axis3D::Y, self.z_ref_ohms as f32);
        scene.label(id, "feed_resistor");
        let feed = scene.add_source(gap, Axis3D::Y);
        scene.label(feed, "slot_feed");
        let voltage = scene.add_probe(gap, Measure::Voltage(Axis3D::Y));
        scene.label(voltage, "slot_v");
        let far_field = scene.add_far_field(
            FarFieldRegion::Inset(self.ntff_pml_margin),
            self.ntff_freqs_hz(),
        );
        scene.label(far_field, "slot_ntff");
        Ok(SlotAntennaGeometry {
            scene,
            feed,
            voltage,
            far_field,
        })
    }

    /// `resolution_m` cells, air on every side and PML on every face. The air is at least a
    /// quarter wavelength deep at the lowest far-field frequency, and the slot's edges get
    /// straddling cells by the thirds rule (@pitfall(PIT-007)).
    pub fn mesher(&self) -> Mesher {
        Mesher::new(self.f_max_hz)
            .min_frequency(self.ntff_freqs_hz()[0])
            .resolution(self.resolution_m)
            .pml(self.pml_cells)
            .padding(self.air_side_m)
            .padding_axis(Axis3D::Z, self.air_z_m, self.air_z_m)
            .quarter_wave_padding(true)
            .thirds_rule(true)
            .courant_number(0.99)
    }

    /// The geometry, meshed.
    pub fn compile(&self) -> Result<(SlotAntennaGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry()?;
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }

    /// 17 far-field frequencies spanning +/- 25% around the half-wave `f_0`.
    pub fn ntff_freqs_hz(&self) -> Vec<f64> {
        let f_center = self.half_wave_fr_hz();
        let f_lo = (0.75 * f_center).max(1.0e9);
        let f_hi = 1.25 * f_center;
        let n = 17usize;
        (0..n)
            .map(|i| f_lo + (f_hi - f_lo) * (i as f64) / ((n - 1) as f64))
            .collect()
    }
}

/// The slot antenna declared in metres, with the ids of its feed, probe and far-field box.
pub struct SlotAntennaGeometry {
    pub scene: ContinuousScene,
    pub feed: SourceId,
    pub voltage: ProbeId,
    pub far_field: FarFieldId,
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
    /// The voltage across the feed gap (identical to the feed edges).
    v_probe: ScaledProbe,
    ntff_probe: NtffProbeHandle,
    ntff_freqs_hz: Vec<f64>,
    /// Cached `(h_plane_xz_full, e_plane_yz_full, sphere_3d)` GPU far-field cuts from the latest NTFF eval.
    cached_cuts: Mutex<Option<(FarFieldResult, FarFieldResult, Option<FarFieldResult>)>>,
    grid_size: Vector3<usize>,
    z_plate: usize,
}

impl SlotAntennaScenario {
    pub fn build(spec: SlotAntennaSpec, stream: GpuStream) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        let dt = discrete.dt;
        let sim = discrete.bake_simulation(stream).map_err(|e| e.to_string())?;
        let src = sim.source(geom.feed).ok_or("feed was not baked")?;
        let v_probe = sim
            .probe(geom.voltage)
            .cloned()
            .ok_or("feed voltage probe was not baked")?;
        let ntff_probe = sim
            .far_field(geom.far_field)
            .cloned()
            .ok_or("far-field box was not baked")?;

        // Broadband Gaussian pulse (amplitude 1.0 A), as long as it takes to rise and fall.
        let n_wf = gaussian_pulse_steps(dt, spec.f_max_hz, 20.0, 4.5);
        let waveform: Vec<f32> = recommended_gaussian_pulse(dt, spec.f_max_hz, n_wf, 1.0, 20.0, 4.5);

        Ok((
            sim,
            Self {
                ntff_freqs_hz: spec.ntff_freqs_hz(),
                spec,
                dt,
                waveform,
                sources: vec![src],
                v_probe,
                ntff_probe,
                cached_cuts: Mutex::new(None),
                grid_size: report.grid.size,
                z_plate: report.grid.nearest_line(Axis3D::Z, 0.0).0,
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
        let v_t: Vec<f64> = self.v_probe.history().into_iter().map(|(_, v)| v).collect();
        let n = v_t.len();
        if n < 64 {
            return None;
        }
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
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        // The window the antenna tests have always waited out.
        Some(crate::rf_math::gaussian_pulse_window_s(self.spec.f_max_hz, 20.0, 4.5))
    }

    fn title(&self) -> String {
        format!(
            "Half-Wave Slot Antenna ({:.1} GHz, L={:.1} mm, W={:.2} mm)",
            self.spec.half_wave_fr_hz() * 1e-9,
            self.spec.slot_length_m * 1e3,
            self.spec.slot_width_m * 1e3
        )
    }

    fn description(&self) -> &'static str {
        "10 GHz center-fed half-wave rectangular slot antenna in a finite XY PEC sheet (Babinet dual of a half-wave dipole), validating broadband S11(f)/Z_in(f) against Booker's relation and bidirectional GPU NTFF radiation patterns."
    }

    fn suggested_z_slice(&self) -> usize {
        self.z_plate
    }

    fn recommended_steps(&self) -> usize {
        steps_for(self.spec.run_duration_s, self.dt)
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.v_probe.handle]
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

    fn evaluate(&self, current_step: usize, dt: f64) -> Report {
        let f_theory_ghz = self.spec.half_wave_fr_hz() * 1e-9;
        let booker_r = self.spec.booker_resistance_ohms();
        let sz = self.grid_size;
        let (plate_x, plate_y) = self.spec.plate_size_m();

        let info = vec![
            InfoRow::new(
                "Grid / dx / dt",
                format!(
                    "{}×{}×{}, dx = {:.2} mm, dt = {:.3} ps",
                    sz.x,
                    sz.y,
                    sz.z,
                    self.spec.resolution_m * 1e3,
                    dt * 1e12
                ),
            ),
            InfoRow::new(
                "Slot Geometry",
                format!(
                    "L = {:.1} mm, W = {:.2} mm, Plate = {:.1}×{:.1} mm",
                    self.spec.slot_length_m * 1e3,
                    self.spec.slot_width_m * 1e3,
                    plate_x * 1e3,
                    plate_y * 1e3,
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
            return Report {
                summary: format!(
                    "Step {current_step}/{}: collecting slot voltage waveform...",
                    self.recommended_steps()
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

        Report {
            summary: format!(
                "Step {current_step}/{}: f_r = {:.3} GHz (|S11| = {:.1} dB, Z_in = {:.0} Ω) | {ntff_summary}",
                self.recommended_steps(),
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
