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
    ComparedWith, CompiledScene, StopRule, Tier, steps_for,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{
        InfoRow, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D,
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

/// Largest distance between the points of the spectrum.
const SPECTRUM_BIN_HZ: f64 = 50e6;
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

        // The resonance is one of the points, so their distance is set in Hz and not by the timestep
        let min_nfft = (1.0 / (dt * SPECTRUM_BIN_HZ)).ceil() as usize;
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

/// The slot's input spectrum over the pulse's band, and its resonance.
#[derive(Clone, Debug)]
pub struct SlotSpectrum {
    pub freqs_ghz: Vec<f64>,
    pub s11_db: Vec<f64>,
    pub r_in_ohms: Vec<f64>,
    pub x_in_ohms: Vec<f64>,
    pub f_res_ghz: f64,
    pub s11_min_db: f64,
    pub r_res_ohms: f64,
    pub x_res_ohms: f64,
    pub bw_10db_mhz: Option<f64>,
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

impl LiveRun for SlotAntennaScenario {
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        // The window the antenna tests have always waited out.
        Some(crate::rf_math::gaussian_pulse_window_s(self.spec.f_max_hz, 20.0, 4.5))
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
}

impl SlotAntennaScenario {
    pub(crate) fn polar_plots_now(&self) -> Vec<PolarPlotData> {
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

    pub(crate) fn radiation_pattern_3d_now(&self) -> Option<RadiationPattern3D> {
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

// ---------------------------------------------------------------------------------------------
// The family: its variant, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A centre-fed half-wave slot in a PEC sheet: Booker's impedance and a bidirectional far field.
pub struct SlotAntenna;

pub static SLOT_10GHZ: Variant<SlotAntenna> = Variant {
    slug: "antenna/slot_10ghz",
    label: "Slot Antenna: 10 GHz Half-Wave (NTFF)",
    brief: "10 GHz half-wave slot (Babinet dual): Booker Z_in ~485 Ω, bidirectional ±Z NTFF",
    spec: SlotAntennaSpec::free_space_10ghz,
};

/// The slot's input spectrum and, once the NTFF cuts are in, its far field. Far-field values
/// are NaN until then.
#[derive(Clone, Debug)]
pub struct SlotAntennaMeasured {
    pub spectrum: SlotSpectrum,
    pub d_max_dbi: f64,
    pub d_pos_z_dbi: f64,
    pub d_neg_z_dbi: f64,
    /// `|D(+Z) - D(-Z)|`.
    pub symmetry_error_db: f64,
    /// `D(+Z) - D(θ = 90°)` on the H-plane.
    pub h_plane_null_db: f64,
    pub ntff_ghz: f64,
    /// H- and E-plane cuts over θ: θ (deg), dBi.
    pub cut_theta_deg: Vec<f64>,
    pub h_plane_dbi: Vec<f64>,
    pub e_plane_dbi: Vec<f64>,
}

impl ScenarioFamily for SlotAntenna {
    type Spec = SlotAntennaSpec;
    type Run = SlotAntennaScenario;
    type Measured = SlotAntennaMeasured;

    const NAMESPACE: &'static str = "antenna";
    const CATEGORY: &'static str = "7. Antennas (NTFF)";
    const DESCRIPTION: &'static str = "10 GHz center-fed half-wave rectangular slot antenna in a finite XY PEC sheet (Babinet dual of a half-wave dipole), validating broadband S11(f)/Z_in(f) against Booker's relation and bidirectional GPU NTFF radiation patterns.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<SlotAntenna>; 1] = [&SLOT_10GHZ];
        &VARIANTS
    }

    fn tier(_spec: &SlotAntennaSpec) -> Tier {
        Tier::Standard
    }

    fn title(spec: &SlotAntennaSpec) -> String {
        format!(
            "Half-Wave Slot Antenna ({:.1} GHz, L={:.1} mm, W={:.2} mm)",
            spec.half_wave_fr_hz() * 1e-9,
            spec.slot_length_m * 1e3,
            spec.slot_width_m * 1e3
        )
    }

    fn stop_rule(_spec: &SlotAntennaSpec) -> StopRule {
        StopRule::EnergyDecay {
            decay_db: -40.0,
            max_time_s: 3.0e-9,
        }
    }

    fn compile_scene(spec: &SlotAntennaSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &SlotAntennaSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, SlotAntennaScenario), String> {
        SlotAntennaScenario::build(spec.clone(), stream)
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, sz) = (cx.spec, cx.run.grid_size);
        let (plate_x, plate_y) = spec.plate_size_m();
        vec![
            InfoRow::new(
                "Grid / dx / dt",
                format!(
                    "{}×{}×{}, dx = {:.2} mm, dt = {:.3} ps",
                    sz.x,
                    sz.y,
                    sz.z,
                    spec.resolution_m * 1e3,
                    cx.dt * 1e12
                ),
            ),
            InfoRow::new(
                "Slot Geometry",
                format!(
                    "L = {:.1} mm, W = {:.2} mm, Plate = {:.1}×{:.1} mm",
                    spec.slot_length_m * 1e3,
                    spec.slot_width_m * 1e3,
                    plate_x * 1e3,
                    plate_y * 1e3,
                ),
            ),
            InfoRow::new(
                "Babinet / Booker Theory",
                format!(
                    "f0 = c0/(2L) = {:.2} GHz, R_slot ≈ {:.0} Ω, Z_ref = {:.0} Ω",
                    spec.half_wave_fr_hz() * 1e-9,
                    spec.booker_resistance_ohms(),
                    spec.z_ref_ohms
                ),
            ),
        ]
    }

    /// Resonance within 8% of `c0 / 2L`, matched below -10 dB with a resistance near Booker's,
    /// read as the port fills; then, from the NTFF cuts, a dipole-like directivity radiated
    /// equally to ±Z with a null along the plate.
    fn expectations(spec: &SlotAntennaSpec) -> Vec<Expect<SlotAntennaMeasured>> {
        type M = SlotAntennaMeasured;
        let f_ghz = spec.half_wave_fr_hz() * 1e-9;
        vec![
            Expect::near("Resonant Freq f_r", |m: &M| m.spectrum.f_res_ghz, f_ghz, 0.08 * f_ghz)
                .digits(3)
                .unit("GHz")
                .live(),
            Expect::below("Return Loss |S11(f_r)|", |m: &SlotAntennaMeasured| m.spectrum.s11_min_db, -10.0)
                .digits(2)
                .unit("dB")
                .live(),
            Expect::within("Input Resistance Re(Z_in)", |m: &SlotAntennaMeasured| m.spectrum.r_res_ohms, 250.0, 750.0)
                .reference(spec.booker_resistance_ohms())
                .digits(0)
                .unit("Ω")
                .live(),
            Expect::within("Peak Directivity D_max", |m: &SlotAntennaMeasured| m.d_max_dbi, 1.5, 6.0)
                .reference(2.15)
                .digits(2)
                .unit("dBi"),
            Expect::below(
                "Bidirectional Symmetry |D(+Z)-D(-Z)|",
                |m: &SlotAntennaMeasured| m.symmetry_error_db,
                0.5,
            )
            .digits(3)
            .unit("dB"),
            Expect::above("H-Plane End-Fire Null (θ=90°)", |m: &SlotAntennaMeasured| m.h_plane_null_db, 15.0)
                .unit("dB"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<SlotAntennaMeasured, Pending> {
        let run = cx.run;
        let Some(spectrum) = run.extract_impedance_spectrum(cx.dt) else {
            return Err(Pending(format!(
                "Step {}/{}: collecting slot voltage waveform...",
                cx.step,
                run.recommended_steps()
            )));
        };
        let mut m = SlotAntennaMeasured {
            spectrum,
            d_max_dbi: f64::NAN,
            d_pos_z_dbi: f64::NAN,
            d_neg_z_dbi: f64::NAN,
            symmetry_error_db: f64::NAN,
            h_plane_null_db: f64::NAN,
            ntff_ghz: f64::NAN,
            cut_theta_deg: Vec::new(),
            h_plane_dbi: Vec::new(),
            e_plane_dbi: Vec::new(),
        };
        let cached = run.cached_cuts.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((h_cut, e_cut, _)) = cached
            && !h_cut.freqs_hz.is_empty()
            && !e_cut.freqs_hz.is_empty()
        {
            let n_half = SLOT_CUT_HALF_SAMPLES
                .min(h_cut.directivity_dbi.len())
                .min(e_cut.directivity_dbi.len());
            let h_dbi = &h_cut.directivity_dbi[..n_half];
            let e_dbi = &e_cut.directivity_dbi[..n_half];
            if !h_dbi.is_empty() && !e_dbi.is_empty() {
                let d_pos_z = h_dbi[0];
                let d_neg_z = *h_dbi.last().unwrap_or(&-30.0);
                // H-plane (XZ, phi=0) end-fire null at theta = 90 deg (middle sample of 0..=180)
                let mid = h_dbi.len() / 2;
                m.d_max_dbi = h_dbi
                    .iter()
                    .chain(e_dbi.iter())
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                m.d_pos_z_dbi = d_pos_z;
                m.d_neg_z_dbi = d_neg_z;
                m.symmetry_error_db = (d_pos_z - d_neg_z).abs();
                m.h_plane_null_db = d_pos_z - h_dbi[mid];
                m.ntff_ghz = h_cut.freqs_hz[0] * 1e-9;
                m.cut_theta_deg = h_cut.theta_rad[..n_half]
                    .iter()
                    .map(|t| t.to_degrees())
                    .collect();
                m.h_plane_dbi = h_dbi.to_vec();
                m.e_plane_dbi = e_dbi.to_vec();
            }
        }
        Ok(m)
    }

    /// The far-field checks wait for the NTFF cuts.
    fn settled(_cx: Cx<'_, Self>, m: &SlotAntennaMeasured) -> bool {
        !m.cut_theta_deg.is_empty()
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&SlotAntennaMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        let sd = &m.spectrum;
        let clamp = |y: &[f64], lo: f64, hi: f64| -> Vec<[f64; 2]> {
            sd.freqs_ghz
                .iter()
                .zip(y.iter())
                .map(|(&f, &v)| [f, v.clamp(lo, hi)])
                .collect()
        };
        let ref_10db = match (sd.freqs_ghz.first(), sd.freqs_ghz.last()) {
            (Some(&a), Some(&b)) => vec![[a, -10.0], [b, -10.0]],
            _ => Vec::new(),
        };
        let mut plots = vec![
            PlotData {
                title: format!(
                    "Slot Input Return Loss |S11(f)| (Z0 = {:.0} Ω)",
                    cx.spec.z_ref_ohms
                ),
                x_label: "Frequency (GHz)".into(),
                y_label: "|S11| (dB)".into(),
                series: vec![
                    PlotSeries::solid("|S11| (FDTD)", clamp(&sd.s11_db, -40.0, f64::INFINITY)),
                    PlotSeries::dashed("-10 dB match", ref_10db),
                ],
            },
            PlotData {
                title: "Slot Input Impedance Z_in(f)".into(),
                x_label: "Frequency (GHz)".into(),
                y_label: "Impedance (Ω)".into(),
                series: vec![
                    PlotSeries::solid("Re(Z_in)", clamp(&sd.r_in_ohms, -100.0, 1200.0)),
                    PlotSeries::dashed("Im(Z_in)", clamp(&sd.x_in_ohms, -600.0, 600.0)),
                ],
            },
        ];
        if !m.cut_theta_deg.is_empty() {
            let cut = |d: &[f64]| -> Vec<[f64; 2]> {
                m.cut_theta_deg
                    .iter()
                    .zip(d.iter())
                    .map(|(&t, &d)| [t, d.max(-30.0)])
                    .collect()
            };
            plots.push(PlotData {
                title: format!(
                    "GPU NTFF Directivity @ {:.2} GHz (Bidirectional ±Z)",
                    m.ntff_ghz
                ),
                x_label: "θ (deg, 0°=+Z, 90°=plate, 180°=-Z)".into(),
                y_label: "Directivity (dBi)".into(),
                series: vec![
                    PlotSeries::solid("H-plane (XZ, φ=0°)", cut(&m.h_plane_dbi)),
                    PlotSeries::dashed("E-plane (YZ, φ=90°)", cut(&m.e_plane_dbi)),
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

    fn summary(cx: Cx<'_, Self>, m: &SlotAntennaMeasured) -> String {
        let sd = &m.spectrum;
        let ntff = if m.d_max_dbi.is_finite() {
            format!(
                "D_max = {:.2} dBi, |D(+Z)-D(-Z)| = {:.2} dB, H-null = {:.1} dB",
                m.d_max_dbi, m.symmetry_error_db, m.h_plane_null_db
            )
        } else {
            "NTFF pending".to_owned()
        };
        let bw = sd
            .bw_10db_mhz
            .map_or_else(|| "narrow".to_owned(), |bw| format!("BW={bw:.0} MHz"));
        format!(
            "Step {}/{}: f_r = {:.3} GHz (|S11| = {:.1} dB, {bw}, Z_in = {:.0} {:+.0}j Ω) | {ntff}",
            cx.step,
            cx.run.recommended_steps(),
            sd.f_res_ghz,
            sd.s11_min_db,
            sd.r_res_ohms,
            sd.x_res_ohms,
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut SlotAntennaSpec, ui: &mut egui::Ui) {
        editor::render_slot_antenna_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_slot_antenna_editor(ui: &mut egui::Ui, cfg: &mut SlotAntennaSpec) {
        egui::Grid::new("cfg:slot_antenna")
            .num_columns(2)
            .show(ui, |ui| {
                let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                    ui.label(label);
                    let mut v = *m * 1e3;
                    if ui
                        .add(egui::DragValue::new(&mut v).speed(0.1).range(range))
                        .changed()
                    {
                        *m = v * 1e-3;
                    }
                    ui.end_row();
                };
                mm(ui, "Slot Length (mm)", &mut cfg.slot_length_m, 5.0..=32.0);
                mm(ui, "Slot Width (mm)", &mut cfg.slot_width_m, 0.1..=3.0);
                mm(
                    ui,
                    "Plate Margin X (mm)",
                    &mut cfg.plate_margin_x_m,
                    2.0..=16.0,
                );
                mm(
                    ui,
                    "Plate Margin Y (mm)",
                    &mut cfg.plate_margin_y_m,
                    2.0..=16.0,
                );
                mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.1..=1.0);

                ui.label("Feed Z_ref (Ω)");
                ui.add(
                    egui::DragValue::new(&mut cfg.z_ref_ohms)
                        .speed(10.0)
                        .range(50.0..=1000.0),
                );
                ui.end_row();

                run_time_ns(ui, &mut cfg.run_duration_s);
            });
    }
}
