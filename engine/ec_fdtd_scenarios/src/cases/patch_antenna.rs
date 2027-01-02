//! 10 GHz inset-fed rectangular microstrip patch antenna scenario with broadband S11 frequency
//! response and full-GPU NTFF far-field radiation pattern validation. The antenna is that of [`antenna_3d`].
//!
//! Validates:
//! - Fundamental `TM_10` resonant frequency `f_r` against the Balanis Ch. 14 transmission-line
//!   cavity model
//! - Input return loss `|S11(f_r)| <= -10 dB` and `-10 dB` impedance bandwidth from co-located
//!   `(V, I)` microstrip `PortProbe` spectra
//! - Exact broadside directivity (`5.0 .. 9.5 dBi`), front-to-back ratio (`>= 8.0 dB`), and
//!   E/H-plane half-power beamwidths from the 6-face GPU NTFF Huygens-box probe

use antenna_3d::{AntennaRun, AntennaSimulation, CUT_HALF_SAMPLES, PatchConfig, SPHERE_N_PHI, SPHERE_N_THETA};
use ec_fdtd_3d::{FarFieldResult, FarFieldTicket, NtffProbeHandle, ProbeHandle, PulsedRun, Simulation, SourceHandle};
use gpu_common::GpuStream;

use crate::{
    ComparedWith, CompiledScene, StopRule, Tier,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{
        InfoRow, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries,
        RadiationPattern3D,
    },
};

impl LiveRun for AntennaRun {
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        Some(AntennaRun::pulse_duration_s(self))
    }

    fn suggested_z_slice(&self) -> usize {
        self.substrate_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.total_steps()
    }

    fn sources(&self) -> &[SourceHandle] {
        PulsedRun::sources(self)
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        PulsedRun::probes(self)
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        self.far_field_boxes()
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        self.eval_far_field(sim).unwrap_or_default()
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        self.set_far_field(results);
    }

    fn on_reset(&self) {
        self.set_far_field(Vec::new());
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        PulsedRun::source_sample(self, step, source_idx)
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
    spec: PatchConfig::rogers_10ghz,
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
    /// The voltage at the port, a sample for each step.
    pub v_port: Vec<f64>,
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
    type Spec = PatchConfig;
    type Run = AntennaRun;
    type Measured = PatchAntennaMeasured;

    const NAMESPACE: &'static str = "antenna";
    const CATEGORY: &'static str = "7. Antennas (NTFF)";
    const DESCRIPTION: &'static str = "10 GHz inset-fed rectangular microstrip patch antenna with matched 50 Ω Norton feed, broadband S11(f) return-loss extraction, and full-GPU NTFF Huygens-box E/H-plane far-field directivity.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<PatchAntenna>; 1] = [&PATCH_10GHZ];
        &VARIANTS
    }

    fn tier(_spec: &PatchConfig) -> Tier {
        Tier::Standard
    }

    fn title(spec: &PatchConfig) -> String {
        format!(
            "Inset-Fed Patch Antenna ({:.1} GHz, εr={:.1}, h={:.2} mm)",
            spec.estimated_resonance_hz() * 1e-9,
            spec.epsilon_r,
            spec.substrate_height_m * 1e3
        )
    }

    fn stop_rule(_spec: &PatchConfig) -> StopRule {
        StopRule::EnergyDecay {
            decay_db: -40.0,
            max_time_s: 3.0e-9,
        }
    }

    fn compile_scene(spec: &PatchConfig) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh())
    }

    fn build(
        spec: &PatchConfig,
        stream: GpuStream,
    ) -> Result<(Simulation, AntennaRun), String> {
        let (antenna, ..) = AntennaSimulation::from_config(stream, spec.clone())?;
        Ok(antenna.into_parts())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, [nx, ny, nz]) = (cx.spec, cx.run.mesh.grid_size);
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
                format!("{:.2} GHz", spec.estimated_resonance_hz() * 1e-9),
            ),
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{} (dx={:.2} mm in the substrate)",
                    nx,
                    ny,
                    nz,
                    spec.resolution_m * 1e3
                ),
            ),
        ]
    }

    /// Resonance within 8% of Balanis and matched below -10 dB, read as the port fills; then,
    /// from the NTFF cuts, a patch's directivity, front-to-back ratio and a radiated power.
    fn expectations(spec: &PatchConfig) -> Vec<Expect<PatchAntennaMeasured>> {
        type M = PatchAntennaMeasured;
        let f_balanis_ghz = spec.estimated_resonance_hz() * 1e-9;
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
        let results = cx.run.results(cx.step);
        let Some(resonance) = results.resonance() else {
            return Err(Pending(format!(
                "Stepping {}/{} (collecting port samples & GPU NTFF DFT)...",
                cx.step,
                cx.run.total_steps()
            )));
        };
        let mut m = PatchAntennaMeasured {
            f_res_ghz: resonance.freq_hz * 1e-9,
            s11_min_db: resonance.s11_db,
            bandwidth_10db_mhz: resonance.bandwidth_hz.map(|hz| hz * 1e-6),
            s11_db: results.s11_db(),
            freqs_ghz: results.freqs_hz.iter().map(|f| f * 1e-9).collect(),
            v_port: results.port_voltage_v,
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
        if let Some(far_field) = results.far_field {
            let first_half = |plane: &[f64]| plane[..CUT_HALF_SAMPLES].to_vec();
            m.d_max_dbi = far_field.peak_dbi();
            m.front_to_back_db = far_field.front_to_back_db();
            [m.hpbw_e_deg, m.hpbw_h_deg] = far_field.beamwidths_deg();
            m.radiated_power_w = far_field.radiated_power();
            m.ntff_ghz = far_field.freq_hz() * 1e-9;
            m.cut_theta_deg = far_field.e_plane.theta_rad[..CUT_HALF_SAMPLES].iter().map(|t| t.to_degrees()).collect();
            m.e_plane_dbi = first_half(&far_field.e_plane.directivity_dbi);
            m.h_plane_dbi = first_half(&far_field.h_plane.directivity_dbi);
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
        plots.push(PlotData {
            title: "Port 1 Voltage Ring-Down V1(t)".to_owned(),
            x_label: "Time (ns)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![PlotSeries::solid(
                "V1(t)",
                m.v_port
                    .iter()
                    .enumerate()
                    .map(|(n, &v)| [(n as f64) * cx.dt * 1e9, v])
                    .collect(),
            )],
        });
        plots
    }

    fn polar_plots(cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        let Some(far_field) = cx.run.far_field() else {
            return Vec::new();
        };
        let to_polar = |res: &FarFieldResult| -> Vec<[f64; 2]> {
            let n = res.directivity_dbi.len();
            let step = 360.0 / ((n - 1) as f64);
            res.directivity_dbi
                .iter()
                .enumerate()
                .map(|(i, &d)| [(i as f64) * step, d])
                .collect()
        };
        vec![PolarPlotData {
            title: format!("Polar Radiation Pattern @ {:.2} GHz", far_field.freq_hz() * 1e-9),
            unit_label: "dBi".to_owned(),
            floor_db: -30.0,
            ceil_db: None,
            series: vec![
                PolarPlotSeries::solid("E-Plane (XZ, φ=0°/180°)", to_polar(&far_field.e_plane)),
                PolarPlotSeries::dashed("H-Plane (YZ, φ=90°/270°)", to_polar(&far_field.h_plane)),
            ],
        }]
    }

    fn radiation_pattern_3d(cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        let sphere = cx.run.far_field()?.sphere;
        Some(RadiationPattern3D {
            title: format!("Patch Antenna 3D Lobe @ {:.2} GHz", sphere.freqs_hz[0] * 1e-9),
            freq_hz: sphere.freqs_hz[0],
            n_theta: SPHERE_N_THETA,
            n_phi: SPHERE_N_PHI,
            theta_rad: sphere.theta_rad.iter().copied().step_by(SPHERE_N_PHI).collect(),
            phi_rad: sphere.phi_rad[..SPHERE_N_PHI].to_vec(),
            directivity_dbi: sphere.directivity_dbi,
            radiated_power_w: sphere.radiated_power[0],
            origin: Some(cx.run.far_field_box().center_cells()),
        })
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
            cx.run.total_steps()
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut PatchConfig, ui: &mut egui::Ui) {
        editor::render_patch_antenna_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    use super::*;
    use crate::editors::*;

    pub(super) fn render_patch_antenna_editor(ui: &mut egui::Ui, cfg: &mut PatchConfig) {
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
