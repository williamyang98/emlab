//! A slot half a wavelength long in a bare plate in air, fed in its middle, at 10 GHz. It is the counterpart of a half-wave
//! dipole, so there are formulas for it. The antenna is that of [`antenna_3d`], whose slots on a board are checked in its
//! own tests.

use antenna_3d::{AntennaDesign as _, AntennaRun, AntennaSimulation, CUT_HALF_SAMPLES, SlotConfig};
use ec_fdtd_3d::{PulsedRun as _, Simulation};
use gpu_common::GpuStream;

use crate::{
    ComparedWith, CompiledScene, StopRule, Tier,
    antenna_run::{self, zip},
    family::{Cx, Expect, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries, PolarPlotData, RadiationPattern3D},
};

pub struct SlotAntenna;

pub static SLOT_10GHZ: Variant<SlotAntenna> = Variant {
    slug: "antenna/slot_10ghz",
    label: "Slot Antenna: 10 GHz Half-Wave (NTFF)",
    brief: "10 GHz half-wave slot in a plate: resistance near 486 Ω by Booker, and the same to both sides",
    spec: SlotConfig::bare_plate_10ghz,
};

/// The match in the slot and, once it is in, the far field.
#[derive(Clone, Debug)]
pub struct SlotAntennaMeasured {
    pub f_res_ghz: f64,
    pub s11_min_db: f64,
    /// At the resonance.
    pub r_res_ohms: f64,
    pub x_res_ohms: f64,
    pub freqs_ghz: Vec<f64>,
    pub s11_db: Vec<f64>,
    pub r_in_ohms: Vec<f64>,
    pub x_in_ohms: Vec<f64>,
    pub far: Option<SlotFarField>,
}

#[derive(Clone, Debug)]
pub struct SlotFarField {
    pub freq_ghz: f64,
    pub d_max_dbi: f64,
    /// How much more goes to one side of the plate than to the other (dB).
    pub difference_db: f64,
    /// How much less goes along the slot than straight away from it (dB).
    pub h_plane_null_db: f64,
    pub theta_deg: Vec<f64>,
    pub h_plane_dbi: Vec<f64>,
    pub e_plane_dbi: Vec<f64>,
}

impl SlotAntennaMeasured {
    /// A number of the far field, NaN before there is one.
    fn far(&self, number: impl Fn(&SlotFarField) -> f64) -> f64 {
        self.far.as_ref().map_or(f64::NAN, number)
    }
}

impl ScenarioFamily for SlotAntenna {
    type Spec = SlotConfig;
    type Run = AntennaRun;
    type Measured = SlotAntennaMeasured;

    const NAMESPACE: &'static str = "antenna";
    const CATEGORY: &'static str = "7. Antennas (NTFF)";
    const DESCRIPTION: &'static str = "10 GHz half-wave slot in a bare metal plate in air, fed in its middle. It is the counterpart of a half-wave dipole, so its resonance and its resistance are compared with Booker's formulas, and its far field has to be the same on both sides of the plate.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<SlotAntenna>; 1] = [&SLOT_10GHZ];
        &VARIANTS
    }

    fn tier(_spec: &SlotConfig) -> Tier {
        Tier::Standard
    }

    fn title(spec: &SlotConfig) -> String {
        format!(
            "Half-Wave Slot Antenna ({:.1} GHz, L={:.1} mm, W={:.2} mm)",
            spec.half_wave_hz() * 1e-9,
            spec.slot_length_m * 1e3,
            spec.slot_width_m * 1e3
        )
    }

    fn stop_rule(_spec: &SlotConfig) -> StopRule {
        StopRule::EnergyDecay { decay_db: -40.0, max_time_s: 3.0e-9 }
    }

    fn compile_scene(spec: &SlotConfig) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh())
    }

    fn build(spec: &SlotConfig, stream: GpuStream) -> Result<(Simulation, AntennaRun), String> {
        let (antenna, ..) = AntennaSimulation::from_config(stream, spec)?;
        Ok(antenna.into_parts())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, [nx, ny, nz]) = (cx.spec, cx.run.mesh.grid_size);
        let (plate_x, plate_y) = spec.ground_size_m();
        vec![
            InfoRow::new("Slot", format!("{:.1} × {:.2} mm", spec.slot_length_m * 1e3, spec.slot_width_m * 1e3)),
            InfoRow::new("Plate", format!("{:.1} × {:.1} mm", plate_x * 1e3, plate_y * 1e3)),
            InfoRow::new("Half a wavelength at", format!("{:.2} GHz", spec.half_wave_hz() * 1e-9)),
            InfoRow::new("Resistance by Booker", format!("{:.0} Ω", SlotConfig::booker_resistance_ohms())),
            InfoRow::new("Grid", format!("{nx}×{ny}×{nz} (up to {:.2} mm)", spec.resolution_m * 1e3)),
        ]
    }

    /// The formulas are for a thin slot in an endless plate. Ours has a width, which lowers the resonance, and edges, which
    /// change the directivity.
    fn expectations(spec: &SlotConfig) -> Vec<Expect<SlotAntennaMeasured>> {
        type M = SlotAntennaMeasured;
        let f_ghz = spec.half_wave_hz() * 1e-9;
        vec![
            Expect::near("Resonant Freq f_r", |m: &M| m.f_res_ghz, f_ghz, 0.08 * f_ghz).digits(3).unit("GHz").live(),
            Expect::below("Return Loss |S11(f_r)|", |m: &M| m.s11_min_db, -10.0).digits(2).unit("dB").live(),
            Expect::within("Input Resistance Re(Z_in)", |m: &M| m.r_res_ohms, 250.0, 750.0)
                .reference(SlotConfig::booker_resistance_ohms())
                .digits(0)
                .unit("Ω")
                .live(),
            Expect::within("Peak Directivity D_max", |m: &M| m.far(|far| far.d_max_dbi), 1.5, 6.0)
                .reference(2.15)
                .digits(2)
                .unit("dBi"),
            Expect::below("Bidirectional Symmetry |D(+Z)-D(-Z)|", |m: &M| m.far(|far| far.difference_db), 0.5)
                .digits(3)
                .unit("dB"),
            Expect::above("H-Plane End-Fire Null (θ=90°)", |m: &M| m.far(|far| far.h_plane_null_db), 15.0).unit("dB"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<SlotAntennaMeasured, Pending> {
        let results = cx.run.results(cx.step);
        let found = results.resonance().and_then(|resonance| Some((resonance, results.match_at(resonance.freq_hz)?.1)));
        let Some((resonance, z_in)) = found else {
            return Err(Pending(format!("Stepping {}/{}...", cx.step, cx.run.total_steps())));
        };
        let far = results.far_field.as_ref().map(|far| {
            let half = |plane: &[f64]| plane[..CUT_HALF_SAMPLES].to_vec();
            let h_plane_dbi = half(&far.xz_plane.directivity_dbi);
            SlotFarField {
                freq_ghz: far.freq_hz() * 1e-9,
                d_max_dbi: far.peak_dbi(),
                difference_db: far.front_to_back_db().abs(),
                h_plane_null_db: h_plane_dbi[0] - h_plane_dbi[CUT_HALF_SAMPLES / 2],
                theta_deg: far.xz_plane.theta_rad[..CUT_HALF_SAMPLES].iter().map(|t| t.to_degrees()).collect(),
                h_plane_dbi,
                e_plane_dbi: half(&far.yz_plane.directivity_dbi),
            }
        });
        Ok(SlotAntennaMeasured {
            f_res_ghz: resonance.freq_hz * 1e-9,
            s11_min_db: resonance.s11_db,
            r_res_ohms: z_in.re,
            x_res_ohms: z_in.im,
            s11_db: results.s11_db(),
            freqs_ghz: results.freqs_hz.iter().map(|f| f * 1e-9).collect(),
            r_in_ohms: results.z_in_ohms.iter().map(|z| z.re).collect(),
            x_in_ohms: results.z_in_ohms.iter().map(|z| z.im).collect(),
            far,
        })
    }

    /// The checks of the directivity wait for the far field.
    fn settled(_cx: Cx<'_, Self>, m: &SlotAntennaMeasured) -> bool {
        m.far.is_some()
    }

    fn plots(_cx: Cx<'_, Self>, measured: Option<&SlotAntennaMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        let mut plots = vec![
            antenna_run::s11_plot(&m.freqs_ghz, &m.s11_db, Vec::new()),
            PlotData {
                title: "Slot Input Impedance Z_in(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Impedance (Ω)".to_owned(),
                series: vec![
                    PlotSeries::solid("Re(Z_in)", zip(&m.freqs_ghz, &m.r_in_ohms)),
                    PlotSeries::dashed("Im(Z_in)", zip(&m.freqs_ghz, &m.x_in_ohms)),
                ],
            },
        ];
        if let Some(far) = &m.far {
            plots.push(PlotData {
                title: format!("Far-Field Directivity @ {:.2} GHz (GPU NTFF)", far.freq_ghz),
                x_label: "θ (deg, 0°=+Z, 90°=plate, 180°=-Z)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid("H-plane (XZ, φ=0°)", zip(&far.theta_deg, &far.h_plane_dbi)),
                    PlotSeries::dashed("E-plane (YZ, φ=90°)", zip(&far.theta_deg, &far.e_plane_dbi)),
                ],
            });
        }
        plots
    }

    fn polar_plots(cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        cx.run.far_field().map(|far| far.polar_plot(cx.spec.plane_names())).into_iter().collect()
    }

    fn radiation_pattern_3d(cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        Some(cx.run.far_field()?.pattern_3d("Slot Antenna", cx.run.far_field_box().center_cells()))
    }

    fn summary(cx: Cx<'_, Self>, m: &SlotAntennaMeasured) -> String {
        let far = m.far.as_ref().map_or(String::new(), |far| {
            format!(
                ", D_max={:.2} dBi, {:.2} dB between the sides, H-plane null {:.1} dB",
                far.d_max_dbi, far.difference_db, far.h_plane_null_db
            )
        });
        format!(
            "f_r={:.3} GHz, |S11|={:.1} dB, Z_in={:.0} {:+.0}j Ω{far} ({} steps)",
            m.f_res_ghz, m.s11_min_db, m.r_res_ohms, m.x_res_ohms, cx.step
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut SlotConfig, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:slot_antenna").num_columns(2).show(ui, |ui| {
            let mut mm = |label: &str, metres: &mut f64, range| {
                ui.label(label);
                let mut value = *metres * 1e3;
                if ui.add(egui::DragValue::new(&mut value).speed(0.05).range(range)).changed() {
                    *metres = value * 1e-3;
                }
                ui.end_row();
            };
            mm("Slot Length (mm)", &mut spec.slot_length_m, 5.0..=32.0);
            mm("Slot Width (mm)", &mut spec.slot_width_m, 0.1..=3.0);
            mm("Plate Past the Ends (mm)", &mut spec.ground_past_ends_m, 2.0..=16.0);
            mm("Plate Beside the Slot (mm)", &mut spec.ground_beside_m, 2.0..=16.0);
            mm("Resolution (mm)", &mut spec.resolution_m, 0.1..=1.0);
            crate::editors::run_time_ns(ui, &mut spec.run_duration_s);
        });
    }
}
