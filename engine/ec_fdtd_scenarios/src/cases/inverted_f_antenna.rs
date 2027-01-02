//! The 2.4 GHz inverted-F antennas that Texas Instruments published, compared with their measurements. The antennas are those
//! of [`antenna_3d`]. Where the numbers are from, and what we had to assume, is in `data/measured/ti_inverted_f` and
//! `data/measured/ti_meandered_inverted_f`.

use antenna_3d::{AntennaDesign as _, AntennaRun, AntennaSimulation, InvertedFConfig, InvertedFShape};
use ec_fdtd_3d::{PulsedRun as _, Simulation};
use gpu_common::GpuStream;
use serde::Deserialize;

use crate::{
    ComparedWith, CompiledScene, StopRule, Tier,
    antenna_run,
    family::{Cx, Expect, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries, PolarPlotData, RadiationPattern3D},
};

/// The Bluetooth band (Hz).
const BLUETOOTH_HZ: (f64, f64) = (2.4e9, 2.4835e9);

/// What was measured.
#[derive(Deserialize)]
struct Measurement {
    dip_ghz: f64,
    dip_db: f64,
    band_below_minus_10_db_ghz: (f64, f64),
    /// Frequency (GHz) and S11 (dB).
    s11_db: Vec<[f64; 2]>,
    largest_gain_dbi: Option<f64>,
}

impl Measurement {
    fn of(spec: &InvertedFConfig) -> Self {
        let text = match is_meandered(spec) {
            true => include_str!("../../../../data/measured/ti_meandered_inverted_f/case.json"),
            false => include_str!("../../../../data/measured/ti_inverted_f/case.json"),
        };
        serde_json::from_str(text).expect("the measurements of TI are valid")
    }

    fn worst_in_bluetooth_db(&self) -> f64 {
        let (lowest, highest) = (BLUETOOTH_HZ.0 * 1e-9, BLUETOOTH_HZ.1 * 1e-9);
        let inside = self.s11_db.iter().filter(|[ghz, _]| (lowest..=highest).contains(ghz));
        inside.map(|[_, db]| *db).fold(f64::NEG_INFINITY, f64::max)
    }
}

fn is_meandered(spec: &InvertedFConfig) -> bool {
    matches!(spec.shape, InvertedFShape::Meandered(_))
}

pub struct InvertedFAntenna;

pub static TI_2_4GHZ: Variant<InvertedFAntenna> = Variant {
    slug: "antenna/inverted_f_2_4ghz",
    label: "Inverted-F Antenna: 2.4 GHz, measured by TI",
    brief: "2.4 GHz inverted-F on FR4: S11 against the measurement of Texas Instruments",
    spec: InvertedFConfig::ti_cc2430db,
};

pub static TI_MEANDERED_2_4GHZ: Variant<InvertedFAntenna> = Variant {
    slug: "antenna/meandered_inverted_f_2_4ghz",
    label: "Meandered Inverted-F Antenna: 2.4 GHz, measured by TI",
    brief: "2.4 GHz inverted-F with a folded arm on a USB stick: S11 against the measurement of Texas Instruments",
    spec: InvertedFConfig::ti_cc2511_dongle,
};

/// The match at the feed and, once the far field is in, its largest gain (NaN until then).
#[derive(Clone, Debug)]
pub struct InvertedFMeasured {
    pub dip_ghz: f64,
    pub dip_db: f64,
    /// The ends of the band below -10 dB. NaN without one.
    pub band_ghz: (f64, f64),
    pub worst_in_bluetooth_db: f64,
    pub freqs_ghz: Vec<f64>,
    pub s11_db: Vec<f64>,
    /// The voltage at the port, a sample for each step.
    pub v_port: Vec<f64>,
    pub gain_dbi: f64,
}

impl ScenarioFamily for InvertedFAntenna {
    type Spec = InvertedFConfig;
    type Run = AntennaRun;
    type Measured = InvertedFMeasured;

    const NAMESPACE: &'static str = "antenna";
    const CATEGORY: &'static str = "7. Antennas (NTFF)";
    const DESCRIPTION: &'static str = "A 2.4 GHz inverted-F antenna of Texas Instruments (SWRU120, or the meandered one of AN043) at the end of an FR4 board, driven at its feed by a 50 Ω port. Its S11 is compared with the published measurement.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Measurement;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<InvertedFAntenna>; 2] = [&TI_2_4GHZ, &TI_MEANDERED_2_4GHZ];
        &VARIANTS
    }

    fn tier(_spec: &InvertedFConfig) -> Tier {
        Tier::Standard
    }

    fn title(spec: &InvertedFConfig) -> String {
        let name = if is_meandered(spec) { "Meandered Inverted-F Antenna" } else { "Inverted-F Antenna" };
        format!(
            "{name} ({:.2} GHz, εr={:.1}, h={:.2} mm)",
            spec.target_hz * 1e-9,
            spec.epsilon_r,
            spec.board_thickness_m * 1e3
        )
    }

    fn stop_rule(_spec: &InvertedFConfig) -> StopRule {
        StopRule::EnergyDecay { decay_db: -40.0, max_time_s: 6.0e-9 }
    }

    fn compile_scene(spec: &InvertedFConfig) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh())
    }

    fn build(spec: &InvertedFConfig, stream: GpuStream) -> Result<(Simulation, AntennaRun), String> {
        let (antenna, ..) = AntennaSimulation::from_config(stream, spec)?;
        Ok(antenna.into_parts())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, [nx, ny, nz]) = (cx.spec, cx.run.mesh.grid_size);
        let reference = match is_meandered(spec) {
            true => "Texas Instruments, AN043 (SWRA117D), Figure 4, without the test pins",
            false => "Texas Instruments, SWRU120D, Figure 2-8 and Table 3-1",
        };
        vec![
            InfoRow::new("Reference", reference.to_owned()),
            InfoRow::new(
                "Antenna",
                format!("{:.1} × {:.1} mm", spec.shape.length_m() * 1e3, spec.shape.height_m() * 1e3),
            ),
            InfoRow::new(
                "Board",
                format!(
                    "{:.1} × {:.1} × {:.1} mm, εr={:.1}, tan δ={:.3}",
                    spec.board_width_m * 1e3,
                    spec.board_length_m() * 1e3,
                    spec.board_thickness_m * 1e3,
                    spec.epsilon_r,
                    spec.loss_tangent
                ),
            ),
            InfoRow::new("Grid", format!("{nx}×{ny}×{nz} (up to {:.2} mm on the board)", spec.resolution_m * 1e3)),
        ]
    }

    /// What we had to assume about the board is worth 1 to 3 % in frequency, and 4 % for the one that the thickness isn't
    /// known of. The match only has to be good enough to use, as a small shift of the dip changes S11 a lot.
    fn expectations(spec: &InvertedFConfig) -> Vec<Expect<InvertedFMeasured>> {
        type M = InvertedFMeasured;
        let measured = Measurement::of(spec);
        let (dip, end) = if is_meandered(spec) { (0.04, 0.05) } else { (0.03, 0.04) };
        let (lowest, highest) = measured.band_below_minus_10_db_ghz;
        let mut expected = vec![
            Expect::near("Resonance", |m: &M| m.dip_ghz, measured.dip_ghz, dip * measured.dip_ghz).unit("GHz").live(),
            Expect::near("Band below -10 dB, from", |m: &M| m.band_ghz.0, lowest, end * lowest).unit("GHz").live(),
            Expect::near("Band below -10 dB, to", |m: &M| m.band_ghz.1, highest, end * highest).unit("GHz").live(),
            Expect::below("Worst |S11| in the Bluetooth band", |m: &M| m.worst_in_bluetooth_db, -10.0)
                .reference(measured.worst_in_bluetooth_db())
                .digits(1)
                .unit("dB")
                .live(),
        ];
        if let Some(gain_dbi) = measured.largest_gain_dbi {
            expected.push(Expect::near("Largest gain", |m: &M| m.gain_dbi, gain_dbi, 1.5).digits(2).unit("dBi"));
        }
        expected
    }

    fn measure(cx: Cx<'_, Self>) -> Result<InvertedFMeasured, Pending> {
        let results = cx.run.results(cx.step);
        let Some(resonance) = results.resonance() else {
            return Err(Pending(format!("Stepping {}/{}...", cx.step, cx.run.total_steps())));
        };
        let (lowest, highest) = resonance.band_hz.unwrap_or((f64::NAN, f64::NAN));
        Ok(InvertedFMeasured {
            dip_ghz: resonance.freq_hz * 1e-9,
            dip_db: resonance.s11_db,
            band_ghz: (lowest * 1e-9, highest * 1e-9),
            worst_in_bluetooth_db: results.worst_s11_db(BLUETOOTH_HZ.0, BLUETOOTH_HZ.1).unwrap_or(f64::NAN),
            s11_db: results.s11_db(),
            freqs_ghz: results.freqs_hz.iter().map(|f| f * 1e-9).collect(),
            gain_dbi: results.far_field.map_or(f64::NAN, |far_field| far_field.gain_dbi()),
            v_port: results.port_voltage_v,
        })
    }

    /// The gain waits for the far field.
    fn settled(_cx: Cx<'_, Self>, m: &InvertedFMeasured) -> bool {
        m.gain_dbi.is_finite()
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&InvertedFMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        let reference = PlotSeries::dashed("|S11| measured by TI", Measurement::of(cx.spec).s11_db);
        vec![
            antenna_run::s11_plot(&m.freqs_ghz, &m.s11_db, vec![reference]),
            antenna_run::ring_down_plot(&m.v_port, cx.dt),
        ]
    }

    fn polar_plots(cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        cx.run.far_field().map(|far| far.polar_plot(cx.spec.plane_names())).into_iter().collect()
    }

    fn radiation_pattern_3d(cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        Some(cx.run.far_field()?.pattern_3d("Inverted-F Antenna", cx.run.far_field_box().center_cells()))
    }

    fn summary(cx: Cx<'_, Self>, m: &InvertedFMeasured) -> String {
        let measured = Measurement::of(cx.spec);
        let far = if m.gain_dbi.is_finite() { format!(", gain {:.2} dBi", m.gain_dbi) } else { String::new() };
        format!(
            "{:.3} GHz at {:.1} dB, measured {:.3} GHz at {:.1} dB; band {:.2} to {:.2} GHz{far} ({} steps)",
            m.dip_ghz, m.dip_db, measured.dip_ghz, measured.dip_db, m.band_ghz.0, m.band_ghz.1, cx.step
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut InvertedFConfig, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:inverted_f_antenna").num_columns(2).show(ui, |ui| {
            ui.label("Board εr");
            ui.add(egui::DragValue::new(&mut spec.epsilon_r).speed(0.05).range(1.0..=12.0));
            ui.end_row();
            let mut mm = |label: &str, metres: &mut f64, range| {
                ui.label(label);
                let mut value = *metres * 1e3;
                if ui.add(egui::DragValue::new(&mut value).speed(0.05).range(range)).changed() {
                    *metres = value * 1e-3;
                }
                ui.end_row();
            };
            mm("Board Thickness (mm)", &mut spec.board_thickness_m, 0.2..=3.0);
            mm("Board Width (mm)", &mut spec.board_width_m, 15.2..=100.0);
            mm("Ground Length (mm)", &mut spec.ground_length_m, 20.0..=150.0);
            mm("Resolution (mm)", &mut spec.resolution_m, 0.3..=1.5);
            crate::editors::run_time_ns(ui, &mut spec.run_duration_s);
        });
    }
}
