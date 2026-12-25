//! Striplines, single and as a pair: `transmission_line_3d` against the formulas of Cohn.

use std::cell::RefCell;

use ec_fdtd_3d::{probes::ProbeHandle, pulsed_run::PulsedRun as _, runner::SourceHandle, simulation::Simulation};
use gpu_common::GpuStream;
use transmission_line_3d::{
    LineResultKind, TransmissionLineConfig, TransmissionLineProbeSet, TransmissionLineResults, TransmissionLineSimulation,
};

use crate::{
    ComparedWith, CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{LineMode, LineModes},
};

/// Probe samples needed before the ports' spectra can be read.
const MIN_FFT_SAMPLES: usize = 200;

pub struct StriplineRun {
    line: TransmissionLineProbeSet,
    /// Of the latest step that was measured. Its spectra take long for a page that asks in each frame.
    latest: RefCell<Option<(usize, StriplineMeasured)>>,
}

impl LiveRun for StriplineRun {
    fn sources(&self) -> &[SourceHandle] {
        self.line.sources()
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.line.probes()
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        self.line.source_sample(step, source_idx)
    }

    fn recommended_steps(&self) -> usize {
        self.line.total_steps()
    }

    fn suggested_z_slice(&self) -> usize {
        self.line.trace_z
    }

    fn on_reset(&self) {
        self.latest.replace(None);
    }
}

/// A trace or a pair in the middle between two planes.
pub struct Stripline;

pub static FR4_50OHM: Variant<Stripline> = Variant {
    slug: "stripline/fr4_50ohm",
    label: "Stripline Z0: 50 Ω FR-4",
    brief: "50 Ω trace between two planes vs Cohn",
    spec: TransmissionLineConfig::stripline_50ohm_fr4,
};
pub static FR4_100OHM_PAIR: Variant<Stripline> = Variant {
    slug: "stripline/fr4_100ohm_pair",
    label: "Stripline Pair: 100 Ω FR-4",
    brief: "100 Ω pair between two planes vs Cohn, one trace driven",
    spec: TransmissionLineConfig::diff_stripline_100ohm_fr4,
};

/// The line as measured. Of a pair, `main` is the differential mode, and `common` the other.
#[derive(Clone, Debug)]
pub struct StriplineMeasured {
    pub main: LineMode,
    pub common: Option<LineMode>,
    /// `[GHz, Ω]` of `main` and of `common`.
    pub main_curve: Vec<[f64; 2]>,
    pub common_curve: Vec<[f64; 2]>,
    pub samples: usize,
    pub is_complete: bool,
}

/// The single line or the differential mode, and the common mode of a pair.
fn main_and_common(modes: &LineModes) -> Option<(LineMode, Option<LineMode>)> {
    Some((modes.single.or_else(|| modes.differential())?, modes.common()))
}

/// The same from Cohn.
fn cohn(spec: &TransmissionLineConfig) -> Option<(LineMode, Option<LineMode>)> {
    main_and_common(&spec.analytics()?.ok()?.modes())
}

fn curves(results: &TransmissionLineResults) -> [Vec<[f64; 2]>; 2] {
    match &results.kind {
        LineResultKind::SingleEnded(line) => [line.z0_curve.clone(), Vec::new()],
        LineResultKind::Coupled(pair) => [pair.z_diff_curve.clone(), pair.z_comm_curve.clone()],
    }
}

impl ScenarioFamily for Stripline {
    type Spec = TransmissionLineConfig;
    type Run = StriplineRun;
    type Measured = StriplineMeasured;

    const NAMESPACE: &'static str = "stripline";
    const CATEGORY: &'static str = "10. Striplines";
    const DESCRIPTION: &'static str = "Trace or pair in the middle between two planes, comparing its impedance and \
                                       effective permittivity with the formulas of Cohn.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<Stripline>; 2] = [&FR4_50OHM, &FR4_100OHM_PAIR];
        &VARIANTS
    }

    fn title(spec: &TransmissionLineConfig) -> String {
        format!("Stripline: {}", spec.label)
    }

    fn compile_scene(spec: &TransmissionLineConfig) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh())
    }

    fn build(spec: &TransmissionLineConfig, stream: GpuStream) -> Result<(Simulation, StriplineRun), String> {
        let (runner, ..) = TransmissionLineSimulation::from_config(stream, spec.clone())?;
        let (sim, line) = runner.into_parts();
        Ok((sim, StriplineRun { line, latest: RefCell::default() }))
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let mesh = &cx.run.line.mesh;
        let mut rows = vec![
            InfoRow::new(
                "Cells",
                format!("{} ({:.0}-{:.0} µm)", mesh.cells, mesh.min_cell_m * 1e6, mesh.max_cell_m * 1e6),
            ),
            InfoRow::new("Conductor", if cx.spec.uses_pec_sheets() { "Without thickness" } else { "Copper" }),
        ];
        if let Some((below, above)) = cx.spec.stripline_heights_m() {
            rows.push(InfoRow::new("To the planes", format!("{:.2} mm and {:.2} mm", below * 1e3, above * 1e3)));
        }
        if let Some((main, _)) = cohn(cx.spec) {
            rows.push(InfoRow::new("Cohn", format!("{:.2} Ω, eps_eff = {:.3}", main.z0_ohms, main.eps_eff)));
        }
        rows
    }

    /// Just above the differences. The copper has no thickness, so the formulas are exact, and the rest is from the
    /// cells: with a third of their size, 2.0 % becomes 0.9 % for the trace, and 3.8 % becomes 1.4 % for the pair.
    fn expectations(spec: &TransmissionLineConfig) -> Vec<Expect<StriplineMeasured>> {
        let Some((main, common)) = cohn(spec) else { return Vec::new() };
        let near = |name, value: fn(&StriplineMeasured) -> f64, target: f64, limit: f64| {
            Expect::near(name, value, target, limit * target)
        };
        match common {
            None => vec![
                near("Z0 vs Cohn", |m| m.main.z0_ohms, main.z0_ohms, 0.025).digits(2).unit("Ω"),
                near("eps_eff vs the board", |m| m.main.eps_eff, main.eps_eff, 0.005),
            ],
            Some(common) => vec![
                near("Z_diff vs Cohn", |m| m.main.z0_ohms, main.z0_ohms, 0.045).digits(2).unit("Ω"),
                near("Z_comm vs Cohn", |m| m.common.map_or(f64::NAN, |c| c.z0_ohms), common.z0_ohms, 0.025)
                    .digits(2)
                    .unit("Ω"),
            ],
        }
    }

    fn measure(cx: Cx<'_, Self>) -> Result<StriplineMeasured, Pending> {
        let samples = cx.run.probes().iter().map(|probe| probe.history().len()).min().unwrap_or(0);
        if samples < MIN_FFT_SAMPLES {
            return Err(Pending(format!("Propagating pulse ({samples} / {MIN_FFT_SAMPLES} steps before FFT)...")));
        }
        if let Some((at, measured)) = &*cx.run.latest.borrow()
            && *at == samples
        {
            return Ok(measured.clone());
        }
        let results = cx.run.line.results(cx.step);
        let (main, common) = main_and_common(&results.modes())
            .ok_or_else(|| Pending("The pulse isn't at both ports yet".to_owned()))?;
        let [main_curve, common_curve] = curves(&results);
        let measured =
            StriplineMeasured { main, common, main_curve, common_curve, samples, is_complete: results.complete };
        cx.run.latest.replace(Some((samples, measured.clone())));
        Ok(measured)
    }

    /// The spectra need the whole pulse at both ports.
    fn settled(_cx: Cx<'_, Self>, m: &StriplineMeasured) -> bool {
        m.is_complete
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&StriplineMeasured>) -> Vec<PlotData> {
        let Some((m, (main, common))) = measured.zip(cohn(cx.spec)) else { return Vec::new() };
        let plot = |title: &str, curve: &[[f64; 2]], cohn_ohms: f64| PlotData {
            title: title.to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "Z (Ω)".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD", curve.to_vec()),
                PlotSeries::dashed("Cohn", curve.iter().map(|&[f, _]| [f, cohn_ohms]).collect()),
            ],
        };
        let Some(common) = common else { return vec![plot("Z0(f)", &m.main_curve, main.z0_ohms)] };
        vec![
            plot("Z_diff(f)", &m.main_curve, main.z0_ohms),
            plot("Z_comm(f)", &m.common_curve, common.z0_ohms),
        ]
    }

    fn summary(cx: Cx<'_, Self>, m: &StriplineMeasured) -> String {
        let cohn_ohms = cohn(cx.spec).map_or(f64::NAN, |(main, _)| main.z0_ohms);
        format!(
            "{}: {:.2} Ω vs {cohn_ohms:.2} Ω ({:+.1} %) at {} steps",
            cx.spec.label,
            m.main.z0_ohms,
            100.0 * (m.main.z0_ohms / cohn_ohms - 1.0),
            m.samples
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut TransmissionLineConfig, ui: &mut egui::Ui) {
        use crate::editors::mm_row;
        use transmission_line_3d::SignalTopology;

        egui::Grid::new("cfg:stripline").num_columns(2).show(ui, |ui| {
            match &mut spec.topology {
                SignalTopology::SingleEnded { width_m } => mm_row(ui, "Trace width (mm)", width_m, 0.05..=5.0),
                SignalTopology::DifferentialPair { width_m, gap_m, .. } => {
                    mm_row(ui, "Trace width (mm)", width_m, 0.05..=5.0);
                    mm_row(ui, "Gap (mm)", gap_m, 0.05..=5.0);
                }
            }
            let before_m = spec.resolution_m;
            mm_row(ui, "Resolution (mm)", &mut spec.resolution_m, 0.02..=0.4);
            if spec.resolution_m != before_m {
                spec.sync_solver_from_resolution();
            }
        });
    }
}
