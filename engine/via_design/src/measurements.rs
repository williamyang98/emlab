//! What a solver measured of a via, as text and plots. The same for 2.5D and 3D, so that they are formatted once and
//! can be compared.

use serde::{Deserialize, Serialize};
use sim_report::{PlotData, PlotSeries};

use crate::{
    config::ViaConfig,
    results::{PortVoltages, SParamResult, TdrResult, ViaImpedanceResult, s11_limit_ghz},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViaSolver {
    /// `via_25d`: 2D cuts, joined to a circuit.
    Cuts25d,
    /// `via_3d`: FDTD.
    Fdtd3d,
}

impl ViaSolver {
    /// Name beside the other solver.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cuts25d => "2.5D",
            Self::Fdtd3d => "3D",
        }
    }

    /// What it does, and when it runs, for the title of its results.
    pub fn help(self) -> &'static str {
        match self {
            Self::Cuts25d => "Cuts through the via, joined to a circuit. It is solved again by itself after each change",
            Self::Fdtd3d => "The whole via in one simulation, to check 2.5D with. It only runs when you start it",
        }
    }

    fn core_label(self) -> &'static str {
        match self {
            Self::Cuts25d => "2.5D Core Z",
            Self::Fdtd3d => "FDTD (two-plane)",
        }
    }
}

/// What `solver` measured of `config`. What is `None` it couldn't give, or not yet.
#[derive(Clone, Copy, Debug)]
pub struct ViaMeasurements<'a> {
    pub solver: ViaSolver,
    /// The via that was solved, which can differ from the one that is being edited.
    pub config: &'a ViaConfig,
    pub port_voltages: &'a PortVoltages,
    pub tdr: Option<&'a TdrResult>,
    pub via_impedance: Option<&'a ViaImpedanceResult>,
    pub sparams: Option<&'a SParamResult>,
}

/// One of the runs in a plot that compares solvers.
#[derive(Clone, Copy, Debug)]
pub struct ComparedRun<'a> {
    pub run: ViaMeasurements<'a>,
    /// Whether it is of the design that is being edited, and not of one before.
    pub is_current: bool,
}

impl ComparedRun<'_> {
    pub fn name(&self) -> String {
        let name = self.run.solver.name();
        if self.is_current { name.to_owned() } else { format!("{name}, old design") }
    }
}

/// A number that sums up a via.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaReading {
    /// Lowest and highest impedance between the ports.
    TdrRange,
    /// Impedance of the traces, as measured.
    Traces,
    WorstS11,
    WorstS21,
    /// Impedance of the core between two planes, without the pads and traces. Only 2.5D has one number for it: in 3D it
    /// changes a lot with the frequency, which the plot shows.
    Core,
}

impl ViaReading {
    pub fn label(self, config: &ViaConfig) -> String {
        let worst = |port: &str| {
            let mode = if config.is_differential() { "Sdd" } else { "S" };
            format!("Worst |{mode}{port}| (≤ {:.0} GHz)", s11_limit_ghz(config))
        };
        match self {
            Self::TdrRange => "TDR Min / Max".to_owned(),
            Self::Traces => "Entry / Exit TDR".to_owned(),
            Self::WorstS11 => worst("11"),
            Self::WorstS21 => worst("21"),
            Self::Core => "Core alone".to_owned(),
        }
    }

    pub fn value(self, of: &ViaMeasurements<'_>) -> Option<String> {
        let pair = |(a, b): (f64, f64)| format!("{a:.1} / {b:.1} Ω");
        let limit_ghz = s11_limit_ghz(of.config);
        match self {
            Self::TdrRange => of.tdr.and_then(|t| t.z_min_ohms.zip(t.z_max_ohms)).map(pair),
            Self::Traces => of.tdr.and_then(|t| t.entry_trace_ohms.zip(t.exit_trace_ohms)).map(pair),
            Self::WorstS11 => of.sparams?.worst_s11_db_below(limit_ghz).map(|db| format!("{db:.1} dB")),
            Self::WorstS21 => of.sparams?.worst_s21_db_below(limit_ghz).map(|db| format!("{db:.2} dB")),
            Self::Core if of.solver == ViaSolver::Fdtd3d => None,
            Self::Core => of.via_impedance?.median_z0_ohms.map(|z| format!("{z:.1} Ω")),
        }
    }
}

/// A plot of the Measurements tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaPlot {
    PortVoltages,
    Tdr,
    CoreImpedance,
    SParams,
}

impl ViaPlot {
    pub const ALL: [Self; 4] = [Self::PortVoltages, Self::Tdr, Self::CoreImpedance, Self::SParams];

    pub fn title(self) -> &'static str {
        match self {
            Self::PortVoltages => "Port voltages",
            Self::Tdr => "Reflectometer (TDR)",
            Self::CoreImpedance => "Via impedance Z0(f)",
            Self::SParams => "S-parameters",
        }
    }

    /// Whether there is something to plot, or will be. Not every via has a core between two planes.
    pub fn is_offered(self, of: &ViaMeasurements<'_>) -> bool {
        self != Self::CoreImpedance || of.via_impedance.is_some()
    }

    /// Without curves where there are none yet. `None` for the TDR, which has a view of its own.
    pub fn data(self, of: &ViaMeasurements<'_>) -> Option<PlotData> {
        let (x_label, y_label, series) = match self {
            Self::PortVoltages => (
                "Time (ps)",
                "V",
                vec![
                    PlotSeries::solid("V1(t)", of.port_voltages.v1_trace()),
                    PlotSeries::solid("V2(t)", of.port_voltages.v2_trace()),
                ],
            ),
            Self::Tdr => return None,
            Self::CoreImpedance => ("Frequency (GHz)", "Z0 (Ω)", core_series(of)),
            Self::SParams => ("Frequency (GHz)", "dB", sparam_series(of)),
        };
        Some(PlotData {
            title: self.title().to_owned(),
            x_label: x_label.to_owned(),
            y_label: y_label.to_owned(),
            series,
        })
    }

    /// The curves of all `runs` in one plot, and which of the runs each is of. Those of none are references, which are
    /// there once: they depend on the design, not on the solver. `None` for the TDR, as in [`Self::data`].
    pub fn compare(self, runs: &[ComparedRun<'_>]) -> Option<(PlotData, Vec<Option<usize>>)> {
        let own = if self == Self::CoreImpedance { 1 } else { 2 };
        let mut plot = PlotData { series: Vec::new(), ..self.data(&runs.first()?.run)? };
        let (mut run_of, mut references) = (Vec::new(), Vec::new());
        for (i, compared) in runs.iter().enumerate() {
            let mut series = self.data(&compared.run)?.series;
            let others = series.split_off(own.min(series.len()));
            for (k, curve) in series.into_iter().enumerate() {
                let what = if self == Self::CoreImpedance { "core" } else { &curve.name };
                // Both curves have the colour of their solver, and a legend doesn't show dashes
                let style = if k > 0 { " (dashed)" } else { "" };
                plot.series.push(PlotSeries {
                    name: format!("{}: {what}{style}", compared.name()),
                    dashed: k > 0,
                    ..curve
                });
                run_of.push(Some(i));
            }
            if compared.is_current && references.is_empty() {
                references = others;
            }
        }
        run_of.extend(references.iter().map(|_| None));
        plot.series.extend(references);
        Some((plot, run_of))
    }
}

fn core_series(of: &ViaMeasurements<'_>) -> Vec<PlotSeries> {
    let Some(core) = of.via_impedance else { return Vec::new() };
    let flat = |z: f64| core.curve_ghz_ohms.iter().map(|p| [p[0], z]).collect();
    let mut series = vec![PlotSeries::solid(of.solver.core_label(), core.curve_ghz_ohms.clone())];
    series.extend(core.theory_2d_ohms.map(|z| PlotSeries::dashed("Approx. (2D BEM)", flat(z))));
    series.extend(core.theory_closed_form_ohms.map(|z| PlotSeries::dashed("Approx. (Closed form)", flat(z))));
    series
}

/// With the frequencies above which the via can't be good: where its core resonates, and its stubs.
fn sparam_series(of: &ViaMeasurements<'_>) -> Vec<PlotSeries> {
    let Some(sparams) = of.sparams else { return Vec::new() };
    let at = |name: String, f_ghz: f64| PlotSeries::dashed(name, vec![[f_ghz, -40.0], [f_ghz, 0.0]]);
    let mut series =
        vec![PlotSeries::solid("|S11|", sparams.s11_db()), PlotSeries::solid("|S21|", sparams.s21_db())];
    let cutoff_hz = of.config.core_cutoff_hz();
    if cutoff_hz.is_finite() {
        series.push(at("Core parallel-plate cutoff".to_owned(), cutoff_hz * 1e-9));
    }
    for stub in of.config.stubs() {
        if stub.quarter_wave_hz <= of.config.f_max_hz {
            series.push(at(format!("{} stub λ/4", stub.side.label()), stub.quarter_wave_hz * 1e-9));
        }
    }
    series
}

#[cfg(test)]
mod tests {
    use rf_math::Complex64;

    use super::*;
    use crate::ViaPreset;

    fn sparams() -> SParamResult {
        SParamResult {
            // The last is above the limit of the readings for every preset
            freqs_ghz: vec![1.0, 2.0, 500.0],
            s11: [0.01, 0.1, 1.0].map(|s| Complex64::new(s, 0.0)).to_vec(),
            s21: [1.0, 0.5, 0.0].map(|s| Complex64::new(s, 0.0)).to_vec(),
            port_ohms: 50.0,
        }
    }

    #[test]
    fn readings_are_text_or_missing() {
        let tdr = TdrResult {
            z_min_ohms: Some(45.04),
            z_max_ohms: Some(57.23),
            entry_trace_ohms: Some(50.0),
            ..TdrResult::default()
        };
        let (config, sparams) = (ViaConfig::from_preset(ViaPreset::FourLayer), sparams());
        let all = ViaMeasurements {
            solver: ViaSolver::Cuts25d,
            config: &config,
            port_voltages: &PortVoltages::default(),
            tdr: Some(&tdr),
            via_impedance: None,
            sparams: Some(&sparams),
        };
        assert_eq!(ViaReading::TdrRange.value(&all).unwrap(), "45.0 / 57.2 Ω");
        assert_eq!(ViaReading::WorstS11.value(&all).unwrap(), "-20.0 dB");
        assert_eq!(ViaReading::WorstS21.value(&all).unwrap(), "-6.02 dB");
        // Only one of the two traces was measured
        assert_eq!(ViaReading::Traces.value(&all), None);
        let none = ViaMeasurements { tdr: None, sparams: None, ..all };
        assert_eq!(ViaReading::TdrRange.value(&none), None);
        assert_eq!(ViaReading::WorstS11.value(&none), None);

        assert_eq!(ViaReading::WorstS11.label(&config), "Worst |S11| (≤ 20 GHz)");
        let pair = ViaConfig::from_preset(ViaPreset::FourLayerDifferential);
        assert!(ViaReading::WorstS21.label(&pair).starts_with("Worst |Sdd21| "));
    }

    #[test]
    fn plots_show_what_there_is_of_the_via_that_was_solved() {
        let sparams = sparams();
        let stub = ViaConfig::from_preset(ViaPreset::SixLayerStub);
        let backdrilled = ViaConfig::from_preset(ViaPreset::SixLayerBackdrilled);
        let port_voltages = PortVoltages::default();
        let of = |config| ViaMeasurements {
            solver: ViaSolver::Fdtd3d,
            config,
            port_voltages: &port_voltages,
            tdr: None,
            via_impedance: None,
            sparams: Some(&sparams),
        };
        let stub_lines = |config| {
            let plot = ViaPlot::SParams.data(&of(config)).unwrap();
            plot.series.iter().filter(|s| s.name.contains("stub") && s.dashed).count()
        };
        assert_eq!((stub_lines(&stub), stub_lines(&backdrilled)), (1, 0));

        assert!(!ViaPlot::CoreImpedance.is_offered(&of(&stub)));
        assert!(ViaPlot::Tdr.is_offered(&of(&stub)));

        let core = ViaImpedanceResult {
            curve_ghz_ohms: vec![[1.0, 60.0], [2.0, 61.0]],
            median_z0_ohms: Some(60.5),
            theory_2d_ohms: Some(62.0),
            theory_closed_form_ohms: None,
            core_cutoff_hz: 1e11,
        };
        let plot = ViaPlot::CoreImpedance.data(&ViaMeasurements { via_impedance: Some(&core), ..of(&stub) }).unwrap();
        assert_eq!(plot.series.len(), 2);
        assert_eq!(plot.series[1].points, [[1.0, 62.0], [2.0, 62.0]]);
    }

    #[test]
    fn compared_plots_name_each_run_and_have_references_once() {
        let sparams = sparams();
        let port_voltages = PortVoltages::default();
        let stub = ViaConfig::from_preset(ViaPreset::SixLayerStub);
        let of = |solver, is_current| ComparedRun {
            run: ViaMeasurements {
                solver,
                config: &stub,
                port_voltages: &port_voltages,
                tdr: None,
                via_impedance: None,
                sparams: Some(&sparams),
            },
            is_current,
        };
        let names = |runs: &[ComparedRun<'_>]| {
            let (plot, run_of) = ViaPlot::SParams.compare(runs).unwrap();
            assert_eq!(plot.series.len(), run_of.len());
            let own = run_of.iter().filter(|r| r.is_some()).count();
            assert!(run_of[own..].iter().all(Option::is_none), "references last");
            assert_eq!(plot.series[..own].iter().filter(|s| s.dashed).count(), own / 2, "|S21|");
            (plot.series[..own].iter().map(|s| s.name.clone()).collect::<Vec<_>>().join(", "), run_of.len() - own)
        };
        let (cuts, fdtd) = (of(ViaSolver::Cuts25d, true), of(ViaSolver::Fdtd3d, true));
        let (one, references) = names(&[cuts]);
        assert_eq!(one, "2.5D: |S11|, 2.5D: |S21| (dashed)");
        assert!(references > 0);
        let both = "2.5D: |S11|, 2.5D: |S21| (dashed), 3D: |S11|, 3D: |S21| (dashed)";
        assert_eq!(names(&[cuts, fdtd]), (both.to_owned(), references));
        // The references of another design would mislead
        let old = of(ViaSolver::Fdtd3d, false);
        assert_eq!(names(&[old]), ("3D, old design: |S11|, 3D, old design: |S21| (dashed)".to_owned(), 0));
        assert!(ViaPlot::SParams.compare(&[]).is_none() && ViaPlot::Tdr.compare(&[cuts]).is_none());
    }
}
