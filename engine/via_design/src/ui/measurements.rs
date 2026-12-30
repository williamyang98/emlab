//! What was measured of a via: the plots of the Measurements tab, and the results of the calculator. For the run of one
//! solver, or for those of both beside each other.

use pcb_stackup::LengthUnit;
use visualiser_ui::report::InfoRow;
use visualiser_ui::ui::{self, ComparedColumn, ComparedRow, Palette, theme};

use super::geometry::geometry_rows;
use super::tdr_view::{TdrCompare, TdrLine, TdrView, TdrViewState, tdr_view_ui};
use crate::{
    ViaConfig, ViaMeasurements, ViaSearchParam,
    measurements::{ComparedRun, ViaPlot, ViaReading, ViaSolver},
};

/// Which plot is open, and how the TDR is shown.
pub struct MeasurementsState {
    plot: ViaPlot,
    pub tdr: TdrViewState,
}

impl Default for MeasurementsState {
    fn default() -> Self {
        Self { plot: ViaPlot::Tdr, tdr: TdrViewState::default() }
    }
}

impl MeasurementsState {
    /// The strip with the plots that are offered.
    fn strip_ui(&mut self, ui: &mut egui::Ui, id: &str, is_offered: impl Fn(ViaPlot) -> bool) {
        let offered: Vec<_> = ViaPlot::ALL.into_iter().filter(|&plot| is_offered(plot)).collect();
        // The last run may have had a plot that this one has not
        let mut open = offered.iter().position(|&plot| plot == self.plot);
        let index = open.get_or_insert_with(|| offered.iter().position(|&plot| plot == ViaPlot::Tdr).unwrap_or(0));
        ui::page_tabs(ui, |ui| {
            ui::tab_strip(ui, (id, "tab_strip"), offered.iter().map(|plot| plot.title()), index, true);
        });
        self.plot = offered[*index];
    }
}

/// The colour of a solver everywhere, which is weaker for results of another design.
pub fn solver_color(solver: ViaSolver, is_current: bool, dark_mode: bool) -> egui::Color32 {
    let color = theme::series(usize::from(solver == ViaSolver::Fdtd3d), dark_mode);
    if is_current { color } else { ui::with_alpha(color, 110) }
}

/// What the plots of `runs` are of, for a copy of their data. The sizes are those of the design, if a run is of it.
pub fn plot_context(runs: &[ComparedRun<'_>]) -> Vec<InfoRow> {
    let unit = LengthUnit::Mm;
    let solved_with = runs.iter().map(|run| {
        let ViaMeasurements { solver, config, .. } = run.run;
        let ports = format!("ports of {} Ω", config.port_ohms);
        let how = match solver {
            ViaSolver::Cuts25d => format!("2D cuts, joined to a circuit, {ports}"),
            ViaSolver::Fdtd3d => format!("FDTD with cells of {}, {ports}", unit.format(config.resolution_m)),
        };
        InfoRow::new(run.name(), how)
    });
    let sized = runs.iter().find(|run| run.is_current).or(runs.first());
    solved_with.chain(sized.into_iter().flat_map(|run| design_context(run.run.config))).collect()
}

/// The sizes of the via and the rows of the Geometry panel, for the context of a plot. Without the cells: only 3D has
/// those.
pub fn design_context(config: &ViaConfig) -> impl Iterator<Item = InfoRow> {
    let rows = geometry_rows(config, LengthUnit::Mm).into_iter();
    let rows = rows.filter(|(label, _)| label != "Mesh Density").map(|(label, value)| InfoRow::new(label, value));
    let mut sizes = vec![ViaSearchParam::DrillDiameter, ViaSearchParam::PadDiameter];
    if config.has_antipad() {
        sizes.push(ViaSearchParam::AntipadDiameter);
    }
    for (&i, own) in &config.layers {
        sizes.extend(own.pad_diameter_m.map(|_| ViaSearchParam::LayerPad(i)));
        sizes.extend(own.antipad_diameter_m.map(|_| ViaSearchParam::LayerAntipad(i)));
    }
    sizes.extend([ViaSearchParam::RingDistance, ViaSearchParam::ViaPitch]);
    let sizes = sizes.into_iter().filter_map(|size| {
        Some(InfoRow::new(size.label(config), LengthUnit::Mm.format(config.param_value(size)?)))
    });
    rows.chain(sizes.collect::<Vec<_>>())
}

/// The plots of all `runs`, each in one colour. The sections of the TDR are those of the last run that is current.
pub fn compared_measurements_ui(
    ui: &mut egui::Ui,
    id: &'static str,
    state: &mut MeasurementsState,
    runs: &[ComparedRun<'_>],
    target_ohms: f64,
) {
    let dark = ui.visuals().dark_mode;
    state.strip_ui(ui, id, |plot| runs.is_empty() || runs.iter().any(|run| plot.is_offered(&run.run)));

    if state.plot == ViaPlot::Tdr {
        let mut measured: Vec<_> = runs.iter().filter_map(|run| Some((run, run.run.tdr?))).collect();
        measured.sort_by_key(|(run, _)| run.is_current);
        let lines = measured.iter().map(|&(run, tdr)| TdrLine {
            name: run.name(),
            in_legend: true,
            tdr,
            color: solver_color(run.run.solver, run.is_current, dark),
            width: 2.0,
        });
        let compare = match &measured[..] {
            [.., (reference, tdr), (shaded, _)] => Some(TdrCompare {
                reference_name: reference.name(),
                reference: tdr,
                shaded_name: shaded.name(),
                is_progress: false,
            }),
            _ => None,
        };
        let view = measured.last().map(|&(_, shaded)| TdrView {
            id,
            lines: lines.collect(),
            shaded,
            compare,
            target_ohms: Some(target_ohms),
            context: Box::new(|| plot_context(runs)),
        });
        tdr_view_ui(ui, &mut state.tdr, view);
    } else if let Some((plot, run_of)) = state.plot.compare(runs) {
        let muted = Palette::of(dark).text_muted;
        let color_of = |i: usize| match run_of[i] {
            Some(run) => solver_color(runs[run].run.solver, runs[run].is_current, dark),
            None => muted,
        };
        ui::padded(ui, |ui| {
            ui::cartesian_plot_with(ui, id, &plot, color_of, |export| export.context = plot_context(runs));
        });
    } else {
        ui.centered_and_justified(|ui| ui.weak("Nothing is measured yet."));
    }
}

/// The readings of both solvers as a table. A solver without a run has dashes, and one whose run is of another design
/// has its numbers in grey. In a narrow column, the labels are above their numbers.
pub fn compared_readings_ui(ui: &mut egui::Ui, config: &ViaConfig, runs: [Option<ComparedRun<'_>>; 2]) {
    const COLUMN: f32 = 88.0;
    let dark = ui.visuals().dark_mode;
    let solvers = [ViaSolver::Cuts25d, ViaSolver::Fdtd3d];
    let columns = [0, 1].map(|i| ComparedColumn {
        title: solvers[i].name(),
        help: solvers[i].help(),
        color: solver_color(solvers[i], true, dark),
        is_current: runs[i].is_some_and(|run| run.is_current),
    });
    let readings =
        [ViaReading::TdrRange, ViaReading::Traces, ViaReading::WorstS11, ViaReading::WorstS21, ViaReading::Core];
    let rows = readings.map(|reading| {
        let value = |run: Option<ComparedRun<'_>>| {
            Some(reading.value(&run?.run).unwrap_or_else(|| "n/a".to_owned()))
        };
        ComparedRow {
            label: reading.label(config).to_string(),
            help: match reading {
                ViaReading::TdrRange => {
                    "Lowest and highest impedance between the ports, traces included. Leaves out the spikes at the \
                     ports themselves. The closer both are to the target, the less is reflected."
                }
                ViaReading::Traces => {
                    "Impedance of the traces into and out of the via. A via with the same impedance reflects least."
                }
                ViaReading::WorstS11 => {
                    "The most that is reflected, up to this frequency. Lower is better: -20 dB is 1% of the power, \
                     -10 dB is 10%."
                }
                ViaReading::WorstS21 => {
                    "The least that gets through, up to this frequency. Closer to 0 dB is better: at -3 dB, half of \
                     the power is lost or reflected."
                }
                ViaReading::Core => {
                    "Impedance of the via between two planes, without its pads and traces. Closer to the target is \
                     better. 3D has no single number for it, see its plot under Measurements."
                }
            },
            cells: runs.into_iter().map(value).collect(),
        }
    });
    ui::comparison_table(ui, COLUMN, &columns, &rows);
}
