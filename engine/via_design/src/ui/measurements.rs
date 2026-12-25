//! What was measured of a via: the plots of the Measurements tab, and the results of the calculator. For the run of one
//! solver, or for those of both beside each other.

use visualiser_ui::ui::{self, Palette, theme};

use super::tdr_view::{TdrCompare, TdrLine, TdrView, TdrViewState, tdr_view_ui};
use crate::{
    ViaConfig,
    measurements::{ComparedRun, ViaMeasurements, ViaPlot, ViaReading, ViaSolver},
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
        });
        tdr_view_ui(ui, &mut state.tdr, view);
    } else if let Some((plot, run_of)) = state.plot.compare(runs) {
        let muted = Palette::of(dark).text_muted;
        let color_of = |i: usize| match run_of[i] {
            Some(run) => solver_color(runs[run].run.solver, runs[run].is_current, dark),
            None => muted,
        };
        ui::padded(ui, |ui| ui::cartesian_plot_in_colors(ui, id, &plot, color_of));
    } else {
        ui.centered_and_justified(|ui| ui.weak("Nothing is measured yet."));
    }
}

/// The readings of both solvers as a table. A solver without a run has dashes, and one whose run is of another design
/// has its numbers in grey. In a narrow column, the labels are above their numbers.
pub fn compared_readings_ui(ui: &mut egui::Ui, config: &ViaConfig, runs: [Option<ComparedRun<'_>>; 2]) {
    const COLUMN: f32 = 88.0;
    let pal = Palette::of_ui(ui);
    let dark = ui.visuals().dark_mode;
    // Room for the longest label beside both numbers
    let is_narrow = ui.available_width() < 2.0 * COLUMN + 165.0;
    let row = |ui: &mut egui::Ui, label: egui::RichText, cells: [egui::RichText; 2]| {
        let height = ui.text_style_height(&egui::TextStyle::Body);
        let label = if is_narrow && !label.is_empty() {
            ui.label(label.color(pal.text_muted));
            egui::RichText::new("")
        } else {
            label
        };
        egui::Sides::new().shrink_left().truncate().show(
            ui,
            |ui| ui.label(label),
            |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                // From the right
                for cell in cells.into_iter().rev() {
                    let layout = egui::Layout::right_to_left(egui::Align::Center);
                    ui.allocate_ui_with_layout(egui::vec2(COLUMN, height), layout, |ui| {
                        ui.set_width(COLUMN);
                        ui.label(cell);
                    });
                }
            },
        );
        ui.add_space(2.0);
    };
    let head = |solver: ViaSolver| {
        egui::RichText::new(solver.name()).strong().color(solver_color(solver, true, dark))
    };
    row(ui, egui::RichText::new(""), [head(ViaSolver::Cuts25d), head(ViaSolver::Fdtd3d)]);
    let readings =
        [ViaReading::TdrRange, ViaReading::Traces, ViaReading::WorstS11, ViaReading::WorstS21, ViaReading::Core];
    for reading in readings {
        let cells = runs.map(|run| {
            let Some(run) = run else { return egui::RichText::new("—").color(pal.text_muted) };
            let text = egui::RichText::new(reading.value(&run.run).unwrap_or_else(|| "n/a".to_owned()));
            if run.is_current { text } else { text.color(pal.text_muted).italics() }
        });
        row(ui, egui::RichText::new(reading.label(config)), cells);
    }
}

/// A strip with the plots of `run`, and the one that is open. `target_ohms` is drawn over the TDR.
pub fn measurements_ui(
    ui: &mut egui::Ui,
    id: &'static str,
    state: &mut MeasurementsState,
    run: Option<ViaMeasurements<'_>>,
    target_ohms: Option<f64>,
) {
    state.strip_ui(ui, id, |plot| run.is_none_or(|run| plot.is_offered(&run)));
    if state.plot == ViaPlot::Tdr {
        let view = run.and_then(|run| {
            let tdr = run.tdr?;
            let line = TdrLine {
                name: run.solver.tdr_label().to_owned(),
                tdr,
                color: theme::series(0, ui.visuals().dark_mode),
                width: 2.0,
            };
            Some(TdrView { id, lines: vec![line], shaded: tdr, compare: None, target_ohms })
        });
        tdr_view_ui(ui, &mut state.tdr, view);
    } else if let Some(data) = run.and_then(|run| state.plot.data(&run)) {
        ui::padded(ui, |ui| ui::cartesian_plot(ui, id, &data));
    } else {
        ui.centered_and_justified(|ui| {
            ui.weak("Click Calculate in the Calculator tab to populate measurements.");
        });
    }
}
