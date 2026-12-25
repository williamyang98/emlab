//! The Measurements tab of a via, whichever solver measured it.

use visualiser_ui::ui::{self, theme};

use super::tdr_view::{TdrLine, TdrView, TdrViewState, tdr_view_ui};
use crate::measurements::{ViaMeasurements, ViaPlot};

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

/// A strip with the plots of `run`, and the one that is open. `target_ohms` is drawn over the TDR.
pub fn measurements_ui(
    ui: &mut egui::Ui,
    id: &'static str,
    state: &mut MeasurementsState,
    run: Option<ViaMeasurements<'_>>,
    target_ohms: Option<f64>,
) {
    let offered: Vec<_> =
        ViaPlot::ALL.into_iter().filter(|plot| run.is_none_or(|run| plot.is_offered(&run))).collect();
    // The last run may have had a plot that this one has not
    let mut open = offered.iter().position(|&plot| plot == state.plot);
    let index = open.get_or_insert_with(|| offered.iter().position(|&plot| plot == ViaPlot::Tdr).unwrap_or(0));
    ui::page_tabs(ui, |ui| {
        ui::tab_strip(ui, (id, "tab_strip"), offered.iter().map(|plot| plot.title()), index, true);
    });
    state.plot = offered[*index];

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
