//! The Measurements tab: every plot of the results.

use antenna_3d::{AntennaConfig, AntennaDesign as _, AntennaResults};
use design_runs::Fit;
use phased_array_3d::ArrayTaper;
use visualiser_ui::{
    plot_panel::{PolarPlotState, render_polar_plot},
    report::InfoRow,
    smith_chart::render_smith_chart,
    ui,
};

use crate::{AntennaPage, design::AntennaKind, plots};

const SINGLE_TABS: [&str; 5] = ["S11", "Impedance", "Smith chart", "Pattern", "Port voltage"];
const ARRAY_TABS: [&str; 2] = ["Elevation", "Azimuth"];

/// Which plot shows, and how.
#[derive(Default)]
pub struct MeasurementsState {
    single: usize,
    array: usize,
    polar: PolarPlotState,
}

impl AntennaPage {
    /// What a plot is of, for a copy of its data.
    pub(crate) fn plot_context(&self) -> Vec<InfoRow> {
        let mut rows = vec![InfoRow::new("Antenna", self.design.kind.name())];
        if let Some(changes) = self.changes_since_3d() {
            rows.push(InfoRow::new("Of the design before", changes));
        }
        if self.design.kind == AntennaKind::Array {
            let array = self.array_driver().map_or(&self.design.array, |driver| driver.live_design());
            let patches = format!("{} × {}, {} λ apart", array.nx_elements, array.ny_elements, array.spacing_wavelengths);
            let taper = if array.taper == ArrayTaper::Uniform { "Uniform" } else { "Binomial" };
            rows.extend([
                InfoRow::new("Patches", patches),
                InfoRow::new("Frequency", format!("{} GHz", array.freq_hz * 1e-9)),
                InfoRow::new("Steered to", format!("θ = {}°, φ = {}°", array.steer_theta_deg, array.steer_phi_deg)),
                InfoRow::new("Taper", taper),
            ]);
        } else {
            rows.push(InfoRow::new("Target", format!("{:.3} GHz", self.design.target_hz() * 1e-9)));
            if let Some(run) = self.single_run_so_far() {
                rows.push(InfoRow::new("Run", if run.results.complete { "complete" } else { "so far" }));
            }
        }
        rows
    }

    pub(crate) fn measurements_ui(&mut self, ui: &mut egui::Ui) {
        let mut state = std::mem::take(&mut self.measurements);
        if self.fit() == Fit::Outdated
            && let Some(changes) = self.changes_since_3d()
        {
            ui::title_bar(ui, "3D is of the design before", |ui| ui.weak(changes));
        }
        let context = self.plot_context();
        if self.design.kind == AntennaKind::Array {
            ui::page_tabs(ui, |ui| {
                ui::tab_strip(ui, "antenna:array_plots", ARRAY_TABS, &mut state.array, true);
            });
            let (array, results) = self.shown_array();
            let plots = plots::array_patterns(array, results);
            let plot = &plots[state.array.min(1)];
            ui::padded(ui, |ui| render_polar_plot(ui, plot, &context, &mut state.polar));
        } else {
            ui::page_tabs(ui, |ui| {
                ui::tab_strip(ui, "antenna:plots", SINGLE_TABS, &mut state.single, true);
            });
            ui::padded(ui, |ui| match self.single_run_so_far() {
                Some(run) if !run.results.freqs_hz.is_empty() => {
                    single_plot_ui(ui, &run.config, run.results, &context, &mut state);
                }
                _ => hint(ui, "Run 3D in the Calculator to see its results here."),
            });
        }
        self.measurements = state;
    }
}

fn hint(ui: &mut egui::Ui, text: &str) {
    ui.centered_and_justified(|ui| ui.weak(text));
}

fn single_plot_ui(
    ui: &mut egui::Ui,
    config: &AntennaConfig,
    results: &AntennaResults,
    context: &[InfoRow],
    state: &mut MeasurementsState,
) {
    let dark = ui.visuals().dark_mode;
    let plot = match state.single {
        0 => plots::s11(config, results),
        1 => plots::impedance(config, results),
        2 => return render_smith_chart(ui, &plots::smith(config, results), context, ui::series(0, dark)),
        3 => {
            return match &results.far_field {
                Some(far_field) => {
                    render_polar_plot(ui, &far_field.polar_plot(config.plane_names()), context, &mut state.polar);
                }
                None => hint(ui, "The pattern is worked out at the end of the run."),
            };
        }
        _ => plots::port_voltage(results),
    };
    let height = ui.available_height().max(110.0);
    plots::marked_plot_ui(ui, "antenna:plot", &plot, height, |i| ui::series(i, dark), context);
}
