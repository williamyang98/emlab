//! The tabs the shell adds for any source: its setup, its diagnostics and its plots.

use egui::Ui;

use super::{
    chrome::{card, section_header},
    info::{info_grid, sim_setup_grid},
    metrics::{MetricRow, metrics_table, overall_badge},
    overlay_controls::overlay_inspector,
    plots::{PlotItem, plot_tabs},
};
use crate::{
    overlays::{OverlayVisibility, SceneOverlay},
    plot_panel::PolarPlotState,
    report::{PolarPlotData, Report},
};

/// Whether `report` has anything for [`metrics_tab`] to show.
pub fn has_metrics(report: &Report) -> bool {
    !report.summary.is_empty() || !report.info.is_empty() || !report.metrics.is_empty()
}

/// The simulation's grid, timing and boundaries, then every probe, source, PEC sheet and lumped
/// element, each clickable to highlight it in the scene.
pub fn setup_tab(
    ui: &mut Ui,
    title: &str,
    overlay: &SceneOverlay,
    current_step: usize,
    vis: &mut OverlayVisibility,
) {
    egui::ScrollArea::vertical()
        .id_salt("workbench:setup_scroll")
        .show(ui, |ui| {
            ui.heading(title);
            ui.add_space(4.0);
            card(ui, Some("Simulation setup"), |ui| {
                sim_setup_grid(ui, "workbench:setup_grid", overlay, current_step);
            });
            card(ui, Some("Overlays & elements"), |ui| {
                overlay_inspector(ui, "workbench:setup", overlay, vis);
            });
        });
}

/// The report's summary, info rows and metric checks under an overall pass/fail badge.
pub fn metrics_tab(ui: &mut Ui, report: &Report) {
    egui::ScrollArea::vertical()
        .id_salt("workbench:metrics_scroll")
        .show(ui, |ui| {
            let metrics = &report.metrics;
            card(ui, None, |ui| {
                ui.horizontal(|ui| {
                    section_header(ui, "Diagnostics");
                    if !metrics.is_empty() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            overall_badge(ui, metrics.iter().map(|m| m.status));
                        });
                    }
                });
                if !report.summary.is_empty() {
                    ui.label(&report.summary);
                }
                if !report.info.is_empty() {
                    ui.add_space(4.0);
                    info_grid(
                        ui,
                        "workbench:metrics_info",
                        report.info.iter().map(|r| (&r.label, &r.value)),
                    );
                }
            });
            if !metrics.is_empty() {
                card(ui, Some("Checks"), |ui| {
                    metrics_table(
                        ui,
                        "workbench:metrics_table",
                        "Metric",
                        metrics.iter().map(MetricRow::from),
                    );
                });
            }
        });
}

/// One tab per cartesian plot, then per polar plot. `selected` is clamped to the plots shown.
pub fn plots_tab(
    ui: &mut Ui,
    report: Option<&Report>,
    polar_plots: &[PolarPlotData],
    selected: &mut usize,
    polar_state: &mut PolarPlotState,
) {
    let items: Vec<PlotItem<'_>> = report
        .into_iter()
        .flat_map(|r| r.plots.iter().map(PlotItem::Cartesian))
        .chain(polar_plots.iter().map(PlotItem::Polar))
        .collect();
    if *selected >= items.len() {
        *selected = 0;
    }
    plot_tabs(
        ui,
        "workbench:plots",
        &items,
        selected,
        polar_state,
        "No plot curves yet.",
    );
}
