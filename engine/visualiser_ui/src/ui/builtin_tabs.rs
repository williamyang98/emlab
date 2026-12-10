//! The tabs the shell adds for any source: its setup, its diagnostics and its plots.

use egui::Ui;

use super::{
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
            ui.separator();
            ui.strong("Simulation Setup");
            sim_setup_grid(ui, "workbench:setup_grid", overlay, current_step);
            ui.add_space(6.0);
            ui.separator();
            ui.strong("Overlays & Elements");
            overlay_inspector(ui, "workbench:setup", overlay, vis);
        });
}

/// The report's summary, info rows and metric checks under an overall pass/fail badge.
pub fn metrics_tab(ui: &mut Ui, report: &Report) {
    egui::ScrollArea::vertical()
        .id_salt("workbench:metrics_scroll")
        .show(ui, |ui| {
            let metrics = &report.metrics;
            ui.horizontal(|ui| {
                ui.strong("Diagnostics");
                if !metrics.is_empty() {
                    overall_badge(ui, metrics.iter().map(|m| m.status));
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
            if !metrics.is_empty() {
                ui.add_space(4.0);
                metrics_table(
                    ui,
                    "workbench:metrics_table",
                    "Metric",
                    metrics.iter().map(MetricRow::from),
                );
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
