//! Reusable workbench tab bodies: diagnostics/overview, tables and plots.

use egui::Ui;

use super::{
    chrome::page_tabs,
    info::{data_table, info_grid},
    metrics::{MetricRow, metrics_table, overall_badge},
    panels::{panel, panel_body, panel_stack, title_bar},
    plots::{PlotItem, plot_tabs, tab_strip},
};
use crate::{
    plot_panel::PolarPlotState,
    report::{PolarPlotData, Report, TableData},
};

/// Whether `report` has anything for [`metrics_tab`] to show.
pub fn has_metrics(report: &Report) -> bool {
    !report.summary.is_empty()
        || !report.descriptions.is_empty()
        || !report.info.is_empty()
        || !report.metrics.is_empty()
}

/// The report's summary, info rows and descriptions, and its metric checks under an overall pass/fail
/// badge, as panels: give the tab [`TabSpec::with_panels`](super::TabSpec::with_panels).
pub fn metrics_tab(ui: &mut Ui, report: &Report) {
    panel_stack(ui, "workbench:metrics_scroll", |ui| {
        let metrics = &report.metrics;
        if !report.summary.is_empty() || !report.info.is_empty() || !metrics.is_empty() {
            title_bar(ui, "Diagnostics", |ui| {
                if !metrics.is_empty() {
                    overall_badge(ui, metrics.iter().map(|m| m.status));
                }
            });
            if !report.summary.is_empty() || !report.info.is_empty() {
                panel_body(ui, |ui| {
                    if !report.summary.is_empty() {
                        ui.label(&report.summary);
                    }
                    if !report.info.is_empty() {
                        info_grid(
                            ui,
                            "workbench:metrics_info",
                            report.info.iter().map(|r| (&r.label, &r.value)),
                        );
                    }
                });
            }
        }
        for section in &report.descriptions {
            titled_panel(ui, &section.title, |ui| {
                ui.label(&section.body);
            });
        }
        if !metrics.is_empty() {
            panel(ui, "Checks", |ui| {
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

/// A [`panel`], without its title bar if `title` is empty.
fn titled_panel(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    if title.is_empty() {
        panel_body(ui, add_contents);
    } else {
        panel(ui, title, add_contents);
    }
}

/// One tab per user-supplied [`TableData`], in a tab
/// [with panels](super::TabSpec::with_panels). `selected` is clamped to the tables shown.
pub fn tables_tab(ui: &mut Ui, tables: &[TableData], selected: &mut usize) {
    if tables.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.weak("No tables yet.");
        });
        return;
    }
    if *selected >= tables.len() {
        *selected = 0;
    }
    if tables.len() > 1 {
        page_tabs(ui, |ui| {
            tab_strip(
                ui,
                "workbench:tables_tab_strip",
                tables.iter().map(|t| t.title.as_str()),
                selected,
                true,
            );
        });
    }
    let table = &tables[*selected];
    // Of several tables, the selected tab is the title
    let title = if tables.len() > 1 { "" } else { table.title.as_str() };
    panel_stack(ui, ("workbench:tables_scroll", *selected), |ui| {
        titled_panel(ui, title, |ui| {
            data_table(ui, ("workbench:table_grid", *selected), table);
        });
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
        report.map_or(&[], |report| &report.info),
        selected,
        polar_state,
        "No plot curves yet.",
    );
}
