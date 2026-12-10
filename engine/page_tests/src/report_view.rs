//! Adapters from `ec_fdtd_scenarios` report and run-state types to the shared
//! [`visualiser_ui::ui`] widgets.

use ec_fdtd_scenarios::report::{
    MetricCheck, MetricStatus, PlotData, PolarPlotData, ScenarioReport,
};
use visualiser_ui::{
    plot_panel::{UiMetricStatus, UiPlotData, UiPlotSeries, UiPolarPlotData, UiPolarSeries},
    ui::{self, MetricRow, Tone},
};

use crate::scenario_ui::ScenarioRunState;

pub(crate) fn ui_status(status: MetricStatus) -> UiMetricStatus {
    match status {
        MetricStatus::Pending => UiMetricStatus::Pending,
        MetricStatus::Pass => UiMetricStatus::Pass,
        MetricStatus::Fail => UiMetricStatus::Fail,
    }
}

fn metric_row(m: &MetricCheck) -> MetricRow<'_> {
    MetricRow {
        name: &m.name,
        measured: &m.measured,
        expected: &m.expected,
        error: &m.error,
        status: ui_status(m.status),
    }
}

/// Verdict over every metric of `report`.
pub(crate) fn overall_badge(ui: &mut egui::Ui, report: &ScenarioReport) -> egui::Response {
    ui::overall_badge(ui, report.metrics.iter().map(|m| ui_status(m.status)))
}

pub(crate) fn metrics_table(
    ui: &mut egui::Ui,
    id_salt: &str,
    name_header: &str,
    metrics: &[MetricCheck],
) {
    ui::metrics_table(ui, id_salt, name_header, metrics.iter().map(metric_row));
}

pub(crate) fn ui_plot(plot: &PlotData) -> UiPlotData {
    UiPlotData {
        title: plot.title.clone(),
        x_label: plot.x_label.clone(),
        y_label: plot.y_label.clone(),
        series: plot
            .series
            .iter()
            .map(|s| UiPlotSeries {
                name: s.name.clone(),
                points: s.points.clone(),
                dashed: s.dashed,
            })
            .collect(),
    }
}

pub(crate) fn ui_polar_plot(plot: &PolarPlotData) -> UiPolarPlotData {
    UiPolarPlotData {
        title: plot.title.clone(),
        unit_label: plot.unit_label.clone(),
        floor_db: plot.floor_db,
        ceil_db: plot.ceil_db,
        series: plot
            .series
            .iter()
            .map(|s| UiPolarSeries {
                name: s.name.clone(),
                points_deg_dbi: s.points_deg_dbi.clone(),
                dashed: s.dashed,
            })
            .collect(),
    }
}

pub(crate) fn run_state_tone(state: &ScenarioRunState) -> Tone {
    match state {
        ScenarioRunState::Passed => Tone::Pass,
        ScenarioRunState::Failed | ScenarioRunState::Error(_) => Tone::Fail,
        ScenarioRunState::Running { .. } => Tone::Active,
        ScenarioRunState::Queued => Tone::Warn,
        ScenarioRunState::NotRun => Tone::Neutral,
    }
}

/// Compact `● PASS` / `▶ RUN` / `○ QUEUE` badge of one scenario's run state.
pub(crate) fn run_state_badge(ui: &mut egui::Ui, state: &ScenarioRunState) -> egui::Response {
    let text = match state {
        ScenarioRunState::Passed => "● PASS",
        ScenarioRunState::Failed => "● FAIL",
        ScenarioRunState::Error(_) => "● ERR",
        ScenarioRunState::Running { .. } => "▶ RUN",
        ScenarioRunState::Queued => "○ QUEUE",
        ScenarioRunState::NotRun => "— IDLE",
    };
    ui::tone_label(ui, run_state_tone(state), text)
}
