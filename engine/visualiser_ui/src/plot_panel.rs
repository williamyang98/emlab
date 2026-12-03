//! Reusable `egui` + `egui_plot` metric table, status badge, and 2D curve plotting widgets
//! shared by both `visualise_tests` (validation suite workbench) and optional user reports
//! inside `visualise_running`.

use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiMetricStatus {
    Pending,
    Pass,
    Fail,
}

#[derive(Clone, Debug)]
pub struct UiMetricCheck {
    pub name: String,
    pub measured: String,
    pub expected: String,
    pub error: String,
    pub status: UiMetricStatus,
}

#[derive(Clone, Debug)]
pub struct UiPlotSeries {
    pub name: String,
    pub points: Vec<[f64; 2]>,
    pub dashed: bool,
}

#[derive(Clone, Debug)]
pub struct UiPlotData {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<UiPlotSeries>,
}

#[derive(Clone, Debug)]
pub struct UiInfoRow {
    pub label: String,
    pub value: String,
}

/// Generic diagnostic report (summary, key-value info, pass/fail metrics, and 2D plot curves).
#[derive(Clone, Debug, Default)]
pub struct UiReport {
    pub summary: String,
    pub info: Vec<UiInfoRow>,
    pub metrics: Vec<UiMetricCheck>,
    pub plots: Vec<UiPlotData>,
}

impl UiReport {
    pub fn is_empty(&self) -> bool {
        self.summary.is_empty()
            && self.info.is_empty()
            && self.metrics.is_empty()
            && self.plots.is_empty()
    }
}

pub fn render_overall_badge(ui: &mut egui::Ui, metrics: &[UiMetricCheck]) {
    let all_pass = !metrics.is_empty()
        && metrics.iter().all(|m| m.status == UiMetricStatus::Pass);
    let any_fail = metrics.iter().any(|m| m.status == UiMetricStatus::Fail);
    let (label, color) = if all_pass {
        ("PASS", egui::Color32::from_rgb(60, 210, 110))
    } else if any_fail {
        ("FAIL", egui::Color32::from_rgb(235, 75, 75))
    } else {
        ("PENDING", egui::Color32::from_rgb(220, 180, 70))
    };
    ui.colored_label(color, egui::RichText::new(label).strong());
}

pub fn render_metrics_table(ui: &mut egui::Ui, id_salt: &str, metrics: &[UiMetricCheck]) {
    egui::Grid::new(id_salt)
        .striped(true)
        .num_columns(5)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.strong("Metric");
            ui.strong("Measured");
            ui.strong("Expected");
            ui.strong("Error");
            ui.strong("Status");
            ui.end_row();

            for m in metrics {
                ui.label(&m.name);
                ui.monospace(&m.measured);
                ui.monospace(&m.expected);
                ui.monospace(&m.error);
                match m.status {
                    UiMetricStatus::Pass => {
                        ui.colored_label(egui::Color32::from_rgb(60, 210, 110), "PASS");
                    }
                    UiMetricStatus::Fail => {
                        ui.colored_label(egui::Color32::from_rgb(235, 75, 75), "FAIL");
                    }
                    UiMetricStatus::Pending => {
                        ui.colored_label(egui::Color32::from_rgb(220, 180, 70), "WAIT");
                    }
                }
                ui.end_row();
            }
        });
}

pub fn render_plots_panel(
    ui: &mut egui::Ui,
    id_prefix: &str,
    plots: &[UiPlotData],
    selected_plot_idx: &mut usize,
) {
    if plots.is_empty() {
        ui.label("No plot curves yet.");
        return;
    }
    if *selected_plot_idx >= plots.len() {
        *selected_plot_idx = 0;
    }

    ui.horizontal(|ui| {
        for (idx, plot) in plots.iter().enumerate() {
            ui.selectable_value(selected_plot_idx, idx, &plot.title);
        }
    });

    let plot_data = &plots[*selected_plot_idx];
    Plot::new(format!("{id_prefix}:{}", plot_data.title))
        .legend(Legend::default())
        .x_axis_label(&plot_data.x_label)
        .y_axis_label(&plot_data.y_label)
        .height(ui.available_height().max(110.0))
        .show(ui, |plot_ui| {
            for series in &plot_data.series {
                let mut line =
                    Line::new(&series.name, PlotPoints::from(series.points.clone())).width(1.8);
                if series.dashed {
                    line = line.style(LineStyle::dashed_dense());
                }
                plot_ui.line(line);
            }
        });
}
