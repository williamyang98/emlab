//! Pass/fail verdict badge and metric check table.

use egui::{AsIdSalt, Response, Ui};

use super::theme::{Tone, tone_label};
use crate::plot_panel::{UiMetricCheck, UiMetricStatus};

/// Borrowed view of one metric check, so callers with their own report types (such as
/// `ec_fdtd_scenarios::report::MetricCheck`) can use [`metrics_table`] without copying.
#[derive(Clone, Copy, Debug)]
pub struct MetricRow<'a> {
    pub name: &'a str,
    pub measured: &'a str,
    pub expected: &'a str,
    pub error: &'a str,
    pub status: UiMetricStatus,
}

impl<'a> From<&'a UiMetricCheck> for MetricRow<'a> {
    fn from(m: &'a UiMetricCheck) -> Self {
        Self {
            name: &m.name,
            measured: &m.measured,
            expected: &m.expected,
            error: &m.error,
            status: m.status,
        }
    }
}

fn status_cell(status: UiMetricStatus) -> (Tone, &'static str) {
    match status {
        UiMetricStatus::Pass => (Tone::Pass, "PASS"),
        UiMetricStatus::Fail => (Tone::Fail, "FAIL"),
        UiMetricStatus::Pending => (Tone::Neutral, "WAIT"),
    }
}

/// Overall verdict of a set of checks: FAIL if any failed, PENDING if any are still waiting,
/// PASS if all passed, and a muted "NO METRICS" when there are none.
pub fn overall_badge(ui: &mut Ui, statuses: impl IntoIterator<Item = UiMetricStatus>) -> Response {
    let (mut any, mut fail, mut pending) = (false, false, false);
    for status in statuses {
        any = true;
        match status {
            UiMetricStatus::Fail => fail = true,
            UiMetricStatus::Pending => pending = true,
            UiMetricStatus::Pass => {}
        }
    }
    if !any {
        return ui.weak("NO METRICS");
    }
    let (tone, text) = if fail {
        (Tone::Fail, "● FAIL")
    } else if pending {
        (Tone::Warn, "● PENDING")
    } else {
        (Tone::Pass, "● PASS")
    };
    tone_label(ui, tone, text)
}

/// Three-column check table: name, `measured (exp: expected)` over the error, and status.
pub fn metrics_table<'a>(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    name_header: &str,
    rows: impl IntoIterator<Item = MetricRow<'a>>,
) {
    egui::Grid::new(id_salt)
        .num_columns(3)
        .striped(true)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.strong(name_header);
            ui.strong("Measured / Expected");
            ui.strong("Status");
            ui.end_row();

            for m in rows {
                ui.label(m.name);
                ui.vertical(|ui| {
                    ui.label(format!("{} (exp: {})", m.measured, m.expected));
                    ui.small(m.error);
                });
                let (tone, text) = status_cell(m.status);
                tone_label(ui, tone, text);
                ui.end_row();
            }
        });
}
