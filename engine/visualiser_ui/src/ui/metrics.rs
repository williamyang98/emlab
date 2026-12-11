//! Pass/fail verdict badge and metric check table.

use egui::{AsIdSalt, Response, Ui};

use super::theme::{Tone, icon_text, icons, tone_label};
use crate::report::{MetricCheck, MetricStatus};

/// Borrowed view of one metric check, so callers with their own report types (such as
/// `ec_fdtd_scenarios::report::MetricCheck`) can use [`metrics_table`] without copying.
#[derive(Clone, Copy, Debug)]
pub struct MetricRow<'a> {
    pub name: &'a str,
    pub measured: &'a str,
    pub expected: &'a str,
    pub error: &'a str,
    pub status: MetricStatus,
}

impl<'a> From<&'a MetricCheck> for MetricRow<'a> {
    fn from(m: &'a MetricCheck) -> Self {
        Self {
            name: &m.name,
            measured: &m.measured,
            expected: &m.expected,
            error: &m.error,
            status: m.status,
        }
    }
}

fn status_cell(status: MetricStatus) -> (Tone, &'static str) {
    match status {
        MetricStatus::Pass => (Tone::Pass, "PASS"),
        MetricStatus::Fail => (Tone::Fail, "FAIL"),
        MetricStatus::Pending => (Tone::Neutral, "WAIT"),
    }
}

/// Overall verdict of a set of checks: FAIL if any failed, PENDING if any are still waiting,
/// PASS if all passed, and a muted "NO METRICS" when there are none.
pub fn overall_badge(ui: &mut Ui, statuses: impl IntoIterator<Item = MetricStatus>) -> Response {
    let (mut any, mut fail, mut pending) = (false, false, false);
    for status in statuses {
        any = true;
        match status {
            MetricStatus::Fail => fail = true,
            MetricStatus::Pending => pending = true,
            MetricStatus::Pass => {}
        }
    }
    if !any {
        return ui.weak("NO METRICS");
    }
    let (tone, text) = if fail {
        (Tone::Fail, icon_text(icons::ICON_CANCEL, "FAIL"))
    } else if pending {
        (Tone::Warn, icon_text(icons::ICON_SCHEDULE, "PENDING"))
    } else {
        (Tone::Pass, icon_text(icons::ICON_CHECK_CIRCLE, "PASS"))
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
