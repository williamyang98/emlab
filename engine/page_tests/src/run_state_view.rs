//! How a scenario's run state looks in the suite: its tone and its compact badge.

use visualiser_ui::ui::{self, Tone, icons};

use crate::scenario_ui::ScenarioRunState;

pub(crate) fn run_state_tone(state: &ScenarioRunState) -> Tone {
    match state {
        ScenarioRunState::Passed => Tone::Pass,
        ScenarioRunState::Failed | ScenarioRunState::Error(_) => Tone::Fail,
        ScenarioRunState::Running { .. } => Tone::Active,
        ScenarioRunState::Queued => Tone::Warn,
        ScenarioRunState::NotRun => Tone::Neutral,
    }
}

/// Compact icon-and-word badge (`PASS`, `RUN`, `QUEUE`, ...) of one scenario's run state.
pub(crate) fn run_state_badge(ui: &mut egui::Ui, state: &ScenarioRunState) -> egui::Response {
    let (icon, word) = match state {
        ScenarioRunState::Passed => (icons::ICON_CHECK_CIRCLE, "PASS"),
        ScenarioRunState::Failed => (icons::ICON_CANCEL, "FAIL"),
        ScenarioRunState::Error(_) => (icons::ICON_ERROR, "ERR"),
        ScenarioRunState::Running { .. } => (icons::ICON_PLAY_ARROW, "RUN"),
        ScenarioRunState::Queued => (icons::ICON_SCHEDULE, "QUEUE"),
        ScenarioRunState::NotRun => (icons::ICON_REMOVE, "IDLE"),
    };
    let text = ui::icon_text(icon, word);
    ui::tone_label(ui, run_state_tone(state), text)
}
