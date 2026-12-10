//! How a scenario's run state looks in the suite: its tone and its compact badge.

use visualiser_ui::ui::{self, Tone};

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
