//! Shell toolbar components: playback and run controls, the run's progress, and the camera's
//! standard views.

use egui::Ui;
use gpu_common::primitives::Axis3D;

use super::actions::{Action, Actions};
use super::chrome::toolbar_group;
use super::material::tone_button;
use super::material::filled_button;
use super::theme::{Tone, icon_text, icons, progress_bar};
use crate::{
    camera::CameraView,
    driver::{RunProgress, SourceStatus},
};

/// Start/Pause, Step and Reset as one segmented group, then steps-per-frame, shown only for what
/// `status` allows. While there is nothing valid to run, `cannot_start` says why, and Start and
/// Step are greyed out.
///
/// Pause always means a run that Start picks up again. A button that ends one for good says
/// Cancel (see [`calculate_button`]).
pub fn playback_bar(
    ui: &mut Ui,
    status: &SourceStatus,
    cannot_start: Option<&str>,
    steps_per_frame: &mut usize,
    actions: &mut Actions,
) {
    if !status.can_step && !status.can_reset {
        return;
    }
    toolbar_group(ui, |ui| {
        if status.can_step {
            if status.is_running {
                let pause = tone_button(ui, Tone::Warn, icon_text(icons::ICON_PAUSE, "Pause"));
                if pause.on_hover_text("Hold the run here. Start carries on with it.").clicked() {
                    actions.push(Action::SetRunning(false));
                }
            }
            ui.add_enabled_ui(status.is_running || cannot_start.is_none(), |ui| {
                let why = cannot_start.unwrap_or_default();
                if !status.is_running
                    && tone_button(ui, Tone::Pass, icon_text(icons::ICON_PLAY_ARROW, "Start"))
                        .on_disabled_hover_text(why)
                        .clicked()
                {
                    actions.push(Action::SetRunning(true));
                }
                if ui
                    .button(icon_text(icons::ICON_SKIP_NEXT, "Step"))
                    .on_hover_text("Advance one simulation step")
                    .on_disabled_hover_text(why)
                    .clicked()
                {
                    actions.push(Action::Step(1));
                }
            });
        }
        if status.can_reset
            && ui
                .button(icon_text(icons::ICON_RESTART_ALT, "Reset"))
                .on_hover_text("Back to step 0")
                .clicked()
        {
            actions.push(Action::Reset);
        }
    });
    if status.can_step {
        let label = ui.label("Steps/frame");
        ui.add(egui::DragValue::new(steps_per_frame).range(1..=256))
            .labelled_by(label.id)
            .on_hover_text("Simulation steps run per drawn frame");
    }
}

/// What was clicked on [`calculate_button`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalculateAction {
    Calculate,
    Cancel,
}

/// For the results panel of a page that simulates a design: `Calculate`, disabled with the reason
/// while the design is not `valid`, or `Cancel` while a run or search is going or paused (`busy`).
pub fn calculate_button(
    ui: &mut Ui,
    busy: bool,
    valid: &Result<(), String>,
) -> Option<CalculateAction> {
    if busy {
        return cancel_button(ui, "Cancel").clicked().then_some(CalculateAction::Cancel);
    }
    let button = filled_button(icon_text(icons::ICON_PLAY_ARROW, "Calculate"));
    let mut response = ui
        .add_enabled(valid.is_ok(), button)
        .on_hover_text("Simulate the design as it is now, from the start");
    if let Err(reason) = valid {
        response = response.on_disabled_hover_text(reason);
    }
    response.clicked().then_some(CalculateAction::Calculate)
}

/// Ends a run or search for good, unlike Pause (see [`playback_bar`]). `label` starts with
/// `Cancel`.
pub fn cancel_button(ui: &mut Ui, label: &str) -> egui::Response {
    tone_button(ui, Tone::Warn, icon_text(icons::ICON_CLOSE, label))
        .on_hover_text("Ends it for good. Finished runs are kept, but it can't be resumed.")
}

/// The run's progress in what is left of the row, up to a comfortable width.
pub fn run_progress_bar(ui: &mut Ui, progress: &RunProgress) -> egui::Response {
    let width = ui.available_width().clamp(120.0, 340.0);
    ui.add(
        progress_bar(progress.fraction.unwrap_or(0.0))
            .desired_width(width)
            .text(progress.text.as_str()),
    )
}

/// An Iso ⇄ Axis toggle, then one button per axis. `current` is the view the camera is on
/// (`None` once orbited away); "Axis" returns to `last_axis`.
pub fn camera_bar(
    ui: &mut Ui,
    current: Option<CameraView>,
    last_axis: Axis3D,
    actions: &mut Actions,
) {
    let on_axis = matches!(current, Some(CameraView::Axis(_)));
    toolbar_group(ui, |ui| {
        if ui
            .selectable_label(
                current == Some(CameraView::Iso),
                icon_text(icons::ICON_VIEW_IN_AR, "Iso"),
            )
            .on_hover_text("Isometric view")
            .clicked()
        {
            actions.push(Action::SnapCamera(CameraView::Iso));
        }
        if ui
            .selectable_label(on_axis, "Axis")
            .on_hover_text(format!(
                "Look straight down an axis (last: {})",
                CameraView::Axis(last_axis).label()
            ))
            .clicked()
        {
            actions.push(Action::SnapCamera(CameraView::Axis(last_axis)));
        }
    });
    toolbar_group(ui, |ui| {
        for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
            let view = CameraView::Axis(axis);
            let label = view.label();
            if ui
                .selectable_label(current == Some(view), label)
                .on_hover_text(format!("View from +{label}, looking down the {label} axis"))
                .clicked()
            {
                actions.push(Action::SnapCamera(view));
            }
        }
    });
}
