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
/// `is_narrow` shows the buttons as icons, and leaves out the steps per frame if they have no room.
///
/// Pause always means a run that Start picks up again. A button that ends one for good says
/// Cancel (see [`calculate_button`]).
pub fn playback_bar(
    ui: &mut Ui,
    status: &SourceStatus,
    cannot_start: Option<&str>,
    steps_per_frame: &mut usize,
    is_narrow: bool,
    actions: &mut Actions,
) {
    // The icon alone if there is no room for its name
    let text = |icon, name| icon_text(icon, if is_narrow { "" } else { name });
    let with_name = |response: egui::Response, name: &str, help: &str| {
        if is_narrow {
            let is_enabled = response.enabled();
            response.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Button, is_enabled, name)
            });
            response.on_hover_text(format!("{name}: {help}"))
        } else {
            response.on_hover_text(help)
        }
    };
    if !status.can_step && !status.can_reset {
        return;
    }
    toolbar_group(ui, |ui| {
        if status.can_step {
            if status.is_running {
                let pause = tone_button(ui, Tone::Warn, text(icons::ICON_PAUSE, "Pause"));
                let help = "Hold the run here. Start carries on with it.";
                if with_name(pause, "Pause", help).clicked() {
                    actions.push(Action::SetRunning(false));
                }
            }
            ui.add_enabled_ui(status.is_running || cannot_start.is_none(), |ui| {
                let why = cannot_start.unwrap_or_default();
                if !status.is_running {
                    let start = tone_button(ui, Tone::Pass, text(icons::ICON_PLAY_ARROW, "Start"));
                    if with_name(start, "Start", "Run the simulation, or carry on with it")
                        .on_disabled_hover_text(why)
                        .clicked()
                    {
                        actions.push(Action::SetRunning(true));
                    }
                }
                let step = ui.button(text(icons::ICON_SKIP_NEXT, "Step"));
                if with_name(step, "Step", "Advance one simulation step")
                    .on_disabled_hover_text(why)
                    .clicked()
                {
                    actions.push(Action::Step(1));
                }
            });
        }
        if status.can_reset {
            let reset = ui.button(text(icons::ICON_RESTART_ALT, "Reset"));
            if with_name(reset, "Reset", "Back to step 0").clicked() {
                actions.push(Action::Reset);
            }
        }
    });
    if status.can_step {
        if is_narrow && ui.available_width() < 60.0 {
            return;
        }
        let label = (!is_narrow).then(|| ui.label("Steps/frame").id);
        let mut steps = ui.add(egui::DragValue::new(steps_per_frame).range(1..=256));
        if let Some(id) = label {
            steps = steps.labelled_by(id);
        }
        steps.on_hover_text("Steps/frame: simulation steps run per drawn frame");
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
///
/// A narrow bar has none if there is no room for it.
pub fn run_progress_bar(
    ui: &mut Ui,
    progress: &RunProgress,
    is_narrow: bool,
) -> Option<egui::Response> {
    let available = ui.available_width();
    if is_narrow && available < 80.0 {
        return None;
    }
    let width = if is_narrow { available.min(340.0) } else { available.clamp(120.0, 340.0) };
    let bar = progress_bar(progress.fraction.unwrap_or(0.0))
        .desired_width(width)
        .text(progress.text.as_str());
    Some(ui.add(bar))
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
