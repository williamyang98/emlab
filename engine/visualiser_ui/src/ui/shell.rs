//! Shell toolbar components: playback controls and the camera's standard views.

use egui::Ui;
use gpu_common::primitives::Axis3D;

use super::actions::{Action, Actions};
use super::theme::{icon_text, icons};
use crate::{camera::CameraView, driver::SourceStatus};

/// Every standard camera view, in menu order.
pub const CAMERA_VIEWS: [CameraView; 4] = [
    CameraView::Iso,
    CameraView::Axis(Axis3D::X),
    CameraView::Axis(Axis3D::Y),
    CameraView::Axis(Axis3D::Z),
];

/// Start/Stop, Step, Reset and steps-per-frame, shown only for what `status` allows.
pub fn playback_bar(
    ui: &mut Ui,
    status: &SourceStatus,
    steps_per_frame: &mut usize,
    actions: &mut Actions,
) {
    if status.can_step {
        let (label, running) = if status.is_running {
            (icon_text(icons::ICON_STOP, "Stop"), false)
        } else {
            (icon_text(icons::ICON_PLAY_ARROW, "Start"), true)
        };
        if ui.button(label).clicked() {
            actions.push(Action::SetRunning(running));
        }
        if ui
            .button(icon_text(icons::ICON_SKIP_NEXT, "Step"))
            .clicked()
        {
            actions.push(Action::Step(1));
        }
    }
    if status.can_reset
        && ui
            .button(icon_text(icons::ICON_RESTART_ALT, "Reset"))
            .clicked()
    {
        actions.push(Action::Reset);
    }
    if status.can_step {
        ui.separator();
        ui.label("Steps/frame:");
        ui.add(egui::DragValue::new(steps_per_frame).range(1..=256));
    }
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
    ui.separator();
    for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
        let view = CameraView::Axis(axis);
        if ui
            .selectable_label(current == Some(view), view.label())
            .on_hover_text(format!("View from +{0}, looking down the {0} axis", view.label()))
            .clicked()
        {
            actions.push(Action::SnapCamera(view));
        }
    }
}
