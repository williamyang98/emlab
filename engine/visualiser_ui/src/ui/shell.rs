//! Shell toolbar components: playback controls and the viewer switcher.

use egui::Ui;

use super::actions::{Action, Actions};
use crate::{app::ViewerKind, driver::DriverStatus};

/// Start/Stop, Step, Reset and steps-per-frame, shown only for what `status` allows.
pub fn playback_bar(
    ui: &mut Ui,
    status: &DriverStatus,
    steps_per_frame: &mut usize,
    actions: &mut Actions,
) {
    if status.can_step {
        let (label, running) = if status.is_running {
            ("Stop", false)
        } else {
            ("Start", true)
        };
        if ui.button(label).clicked() {
            actions.push(Action::SetRunning(running));
        }
        if ui.button("Step").clicked() {
            actions.push(Action::Step(1));
        }
    }
    if status.can_reset && ui.button("Reset").clicked() {
        actions.push(Action::Reset);
    }
    if status.can_step {
        ui.separator();
        ui.label("Steps/frame:");
        ui.add(egui::DragValue::new(steps_per_frame).range(1..=256));
    }
}

/// One selectable label per [`ViewerKind`], with `current` selected.
pub fn view_switcher(ui: &mut Ui, current: ViewerKind, actions: &mut Actions) {
    for kind in ViewerKind::ALL {
        if ui.selectable_label(current == kind, kind.label()).clicked() {
            actions.push(Action::SetView(kind));
        }
    }
}
