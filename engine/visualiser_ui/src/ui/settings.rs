//! Settings forms: labelled rows with help on hover, and what folds a group of them away.

use std::ops::RangeInclusive;

use egui::{DragValue, Id, Response, Sides, Stroke, Ui, vec2};
use pcb_stackup::LengthUnit;

use super::theme::CONTROL_HEIGHT;
use super::{Tone, icon_button, icons};

/// The size of a number in a settings form, so that they line up down a column.
const NUMBER_SIZE: egui::Vec2 = vec2(84.0, CONTROL_HEIGHT);
const COLUMN_GAP: f32 = 20.0;
/// Below this width, [`setting_columns`] puts its groups under each other.
const TWO_COLUMNS_WIDTH: f32 = 420.0;

/// Being replaced by [`super::foldable_panel`]: don't use it in new code.
///
/// The button that folds what is under `title`, and whether that is open. `toggle` does the same as a
/// click on it.
pub(super) fn fold_button(
    ui: &mut Ui,
    id: &str,
    title: &str,
    changed: bool,
    starts_open: bool,
    toggle: bool,
) -> bool {
    let id = Id::unique(("fold", id));
    let mut open = ui.data(|data| data.get_temp(id)).unwrap_or(starts_open);
    let (icon, hover) = if open {
        (icons::ICON_EXPAND_LESS, format!("Hide {title}"))
    } else {
        (icons::ICON_EXPAND_MORE, format!("Show {title}"))
    };
    let button = with_dirty_outline(ui, changed && !open, |ui| {
        ui.add(icon_button(icon)).on_hover_text(&hover)
    });
    button.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &hover));
    if button.clicked() || toggle {
        open = !open;
        ui.data_mut(|data| data.insert_temp(id, open));
    }
    open
}

/// Outlines the inputs that `add_contents` draws in the warning colour while `is_dirty`, to show that
/// the results don't include their new values yet.
pub fn with_dirty_outline<R>(
    ui: &mut Ui,
    is_dirty: bool,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    if !is_dirty {
        return add_contents(ui);
    }
    let warn = Tone::Warn.in_ui(ui);
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        w.inactive.bg_stroke = Stroke::new(1.5, warn);
        w.hovered.bg_stroke = Stroke::new(1.75, warn);
        w.active.bg_stroke = Stroke::new(1.75, warn);
        add_contents(ui)
    })
    .inner
}

/// Two groups of settings beside each other, each under its title, or below each other where there is
/// no room.
pub fn setting_columns(
    ui: &mut Ui,
    (left_title, left): (&str, impl FnOnce(&mut Ui)),
    (right_title, right): (&str, impl FnOnce(&mut Ui)),
) {
    if ui.available_width() >= TWO_COLUMNS_WIDTH {
        ui.scope(|ui| {
            let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.x, COLUMN_GAP);
            ui.columns(2, |columns| {
                for column in columns.iter_mut() {
                    column.spacing_mut().item_spacing.x = spacing;
                }
                columns[0].strong(left_title);
                left(&mut columns[0]);
                columns[1].strong(right_title);
                right(&mut columns[1]);
            });
        });
    } else {
        ui.strong(left_title);
        left(ui);
        ui.add_space(4.0);
        ui.separator();
        ui.strong(right_title);
        right(ui);
    }
}

/// One setting: `label` on the left and the control on the right, with `help` when hovering over
/// either. Controls are laid out from the right.
pub fn setting_row(
    ui: &mut Ui,
    label: &str,
    help: &str,
    add_control: impl FnOnce(&mut Ui) -> Response,
) -> Response {
    let (label, control) =
        Sides::new().shrink_left().truncate().show(ui, |ui| ui.label(label), add_control);
    let label = label.on_hover_text(help).on_disabled_hover_text(help);
    control.labelled_by(label.id).on_hover_text(help).on_disabled_hover_text(help)
}

/// A [`setting_row`] with a number. The control doesn't change a value that starts out of range.
pub fn number_row(
    ui: &mut Ui,
    label: &str,
    help: &str,
    is_dirty: bool,
    number: DragValue<'_>,
) -> Response {
    setting_row(ui, label, help, |ui| {
        with_dirty_outline(ui, is_dirty, |ui| {
            ui.add_sized(NUMBER_SIZE, number.clamp_existing_to_range(false))
        })
    })
}

/// A length that a form edits in the user's unit.
pub struct LengthSetting<'a> {
    pub label: &'static str,
    /// Shown on hover: what it is, and what a larger or smaller value does.
    pub help: &'static str,
    pub value_m: &'a mut f64,
    pub range_m: RangeInclusive<f64>,
}

impl LengthSetting<'_> {
    /// Draws the [`number_row`] and reports whether the user changed the value.
    pub fn row(self, ui: &mut Ui, unit: LengthUnit, is_dirty: bool) -> bool {
        let mut value = unit.from_m(*self.value_m);
        let (low, high) = (unit.from_m(*self.range_m.start()), unit.from_m(*self.range_m.end()));
        // Slower for settings that are small, such as a cell
        let speed = unit.drag_speed_in_unit().min(high / 200.0);
        let number = DragValue::new(&mut value)
            .speed(speed)
            .range(low..=high)
            .suffix(format!(" {}", unit.label()));
        let changed = number_row(ui, self.label, self.help, is_dirty, number).changed();
        if changed {
            *self.value_m = unit.to_m(value);
        }
        changed
    }
}

/// Whether two lengths in metres differ by more than rounding.
pub fn length_differs(a: f64, b: f64) -> bool {
    (a - b).abs() > 1e-12
}
