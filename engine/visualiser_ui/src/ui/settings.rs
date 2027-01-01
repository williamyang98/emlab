//! Settings forms: labelled rows with help on hover, and what folds a group of them away.

use std::ops::RangeInclusive;

use egui::{Align, DragValue, Id, Layout, Rect, Response, Sense, Sides, Stroke, Ui, UiBuilder, vec2};
use pcb_stackup::LengthUnit;

use super::theme::CONTROL_HEIGHT;
use super::{Tone, icon_button, icons};

/// The width of every number and choice in a settings form, so that they line up down a column.
pub const FIELD_WIDTH: f32 = 88.0;
pub(super) const COLUMN_GAP: f32 = 20.0;
/// Between a field and what is beside it.
const BESIDE_GAP: f32 = 6.0;
/// The least and most width of a column of settings. Wider, a label is far from its field.
const COLUMN_WIDTH: [f32; 2] = [200.0, 280.0];

/// Settings in columns of equal width, as many as there is room for. All forms of the same width have the same columns,
/// so that their fields line up with those of the panels above and below.
///
/// A cell goes right of the one before, or starts the next row.
pub struct SettingGrid {
    width: f32,
    columns: usize,
    row: Rect,
    /// The next free column of `row`.
    next: usize,
    /// How many of the next rows leave their first column to a picture.
    beside: usize,
}

impl SettingGrid {
    pub fn new(ui: &Ui) -> Self {
        let (columns, width) = Self::columns_in(ui.available_width());
        Self { width, columns, row: Rect::NOTHING, next: columns, beside: 0 }
    }

    /// How many columns fit in `available`, and how wide each is.
    pub(super) fn columns_in(available: f32) -> (usize, f32) {
        let [least, most] = COLUMN_WIDTH;
        let columns = (((available + COLUMN_GAP) / (least + COLUMN_GAP)) as usize).max(1);
        (columns, ((available + COLUMN_GAP) / columns as f32 - COLUMN_GAP).min(most))
    }

    /// Adds to the next cell, from left to right.
    pub fn cell<R>(&mut self, ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        if self.next >= self.columns {
            self.start_row(ui);
        }
        let left = self.row.left() + self.next as f32 * (self.width + COLUMN_GAP);
        self.next += 1;
        let rect = self.row.with_min_x(left).with_max_x(left + self.width);
        let layout = Layout::left_to_right(Align::Center);
        add_contents(&mut ui.new_child(UiBuilder::new().max_rect(rect).layout(layout)))
    }

    /// Adds right of the last cell, in the rest of its row. For what belongs to the field there, such as a button or a
    /// tick, so that the field stays in line with the others.
    pub fn beside<R>(&mut self, ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        let left = self.row.left() + self.next as f32 * (self.width + COLUMN_GAP) - COLUMN_GAP;
        self.end_row();
        let rect = self.row.with_min_x(left + BESIDE_GAP);
        let layout = Layout::left_to_right(Align::Center);
        add_contents(&mut ui.new_child(UiBuilder::new().max_rect(rect).layout(layout)))
    }

    fn start_row(&mut self, ui: &mut Ui) {
        self.row = ui.allocate_exact_size(vec2(ui.available_width(), CONTROL_HEIGHT), Sense::hover()).0;
        self.next = usize::from(self.beside > 0);
        self.beside = self.beside.saturating_sub(1);
    }

    /// Leaves the rest of the row empty.
    pub fn end_row(&mut self) {
        self.next = self.columns;
    }

    /// The place for a picture as high as `rows` rows, in the first column with the next cells beside it. Draw it once
    /// the cells are there. Where fewer than `needed` columns are left for the cells, it is above them.
    pub fn picture(&mut self, ui: &mut Ui, rows: usize, needed: usize) -> Rect {
        self.end_row();
        let spacing = ui.spacing().item_spacing.y;
        let size = vec2(self.width, rows as f32 * (CONTROL_HEIGHT + spacing) - spacing);
        if self.columns <= needed {
            return ui.allocate_exact_size(size, Sense::hover()).0;
        }
        self.beside = rows;
        Rect::from_min_size(ui.cursor().min, size)
    }

    /// Ends the last row, below the picture. For what comes under the grid.
    pub fn finish(&mut self, ui: &mut Ui) {
        while self.beside > 0 {
            self.start_row(ui);
        }
        self.end_row();
    }
}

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
    with_tone_outline(ui, is_dirty.then_some(Tone::Warn), add_contents)
}

/// Outlines the controls that `add_contents` adds in the colour of `tone`, such as [`Tone::Fail`] for a value that
/// can't be used. Say why on hover.
pub fn with_tone_outline<R>(ui: &mut Ui, tone: Option<Tone>, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let Some(tone) = tone else {
        return add_contents(ui);
    };
    let color = tone.in_ui(ui);
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        w.inactive.bg_stroke = Stroke::new(1.5, color);
        w.hovered.bg_stroke = Stroke::new(1.75, color);
        w.active.bg_stroke = Stroke::new(1.75, color);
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
    let grid = SettingGrid::new(ui);
    if grid.columns > 1 {
        ui.scope(|ui| {
            ui.set_max_width(2.0 * grid.width + COLUMN_GAP);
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
///
/// Both also name and describe the control for screen readers and tests, see `@design(assistant#how-it-is-built)`.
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
            // Room for `0.0250 mm`
            ui.spacing_mut().button_padding.x = 4.0;
            ui.add_sized([FIELD_WIDTH, CONTROL_HEIGHT], number.clamp_existing_to_range(false))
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
