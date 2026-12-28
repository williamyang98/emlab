//! The cells of the panels of a design, in the columns that all forms share. The symbol of a size is the one in the
//! drawings.

use egui::{Align, DragValue, Label, Layout, Rect, Response, RichText, Ui};
use pcb_stackup::LengthUnit;
use rf_math::CopperSurface;

use super::{FIELD_WIDTH, SettingGrid, Tone, material, settings::with_tone_outline, spotlight::is_held, theme};

/// Room for one small icon button.
pub const ICON_WIDTH: f32 = 22.0;

/// The cells of one panel.
pub struct Cells {
    /// Names the panel in the names of its controls.
    of: &'static str,
    grid: SettingGrid,
    /// The symbol, or else the label, of the cell being pointed at or edited.
    marked: Option<String>,
    /// Whether `marked` is being edited.
    is_editing: bool,
}

impl Cells {
    pub fn new(ui: &Ui, of: &'static str) -> Self {
        Self { of, grid: SettingGrid::new(ui), marked: None, is_editing: false }
    }

    /// The name of the control in the cell with `label`.
    pub fn name(&self, label: &str) -> String {
        format!("{label}, {}", self.of)
    }

    /// See [`SettingGrid::picture`].
    pub fn picture(&mut self, ui: &mut Ui, rows: usize, needed: usize) -> Rect {
        self.grid.picture(ui, rows, needed)
    }

    /// See [`SettingGrid::beside`].
    pub fn beside<R>(&mut self, ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        self.grid.beside(ui, add_contents)
    }

    pub fn end_row(&mut self) {
        self.grid.end_row();
    }

    pub fn finish(&mut self, ui: &mut Ui) {
        self.grid.finish(ui);
    }

    pub fn marked(&self) -> Option<&str> {
        self.marked.as_deref()
    }

    /// Whether the control of [`Self::marked`] is dragged or typed into, not only pointed at.
    pub fn is_editing(&self) -> bool {
        self.is_editing
    }

    /// A cell with `label` on the left and what `add_controls` adds on the right, laid out from the right. `symbol` is
    /// the one in the drawings.
    pub fn setting<R>(
        &mut self,
        ui: &mut Ui,
        (label, symbol): (&str, &str),
        help: &str,
        add_controls: impl FnOnce(&mut Ui) -> R,
    ) -> R {
        let (is_edited, is_pointed, inner) = self.grid.cell(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.spacing_mut().button_padding.x = 6.0;
            ui.add(Label::new(label).selectable(false)).on_hover_text(help);
            if !symbol.is_empty() {
                ui.add(Label::new(RichText::new(symbol).weak()).selectable(false)).on_hover_text(help);
            }
            let inner = ui.with_layout(Layout::right_to_left(Align::Center), add_controls).inner;
            let rect = ui.max_rect();
            (is_held(ui, rect), ui.rect_contains_pointer(rect), inner)
        });
        if is_edited || (is_pointed && !self.is_editing) {
            self.is_editing = is_edited;
            self.marked = Some(if symbol.is_empty() { label } else { symbol }.to_owned());
        }
        inner
    }

    /// A checkbox. Returns whether it was clicked.
    pub fn checkbox(&mut self, ui: &mut Ui, value: &mut bool, label: &str, help: &str) -> bool {
        self.grid.cell(ui, |ui| material::checkbox(ui, value, label).on_hover_text(help).changed())
    }

    /// A length. Returns whether it was edited.
    pub fn length(
        &mut self,
        ui: &mut Ui,
        (label, symbol): (&str, &str),
        help: &str,
        unit: LengthUnit,
        value_m: &mut f64,
        range_m: std::ops::RangeInclusive<f64>,
    ) -> bool {
        let name = self.name(label);
        self.setting(ui, (label, symbol), help, |ui| {
            length(ui, unit, None, value_m, range_m, &name).on_hover_text(help).changed()
        })
    }

    /// A choice between `options`, each with its name. Returns whether another one was picked.
    pub fn choice<T: Copy + PartialEq>(
        &mut self,
        ui: &mut Ui,
        label: &str,
        help: &str,
        value: &mut T,
        options: &[(T, String)],
    ) -> bool {
        let before = *value;
        let name = self.name(label);
        self.setting(ui, (label, ""), help, |ui| {
            choice(ui, &name, value, options).on_hover_text(help);
        });
        *value != before
    }
}

/// A combo box as wide as the numbers. It shows the first part of the name of what is chosen: `L4` of `L4 · Bottom` and
/// `RF` of `RF (λ/20)`.
fn choice<T: Copy + PartialEq>(ui: &mut Ui, label: &str, value: &mut T, options: &[(T, String)]) -> Response {
    let shown = options.iter().find(|(option, _)| option == value).map_or("", |(_, name)| name);
    let shown = shown.split([' ', '·', '(']).next().unwrap_or_default();
    let combo = egui::ComboBox::from_id_salt(("cells:choice", label))
        .width(FIELD_WIDTH)
        .truncate()
        .selected_text(shown)
        .show_ui(ui, |ui| {
            for (option, name) in options {
                ui.selectable_value(value, *option, name);
            }
        });
    name(&combo.response, label.to_owned());
    combo.response
}

/// A number as wide as the choices.
pub fn number(ui: &mut Ui, field: DragValue<'_>, label: &str) -> Response {
    let response = ui.add_sized([FIELD_WIDTH, theme::CONTROL_HEIGHT], field);
    name(&response, label.to_owned());
    response
}

/// In place of a [`number`] that there is none of, and why.
pub fn no_number(ui: &mut Ui, why: &str) {
    let text = Label::new(RichText::new(why).weak()).selectable(false);
    ui.add_sized([FIELD_WIDTH, theme::CONTROL_HEIGHT], text);
}

/// A length with its unit, outlined if `problem` says that it can't be made.
pub fn length(
    ui: &mut Ui,
    unit: LengthUnit,
    problem: Option<&str>,
    value_m: &mut f64,
    range_m: std::ops::RangeInclusive<f64>,
    label: &str,
) -> Response {
    let mut value = unit.from_m(*value_m);
    let field = DragValue::new(&mut value)
        .speed(unit.drag_speed_in_unit())
        .range(unit.from_m(*range_m.start())..=unit.from_m(*range_m.end()))
        .clamp_existing_to_range(false)
        .max_decimals(decimals(unit))
        .suffix(format!(" {}", unit.label()));
    let response = with_tone_outline(ui, problem.map(|_| Tone::Fail), |ui| number(ui, field, label));
    if response.changed() {
        *value_m = unit.to_m(value);
    }
    response
}

/// The most decimals that a length in `unit` shows.
pub fn decimals(unit: LengthUnit) -> usize {
    match unit {
        LengthUnit::Mm => 3,
        LengthUnit::Mil => 2,
        LengthUnit::Um => 1,
    }
}

/// The name of a control without a label of its own, for screen readers and tests.
pub fn name(response: &Response, name: String) {
    response.ctx.accesskit_node_builder(response.id, |node| node.set_label(name));
}

/// The loss of the copper of the traces and the ground: a tick, and how rough the copper is (Rz). `only_in` is the solver
/// that has this loss, if not all have it.
pub fn copper_loss_ui(ui: &mut Ui, roughness_m: &mut Option<f64>, only_in: Option<&str>) {
    let cells = &mut Cells::new(ui, "traces");
    let mut has_loss = roughness_m.is_some();
    let mut help = "The current flows in a thin skin of the traces and the ground under them, which turns some of the \
                    signal into heat."
        .to_owned();
    let mut label = "Copper loss".to_owned();
    if let Some(solver) = only_in {
        help += &format!(" Only {solver} has this loss. In 3D, all copper is perfect.");
        label += &format!(" ({solver})");
    }
    if cells.checkbox(ui, &mut has_loss, &label, &help) {
        *roughness_m = has_loss.then_some(0.0);
    }
    if let Some(roughness_m) = roughness_m {
        let help = "Rz of the copper foil, from its data sheet: how rough the side is that sticks to the board. 0 is \
                    smooth. Standard foils have 5 µm or more, low-profile (VLP) ones up to 4, and the smoothest (HVLP) \
                    up to 2.";
        let range = 0.0..=CopperSurface::MAX_ROUGHNESS_M;
        cells.length(ui, ("Roughness", "Rz"), help, LengthUnit::Um, roughness_m, range);
    }
}
