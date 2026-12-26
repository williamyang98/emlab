//! The cells of the panels of the via, in the columns that all forms share.

use egui::{Align, DragValue, Label, Layout, Rect, Response, RichText, Ui};
use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{self, FIELD_WIDTH, SettingGrid, Tone, icons, theme};

use super::panels::{Fields, is_held};
use crate::{ViaConfig, ViaOptimiseSpec, ViaSearchParam};

/// Room for one small icon button.
pub(super) const ICON_WIDTH: f32 = 22.0;

/// The cells of one panel.
pub(super) struct Cells {
    /// Names the panel in the names of its controls.
    of: &'static str,
    grid: SettingGrid,
    /// The symbol, or else the label, of the cell being pointed at or edited.
    marked: Option<String>,
}

impl Cells {
    pub fn new(ui: &Ui, of: &'static str) -> Self {
        Self { of, grid: SettingGrid::new(ui), marked: None }
    }

    fn name(&self, label: &str) -> String {
        format!("{label}, {}", self.of)
    }

    pub fn picture(&mut self, ui: &mut Ui, rows: usize) -> Rect {
        self.grid.picture(ui, rows)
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

    /// A cell with `label` on the left and what `add_controls` adds on the right, laid out from the right. `symbol` is
    /// the one in the panel's diagram and in the 3D preview.
    pub fn setting<R>(
        &mut self,
        ui: &mut Ui,
        (label, symbol): (&str, &str),
        help: &str,
        add_controls: impl FnOnce(&mut Ui) -> R,
    ) -> R {
        let (is_marked, inner) = self.grid.cell(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.spacing_mut().button_padding.x = 6.0;
            ui.add(Label::new(label).selectable(false)).on_hover_text(help);
            if !symbol.is_empty() {
                ui.add(Label::new(RichText::new(symbol).weak()).selectable(false)).on_hover_text(help);
            }
            let inner = ui.with_layout(Layout::right_to_left(Align::Center), add_controls).inner;
            let rect = ui.max_rect();
            (is_held(ui, rect) || ui.rect_contains_pointer(rect), inner)
        });
        if is_marked {
            self.marked = Some(if symbol.is_empty() { label } else { symbol }.to_owned());
        }
        inner
    }

    /// A checkbox. Returns whether it was clicked.
    pub fn checkbox(&mut self, ui: &mut Ui, value: &mut bool, label: &str, help: &str) -> bool {
        self.grid.cell(ui, |ui| ui::checkbox(ui, value, label).on_hover_text(help).changed())
    }

    /// A length that can't be tuned alone. Returns whether it was edited.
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

    /// The length that `param` stands for, with the button that tunes it where it can be.
    #[expect(clippy::too_many_arguments, reason = "one cell of a form")]
    pub fn param(
        &mut self,
        ui: &mut Ui,
        config: &mut ViaConfig,
        param: ViaSearchParam,
        label: &str,
        help: &str,
        range_m: std::ops::RangeInclusive<f64>,
        fields: &mut Fields,
        value: impl FnOnce(&mut ViaConfig) -> &mut f64,
    ) {
        let symbol = param.symbol(config);
        let problem = fields.problem(param);
        let name = self.name(label);
        self.setting(ui, (label, &symbol), help, |ui| {
            let unit = fields.unit;
            let field = fields.watch(ui, param, |ui| length(ui, unit, problem, value(config), range_m, &name));
            field.on_hover_text(problem.unwrap_or(help));
            tune_button(ui, config, param, fields);
        });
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
    let combo = egui::ComboBox::from_id_salt(("via_design:choice", label))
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
pub(super) fn number(ui: &mut Ui, field: DragValue<'_>, label: &str) -> Response {
    let response = ui.add_sized([FIELD_WIDTH, theme::CONTROL_HEIGHT], field);
    name(&response, label.to_owned());
    response
}

/// A length with its unit, outlined if `problem` says that it can't be made.
pub(super) fn length(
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
    let response = ui::with_tone_outline(ui, problem.map(|_| Tone::Fail), |ui| number(ui, field, label));
    if response.changed() {
        *value_m = unit.to_m(value);
    }
    response
}

/// The most decimals that a length in `unit` shows.
pub(super) fn decimals(unit: LengthUnit) -> usize {
    match unit {
        LengthUnit::Mm => 3,
        LengthUnit::Mil => 2,
        LengthUnit::Um => 1,
    }
}

/// The name of a control without a label of its own, for screen readers and tests.
pub(super) fn name(response: &Response, name: String) {
    response.ctx.accesskit_node_builder(response.id, |node| node.set_label(name));
}

/// The button that tunes `param` alone for the target impedance. Nothing for a size that can't be tuned.
pub(super) fn tune_button(ui: &mut Ui, config: &ViaConfig, param: ViaSearchParam, fields: &mut Fields) {
    if !ViaOptimiseSpec::can_tune(config, param) {
        return;
    }
    // Between the icon and the edges, to be no wider than its place
    ui.spacing_mut().button_padding.x = 2.0;
    let mut button = ui::icon_button(icons::ICON_SEARCH);
    if fields.tuned == Some(param) {
        button = button.fill(ui.visuals().selection.bg_fill);
    }
    let what = param.symbol(config);
    let size = [ICON_WIDTH, theme::CONTROL_HEIGHT];
    let response = ui.add_enabled_ui(fields.can_tune, |ui| ui.add_sized(size, button)).inner;
    let ohms = config.port_ohms;
    let response = response.on_hover_text(format!("Tune {what} alone for {ohms} Ω, with the 2.5D optimiser"));
    name(&response, format!("Tune {what}"));
    if response.clicked() {
        fields.picked = Some(param);
    }
}
