//! What the fields of the via have besides those of all forms: a button that tunes a size.

use egui::Ui;
use visualiser_ui::ui::{self, cells::{Cells, ICON_WIDTH, length, name}, icons, theme};

use super::panels::Fields;
use crate::{ViaConfig, ViaOptimiseSpec, ViaSearchParam};

/// The cell of the length that `param` stands for, with the button that tunes it where it can be.
#[expect(clippy::too_many_arguments, reason = "one cell of a form")]
pub(super) fn param(
    cells: &mut Cells,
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
    let name = cells.name(label);
    cells.setting(ui, (label, &symbol), help, |ui| {
        let unit = fields.unit;
        let field = fields.watch(ui, param, |ui| length(ui, unit, problem, value(config), range_m, &name));
        field.on_hover_text(problem.unwrap_or(help));
        tune_button(ui, config, param, fields);
    });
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
