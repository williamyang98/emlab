//! Reusable Calculator UI widgets (tables of the layers, via panel, layer controls and annotated TDR
//! plot) of the page for vias.

pub mod designer;
pub mod geometry;
pub mod layers;
pub mod measurements;
pub mod panels;
mod search;
mod tables;
pub mod tdr_view;

use pcb_stackup::LengthUnit;

pub fn readout_rows_ui(ui: &mut egui::Ui, rows: &[(String, String)]) {
    for (label, value) in rows {
        egui::Sides::new().show(ui, |ui| ui.strong(label), |ui| ui.label(value));
        ui.add_space(2.0);
    }
}

pub fn param_length_row(
    ui: &mut egui::Ui,
    symbol: &str,
    value_m: &mut f64,
    unit: LengthUnit,
    range_m: std::ops::RangeInclusive<f64>,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    pcb_stackup::ui::param_length_row(
        ui,
        symbol,
        value_m,
        unit,
        range_m,
        is_active_search,
        search_enabled,
        None,
    )
}
