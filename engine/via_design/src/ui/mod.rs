//! Reusable Calculator UI widgets (tables of the layers, via panel, layer controls and annotated TDR
//! plot) of the page for vias.

pub mod designer;
mod diagrams;
mod drawing;
mod form;
pub mod geometry;
mod layers;
pub mod measurements;
pub mod panels;
mod tables;
pub mod tdr_view;

pub fn readout_rows_ui(ui: &mut egui::Ui, rows: &[(String, String)]) {
    for (label, value) in rows {
        egui::Sides::new().show(ui, |ui| ui.strong(label), |ui| ui.label(value));
        ui.add_space(2.0);
    }
}
