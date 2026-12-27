//! The strip of tabs that pages share.

use visualiser_ui::ui;

/// The strip that switches between the tabs of a page (e.g. `Calculator | Curves`), from
/// edge to edge. Give the area around it no padding: below the strip, a tab has either panels, which reach
/// the edges too, or [`ui::padded`] contents.
pub fn sub_tab_bar<T: Copy + PartialEq>(ui: &mut egui::Ui, active: &mut T, tabs: &[(T, &str)]) {
    ui::page_tabs(ui, |ui| {
        for &(id, label) in tabs {
            if ui::tab(ui, *active == id, label).clicked() {
                *active = id;
            }
        }
    });
}
