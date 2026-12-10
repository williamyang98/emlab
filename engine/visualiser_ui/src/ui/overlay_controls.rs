//! Setup-overlay visibility controls.

use egui::Ui;

use crate::overlays::OverlayVisibility;

/// Per-element overlay table with highlight-on-click (probes, sources, PEC, lumped RLC).
pub use crate::overlays::render_overlays_widget as overlay_inspector;

/// "Overlays" menu-bar entry toggling each overlay category.
pub fn overlay_menu(ui: &mut Ui, vis: &mut OverlayVisibility) {
    ui.menu_button("Overlays", |ui| {
        ui.checkbox(&mut vis.probes, "Field Probes");
        ui.checkbox(&mut vis.sources, "Current Sources");
        ui.checkbox(&mut vis.pec_sheets, "PEC Sheets");
        ui.checkbox(&mut vis.lumped_elements, "Lumped RLC");
        ui.checkbox(&mut vis.pml_bounds, "CPML Inner Bounds");
        ui.separator();
        ui.checkbox(&mut vis.labels, "Overlay Labels");
    });
}
