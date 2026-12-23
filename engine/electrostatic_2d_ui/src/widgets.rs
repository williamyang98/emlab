//! Reusable form widgets and sub-tab strip shared across 2D electrostatic designer pages
//! (`transmission_line_2d`, `via_25d`, …).

use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{self, Tone};

/// The strip that switches between the tabs of a page (e.g. `Calculator | Parameter Search (N)`), from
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

/// Symbolic parameter input row for length dimensions with `egui::Sides` alignment, an optional
/// orange dirty outline, and a flush-right square `🔍` goal-seek button.
///
/// Delegates to [`pcb_stackup::ui::param_length_row`].
#[allow(clippy::too_many_arguments)]
pub fn param_length_row(
    ui: &mut egui::Ui,
    symbol: &str,
    value_m: &mut f64,
    unit: LengthUnit,
    range_m: std::ops::RangeInclusive<f64>,
    is_active_search: bool,
    search_enabled: bool,
    is_dirty: bool,
) -> (bool, bool) {
    let dirty_color = is_dirty.then(|| Tone::Warn.in_ui(ui));
    pcb_stackup::ui::param_length_row(
        ui,
        symbol,
        value_m,
        unit,
        range_m,
        is_active_search,
        search_enabled,
        dirty_color,
    )
}

/// Symbolic dielectric constant row (`ER0`, `ER1`, …) combining a custom numeric input, a square
/// preset material picker (`▾`), an optional orange dirty outline, and a flush-right square `🔍`
/// goal-seek button.
///
/// Delegates to [`pcb_stackup::ui::param_dielectric_er_row`].
#[allow(clippy::too_many_arguments)]
pub fn param_dielectric_er_row(
    ui: &mut egui::Ui,
    symbol: &str,
    epsilon_r: &mut f32,
    material_name: &mut String,
    is_active_search: bool,
    search_enabled: bool,
    is_dirty: bool,
) -> (bool, bool) {
    let dirty_color = is_dirty.then(|| Tone::Warn.in_ui(ui));
    pcb_stackup::ui::param_dielectric_er_row(
        ui,
        symbol,
        epsilon_r,
        material_name,
        is_active_search,
        search_enabled,
        dirty_color,
    )
}
