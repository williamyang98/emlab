//! Reusable form widgets and sub-tab strip shared across 2D electrostatic designer pages
//! (`transmission_line_2d`, `single_ended_via_side_2d`, `via_top_2d`, …).

use egui::Stroke;
use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{self, Tone};

/// Renders a compact horizontal sub-tab strip (e.g. `Calculator | Parameter Search (N)`)
/// styled consistently with `visualiser_ui`'s top bar.
pub fn sub_tab_bar<T: Copy + PartialEq>(ui: &mut egui::Ui, active: &mut T, tabs: &[(T, &str)]) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for &(id, label) in tabs {
            if ui::tab(ui, *active == id, label).clicked() {
                *active = id;
            }
        }
    });
    ui.separator();
    ui.add_space(4.0);
}

/// Runs `add_contents` in a child scope where input widget borders are highlighted with the
/// warning (amber/orange) stroke when `is_dirty` is `true`, signalling that the solver has not
/// yet been re-run for this parameter value.
pub fn with_dirty_outline<R>(
    ui: &mut egui::Ui,
    is_dirty: bool,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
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
