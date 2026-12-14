//! Reusable form widgets and sub-tab strip shared across 2D electrostatic designer pages
//! (`transmission_line_2d`, `single_ended_via_side_2d`, `via_top_2d`, …).

use egui::Stroke;
use pcb_stackup::{DielectricPreset, LengthUnit};
use visualiser_ui::ui::{self, Tone, icons};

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
/// orange dirty outline, and a flush-right `🔍` goal-seek button.
///
/// Returns `(value_changed, search_clicked)`.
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
    let mut changed = false;
    let mut search_clicked = false;
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized(
                [36.0, 22.0],
                egui::Label::new(egui::RichText::new(symbol).monospace().small().weak()),
            );
            let mut display = unit.from_m(*value_m);
            let lo = unit.from_m(*range_m.start());
            let hi = unit.from_m(*range_m.end());
            let input_w = ui.available_width().max(54.0);
            let resp = with_dirty_outline(ui, is_dirty, |ui| {
                ui.add_sized(
                    [input_w, 22.0],
                    egui::DragValue::new(&mut display)
                        .speed(unit.drag_speed_in_unit())
                        .range(lo..=hi),
                )
            });
            if is_dirty {
                resp.clone()
                    .on_hover_text("Modified since last 2D solve — click Calculate to update");
            }
            if resp.changed() {
                *value_m = unit.to_m(display);
                changed = true;
            }
        },
        |ui| {
            let btn = if is_active_search {
                egui::Button::new(ui::icon_text(icons::ICON_SEARCH, ""))
                    .fill(ui.visuals().selection.bg_fill)
            } else {
                egui::Button::new(ui::icon_text(icons::ICON_SEARCH, ""))
            };
            if ui
                .add_enabled(search_enabled, btn)
                .on_hover_text(format!(
                    "Solve {symbol} for target (analytical reference + 2D weighted binary search)"
                ))
                .clicked()
            {
                search_clicked = true;
            }
        },
    );
    (changed, search_clicked)
}

/// Symbolic dielectric constant row (`ER0`, `ER1`, …) combining a custom numeric input, an
/// inline preset material picker (`▾`), an optional orange dirty outline, and a flush-right `🔍`
/// goal-seek button.
///
/// Returns `(value_changed, search_clicked)`.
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
    let mut changed = false;
    let mut search_clicked = false;
    let mut picked_preset: Option<DielectricPreset> = None;
    let cur_mat_hover = material_name.clone();

    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized(
                [36.0, 22.0],
                egui::Label::new(egui::RichText::new(symbol).monospace().small().weak()),
            );
            let input_w = ui.available_width().max(54.0);
            let hover = if is_dirty {
                format!(
                    "Material: {cur_mat_hover} (modified since last 2D solve — click Calculate)"
                )
            } else {
                format!(
                    "Material: {cur_mat_hover} (drag/type custom εr or pick a preset from ▾)"
                )
            };
            let resp = with_dirty_outline(ui, is_dirty, |ui| {
                ui.add_sized(
                    [input_w, 22.0],
                    egui::DragValue::new(epsilon_r)
                        .speed(0.05)
                        .range(1.0..=20.0),
                )
            })
            .on_hover_text(hover);
            if resp.changed() {
                *material_name = "Custom".to_owned();
                changed = true;
            }
        },
        |ui| {
            let btn = if is_active_search {
                egui::Button::new(icons::ICON_SEARCH).fill(ui.visuals().selection.bg_fill)
            } else {
                egui::Button::new(icons::ICON_SEARCH)
            };
            if ui
                .add_enabled(search_enabled, btn)
                .on_hover_text(format!(
                    "Solve {symbol} for target (analytical reference + 2D weighted binary search)"
                ))
                .clicked()
            {
                search_clicked = true;
            }
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.menu_button(icons::ICON_ARROW_DROP_DOWN, |ui| {
                ui.label(egui::RichText::new("Common PCB Dielectrics").strong().small());
                ui.separator();
                for &p in &DielectricPreset::ALL {
                    let lbl = format!("{} (εr = {:.2})", p.name(), p.epsilon_r());
                    if ui.button(lbl).clicked() {
                        picked_preset = Some(p);
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text(format!("Select dielectric preset (current: {cur_mat_hover})"));
        },
    );

    if let Some(p) = picked_preset {
        *epsilon_r = p.epsilon_r();
        *material_name = p.name().to_owned();
        changed = true;
    }

    (changed, search_clicked)
}
