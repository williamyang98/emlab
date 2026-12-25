//! Reusable Calculator UI widgets (parameters panel, via panel, layer controls, trace width
//! controls, and annotated TDR plot) shared by `via_25d` and `via_3d`.

pub mod designer;
pub mod geometry;
pub mod layers;
pub mod measurements;
pub mod panels;
mod search;
pub mod tdr_view;

use pcb_stackup::LengthUnit;
use visualiser_ui::ui;

use crate::{FeedEnd, TraceWidth, ViaConfig, ViaReading, preview3d::Editing};

pub fn readout_rows_ui(ui: &mut egui::Ui, rows: &[(String, String)], estimate: bool) {
    for (label, value) in rows {
        egui::Sides::new().show(
            ui,
            |ui| {
                let text = egui::RichText::new(label);
                let response = ui.label(if estimate { text.weak() } else { text.strong() });
                if label == ViaReading::TDR_RANGE {
                    response.on_hover_text(
                        "Lowest and highest impedance between the ports, traces included. Leaves out the \
                         spikes at the ports themselves.",
                    );
                }
            },
            |ui| {
                let value = egui::RichText::new(value);
                ui.label(if estimate { value.weak() } else { value });
            },
        );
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

/// How the exit trace's width is chosen, as its dropdown shows it: without a setting of its own it is
/// solved for the same target as an automatic entry trace, or has a fixed one's width.
pub fn exit_width_mode(config: &ViaConfig) -> TraceWidth {
    match (config.exit_trace_width, config.trace_width) {
        (Some(width), _) => width,
        (None, auto @ TraceWidth::AutoTargetOhms(_)) => auto,
        (None, _) => TraceWidth::SameAsEntry,
    }
}

/// The widths of the port 1 and port 2 traces: the entry's automatic or fixed, and the exit's the
/// same as the entry's, automatic or fixed.
pub fn trace_widths_ui(
    ui: &mut egui::Ui,
    config: &mut ViaConfig,
    unit: LengthUnit,
    editing: &mut Option<Editing>,
) {
    const AUTO_HINT: &str = "Solve the width for the target impedance on this trace's layer";
    ui.label(egui::RichText::new(format!("Trace Width ({})", unit.label())).strong());
    let entry_symbol = config.trace_width_symbol(FeedEnd::Entry);
    let same = format!("Same as {entry_symbol}");
    let same_hint = format!("{entry_symbol}'s width, whatever impedance that gives here");
    for end in FeedEnd::ALL {
        let width_m = config.trace_width_at(end).unwrap_or(0.75e-3);
        let auto = TraceWidth::AutoTargetOhms(config.port_ohms);
        let (before, layer) = match end {
            FeedEnd::Entry => (config.trace_width, config.entry_layer),
            FeedEnd::Exit => (exit_width_mode(config), config.exit_layer),
        };
        // Shared by both sides of the row.
        let setting = std::cell::Cell::new(before);
        let what = Editing::TraceWidth {
            layer: config.copper_idx(layer).unwrap_or(0),
        };
        panels::watch_edit(ui, editing, what, |ui| {
            egui::Sides::new().shrink_left().show(
                ui,
                |ui| {
                    let symbol = egui::RichText::new(config.trace_width_symbol(end)).weak();
                    ui.add_sized([36.0, 24.0], egui::Label::new(symbol))
                        .on_hover_text(format!(
                            "Port {} trace, on {}",
                            end.port(),
                            layers::layer_name(config, layer)
                        ));
                    let size = [ui.available_width().max(54.0), 24.0];
                    let mut value = unit.from_m(width_m);
                    if matches!(before, TraceWidth::FixedM(_)) {
                        let field = egui::DragValue::new(&mut value)
                            .speed(unit.drag_speed_in_unit())
                            .range(unit.from_m(0.05e-3)..=unit.from_m(4.0e-3));
                        if ui.add_sized(size, field).changed() {
                            setting.set(TraceWidth::FixedM(unit.to_m(value)));
                        }
                    } else {
                        ui.add_sized(size, egui::Label::new(unit.format(width_m)));
                    }
                },
                |ui| match end {
                    FeedEnd::Entry => {
                        let mut is_auto = matches!(before, TraceWidth::AutoTargetOhms(_));
                        if ui::checkbox(ui, &mut is_auto, "Auto")
                            .on_hover_text(AUTO_HINT)
                            .changed()
                        {
                            setting.set(if is_auto {
                                auto
                            } else {
                                TraceWidth::FixedM(width_m)
                            });
                        }
                    }
                    FeedEnd::Exit => {
                        let modes = [
                            (TraceWidth::SameAsEntry, same.as_str(), same_hint.as_str()),
                            (auto, "Auto", AUTO_HINT),
                            (TraceWidth::FixedM(width_m), "Custom", "Set the width yourself"),
                        ];
                        let is = |mode: &TraceWidth| {
                            std::mem::discriminant(mode) == std::mem::discriminant(&before)
                        };
                        let shown = modes.iter().find(|(mode, ..)| is(mode)).map_or("", |m| m.1);
                        // Leaves room for the symbol and the width in a narrow column.
                        let combo_w = (ui.available_width() - 110.0).clamp(56.0, 110.0);
                        egui::ComboBox::from_id_salt("via_design:exit_trace_width")
                            .width(combo_w)
                            .truncate()
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                for (mode, label, hint) in &modes {
                                    let item =
                                        ui.selectable_label(is(mode), *label).on_hover_text(*hint);
                                    if item.clicked() && !is(mode) {
                                        setting.set(*mode);
                                    }
                                }
                            });
                    }
                },
            );
        });
        ui.add_space(3.0);
        if setting.get() != before {
            match end {
                FeedEnd::Entry => {
                    // The exit keeps the choice its dropdown shows.
                    config.exit_trace_width = Some(exit_width_mode(config));
                    config.trace_width = setting.get();
                }
                FeedEnd::Exit => config.exit_trace_width = Some(setting.get()),
            }
        }
    }
}

/// Thickness of copper layer `n` (`0` = L1), in µm whatever the page's unit.
pub fn copper_thickness_row(ui: &mut egui::Ui, layer: usize, name: &str, thickness_m: &mut f64) {
    const UNIT: LengthUnit = LengthUnit::Um;
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            let symbol = egui::RichText::new(format!("T{layer}")).weak();
            ui.add_sized([36.0, 24.0], egui::Label::new(symbol))
                .on_hover_text(name);
            let mut value = UNIT.from_m(*thickness_m);
            let input_w = ui.available_width().max(54.0);
            let field = egui::DragValue::new(&mut value)
                .speed(0.5)
                .range(0.0..=210.0);
            if ui.add_sized([input_w, 24.0], field).changed() {
                *thickness_m = UNIT.to_m(value);
            }
        },
        |_| {},
    );
}

pub fn param_dielectric_er_row(
    ui: &mut egui::Ui,
    symbol: &str,
    epsilon_r: &mut f32,
    material_name: &mut String,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    pcb_stackup::ui::param_dielectric_er_row(
        ui,
        symbol,
        epsilon_r,
        material_name,
        is_active_search,
        search_enabled,
        None,
    )
}
