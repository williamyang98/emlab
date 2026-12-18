//! Picking the feed layers, the drill span, backdrilling, non-functional pads and the ground
//! pour.

use pcb_stackup::LengthUnit;
use visualiser_ui::ui;

use crate::{Backdrill, BoardSide, CoplanarPour, ViaConfig, ViaSpan};

/// `L3 · L3 Inner Signal` for copper layer `ordinal`.
fn layer_name(config: &ViaConfig, ordinal: usize) -> String {
    let name = config
        .copper_idx(ordinal)
        .map_or("", |i| config.stackup.layers[i].name.as_str());
    format!("L{} · {name}", ordinal + 1)
}

/// A combo box over copper ordinals `options`, writing the pick into `value`.
fn layer_combo(
    ui: &mut egui::Ui,
    id: &str,
    config: &ViaConfig,
    value: &mut usize,
    options: &[usize],
) -> egui::Response {
    egui::ComboBox::from_id_salt(id)
        .width(ui.available_width().min(180.0))
        .selected_text(layer_name(config, *value))
        .show_ui(ui, |ui| {
            for &o in options {
                ui.selectable_value(value, o, layer_name(config, o));
            }
        })
        .response
}

/// A length drag value, in `unit`, over `range_m`.
fn length_drag(
    ui: &mut egui::Ui,
    value_m: &mut f64,
    unit: LengthUnit,
    range_m: std::ops::RangeInclusive<f64>,
) -> egui::Response {
    let mut d = unit.from_m(*value_m);
    let response = ui
        .add(
            egui::DragValue::new(&mut d)
                .speed(unit.drag_speed_in_unit())
                .range(unit.from_m(*range_m.start())..=unit.from_m(*range_m.end()))
                .suffix(format!(" {}", unit.label())),
        );
    if response.changed() {
        *value_m = unit.to_m(d);
    }
    response
}

/// The via's layer settings. Returns `true` when any changed.
pub(super) fn via_layers_ui(ui: &mut egui::Ui, config: &mut ViaConfig, unit: LengthUnit) -> bool {
    let copper = config.copper_indices();
    let signals: Vec<usize> = (0..copper.len())
        .filter(|&o| config.stackup.layers[copper[o]].is_signal())
        .collect();
    if signals.len() < 2 {
        ui.label(egui::RichText::new("The via needs two signal layers.").weak());
        return false;
    }
    let mut changed = false;
    let snapshot = config.clone();

    ui.label(egui::RichText::new("Via Layers").strong());
    let entry_options: Vec<usize> = signals[..signals.len() - 1].to_vec();
    let mut entry = config.entry_layer;
    ui::setting_row(ui, "Entry", "Signal layer of the entry trace and port 1", |ui| {
        layer_combo(ui, "via_3d:entry_layer", &snapshot, &mut entry, &entry_options)
    });
    if entry != config.entry_layer {
        config.entry_layer = entry;
        config.fit_layers_to_stackup();
        changed = true;
    }

    let exit_options: Vec<usize> = signals
        .iter()
        .copied()
        .filter(|&o| o > config.entry_layer)
        .collect();
    let mut exit = config.exit_layer;
    ui::setting_row(ui, "Exit", "Signal layer of the exit trace and port 2", |ui| {
        layer_combo(ui, "via_3d:exit_layer", &snapshot, &mut exit, &exit_options)
    });
    if exit != config.exit_layer {
        config.exit_layer = exit;
        config.fit_layers_to_stackup();
        changed = true;
    }

    // Drill span: through-hole, or between chosen copper layers.
    let mut custom = matches!(config.drill, ViaSpan::Layers { .. });
    ui::setting_row(
        ui,
        "Drill",
        "Through-hole is the cheapest. A custom span makes a blind or buried via.",
        |ui| {
            let r = egui::ComboBox::from_id_salt("via_3d:drill")
                .width(ui.available_width().min(180.0))
                .selected_text(config.via_kind().label())
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut custom, false, "through-hole");
                    ui.selectable_value(&mut custom, true, "custom span");
                });
            r.response
        },
    );
    match (custom, config.drill) {
        (true, ViaSpan::Through) => {
            config.drill = ViaSpan::Layers {
                top: config.entry_layer,
                bottom: config.exit_layer,
            };
            changed = true;
        }
        (false, ViaSpan::Layers { .. }) => {
            config.drill = ViaSpan::Through;
            changed = true;
        }
        _ => {}
    }
    if let ViaSpan::Layers { top, bottom } = config.drill {
        let snapshot = config.clone();
        let (mut top, mut bottom) = (top, bottom);
        let top_options: Vec<usize> = (0..=config.entry_layer).collect();
        let bottom_options: Vec<usize> = (config.exit_layer..copper.len()).collect();
        ui::setting_row(ui, "From", "Copper layer the drill starts on", |ui| {
            layer_combo(ui, "via_3d:drill_top", &snapshot, &mut top, &top_options)
        });
        ui::setting_row(ui, "To", "Copper layer the drill stops on", |ui| {
            layer_combo(ui, "via_3d:drill_bottom", &snapshot, &mut bottom, &bottom_options)
        });
        if (ViaSpan::Layers { top, bottom }) != config.drill {
            config.drill = ViaSpan::Layers { top, bottom };
            changed = true;
        }
    }

    // Backdrilling, offered on a side only while the drill leaves a stub there.
    let raw_stub = |config: &ViaConfig, side: BoardSide| {
        let mut probe = config.clone();
        probe.backdrill_top = None;
        probe.backdrill_bottom = None;
        probe
            .stubs()
            .into_iter()
            .find(|s| s.side == side)
            .map(|s| s.length_m)
    };
    for side in [BoardSide::Top, BoardSide::Bottom] {
        let stub = raw_stub(config, side);
        let slot = match side {
            BoardSide::Top => &mut config.backdrill_top,
            BoardSide::Bottom => &mut config.backdrill_bottom,
        };
        let Some(stub) = stub else {
            if slot.take().is_some() {
                changed = true;
            }
            continue;
        };
        let mut on = slot.is_some();
        if ui::checkbox(ui, &mut on, format!("Backdrill from {}", side.label()))
            .on_hover_text(format!(
                "Drill out the {} stub ({}), leaving a short residual",
                side.label(),
                unit.format(stub)
            ))
            .changed()
        {
            *slot = on.then(|| Backdrill {
                residual_stub_m: Backdrill::default().residual_stub_m.min(0.5 * stub),
                ..Backdrill::default()
            });
            changed = true;
        }
        if let Some(bd) = slot {
            ui::setting_row(ui, "Residual stub", "Barrel the fab leaves past the layer", |ui| {
                let r = length_drag(ui, &mut bd.residual_stub_m, unit, 0.0..=0.99 * stub);
                changed |= r.changed();
                r
            });
            ui::setting_row(
                ui,
                "Oversize",
                "How much wider the backdrill is than the plated hole, on the diameter",
                |ui| {
                    let r = length_drag(ui, &mut bd.diameter_oversize_m, unit, 0.0..=1.0e-3);
                    changed |= r.changed();
                    r
                },
            );
        }
    }

    if ui::checkbox(ui, &mut config.non_functional_pads, "Non-functional pads")
        .on_hover_text(
            "Keep pads on the signal layers the via passes without connecting. They add \
             capacitance along the barrel; many fabs remove them.",
        )
        .changed()
    {
        changed = true;
    }

    // Ground pour on the signal layers.
    ui.add_space(6.0);
    let mut poured = config.pour.is_some();
    if ui::checkbox(ui, &mut poured, "Ground pour on signal layers")
        .on_hover_text(
            "Flood the entry and exit layers with ground copper, cleared round the traces and \
             pads (grounded coplanar). It is not tied to the planes yet, and an auto trace \
             width does not account for it.",
        )
        .changed()
    {
        config.pour = poured.then(CoplanarPour::default);
        changed = true;
    }
    if let Some(pour) = &mut config.pour {
        ui::setting_row(ui, "Trace gap", "Clearance from the trace edges to the pour", |ui| {
            let r = length_drag(ui, &mut pour.trace_gap_m, unit, 0.05e-3..=3.0e-3);
            changed |= r.changed();
            r
        });
        ui::setting_row(ui, "Pad gap", "Clearance from the pad edge to the pour", |ui| {
            let r = length_drag(ui, &mut pour.pad_gap_m, unit, 0.05e-3..=3.0e-3);
            changed |= r.changed();
            r
        });
        changed |= ui::checkbox(ui, &mut pour.all_signal_layers, "Pour every signal layer")
            .on_hover_text("Also pour the signal layers that carry no feed trace")
            .changed();
    }
    changed
}
