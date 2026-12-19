//! Picking the feed layers, the drill span, backdrilling and non-functional pads, the ground
//! pour, the return via ring and the via fence.

use egui::RichText;
use pcb_stackup::{CopperContent, LengthUnit};
use visualiser_ui::ui;

use super::cards::watch_edit;
use crate::{
    Backdrill, BoardSide, FenceMeshing, FencePitch, ReturnViaRing, RingAngles, StitchingFence,
    ViaConfig, ViaShape, ViaSpan, preview3d::Editing,
};

/// `L4 · Inner Signal` for copper layer `ordinal`, numbered by its row in the stackup.
pub(super) fn layer_name(config: &ViaConfig, ordinal: usize) -> String {
    match config.copper_idx(ordinal) {
        Some(i) => format!("L{i} · {}", config.stackup.layers[i].name),
        None => "—".to_owned(),
    }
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
    changed
}

/// The ground pour on the signal layers and its clearances. Returns `true` when any changed.
pub(super) fn ground_pour_ui(
    ui: &mut egui::Ui,
    config: &mut ViaConfig,
    unit: LengthUnit,
    editing: &mut Option<Editing>,
) -> bool {
    let mut changed = false;
    // Where the preview shows the gaps.
    let gap_layer = config.poured_feed().map_or(0, |(_, layer)| layer);
    // Which layers are poured is the stackup's to say ("Sig + GND"); these set it for the feeds,
    // or for every signal layer.
    let feeds: Vec<usize> = [config.entry_signal_idx(), config.exit_signal_idx()].into_iter().flatten().collect();
    let signals = config.stackup.signal_layer_indices();
    let pour_layers = |config: &mut ViaConfig, layers: &[usize], on: bool| {
        let content = if on { CopperContent::SIGNAL_AND_GROUND } else { CopperContent::SIGNAL };
        let mut active = None;
        for &i in layers {
            config.stackup.set_copper_content(i, content, &mut active);
        }
    };
    let poured_now = config.pour_layer_indices();
    let mut poured = !poured_now.is_empty();
    if ui::checkbox(ui, &mut poured, "Ground pour on signal layers")
        .on_hover_text(
            "Flood the entry and exit layers with ground copper, cleared round the traces and \
             pads (grounded coplanar): \"Sig + GND\" in the stackup. Return vias and the \
             stitching fence tie it to the other ground. An auto trace width is solved in 2D \
             with the pour as coplanar ground.",
        )
        .changed()
    {
        pour_layers(config, if poured { &feeds } else { &signals }, poured);
        changed = true;
    }
    let mut every = poured && signals.iter().all(|i| poured_now.contains(i));
    let mut every_changed = false;
    if poured {
        let pour = &mut config.pour;
        watch_edit(ui, editing, Editing::PourGap { layer: gap_layer }, |ui| {
            ui::setting_row(ui, "Pour gap", "Clearance from the trace edges to the pour", |ui| {
                let r = length_drag(ui, &mut pour.trace_gap_m, unit, 0.05e-3..=3.0e-3);
                changed |= r.changed();
                r
            })
        });
        watch_edit(ui, editing, Editing::PadGap { layer: gap_layer }, |ui| {
            ui::setting_row(ui, "Pad gap", "Clearance from the pad edge to the pour", |ui| {
                let r = length_drag(ui, &mut pour.pad_gap_m, unit, 0.05e-3..=3.0e-3);
                changed |= r.changed();
                r
            })
        });
        every_changed = ui::checkbox(ui, &mut every, "Pour every signal layer")
            .on_hover_text("Also pour the signal layers that carry no feed trace")
            .changed();
    }
    if every_changed {
        // Every signal layer, or back to the feeds alone.
        let others: Vec<usize> = signals.iter().copied().filter(|i| !feeds.contains(i)).collect();
        pour_layers(config, if every { &signals } else { &others }, every);
        changed = true;
    }
    changed
}

/// The fence of ground vias along the pour's edges. Returns `true` when any changed.
pub(super) fn via_fence_ui(ui: &mut egui::Ui, config: &mut ViaConfig, unit: LengthUnit) -> bool {
    if config.pour_layer_indices().is_empty() {
        ui.label(RichText::new("Via fence").strong());
        ui.label(RichText::new("Needs the ground pour on the signal layers.").weak());
        return false;
    }
    let mut changed = false;
    let pour = &mut config.pour;
    let mut fenced = pour.fence.is_some();
    if ui::checkbox(ui, &mut fenced, RichText::new("Via fence").strong())
        .on_hover_text(
            "Rows of ground vias along the pour's edges beside the traces, tying it to the \
             planes. They are snapped onto the grid the board already needs, so they cost no \
             extra cells; each comes out at least one cell across.",
        )
        .changed()
    {
        pour.fence = fenced.then(StitchingFence::default);
        changed = true;
    }
    if let Some(fence) = &mut pour.fence {
        let mut by_wavelength = matches!(fence.pitch, FencePitch::PerWavelength { .. });
        ui::setting_row(
            ui,
            "Pitch",
            "λ/k sets the spacing from the highest frequency the fence must hold; fixed sets \
             it directly",
            |ui| {
                egui::ComboBox::from_id_salt("via_3d:fence_pitch_mode")
                    .width(ui.available_width().min(180.0))
                    .selected_text(if by_wavelength { "λ / k" } else { "fixed" })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut by_wavelength, true, "λ / k");
                        ui.selectable_value(&mut by_wavelength, false, "fixed");
                    })
                    .response
            },
        );
        match (by_wavelength, fence.pitch) {
            (true, FencePitch::Fixed(_)) => {
                fence.pitch = StitchingFence::default().pitch;
                changed = true;
            }
            (false, FencePitch::PerWavelength { .. }) => {
                fence.pitch = FencePitch::Fixed(1.0e-3);
                changed = true;
            }
            _ => {}
        }
        match &mut fence.pitch {
            FencePitch::Fixed(p) => {
                ui::setting_row(ui, "Spacing", "Centre-to-centre spacing along a row", |ui| {
                    let r = length_drag(ui, p, unit, 0.1e-3..=10.0e-3);
                    changed |= r.changed();
                    r
                });
            }
            FencePitch::PerWavelength {
                per_wavelength,
                freq_hz,
            } => {
                let presets = [
                    (FencePitch::RF_PER_WAVELENGTH, "RF (λ/20)"),
                    (FencePitch::EMI_PER_WAVELENGTH, "EMI / edge (λ/10)"),
                ];
                let name = presets
                    .iter()
                    .find(|(k, _)| (*k - *per_wavelength).abs() < 1e-9)
                    .map_or("custom", |(_, n)| n);
                ui::setting_row(
                    ui,
                    "Fence type",
                    "λ/20 keeps an RF pour from resonating; λ/8 to λ/10 is usual for edge and \
                     EMI fencing",
                    |ui| {
                        egui::ComboBox::from_id_salt("via_3d:fence_k")
                            .width(ui.available_width().min(180.0))
                            .selected_text(name)
                            .show_ui(ui, |ui| {
                                for (k, n) in presets {
                                    changed |=
                                        ui.selectable_value(per_wavelength, k, n).changed();
                                }
                            })
                            .response
                    },
                );
                ui::setting_row(ui, "k", "Vias per wavelength: the pitch is at most λ/k", |ui| {
                    let r = ui.add(
                        egui::DragValue::new(per_wavelength).range(2.0..=50.0).speed(0.1),
                    );
                    changed |= r.changed();
                    r
                });
                ui::setting_row(
                    ui,
                    "Frequency",
                    "Highest frequency the fence must hold; λ is worked out in the most \
                     permittive dielectric the fence passes",
                    |ui| {
                        let mut ghz = *freq_hz * 1e-9;
                        let r = ui.add(
                            egui::DragValue::new(&mut ghz)
                                .range(0.1..=200.0)
                                .speed(0.1)
                                .suffix(" GHz"),
                        );
                        if r.changed() {
                            *freq_hz = ghz * 1e9;
                            changed = true;
                        }
                        r
                    },
                );
            }
        }
        ui::setting_row(
            ui,
            "Meshing",
            "Exact keeps the vias evenly spaced, adding a few grid lines per via. Snapped \
             puts them on grid lines the board already has: no extra cells, but the spacing \
             is only as even as the grid.",
            |ui| {
                egui::ComboBox::from_id_salt("via_3d:fence_meshing")
                    .width(ui.available_width().min(180.0))
                    .selected_text(match fence.meshing {
                        FenceMeshing::Exact => "exact",
                        FenceMeshing::Snapped => "snapped to grid",
                    })
                    .show_ui(ui, |ui| {
                        changed |= ui
                            .selectable_value(&mut fence.meshing, FenceMeshing::Exact, "exact")
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut fence.meshing,
                                FenceMeshing::Snapped,
                                "snapped to grid",
                            )
                            .changed();
                    })
                    .response
            },
        );
        ui::setting_row(
            ui,
            "Edge offset",
            "Copper left between the pour's edge and a fence via",
            |ui| {
                let r = length_drag(ui, &mut fence.edge_offset_m, unit, 0.0..=2.0e-3);
                changed |= r.changed();
                r
            },
        );
        ui::setting_row(ui, "Via radius", "Drill radius (a square's equivalent)", |ui| {
            let r = length_drag(ui, &mut fence.via.radius_m, unit, 0.05e-3..=0.5e-3);
            changed |= r.changed();
            r
        });
        ui::setting_row(ui, "Shape", "Square vias line up with the grid", |ui| {
            let before = fence.via.shape;
            let r = egui::ComboBox::from_id_salt("via_3d:fence_shape")
                .width(ui.available_width().min(180.0))
                .selected_text(match fence.via.shape {
                    ViaShape::Round => "round",
                    ViaShape::Square => "square",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut fence.via.shape, ViaShape::Round, "round");
                    ui.selectable_value(&mut fence.via.shape, ViaShape::Square, "square");
                })
                .response;
            changed |= before != fence.via.shape;
            r
        });
    }
    // The pitch the fence came out at, or why it can't be laid out.
    if config.fence().is_some() {
        let text = match config.fence_layout() {
            Ok(Some(layout)) => {
                let n = layout.vias().count();
                RichText::new(format!(
                    "pitch {} (εr {:.2}) · {n} vias",
                    unit.format(layout.pitch_m),
                    layout.epsilon_r
                ))
                .weak()
            }
            Ok(None) => RichText::new(""),
            Err(e) => RichText::new(e).color(ui.visuals().warn_fg_color),
        };
        ui.label(text);
    }
    changed
}

/// `0, 45, 90` for the given angles in degrees.
fn format_angles(deg: &[f64]) -> String {
    deg.iter()
        .map(|a| format!("{}", (a * 10.0).round() / 10.0))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Turns the return via ring on or off. Returns `true` when it changed.
pub(super) fn return_vias_toggle_ui(ui: &mut egui::Ui, config: &mut ViaConfig) -> bool {
    let mut on = config.return_vias.is_some();
    let toggled = ui::checkbox(ui, &mut on, RichText::new("Return vias").strong())
        .on_hover_text(
            "Ground vias on a ring round the signal via, carrying its return current between the \
             planes. Through-hole vias are placed on the arcs clear of the traces, pads and pour \
             gaps.",
        )
        .changed();
    if toggled {
        config.return_vias = on.then(ReturnViaRing::default);
    }
    toggled
}

/// The return vias' placement, shape and drill span, when there are any. Returns `true` when any
/// changed.
pub(super) fn return_vias_ui(ui: &mut egui::Ui, config: &mut ViaConfig) -> bool {
    let mut changed = false;
    let n_copper = config.copper_indices().len();
    let is_diff = config.is_differential();
    let snapshot = config.clone();
    let Some(ring) = &mut config.return_vias else {
        return changed;
    };

    let mut manual = matches!(ring.angles, RingAngles::Explicit(_));
    ui::setting_row(
        ui,
        "Placement",
        "Auto spreads the vias evenly over the free arcs of the ring. Manual keeps each via \
         where you drag it in the 3D preview.",
        |ui| {
            egui::ComboBox::from_id_salt("via_3d:ring_placement")
                .width(ui.available_width().min(180.0))
                .selected_text(if manual { "manual" } else { "auto" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut manual, false, "auto");
                    ui.selectable_value(&mut manual, true, "manual");
                })
                .response
        },
    );
    let placed = snapshot.return_via_angles_deg();
    match (manual, &ring.angles) {
        (true, RingAngles::Auto { .. }) => {
            ring.angles = RingAngles::Explicit(placed.clone().unwrap_or_else(|_| vec![90.0, 270.0]));
            changed = true;
        }
        (false, RingAngles::Explicit(deg)) => {
            ring.angles = RingAngles::Auto {
                count: deg.len().max(1),
            };
            changed = true;
        }
        _ => {}
    }
    match &mut ring.angles {
        RingAngles::Auto { count } => {
            ui::setting_row(
                ui,
                "Count",
                if is_diff { "Vias round each barrel" } else { "Vias in the ring" },
                |ui| {
                    let r = ui.add(egui::DragValue::new(count).range(1..=16));
                    changed |= r.changed();
                    r
                },
            );
        }
        RingAngles::Explicit(_) => {
            ui.label(
                egui::RichText::new(
                    "Drag the vias round the ring in the 3D preview. Switch to auto to change \
                     the count.",
                )
                .weak(),
            );
        }
    }
    if !is_diff {
        changed |= ui::checkbox(ui, &mut ring.mirror, "Mirror about the traces")
            .on_hover_text(
                "Keep the ring symmetric about the trace axis: auto placement mirrors the vias, \
                 and dragging one moves its mirror image too",
            )
            .changed();
    }

    ui::setting_row(
        ui,
        "Shape",
        "A square via of the same equivalent radius meshes without staircasing",
        |ui| {
            let before = ring.via.shape;
            let r = egui::ComboBox::from_id_salt("via_3d:ring_shape")
                .width(ui.available_width().min(180.0))
                .selected_text(match ring.via.shape {
                    ViaShape::Round => "round",
                    ViaShape::Square => "square",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut ring.via.shape, ViaShape::Round, "round");
                    ui.selectable_value(&mut ring.via.shape, ViaShape::Square, "square");
                })
                .response;
            changed |= before != ring.via.shape;
            r
        },
    );

    let mut custom = matches!(ring.via.span, ViaSpan::Layers { .. });
    ui::setting_row(
        ui,
        "Drill",
        "Through-hole return vias must stay clear of the traces; buried ones only of the planes' \
         antipads",
        |ui| {
            egui::ComboBox::from_id_salt("via_3d:ring_drill")
                .width(ui.available_width().min(180.0))
                .selected_text(if custom { "custom span" } else { "through-hole" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut custom, false, "through-hole");
                    ui.selectable_value(&mut custom, true, "custom span");
                })
                .response
        },
    );
    match (custom, ring.via.span) {
        (true, ViaSpan::Through) => {
            ring.via.span = ViaSpan::Layers {
                top: 0,
                bottom: n_copper.saturating_sub(1),
            };
            changed = true;
        }
        (false, ViaSpan::Layers { .. }) => {
            ring.via.span = ViaSpan::Through;
            changed = true;
        }
        _ => {}
    }
    if let ViaSpan::Layers { top, bottom } = ring.via.span {
        let (mut top, mut bottom) = (top, bottom);
        let top_options: Vec<usize> = (0..n_copper.saturating_sub(1)).collect();
        let bottom_options: Vec<usize> = (top + 1..n_copper).collect();
        ui::setting_row(ui, "From", "Copper layer the return vias start on", |ui| {
            layer_combo(ui, "via_3d:ring_top", &snapshot, &mut top, &top_options)
        });
        ui::setting_row(ui, "To", "Copper layer the return vias stop on", |ui| {
            layer_combo(ui, "via_3d:ring_bottom", &snapshot, &mut bottom, &bottom_options)
        });
        let bottom = bottom.max(top + 1).min(n_copper.saturating_sub(1));
        if (ViaSpan::Layers { top, bottom }) != ring.via.span {
            ring.via.span = ViaSpan::Layers { top, bottom };
            changed = true;
        }
    }

    match placed {
        Ok(deg) => {
            let what = if is_diff { "round + at" } else { "at" };
            ui.label(egui::RichText::new(format!("{what} {}°", format_angles(&deg))).weak());
        }
        Err(e) => {
            ui.label(egui::RichText::new(e).color(ui.visuals().warn_fg_color));
        }
    }
    changed
}
