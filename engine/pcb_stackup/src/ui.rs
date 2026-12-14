//! Reusable egui widgets for editing and visualising an ordered multi-layer [`PcbStackup`]:
//! - [`stackup_table_ui`]: compact top-to-bottom PCB stackup table editor.
//! - [`stackup_diagram_ui`]: clean 2D schematic cross-section diagram (non-scene CAD visualiser).

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};

use crate::model::{
    COPPER_CONDUCTIVITY_S_M, CopperRole, CopperWeight, DielectricKind, DielectricPreset,
    LengthUnit, PcbStackup, StackupLayer, StackupLayerKind,
};

/// Optional coplanar guard + stitching via schematic details for [`DiagramOverlay`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiagramGuard {
    pub gap_m: f64,
    pub guard_width_m: Option<f64>,
    pub has_stitching_vias: bool,
    pub via_radius_m: f64,
    pub via_inset_m: f64,
}

/// Signal-conductor schematic overlay drawn on top of the active signal layer in
/// [`stackup_diagram_ui`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DiagramOverlay {
    /// Index of the active signal layer in `stackup.layers` (if any).
    pub signal_layer: Option<usize>,
    /// Trace widths in metres (1 for single-ended, 2 for differential pair).
    pub trace_widths_m: Vec<f64>,
    /// Edge-to-edge gap between traces (when `trace_widths_m.len() >= 2`).
    pub pair_gap_m: Option<f64>,
    /// Optional per-trace polarity/mode label (e.g. `"+I"`, `"-I"`, `"0"`).
    pub trace_labels: Vec<String>,
    /// Optional coplanar guard traces / flood and stitching vias on the signal layer.
    pub guard: Option<DiagramGuard>,
    /// Nearest reference plane below `signal_layer` (for stitching via span & callout).
    pub ref_plane_below: Option<usize>,
    /// Nearest reference plane above `signal_layer` (for stripline stitching via span).
    pub ref_plane_above: Option<usize>,
    /// Optional short status/header text (e.g. `"Microstrip • Z0 ≈ 50.1 Ω"`).
    pub subtitle: Option<String>,
}

/// Output from [`stackup_table_ui`].
#[derive(Clone, Copy, Debug, Default)]
pub struct StackupTableResponse {
    /// `true` if any layer property, ordering, or count was modified.
    pub changed: bool,
    /// Updated active signal layer index if layers were inserted, removed, or reordered.
    pub remapped_active_signal: Option<usize>,
}

/// Renders an interactive top-to-bottom PCB stackup table editor.
///
/// `active_signal_layer` is optional (pass `Some(idx)` when a caller tracks a specific active
/// signal layer, so reordering/inserting/deleting layers keeps the index synced).
pub fn stackup_table_ui(
    ui: &mut egui::Ui,
    stackup: &mut PcbStackup,
    unit: LengthUnit,
    selected_layer: &mut Option<usize>,
    active_signal_layer: Option<usize>,
) -> StackupTableResponse {
    let mut resp = StackupTableResponse::default();
    let mut tracked_sig = active_signal_layer;

    // Quick-add & bulk copper weight bar
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("+ Dielectric").clicked() {
            let insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(stackup.layers.len());
            let count = stackup.layers.iter().filter(|l| l.is_dielectric()).count() + 1;
            stackup.layers.insert(
                insert_at,
                StackupLayer::dielectric(
                    format!("Dielectric {count}"),
                    "FR-4",
                    0.4e-3,
                    4.4,
                    DielectricKind::Prepreg,
                ),
            );
            if let Some(sig) = &mut tracked_sig
                && insert_at <= *sig
            {
                *sig += 1;
            }
            *selected_layer = Some(insert_at);
            resp.changed = true;
        }
        if ui.small_button("+ Signal Cu").clicked() {
            let insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(0);
            let cu_num = stackup.layers.iter().filter(|l| l.is_copper()).count() + 1;
            let default_t = stackup
                .layers
                .iter()
                .find(|l| l.is_copper())
                .map_or(0.035e-3, |l| l.thickness_m);
            stackup.layers.insert(
                insert_at,
                StackupLayer::signal(format!("L{cu_num} Signal"), default_t),
            );
            if let Some(sig) = &mut tracked_sig
                && insert_at <= *sig
            {
                *sig += 1;
            }
            *selected_layer = Some(insert_at);
            resp.changed = true;
        }
        if ui.small_button("+ Plane (GND)").clicked() {
            let insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(stackup.layers.len());
            let cu_num = stackup.layers.iter().filter(|l| l.is_copper()).count() + 1;
            let default_t = stackup
                .layers
                .iter()
                .find(|l| l.is_copper())
                .map_or(0.035e-3, |l| l.thickness_m);
            stackup.layers.insert(
                insert_at,
                StackupLayer::plane(format!("L{cu_num} GND"), default_t),
            );
            if let Some(sig) = &mut tracked_sig
                && insert_at <= *sig
            {
                *sig += 1;
            }
            *selected_layer = Some(insert_at);
            resp.changed = true;
        }
        if ui.small_button("+ Mask").clicked() {
            stackup.layers.insert(
                0,
                StackupLayer::dielectric(
                    "Solder Mask",
                    "Solder Mask",
                    0.05e-3,
                    3.5,
                    DielectricKind::SolderMask,
                ),
            );
            if let Some(sig) = &mut tracked_sig {
                *sig += 1;
            }
            *selected_layer = Some(0);
            resp.changed = true;
        }
    });

    ui.add_space(4.0);

    // Ordered layer list (top to bottom)
    let mut pending_move_up: Option<usize> = None;
    let mut pending_move_down: Option<usize> = None;
    let mut pending_delete: Option<usize> = None;
    let layer_count = stackup.layers.len();
    let dark = ui.visuals().dark_mode;

    for idx in 0..layer_count {
        let is_selected = *selected_layer == Some(idx);
        let is_active_sig = tracked_sig == Some(idx);
        let swatch = layer_swatch_color(&stackup.layers[idx].kind, is_active_sig, dark);

        let frame_fill = if is_selected {
            ui.visuals().selection.bg_fill.gamma_multiply(0.35)
        } else if idx % 2 == 1 {
            ui.visuals().faint_bg_color
        } else {
            Color32::TRANSPARENT
        };
        let frame_stroke = if is_selected {
            Stroke::new(1.0, ui.visuals().selection.stroke.color)
        } else {
            Stroke::new(0.5, ui.visuals().widgets.noninteractive.bg_stroke.color)
        };

        egui::Frame::new()
            .fill(frame_fill)
            .stroke(frame_stroke)
            .corner_radius(3.0)
            .inner_margin(egui::Margin::symmetric(6, 4))
            .show(ui, |ui| {
                // Row 1: Swatch, index/name, move/delete buttons
                ui.horizontal(|ui| {
                    let (swatch_rect, swatch_resp) =
                        ui.allocate_exact_size(Vec2::new(10.0, 14.0), Sense::click());
                    ui.painter().rect_filled(swatch_rect, 2.0, swatch);
                    if swatch_resp.clicked() {
                        *selected_layer = Some(idx);
                    }

                    let tag = format!("#{}", idx + 1);
                    if ui
                        .selectable_label(is_selected, egui::RichText::new(tag).monospace().small())
                        .clicked()
                    {
                        *selected_layer = Some(idx);
                    }

                    let name_edit = ui.add(
                        egui::TextEdit::singleline(&mut stackup.layers[idx].name)
                            .desired_width(110.0),
                    );
                    if name_edit.gained_focus() {
                        *selected_layer = Some(idx);
                    }
                    if name_edit.changed() {
                        resp.changed = true;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(layer_count > 1, egui::Button::new("×").small())
                            .on_hover_text("Remove layer")
                            .clicked()
                        {
                            pending_delete = Some(idx);
                        }
                        if ui
                            .add_enabled(idx + 1 < layer_count, egui::Button::new("↓").small())
                            .on_hover_text("Move down")
                            .clicked()
                        {
                            pending_move_down = Some(idx);
                        }
                        if ui
                            .add_enabled(idx > 0, egui::Button::new("↑").small())
                            .on_hover_text("Move up")
                            .clicked()
                        {
                            pending_move_up = Some(idx);
                        }
                    });
                });

                // Row 2: Type/Role, thickness, and dielectric εr or copper weight
                ui.horizontal_wrapped(|ui| {
                    let layer = &mut stackup.layers[idx];
                    match &mut layer.kind {
                        StackupLayerKind::Copper {
                            role,
                            conductivity_s_m: _,
                        } => {
                            egui::ComboBox::from_id_salt(("pcb_stackup_role", idx))
                                .width(84.0)
                                .selected_text(role.label())
                                .show_ui(ui, |ui| {
                                    for &r in &CopperRole::ALL {
                                        if ui.selectable_value(role, r, r.label()).changed() {
                                            resp.changed = true;
                                            *selected_layer = Some(idx);
                                        }
                                    }
                                });

                            let mut val = unit.from_m(layer.thickness_m);
                            let dv = ui.add(
                                egui::DragValue::new(&mut val)
                                    .speed(unit.drag_speed_in_unit() * 0.5)
                                    .range(0.0..=unit.from_m(2.0e-3))
                                    .suffix(format!(" {}", unit.label())),
                            );
                            if dv.changed() {
                                layer.thickness_m = unit.to_m(val).max(0.0);
                                resp.changed = true;
                                *selected_layer = Some(idx);
                            }

                            egui::ComboBox::from_id_salt(("pcb_stackup_cu_wt", idx))
                                .width(66.0)
                                .selected_text(if layer.thickness_m == 0.0 {
                                    "PEC"
                                } else {
                                    "Cu wt"
                                })
                                .show_ui(ui, |ui| {
                                    for &w in &CopperWeight::ALL {
                                        if ui.selectable_label(false, w.label()).clicked() {
                                            layer.thickness_m = w.thickness_m();
                                            resp.changed = true;
                                            *selected_layer = Some(idx);
                                        }
                                    }
                                });
                        }
                        StackupLayerKind::Dielectric {
                            material,
                            epsilon_r,
                            kind,
                        } => {
                            egui::ComboBox::from_id_salt(("pcb_stackup_dkind", idx))
                                .width(78.0)
                                .selected_text(kind.label())
                                .show_ui(ui, |ui| {
                                    for &k in &DielectricKind::ALL {
                                        if ui.selectable_value(kind, k, k.label()).changed() {
                                            resp.changed = true;
                                            *selected_layer = Some(idx);
                                        }
                                    }
                                });

                            let mut val = unit.from_m(layer.thickness_m);
                            let min_val = unit.from_m(0.005e-3);
                            let max_val = unit.from_m(10.0e-3);
                            let dv = ui.add(
                                egui::DragValue::new(&mut val)
                                    .speed(unit.drag_speed_in_unit())
                                    .range(min_val..=max_val)
                                    .suffix(format!(" {}", unit.label())),
                            );
                            if dv.changed() {
                                layer.thickness_m = unit.to_m(val).max(0.005e-3);
                                resp.changed = true;
                                *selected_layer = Some(idx);
                            }

                            ui.label("εr");
                            if ui
                                .add(
                                    egui::DragValue::new(epsilon_r)
                                        .speed(0.05)
                                        .range(1.0..=20.0),
                                )
                                .changed()
                            {
                                resp.changed = true;
                                *selected_layer = Some(idx);
                            }

                            egui::ComboBox::from_id_salt(("pcb_stackup_mat", idx))
                                .width(72.0)
                                .selected_text(material.as_str())
                                .show_ui(ui, |ui| {
                                    for &p in &DielectricPreset::ALL {
                                        let label = format!("{} ({:.2})", p.name(), p.epsilon_r());
                                        if ui.selectable_label(false, label).clicked() {
                                            *material = p.name().to_owned();
                                            *epsilon_r = p.epsilon_r();
                                            *kind = p.default_kind();
                                            resp.changed = true;
                                            *selected_layer = Some(idx);
                                        }
                                    }
                                });
                        }
                    }
                });
            });
        ui.add_space(2.0);
    }

    // Apply structural edits safely after loop
    if let Some(idx) = pending_move_up
        && idx > 0
    {
        let new_idx = stackup.move_up(idx);
        if *selected_layer == Some(idx) {
            *selected_layer = Some(new_idx);
        }
        if let Some(sig) = &mut tracked_sig {
            if *sig == idx {
                *sig = new_idx;
            } else if *sig == new_idx {
                *sig = idx;
            }
        }
        resp.changed = true;
    } else if let Some(idx) = pending_move_down
        && idx + 1 < stackup.layers.len()
    {
        let new_idx = stackup.move_down(idx);
        if *selected_layer == Some(idx) {
            *selected_layer = Some(new_idx);
        }
        if let Some(sig) = &mut tracked_sig {
            if *sig == idx {
                *sig = new_idx;
            } else if *sig == new_idx {
                *sig = idx;
            }
        }
        resp.changed = true;
    } else if let Some(idx) = pending_delete
        && stackup.layers.len() > 1
    {
        stackup.layers.remove(idx);
        *selected_layer = selected_layer.and_then(|s| {
            if s == idx {
                None
            } else if s > idx {
                Some(s - 1)
            } else {
                Some(s)
            }
        });
        if let Some(sig) = &mut tracked_sig {
            if *sig == idx {
                *sig = stackup.signal_layer_indices().first().copied().unwrap_or(0);
            } else if *sig > idx {
                *sig -= 1;
            }
        }
        resp.changed = true;
    }

    // Footer: total thickness + bulk copper weight helper
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.small(format!(
            "Total thickness: {}  ({} layers)",
            unit.format(stackup.total_thickness_m()),
            stackup.layers.len()
        ));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            egui::ComboBox::from_id_salt("pcb_stackup_all_cu")
                .width(96.0)
                .selected_text("All Cu...")
                .show_ui(ui, |ui| {
                    for &w in &CopperWeight::ALL {
                        if ui.selectable_label(false, w.label()).clicked() {
                            stackup.set_all_copper_thickness_m(w.thickness_m());
                            resp.changed = true;
                        }
                    }
                    // Also ensure all copper layers have valid conductivity
                    for layer in &mut stackup.layers {
                        if let StackupLayerKind::Copper {
                            conductivity_s_m, ..
                        } = &mut layer.kind
                            && *conductivity_s_m <= 0.0
                        {
                            *conductivity_s_m = COPPER_CONDUCTIVITY_S_M;
                        }
                    }
                });
        });
    });

    if tracked_sig != active_signal_layer {
        resp.remapped_active_signal = tracked_sig;
    }
    resp
}

/// Renders a clean 2D schematic cross-section diagram of `stackup` with optional trace/guard
/// overlay. Clicking a layer updates `selected_layer`.
pub fn stackup_diagram_ui(
    ui: &mut egui::Ui,
    stackup: &PcbStackup,
    unit: LengthUnit,
    overlay: &DiagramOverlay,
    selected_layer: &mut Option<usize>,
) {
    let available = ui.available_size();
    let desired = Vec2::new(available.x.max(280.0), available.y.max(260.0));
    let (canvas_rect, response) = ui.allocate_exact_size(desired, Sense::click());
    let painter = ui.painter_at(canvas_rect);
    let dark = ui.visuals().dark_mode;

    // Background
    let bg = if dark {
        Color32::from_rgb(20, 23, 29)
    } else {
        Color32::from_rgb(246, 248, 251)
    };
    let text_primary = ui.visuals().text_color();
    let text_muted = ui.visuals().weak_text_color();
    let border_col = ui.visuals().widgets.noninteractive.bg_stroke.color;
    painter.rect_filled(canvas_rect, 6.0, bg);
    painter.rect_stroke(
        canvas_rect,
        6.0,
        Stroke::new(1.0, border_col),
        StrokeKind::Inside,
    );

    if stackup.layers.is_empty() {
        painter.text(
            canvas_rect.center(),
            Align2::CENTER_CENTER,
            "No layers in stackup",
            FontId::proportional(14.0),
            text_muted,
        );
        return;
    }

    // Header
    let header_y = canvas_rect.top() + 14.0;
    if let Some(sub) = &overlay.subtitle {
        painter.text(
            Pos2::new(canvas_rect.center().x, header_y),
            Align2::CENTER_CENTER,
            sub,
            FontId::proportional(13.0),
            text_primary,
        );
    }

    // Reserve margins for left layer labels, right thickness callouts, and top trace callouts
    let left_margin = (canvas_rect.width() * 0.22).clamp(90.0, 155.0);
    let right_margin = (canvas_rect.width() * 0.22).clamp(90.0, 155.0);
    let top_margin = if overlay.subtitle.is_some() { 54.0 } else { 36.0 };
    let bottom_margin = 34.0;

    let board_rect = Rect::from_min_max(
        Pos2::new(canvas_rect.left() + left_margin, canvas_rect.top() + top_margin),
        Pos2::new(
            canvas_rect.right() - right_margin,
            canvas_rect.bottom() - bottom_margin,
        ),
    );
    if board_rect.width() < 40.0 || board_rect.height() < 40.0 {
        return;
    }

    // Compute legible schematic heights per layer:
    // Each copper layer gets a clean minimum band; dielectric layers scale proportionally to thickness.
    let n = stackup.layers.len();
    let min_cu_px = 14.0_f32;
    let min_diel_px = 24.0_f32;
    let raw_weights: Vec<f32> = stackup
        .layers
        .iter()
        .map(|l| match l.kind {
            StackupLayerKind::Copper { .. } => {
                // Slight thickness visual cue without letting thin copper disappear
                (min_cu_px + (l.thickness_m * 1e3) as f32 * 20.0).clamp(min_cu_px, 28.0)
            }
            StackupLayerKind::Dielectric { kind, .. } => {
                let base = ((l.thickness_m * 1e3) as f32).max(0.05);
                if kind == DielectricKind::SolderMask {
                    (base * 45.0).clamp(18.0, 34.0)
                } else {
                    (base * 80.0).clamp(min_diel_px, 140.0)
                }
            }
        })
        .collect();
    let total_w: f32 = raw_weights.iter().sum::<f32>().max(1.0);
    let scale_y = (board_rect.height() / total_w).min(1.6);
    let rendered_h = total_w * scale_y;
    let y_start = board_rect.center().y - 0.5 * rendered_h;

    let mut layer_rects = Vec::with_capacity(n);
    let mut cur_y = y_start;
    for &w in &raw_weights {
        let h = w * scale_y;
        layer_rects.push(Rect::from_min_max(
            Pos2::new(board_rect.left(), cur_y),
            Pos2::new(board_rect.right(), cur_y + h),
        ));
        cur_y += h;
    }

    // Hit-test pointer for hover and click
    let hover_pos = response.hover_pos();
    let hovered_layer = hover_pos.and_then(|p| {
        layer_rects
            .iter()
            .enumerate()
            .find(|(_, r)| p.y >= r.top() && p.y <= r.bottom() && p.x >= canvas_rect.left() && p.x <= canvas_rect.right())
            .map(|(i, _)| i)
    });
    if response.clicked() {
        *selected_layer = hovered_layer;
    }

    // 1. Draw dielectric and copper layers
    let cu_fill = if dark {
        Color32::from_rgb(218, 138, 62)
    } else {
        Color32::from_rgb(198, 114, 40)
    };
    let cu_stroke = if dark {
        Color32::from_rgb(245, 185, 118)
    } else {
        Color32::from_rgb(138, 74, 20)
    };
    let plane_fill = if dark {
        Color32::from_rgb(184, 114, 52)
    } else {
        Color32::from_rgb(176, 102, 38)
    };

    // Precompute horizontal layout for signal traces & guards if present
    let sig_layout = compute_signal_x_layout(board_rect, overlay);

    for (idx, (layer, rect)) in stackup.layers.iter().zip(&layer_rects).enumerate() {
        let is_selected = *selected_layer == Some(idx);
        let is_hovered = hovered_layer == Some(idx);
        let is_active_sig = overlay.signal_layer == Some(idx);

        match &layer.kind {
            StackupLayerKind::Dielectric {
                material,
                epsilon_r,
                kind,
            } => {
                let fill = dielectric_fill(*kind, dark);
                painter.rect_filled(*rect, 0.0, fill);
                // Subtle diagonal hatch for core vs prepreg visual distinction
                if *kind == DielectricKind::Prepreg {
                    draw_subtle_hatch(&painter, *rect, fill, dark);
                }
                let outline = if is_selected {
                    Stroke::new(2.0, ui.visuals().selection.stroke.color)
                } else if is_hovered {
                    Stroke::new(1.5, text_primary.gamma_multiply(0.6))
                } else {
                    Stroke::new(0.8, border_col)
                };
                painter.rect_stroke(*rect, 0.0, outline, StrokeKind::Inside);

                if rect.height() >= 16.0 {
                    let info = format!("{material}  •  εr = {epsilon_r:.2}");
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        info,
                        FontId::proportional(11.5),
                        if dark {
                            Color32::from_rgb(225, 240, 230)
                        } else {
                            Color32::from_rgb(26, 48, 34)
                        },
                    );
                }
            }
            StackupLayerKind::Copper { role, .. } => {
                // Background air/mask behind copper traces
                let row_bg = if dark {
                    Color32::from_rgb(28, 32, 40)
                } else {
                    Color32::from_rgb(235, 239, 245)
                };
                painter.rect_filled(*rect, 0.0, row_bg);

                match role {
                    CopperRole::Plane => {
                        painter.rect_filled(*rect, 0.0, plane_fill);
                        painter.rect_stroke(
                            *rect,
                            0.0,
                            Stroke::new(
                                if is_selected { 2.0 } else { 1.0 },
                                if is_selected {
                                    ui.visuals().selection.stroke.color
                                } else {
                                    cu_stroke
                                },
                            ),
                            StrokeKind::Inside,
                        );
                        if rect.height() >= 12.0 {
                            painter.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                "REF PLANE (GND)",
                                FontId::proportional(10.0),
                                Color32::from_rgb(255, 246, 234),
                            );
                        }
                    }
                    CopperRole::Signal => {
                        if is_active_sig && let Some(layout) = &sig_layout {
                            // Draw coplanar guards first
                            if let Some([g_left, g_right]) = layout.guards {
                                for (x0, x1) in [g_left, g_right] {
                                    let gr = Rect::from_min_max(
                                        Pos2::new(x0, rect.top() + 1.0),
                                        Pos2::new(x1, rect.bottom() - 1.0),
                                    );
                                    painter.rect_filled(gr, 1.0, plane_fill);
                                    painter.rect_stroke(
                                        gr,
                                        1.0,
                                        Stroke::new(1.0, cu_stroke),
                                        StrokeKind::Inside,
                                    );
                                    if gr.width() >= 28.0 && gr.height() >= 11.0 {
                                        painter.text(
                                            gr.center(),
                                            Align2::CENTER_CENTER,
                                            "GND",
                                            FontId::proportional(9.5),
                                            Color32::from_rgb(255, 246, 234),
                                        );
                                    }
                                }
                            }
                            // Draw active signal trace(s)
                            for (t_idx, &(x0, x1)) in layout.traces.iter().enumerate() {
                                let tr = Rect::from_min_max(
                                    Pos2::new(x0, rect.top() + 1.0),
                                    Pos2::new(x1, rect.bottom() - 1.0),
                                );
                                painter.rect_filled(tr, 1.5, cu_fill);
                                painter.rect_stroke(
                                    tr,
                                    1.5,
                                    Stroke::new(1.2, cu_stroke),
                                    StrokeKind::Inside,
                                );
                                if let Some(lbl) = overlay.trace_labels.get(t_idx)
                                    && tr.width() >= 18.0
                                    && tr.height() >= 11.0
                                {
                                    painter.text(
                                        tr.center(),
                                        Align2::CENTER_CENTER,
                                        lbl,
                                        FontId::monospace(10.0),
                                        Color32::from_rgb(24, 14, 4),
                                    );
                                }
                            }
                        } else {
                            // Non-active signal layer: draw subtle dashed copper guide bar
                            let inset = rect.width() * 0.35;
                            let tr = Rect::from_min_max(
                                Pos2::new(rect.left() + inset, rect.top() + 2.0),
                                Pos2::new(rect.right() - inset, rect.bottom() - 2.0),
                            );
                            painter.rect_filled(tr, 1.5, cu_fill.gamma_multiply(0.45));
                            painter.rect_stroke(
                                tr,
                                1.5,
                                Stroke::new(1.0, cu_stroke.gamma_multiply(0.6)),
                                StrokeKind::Inside,
                            );
                        }
                        if is_selected || is_hovered {
                            painter.rect_stroke(
                                *rect,
                                0.0,
                                Stroke::new(
                                    if is_selected { 2.0 } else { 1.0 },
                                    if is_selected {
                                        ui.visuals().selection.stroke.color
                                    } else {
                                        text_primary.gamma_multiply(0.5)
                                    },
                                ),
                                StrokeKind::Inside,
                            );
                        }
                    }
                    CopperRole::Unused => {
                        painter.rect_stroke(
                            *rect,
                            0.0,
                            Stroke::new(0.8, border_col),
                            StrokeKind::Inside,
                        );
                    }
                }
            }
        }

        // Left label: layer name + active badge
        let label_color = if is_selected {
            ui.visuals().selection.stroke.color
        } else if is_active_sig {
            cu_fill
        } else {
            text_primary
        };
        let left_text = if is_active_sig {
            format!("▶ {}", layer.name)
        } else {
            layer.name.clone()
        };
        painter.text(
            Pos2::new(board_rect.left() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            left_text,
            FontId::proportional(11.0),
            label_color,
        );

        // Right callout: thickness (or "2D PEC")
        let thick_text = if layer.is_copper() && layer.thickness_m == 0.0 {
            "2D PEC".to_owned()
        } else {
            unit.format(layer.thickness_m)
        };
        painter.text(
            Pos2::new(board_rect.right() + 8.0, rect.center().y),
            Align2::LEFT_CENTER,
            thick_text,
            FontId::monospace(10.5),
            if is_selected { label_color } else { text_muted },
        );
    }

    // 2. Draw stitching via barrels if guard has stitching vias and reference plane(s) exist
    if let (Some(sig_idx), Some(guard), Some(layout)) =
        (overlay.signal_layer, overlay.guard, &sig_layout)
        && guard.has_stitching_vias
        && let Some([vx_left, vx_right]) = layout.via_centers_x
    {
        let top_idx = overlay.ref_plane_above.unwrap_or(sig_idx);
        let bot_idx = overlay.ref_plane_below.unwrap_or(sig_idx);
        if top_idx < layer_rects.len() && bot_idx < layer_rects.len() && top_idx != bot_idx {
            let y0 = layer_rects[top_idx].center().y;
            let y1 = layer_rects[bot_idx].center().y;
            let half_w = layout.via_half_width_px.clamp(2.5, 7.0);
            let via_col = if dark {
                Color32::from_rgb(235, 190, 95)
            } else {
                Color32::from_rgb(175, 118, 28)
            };
            for vx in [vx_left, vx_right] {
                let vr = Rect::from_min_max(Pos2::new(vx - half_w, y0), Pos2::new(vx + half_w, y1));
                painter.rect_filled(vr, 1.0, via_col.gamma_multiply(0.85));
                painter.rect_stroke(vr, 1.0, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
            }
        }
    }

    // 3. Top dimension callouts for trace width W, pair gap S, guard gap G
    if let Some(layout) = &sig_layout {
        let callout_y = y_start - 14.0;
        let dim_col = if dark {
            Color32::from_rgb(155, 200, 255)
        } else {
            Color32::from_rgb(28, 92, 175)
        };
        if let Some(&(x0, x1)) = layout.traces.first()
            && let Some(&w_m) = overlay.trace_widths_m.first()
        {
            draw_h_dimension(&painter, x0, x1, callout_y, &format!("W = {}", unit.format(w_m)), dim_col);
        }
        if layout.traces.len() >= 2
            && let Some(s_m) = overlay.pair_gap_m
        {
            let x0 = layout.traces[0].1;
            let x1 = layout.traces[1].0;
            draw_h_dimension(
                &painter,
                x0,
                x1,
                callout_y - 14.0,
                &format!("S = {}", unit.format(s_m)),
                dim_col,
            );
        }
        if let (Some(guard), Some([_, g_right]), Some(&(_, last_sig_x1))) =
            (overlay.guard, layout.guards, layout.traces.last())
        {
            draw_h_dimension(
                &painter,
                last_sig_x1,
                g_right.0,
                callout_y,
                &format!("G = {}", unit.format(guard.gap_m)),
                dim_col,
            );
        }
    }

    // 4. Total thickness footer note
    let total_str = format!(
        "Total board thickness: {}   •   Click any layer to select",
        unit.format(stackup.total_thickness_m())
    );
    painter.text(
        Pos2::new(canvas_rect.center().x, canvas_rect.bottom() - 14.0),
        Align2::CENTER_CENTER,
        total_str,
        FontId::proportional(10.5),
        text_muted,
    );

    // 5. Hover tooltip
    if let Some(idx) = hovered_layer {
        let layer = &stackup.layers[idx];
        response.on_hover_ui_at_pointer(|ui| {
            ui.strong(format!("#{} {}", idx + 1, layer.name));
            match &layer.kind {
                StackupLayerKind::Copper {
                    role,
                    conductivity_s_m,
                } => {
                    ui.label(format!("Copper ({})", role.label()));
                    if layer.thickness_m == 0.0 {
                        ui.label("Thickness: 0 (2D PEC sheet)");
                    } else {
                        ui.label(format!("Thickness: {}", unit.format(layer.thickness_m)));
                        ui.label(format!("σ = {:.2e} S/m", conductivity_s_m));
                    }
                }
                StackupLayerKind::Dielectric {
                    material,
                    epsilon_r,
                    kind,
                } => {
                    ui.label(format!("{} ({})", material, kind.label()));
                    ui.label(format!("Thickness: {}", unit.format(layer.thickness_m)));
                    ui.label(format!("εr = {epsilon_r:.3}"));
                }
            }
        });
    }
}

struct SignalXLayout {
    traces: Vec<(f32, f32)>,
    guards: Option<[(f32, f32); 2]>,
    via_centers_x: Option<[f32; 2]>,
    via_half_width_px: f32,
}

fn compute_signal_x_layout(board_rect: Rect, overlay: &DiagramOverlay) -> Option<SignalXLayout> {
    if overlay.trace_widths_m.is_empty() {
        return None;
    }
    let w_sum: f64 = overlay.trace_widths_m.iter().sum();
    let pair_gap = if overlay.trace_widths_m.len() >= 2 {
        overlay.pair_gap_m.unwrap_or(0.0)
    } else {
        0.0
    };
    let sig_total = w_sum + pair_gap;
    let guard_pad = match overlay.guard {
        Some(g) => 2.0 * (g.gap_m + g.guard_width_m.unwrap_or(sig_total.max(1.0e-3) * 0.7)),
        None => 0.0,
    };
    let nominal_board_y = (sig_total + guard_pad + sig_total.max(1.0e-3) * 1.4).max(1e-6);
    let px_per_m = (board_rect.width() as f64) / nominal_board_y;
    let cx = board_rect.center().x as f64;

    let mut traces = Vec::with_capacity(overlay.trace_widths_m.len());
    if overlay.trace_widths_m.len() == 1 {
        let half_w = (0.5 * overlay.trace_widths_m[0] * px_per_m).max(8.0);
        traces.push(((cx - half_w) as f32, (cx + half_w) as f32));
    } else {
        let w0 = (overlay.trace_widths_m[0] * px_per_m).max(12.0);
        let w1 = (overlay.trace_widths_m[1] * px_per_m).max(12.0);
        let gap = (pair_gap * px_per_m).max(6.0);
        let total_px = w0 + gap + w1;
        let a0 = cx - 0.5 * total_px;
        let a1 = a0 + w0;
        let b0 = a1 + gap;
        let b1 = b0 + w1;
        traces.push((a0 as f32, a1 as f32));
        traces.push((b0 as f32, b1 as f32));
    }

    let (guards, via_centers_x, via_half_width_px) = if let Some(g) = overlay.guard {
        let gap_px = (g.gap_m * px_per_m).max(6.0) as f32;
        let left_hi = (traces[0].0 - gap_px).max(board_rect.left() + 8.0);
        let right_lo = (traces.last()?.1 + gap_px).min(board_rect.right() - 8.0);
        let (left_lo, right_hi) = match g.guard_width_m {
            Some(gw) => {
                let gw_px = (gw * px_per_m).max(12.0) as f32;
                (
                    (left_hi - gw_px).max(board_rect.left() + 2.0),
                    (right_lo + gw_px).min(board_rect.right() - 2.0),
                )
            }
            None => (board_rect.left() + 1.0, board_rect.right() - 1.0),
        };
        let inset_px = (g.via_inset_m * px_per_m).max(8.0) as f32;
        let vx_l = (left_hi - inset_px).clamp(left_lo + 4.0, left_hi - 4.0);
        let vx_r = (right_lo + inset_px).clamp(right_lo + 4.0, right_hi - 4.0);
        let via_r_px = (g.via_radius_m * px_per_m) as f32;
        (
            Some([(left_lo, left_hi), (right_lo, right_hi)]),
            Some([vx_l, vx_r]),
            via_r_px,
        )
    } else {
        (None, None, 3.0)
    };

    Some(SignalXLayout {
        traces,
        guards,
        via_centers_x,
        via_half_width_px,
    })
}

fn draw_h_dimension(
    painter: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    label: &str,
    color: Color32,
) {
    if (x1 - x0).abs() < 2.0 {
        return;
    }
    let stroke = Stroke::new(1.0, color);
    painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], stroke);
    painter.line_segment([Pos2::new(x0, y - 3.0), Pos2::new(x0, y + 3.0)], stroke);
    painter.line_segment([Pos2::new(x1, y - 3.0), Pos2::new(x1, y + 3.0)], stroke);
    painter.text(
        Pos2::new(0.5 * (x0 + x1), y - 7.0),
        Align2::CENTER_BOTTOM,
        label,
        FontId::monospace(10.0),
        color,
    );
}

fn dielectric_fill(kind: DielectricKind, dark: bool) -> Color32 {
    match (kind, dark) {
        (DielectricKind::Core, true) => Color32::from_rgb(38, 86, 56),
        (DielectricKind::Core, false) => Color32::from_rgb(162, 208, 174),
        (DielectricKind::Prepreg, true) => Color32::from_rgb(50, 102, 70),
        (DielectricKind::Prepreg, false) => Color32::from_rgb(186, 224, 194),
        (DielectricKind::SolderMask, true) => Color32::from_rgb(28, 110, 92),
        (DielectricKind::SolderMask, false) => Color32::from_rgb(138, 212, 194),
    }
}

fn layer_swatch_color(kind: &StackupLayerKind, is_active_sig: bool, dark: bool) -> Color32 {
    match kind {
        StackupLayerKind::Copper { role, .. } => match role {
            CopperRole::Signal if is_active_sig => Color32::from_rgb(235, 148, 56),
            CopperRole::Signal => Color32::from_rgb(205, 128, 56),
            CopperRole::Plane => Color32::from_rgb(172, 100, 44),
            CopperRole::Unused => Color32::from_rgb(120, 120, 128),
        },
        StackupLayerKind::Dielectric { kind, .. } => dielectric_fill(*kind, dark),
    }
}

fn draw_subtle_hatch(painter: &egui::Painter, rect: Rect, base: Color32, dark: bool) {
    let hatch_col = if dark {
        base.linear_multiply(1.22)
    } else {
        base.linear_multiply(0.92)
    };
    let step = 14.0_f32;
    let h = rect.height();
    let mut x = rect.left() - h;
    while x < rect.right() {
        let p0 = Pos2::new(x, rect.bottom());
        let p1 = Pos2::new(x + h, rect.top());
        // Clip line segment roughly against rect by relying on painter_at or clamping x
        let t0 = ((rect.left() - p0.x) / (p1.x - p0.x)).clamp(0.0, 1.0);
        let t1 = ((rect.right() - p0.x) / (p1.x - p0.x)).clamp(0.0, 1.0);
        let a = Pos2::new(p0.x + t0 * (p1.x - p0.x), p0.y + t0 * (p1.y - p0.y));
        let b = Pos2::new(p0.x + t1 * (p1.x - p0.x), p0.y + t1 * (p1.y - p0.y));
        painter.line_segment([a, b], Stroke::new(0.7, hatch_col));
        x += step;
    }
}
