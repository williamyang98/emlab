//! Reusable egui widgets for editing and visualising an ordered multi-layer [`PcbStackup`]:
//! - [`compact_stackup_list_ui`]: sleek single-line top-to-bottom layer list (Impedance Lab style).
//! - [`stackup_table_ui`]: detailed inline table editor for standalone stackup editing.
//! - [`stackup_diagram_ui`]: clean 2D schematic cross-section diagram with symbolic dimension
//!   callouts (`H0`, `H1`, `T0`, `ER0`, `ER1`, `W`, `S`, `G`), dashed extension lines, arrows,
//!   conformal top solder mask draping, and differential polarity circles.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};

use crate::model::{
    CopperRole, CopperWeight, DielectricKind, DielectricPreset,
    LengthUnit, PcbStackup, StackupLayer, StackupLayerKind,
};

/// Canonical PCB material colour palette shared by all 2D/3D schematics and stackup layer-row
/// accent bars (`transmission_line_2d`, `transmission_line_3d`, `single_ended_via_side_2d`,
/// `via_3d`, and future PCB pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcbMaterialPalette {
    /// Active signal copper (traces, via barrel walls, signal pads).
    pub copper_signal: Color32,
    /// Reference / ground planes and stitching vias (distinct from active signal copper).
    pub copper_plane: Color32,
    /// Unused / floating copper layers.
    pub copper_unused: Color32,
    /// Crisp outline stroke around copper shapes.
    pub copper_stroke: Color32,
    /// Core / primary substrate dielectric.
    pub core: Color32,
    /// Prepreg / alternating substrate dielectric.
    pub prepreg: Color32,
    /// Resin/prepreg fill inside antipad cutouts on inner plane layers.
    pub antipad_fill: Color32,
    /// Via barrel fill (`ERB`, e.g. epoxy plug / air) — visually distinct from board dielectrics.
    pub barrel_fill: Color32,
    /// Top / bottom solder mask.
    pub soldermask: Color32,
    /// Conformal solder mask band surrounding surface copper layers.
    pub soldermask_copper: Color32,
    /// Translucent ground-plane flood for top-down X–Y PCB views.
    pub plane_top_flood: Color32,
    /// High-contrast text colour over core/prepreg/barrel-fill green regions.
    pub on_dielectric_text: Color32,
}

impl PcbMaterialPalette {
    pub const LIGHT: Self = Self {
        copper_signal: Color32::from_rgb(232, 184, 42),
        copper_plane: Color32::from_rgb(212, 160, 32),
        copper_unused: Color32::from_rgb(184, 152, 82),
        copper_stroke: Color32::from_rgb(148, 106, 14),
        core: Color32::from_rgb(84, 194, 52),
        prepreg: Color32::from_rgb(108, 212, 72),
        antipad_fill: Color32::from_rgb(138, 218, 102),
        barrel_fill: Color32::from_rgb(166, 230, 146),
        soldermask: Color32::from_rgb(16, 132, 28),
        soldermask_copper: Color32::from_rgb(38, 152, 46),
        plane_top_flood: Color32::from_rgba_unmultiplied_const(212, 160, 32, 82),
        on_dielectric_text: Color32::from_rgb(15, 23, 42),
    };

    pub const DARK: Self = Self {
        copper_signal: Color32::from_rgb(235, 191, 58),
        copper_plane: Color32::from_rgb(194, 147, 40),
        copper_unused: Color32::from_rgb(154, 130, 76),
        copper_stroke: Color32::from_rgb(120, 86, 16),
        core: Color32::from_rgb(61, 142, 52),
        prepreg: Color32::from_rgb(75, 158, 62),
        antipad_fill: Color32::from_rgb(90, 168, 78),
        barrel_fill: Color32::from_rgb(110, 181, 104),
        soldermask: Color32::from_rgb(22, 104, 36),
        soldermask_copper: Color32::from_rgb(34, 120, 48),
        plane_top_flood: Color32::from_rgba_unmultiplied_const(194, 147, 40, 76),
        on_dielectric_text: Color32::from_rgb(235, 248, 235),
    };

    #[inline]
    pub const fn of(dark_mode: bool) -> &'static Self {
        if dark_mode { &Self::DARK } else { &Self::LIGHT }
    }

    #[inline]
    pub fn of_ui(ui: &egui::Ui) -> &'static Self {
        Self::of(ui.visuals().dark_mode)
    }
}

/// Renders a standardised stackup layer row with a 6×16 px coloured material accent bar on the
/// left, matching `compact_stackup_list_ui`.
///
/// Returns `true` if the accent bar was clicked.
pub fn stackup_layer_row(
    ui: &mut egui::Ui,
    accent: Color32,
    is_selected: bool,
    add_left: impl FnOnce(&mut egui::Ui),
    add_right: impl FnOnce(&mut egui::Ui),
) -> bool {
    let fill = if is_selected {
        ui.visuals().selection.bg_fill.gamma_multiply(0.28)
    } else {
        ui.visuals().extreme_bg_color
    };
    let stroke = if is_selected {
        Stroke::new(1.0, ui.visuals().selection.stroke.color)
    } else {
        Stroke::new(0.8, ui.visuals().widgets.noninteractive.bg_stroke.color)
    };
    let mut accent_clicked = false;
    egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 3))
        .show(ui, |ui| {
            egui::Sides::new().shrink_left().show(
                ui,
                |ui| {
                    let (swatch_rect, swatch_resp) =
                        ui.allocate_exact_size(Vec2::new(6.0, 16.0), Sense::click());
                    ui.painter().rect_filled(swatch_rect, 2.0, accent);
                    if swatch_resp.clicked() {
                        accent_clicked = true;
                    }
                    add_left(ui);
                },
                add_right,
            );
        });
    ui.add_space(2.0);
    accent_clicked
}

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
    /// Optional upper (top) trace widths in metres for etched trapezoidal traces (`W2`).
    /// When empty or equal to `trace_widths_m[i]`, traces are drawn as rectangles.
    pub trace_top_widths_m: Vec<f64>,
    /// Edge-to-edge gap between traces (when `trace_widths_m.len() >= 2`).
    pub pair_gap_m: Option<f64>,
    /// Optional per-trace polarity (`Some('+')`, `Some('-')`, `Some('0')`, or `None`).
    pub trace_polarities: Vec<Option<char>>,
    /// Optional coplanar guard traces / flood and stitching vias on the signal layer.
    pub guard: Option<DiagramGuard>,
    /// Nearest reference plane below `signal_layer` (for stitching via span).
    pub ref_plane_below: Option<usize>,
    /// Nearest reference plane above `signal_layer` (for stripline stitching via span).
    pub ref_plane_above: Option<usize>,
    /// When `false` (default), draws crisp symbolic callouts (`H0`, `T0`, `H1`, `ER0`, `W`, `S`).
    /// When `true`, displays numeric values in the active unit.
    pub show_numeric_values: bool,
    /// Optional short status/header text.
    pub subtitle: Option<String>,
}

/// Output from [`compact_stackup_list_ui`] or [`stackup_table_ui`].
#[derive(Clone, Copy, Debug, Default)]
pub struct StackupTableResponse {
    /// `true` if any layer property, ordering, or count was modified.
    pub changed: bool,
    /// Updated active signal layer index if layers were inserted, removed, or reordered.
    pub remapped_active_signal: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompactLayerType {
    SolderMask,
    Signal,
    Dielectric,
    Plane,
}

impl CompactLayerType {
    fn from_kind(kind: &StackupLayerKind) -> Self {
        match kind {
            StackupLayerKind::Copper { role, .. } => match role {
                CopperRole::Signal => Self::Signal,
                CopperRole::Plane => Self::Plane,
            },
            StackupLayerKind::Dielectric { kind, .. } => match kind {
                DielectricKind::SolderMask => Self::SolderMask,
                DielectricKind::Dielectric => Self::Dielectric,
            },
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::SolderMask => "Solder Mask",
            Self::Signal => "Signal",
            Self::Dielectric => "Dielectric",
            Self::Plane => "Ground",
        }
    }

    fn apply_to(
        self,
        stackup: &mut PcbStackup,
        idx: usize,
        tracked_sig: &mut Option<usize>,
    ) -> bool {
        match self {
            Self::SolderMask => stackup.set_dielectric_kind(idx, DielectricKind::SolderMask),
            Self::Dielectric => stackup.set_dielectric_kind(idx, DielectricKind::Dielectric),
            Self::Signal => stackup.set_copper_role(idx, CopperRole::Signal, tracked_sig),
            Self::Plane => stackup.set_copper_role(idx, CopperRole::Plane, tracked_sig),
        }
    }
}

/// Sleek single-line ordered PCB layer list enforcing non-adjacent copper layers, automatic
/// dielectric striping, and surface-only solder mask.
pub fn compact_stackup_list_ui(
    ui: &mut egui::Ui,
    stackup: &mut PcbStackup,
    selected_layer: &mut Option<usize>,
    active_signal_layer: Option<usize>,
) -> StackupTableResponse {
    let mut resp = StackupTableResponse::default();
    let mut tracked_sig = active_signal_layer;
    let mut pending_move_up: Option<usize> = None;
    let mut pending_move_down: Option<usize> = None;
    let mut pending_delete: Option<usize> = None;

    let layer_count = stackup.layers.len();
    let dark = ui.visuals().dark_mode;

    let mut diel_stripe = 0usize;
    for idx in 0..layer_count {
        let is_selected = *selected_layer == Some(idx);
        let is_active_sig = tracked_sig == Some(idx);
        let is_surface = stackup.is_surface_index(idx);
        let is_non_mask_diel = matches!(
            stackup.layers[idx].kind,
            StackupLayerKind::Dielectric {
                kind: DielectricKind::Dielectric,
                ..
            }
        );
        let stripe_idx = diel_stripe;
        if is_non_mask_diel {
            diel_stripe += 1;
        }
        let swatch = layer_swatch_color(&stackup.layers[idx].kind, stripe_idx, is_active_sig, dark);

        let sym_tag = if let Some(di) = stackup.dielectric_symbol_index(idx) {
            format!("H{di}/ER{di}")
        } else if let Some(si) = stackup.signal_symbol_index(idx) {
            format!("T{si}")
        } else if stackup.layers[idx].is_plane() {
            "GND".to_owned()
        } else {
            "—".to_owned()
        };

        let can_up = stackup.can_move_up(idx);
        let can_down = stackup.can_move_down(idx);
        let can_del = stackup.can_remove_layer(idx);

        let accent_clicked = stackup_layer_row(
            ui,
            swatch,
            is_selected,
            |ui| {
                let prefix = format!("L{idx}:");
                if ui
                    .selectable_label(is_selected, egui::RichText::new(prefix).weak())
                    .clicked()
                {
                    *selected_layer = Some(idx);
                }

                let mut cur_type = CompactLayerType::from_kind(&stackup.layers[idx].kind);
                let options: &[CompactLayerType] = if stackup.layers[idx].is_copper() {
                    &[CompactLayerType::Signal, CompactLayerType::Plane]
                } else if is_surface {
                    &[CompactLayerType::Dielectric, CompactLayerType::SolderMask]
                } else {
                    &[CompactLayerType::Dielectric]
                };

                if options.len() == 1 {
                    ui.label(cur_type.label());
                } else {
                    let combo_w = (ui.available_width() - 4.0).clamp(80.0, 165.0);
                    egui::ComboBox::from_id_salt(("pcb_compact_type", idx))
                        .width(combo_w)
                        .selected_text(cur_type.label())
                        .show_ui(ui, |ui| {
                            for &t in options {
                                if ui.selectable_value(&mut cur_type, t, t.label()).changed()
                                    && t.apply_to(stackup, idx, &mut tracked_sig)
                                {
                                    resp.changed = true;
                                    *selected_layer = Some(idx);
                                }
                            }
                        });
                }
            },
            |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.add_sized(
                    [44.0, 18.0],
                    egui::Label::new(egui::RichText::new(sym_tag).weak()),
                );
                if ui
                    .add_enabled(can_up, egui::Button::new("↑").small())
                    .on_hover_text(if can_up {
                        "Move up"
                    } else {
                        "Cannot place two copper layers directly adjacent"
                    })
                    .clicked()
                {
                    pending_move_up = Some(idx);
                }
                if ui
                    .add_enabled(can_down, egui::Button::new("↓").small())
                    .on_hover_text(if can_down {
                        "Move down"
                    } else {
                        "Cannot place two copper layers directly adjacent"
                    })
                    .clicked()
                {
                    pending_move_down = Some(idx);
                }
                if ui
                    .add_enabled(can_del, egui::Button::new("×").small())
                    .on_hover_text(if can_del {
                        "Remove layer"
                    } else {
                        "Copper layers need a dielectric between them"
                    })
                    .clicked()
                {
                    pending_delete = Some(idx);
                }
            },
        );
        if accent_clicked {
            *selected_layer = Some(idx);
        }
    }

    // Apply structural edits after iteration
    if let Some(idx) = pending_move_up
        && let Some(new_idx) = stackup.move_up_tracking(idx, &mut tracked_sig)
    {
        if *selected_layer == Some(idx) {
            *selected_layer = Some(new_idx);
        }
        resp.changed = true;
    } else if let Some(idx) = pending_move_down
        && let Some(new_idx) = stackup.move_down_tracking(idx, &mut tracked_sig)
    {
        if *selected_layer == Some(idx) {
            *selected_layer = Some(new_idx);
        }
        resp.changed = true;
    } else if let Some(idx) = pending_delete
        && stackup.remove_layer(idx, &mut tracked_sig)
    {
        *selected_layer = selected_layer.and_then(|s| {
            if s == idx {
                None
            } else if s > idx {
                Some(s - 1)
            } else {
                Some(s)
            }
        });
        resp.changed = true;
    }

    // Compact add-layer strip
    ui.add_space(2.0);
    let has_top_mask = matches!(
        stackup.layers.first().map(|l| &l.kind),
        Some(StackupLayerKind::Dielectric {
            kind: DielectricKind::SolderMask,
            ..
        })
    );
    let has_bot_mask = stackup.layers.len() > 1
        && matches!(
            stackup.layers.last().map(|l| &l.kind),
            Some(StackupLayerKind::Dielectric {
                kind: DielectricKind::SolderMask,
                ..
            })
        );
    ui.horizontal_wrapped(|ui| {
        if !has_top_mask
            && ui.small_button("+ Top Mask").clicked()
            && stackup.insert_top_soldermask(0.025e-3, 3.5, &mut tracked_sig)
        {
            *selected_layer = Some(0);
            resp.changed = true;
        }
        if !has_bot_mask
            && ui.small_button("+ Bot Mask").clicked()
            && stackup.insert_bottom_soldermask(0.025e-3, 3.5)
        {
            *selected_layer = Some(stackup.layers.len() - 1);
            resp.changed = true;
        }
        if ui.small_button("+ Dielectric").clicked() {
            let insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(stackup.layers.len());
            let idx = stackup.insert_dielectric(
                insert_at,
                StackupLayer::dielectric("Dielectric", "FR-4", 0.25e-3, 4.2, DielectricKind::Dielectric),
                &mut tracked_sig,
            );
            *selected_layer = Some(idx);
            resp.changed = true;
        }
        if ui.small_button("+ Signal").clicked() {
            let insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(0);
            let default_t = stackup
                .layers
                .iter()
                .find(|l| l.is_copper())
                .map_or(0.035e-3, |l| l.thickness_m);
            let (cu_idx, _) = stackup.insert_copper_safely(
                insert_at,
                StackupLayer::signal("Signal", default_t),
                &mut tracked_sig,
            );
            *selected_layer = Some(cu_idx);
            resp.changed = true;
        }
        if ui.small_button("+ Ground").clicked() {
            let insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(stackup.layers.len());
            let default_t = stackup
                .layers
                .iter()
                .find(|l| l.is_copper())
                .map_or(0.035e-3, |l| l.thickness_m);
            let (cu_idx, _) = stackup.insert_copper_safely(
                insert_at,
                StackupLayer::plane("GND Plane", default_t),
                &mut tracked_sig,
            );
            *selected_layer = Some(cu_idx);
            resp.changed = true;
        }
    });

    stackup.reconcile_active_signal(&mut tracked_sig);

    if tracked_sig != active_signal_layer {
        resp.remapped_active_signal = tracked_sig;
    }
    resp
}

/// Renders an interactive top-to-bottom PCB stackup table editor with inline numeric fields.
pub fn stackup_table_ui(
    ui: &mut egui::Ui,
    stackup: &mut PcbStackup,
    unit: LengthUnit,
    selected_layer: &mut Option<usize>,
    active_signal_layer: Option<usize>,
) -> StackupTableResponse {
    let mut resp = StackupTableResponse::default();
    let mut tracked_sig = active_signal_layer;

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
                    DielectricKind::Dielectric,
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
                    0.025e-3,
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

    let mut pending_move_up: Option<usize> = None;
    let mut pending_move_down: Option<usize> = None;
    let mut pending_delete: Option<usize> = None;
    let layer_count = stackup.layers.len();
    let dark = ui.visuals().dark_mode;

    for (idx, layer) in stackup.layers.iter_mut().enumerate() {
        let is_selected = *selected_layer == Some(idx);
        let is_active_sig = tracked_sig == Some(idx);
        let swatch = layer_swatch_color(&layer.kind, idx, is_active_sig, dark);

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
                ui.horizontal(|ui| {
                    let (swatch_rect, swatch_resp) =
                        ui.allocate_exact_size(Vec2::new(10.0, 14.0), Sense::click());
                    ui.painter().rect_filled(swatch_rect, 2.0, swatch);
                    if swatch_resp.clicked() {
                        *selected_layer = Some(idx);
                    }

                    let tag = format!("L{idx}");
                    if ui
                        .selectable_label(is_selected, egui::RichText::new(tag).monospace().small())
                        .clicked()
                    {
                        *selected_layer = Some(idx);
                    }

                    let name_edit = ui.add(
                        egui::TextEdit::singleline(&mut layer.name)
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

                ui.horizontal_wrapped(|ui| {
                    match &mut layer.kind {
                        StackupLayerKind::Copper { role, .. } => {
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

    stackup.reconcile_active_signal(&mut tracked_sig);

    if tracked_sig != active_signal_layer {
        resp.remapped_active_signal = tracked_sig;
    }
    resp
}

/// Renders a clean, high-contrast 2D schematic cross-section diagram of `stackup` with symbolic
/// dimension callouts (`H0`, `T0`, `H1`, `ER0`, `ER1`, `W`, `S`, `G`), dashed extension lines,
/// double-headed arrows, conformal top solder mask draping, and differential polarity circles.
pub fn stackup_diagram_ui(
    ui: &mut egui::Ui,
    stackup: &PcbStackup,
    unit: LengthUnit,
    overlay: &DiagramOverlay,
    selected_layer: &mut Option<usize>,
) {
    let available = ui.available_size();
    let desired = Vec2::new(available.x.max(240.0), available.y.clamp(220.0, 360.0));
    let (canvas_rect, response) = ui.allocate_exact_size(desired, Sense::click());
    let painter = ui.painter_at(canvas_rect);
    let dark = ui.visuals().dark_mode;

    let bg = if dark {
        Color32::from_rgb(22, 25, 31)
    } else {
        Color32::from_rgb(252, 253, 254)
    };
    let ink = if dark {
        Color32::from_rgb(232, 236, 242)
    } else {
        Color32::from_rgb(24, 28, 34)
    };
    let muted = ui.visuals().weak_text_color();
    let border_col = ui.visuals().widgets.noninteractive.bg_stroke.color;

    painter.rect_filled(canvas_rect, 6.0, bg);
    painter.rect_stroke(
        canvas_rect,
        6.0,
        Stroke::new(0.8, border_col),
        StrokeKind::Inside,
    );

    if stackup.layers.is_empty() {
        painter.text(
            canvas_rect.center(),
            Align2::CENTER_CENTER,
            "No layers in stackup",
            FontId::proportional(13.0),
            muted,
        );
        return;
    }

    // Reserve left margin for vertical H0/T0/H1 dimension arrows and top margin for conformal mask / W2
    let has_taper = overlay
        .trace_widths_m
        .iter()
        .zip(&overlay.trace_top_widths_m)
        .any(|(&wb, &wt)| (wb - wt).abs() > 1e-9);
    let left_margin = if overlay.show_numeric_values { 74.0 } else { 48.0 };
    let right_margin = 14.0;
    let top_margin = if has_taper { 34.0 } else { 28.0 };
    let bottom_margin = 18.0;

    let board_rect = Rect::from_min_max(
        Pos2::new(canvas_rect.left() + left_margin, canvas_rect.top() + top_margin),
        Pos2::new(
            canvas_rect.right() - right_margin,
            canvas_rect.bottom() - bottom_margin,
        ),
    );
    if board_rect.width() < 60.0 || board_rect.height() < 60.0 {
        return;
    }

    // Detect if a SolderMask sits directly adjacent (above OR below) to the active signal layer
    // so it flows conformally around the trace(s).
    let mask_above_idx = overlay.signal_layer.and_then(|sig_idx| {
        if sig_idx > 0
            && matches!(
                stackup.layers.get(sig_idx - 1).map(|l| &l.kind),
                Some(StackupLayerKind::Dielectric {
                    kind: DielectricKind::SolderMask,
                    ..
                })
            )
        {
            Some(sig_idx - 1)
        } else {
            None
        }
    });
    let mask_below_idx = overlay.signal_layer.and_then(|sig_idx| {
        if mask_above_idx.is_none()
            && matches!(
                stackup.layers.get(sig_idx + 1).map(|l| &l.kind),
                Some(StackupLayerKind::Dielectric {
                    kind: DielectricKind::SolderMask,
                    ..
                })
            )
        {
            Some(sig_idx + 1)
        } else {
            None
        }
    });
    let conformal_mask_idx = mask_above_idx.or(mask_below_idx);
    let mask_is_above = mask_above_idx.is_some();

    // Compute clean schematic heights per layer
    let n = stackup.layers.len();
    let raw_weights: Vec<f32> = stackup
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if Some(i) == conformal_mask_idx {
                // Conformal mask height above the trace is shown as a clean top band
                26.0
            } else {
                match l.kind {
                    StackupLayerKind::Copper { role, .. } => match role {
                        CopperRole::Signal => 34.0,
                        CopperRole::Plane => 16.0,
                    },
                    StackupLayerKind::Dielectric { kind, .. } => {
                        let base = ((l.thickness_m * 1e3) as f32).max(0.05);
                        if kind == DielectricKind::SolderMask {
                            24.0
                        } else {
                            (base * 95.0).clamp(38.0, 110.0)
                        }
                    }
                }
            }
        })
        .collect();

    let total_w: f32 = raw_weights.iter().sum::<f32>().max(1.0);
    let scale_y = (board_rect.height() / total_w).min(1.45);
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

    // Pointer hit-test for layer selection & hover tooltips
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

    // High-contrast Impedance Lab PCB palette
    let cu_fill = if dark {
        Color32::from_rgb(230, 184, 58)
    } else {
        Color32::from_rgb(235, 194, 52)
    };
    let cu_stroke = if dark {
        Color32::from_rgb(120, 86, 16)
    } else {
        Color32::from_rgb(136, 98, 16)
    };
    let mask_fill = dielectric_stripe_fill(DielectricKind::SolderMask, 0, dark);
    let sig_layout = compute_signal_x_layout(board_rect, overlay);

    // 1. Draw layers
    let mut diel_stripe = 0usize;
    for (idx, (layer, rect)) in stackup.layers.iter().zip(&layer_rects).enumerate() {
        let is_selected = *selected_layer == Some(idx);
        let is_hovered = hovered_layer == Some(idx);
        let is_active_sig = overlay.signal_layer == Some(idx);

        if Some(idx) == conformal_mask_idx {
            // Drawn together with the signal layer below so the mask wraps conformally around traces!
            continue;
        }

        match &layer.kind {
            StackupLayerKind::Dielectric {
                epsilon_r, kind, ..
            } => {
                let stripe = diel_stripe;
                if *kind == DielectricKind::Dielectric {
                    diel_stripe += 1;
                }
                let fill = dielectric_stripe_fill(*kind, stripe, dark);
                painter.rect_filled(*rect, 0.0, fill);
                let outline = if is_selected {
                    Stroke::new(2.0, ui.visuals().selection.stroke.color)
                } else if is_hovered {
                    Stroke::new(1.2, ink.gamma_multiply(0.5))
                } else {
                    Stroke::new(0.6, fill.linear_multiply(0.75))
                };
                painter.rect_stroke(*rect, 0.0, outline, StrokeKind::Inside);

                // Left-aligned symbolic ER tag inside dielectric (like "ER1" in reference)
                if rect.height() >= 16.0
                    && let Some(di) = stackup.dielectric_symbol_index(idx)
                {
                    let er_text = if overlay.show_numeric_values {
                        format!("εr = {epsilon_r:.2}")
                    } else {
                        format!("ER{di}")
                    };
                    let er_col = if dark {
                        Color32::from_rgb(235, 248, 235)
                    } else {
                        Color32::from_rgb(14, 24, 14)
                    };
                    painter.text(
                        Pos2::new(rect.left() + 8.0, rect.center().y),
                        Align2::LEFT_CENTER,
                        er_text,
                        FontId::proportional(13.0),
                        er_col,
                    );
                }
            }
            StackupLayerKind::Copper { role, .. } => match role {
                CopperRole::Plane => {
                    painter.rect_filled(*rect, 0.0, cu_fill);
                    painter.rect_stroke(
                        *rect,
                        0.0,
                        Stroke::new(
                            if is_selected { 2.0 } else { 0.8 },
                            if is_selected {
                                ui.visuals().selection.stroke.color
                            } else {
                                cu_stroke
                            },
                        ),
                        StrokeKind::Inside,
                    );
                }
                CopperRole::Signal => {
                    // If a SolderMask sits directly adjacent (above or below) this signal layer,
                    // flow the mask around the conductors and draw conformal caps (tapered to
                    // match etched trapezoidal traces, or rectangular otherwise).
                    if let Some(m_idx) = conformal_mask_idx {
                        painter.rect_filled(*rect, 0.0, mask_fill);
                        if let Some(layout) = &sig_layout {
                            let (cap_y0, cap_y1) = if mask_is_above {
                                (layer_rects[m_idx].top(), rect.top())
                            } else {
                                (rect.bottom(), layer_rects[m_idx].bottom())
                            };
                            for (t_idx, &(x0, x1)) in layout.traces.iter().enumerate() {
                                let w_bot_m = overlay
                                    .trace_widths_m
                                    .get(t_idx)
                                    .copied()
                                    .unwrap_or(1.0e-3);
                                let w_top_m = overlay
                                    .trace_top_widths_m
                                    .get(t_idx)
                                    .copied()
                                    .unwrap_or(w_bot_m);
                                let (tx0, tx1, is_tapered) =
                                    trace_top_span_px(x0, x1, w_bot_m, w_top_m);
                                if is_tapered {
                                    let pts = if mask_is_above {
                                        vec![
                                            Pos2::new(tx0, cap_y0),
                                            Pos2::new(tx1, cap_y0),
                                            Pos2::new(x1, cap_y1),
                                            Pos2::new(x0, cap_y1),
                                        ]
                                    } else {
                                        vec![
                                            Pos2::new(x0, cap_y0),
                                            Pos2::new(x1, cap_y0),
                                            Pos2::new(tx1, cap_y1),
                                            Pos2::new(tx0, cap_y1),
                                        ]
                                    };
                                    painter.add(Shape::convex_polygon(pts, mask_fill, Stroke::NONE));
                                } else {
                                    let cap = Rect::from_min_max(
                                        Pos2::new(x0, cap_y0),
                                        Pos2::new(x1, cap_y1),
                                    );
                                    painter.rect_filled(cap, 0.0, mask_fill);
                                }
                            }
                            if let Some([g_left, g_right]) = layout.guards {
                                for (x0, x1) in [g_left, g_right] {
                                    let cap = Rect::from_min_max(
                                        Pos2::new(x0, cap_y0),
                                        Pos2::new(x1, cap_y1),
                                    );
                                    painter.rect_filled(cap, 0.0, mask_fill);
                                }
                            }
                        }
                        if let Some(di) = stackup.dielectric_symbol_index(m_idx) {
                            let mask_er = stackup.layers[m_idx].epsilon_r().unwrap_or(3.5);
                            let er_text = if overlay.show_numeric_values {
                                format!("εr = {mask_er:.2}")
                            } else {
                                format!("ER{di}")
                            };
                            painter.text(
                                Pos2::new(rect.left() + 8.0, rect.center().y),
                                Align2::LEFT_CENTER,
                                er_text,
                                FontId::proportional(13.0),
                                if dark {
                                    Color32::from_rgb(230, 248, 232)
                                } else {
                                    Color32::from_rgb(10, 22, 12)
                                },
                            );
                        }
                    } else if is_active_sig {
                        // Subtle air/dielectric background behind non-masked signal traces
                        let row_bg = if idx > 0
                            && stackup.layers[idx - 1].is_dielectric()
                            && idx + 1 < n
                            && stackup.layers[idx + 1].is_dielectric()
                        {
                            // Stripline embedded in dielectric: inherit adjacent dielectric fill
                            if let StackupLayerKind::Dielectric { kind, .. } =
                                stackup.layers[idx + 1].kind
                            {
                                dielectric_stripe_fill(kind, idx, dark)
                            } else {
                                bg
                            }
                        } else {
                            bg
                        };
                        painter.rect_filled(*rect, 0.0, row_bg);
                    }

                    // Draw coplanar guards & active signal traces
                    if is_active_sig && let Some(layout) = &sig_layout {
                        if let Some([g_left, g_right]) = layout.guards {
                            for (x0, x1) in [g_left, g_right] {
                                let gr = Rect::from_min_max(
                                    Pos2::new(x0, rect.top()),
                                    Pos2::new(x1, rect.bottom()),
                                );
                                painter.rect_filled(gr, 0.0, cu_fill);
                                painter.rect_stroke(
                                    gr,
                                    0.0,
                                    Stroke::new(1.0, cu_stroke),
                                    StrokeKind::Inside,
                                );
                            }
                        }
                        for (t_idx, &(x0, x1)) in layout.traces.iter().enumerate() {
                            let w_bot_m = overlay
                                .trace_widths_m
                                .get(t_idx)
                                .copied()
                                .unwrap_or(1.0e-3);
                            let w_top_m = overlay
                                .trace_top_widths_m
                                .get(t_idx)
                                .copied()
                                .unwrap_or(w_bot_m);
                            let (tx0, tx1, is_tapered) =
                                trace_top_span_px(x0, x1, w_bot_m, w_top_m);
                            let tr = Rect::from_min_max(
                                Pos2::new(x0, rect.top()),
                                Pos2::new(x1, rect.bottom()),
                            );
                            if is_tapered {
                                painter.add(Shape::convex_polygon(
                                    vec![
                                        Pos2::new(tx0, rect.top()),
                                        Pos2::new(tx1, rect.top()),
                                        Pos2::new(x1, rect.bottom()),
                                        Pos2::new(x0, rect.bottom()),
                                    ],
                                    cu_fill,
                                    Stroke::new(1.2, cu_stroke),
                                ));
                            } else {
                                painter.rect_filled(tr, 0.0, cu_fill);
                                painter.rect_stroke(
                                    tr,
                                    0.0,
                                    Stroke::new(1.2, cu_stroke),
                                    StrokeKind::Inside,
                                );
                            }
                            if let Some(Some(pol)) = overlay.trace_polarities.get(t_idx)
                                && (tx1 - tx0) >= 18.0
                                && tr.height() >= 16.0
                            {
                                draw_polarity_badge(
                                    &painter,
                                    tr.center(),
                                    (tr.height() * 0.34).clamp(6.0, 10.5),
                                    *pol,
                                    Color32::from_rgb(24, 20, 10),
                                );
                            }
                        }
                    } else {
                        // Inactive signal layer indicator
                        let inset = rect.width() * 0.34;
                        let tr = Rect::from_min_max(
                            Pos2::new(rect.left() + inset, rect.top() + 3.0),
                            Pos2::new(rect.right() - inset, rect.bottom() - 3.0),
                        );
                        painter.rect_filled(tr, 1.0, cu_fill.gamma_multiply(0.5));
                        painter.rect_stroke(
                            tr,
                            1.0,
                            Stroke::new(0.8, cu_stroke.gamma_multiply(0.6)),
                            StrokeKind::Inside,
                        );
                    }

                    if is_selected {
                        painter.rect_stroke(
                            *rect,
                            0.0,
                            Stroke::new(1.5, ui.visuals().selection.stroke.color),
                            StrokeKind::Inside,
                        );
                    }
                }
            },
        }
    }

    // 2. Draw stitching via barrels if coplanar guard has stitching vias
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
            let half_w = layout.via_half_width_px.clamp(2.5, 6.0);
            for vx in [vx_left, vx_right] {
                let vr = Rect::from_min_max(Pos2::new(vx - half_w, y0), Pos2::new(vx + half_w, y1));
                painter.rect_filled(vr, 0.5, cu_fill.gamma_multiply(0.9));
                painter.rect_stroke(vr, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
            }
        }
    }

    // 3. Left-margin vertical dimension arrows (H0, T0, H1, ...) with dashed extension lines
    let dim_x = board_rect.left() - 10.0;
    let ext_left = canvas_rect.left() + 6.0;
    for (idx, (layer, rect)) in stackup.layers.iter().zip(&layer_rects).enumerate() {
        let label = if let Some(di) = stackup.dielectric_symbol_index(idx) {
            if overlay.show_numeric_values {
                unit.format(layer.thickness_m)
            } else {
                format!("H{di}")
            }
        } else if overlay.signal_layer == Some(idx) {
            let si = stackup.signal_symbol_index(idx).unwrap_or(0);
            if overlay.show_numeric_values {
                if layer.thickness_m == 0.0 {
                    "PEC".to_owned()
                } else {
                    unit.format(layer.thickness_m)
                }
            } else {
                format!("T{si}")
            }
        } else {
            continue;
        };

        // Dashed horizontal extension lines at top & bottom of this layer
        let ext_right = if Some(idx) == conformal_mask_idx {
            // Extend to top of first trace hood
            sig_layout
                .as_ref()
                .and_then(|l| l.traces.first().map(|t| t.0))
                .unwrap_or(board_rect.left())
        } else {
            board_rect.left()
        };
        draw_dashed_h_line(&painter, ext_left, ext_right, rect.top(), ink.gamma_multiply(0.45));
        draw_dashed_h_line(&painter, ext_left, board_rect.left(), rect.bottom(), ink.gamma_multiply(0.45));

        draw_v_arrow_dimension(&painter, dim_x, rect.top(), rect.bottom(), &label, ink);
    }

    // 4. Trace width W, pair spacing S, and guard gap G arrows directly below the signal trace(s)
    if let (Some(sig_idx), Some(layout)) = (overlay.signal_layer, &sig_layout)
        && sig_idx < layer_rects.len()
    {
        let sig_rect = layer_rects[sig_idx];
        let arrow_y = sig_rect.bottom() + 9.0;
        let dim_col = if dark {
            Color32::from_rgb(240, 244, 248)
        } else {
            Color32::from_rgb(16, 20, 26)
        };

        for (t_idx, &(x0, x1)) in layout.traces.iter().enumerate() {
            let w_m = overlay
                .trace_widths_m
                .get(t_idx)
                .copied()
                .unwrap_or(1.0e-3);
            let w_top_m = overlay
                .trace_top_widths_m
                .get(t_idx)
                .copied()
                .unwrap_or(w_m);
            let (tx0, tx1, is_tapered) = trace_top_span_px(x0, x1, w_m, w_top_m);
            let w_lbl = if overlay.show_numeric_values {
                unit.format(w_m)
            } else if is_tapered {
                "W1".to_owned()
            } else {
                "W".to_owned()
            };
            // Subtle dashed drop lines from trace bottom corners
            draw_dashed_v_line(&painter, x0, sig_rect.bottom(), arrow_y + 4.0, dim_col.gamma_multiply(0.5));
            draw_dashed_v_line(&painter, x1, sig_rect.bottom(), arrow_y + 4.0, dim_col.gamma_multiply(0.5));
            draw_h_arrow_dimension(&painter, x0, x1, arrow_y, &w_lbl, dim_col, false);

            if is_tapered {
                let top_anchor_y = if mask_is_above
                    && let Some(m_idx) = conformal_mask_idx
                {
                    layer_rects[m_idx].top()
                } else {
                    sig_rect.top()
                };
                let top_arrow_y = top_anchor_y - 9.0;
                let w2_lbl = if overlay.show_numeric_values {
                    unit.format(w_top_m)
                } else {
                    "W2".to_owned()
                };
                draw_dashed_v_line(
                    &painter,
                    tx0,
                    top_arrow_y - 4.0,
                    sig_rect.top(),
                    dim_col.gamma_multiply(0.5),
                );
                draw_dashed_v_line(
                    &painter,
                    tx1,
                    top_arrow_y - 4.0,
                    sig_rect.top(),
                    dim_col.gamma_multiply(0.5),
                );
                draw_h_arrow_dimension(&painter, tx0, tx1, top_arrow_y, &w2_lbl, dim_col, true);
            }
        }

        if layout.traces.len() >= 2
            && let Some(s_m) = overlay.pair_gap_m
        {
            let x0 = layout.traces[0].1;
            let x1 = layout.traces[1].0;
            let s_lbl = if overlay.show_numeric_values {
                unit.format(s_m)
            } else {
                "S".to_owned()
            };
            draw_h_arrow_dimension(&painter, x0, x1, arrow_y, &s_lbl, dim_col, false);
        }

        if let (Some(guard), Some([_, g_right]), Some(&(_, last_sig_x1))) =
            (overlay.guard, layout.guards, layout.traces.last())
        {
            let g_lbl = if overlay.show_numeric_values {
                unit.format(guard.gap_m)
            } else {
                "G".to_owned()
            };
            draw_h_arrow_dimension(&painter, last_sig_x1, g_right.0, arrow_y, &g_lbl, dim_col, false);
        }
    }

    // 5. Hover tooltip
    if let Some(idx) = hovered_layer {
        let layer = &stackup.layers[idx];
        response.on_hover_ui_at_pointer(|ui| {
            ui.strong(format!("L{idx}: {}", layer.name));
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
        Some(g) => 2.0 * (g.gap_m + g.guard_width_m.unwrap_or(sig_total.max(1.0e-3) * 0.65)),
        None => 0.0,
    };
    let nominal_board_y = (sig_total + guard_pad + sig_total.max(1.0e-3) * 1.15).max(1e-6);
    let px_per_m = (board_rect.width() as f64) / nominal_board_y;
    let cx = board_rect.center().x as f64;

    let mut traces = Vec::with_capacity(overlay.trace_widths_m.len());
    if overlay.trace_widths_m.len() == 1 {
        let half_w = (0.5 * overlay.trace_widths_m[0] * px_per_m).clamp(18.0, board_rect.width() as f64 * 0.28);
        traces.push(((cx - half_w) as f32, (cx + half_w) as f32));
    } else {
        let w0 = (overlay.trace_widths_m[0] * px_per_m).clamp(26.0, board_rect.width() as f64 * 0.26);
        let w1 = (overlay.trace_widths_m[1] * px_per_m).clamp(26.0, board_rect.width() as f64 * 0.26);
        let gap = (pair_gap * px_per_m).clamp(16.0, board_rect.width() as f64 * 0.22);
        let total_px = w0 + gap + w1;
        let a0 = cx - 0.5 * total_px;
        let a1 = a0 + w0;
        let b0 = a1 + gap;
        let b1 = b0 + w1;
        traces.push((a0 as f32, a1 as f32));
        traces.push((b0 as f32, b1 as f32));
    }

    let (guards, via_centers_x, via_half_width_px) = if let Some(g) = overlay.guard {
        let gap_px = (g.gap_m * px_per_m).clamp(12.0, 36.0) as f32;
        let left_hi = (traces[0].0 - gap_px).max(board_rect.left() + 14.0);
        let right_lo = (traces.last()?.1 + gap_px).min(board_rect.right() - 14.0);
        let (left_lo, right_hi) = match g.guard_width_m {
            Some(gw) => {
                let gw_px = (gw * px_per_m).max(16.0) as f32;
                (
                    (left_hi - gw_px).max(board_rect.left()),
                    (right_lo + gw_px).min(board_rect.right()),
                )
            }
            None => (board_rect.left(), board_rect.right()),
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

fn draw_polarity_badge(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    polarity: char,
    color: Color32,
) {
    let stroke = Stroke::new(1.5, color);
    painter.circle_stroke(center, radius, stroke);
    let arm = radius * 0.55;
    match polarity {
        '+' => {
            painter.line_segment(
                [Pos2::new(center.x - arm, center.y), Pos2::new(center.x + arm, center.y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x, center.y - arm), Pos2::new(center.x, center.y + arm)],
                stroke,
            );
        }
        '-' => {
            painter.line_segment(
                [Pos2::new(center.x - arm, center.y), Pos2::new(center.x + arm, center.y)],
                stroke,
            );
        }
        _ => {
            painter.circle_filled(center, 2.0, color);
        }
    }
}

fn draw_dashed_h_line(painter: &egui::Painter, x0: f32, x1: f32, y: f32, color: Color32) {
    let stroke = Stroke::new(0.8, color);
    let mut x = x0.min(x1);
    let end = x0.max(x1);
    while x < end {
        let next = (x + 4.0).min(end);
        painter.line_segment([Pos2::new(x, y), Pos2::new(next, y)], stroke);
        x += 7.0;
    }
}

fn trace_top_span_px(x0: f32, x1: f32, w_bot_m: f64, w_top_m: f64) -> (f32, f32, bool) {
    if (w_bot_m - w_top_m).abs() <= 1e-9 || w_bot_m <= 1e-12 {
        return (x0, x1, false);
    }
    let bot_px = (x1 - x0).max(1.0);
    let ratio = (w_top_m / w_bot_m).clamp(0.15, 1.0) as f32;
    let raw_inset = 0.5 * bot_px * (1.0 - ratio);
    let min_inset = (bot_px * 0.06).clamp(3.0, 6.0);
    let max_inset = (0.5 * bot_px - 6.0).max(0.0);
    let inset = raw_inset.max(min_inset).min(max_inset);
    (x0 + inset, x1 - inset, inset > 0.5)
}

fn draw_dashed_v_line(painter: &egui::Painter, x: f32, y0: f32, y1: f32, color: Color32) {
    let stroke = Stroke::new(0.8, color);
    let mut y = y0.min(y1);
    let end = y0.max(y1);
    while y < end {
        let next = (y + 3.0).min(end);
        painter.line_segment([Pos2::new(x, y), Pos2::new(x, next)], stroke);
        y += 5.5;
    }
}

fn draw_v_arrow_dimension(
    painter: &egui::Painter,
    x: f32,
    y0: f32,
    y1: f32,
    label: &str,
    color: Color32,
) {
    if (y1 - y0).abs() < 6.0 {
        return;
    }
    let stroke = Stroke::new(1.1, color);
    painter.line_segment([Pos2::new(x, y0 + 1.0), Pos2::new(x, y1 - 1.0)], stroke);
    // Arrowheads
    let ah = 4.0_f32;
    let aw = 2.6_f32;
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(x, y0),
            Pos2::new(x - aw, y0 + ah),
            Pos2::new(x + aw, y0 + ah),
        ],
        color,
        Stroke::NONE,
    ));
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(x, y1),
            Pos2::new(x - aw, y1 - ah),
            Pos2::new(x + aw, y1 - ah),
        ],
        color,
        Stroke::NONE,
    ));
    painter.text(
        Pos2::new(x - 5.0, 0.5 * (y0 + y1)),
        Align2::RIGHT_CENTER,
        label,
        FontId::proportional(12.0),
        color,
    );
}

fn draw_h_arrow_dimension(
    painter: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    label: &str,
    color: Color32,
    above: bool,
) {
    if (x1 - x0).abs() < 8.0 {
        return;
    }
    let stroke = Stroke::new(1.1, color);
    painter.line_segment([Pos2::new(x0 + 1.0, y), Pos2::new(x1 - 1.0, y)], stroke);
    let ah = 4.0_f32;
    let aw = 2.6_f32;
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(x0, y),
            Pos2::new(x0 + ah, y - aw),
            Pos2::new(x0 + ah, y + aw),
        ],
        color,
        Stroke::NONE,
    ));
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(x1, y),
            Pos2::new(x1 - ah, y - aw),
            Pos2::new(x1 - ah, y + aw),
        ],
        color,
        Stroke::NONE,
    ));
    let (ty, align) = if above {
        (y - 4.0, Align2::CENTER_BOTTOM)
    } else {
        (y + 4.0, Align2::CENTER_TOP)
    };
    painter.text(
        Pos2::new(0.5 * (x0 + x1), ty),
        align,
        label,
        FontId::proportional(12.0),
        color,
    );
}

fn dielectric_stripe_fill(kind: DielectricKind, stripe_idx: usize, dark: bool) -> Color32 {
    let pal = PcbMaterialPalette::of(dark);
    match kind {
        DielectricKind::SolderMask => pal.soldermask,
        DielectricKind::Dielectric => {
            if stripe_idx.is_multiple_of(2) {
                pal.core
            } else {
                pal.prepreg
            }
        }
    }
}

fn layer_swatch_color(
    kind: &StackupLayerKind,
    stripe_idx: usize,
    is_active_sig: bool,
    dark: bool,
) -> Color32 {
    let pal = PcbMaterialPalette::of(dark);
    match kind {
        StackupLayerKind::Copper { role, .. } => match role {
            CopperRole::Signal if is_active_sig => pal.copper_signal,
            CopperRole::Signal => pal.copper_signal.gamma_multiply(0.88),
            CopperRole::Plane => pal.copper_plane,
        },
        StackupLayerKind::Dielectric { kind, .. } => dielectric_stripe_fill(*kind, stripe_idx, dark),
    }
}

/// Square icon-only action button (`22×22`) used beside parameter inputs so search (`🔍`) and
/// dielectric preset (`▾`) buttons match the `22 px` input height and stay identically sized.
const PARAM_ICON_BTN_SIZE: Vec2 = Vec2::splat(22.0);

fn with_optional_outline<R>(
    ui: &mut egui::Ui,
    outline_color: Option<Color32>,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let Some(color) = outline_color else {
        return add_contents(ui);
    };
    ui.scope(|ui| {
        let s = Stroke::new(1.5, color);
        let w = &mut ui.visuals_mut().widgets;
        w.inactive.bg_stroke = s;
        w.hovered.bg_stroke = Stroke::new(1.75, color);
        w.active.bg_stroke = Stroke::new(2.0, color);
        add_contents(ui)
    })
    .inner
}

/// Shared symbolic length parameter row (`H0`, `W`, `S`, `Rb`, …) with `egui::Sides` alignment,
/// an optional dirty-state outline colour, and a square `22×22` `🔍` goal-seek button.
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
    dirty_color: Option<Color32>,
) -> (bool, bool) {
    let mut changed = false;
    let mut search_clicked = false;
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized(
                [36.0, 22.0],
                egui::Label::new(egui::RichText::new(symbol).weak()),
            );
            let mut display = unit.from_m(*value_m);
            let lo = unit.from_m(*range_m.start());
            let hi = unit.from_m(*range_m.end());
            let input_w = ui.available_width().max(54.0);
            let resp = with_optional_outline(ui, dirty_color, |ui| {
                ui.add_sized(
                    [input_w, 22.0],
                    egui::DragValue::new(&mut display)
                        .speed(unit.drag_speed_in_unit())
                        .range(lo..=hi),
                )
            });
            if dirty_color.is_some() {
                resp.clone()
                    .on_hover_text("Modified since last solve — click Calculate to update");
            }
            if resp.changed() {
                *value_m = unit.to_m(display);
                changed = true;
            }
        },
        |ui| {
            let mut btn = egui::Button::new(egui_material_icons::icons::ICON_SEARCH)
                .min_size(PARAM_ICON_BTN_SIZE);
            if is_active_search {
                btn = btn.fill(ui.visuals().selection.bg_fill);
            }
            if ui
                .add_enabled(search_enabled, btn)
                .on_hover_text(format!("Solve {symbol} for target (weighted binary search)"))
                .clicked()
            {
                search_clicked = true;
            }
        },
    );
    (changed, search_clicked)
}

/// Shared symbolic dielectric constant row (`ER0`, `ER1`, …) combining a custom numeric input, a
/// square `22×22` dielectric preset dropdown button (`▾`), an optional dirty-state outline colour,
/// and a square `22×22` `🔍` goal-seek button.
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
    dirty_color: Option<Color32>,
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
                egui::Label::new(egui::RichText::new(symbol).weak()),
            );
            let input_w = ui.available_width().max(54.0);
            let hover = if dirty_color.is_some() {
                format!("Material: {cur_mat_hover} (modified since last solve — click Calculate)")
            } else {
                format!("Material: {cur_mat_hover} (drag/type custom εr or pick a preset)")
            };
            let resp = with_optional_outline(ui, dirty_color, |ui| {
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
            let mut search_btn = egui::Button::new(egui_material_icons::icons::ICON_SEARCH)
                .min_size(PARAM_ICON_BTN_SIZE);
            if is_active_search {
                search_btn = search_btn.fill(ui.visuals().selection.bg_fill);
            }
            if ui
                .add_enabled(search_enabled, search_btn)
                .on_hover_text(format!("Solve {symbol} for target (weighted binary search)"))
                .clicked()
            {
                search_clicked = true;
            }
            ui.spacing_mut().item_spacing.x = 4.0;
            let preset_btn = ui
                .add(
                    egui::Button::new(egui_material_icons::icons::ICON_ARROW_DROP_DOWN)
                        .min_size(PARAM_ICON_BTN_SIZE),
                )
                .on_hover_text(format!(
                    "Select dielectric preset (current: {cur_mat_hover})"
                ));
            egui::Popup::menu(&preset_btn).show(|ui| {
                ui.label(egui::RichText::new("Common PCB Dielectrics").strong());
                ui.separator();
                for &p in &DielectricPreset::ALL {
                    let lbl = format!("{} (εr = {:.2})", p.name(), p.epsilon_r());
                    if ui.button(lbl).clicked() {
                        picked_preset = Some(p);
                        ui.close();
                    }
                }
            });
        },
    );

    if let Some(p) = picked_preset {
        *epsilon_r = p.epsilon_r();
        *material_name = p.name().to_owned();
        changed = true;
    }

    (changed, search_clicked)
}
