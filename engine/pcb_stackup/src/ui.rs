//! Reusable egui widgets for editing and visualising an ordered multi-layer [`PcbStackup`]:
//! - [`compact_stackup_list_ui`]: sleek single-line top-to-bottom layer list (Impedance Lab style).
//! - [`stackup_table_ui`]: detailed inline table editor for standalone stackup editing.
//! - [`stackup_diagram_ui`]: clean 2D schematic cross-section diagram with symbolic dimension
//!   callouts (`T0`, `H1`, `ER1`, `T2`, `H3`, `W`, `S`, `G`), dashed extension lines, arrows,
//!   conformal top solder mask draping, and differential polarity circles.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use egui_material_icons::{MaterialIcon, icons};

use crate::model::{
    CopperContent, CopperWeight, DielectricKind, DielectricPreset,
    LengthUnit, PcbStackup, StackupLayer, StackupLayerKind,
};
use crate::palette::{DielectricAppearance, PcbTheme};

/// Canonical PCB material colour palette shared by all 2D/3D schematics and stackup layer-row
/// accent bars (`transmission_line_2d`, `transmission_line_3d`, `via_25d`, `via_3d`, and future
/// PCB pages).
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

const GLOBAL_PCB_THEME_ID: &str = "global_pcb_theme";

/// Returns the active global [`PcbTheme`] stored in `ctx` (defaults to [`PcbTheme::KiCad`]).
pub fn active_pcb_theme(ctx: &egui::Context) -> PcbTheme {
    ctx.data(|d| {
        d.get_temp::<PcbTheme>(egui::Id::unique(GLOBAL_PCB_THEME_ID))
            .unwrap_or_default()
    })
}

/// Sets the active global [`PcbTheme`] stored in `ctx` so every PCB viewer updates live.
pub fn set_active_pcb_theme(ctx: &egui::Context, theme: PcbTheme) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique(GLOBAL_PCB_THEME_ID), theme));
}

/// Converts a linear/display RGB `[f32; 3]` in `[0, 1]` to an opaque [`egui::Color32`].
pub fn rgb_to_color32(rgb: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

/// Converts an RGBA `[f32; 4]` in `[0, 1]` to an unmultiplied [`egui::Color32`].
pub fn rgba_to_color32(rgba: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

/// Compact dropdown for switching the global [`PcbTheme`] (`KiCad`, `Altium`, `Copper`).
/// Returns `true` when the user changed the theme.
pub fn pcb_theme_picker(ui: &mut egui::Ui) -> bool {
    let mut theme = active_pcb_theme(ui.ctx());
    let prev = theme;
    egui::ComboBox::from_id_salt("global_pcb_theme_picker")
        .width(86.0)
        .selected_text(theme.label())
        .show_ui(ui, |ui| {
            for &candidate in &PcbTheme::ALL {
                ui.selectable_value(&mut theme, candidate, candidate.label());
            }
        })
        .response
        .on_hover_text("PCB stackup & 3D layer colour palette");
    if theme != prev {
        set_active_pcb_theme(ui.ctx(), theme);
        true
    } else {
        false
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
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(8, 3))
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

/// The second layer of broadside traces in a [`DiagramOverlay`]. It is drawn with the copper of the
/// first, upside down and with the polarities swapped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiagramBroadside {
    /// Index of the lower signal layer in `stackup.layers`.
    pub lower_layer: usize,
    /// How far it is moved sideways, labelled `BS`.
    pub offset_m: f64,
}

/// Signal-conductor schematic overlay drawn on top of the active signal layer in
/// [`stackup_diagram_ui`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DiagramOverlay {
    /// Index of the active signal layer in `stackup.layers` (if any).
    pub signal_layer: Option<usize>,
    /// Trace widths in metres (1 for single-ended, 2 for differential pair).
    pub trace_widths_m: Vec<f64>,
    /// Optional upper (top) trace widths in metres for etched trapezoidal traces (`W0`).
    /// When empty or equal to `trace_widths_m[i]`, traces are drawn as rectangles. Guards get the
    /// same slope.
    pub trace_top_widths_m: Vec<f64>,
    /// Edge-to-edge gap between traces (when `trace_widths_m.len() >= 2`).
    pub pair_gap_m: Option<f64>,
    /// Optional per-trace polarity (`Some('+')`, `Some('-')`, `Some('0')`, or `None`).
    pub trace_polarities: Vec<Option<char>>,
    /// Optional coplanar guard traces / flood and stitching vias on the signal layer.
    pub guard: Option<DiagramGuard>,
    /// Draws the copper on a second signal layer too.
    pub broadside: Option<DiagramBroadside>,
    /// Nearest reference plane below `signal_layer` (for stitching via span).
    pub ref_plane_below: Option<usize>,
    /// Nearest reference plane above `signal_layer` (for stripline stitching via span).
    pub ref_plane_above: Option<usize>,
    /// When `false` (default), draws crisp symbolic callouts (`T0`, `H1`, `ER1`, `W`, `S`).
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
    /// Signal traces with ground poured round them.
    PouredSignal,
    Dielectric,
    Plane,
}

impl CompactLayerType {
    fn from_kind(kind: &StackupLayerKind) -> Self {
        match kind {
            StackupLayerKind::Copper { content, .. } => {
                if content.is_plane() {
                    Self::Plane
                } else if content.has_ground() {
                    Self::PouredSignal
                } else {
                    Self::Signal
                }
            }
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
            Self::PouredSignal => "Sig + GND",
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
            Self::Signal => stackup.set_copper_content(idx, CopperContent::SIGNAL, tracked_sig),
            Self::PouredSignal => {
                stackup.set_copper_content(idx, CopperContent::SIGNAL_AND_GROUND, tracked_sig)
            }
            Self::Plane => stackup.set_copper_content(idx, CopperContent::GROUND, tracked_sig),
        }
    }
}

const BROADSIDE_LOCK_HINT: &str =
    "Broadside traces need exactly two signal layers. Turn off Broadside to change them.";

/// Sleek single-line ordered PCB layer list enforcing non-adjacent copper layers, automatic
/// dielectric striping, and surface-only solder mask.
///
/// Without an `active_signal_layer` (for a via, which runs through them all) every copper layer
/// shows its `T` number; with one, only the signal layers do.
pub fn compact_stackup_list_ui(
    ui: &mut egui::Ui,
    stackup: &mut PcbStackup,
    selected_layer: &mut Option<usize>,
    active_signal_layer: Option<usize>,
) -> StackupTableResponse {
    layer_list_ui(ui, stackup, selected_layer, active_signal_layer, None)
}

/// [`compact_stackup_list_ui`] for broadside traces: the stackup keeps its two signal layers, with
/// no ground between them (see [`PcbStackup::broadside_layers`]).
pub fn broadside_stackup_list_ui(
    ui: &mut egui::Ui,
    stackup: &mut PcbStackup,
    selected_layer: &mut Option<usize>,
) -> StackupTableResponse {
    let signals = stackup.broadside_layers().ok();
    layer_list_ui(ui, stackup, selected_layer, signals.map(|[upper, _]| upper), signals)
}

/// `broadside` are the two signal layers that have to stay.
fn layer_list_ui(
    ui: &mut egui::Ui,
    stackup: &mut PcbStackup,
    selected_layer: &mut Option<usize>,
    active_signal_layer: Option<usize>,
    broadside: Option<[usize; 2]>,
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
        let is_broadside_sig = broadside.is_some_and(|signals| signals.contains(&idx));
        let is_active_sig = tracked_sig == Some(idx) || is_broadside_sig;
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
        let cu_ord = (0..idx).filter(|&i| stackup.layers[i].is_copper()).count();
        let swatch = layer_swatch_color(
            &stackup.layers[idx],
            cu_ord,
            stripe_idx,
            is_active_sig,
            dark,
            active_pcb_theme(ui.ctx()),
        );

        // Symbols take the number of the layer's row.
        let layer = &stackup.layers[idx];
        let sym_tag = if layer.is_dielectric() {
            format!("H{idx}/ER{idx}")
        } else if layer.is_signal() || active_signal_layer.is_none() {
            format!("T{idx}")
        } else {
            "GND".to_owned()
        };

        let can_up = stackup.can_move_up(idx);
        let can_down = stackup.can_move_down(idx);
        let can_del = stackup.can_remove_layer(idx) && !is_broadside_sig;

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
                    if broadside.is_some() {
                        &[]
                    } else {
                        &[CompactLayerType::Signal, CompactLayerType::PouredSignal, CompactLayerType::Plane]
                    }
                } else if is_surface {
                    &[CompactLayerType::Dielectric, CompactLayerType::SolderMask]
                } else {
                    &[CompactLayerType::Dielectric]
                };

                if options.is_empty() {
                    ui.label(cur_type.label()).on_hover_text(BROADSIDE_LOCK_HINT);
                } else if options.len() == 1 {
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
                    [56.0, 18.0],
                    egui::Label::new(egui::RichText::new(sym_tag).weak()),
                );
                if ui
                    .add_enabled(can_up, icon_button(icons::ICON_ARROW_UPWARD))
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
                    .add_enabled(can_down, icon_button(icons::ICON_ARROW_DOWNWARD))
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
                    .add_enabled(can_del, icon_button(icons::ICON_CLOSE))
                    .on_hover_text("Remove layer")
                    .on_disabled_hover_text(if is_broadside_sig {
                        BROADSIDE_LOCK_HINT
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
        if ui
            .add_enabled(broadside.is_none(), egui::Button::new("+ Signal").small())
            .on_disabled_hover_text(BROADSIDE_LOCK_HINT)
            .clicked()
        {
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
            let mut insert_at = selected_layer
                .map(|i| (i + 1).min(stackup.layers.len()))
                .unwrap_or(stackup.layers.len());
            // Ground between broadside traces would shield them, so it goes below both
            if let Some([upper, lower]) = stackup.broadside_layers().ok().filter(|_| broadside.is_some())
                && insert_at > upper
                && insert_at <= lower
            {
                insert_at = lower + 1;
            }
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
            let default_t = stackup
                .layers
                .iter()
                .find(|l| l.is_copper())
                .map_or(0.035e-3, |l| l.thickness_m);
            stackup.layers.insert(
                insert_at,
                StackupLayer::signal("Signal", default_t),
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
            let default_t = stackup
                .layers
                .iter()
                .find(|l| l.is_copper())
                .map_or(0.035e-3, |l| l.thickness_m);
            stackup.layers.insert(
                insert_at,
                StackupLayer::plane("GND", default_t),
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

    let mut next_cu_ord = 0usize;
    for (idx, layer) in stackup.layers.iter_mut().enumerate() {
        let is_selected = *selected_layer == Some(idx);
        let is_active_sig = tracked_sig == Some(idx);
        let cu_ord = next_cu_ord;
        if layer.is_copper() {
            next_cu_ord += 1;
        }
        let swatch = layer_swatch_color(
            layer,
            cu_ord,
            idx,
            is_active_sig,
            dark,
            active_pcb_theme(ui.ctx()),
        );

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
            .corner_radius(8.0)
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
                            .add_enabled(layer_count > 1, icon_button(icons::ICON_CLOSE))
                            .on_hover_text("Remove layer")
                            .clicked()
                        {
                            pending_delete = Some(idx);
                        }
                        if ui
                            .add_enabled(idx + 1 < layer_count, icon_button(icons::ICON_ARROW_DOWNWARD))
                            .on_hover_text("Move down")
                            .clicked()
                        {
                            pending_move_down = Some(idx);
                        }
                        if ui
                            .add_enabled(idx > 0, icon_button(icons::ICON_ARROW_UPWARD))
                            .on_hover_text("Move up")
                            .clicked()
                        {
                            pending_move_up = Some(idx);
                        }
                    });
                });

                ui.horizontal_wrapped(|ui| {
                    match &mut layer.kind {
                        StackupLayerKind::Copper { content, .. } => {
                            egui::ComboBox::from_id_salt(("pcb_stackup_role", idx))
                                .width(84.0)
                                .selected_text(content.label())
                                .show_ui(ui, |ui| {
                                    for &c in &CopperContent::ALL {
                                        if ui.selectable_value(content, c, c.label()).changed() {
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
/// dimension callouts (`T0`, `H1`, `ER1`, `T2`, `H3`, `W`, `S`, `G`), dashed extension lines,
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
    let hovered_layer = paint_stackup_diagram(
        ui,
        canvas_rect,
        stackup,
        unit,
        overlay,
        *selected_layer,
        response.hover_pos(),
    );
    if response.clicked() {
        *selected_layer = hovered_layer;
    }
    if let Some(idx) = hovered_layer {
        let layer = &stackup.layers[idx];
        response.on_hover_ui_at_pointer(|ui| {
            ui.strong(format!("L{idx}: {}", layer.name));
            match &layer.kind {
                StackupLayerKind::Copper {
                    content,
                    conductivity_s_m,
                } => {
                    ui.label(format!("Copper ({})", content.label()));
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

/// Paints the diagram of [`stackup_diagram_ui`] into `canvas_rect`, which takes no input. It needs
/// about 280 × 180 points to be legible.
///
/// Returns the layer under `hover_pos`, which is drawn highlighted like `selected_layer`.
pub fn paint_stackup_diagram(
    ui: &egui::Ui,
    canvas_rect: Rect,
    stackup: &PcbStackup,
    unit: LengthUnit,
    overlay: &DiagramOverlay,
    selected_layer: Option<usize>,
    hover_pos: Option<Pos2>,
) -> Option<usize> {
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
        return None;
    }

    // Reserve left margin for vertical T0/H1/T2 dimension arrows and top margin for conformal mask / W0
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
        return None;
    }

    let is_mask = |idx: usize| {
        matches!(
            stackup.layers.get(idx).map(|l| &l.kind),
            Some(StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. })
        )
    };
    // A SolderMask directly above or below a signal layer flows conformally around its copper
    let mut rows: Vec<SignalRowPx> = Vec::new();
    if let Some(layer) = overlay.signal_layer {
        let above = layer.checked_sub(1).filter(|&idx| is_mask(idx));
        let below = Some(layer + 1)
            .filter(|&idx| above.is_none() && overlay.broadside.is_none() && is_mask(idx));
        let layout = compute_signal_x_layout(board_rect, overlay, -0.5);
        rows.push(SignalRowPx { layer, mask: above.or(below), faces_down: false, layout });
    }
    if let Some(DiagramBroadside { lower_layer, .. }) = overlay.broadside {
        let mask = Some(lower_layer + 1).filter(|&idx| is_mask(idx));
        let layout = compute_signal_x_layout(board_rect, overlay, 0.5);
        rows.push(SignalRowPx { layer: lower_layer, mask, faces_down: true, layout });
    }
    let is_conformal_mask = |idx: usize| rows.iter().any(|row| row.mask == Some(idx));

    // Compute clean schematic heights per layer
    let n = stackup.layers.len();
    let raw_weights: Vec<f32> = stackup
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if is_conformal_mask(i) {
                // Conformal mask height above the trace is shown as a clean top band
                26.0
            } else {
                match l.kind {
                    StackupLayerKind::Copper { content, .. } => {
                        if content.is_plane() { 16.0 } else { 34.0 }
                    }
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

    // Around broadside traces there has to be room for the labels: the widths and, below them, BS
    // between the layers, and W0 above the copper. The lower cover is as high as the upper one.
    let mut min_heights = vec![0.0_f32; n];
    if let [upper, lower] = rows.as_slice() {
        let core = upper.layer + 1..lower.layer;
        let core_w: f32 = raw_weights[core.clone()].iter().sum();
        let core_min_h = if overlay.show_numeric_values { 76.0 } else { 54.0 };
        for i in core {
            min_heights[i] = core_min_h * raw_weights[i] / core_w;
        }
        for i in [upper.layer.wrapping_sub(1), lower.layer + 1] {
            if has_taper && i < n && !is_conformal_mask(i) {
                min_heights[i] = 28.0;
            }
        }
    }
    let mut scale_y = 1.45_f32;
    for _ in 0..3 {
        // The layers that are not at their least height share what is left
        let (mut fixed_h, mut free_w) = (0.0, 0.0);
        for (&w, &min_h) in raw_weights.iter().zip(&min_heights) {
            if w * scale_y < min_h {
                fixed_h += min_h;
            } else {
                free_w += w;
            }
        }
        scale_y = ((board_rect.height() - fixed_h) / free_w.max(1.0)).clamp(0.1, scale_y);
    }
    let heights = raw_weights.iter().zip(&min_heights).map(|(w, min_h)| (w * scale_y).max(*min_h));
    let rendered_h: f32 = heights.clone().sum();
    let y_start = board_rect.center().y - 0.5 * rendered_h;

    let mut layer_rects = Vec::with_capacity(n);
    let mut cur_y = y_start;
    for h in heights {
        layer_rects.push(Rect::from_min_max(
            Pos2::new(board_rect.left(), cur_y),
            Pos2::new(board_rect.right(), cur_y + h),
        ));
        cur_y += h;
    }

    // Pointer hit-test for layer selection & hover tooltips
    let hovered_layer = hover_pos.and_then(|p| {
        layer_rects
            .iter()
            .enumerate()
            .find(|(_, r)| p.y >= r.top() && p.y <= r.bottom() && p.x >= canvas_rect.left() && p.x <= canvas_rect.right())
            .map(|(i, _)| i)
    });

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
    let mask_fill = dielectric_stripe_fill(DielectricKind::SolderMask, "Solder Mask", "Mask", 0, dark);

    // 1. Draw layers
    let mut diel_stripe = 0usize;
    for (idx, (layer, rect)) in stackup.layers.iter().zip(&layer_rects).enumerate() {
        let is_selected = selected_layer == Some(idx);
        let is_hovered = hovered_layer == Some(idx);
        let signal_row = rows.iter().find(|row| row.layer == idx);

        if is_conformal_mask(idx) {
            // Drawn together with its signal layer so the mask wraps conformally around traces!
            continue;
        }

        match &layer.kind {
            StackupLayerKind::Dielectric {
                epsilon_r,
                kind,
                material,
            } => {
                let stripe = diel_stripe;
                if *kind == DielectricKind::Dielectric {
                    diel_stripe += 1;
                }
                let fill = dielectric_stripe_fill(*kind, material, &layer.name, stripe, dark);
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
                    && stackup.layers[idx].is_dielectric()
                {
                    let er_text = if overlay.show_numeric_values {
                        format!("εr = {epsilon_r:.2}")
                    } else {
                        format!("ER{idx}")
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
            StackupLayerKind::Copper { content, .. } => match content.is_plane() {
                true => {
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
                false => {
                    // If a SolderMask sits directly adjacent (above or below) this signal layer,
                    // coat the board and every trace and guard with it.
                    let copper = || {
                        signal_row.iter().flat_map(|r| &r.layout).flat_map(|l| &l.copper)
                    };
                    let faces_down = signal_row.is_some_and(|r| r.faces_down);
                    // The wide and the narrow side of the copper
                    let (y_base, y_top) = if faces_down {
                        (rect.top(), rect.bottom())
                    } else {
                        (rect.bottom(), rect.top())
                    };
                    if let Some(m_idx) = signal_row.and_then(|r| r.mask) {
                        // On the bare board the mask is as thick as on the copper
                        let cap = layer_rects[m_idx];
                        let mask_is_above = m_idx < idx;
                        let base_h = cap.height().min(rect.height());
                        let base = if mask_is_above {
                            rect.with_min_y(rect.bottom() - base_h)
                        } else {
                            rect.with_max_y(rect.top() + base_h)
                        };
                        painter.rect_filled(base, 0.0, mask_fill);
                        for piece in copper() {
                            let pts = if mask_is_above != faces_down {
                                let y_mask = if faces_down { cap.bottom() } else { cap.top() };
                                piece.mask_outline(y_base, y_top, y_mask, board_rect.x_range())
                            } else {
                                let x = piece.x.map(|x| x.clamp(board_rect.left(), board_rect.right()));
                                let r = Rect::from_x_y_ranges(x[0]..=x[1], rect.top()..=cap.bottom());
                                vec![r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()]
                            };
                            painter.add(Shape::convex_polygon(pts, mask_fill, Stroke::NONE));
                        }
                        if stackup.layers[m_idx].is_dielectric() {
                            let mask_er = stackup.layers[m_idx].epsilon_r().unwrap_or(3.5);
                            let er_text = if overlay.show_numeric_values {
                                format!("εr = {mask_er:.2}")
                            } else {
                                format!("ER{m_idx}")
                            };
                            // A flood covers the mask on the board, but not the mask on itself
                            let covered = copper().any(|c| c.x[0] < rect.left() + 8.0);
                            let y = if covered { cap.center().y } else { base.center().y };
                            painter.text(
                                Pos2::new(rect.left() + 8.0, y),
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
                    } else if signal_row.is_some() {
                        // Embedded copper lies in the dielectric that covers it, other copper in air
                        let is_embedded = idx > 0
                            && stackup.layers[idx - 1].is_dielectric()
                            && stackup.layers.get(idx + 1).is_some_and(|l| l.is_dielectric());
                        let row_bg = if is_embedded {
                            let cover = if faces_down { idx + 1 } else { idx - 1 };
                            // Solder mask isn't striped
                            let stripe = (0..cover)
                                .filter(|&i| stackup.layers[i].is_dielectric() && !is_mask(i))
                                .count();
                            let (mat, lname) = match &stackup.layers[cover].kind {
                                StackupLayerKind::Dielectric { material, .. } => {
                                    (material.as_str(), stackup.layers[cover].name.as_str())
                                }
                                _ => ("FR-4", ""),
                            };
                            dielectric_stripe_fill(DielectricKind::Dielectric, mat, lname, stripe, dark)
                        } else {
                            bg
                        };
                        painter.rect_filled(*rect, 0.0, row_bg);
                    }

                    // Draw coplanar guards & active signal traces
                    if let Some(layout) = signal_row.and_then(|r| r.layout.as_ref()) {
                        for piece in &layout.copper {
                            painter.add(Shape::convex_polygon(
                                piece.outline(y_base, y_top),
                                cu_fill,
                                Stroke::new(1.2, cu_stroke),
                            ));
                        }
                        for (trace, polarity) in layout.traces().zip(&overlay.trace_polarities) {
                            let [tx0, tx1] = trace.top_x();
                            let center =
                                Pos2::new(0.5 * (trace.x[0] + trace.x[1]), rect.center().y);
                            if let Some(polarity) = polarity
                                && (tx1 - tx0) >= 18.0
                                && rect.height() >= 16.0
                            {
                                let polarity = match polarity {
                                    '+' if faces_down => '-',
                                    '-' if faces_down => '+',
                                    sign => *sign,
                                };
                                draw_polarity_badge(
                                    &painter,
                                    center,
                                    (rect.height() * 0.34).clamp(6.0, 10.5),
                                    polarity,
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
        (overlay.signal_layer, overlay.guard, rows.first().and_then(|r| r.layout.as_ref()))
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

    // 3. Left-margin vertical dimension arrows (T0, H1, T2, ...) with dashed extension lines
    let dim_x = board_rect.left() - 10.0;
    let ext_left = canvas_rect.left() + 6.0;
    for (idx, (layer, rect)) in stackup.layers.iter().zip(&layer_rects).enumerate() {
        let label = if layer.is_dielectric() {
            if overlay.show_numeric_values {
                unit.format(layer.thickness_m)
            } else {
                format!("H{idx}")
            }
        } else if rows.iter().any(|row| row.layer == idx) {
            if overlay.show_numeric_values {
                if layer.thickness_m == 0.0 {
                    "PEC".to_owned()
                } else {
                    unit.format(layer.thickness_m)
                }
            } else {
                format!("T{idx}")
            }
        } else {
            continue;
        };

        // Dashed horizontal extension lines at top & bottom of this layer
        let [mut ext_top, mut ext_bottom] = [board_rect.left(); 2];
        if let Some(row) = rows.iter().find(|row| row.mask == Some(idx)) {
            // Extend to the mask on the leftmost copper
            let outer = if row.layer > idx { &mut ext_top } else { &mut ext_bottom };
            let copper = row.layout.iter().flat_map(|l| &l.copper);
            *outer = copper.map(|c| c.top_x()[0]).reduce(f32::min).unwrap_or(*outer);
        }
        let ext_col = ink.gamma_multiply(0.45);
        draw_dashed_h_line(&painter, ext_left, ext_top, rect.top(), ext_col);
        draw_dashed_h_line(&painter, ext_left, ext_bottom, rect.bottom(), ext_col);

        draw_v_arrow_dimension(&painter, dim_x, rect.top(), rect.bottom(), &label, ink);
    }

    // 4. Widths at the bottom (W, CW) and gaps (S, CS) below the copper, widths at the top (W0, CW0)
    //    above it. Broadside traces have the same on both layers, so only the upper one shows them.
    if let Some(SignalRowPx { layer, mask, layout: Some(layout), .. }) = rows.first()
        && let Some(&sig_rect) = layer_rects.get(*layer)
    {
        let arrow_y = sig_rect.bottom() + 9.0;
        let top_y = match *mask {
            Some(m_idx) if m_idx < *layer => layer_rects[m_idx].top(),
            _ => sig_rect.top(),
        };
        let top_arrow_y = top_y - 9.0;
        let dim_col = if dark {
            Color32::from_rgb(240, 244, 248)
        } else {
            Color32::from_rgb(16, 20, 26)
        };
        // Values are wider than most gaps, so those get a row of their own
        let gap_arrow_y = if overlay.show_numeric_values { arrow_y + 20.0 } else { arrow_y };
        let drop_col = dim_col.gamma_multiply(0.5);
        let text = |symbol: &str, value_m: f64| {
            if overlay.show_numeric_values { unit.format(value_m) } else { symbol.to_owned() }
        };

        for piece in &layout.copper {
            // A flood has no width to show
            let Some(width_m) = piece.width_m else { continue };
            let symbol = if piece.is_guard { "CW" } else { "W" };
            for x in piece.x {
                draw_dashed_v_line(&painter, x, sig_rect.bottom(), arrow_y + 4.0, drop_col);
            }
            let [x0, x1] = piece.x;
            draw_h_arrow_dimension(&painter, x0, x1, arrow_y, &text(symbol, width_m), dim_col, false);
            if piece.lean != [0.0; 2] {
                let [x0, x1] = piece.top_x();
                for x in [x0, x1] {
                    draw_dashed_v_line(&painter, x, top_arrow_y - 4.0, sig_rect.top(), drop_col);
                }
                let label = text(&format!("{symbol}0"), width_m - 2.0 * layout.lean_m);
                draw_h_arrow_dimension(&painter, x0, x1, top_arrow_y, &label, dim_col, true);
            }
        }

        // Gaps between neighbours, from left to right
        let mut copper: Vec<&CopperPx> = layout.copper.iter().collect();
        copper.sort_by(|a, b| a.x[0].total_cmp(&b.x[0]));
        for pair in copper.windows(2) {
            let (symbol, gap_m) = if pair.iter().any(|c| c.is_guard) {
                ("CS", overlay.guard.map(|g| g.gap_m))
            } else {
                ("S", overlay.pair_gap_m)
            };
            if let Some(gap_m) = gap_m {
                let (x0, x1) = (pair[0].x[1], pair[1].x[0]);
                for x in [x0, x1] {
                    draw_dashed_v_line(&painter, x, sig_rect.bottom(), gap_arrow_y + 4.0, drop_col);
                }
                let label = text(symbol, gap_m);
                draw_h_arrow_dimension(&painter, x0, x1, gap_arrow_y, &label, dim_col, false);
            }
        }

        // 5. BS from the centre of the leftmost upper trace to that of the one below it
        if let Some(broadside) = overlay.broadside
            && let Some(lower_row) = rows.get(1)
            && let Some(lower_layout) = &lower_row.layout
            && let Some(lower_rect) = layer_rects.get(lower_row.layer)
            && let (Some(upper), Some(lower)) =
                (layout.traces().next(), lower_layout.traces().next())
        {
            let [x0, x1] = [upper, lower].map(|c| 0.5 * (c.x[0] + c.x[1]));
            let y = lower_rect.top() - 9.0;
            // The width of the trace is written below its middle
            draw_dashed_v_line(&painter, x0, (arrow_y + 19.0).min(y), y + 4.0, dim_col);
            draw_dashed_v_line(&painter, x1, y - 4.0, lower_rect.top(), dim_col);
            let x_left = x0.min(x1);
            let label = if broadside.offset_m == 0.0 {
                "BS = 0".to_owned()
            } else {
                draw_h_arrow_dimension(&painter, x_left, x0.max(x1), y, "", dim_col, true);
                text("BS", broadside.offset_m)
            };
            painter.text(
                Pos2::new(x_left + 5.0, y - 2.0),
                Align2::LEFT_BOTTOM,
                label,
                FontId::proportional(12.0),
                dim_col,
            );
        }
    }

    hovered_layer
}

/// A trace or guard as drawn: its edges in pixels.
struct CopperPx {
    is_guard: bool,
    /// Width at the bottom of the copper, or `None` for a flood.
    width_m: Option<f64>,
    /// Left and right edge at the bottom of the copper.
    x: [f32; 2],
    /// How far the left and right side lean inwards from the bottom to the top.
    lean: [f32; 2],
    /// Thickness of the solder mask on the sides.
    side_coat: f32,
}

impl CopperPx {
    fn top_x(&self) -> [f32; 2] {
        [self.x[0] + self.lean[0], self.x[1] - self.lean[1]]
    }

    fn outline(&self, y_base: f32, y_top: f32) -> Vec<Pos2> {
        Self::trapezoid(self.x, self.top_x(), y_base, y_top)
    }

    /// The mask over the copper between `y_base` and `y_top`, up to `y_mask`: an even coat that
    /// keeps the slope.
    fn mask_outline(
        &self,
        y_base: f32,
        y_top: f32,
        y_mask: f32,
        board_x: egui::Rangef,
    ) -> Vec<Pos2> {
        let growth = (y_base - y_mask).abs() / (y_base - y_top).abs().max(1.0);
        let lean = self.lean.map(|l| (l * growth).min(l + self.side_coat));
        let bottom = [self.x[0] - self.side_coat, self.x[1] + self.side_coat];
        let top = [bottom[0] + lean[0], bottom[1] - lean[1]];
        let clip = |x: [f32; 2]| x.map(|x| board_x.clamp(x));
        Self::trapezoid(clip(bottom), clip(top), y_base, y_mask)
    }

    fn trapezoid(bottom: [f32; 2], top: [f32; 2], y_bottom: f32, y_top: f32) -> Vec<Pos2> {
        vec![
            Pos2::new(top[0], y_top),
            Pos2::new(top[1], y_top),
            Pos2::new(bottom[1], y_bottom),
            Pos2::new(bottom[0], y_bottom),
        ]
    }
}

/// A signal layer that is drawn with its copper.
struct SignalRowPx {
    layer: usize,
    /// The solder mask that is drawn around the copper.
    mask: Option<usize>,
    /// Whether the narrow side of the copper is at the bottom.
    faces_down: bool,
    layout: Option<SignalXLayout>,
}

struct SignalXLayout {
    /// Traces from left to right, then the guards.
    copper: Vec<CopperPx>,
    /// How far the sides of the copper lean in, in metres.
    lean_m: f64,
    via_centers_x: Option<[f32; 2]>,
    via_half_width_px: f32,
}

impl SignalXLayout {
    fn traces(&self) -> impl Iterator<Item = &CopperPx> {
        self.copper.iter().filter(|c| !c.is_guard)
    }
}

/// Broadside copper is moved by `side` times the offset.
fn compute_signal_x_layout(
    board_rect: Rect,
    overlay: &DiagramOverlay,
    side: f64,
) -> Option<SignalXLayout> {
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
    let offset_m = overlay.broadside.map_or(0.0, |b| b.offset_m);
    let nominal_board_y = (offset_m.abs() + sig_total + guard_pad + sig_total.max(1.0e-3) * 1.15).max(1e-6);
    let px_per_m = (board_rect.width() as f64) / nominal_board_y;
    let offset_px = if offset_m == 0.0 {
        0.0
    } else {
        let widest = (board_rect.width() as f64 * 0.2).max(26.0);
        offset_m.signum() * (offset_m.abs() * px_per_m).clamp(26.0, widest)
    };
    let cx = board_rect.center().x as f64 + side * offset_px;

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
        let gap_px = (g.gap_m * px_per_m).clamp(24.0, 36.0) as f32;
        let left_hi = (traces[0].0 - gap_px).max(board_rect.left() + 14.0);
        let right_lo = (traces.last()?.1 + gap_px).min(board_rect.right() - 14.0);
        let (left_lo, right_hi) = match g.guard_width_m {
            Some(gw) => {
                // Room for the dielectric's symbol between the guard and the edge of the board
                let room = (left_hi - board_rect.left()).min(board_rect.right() - right_lo);
                let widest = (room - 36.0).max(24.0);
                let gw_px = ((gw * px_per_m).max(30.0) as f32).min(widest);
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

    let w_bot_m = overlay.trace_widths_m[0];
    let w_top_m = overlay.trace_top_widths_m.first().copied().unwrap_or(w_bot_m);
    let lean = trace_lean_px(traces[0].1 - traces[0].0, w_bot_m, w_top_m);
    let side_coat = 5.0;
    let mut copper: Vec<CopperPx> = traces
        .iter()
        .zip(&overlay.trace_widths_m)
        .map(|(&(x0, x1), &width_m)| CopperPx {
            is_guard: false,
            width_m: Some(width_m),
            x: [x0, x1],
            lean: [lean; 2],
            side_coat,
        })
        .collect();
    if let (Some(guard), Some(spans)) = (overlay.guard, guards) {
        for (side, (x0, x1)) in spans.into_iter().enumerate() {
            let mut lean = [lean.min(0.4 * (x1 - x0)); 2];
            if guard.guard_width_m.is_none() {
                // The outer side of a flood is the edge of the drawing
                lean[side] = 0.0;
            }
            let width_m = guard.guard_width_m;
            copper.push(CopperPx { is_guard: true, width_m, x: [x0, x1], lean, side_coat });
        }
    }

    Some(SignalXLayout {
        copper,
        lean_m: 0.5 * (w_bot_m - w_top_m),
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

/// How far each side of a trace `bot_px` wide leans in, large enough to see.
fn trace_lean_px(bot_px: f32, w_bot_m: f64, w_top_m: f64) -> f32 {
    if (w_bot_m - w_top_m).abs() <= 1e-9 || w_bot_m <= 1e-12 {
        return 0.0;
    }
    let ratio = (w_top_m / w_bot_m).clamp(0.15, 1.0) as f32;
    let lean = 0.5 * bot_px * (1.0 - ratio);
    let visible = (bot_px * 0.06).clamp(3.0, 6.0);
    lean.max(visible).min((0.5 * bot_px - 6.0).max(0.0))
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

fn dielectric_stripe_fill(
    kind: DielectricKind,
    material: &str,
    layer_name: &str,
    stripe_idx: usize,
    dark: bool,
) -> Color32 {
    let pal = PcbMaterialPalette::of(dark);
    match DielectricAppearance::classify(kind, material, layer_name, stripe_idx, false) {
        DielectricAppearance::SolderMask => pal.soldermask,
        DielectricAppearance::Polyimide => {
            if dark {
                Color32::from_rgb(184, 136, 36)
            } else {
                Color32::from_rgb(224, 174, 48)
            }
        }
        DielectricAppearance::Air => {
            if dark {
                Color32::from_rgb(46, 54, 66)
            } else {
                Color32::from_rgb(220, 228, 236)
            }
        }
        DielectricAppearance::Core => pal.core,
        DielectricAppearance::Inner => pal.prepreg,
    }
}

fn layer_swatch_color(
    layer: &StackupLayer,
    cu_ord: usize,
    stripe_idx: usize,
    is_active_sig: bool,
    dark: bool,
    theme: PcbTheme,
) -> Color32 {
    let pcb_pal = theme.palette();
    match &layer.kind {
        StackupLayerKind::Copper { content, .. } if content.is_plane() => {
            rgb_to_color32(pcb_pal.copper_rgb(cu_ord, true))
        }
        StackupLayerKind::Copper { .. } if is_active_sig => {
            rgb_to_color32(pcb_pal.copper_rgb(cu_ord, false))
        }
        StackupLayerKind::Copper { .. } => {
            rgb_to_color32(pcb_pal.copper_rgb(cu_ord, false)).gamma_multiply(0.88)
        }
        StackupLayerKind::Dielectric { kind, material, .. } => {
            dielectric_stripe_fill(*kind, material, &layer.name, stripe_idx, dark)
        }
    }
}

/// A button with just an icon, filled only on hover.
fn icon_button(icon: MaterialIcon) -> egui::Button<'static> {
    egui::Button::new(icon).small().frame_when_inactive(false)
}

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

/// Shared symbolic length parameter row (`H1`, `W`, `S`, `Rb`, …) with `egui::Sides` alignment,
/// an optional dirty-state outline colour, and a `🔍` goal-seek button.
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
                [36.0, 24.0],
                egui::Label::new(egui::RichText::new(symbol).weak()),
            );
            let mut display = unit.from_m(*value_m);
            let lo = unit.from_m(*range_m.start());
            let hi = unit.from_m(*range_m.end());
            let input_w = ui.available_width().max(54.0);
            let resp = with_optional_outline(ui, dirty_color, |ui| {
                ui.add_sized(
                    [input_w, 24.0],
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
            let mut btn = icon_button(icons::ICON_SEARCH);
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

/// Shared symbolic dielectric constant row (`ER1`, `ER3`, …) combining a custom numeric input, a
/// dielectric preset dropdown button (`▾`), an optional dirty-state outline colour,
/// and a `🔍` goal-seek button.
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
                [36.0, 24.0],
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
                    [input_w, 24.0],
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
            let mut search_btn = icon_button(icons::ICON_SEARCH);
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
                    icon_button(icons::ICON_ARROW_DROP_DOWN),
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
