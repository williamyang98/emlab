//! Clean 2D schematic pre-vis diagrams for `via_3d`:
//! - [`via_top_diagram_ui`]: top-down `X–Y` radial view (barrel, pad, antipad, return vias,
//!   and entry/exit microstrip feeds).
//! - [`via_side_diagram_ui`]: vertical `X–Z` cross-section (stackup, drill span, antipad cutouts,
//!   backdrilled holes, signal barrel and stubs, pads, and stitching rods).

use std::f64::consts::PI;

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use pcb_stackup::{DielectricKind, LengthUnit, StackupLayerKind, ui::PcbMaterialPalette};
use visualiser_ui::ui::Palette;

use crate::{RingAngles, ViaConfig, ViaShape, ViaTopology};

/// Renders the top-down `X–Y` view of `config`, zoomed onto the via, its clearances and its
/// return vias. The return vias can be dragged round their ring: that switches the ring to manual
/// placement, moves a via's mirror image with it when the ring is mirrored, and leaves a via that
/// meets something drawn in red (the config then fails validation, so nothing runs). Returns
/// `true` when a drag changed `config_mut`.
pub fn via_top_diagram_ui(
    ui: &mut egui::Ui,
    config_mut: &mut ViaConfig,
    unit: LengthUnit,
    show_numeric: bool,
) -> bool {
    let config: &ViaConfig = config_mut;
    let avail = ui.available_size();
    // Squarish, so the view frames the via rather than the length of the traces.
    let side = avail.x.max(200.0);
    let desired = Vec2::new(side, (0.78 * side).clamp(200.0, 340.0));
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    let frame = ui.painter_at(rect);
    let painter = frame.clone();
    let pal = Palette::of_ui(ui);
    let pcb = PcbMaterialPalette::of_ui(ui);

    let bg = pal.well;
    let ink = pal.text;
    let border_col = pal.border;
    let core_fill = pcb.core;
    let cu_fill = pcb.copper_signal;
    let plane_cu = pcb.copper_plane;
    let cu_stroke = pcb.copper_stroke;

    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, border_col), StrokeKind::Inside);

    // Header row (kept cleanly above board_box)
    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        "Top View (X–Y)",
        FontId::proportional(10.5),
        pal.text_muted,
    );

    let top_header_h = 22.0;
    let bot_footer_h = 18.0;
    let board_box = Rect::from_min_max(
        Pos2::new(rect.left() + 10.0, rect.top() + top_header_h),
        Pos2::new(rect.right() - 10.0, rect.bottom() - bot_footer_h),
    );
    // Board contents are cut off at the frame: the traces run on past it.
    let painter = painter.with_clip_rect(board_box);
    let center = board_box.center();
    let half_p_m = 0.5 * config.via_pitch_m().unwrap_or(0.0);
    let dogbone_dx_m = config.dogbone_dx_m().unwrap_or(0.0);
    let radial_m = config
        .antipad_radius_m
        .max(0.5 * config.pad_diameter_m)
        .max(config.barrel_radius_m)
        .max(
            config
                .return_vias
                .as_ref()
                .map_or(0.0, |r| r.radius_m + r.via.reach_m()),
        )
        .max(0.3e-3);

    // One scale on both axes, framing the via's features (its ring, clearances and dogbones)
    // with a small margin. The traces are cut off at the edge.
    let max_y_m = 1.08 * (half_p_m + radial_m);
    // Far enough out to show the nearest fence vias too.
    let fence_m = config.fence().map_or(0.0, |f| {
        let (vx, yc) = config.via_centre();
        let s = f.via.half_width_m();
        config
            .fence_positions()
            .iter()
            .map(|&(x, y)| ((x - vx).abs() + s).max((y - yc).abs() + s))
            .fold(f64::INFINITY, f64::min)
    });
    let fence_m = if fence_m.is_finite() { fence_m } else { 0.0 };
    let max_x_m = 1.08 * radial_m.max(dogbone_dx_m + 0.5 * config.pad_diameter_m).max(fence_m);
    let max_y_m = max_y_m.max(1.08 * fence_m);
    let px_per_m_y = ((0.5 * board_box.height()).max(28.0) as f64) / max_y_m;
    let px_per_m_x = ((0.5 * board_box.width()).max(28.0) as f64) / max_x_m;
    let px_per_m = px_per_m_y.min(px_per_m_x);
    let max_px = board_box.width().max(board_box.height());

    // Subtle ground plane background with antipad cutout(s) showing core dielectric
    painter.rect_filled(board_box, 3.0, pcb.plane_top_flood);
    painter.rect_stroke(
        board_box,
        3.0,
        Stroke::new(0.8, cu_stroke.gamma_multiply(0.55)),
        StrokeKind::Inside,
    );

    let ra_px = ((config.antipad_radius_m * px_per_m) as f32).clamp(8.0, max_px);
    let pad_r_px = ((0.5 * config.pad_diameter_m * px_per_m) as f32).clamp(6.0, max_px);
    let rb_px = ((config.barrel_radius_m * px_per_m) as f32).clamp(3.5, pad_r_px.max(5.0));
    let half_p_px = (half_p_m * px_per_m) as f32;

    let via_centers: Vec<Pos2> = match config.topology {
        ViaTopology::SingleEnded => vec![center],
        ViaTopology::Differential { .. } => vec![
            Pos2::new(center.x, center.y - half_p_px), // +Y is up on screen
            Pos2::new(center.x, center.y + half_p_px), // -Y is down on screen
        ],
    };

    // Antipad clearance(s) (green core dielectric)
    for &vc in &via_centers {
        painter.circle_filled(vc, ra_px, core_fill);
    }
    match config.topology {
        ViaTopology::SingleEnded => {
            draw_dashed_circle(&painter, center, ra_px, ink.gamma_multiply(0.65));
        }
        ViaTopology::Differential { via_pitch_m, .. } => {
            if config.antipad_radius_m > 0.5 * via_pitch_m {
                let alpha = (0.5 * via_pitch_m / config.antipad_radius_m)
                    .clamp(-1.0, 1.0)
                    .asin() as f32;
                let span = std::f32::consts::PI + 2.0 * alpha;
                draw_dashed_arc(
                    &painter,
                    via_centers[0],
                    ra_px,
                    -alpha,
                    -alpha + span,
                    ink.gamma_multiply(0.65),
                );
                draw_dashed_arc(
                    &painter,
                    via_centers[1],
                    ra_px,
                    std::f32::consts::PI - alpha,
                    std::f32::consts::PI - alpha + span,
                    ink.gamma_multiply(0.65),
                );
            } else {
                for &vc in &via_centers {
                    draw_dashed_circle(&painter, vc, ra_px, ink.gamma_multiply(0.65));
                }
            }
        }
    }

    // Entry L1 microstrip(s) (left -> via, with optional 45° dogbone) and exit L4 (via -> right, faint)
    let trace_w_m = config.resolved_trace_width_m().unwrap_or(0.5e-3);
    let tw_px = ((trace_w_m * px_per_m) as f32).clamp(4.0, 28.0);
    let half_tw = 0.5 * tw_px;
    let dogbone_px = (dogbone_dx_m * px_per_m) as f32;

    let trace_ys_px: Vec<f32> = match config.topology {
        ViaTopology::SingleEnded => vec![center.y],
        ViaTopology::Differential { trace_gap_m, .. } => {
            let half_t = (0.5 * (trace_w_m + trace_gap_m) * px_per_m) as f32;
            vec![center.y - half_t, center.y + half_t]
        }
    };

    let x_elbow_in = (center.x - dogbone_px).max(board_box.left() + 8.0);
    let x_elbow_out = (center.x + dogbone_px).min(board_box.right() - 8.0);

    // Ground pour on the entry layer, with its channel along the traces and the pad clearance.
    let entry_poured = config.entry_signal_idx().is_some_and(|i| config.pour_layer_indices().contains(&i));
    if entry_poured {
        let pour = config.pour;
        // Cleared copper shows the dielectric below, as the antipads do.
        let flood = core_fill;
        let g_px = ((pour.trace_gap_m * px_per_m) as f32).max(2.0);
        painter.rect_filled(board_box.shrink(1.0), 3.0, plane_cu);
        let (lo, hi) = trace_ys_px
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &y| (a.min(y), b.max(y)));
        let channel = Rect::from_min_max(
            Pos2::new(board_box.left() + 1.0, lo - half_tw - g_px),
            Pos2::new(x_elbow_in, hi + half_tw + g_px),
        );
        painter.rect_filled(channel, 0.0, flood);
        if dogbone_px > 1.0 {
            for (&vc, &ty) in via_centers.iter().zip(&trace_ys_px) {
                draw_thick_segment(
                    &painter,
                    Pos2::new(x_elbow_in, ty),
                    vc,
                    tw_px + 2.0 * g_px,
                    flood,
                    flood,
                );
                painter.circle_filled(Pos2::new(x_elbow_in, ty), half_tw + g_px, flood);
            }
        }
        let clear_px = (((0.5 * config.pad_diameter_m + pour.pad_gap_m) * px_per_m) as f32)
            .max(pad_r_px + 2.0);
        for &vc in &via_centers {
            painter.circle_filled(vc, clear_px, flood);
            draw_dashed_circle(&painter, vc, ra_px, ink.gamma_multiply(0.65));
        }
        let g_lbl = if show_numeric {
            format!("G {}", unit.format(pour.trace_gap_m))
        } else {
            "G".to_owned()
        };
        painter.text(
            Pos2::new(board_box.left() + 6.0, lo - half_tw - g_px - 2.0),
            Align2::LEFT_BOTTOM,
            g_lbl,
            FontId::proportional(10.0),
            ink,
        );
    }

    // Exit L4 traces (faint, underneath)
    for (&vc, &ty) in via_centers.iter().zip(&trace_ys_px) {
        let exit_rect = Rect::from_min_max(
            Pos2::new(x_elbow_out, ty - half_tw),
            Pos2::new(board_box.right(), ty + half_tw),
        );
        painter.rect_filled(exit_rect, 0.0, cu_fill.gamma_multiply(0.42));
        painter.rect_stroke(
            exit_rect,
            0.0,
            Stroke::new(0.8, cu_stroke.gamma_multiply(0.5)),
            StrokeKind::Inside,
        );
        if dogbone_px > 1.0 {
            draw_thick_segment(
                &painter,
                vc,
                Pos2::new(x_elbow_out, ty),
                tw_px,
                cu_fill.gamma_multiply(0.42),
                cu_stroke.gamma_multiply(0.5),
            );
        }
    }

    // Entry L1 traces (solid, on top)
    for (&vc, &ty) in via_centers.iter().zip(&trace_ys_px) {
        let entry_rect = Rect::from_min_max(
            Pos2::new(board_box.left(), ty - half_tw),
            Pos2::new(x_elbow_in, ty + half_tw),
        );
        painter.rect_filled(entry_rect, 0.0, cu_fill);
        painter.rect_stroke(
            entry_rect,
            0.0,
            Stroke::new(1.0, cu_stroke),
            StrokeKind::Inside,
        );
        if dogbone_px > 1.0 {
            draw_thick_segment(
                &painter,
                Pos2::new(x_elbow_in, ty),
                vc,
                tw_px,
                cu_fill,
                cu_stroke,
            );
        }
    }

    // Pads and signal barrels (with + / - polarity markers in differential mode)
    for (idx, &vc) in via_centers.iter().enumerate() {
        painter.circle_filled(vc, pad_r_px, cu_fill);
        painter.circle_stroke(vc, pad_r_px, Stroke::new(1.0, cu_stroke));
        painter.circle_filled(vc, rb_px, cu_fill.linear_multiply(0.82));
        painter.circle_stroke(vc, rb_px, Stroke::new(1.3, ink));
        if config.is_differential() {
            let sym = if idx == 0 { "+" } else { "−" };
            painter.text(
                vc,
                Align2::CENTER_CENTER,
                sym,
                FontId::proportional((rb_px * 1.45).clamp(9.0, 14.0)),
                ink,
            );
        }
    }

    // Stitching fence, where it would go before snapping to the grid.
    if let Some(fence) = config.fence() {
        let (vx, yc) = config.via_centre();
        let s_px = ((fence.via.half_width_m() * px_per_m) as f32).max(1.5);
        for (x, y) in config.fence_positions() {
            let p = Pos2::new(
                center.x + ((x - vx) * px_per_m) as f32,
                center.y - ((y - yc) * px_per_m) as f32,
            );
            match fence.via.shape {
                ViaShape::Square => {
                    let sq = Rect::from_center_size(p, Vec2::splat(2.0 * s_px));
                    painter.rect_filled(sq, 0.0, plane_cu);
                    painter.rect_stroke(sq, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
                }
                ViaShape::Round => {
                    painter.circle_filled(p, s_px, plane_cu);
                    painter.circle_stroke(p, s_px, Stroke::new(0.9, cu_stroke));
                }
            }
            painter.circle_filled(p, 0.4 * s_px, core_fill);
        }
    }

    // Return vias: a dashed ring round each barrel, and the vias where they are placed. Drawn at
    // true scale, so a via sits where the pointer drags it.
    let mut drag_to: Option<(RingDrag, f64)> = None;
    let mut footer_note: Option<(String, bool)> = None;
    if let Some(ring) = &config.return_vias {
        let rc_px = (ring.radius_m * px_per_m) as f32;
        let rr_px = ((ring.via.half_width_m() * px_per_m) as f32).max(2.0);
        for &vc in &via_centers {
            draw_dashed_circle(&painter, vc, rc_px, ink.gamma_multiply(0.45));
        }

        let positions = config.return_via_positions_rel();
        let problems = config.return_via_problems();
        let screen: Vec<Pos2> = positions
            .iter()
            .map(|&(dx, dy)| {
                Pos2::new(center.x + (dx * px_per_m) as f32, center.y - (dy * px_per_m) as f32)
            })
            .collect();
        let n_plus = if config.is_differential() { positions.len() / 2 } else { positions.len() };

        // Dragging: pick the via under the pointer, then follow the pointer's angle round the
        // barrel it belongs to.
        let drag_id = response.id.with("ring_drag");
        let pointer = response.hover_pos().or(response.interact_pointer_pos());
        let hovered = pointer.and_then(|pp| {
            screen
                .iter()
                .enumerate()
                .filter(|(_, p)| p.distance(pp) <= rr_px + 5.0)
                .min_by(|a, b| a.1.distance(pp).total_cmp(&b.1.distance(pp)))
                .map(|(i, _)| i)
        });
        if response.drag_started()
            && let (Some(i), Ok(deg)) = (hovered, config.return_via_angles_deg())
        {
            let plus_i = if i < n_plus { i } else { i - n_plus };
            ui.data_mut(|d| d.insert_temp(drag_id, RingDrag::start(&deg, plus_i, i >= n_plus)));
        }
        let dragging: Option<RingDrag> = ui.data(|d| d.get_temp(drag_id));
        if let (Some(drag), true, Some(pp)) = (dragging, response.dragged(), pointer) {
            let c = via_centers[usize::from(drag.on_minus)];
            let mut deg = f64::from((c.y - pp.y).atan2(pp.x - c.x)).to_degrees();
            if drag.on_minus {
                deg = -deg;
            }
            drag_to = Some((drag, (deg * 2.0).round() / 2.0));
        }
        if response.drag_stopped() {
            ui.data_mut(|d| d.remove::<RingDrag>(drag_id));
        }
        if hovered.is_some() || dragging.is_some() {
            ui.ctx().set_cursor_icon(if dragging.is_some() {
                egui::CursorIcon::Grabbing
            } else {
                egui::CursorIcon::Grab
            });
        }

        let dragged_screen = dragging.map(|d| d.index);
        for (i, &p) in screen.iter().enumerate() {
            let bad = problems.get(i).is_some_and(Option::is_some);
            let rod_col = if bad { pal.fail } else { plane_cu };
            let plus_i = if i < n_plus { i } else { i - n_plus };
            let active = hovered == Some(i) || dragged_screen == Some(plus_i);
            let cu_stroke = if active { ink } else { cu_stroke };
            match ring.via.shape {
                ViaShape::Round => {
                    painter.circle_filled(p, rr_px, rod_col);
                    painter.circle_stroke(p, rr_px, Stroke::new(1.1, cu_stroke));
                }
                ViaShape::Square => {
                    let sq = Rect::from_center_size(p, Vec2::splat(2.0 * rr_px));
                    painter.rect_filled(sq, 0.0, rod_col);
                    painter.rect_stroke(sq, 0.0, Stroke::new(1.1, cu_stroke), StrokeKind::Inside);
                }
            }
            // The plated hole, so a via reads as one on the pour too.
            painter.circle_filled(p, 0.4 * rr_px, core_fill);
        }
        let cage = ring;
        // Ring radius callout
        let arc_origin = via_centers[0];
        let ang = -PI * 0.25;
        let tip = Pos2::new(
            arc_origin.x + rc_px * (ang.cos() as f32),
            arc_origin.y + rc_px * (ang.sin() as f32),
        );
        painter.line_segment([arc_origin, tip], Stroke::new(1.0, ink));
        let rc_lbl = if show_numeric {
            unit.format(cage.radius_m)
        } else {
            "Rc".to_owned()
        };
        painter.text(
            Pos2::new(tip.x + 4.0, tip.y - 2.0),
            Align2::LEFT_BOTTOM,
            rc_lbl,
            FontId::proportional(10.5),
            ink,
        );

        // The hovered via's problem, else the first one, else how many there are.
        let n = positions.len();
        let pick = hovered
            .and_then(|i| problems.get(i).cloned().flatten())
            .or_else(|| problems.iter().flatten().next().cloned());
        footer_note = Some(match (n, pick) {
            (0, _) => (
                config
                    .return_via_angles_deg()
                    .err()
                    .unwrap_or_else(|| "no room for return vias".to_owned()),
                true,
            ),
            (_, Some(why)) => (format!("a return via {why}"), true),
            (n, None) => (format!("{n} return vias · drag to move"), false),
        });
    }
    if let Some((note, bad)) = &footer_note {
        frame.text(
            Pos2::new(rect.left() + 8.0, rect.bottom() - 4.0),
            Align2::LEFT_BOTTOM,
            note,
            FontId::proportional(10.0),
            if *bad { pal.fail } else { ui.visuals().weak_text_color() },
        );
    }

    // Differential pitch & trace gap callouts
    if let ViaTopology::Differential {
        via_pitch_m,
        trace_gap_m,
    } = config.topology
    {
        let p_lbl = if show_numeric {
            format!("P {}", unit.format(via_pitch_m))
        } else {
            "P".to_owned()
        };
        let s_lbl = if show_numeric {
            format!("S {}", unit.format(trace_gap_m))
        } else {
            "S".to_owned()
        };
        frame.text(
            Pos2::new(rect.right() - 8.0, rect.bottom() - 4.0),
            Align2::RIGHT_BOTTOM,
            format!("{p_lbl} · {s_lbl}"),
            FontId::proportional(10.0),
            ink,
        );
    } else {
        // Antipad radius callout (bottom-right)
        let ra_lbl = if show_numeric {
            format!("Ra {}", unit.format(config.antipad_radius_m))
        } else {
            "Ra".to_owned()
        };
        painter.text(
            Pos2::new(center.x + ra_px * 0.72 + 4.0, center.y + ra_px * 0.72 + 2.0),
            Align2::LEFT_TOP,
            ra_lbl,
            FontId::proportional(10.5),
            ink,
        );
    }

    // Barrel radius label top-right (in header row, cleanly above board_box)
    let rb_lbl = if show_numeric {
        format!("Rb {}", unit.format(config.barrel_radius_m))
    } else {
        "Rb".to_owned()
    };
    frame.text(
        Pos2::new(rect.right() - 8.0, rect.top() + 6.0),
        Align2::RIGHT_TOP,
        rb_lbl,
        FontId::proportional(10.5),
        ink,
    );

    match drag_to {
        Some((drag, deg)) => drag.apply(config_mut, deg),
        None => false,
    }
}

/// A return via being dragged: its index in the `+` ring (or the only one), whether the pointer
/// holds its `−` mirror image instead, and, when the ring is mirrored, the via that mirrors it
/// (or that it sits on the trace axis, its own mirror image).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RingDrag {
    index: usize,
    pub(crate) on_minus: bool,
    partner: Option<usize>,
    on_axis: bool,
}

impl RingDrag {
    pub(crate) fn start(deg: &[f64], index: usize, on_minus: bool) -> Self {
        let wrap = |a: f64| (a + 180.0).rem_euclid(360.0) - 180.0;
        let a = deg[index];
        Self {
            index,
            on_minus,
            partner: (0..deg.len()).find(|&j| j != index && wrap(deg[j] + a).abs() < 0.75),
            on_axis: wrap(a).abs() < 0.75 || wrap(a - 180.0).abs() < 0.75,
        }
    }

    /// Moves the via to `deg` (and its mirror image), switching the ring to manual placement.
    pub(crate) fn apply(self, config: &mut ViaConfig, deg: f64) -> bool {
        let placed = config.return_via_angles_deg();
        let mirror = !config.is_differential()
            && config.return_vias.as_ref().is_some_and(|r| r.mirror);
        let Some(ring) = &mut config.return_vias else {
            return false;
        };
        if let RingAngles::Auto { .. } = ring.angles {
            let Ok(placed) = placed else {
                return false;
            };
            ring.angles = RingAngles::Explicit(placed);
        }
        let RingAngles::Explicit(angles) = &mut ring.angles else {
            return false;
        };
        let Some(slot) = angles.get(self.index).copied() else {
            return false;
        };
        let mut new = deg.rem_euclid(360.0);
        if mirror && self.on_axis {
            // Its own mirror image: it may only swap sides along the trace axis.
            new = if (new - 180.0).abs() < 90.0 { 180.0 } else { 0.0 };
        }
        if (new - slot.rem_euclid(360.0)).abs() < 1e-9 {
            return false;
        }
        angles[self.index] = new;
        if mirror && let Some(j) = self.partner {
            angles[j] = (360.0 - new).rem_euclid(360.0);
        }
        true
    }
}

/// Renders the vertical `X–Z` side cross-section diagram of the 4-layer via transition.
pub fn via_side_diagram_ui(
    ui: &mut egui::Ui,
    config: &ViaConfig,
    unit: LengthUnit,
    show_numeric: bool,
) {
    let avail = ui.available_size();
    let desired = Vec2::new(avail.x.max(200.0), avail.y.clamp(245.0, 310.0));
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    let pal = Palette::of_ui(ui);
    let pcb = PcbMaterialPalette::of_ui(ui);

    let bg = pal.well;
    let ink = pal.text;
    let witness_col = pal.text_muted;
    let border_col = pal.border;
    let prepreg_fill = pcb.prepreg;
    let core_fill = pcb.core;
    let antipad_fill = pcb.antipad_fill;
    let cu_fill = pcb.copper_signal;
    let plane_fill = pcb.copper_plane;
    let cu_stroke = pcb.copper_stroke;

    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, border_col), StrokeKind::Inside);

    let is_diff = config.is_differential();
    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        if is_diff {
            "Side View (Y–Z)"
        } else {
            "Side View (X–Z)"
        },
        FontId::proportional(10.5),
        pal.text_muted,
    );

    let left_m = if show_numeric { 68.0 } else { 44.0 };
    let right_m = 14.0;
    let top_m = 24.0;
    let bot_m = if config.return_vias.is_some() { 68.0 } else { 52.0 };

    let board = Rect::from_min_max(
        Pos2::new(rect.left() + left_m, rect.top() + top_m),
        Pos2::new(rect.right() - right_m, rect.bottom() - bot_m),
    );
    if board.width() < 60.0 || board.height() < 60.0 {
        return;
    }

    // Dynamic top-to-bottom visual band heights for arbitrary N-layer `config.stackup.layers`.
    let n_layers = config.stackup.layers.len();
    if n_layers == 0 {
        return;
    }
    let bands: Vec<(usize, f64, f32)> = config
        .stackup
        .layers
        .iter()
        .enumerate()
        .map(|(idx, layer)| {
            let (phys, min_h) = match layer.kind {
                StackupLayerKind::Copper { .. } => (0.04e-3_f64, 8.0_f32),
                StackupLayerKind::Dielectric {
                    kind: DielectricKind::SolderMask,
                    ..
                } => (layer.thickness_m.clamp(0.01e-3, 0.2e-3), 12.0_f32),
                StackupLayerKind::Dielectric { .. } => {
                    (layer.thickness_m.clamp(0.15e-3, 4.0e-3), 20.0_f32)
                }
            };
            (idx, phys, min_h)
        })
        .collect();

    let total_min_h: f32 = bands.iter().map(|b| b.2).sum();
    let total_phys: f64 = bands.iter().map(|b| b.1).sum::<f64>().max(1e-9);
    let extra_h = (board.height() - total_min_h).max(0.0);
    let scale_down = if total_min_h > board.height() {
        board.height() / total_min_h
    } else {
        1.0
    };

    let mut layer_ys: Vec<(f32, f32)> = Vec::with_capacity(n_layers);
    let mut cur_y = board.top();
    for &(_, phys, min_h) in &bands {
        let h = min_h * scale_down + extra_h * (phys / total_phys) as f32;
        layer_ys.push((cur_y, cur_y + h));
        cur_y += h;
    }

    let entry_idx = config.entry_signal_idx();
    let exit_idx = config.exit_signal_idx();
    let drill = config.drill_indices();
    let is_drilled = |idx: usize| drill.is_some_and(|(top, bottom)| (top..=bottom).contains(&idx));
    // Screen `y` of a board height `z`, through the (unevenly scaled) layer bands.
    let spans = config.layer_z_spans().unwrap_or_default();
    let z_to_y = |z: f64| -> f32 {
        let copper = spans.iter().enumerate().find(|&(i, &(lo, hi))| {
            config.stackup.layers[i].is_copper() && z >= lo - 1e-12 && z <= hi + 1e-12
        });
        let layer = copper.or_else(|| {
            spans
                .iter()
                .enumerate()
                .find(|&(_, &(lo, hi))| z >= lo - 1e-12 && z <= hi + 1e-12)
        });
        let Some((i, &(lo, hi))) = layer else {
            return if spans.first().is_some_and(|s| z > s.1) {
                board.top()
            } else {
                board.bottom()
            };
        };
        let (yt, yb) = layer_ys[i];
        if hi - lo <= 1e-15 {
            0.5 * (yt + yb)
        } else {
            yb + (yt - yb) * ((z - lo) / (hi - lo)) as f32
        }
    };
    let (y_barrel_top, y_barrel_bot) = config.barrel_z_range().map_or(
        (
            entry_idx.map_or(board.top(), |i| layer_ys[i].0),
            exit_idx.map_or(board.bottom(), |i| layer_ys[i].1),
        ),
        |(lo, hi)| (z_to_y(hi), z_to_y(lo)),
    );

    let cx = board.center().x;
    let half_p_m = 0.5 * config.via_pitch_m().unwrap_or(0.0);
    let max_x_m = half_p_m
        + config
            .antipad_radius_m
            .max(0.5 * config.pad_diameter_m)
            .max(
                config
                    .return_vias
                    .as_ref()
                    .map_or(0.0, |r| r.radius_m + r.via.reach_m()),
            )
            .max(0.8e-3);
    let px_per_m = ((board.width() * 0.38) as f64) / max_x_m;

    let rb_px = ((config.barrel_radius_m * px_per_m) as f32).clamp(3.5, 18.0);
    let pad_r_px = ((0.5 * config.pad_diameter_m * px_per_m) as f32).clamp(rb_px + 2.5, 28.0);
    let ra_px = ((config.antipad_radius_m * px_per_m) as f32).clamp(rb_px + 5.0, board.width() * 0.34);
    let half_p_px = (half_p_m * px_per_m) as f32;

    // 1. Dielectrics & optional surface soldermask bands + ER labels
    let er_col = pcb.on_dielectric_text;
    let mut diel_stripe = 0usize;
    for (idx, layer) in config.stackup.layers.iter().enumerate() {
        let (yt, yb) = layer_ys[idx];
        let band = Rect::from_min_max(Pos2::new(board.left(), yt), Pos2::new(board.right(), yb));
        match layer.kind {
            StackupLayerKind::Dielectric {
                epsilon_r, kind, ..
            } => {
                let di = config.stackup.dielectric_symbol_index(idx).unwrap_or(idx);
                let er_lbl = if show_numeric {
                    format!("εr {:.2}", epsilon_r)
                } else {
                    format!("ER{di}")
                };
                if kind == DielectricKind::SolderMask {
                    painter.rect_filled(band, 0.0, pcb.soldermask);
                    painter.text(
                        Pos2::new(board.left() + 6.0, band.center().y),
                        Align2::LEFT_CENTER,
                        er_lbl,
                        FontId::proportional(9.5),
                        Color32::WHITE,
                    );
                } else {
                    let fill = if diel_stripe.is_multiple_of(2) {
                        prepreg_fill
                    } else {
                        core_fill
                    };
                    diel_stripe += 1;
                    painter.rect_filled(band, 0.0, fill);
                    painter.text(
                        Pos2::new(board.left() + 6.0, band.center().y),
                        Align2::LEFT_CENTER,
                        er_lbl,
                        FontId::proportional(10.0),
                        er_col,
                    );
                }
            }
            StackupLayerKind::Copper { .. } => {
                // A surface feed layer shows air beside its trace; any other copper band is
                // filled.
                let copper = config.copper_indices();
                let surface = copper.first() == Some(&idx) || copper.last() == Some(&idx);
                let feed = Some(idx) == entry_idx || Some(idx) == exit_idx;
                if !(feed && surface) {
                    painter.rect_filled(band, 0.0, antipad_fill);
                }
            }
        }
    }

    // 2. GND planes: solid where the drill misses them, with antipad cutout(s) where it passes.
    let outer_ra_px = (half_p_px + ra_px).min(board.width() * 0.42);
    for p_idx in (0..n_layers).filter(|&i| config.stackup.layers[i].is_plane()) {
        let (yt, yb) = layer_ys[p_idx];
        if !is_drilled(p_idx) {
            let g = Rect::from_min_max(Pos2::new(board.left(), yt), Pos2::new(board.right(), yb));
            painter.rect_filled(g, 0.0, plane_fill);
            painter.rect_stroke(g, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
            continue;
        }
        let left_gnd = Rect::from_min_max(Pos2::new(board.left(), yt), Pos2::new(cx - outer_ra_px, yb));
        let right_gnd = Rect::from_min_max(Pos2::new(cx + outer_ra_px, yt), Pos2::new(board.right(), yb));
        for g in [left_gnd, right_gnd] {
            if g.width() > 1.0 {
                painter.rect_filled(g, 0.0, plane_fill);
                painter.rect_stroke(g, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
            }
        }
        if is_diff && half_p_px > ra_px + 1.5 {
            let mid_gnd = Rect::from_min_max(
                Pos2::new(cx - (half_p_px - ra_px), yt),
                Pos2::new(cx + (half_p_px - ra_px), yb),
            );
            painter.rect_filled(mid_gnd, 0.0, plane_fill);
            painter.rect_stroke(mid_gnd, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
        }
    }

    // 3. Entry & exit signal copper (traces + pads in X–Z, or twin pads in Y–Z)
    if let (Some(e_idx), Some(x_idx)) = (entry_idx, exit_idx) {
        let (y_e_top, y_e_bot) = layer_ys[e_idx];
        let (y_x_top, y_x_bot) = layer_ys[x_idx];
        if is_diff {
            for side in [-1.0_f32, 1.0_f32] {
                let bx = cx + side * half_p_px;
                for (yt, yb) in [(y_e_top, y_e_bot), (y_x_top, y_x_bot)] {
                    let pad = Rect::from_min_max(Pos2::new(bx - pad_r_px, yt), Pos2::new(bx + pad_r_px, yb));
                    painter.rect_filled(pad, 0.5, cu_fill);
                    painter.rect_stroke(pad, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
                }
            }
        } else {
            let l1_trace = Rect::from_min_max(Pos2::new(board.left(), y_e_top), Pos2::new(cx + pad_r_px, y_e_bot));
            let l4_trace = Rect::from_min_max(Pos2::new(cx - pad_r_px, y_x_top), Pos2::new(board.right(), y_x_bot));
            for tr in [l1_trace, l4_trace] {
                painter.rect_filled(tr, 0.0, cu_fill);
                painter.rect_stroke(tr, 0.0, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
            }
        }
    }

    // Ground pour on the signal layers, beside the via where the cut crosses it.
    {
        let pour = config.pour;
        let clear_px = (((0.5 * config.pad_diameter_m + pour.pad_gap_m) * px_per_m) as f32)
            .max(pad_r_px + 2.0);
        for idx in config.pour_layer_indices() {
            let (yt, yb) = layer_ys[idx];
            let (l, r) = (board.left(), board.right());
            // Copper spans along the cut, as (from, to) screen x.
            let mut spans: Vec<(f32, f32)> = Vec::new();
            if !is_drilled(idx) {
                spans.push((l, r));
            } else if is_diff {
                let outer = half_p_px + clear_px;
                spans.push((l, cx - outer));
                spans.push((cx + outer, r));
                if half_p_px > clear_px {
                    spans.push((cx - (half_p_px - clear_px), cx + (half_p_px - clear_px)));
                }
            } else if Some(idx) == entry_idx {
                // The entry trace comes in from the left, so the pour lies right of the via.
                spans.push((cx + clear_px, r));
            } else if Some(idx) == exit_idx {
                spans.push((l, cx - clear_px));
            } else {
                spans.push((l, cx - clear_px));
                spans.push((cx + clear_px, r));
            }
            for (x0, x1) in spans {
                if x1 - x0 > 1.0 {
                    let g = Rect::from_min_max(Pos2::new(x0, yt), Pos2::new(x1, yb));
                    painter.rect_filled(g, 0.0, plane_fill);
                    painter.rect_stroke(g, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
                }
            }
        }
    }

    // 4. Return vias at ±(half_p + Rc), through their drilled layers
    let mut rc_outer_px: Option<f32> = None;
    if let (Some(cage), Some((a, b))) = (&config.return_vias, config.return_via_span_indices()) {
        let y_p_top = layer_ys[a].0;
        let y_p_bot = layer_ys[b].1;
        let rc_px = ((cage.radius_m * px_per_m) as f32).clamp(rb_px + 6.0, board.width() * 0.44 - half_p_px);
        let rr_px = ((cage.via.half_width_m() * px_per_m) as f32).clamp(2.5, 8.0);
        rc_outer_px = Some(half_p_px + rc_px);
        // Vias off the section plane (most through-hole rings, kept clear of the traces) are
        // drawn faded: they sit behind or in front of the cut, not in it.
        let rel = config.return_via_positions_rel();
        let on_cut = |side: f32| {
            rel.iter().any(|&(dx, dy)| {
                let (along, across) = if is_diff { (dy, dx) } else { (dx, dy) };
                across.abs() < 1e-9 && along * f64::from(side) > 0.0
            })
        };
        for side in [-1.0_f32, 1.0_f32] {
            let rx = cx + side * (half_p_px + rc_px);
            let rod = Rect::from_min_max(
                Pos2::new(rx - rr_px, y_p_top),
                Pos2::new(rx + rr_px, y_p_bot),
            );
            if on_cut(side) {
                painter.rect_filled(rod, 0.5, plane_fill);
                painter.rect_stroke(rod, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
            } else {
                painter.rect_filled(rod, 0.5, visualiser_ui::ui::with_alpha(plane_fill, 70));
                painter.rect_stroke(
                    rod,
                    0.5,
                    Stroke::new(1.0, visualiser_ui::ui::with_alpha(cu_stroke, 140)),
                    StrokeKind::Inside,
                );
            }
        }
    }

    // 5. Signal via barrel(s) (entry through exit)
    let barrel_xs: Vec<(f32, Option<&'static str>)> = if is_diff {
        vec![(cx - half_p_px, Some("−")), (cx + half_p_px, Some("+"))]
    } else {
        vec![(cx, None)]
    };
    let board_top_y = layer_ys.first().map_or(board.top(), |s| s.0);
    let board_bot_y = layer_ys.last().map_or(board.bottom(), |s| s.1);
    let barrel_range = config.barrel_z_range();
    for &(bx, _) in &barrel_xs {
        // Backdrilled holes, open to air from the board face to the end of the barrel.
        for (backdrill, y0, y1) in [
            (config.backdrill_top, board_top_y, y_barrel_top),
            (config.backdrill_bottom, y_barrel_bot, board_bot_y),
        ] {
            let Some(bd) = backdrill else {
                continue;
            };
            let r_px = ((config.backdrill_radius_m(&bd) * px_per_m) as f32).max(rb_px + 1.5);
            let hole = Rect::from_min_max(Pos2::new(bx - r_px, y0), Pos2::new(bx + r_px, y1));
            if hole.height() > 0.5 {
                painter.rect_filled(hole, 0.0, bg);
                painter.rect_stroke(hole, 0.0, Stroke::new(0.8, witness_col), StrokeKind::Inside);
            }
        }
        // Capture pads where the barrel ends and kept non-functional pads, off the feed layers.
        for (idx, layer) in config.stackup.layers.iter().enumerate() {
            if !layer.is_signal() || Some(idx) == entry_idx || Some(idx) == exit_idx {
                continue;
            }
            let (Some(z), Some((lo, hi))) = (config.copper_z(idx), barrel_range) else {
                continue;
            };
            let at_end = (z - lo).abs() <= 1e-12 || (z - hi).abs() <= 1e-12;
            let inside = z > lo + 1e-12 && z < hi - 1e-12;
            if at_end || (inside && config.non_functional_pads) {
                let (yt, yb) = layer_ys[idx];
                let pad = Rect::from_min_max(Pos2::new(bx - pad_r_px, yt), Pos2::new(bx + pad_r_px, yb));
                painter.rect_filled(pad, 0.5, cu_fill);
                painter.rect_stroke(pad, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
            }
        }
    }
    for (bx, sym) in barrel_xs {
        let barrel = Rect::from_min_max(
            Pos2::new(bx - rb_px, y_barrel_top),
            Pos2::new(bx + rb_px, y_barrel_bot),
        );
        painter.rect_filled(barrel, 0.5, cu_fill);
        painter.rect_stroke(barrel, 0.5, Stroke::new(1.2, cu_stroke), StrokeKind::Inside);
        if let Some(s) = sym {
            painter.text(
                Pos2::new(bx, y_barrel_top - 4.0),
                Align2::CENTER_BOTTOM,
                s,
                FontId::proportional(11.0),
                ink,
            );
        }
    }

    // Stub labels beside the barrel.
    let barrel_right = cx + half_p_px + rb_px + 4.0;
    for stub in config.stubs() {
        let (Some(entry_z), Some(exit_z)) = (
            entry_idx.and_then(|i| config.copper_z(i)),
            exit_idx.and_then(|i| config.copper_z(i)),
        ) else {
            continue;
        };
        let (z_a, z_b) = match stub.side {
            crate::BoardSide::Top => (entry_z, entry_z + stub.length_m),
            crate::BoardSide::Bottom => (exit_z - stub.length_m, exit_z),
        };
        let y = 0.5 * (z_to_y(z_a) + z_to_y(z_b));
        let label = if show_numeric {
            format!("stub {}", unit.format(stub.length_m))
        } else {
            "stub".to_owned()
        };
        let galley = painter.layout_no_wrap(label, FontId::proportional(9.5), ink);
        let bg_rect = Rect::from_min_size(
            Pos2::new(barrel_right, y - 0.5 * galley.size().y - 1.0),
            Vec2::new(galley.size().x + 6.0, galley.size().y + 2.0),
        );
        painter.rect_filled(bg_rect, 2.0, bg);
        painter.galley(Pos2::new(barrel_right + 3.0, y - 0.5 * galley.size().y), galley, ink);
    }

    // 6. Left-margin vertical dimension arrows for every dielectric / soldermask layer
    let dim_x = board.left() - 8.0;
    for (idx, layer) in config.stackup.layers.iter().enumerate() {
        let Some(di) = config.stackup.dielectric_symbol_index(idx) else {
            continue;
        };
        let (yt, yb) = layer_ys[idx];
        let lbl = if show_numeric {
            unit.format(layer.thickness_m)
        } else {
            format!("H{di}")
        };
        draw_v_dim(&painter, dim_x, yt, yb, &lbl, ink);
    }

    // 8. Bottom horizontal dimension callouts with dashed witness lines, arrowheads & masked labels
    let mut callouts: Vec<(f32, String, f32)> = Vec::new();
    if !is_diff {
        callouts.push((
            rb_px,
            if show_numeric {
                unit.format(2.0 * config.barrel_radius_m)
            } else {
                "2Rb".to_owned()
            },
            14.0,
        ));
        callouts.push((
            pad_r_px,
            if show_numeric {
                unit.format(config.pad_diameter_m)
            } else {
                "Dp".to_owned()
            },
            29.0,
        ));
        callouts.push((
            outer_ra_px,
            if show_numeric {
                unit.format(2.0 * config.antipad_radius_m)
            } else {
                "2Ra".to_owned()
            },
            44.0,
        ));
        if let Some(rc_px) = rc_outer_px
            && let Some(cage) = &config.return_vias
        {
            callouts.push((
                rc_px,
                if show_numeric {
                    unit.format(2.0 * cage.radius_m)
                } else {
                    "2Rc".to_owned()
                },
                59.0,
            ));
        }
    } else {
        callouts.push((
            half_p_px,
            if show_numeric {
                unit.format(config.via_pitch_m().unwrap_or(0.0))
            } else {
                "P".to_owned()
            },
            16.0,
        ));
        callouts.push((
            outer_ra_px,
            if show_numeric {
                format!("Ra {}", unit.format(config.antipad_radius_m))
            } else {
                "P + 2Ra".to_owned()
            },
            34.0,
        ));
        if let Some(rc_px) = rc_outer_px
            && let Some(cage) = &config.return_vias
        {
            callouts.push((
                rc_px,
                if show_numeric {
                    format!("Rc {}", unit.format(cage.radius_m))
                } else {
                    "P + 2Rc".to_owned()
                },
                52.0,
            ));
        }
    }

    let dim_stroke = Stroke::new(1.0, ink);
    let dash_stroke = Stroke::new(0.8, visualiser_ui::ui::with_alpha(witness_col, 150));
    let callout_font = FontId::proportional(9.5);
    for (half_span, label, dy) in callouts {
        if half_span < 3.0 {
            continue;
        }
        let y = board.bottom() + dy;
        let xl = cx - half_span;
        let xr = cx + half_span;
        for x in [xl, xr] {
            let mut wy = board.bottom() + 2.0;
            while wy < y {
                let wy_end = (wy + 3.0).min(y);
                painter.line_segment([Pos2::new(x, wy), Pos2::new(x, wy_end)], dash_stroke);
                wy += 5.5;
            }
        }
        painter.line_segment([Pos2::new(xl, y), Pos2::new(xr, y)], dim_stroke);
        let ah = 3.5_f32;
        painter.line_segment([Pos2::new(xl, y), Pos2::new(xl + ah, y - ah * 0.6)], dim_stroke);
        painter.line_segment([Pos2::new(xl, y), Pos2::new(xl + ah, y + ah * 0.6)], dim_stroke);
        painter.line_segment([Pos2::new(xr, y), Pos2::new(xr - ah, y - ah * 0.6)], dim_stroke);
        painter.line_segment([Pos2::new(xr, y), Pos2::new(xr - ah, y + ah * 0.6)], dim_stroke);

        let galley = painter.layout_no_wrap(label, callout_font.clone(), ink);
        let bg_rect = Rect::from_center_size(
            Pos2::new(cx, y),
            Vec2::new(galley.size().x + 6.0, galley.size().y + 2.0),
        );
        painter.rect_filled(bg_rect, 2.0, bg);
        painter.galley(
            Pos2::new(cx - 0.5 * galley.size().x, y - 0.5 * galley.size().y),
            galley,
            ink,
        );
    }

    // Layer transition tag top-right
    painter.text(
        Pos2::new(rect.right() - 8.0, rect.top() + 6.0),
        Align2::RIGHT_TOP,
        format!(
            "L{} → L{} · {}",
            config.entry_layer + 1,
            config.exit_layer + 1,
            config.via_kind().label()
        ),
        FontId::proportional(10.0),
        pal.text_muted,
    );
}

fn draw_dashed_circle(painter: &egui::Painter, center: Pos2, radius: f32, color: Color32) {
    draw_dashed_arc(painter, center, radius, 0.0, 2.0 * std::f32::consts::PI, color);
}

fn draw_dashed_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_rad: f32,
    end_rad: f32,
    color: Color32,
) {
    let span = (end_rad - start_rad).abs();
    let segs = ((span / (2.0 * std::f32::consts::PI)) * 36.0).round().max(8.0) as usize;
    let stroke = Stroke::new(1.0, color);
    for i in (0..segs).step_by(2) {
        let a0 = start_rad + (end_rad - start_rad) * (i as f32) / (segs as f32);
        let a1 = start_rad + (end_rad - start_rad) * ((i + 1).min(segs) as f32) / (segs as f32);
        // Screen Y is inverted relative to math Y
        let p0 = Pos2::new(center.x + radius * a0.cos(), center.y - radius * a0.sin());
        let p1 = Pos2::new(center.x + radius * a1.cos(), center.y - radius * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
}

fn draw_thick_segment(
    painter: &egui::Painter,
    a: Pos2,
    b: Pos2,
    width: f32,
    fill: Color32,
    stroke_col: Color32,
) {
    let d = b - a;
    let len = d.length();
    if len < 1e-3 {
        return;
    }
    let n = Vec2::new(-d.y / len, d.x / len) * (0.5 * width);
    let quad = vec![a + n, b + n, b - n, a - n];
    painter.add(Shape::convex_polygon(quad, fill, Stroke::new(0.8, stroke_col)));
    painter.circle_filled(a, 0.5 * width, fill);
}

fn draw_v_dim(
    painter: &egui::Painter,
    x: f32,
    y0: f32,
    y1: f32,
    label: &str,
    color: Color32,
) {
    if (y1 - y0).abs() < 8.0 {
        return;
    }
    let stroke = Stroke::new(1.0, color);
    painter.line_segment([Pos2::new(x, y0 + 1.0), Pos2::new(x, y1 - 1.0)], stroke);
    let ah = 3.5_f32;
    let aw = 2.2_f32;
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
        Pos2::new(x - 4.0, 0.5 * (y0 + y1)),
        Align2::RIGHT_CENTER,
        label,
        FontId::proportional(11.0),
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReturnViaRing;

    fn through_ring(angles: RingAngles, mirror: bool) -> ViaConfig {
        ViaConfig {
            return_vias: Some(ReturnViaRing {
                angles,
                mirror,
                ..ReturnViaRing::default()
            }),
            ..ViaConfig::coax_4layer_default()
        }
    }

    fn angles(config: &ViaConfig) -> Vec<f64> {
        match &config.return_vias.as_ref().unwrap().angles {
            RingAngles::Explicit(deg) => deg.clone(),
            RingAngles::Auto { .. } => panic!("still auto"),
        }
    }

    #[test]
    fn dragging_an_auto_via_switches_to_manual_and_moves_its_mirror() {
        let mut config = through_ring(RingAngles::Auto { count: 4 }, true);
        let placed = config.return_via_angles_deg().unwrap();
        let i = placed.iter().position(|&a| a > 0.0 && a < 90.0).unwrap();
        let drag = RingDrag::start(&placed, i, false);
        assert!(drag.partner.is_some() && !drag.on_axis);
        assert!(drag.apply(&mut config, 70.0));
        let deg = angles(&config);
        assert_eq!(deg[i], 70.0);
        assert_eq!(deg[drag.partner.unwrap()], 290.0);
        config.validate().unwrap();

        // Without mirroring only the dragged via moves.
        let mut free = through_ring(RingAngles::Explicit(deg.clone()), false);
        assert!(RingDrag::start(&deg, i, false).apply(&mut free, 60.0));
        let moved = angles(&free);
        assert_eq!(moved[i], 60.0);
        assert_eq!(moved[drag.partner.unwrap()], 290.0);
    }

    #[test]
    fn a_via_on_the_trace_axis_stays_on_it_and_a_bad_spot_is_flagged() {
        let mut config = through_ring(RingAngles::Explicit(vec![90.0, 270.0, 180.0]), true);
        // The via at 180° sits on the entry trace: only it is flagged, and validation fails.
        let problems = config.return_via_problems();
        assert!(problems[0].is_none() && problems[1].is_none());
        assert!(problems[2].as_deref().is_some_and(|p| p.contains("entry trace")), "{problems:?}");
        assert!(config.validate().is_err());

        // Mirrored and its own mirror image, it can only jump to the other end of the axis.
        let drag = RingDrag::start(&angles(&config), 2, false);
        assert!(drag.on_axis);
        assert!(drag.apply(&mut config, 20.0));
        assert_eq!(angles(&config)[2], 0.0);

        // Dragging onto the other via flags the overlap.
        let mut overlap = through_ring(RingAngles::Explicit(vec![90.0, 270.0]), false);
        RingDrag::start(&[90.0, 270.0], 1, false).apply(&mut overlap, 92.0);
        assert!(overlap.return_via_problems()[1].as_deref().is_some_and(|p| p.contains("overlaps")));
    }

    #[test]
    fn dragging_the_minus_ring_moves_the_plus_via_it_mirrors() {
        let mut config = ViaConfig::diff_coax_4layer_default();
        let placed = config.return_via_angles_deg().unwrap();
        let drag = RingDrag::start(&placed, 1, true);
        // The pointer at -80° round the − barrel puts the + via at 80°.
        assert!(drag.apply(&mut config, 80.0));
        assert_eq!(angles(&config)[1], 80.0);
        let pos = config.return_via_positions_rel();
        let n = pos.len() / 2;
        assert!((pos[1].1 + pos[n + 1].1).abs() < 1e-12);
    }

    #[test]
    fn auto_placement_follows_config_changes() {
        let mut config = through_ring(RingAngles::Auto { count: 4 }, true);
        let before = config.return_via_angles_deg().unwrap();
        assert_eq!(before, config.return_via_angles_deg().unwrap());
        // A wider trace narrows the free arcs, so the remembered placement must not be reused.
        config.trace_width = crate::TraceWidth::FixedM(1.2e-3);
        let after = config.return_via_angles_deg().unwrap();
        assert_ne!(before, after);
    }
}
