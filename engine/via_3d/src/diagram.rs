//! Clean 2D schematic pre-vis diagrams for `via_3d`:
//! - [`via_top_diagram_ui`]: top-down `X–Y` radial view (barrel, pad, antipad, stitching cage,
//!   and entry/exit microstrip feeds).
//! - [`via_side_diagram_ui`]: vertical `X–Z` cross-section (L1–L4 stackup, antipad cutouts,
//!   signal barrel, pads, and stitching rods).

use std::f64::consts::PI;

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use pcb_stackup::LengthUnit;

use crate::{ViaConfig, ViaTopology};

/// Renders the top-down `X–Y` radial cage diagram of `config`.
pub fn via_top_diagram_ui(
    ui: &mut egui::Ui,
    config: &ViaConfig,
    unit: LengthUnit,
    show_numeric: bool,
) {
    let avail = ui.available_size();
    let desired = Vec2::new(avail.x.max(200.0), avail.y.clamp(165.0, 215.0));
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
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
    let border_col = ui.visuals().widgets.noninteractive.bg_stroke.color;
    let core_fill = if dark {
        Color32::from_rgb(56, 134, 48)
    } else {
        Color32::from_rgb(122, 230, 56)
    };
    let plane_fill = if dark {
        Color32::from_rgb(168, 132, 42)
    } else {
        Color32::from_rgb(226, 186, 56)
    };
    let cu_fill = if dark {
        Color32::from_rgb(235, 190, 58)
    } else {
        Color32::from_rgb(240, 200, 56)
    };
    let cu_stroke = if dark {
        Color32::from_rgb(120, 86, 16)
    } else {
        Color32::from_rgb(132, 92, 14)
    };

    painter.rect_filled(rect, 5.0, bg);
    painter.rect_stroke(rect, 5.0, Stroke::new(0.8, border_col), StrokeKind::Inside);

    // Corner label
    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
        Align2::LEFT_TOP,
        "Top View (X–Y)",
        FontId::proportional(11.0),
        ui.visuals().weak_text_color(),
    );

    let center = rect.center();
    let half_p_m = 0.5 * config.via_pitch_m().unwrap_or(0.0);
    let dogbone_dx_m = config.dogbone_dx_m().unwrap_or(0.0);
    let radial_m = config
        .antipad_radius_m
        .max(0.5 * config.pad_diameter_m)
        .max(config.barrel_radius_m)
        .max(
            config
                .stitching
                .map_or(0.0, |c| c.cage_radius_m + c.rod_radius_m),
        )
        .max(0.5e-3);
    let max_y_m = half_p_m + radial_m;
    let max_x_m = radial_m.max(dogbone_dx_m + 0.5 * config.pad_diameter_m + 0.2e-3);
    let px_per_m_y = ((rect.height() * 0.39).max(32.0) as f64) / max_y_m;
    let px_per_m_x = ((rect.width() * 0.36).max(32.0) as f64) / max_x_m;
    let px_per_m = px_per_m_y.min(px_per_m_x);
    let max_px = (rect.width().min(rect.height()) * 0.42).max(32.0);

    let board_box = Rect::from_center_size(
        center,
        Vec2::new((rect.width() - 24.0).max(80.0), (rect.height() - 28.0).max(80.0)),
    );
    // Subtle ground plane background with antipad cutout(s) showing core dielectric
    painter.rect_filled(board_box, 3.0, plane_fill.gamma_multiply(0.32));
    painter.rect_stroke(
        board_box,
        3.0,
        Stroke::new(0.7, cu_stroke.gamma_multiply(0.45)),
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

    // Stitching via cage (full circle for single-ended, two outer cylindrical arcs for differential)
    if let Some(cage) = config.stitching {
        let rc_px = ((cage.cage_radius_m * px_per_m) as f32).clamp(10.0, max_px);
        let rr_px = ((cage.rod_radius_m * px_per_m) as f32).clamp(2.5, 13.0);

        match config.topology {
            ViaTopology::SingleEnded => {
                draw_dashed_circle(&painter, center, rc_px, ink.gamma_multiply(0.45));
            }
            ViaTopology::Differential { via_pitch_m, .. } => {
                if cage.cage_radius_m > 0.5 * via_pitch_m {
                    let alpha = (0.5 * via_pitch_m / cage.cage_radius_m)
                        .clamp(-1.0, 1.0)
                        .asin() as f32;
                    let span = std::f32::consts::PI + 2.0 * alpha;
                    draw_dashed_arc(
                        &painter,
                        via_centers[0],
                        rc_px,
                        -alpha,
                        -alpha + span,
                        ink.gamma_multiply(0.55),
                    );
                    draw_dashed_arc(
                        &painter,
                        via_centers[1],
                        rc_px,
                        std::f32::consts::PI - alpha,
                        std::f32::consts::PI - alpha + span,
                        ink.gamma_multiply(0.55),
                    );
                } else {
                    for &vc in &via_centers {
                        draw_dashed_circle(&painter, vc, rc_px, ink.gamma_multiply(0.55));
                    }
                }
            }
        }

        let invalid = config.validate().is_err();
        let rod_col = if invalid {
            Color32::from_rgb(220, 62, 62)
        } else {
            cu_fill
        };

        for (dx, dy) in config.stitching_rod_positions_rel() {
            let p = Pos2::new(
                center.x + (dx * px_per_m) as f32,
                center.y - (dy * px_per_m) as f32,
            );
            painter.circle_filled(p, rr_px, rod_col);
            painter.circle_stroke(p, rr_px, Stroke::new(1.1, cu_stroke));
        }

        // Cage radius callout on upper/main arc
        let arc_origin = via_centers[0];
        let ang = -PI * 0.25;
        let tip = Pos2::new(
            arc_origin.x + rc_px * (ang.cos() as f32),
            arc_origin.y + rc_px * (ang.sin() as f32),
        );
        painter.line_segment([arc_origin, tip], Stroke::new(1.0, ink));
        let rc_lbl = if show_numeric {
            unit.format(cage.cage_radius_m)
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

        // Clear N/arc badge in differential mode
        if config.is_differential() {
            painter.text(
                Pos2::new(rect.left() + 8.0, rect.bottom() - 6.0),
                Align2::LEFT_BOTTOM,
                format!("{} / arc ({} GND vias)", cage.count, cage.count * 2),
                FontId::proportional(10.0),
                ui.visuals().weak_text_color(),
            );
        }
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
        painter.text(
            Pos2::new(rect.right() - 8.0, rect.bottom() - 6.0),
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

    // Barrel radius label top-right
    let rb_lbl = if show_numeric {
        format!("Rb {}", unit.format(config.barrel_radius_m))
    } else {
        "Rb".to_owned()
    };
    painter.text(
        Pos2::new(rect.right() - 8.0, rect.top() + 8.0),
        Align2::RIGHT_TOP,
        rb_lbl,
        FontId::proportional(10.5),
        ink,
    );
}

/// Renders the vertical `X–Z` side cross-section diagram of the 4-layer via transition.
pub fn via_side_diagram_ui(
    ui: &mut egui::Ui,
    config: &ViaConfig,
    unit: LengthUnit,
    show_numeric: bool,
) {
    let avail = ui.available_size();
    let desired = Vec2::new(avail.x.max(200.0), avail.y.clamp(195.0, 260.0));
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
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
    let border_col = ui.visuals().widgets.noninteractive.bg_stroke.color;
    let prepreg_fill = if dark {
        Color32::from_rgb(72, 152, 60)
    } else {
        Color32::from_rgb(148, 238, 84)
    };
    let core_fill = if dark {
        Color32::from_rgb(56, 134, 48)
    } else {
        Color32::from_rgb(122, 230, 56)
    };
    let cu_fill = if dark {
        Color32::from_rgb(235, 190, 58)
    } else {
        Color32::from_rgb(240, 200, 56)
    };
    let cu_stroke = if dark {
        Color32::from_rgb(120, 86, 16)
    } else {
        Color32::from_rgb(132, 92, 14)
    };

    painter.rect_filled(rect, 5.0, bg);
    painter.rect_stroke(rect, 5.0, Stroke::new(0.8, border_col), StrokeKind::Inside);

    let is_diff = config.is_differential();
    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        if is_diff {
            "Side View (Y–Z)"
        } else {
            "Side View (X–Z)"
        },
        FontId::proportional(11.0),
        ui.visuals().weak_text_color(),
    );

    let left_m = if show_numeric { 68.0 } else { 44.0 };
    let right_m = 14.0;
    let top_m = 26.0;
    let bot_m = 22.0;

    let board = Rect::from_min_max(
        Pos2::new(rect.left() + left_m, rect.top() + top_m),
        Pos2::new(rect.right() - right_m, rect.bottom() - bot_m),
    );
    if board.width() < 60.0 || board.height() < 60.0 {
        return;
    }

    // Proportional schematic layer heights: L1, Top Prepreg, L2, Core, L3, Bot Prepreg, L4
    let cu_h = 8.0_f32;
    let prep_w = ((config.prepreg_thickness_m * 1e3) as f32).clamp(0.15, 1.5);
    let core_w = ((config.core_thickness_m * 1e3) as f32).clamp(0.4, 4.0);
    let diel_avail = (board.height() - 4.0 * cu_h).max(40.0);
    let total_diel = (2.0 * prep_w + core_w).max(0.1);
    let prep_h = (diel_avail * (prep_w / total_diel)).clamp(18.0, diel_avail * 0.30);
    let core_h = (diel_avail - 2.0 * prep_h).max(28.0);

    let y_l1_top = board.top();
    let y_l1_bot = y_l1_top + cu_h;
    let y_l2_top = y_l1_bot + prep_h;
    let y_l2_bot = y_l2_top + cu_h;
    let y_l3_top = y_l2_bot + core_h;
    let y_l3_bot = y_l3_top + cu_h;
    let y_l4_top = y_l3_bot + prep_h;
    let y_l4_bot = y_l4_top + cu_h;

    let cx = board.center().x;
    let half_p_m = 0.5 * config.via_pitch_m().unwrap_or(0.0);
    let max_x_m = half_p_m
        + config
            .antipad_radius_m
            .max(0.5 * config.pad_diameter_m)
            .max(
                config
                    .stitching
                    .map_or(0.0, |c| c.cage_radius_m + c.rod_radius_m),
            )
            .max(0.8e-3);
    let px_per_m = ((board.width() * 0.38) as f64) / max_x_m;

    let rb_px = ((config.barrel_radius_m * px_per_m) as f32).clamp(3.5, 18.0);
    let pad_r_px = ((0.5 * config.pad_diameter_m * px_per_m) as f32).clamp(rb_px + 2.5, 28.0);
    let ra_px = ((config.antipad_radius_m * px_per_m) as f32).clamp(rb_px + 5.0, board.width() * 0.34);
    let half_p_px = (half_p_m * px_per_m) as f32;

    // 1. Dielectrics (Top Prepreg, Core, Bottom Prepreg)
    let top_prep = Rect::from_min_max(Pos2::new(board.left(), y_l1_bot), Pos2::new(board.right(), y_l2_top));
    let core_rect = Rect::from_min_max(Pos2::new(board.left(), y_l2_bot), Pos2::new(board.right(), y_l3_top));
    let bot_prep = Rect::from_min_max(Pos2::new(board.left(), y_l3_bot), Pos2::new(board.right(), y_l4_top));
    painter.rect_filled(top_prep, 0.0, prepreg_fill);
    painter.rect_filled(core_rect, 0.0, core_fill);
    painter.rect_filled(bot_prep, 0.0, prepreg_fill);

    // Fill antipad gaps on L2 and L3 with core dielectric so cutouts are obvious
    let l2_band = Rect::from_min_max(Pos2::new(board.left(), y_l2_top), Pos2::new(board.right(), y_l2_bot));
    let l3_band = Rect::from_min_max(Pos2::new(board.left(), y_l3_top), Pos2::new(board.right(), y_l3_bot));
    painter.rect_filled(l2_band, 0.0, core_fill);
    painter.rect_filled(l3_band, 0.0, core_fill);

    // 2. L2 and L3 GND planes (with antipad cutout(s))
    let outer_ra_px = (half_p_px + ra_px).min(board.width() * 0.42);
    for (yt, yb) in [(y_l2_top, y_l2_bot), (y_l3_top, y_l3_bot)] {
        let left_gnd = Rect::from_min_max(Pos2::new(board.left(), yt), Pos2::new(cx - outer_ra_px, yb));
        let right_gnd = Rect::from_min_max(Pos2::new(cx + outer_ra_px, yt), Pos2::new(board.right(), yb));
        for g in [left_gnd, right_gnd] {
            if g.width() > 1.0 {
                painter.rect_filled(g, 0.0, cu_fill);
                painter.rect_stroke(g, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
            }
        }
        // In differential Y–Z view, if antipads don't overlap, draw the copper bridge between them
        if is_diff && half_p_px > ra_px + 1.5 {
            let mid_gnd = Rect::from_min_max(
                Pos2::new(cx - (half_p_px - ra_px), yt),
                Pos2::new(cx + (half_p_px - ra_px), yb),
            );
            painter.rect_filled(mid_gnd, 0.0, cu_fill);
            painter.rect_stroke(mid_gnd, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
        }
    }

    // 3. L1 top & L4 bottom copper (traces + pads in X–Z, or twin pads in Y–Z)
    if is_diff {
        for side in [-1.0_f32, 1.0_f32] {
            let bx = cx + side * half_p_px;
            for (yt, yb) in [(y_l1_top, y_l1_bot), (y_l4_top, y_l4_bot)] {
                let pad = Rect::from_min_max(Pos2::new(bx - pad_r_px, yt), Pos2::new(bx + pad_r_px, yb));
                painter.rect_filled(pad, 0.5, cu_fill);
                painter.rect_stroke(pad, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
            }
        }
    } else {
        let l1_trace = Rect::from_min_max(Pos2::new(board.left(), y_l1_top), Pos2::new(cx + pad_r_px, y_l1_bot));
        let l4_trace = Rect::from_min_max(Pos2::new(cx - pad_r_px, y_l4_top), Pos2::new(board.right(), y_l4_bot));
        for tr in [l1_trace, l4_trace] {
            painter.rect_filled(tr, 0.0, cu_fill);
            painter.rect_stroke(tr, 0.0, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
        }
    }

    // 4. Stitching via rods (connecting L2 to L3 at outer ±(half_p + Rc))
    if let Some(cage) = config.stitching {
        let rc_px = ((cage.cage_radius_m * px_per_m) as f32).clamp(rb_px + 6.0, board.width() * 0.44 - half_p_px);
        let rr_px = ((cage.rod_radius_m * px_per_m) as f32).clamp(2.5, 8.0);
        for side in [-1.0_f32, 1.0_f32] {
            let rx = cx + side * (half_p_px + rc_px);
            let rod = Rect::from_min_max(
                Pos2::new(rx - rr_px, y_l2_top),
                Pos2::new(rx + rr_px, y_l3_bot),
            );
            painter.rect_filled(rod, 0.5, cu_fill);
            painter.rect_stroke(rod, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
        }
    }

    // 5. Signal via barrel(s) (L1 through L4)
    let barrel_xs: Vec<(f32, Option<&'static str>)> = if is_diff {
        vec![(cx - half_p_px, Some("−")), (cx + half_p_px, Some("+"))]
    } else {
        vec![(cx, None)]
    };
    for (bx, sym) in barrel_xs {
        let barrel = Rect::from_min_max(
            Pos2::new(bx - rb_px, y_l1_top),
            Pos2::new(bx + rb_px, y_l4_bot),
        );
        painter.rect_filled(barrel, 0.5, cu_fill);
        painter.rect_stroke(barrel, 0.5, Stroke::new(1.2, cu_stroke), StrokeKind::Inside);
        if let Some(s) = sym {
            painter.text(
                Pos2::new(bx, y_l1_top - 4.0),
                Align2::CENTER_BOTTOM,
                s,
                FontId::proportional(11.0),
                ink,
            );
        }
    }

    // 6. Dielectric ER labels inside Prepreg and Core
    let er_col = if dark {
        Color32::from_rgb(235, 248, 235)
    } else {
        Color32::from_rgb(14, 24, 14)
    };
    let erp_lbl = if show_numeric {
        format!("εr {:.2}", config.prepreg_er)
    } else {
        "ERp".to_owned()
    };
    let erc_lbl = if show_numeric {
        format!("εr {:.2}", config.core_er)
    } else {
        "ERc".to_owned()
    };
    painter.text(
        Pos2::new(board.left() + 6.0, top_prep.center().y),
        Align2::LEFT_CENTER,
        erp_lbl,
        FontId::proportional(11.0),
        er_col,
    );
    painter.text(
        Pos2::new(board.left() + 6.0, core_rect.center().y),
        Align2::LEFT_CENTER,
        erc_lbl,
        FontId::proportional(11.5),
        er_col,
    );

    // 7. Left-margin vertical dimension arrows (Hp, Hc)
    let dim_x = board.left() - 8.0;
    let hp_lbl = if show_numeric {
        unit.format(config.prepreg_thickness_m)
    } else {
        "Hp".to_owned()
    };
    let hc_lbl = if show_numeric {
        unit.format(config.core_thickness_m)
    } else {
        "Hc".to_owned()
    };
    draw_v_dim(&painter, dim_x, y_l1_bot, y_l2_top, &hp_lbl, ink);
    draw_v_dim(&painter, dim_x, y_l2_bot, y_l3_top, &hc_lbl, ink);

    // Layer name tags on the right side
    let tag_col = ui.visuals().weak_text_color();
    painter.text(
        Pos2::new(board.right() - 4.0, y_l1_top - 6.0),
        Align2::RIGHT_BOTTOM,
        "L1 → L4",
        FontId::monospace(9.5),
        tag_col,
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
