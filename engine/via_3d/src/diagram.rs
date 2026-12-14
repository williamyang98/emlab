//! Clean 2D schematic pre-vis diagrams for `via_3d`:
//! - [`via_top_diagram_ui`]: top-down `X–Y` radial view (barrel, pad, antipad, stitching cage,
//!   and entry/exit microstrip feeds).
//! - [`via_side_diagram_ui`]: vertical `X–Z` cross-section (L1–L4 stackup, antipad cutouts,
//!   signal barrel, pads, and stitching rods).

use std::f64::consts::PI;

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use pcb_stackup::LengthUnit;

use crate::ViaConfig;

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
    let max_r_m = config
        .antipad_radius_m
        .max(0.5 * config.pad_diameter_m)
        .max(config.barrel_radius_m)
        .max(
            config
                .stitching
                .map_or(0.0, |c| c.cage_radius_m + c.rod_radius_m),
        )
        .max(0.5e-3);
    let max_px = (rect.width().min(rect.height()) * 0.39).max(32.0);
    let px_per_m = (max_px as f64) / max_r_m;

    let board_box = Rect::from_center_size(
        center,
        Vec2::new((rect.width() - 24.0).max(80.0), (rect.height() - 28.0).max(80.0)),
    );
    // Subtle ground plane background with circular antipad cutout showing core dielectric
    painter.rect_filled(board_box, 3.0, plane_fill.gamma_multiply(0.32));
    painter.rect_stroke(
        board_box,
        3.0,
        Stroke::new(0.7, cu_stroke.gamma_multiply(0.45)),
        StrokeKind::Inside,
    );

    let ra_px = ((config.antipad_radius_m * px_per_m) as f32).clamp(10.0, max_px);
    let pad_r_px = ((0.5 * config.pad_diameter_m * px_per_m) as f32).clamp(7.0, max_px);
    let rb_px = ((config.barrel_radius_m * px_per_m) as f32).clamp(4.0, pad_r_px.max(6.0));

    // Antipad clearance (shows green dielectric)
    painter.circle_filled(center, ra_px, core_fill);
    draw_dashed_circle(&painter, center, ra_px, ink.gamma_multiply(0.65));

    // Entry L1 microstrip (left -> center) and exit L4 microstrip (center -> right, faint)
    let trace_w_m = config.resolved_trace_width_m().unwrap_or(0.75e-3);
    let half_tw = ((0.5 * trace_w_m * px_per_m) as f32).clamp(4.0, 18.0);
    let exit_rect = Rect::from_min_max(
        Pos2::new(center.x, center.y - half_tw),
        Pos2::new(board_box.right(), center.y + half_tw),
    );
    painter.rect_filled(exit_rect, 0.0, cu_fill.gamma_multiply(0.45));
    painter.rect_stroke(
        exit_rect,
        0.0,
        Stroke::new(0.8, cu_stroke.gamma_multiply(0.55)),
        StrokeKind::Inside,
    );

    let entry_rect = Rect::from_min_max(
        Pos2::new(board_box.left(), center.y - half_tw),
        Pos2::new(center.x, center.y + half_tw),
    );
    painter.rect_filled(entry_rect, 0.0, cu_fill);
    painter.rect_stroke(entry_rect, 0.0, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);

    // Pad and central barrel
    painter.circle_filled(center, pad_r_px, cu_fill);
    painter.circle_stroke(center, pad_r_px, Stroke::new(1.0, cu_stroke));
    painter.circle_filled(center, rb_px, cu_fill.linear_multiply(0.82));
    painter.circle_stroke(center, rb_px, Stroke::new(1.3, ink));

    // Stitching via cage
    if let Some(cage) = config.stitching {
        let rc_px = ((cage.cage_radius_m * px_per_m) as f32).clamp(12.0, max_px);
        let rr_px = ((cage.rod_radius_m * px_per_m) as f32).clamp(3.0, 14.0);
        draw_dashed_circle(&painter, center, rc_px, ink.gamma_multiply(0.45));

        let collides_barrel = config.barrel_radius_m + cage.rod_radius_m >= cage.cage_radius_m;
        let collides_neigh = cage.count > 1
            && cage.rod_radius_m >= cage.cage_radius_m * (PI / cage.count as f64).sin();
        let rod_col = if collides_barrel || collides_neigh {
            Color32::from_rgb(220, 62, 62)
        } else {
            cu_fill
        };

        for k in 0..cage.count {
            let phi = cage.angle_offset_rad + 2.0 * PI * (k as f64) / (cage.count as f64);
            let p = Pos2::new(
                center.x + rc_px * (phi.cos() as f32),
                center.y - rc_px * (phi.sin() as f32),
            );
            painter.circle_filled(p, rr_px, rod_col);
            painter.circle_stroke(p, rr_px, Stroke::new(1.1, cu_stroke));
        }

        // Cage radius callout (top-right diagonal)
        let ang = -PI * 0.25;
        let tip = Pos2::new(
            center.x + rc_px * (ang.cos() as f32),
            center.y + rc_px * (ang.sin() as f32),
        );
        painter.line_segment([center, tip], Stroke::new(1.0, ink));
        let rc_lbl = if show_numeric {
            unit.format(cage.cage_radius_m)
        } else {
            "Rc".to_owned()
        };
        painter.text(
            Pos2::new(tip.x + 5.0, tip.y - 3.0),
            Align2::LEFT_BOTTOM,
            rc_lbl,
            FontId::proportional(11.0),
            ink,
        );
    }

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

    // Barrel radius label near center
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

    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        "Side View (X–Z)",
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
    let max_x_m = config
        .antipad_radius_m
        .max(0.5 * config.pad_diameter_m)
        .max(
            config
                .stitching
                .map_or(0.0, |c| c.cage_radius_m + c.rod_radius_m),
        )
        .max(0.8e-3);
    let px_per_m = ((board.width() * 0.36) as f64) / max_x_m;

    let rb_px = ((config.barrel_radius_m * px_per_m) as f32).clamp(4.0, 20.0);
    let pad_r_px = ((0.5 * config.pad_diameter_m * px_per_m) as f32).clamp(rb_px + 3.0, 32.0);
    let ra_px = ((config.antipad_radius_m * px_per_m) as f32).clamp(rb_px + 6.0, board.width() * 0.34);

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

    // 2. L2 and L3 GND planes (with antipad cutout around center!)
    for (yt, yb) in [(y_l2_top, y_l2_bot), (y_l3_top, y_l3_bot)] {
        let left_gnd = Rect::from_min_max(Pos2::new(board.left(), yt), Pos2::new(cx - ra_px, yb));
        let right_gnd = Rect::from_min_max(Pos2::new(cx + ra_px, yt), Pos2::new(board.right(), yb));
        for g in [left_gnd, right_gnd] {
            if g.width() > 1.0 {
                painter.rect_filled(g, 0.0, cu_fill);
                painter.rect_stroke(g, 0.0, Stroke::new(0.9, cu_stroke), StrokeKind::Inside);
            }
        }
    }

    // 3. L1 top entry microstrip + pad, L4 bottom exit microstrip + pad
    let l1_trace = Rect::from_min_max(Pos2::new(board.left(), y_l1_top), Pos2::new(cx + pad_r_px, y_l1_bot));
    let l4_trace = Rect::from_min_max(Pos2::new(cx - pad_r_px, y_l4_top), Pos2::new(board.right(), y_l4_bot));
    for tr in [l1_trace, l4_trace] {
        painter.rect_filled(tr, 0.0, cu_fill);
        painter.rect_stroke(tr, 0.0, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
    }

    // 4. Stitching via rods (connecting L2 to L3 at ±Rc)
    if let Some(cage) = config.stitching {
        let rc_px = ((cage.cage_radius_m * px_per_m) as f32).clamp(rb_px + 8.0, board.width() * 0.44);
        let rr_px = ((cage.rod_radius_m * px_per_m) as f32).clamp(2.5, 9.0);
        for side in [-1.0_f32, 1.0_f32] {
            let rx = cx + side * rc_px;
            let rod = Rect::from_min_max(
                Pos2::new(rx - rr_px, y_l2_top),
                Pos2::new(rx + rr_px, y_l3_bot),
            );
            painter.rect_filled(rod, 0.5, cu_fill);
            painter.rect_stroke(rod, 0.5, Stroke::new(1.0, cu_stroke), StrokeKind::Inside);
        }
    }

    // 5. Central signal via barrel (L1 through L4)
    let barrel = Rect::from_min_max(
        Pos2::new(cx - rb_px, y_l1_top),
        Pos2::new(cx + rb_px, y_l4_bot),
    );
    painter.rect_filled(barrel, 0.5, cu_fill);
    painter.rect_stroke(barrel, 0.5, Stroke::new(1.2, cu_stroke), StrokeKind::Inside);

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
    let segs = 36;
    let stroke = Stroke::new(1.0, color);
    for i in (0..segs).step_by(2) {
        let a0 = 2.0 * std::f32::consts::PI * (i as f32) / (segs as f32);
        let a1 = 2.0 * std::f32::consts::PI * ((i + 1) as f32) / (segs as f32);
        let p0 = Pos2::new(center.x + radius * a0.cos(), center.y + radius * a0.sin());
        let p1 = Pos2::new(center.x + radius * a1.cos(), center.y + radius * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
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
