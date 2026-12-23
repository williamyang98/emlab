//! The board in 2D or 3D: drawing it, moving the view, and picking what is under the cursor.

use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use visualiser_ui::ui;

use super::{
    PcbImportPage, ViewMode,
    draw::{BoardColors, around, draw_copper_shape, draw_label_pill, draw_scale_bar, layer_color},
};
use crate::{
    BoardCrop3d, DrillHole, FeatureRole, Polarity, ViaJumpResult, extract_trace_path,
    geometry::{hypot2, point_to_segment_dist},
    preview3d::{Mesh3dOptions, Preview3dFrame},
};

/// What the cursor is hovering over or has pinned on the 2D/3D board canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HoveredItem {
    Drill(usize),
    Feature { layer_idx: usize, feat_idx: usize },
}

impl PcbImportPage {
    /// The board under a bar with its tools. It fills the area.
    pub(super) fn board_canvas_ui(&mut self, ui: &mut egui::Ui, show_solver_overlay: bool) {
        let side = if !show_solver_overlay && self.view_mode == ViewMode::View3d {
            "3D View"
        } else if self.flip_bottom {
            "Bottom View"
        } else {
            "Top View"
        };
        let title = format!("{} — {side}", self.board.name);
        ui::title_bar(ui, &title, |ui| {
            // From the right
            if !show_solver_overlay {
                ui.selectable_value(&mut self.view_mode, ViewMode::View3d, "3D");
                ui.selectable_value(&mut self.view_mode, ViewMode::View2d, "2D");
                ui.separator();
            }
            if !show_solver_overlay && self.view_mode == ViewMode::View3d {
                if ui.button("Side").clicked() {
                    self.preview3d.set_side();
                }
                if ui.button("Front").clicked() {
                    self.preview3d.set_front();
                }
                if ui.button("Top").clicked() {
                    self.preview3d.set_top();
                }
                if ui.button("Iso").clicked() {
                    self.preview3d.set_iso();
                }
                ui.separator();
                let mut diel_pct = (self.preview3d.dielectric_alpha * 100.0).round();
                if ui
                    .add(
                        egui::DragValue::new(&mut diel_pct)
                            .prefix("Diel ")
                            .suffix("%")
                            .speed(2.0)
                            .range(0.0..=100.0),
                    )
                    .on_hover_text("Dielectric & solder-mask opacity (0% = copper & vias only)")
                    .changed()
                {
                    self.preview3d.dielectric_alpha = diel_pct / 100.0;
                    self.preview3d.invalidate();
                }
                let mut z_scale = self.preview3d.z_scale;
                if ui
                    .add(
                        egui::DragValue::new(&mut z_scale)
                            .prefix("Z×")
                            .speed(0.1)
                            .range(1.0..=20.0),
                    )
                    .changed()
                {
                    self.preview3d.z_scale = z_scale;
                    self.preview3d.invalidate();
                }
            } else {
                if ui.button("Fit").clicked() {
                    self.needs_fit = true;
                }
                if ui
                    .button(if self.flip_bottom { "Top" } else { "Flip" })
                    .on_hover_text("Flip board between Top and Bottom view")
                    .clicked()
                {
                    self.flip_bottom = !self.flip_bottom;
                }
                if !show_solver_overlay {
                    let btn = ui
                        .selectable_label(self.measure_mode, "Ruler")
                        .on_hover_text("Click two points on the 2D board to measure distance");
                    if btn.clicked() {
                        self.measure_mode = !self.measure_mode;
                        if self.measure_mode {
                            self.crop_mode = false;
                        } else {
                            self.measure_start = None;
                            self.measure_end = None;
                        }
                    }
                    let crop_btn = ui
                        .selectable_label(self.crop_mode, "Crop 3D")
                        .on_hover_text(
                            "Drag a rectangle on the 2D board to crop a subsection for 3D FDTD",
                        );
                    if crop_btn.clicked() {
                        self.crop_mode = !self.crop_mode;
                        if self.crop_mode {
                            self.measure_mode = false;
                        }
                    }
                    if self.crop_mode {
                        if let Some(net) = self.highlighted_net.clone()
                            && ui
                                .button("Net")
                                .on_hover_text(format!("Crop tightly around net '{net}'"))
                                .clicked()
                            && let Ok(path) = extract_trace_path(&self.board, &net, None, None)
                            && let Ok(c) = BoardCrop3d::around_path(&path, 1.5e-3)
                        {
                            self.crop_rect_m = Some((
                                [c.x_range_m.0, c.y_range_m.0],
                                [c.x_range_m.1, c.y_range_m.1],
                            ));
                        }
                        if ui
                            .button("Full")
                            .on_hover_text("Set crop box to full board bounds")
                            .clicked()
                        {
                            self.crop_rect_m = self.board.bounds_m();
                        }
                        if self.crop_rect_m.is_some()
                            && ui
                                .add(
                                    ui::filled_button("Send to 3D FDTD"),
                                )
                                .on_hover_text(
                                    "Lower this crop window into a 3D FDTD scene and open the 3D FDTD tab",
                                )
                                .clicked()
                        {
                            self.pending_send_to_fdtd = true;
                        }
                    }
                }
            }
        });
        let size = ui.available_size().max(Vec2::new(200.0, 160.0));

        if !show_solver_overlay && self.view_mode == ViewMode::View3d {
            let opts = Mesh3dOptions {
                layer_visible: &self.layer_visible,
                show_pth_drills: self.show_pth_drills,
                show_npth_drills: self.show_npth_drills,
                fill_pours: self.fill_pours,
                highlighted_net: self.highlighted_net.as_deref(),
                z_scale: self.preview3d.z_scale,
                dielectric_alpha: self.preview3d.dielectric_alpha,
                theme: pcb_stackup::ui::active_pcb_theme(ui.ctx()),
            };
            let frame = self.preview3d.ui(
                ui,
                size,
                &self.board,
                &self.poly_cache,
                &opts,
            );

            // 3D hover ray picking + click-to-highlight (suppressed while over the axis triad)
            if !frame.triad_hovered
                && let Some(hpos) = frame.response.hover_pos()
            {
                let (hit, hit_xy) = self.hit_test_3d(&frame, hpos);
                self.hovered_item = hit;
                self.cursor_board_m = hit_xy;
            } else {
                self.hovered_item = None;
                self.cursor_board_m = None;
            }
            if !frame.triad_hovered && frame.response.clicked() {
                self.apply_inspector_click();
            }

            // Projected 3D pad labels (`J1:2`, `J2:3`, ...) & floating hover tag
            let colors = BoardColors::of_ui(ui);
            let painter = ui.painter_at(frame.rect);
            let z_spans = self.board.stackup.z_spans_from_bottom();
            if self.show_pad_labels {
                for (l_idx, layer) in self.board.layers.iter().enumerate() {
                    if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                        continue;
                    }
                    let z_top = z_spans[layer.stackup_row].1;
                    for f in &layer.features {
                        if f.polarity != Polarity::Dark {
                            continue;
                        }
                        if let (Some(r), Some(p)) = (&f.refdes, &f.pin) {
                            let (a, b) = f.shape.aabb();
                            let cx = 0.5 * (a[0] + b[0]);
                            let cy = 0.5 * (a[1] + b[1]);
                            if let Some(sp) = frame.project_board_point(cx, cy, z_top) {
                                draw_label_pill(
                                    &painter,
                                    sp,
                                    &format!("{r}:{p}"),
                                    colors.plate,
                                    colors.text,
                                );
                            }
                        }
                    }
                }
            }
            if let Some(hpos) = frame.response.hover_pos()
                && let Some(tag) = self.short_hover_tag()
            {
                draw_label_pill(
                    &painter,
                    Pos2::new(hpos.x + 12.0, hpos.y - 14.0),
                    &tag,
                    colors.plate,
                    colors.hover,
                );
            }
            return;
        }

        let (rect, resp) = ui.allocate_exact_size(
            size,
            Sense::click_and_drag(),
        );
        if self.needs_fit || self.fitted_size.is_some_and(|size| size != rect.size()) {
            self.fit_board_to_rect(rect);
            self.needs_fit = false;
            self.fitted_size = Some(rect.size());
        }

        let x_sign = if self.flip_bottom { -1.0 } else { 1.0 };

        // Pan & zoom (in Crop 3D mode, primary drag draws the crop rectangle; secondary/middle pans)
        let primary_crop_drag =
            !show_solver_overlay && self.crop_mode && resp.dragged_by(egui::PointerButton::Primary);
        if resp.dragged() && !primary_crop_drag {
            let d = resp.drag_delta();
            self.fitted_size = None;
            self.view_center[0] -= (d.x as f64 / self.view_scale) * x_sign;
            self.view_center[1] += d.y as f64 / self.view_scale;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.fitted_size = None;
                let factor = (1.0 + f64::from(scroll) * 0.002).clamp(0.5, 2.0);
                self.view_scale = (self.view_scale * factor).clamp(500.0, 2_000_000.0);
            }
        }

        let to_screen = |p: [f64; 2]| -> Pos2 {
            Pos2::new(
                rect.center().x + ((p[0] - self.view_center[0]) * x_sign * self.view_scale) as f32,
                rect.center().y - ((p[1] - self.view_center[1]) * self.view_scale) as f32,
            )
        };
        let to_board = |sp: Pos2| -> [f64; 2] {
            [
                self.view_center[0] + ((sp.x - rect.center().x) as f64 / self.view_scale) * x_sign,
                self.view_center[1] - (sp.y - rect.center().y) as f64 / self.view_scale,
            ]
        };

        // Update hover cursor & hit test
        self.cursor_board_m = resp.hover_pos().map(to_board);
        self.hovered_item = self
            .cursor_board_m
            .and_then(|bp| self.hit_test(bp, 8.0 / self.view_scale));

        let painter = ui.painter_at(rect);
        let colors = BoardColors::of_ui(ui);
        painter.rect_filled(rect, 0.0, colors.canvas);

        // 1. Board outline (`Edge.Cuts`) + dimension labels
        if self.show_outline && self.board.outline.len() >= 3 {
            let pts: Vec<Pos2> = self.board.outline.iter().map(|&p| to_screen(p)).collect();
            painter.add(egui::Shape::convex_polygon(pts.clone(), colors.substrate, Stroke::NONE));
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new(1.5, colors.edge),
            ));
            // The size of the crop goes in the same place
            let has_crop_label = self.crop_mode && !show_solver_overlay;
            if !has_crop_label && let Some((bmin, bmax)) = self.board.bounds_m() {
                let top_mid = to_screen([0.5 * (bmin[0] + bmax[0]), bmax[1]]);
                painter.text(
                    Pos2::new(top_mid.x, top_mid.y - 10.0),
                    egui::Align2::CENTER_BOTTOM,
                    format!("{:.2} mm", (bmax[0] - bmin[0]) * 1e3),
                    egui::FontId::proportional(11.0),
                    colors.edge,
                );
            }
        }

        // 2. Copper layers (ordered back-to-front relative to Top or Bottom flip view)
        let n_layers = self.board.layers.len();
        let layer_order: Vec<usize> = if self.flip_bottom {
            (0..n_layers).collect()
        } else {
            (0..n_layers).rev().collect()
        };

        let dim_non_highlighted = self.highlighted_net.is_some();
        let pcb_theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());

        for idx in layer_order {
            if !self.layer_visible.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let base = layer_color(pcb_theme, idx);
            for (f_idx, feat) in self.board.layers[idx].features.iter().enumerate() {
                let is_highlighted = self
                    .highlighted_net
                    .as_deref()
                    .is_some_and(|hn| feat.net.as_deref() == Some(hn));
                let is_hovered = matches!(
                    self.hovered_item,
                    Some(HoveredItem::Feature { layer_idx, feat_idx })
                        if layer_idx == idx && feat_idx == f_idx
                );
                let alpha = if feat.polarity == Polarity::Clear {
                    255
                } else if is_highlighted || is_hovered {
                    if feat.role == FeatureRole::Pour { 145 } else { 245 }
                } else if dim_non_highlighted {
                    if feat.role == FeatureRole::Pour { 28 } else { 65 }
                } else if feat.role == FeatureRole::Pour {
                    82
                } else {
                    220
                };
                let col = match feat.polarity {
                    Polarity::Clear => colors.canvas,
                    Polarity::Dark if is_hovered => ui::with_alpha(colors.hover, alpha),
                    Polarity::Dark if is_highlighted => ui::with_alpha(colors.highlight, alpha),
                    Polarity::Dark => ui::with_alpha(base, alpha),
                };
                let cached_poly = self
                    .poly_cache
                    .get(idx)
                    .and_then(|l| l.get(f_idx))
                    .and_then(|p| p.as_ref());
                draw_copper_shape(
                    &painter,
                    &feat.shape,
                    feat.role,
                    cached_poly,
                    self.fill_pours,
                    col,
                    self.view_scale,
                    &to_screen,
                );

                // Optional component pad labels (`J1:2`)
                if self.show_pad_labels
                    && feat.polarity == Polarity::Dark
                    && let (Some(r), Some(p)) = (&feat.refdes, &feat.pin)
                    && self.view_scale >= 12_000.0
                {
                    let (a, b) = feat.shape.aabb();
                    let c = to_screen([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]);
                    painter.text(
                        c,
                        egui::Align2::CENTER_CENTER,
                        format!("{r}:{p}"),
                        egui::FontId::proportional(9.5),
                        Color32::WHITE,
                    );
                }
            }
        }

        // 3. Drills (PTH / NPTH)
        for (d_idx, d) in self.board.drills.iter().enumerate() {
            if d.plated && !self.show_pth_drills {
                continue;
            }
            if !d.plated && !self.show_npth_drills {
                continue;
            }
            let c = to_screen(d.center);
            let r_px = (0.5 * d.drill_diameter_m * self.view_scale).max(2.0) as f32;
            let is_hl = self
                .highlighted_net
                .as_deref()
                .is_some_and(|hn| d.net.as_deref() == Some(hn));
            let is_hov = matches!(self.hovered_item, Some(HoveredItem::Drill(i)) if i == d_idx);
            let ring_col = if is_hov {
                colors.hover
            } else if is_hl {
                colors.via_highlight
            } else if d.plated {
                colors.via
            } else {
                colors.text_muted
            };
            painter.circle_filled(c, r_px + 1.4, ring_col);
            painter.circle_filled(c, (r_px * 0.65).max(1.0), colors.canvas);
        }

        // 4. Optional solver overlay (only on Impedance tab)
        if show_solver_overlay && let Some(solved) = &self.solved {
            let res = &solved.results;
            let target = res.target_z0_ohms;
            for (i, s) in res.samples.iter().enumerate() {
                let c = to_screen(s.pos);
                let z_col = colors.impedance(s.primary_z_ohms(), target, 0.01 * self.tolerance_pct);
                let is_selected = self.selected_via.is_none() && i == self.selected_slice_idx;
                let radius = if is_selected { 5.0 } else { 3.0 };
                painter.circle_filled(c, radius, z_col);
                if is_selected {
                    painter.circle_stroke(c, 7.0, Stroke::new(1.5, colors.text));
                    let hw = solved.inputs.config.half_width_m;
                    let a = to_screen([
                        s.pos[0] - hw * s.cut_dir[0],
                        s.pos[1] - hw * s.cut_dir[1],
                    ]);
                    let b = to_screen([
                        s.pos[0] + hw * s.cut_dir[0],
                        s.pos[1] + hw * s.cut_dir[1],
                    ]);
                    painter.line_segment([a, b], Stroke::new(1.5, colors.measure));
                }
            }
            for (i, vj) in res.via_jumps.iter().enumerate() {
                let is_selected = self.selected_via == Some(i);
                let (fill, width) = if is_selected { (0.4, 3.0) } else { (0.18, 1.5) };
                // Everything in here is in the via's own model, up to its antipads
                let zone: Vec<Pos2> = around(&vj.barrels, vj.zone_radius_m)
                    .into_iter()
                    .map(to_screen)
                    .collect();
                painter.add(egui::Shape::convex_polygon(
                    zone,
                    colors.via_jump.gamma_multiply(fill),
                    Stroke::new(width, colors.via_jump),
                ));
                for &return_via in &vj.return_vias {
                    let is_same = |d: &&DrillHole| {
                        hypot2(d.center[0] - return_via[0], d.center[1] - return_via[1]) < 1e-6
                    };
                    let drill_d = self.board.drills.iter().find(is_same).map_or(0.3e-3, |d| d.drill_diameter_m);
                    let radius = (0.5 * drill_d * self.view_scale) as f32 + 6.0;
                    let ring = Stroke::new(1.5, colors.via_jump);
                    painter.circle_stroke(to_screen(return_via), radius, ring);
                }
            }
        }

        // 5. Auto-scaling metric scale bar in bottom-left corner
        draw_scale_bar(&painter, rect, self.view_scale, colors.text);

        // 5b. 2D Ruler measurement overlay
        if self.measure_mode
            && let Some(p0) = self.measure_start
            && let Some(p1) = self.measure_end.or(self.cursor_board_m)
        {
            let s0 = to_screen(p0);
            let s1 = to_screen(p1);
            let col = colors.measure;
            painter.line_segment([s0, s1], Stroke::new(1.8, col));
            painter.circle_filled(s0, 3.5, col);
            painter.circle_filled(s1, 3.5, col);
            let dx = (p1[0] - p0[0]) * 1e3;
            let dy = (p1[1] - p0[1]) * 1e3;
            let dist = dx.hypot(dy);
            let ang = dy.atan2(dx).to_degrees();
            let mid = Pos2::new(0.5 * (s0.x + s1.x), 0.5 * (s0.y + s1.y) - 12.0);
            draw_label_pill(
                &painter,
                mid,
                &format!("{dist:.3} mm (Δx={dx:+.3}, Δy={dy:+.3}, {ang:.1}°)"),
                colors.plate,
                col,
            );
        }

        // 2D Crop 3D drag interaction & overlay
        if !show_solver_overlay && self.crop_mode {
            if resp.drag_started_by(egui::PointerButton::Primary)
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let bp = to_board(pos);
                self.crop_drag_start = Some(bp);
                self.crop_rect_m = Some((bp, bp));
            }
            if primary_crop_drag
                && let (Some(start), Some(pos)) = (self.crop_drag_start, resp.interact_pointer_pos())
            {
                let cur = to_board(pos);
                self.crop_rect_m = Some((
                    [start[0].min(cur[0]), start[1].min(cur[1])],
                    [start[0].max(cur[0]), start[1].max(cur[1])],
                ));
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) {
                self.crop_drag_start = None;
            }
        }

        if !show_solver_overlay
            && self.crop_mode
            && let Some((c_lo, c_hi)) = self.crop_rect_m
            && (c_hi[0] - c_lo[0]) > 1e-6
            && (c_hi[1] - c_lo[1]) > 1e-6
        {
            let p0 = to_screen(c_lo);
            let p1 = to_screen(c_hi);
            let crop_screen = Rect::from_two_pos(p0, p1);
            painter.rect_filled(
                crop_screen,
                0.0,
                ui::with_alpha(colors.crop, 36),
            );
            painter.rect_stroke(
                crop_screen,
                0.0,
                Stroke::new(2.0, colors.crop),
                egui::StrokeKind::Middle,
            );
            draw_label_pill(
                &painter,
                Pos2::new(crop_screen.center().x, crop_screen.top() - 12.0),
                &format!(
                    "3D Crop: {:.2} × {:.2} mm",
                    (c_hi[0] - c_lo[0]) * 1e3,
                    (c_hi[1] - c_lo[1]) * 1e3
                ),
                colors.plate,
                colors.crop,
            );
        }

        // 6. Click interaction
        if resp.clicked() {
            if self.measure_mode && !show_solver_overlay {
                if let Some(bp) = self.cursor_board_m {
                    if self.measure_start.is_none() || self.measure_end.is_some() {
                        self.measure_start = Some(bp);
                        self.measure_end = None;
                    } else {
                        self.measure_end = Some(bp);
                    }
                }
            } else if show_solver_overlay
                && let Some(solved) = &self.solved
                && let Some(click_pos) = resp.interact_pointer_pos()
            {
                let is_on = |vj: &ViaJumpResult| {
                    let (Some(&a), Some(&b)) = (vj.barrels.first(), vj.barrels.last()) else {
                        return false;
                    };
                    point_to_segment_dist(to_board(click_pos), a, b) <= vj.zone_radius_m
                };
                let via = solved.results.via_jumps.iter().position(is_on);
                let mut best = None;
                for (i, s) in solved.results.samples.iter().enumerate() {
                    let d = to_screen(s.pos).distance(click_pos);
                    if d < 24.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((i, d));
                    }
                }
                if via.is_some() {
                    self.select_via(via);
                } else if let Some((i, _)) = best {
                    self.select_slice(i);
                }
            } else {
                self.apply_inspector_click();
            }
        }
    }

    fn apply_inspector_click(&mut self) {
        let clicked_net = match &self.hovered_item {
            Some(HoveredItem::Drill(i)) => self.board.drills.get(*i).and_then(|d| d.net.clone()),
            Some(HoveredItem::Feature {
                layer_idx,
                feat_idx,
            }) => self
                .board
                .layers
                .get(*layer_idx)
                .and_then(|l| l.features.get(*feat_idx))
                .and_then(|f| f.net.clone()),
            None => None,
        };
        if self.hovered_item.is_some() && self.selected_item == self.hovered_item {
            self.selected_item = None;
            self.highlighted_net = None;
        } else {
            self.selected_item = self.hovered_item.clone();
            self.highlighted_net = clicked_net;
        }
        self.preview3d.invalidate();
    }

    fn short_hover_tag(&self) -> Option<String> {
        match self.hovered_item.as_ref()? {
            HoveredItem::Drill(i) => {
                let d = self.board.drills.get(*i)?;
                let net = d.net.as_deref().unwrap_or("—");
                Some(format!(
                    "{} Ø{:.2} mm ({net})",
                    if d.plated { "Via" } else { "Hole" },
                    d.drill_diameter_m * 1e3
                ))
            }
            HoveredItem::Feature {
                layer_idx,
                feat_idx,
            } => {
                let layer = self.board.layers.get(*layer_idx)?;
                let f = layer.features.get(*feat_idx)?;
                let net = f.net.as_deref().unwrap_or("—");
                Some(format!("{} · {:?} · {net}", layer.name, f.role))
            }
        }
    }

    fn hit_test_3d(
        &self,
        frame: &Preview3dFrame,
        screen_pos: Pos2,
    ) -> (Option<HoveredItem>, Option<[f64; 2]>) {
        let Some((orig, dir)) = frame.unproject_ray(screen_pos) else {
            return (None, None);
        };
        let z_spans = self.board.stackup.z_spans_from_bottom();
        let tol_m = (8.0 * frame.meters_per_pixel).clamp(0.04e-3, 0.5e-3);

        // Track `(t_ray, priority, item, board_xy)` where lower priority wins ties on same plane.
        let mut best: Option<(f64, u8, HoveredItem, [f64; 2])> = None;
        let mut consider = |t: f64, prio: u8, item: HoveredItem, xy: [f64; 2]| {
            if t <= 0.0 || !t.is_finite() {
                return;
            }
            let better = match &best {
                None => true,
                Some((bt, bp, _, _)) => t < *bt - 1e-4 || ((t - *bt).abs() <= 1e-4 && prio < *bp),
            };
            if better {
                best = Some((t, prio, item, xy));
            }
        };

        // 1. Ray vs vertical PTH/NPTH drill cylinders in 3D
        for (d_idx, d) in self.board.drills.iter().enumerate() {
            if (d.plated && !self.show_pth_drills) || (!d.plated && !self.show_npth_drills) {
                continue;
            }
            let lo = d.start_layer.min(d.end_layer);
            let hi = d.start_layer.max(d.end_layer);
            let z_top = z_spans[lo].1 * frame.z_scale - frame.center[2];
            let z_bot = z_spans[hi].0 * frame.z_scale - frame.center[2];
            let cx = d.center[0] - frame.center[0];
            let cy = d.center[1] - frame.center[1];
            let r = 0.5 * d.drill_diameter_m + 0.5 * tol_m;
            if let Some(t) = ray_hit_z_cylinder(orig, dir, cx, cy, r, z_bot, z_top) {
                consider(t, 0, HoveredItem::Drill(d_idx), d.center);
            }
        }

        // 2. Ray vs each visible copper layer Z-plane
        let mut fallback_xy: Option<(f64, [f64; 2])> = None;
        if dir[2].abs() > 1e-7 {
            for (l_idx, layer) in self.board.layers.iter().enumerate() {
                if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                    continue;
                }
                let (z0, z1) = z_spans[layer.stackup_row];
                let z_plane = 0.5 * (z0 + z1) * frame.z_scale - frame.center[2];
                let t = (z_plane - orig[2]) / dir[2];
                if t <= 0.0 || !t.is_finite() {
                    continue;
                }
                let bx = orig[0] + t * dir[0] + frame.center[0];
                let by = orig[1] + t * dir[1] + frame.center[1];
                let bp = [bx, by];
                if fallback_xy.is_none_or(|(ft, _)| t < ft) {
                    fallback_xy = Some((t, bp));
                }

                // Traces & pads on this layer
                let mut hit_tp = false;
                for (f_idx, f) in layer.features.iter().enumerate().rev() {
                    if f.polarity != Polarity::Dark || f.role == FeatureRole::Pour {
                        continue;
                    }
                    if f.shape.distance_to_point(bp) <= tol_m {
                        consider(
                            t,
                            1,
                            HoveredItem::Feature {
                                layer_idx: l_idx,
                                feat_idx: f_idx,
                            },
                            bp,
                        );
                        hit_tp = true;
                        break;
                    }
                }
                if !hit_tp && self.fill_pours {
                    let mut pour_hit: Option<usize> = None;
                    for (f_idx, f) in layer.features.iter().enumerate() {
                        if f.shape.contains_point(bp) {
                            match f.polarity {
                                Polarity::Dark if f.role == FeatureRole::Pour => {
                                    pour_hit = Some(f_idx)
                                }
                                Polarity::Clear => pour_hit = None,
                                _ => {}
                            }
                        }
                    }
                    if let Some(f_idx) = pour_hit {
                        consider(
                            t,
                            2,
                            HoveredItem::Feature {
                                layer_idx: l_idx,
                                feat_idx: f_idx,
                            },
                            bp,
                        );
                    }
                }
            }
        }

        match best {
            Some((_, _, item, xy)) => (Some(item), Some(xy)),
            None => (None, fallback_xy.map(|(_, xy)| xy)),
        }
    }

    fn hit_test(&self, bp: [f64; 2], tol_m: f64) -> Option<HoveredItem> {
        // 1. Drills first (small targets, highest priority)
        for (i, d) in self.board.drills.iter().enumerate() {
            if (d.plated && !self.show_pth_drills) || (!d.plated && !self.show_npth_drills) {
                continue;
            }
            if hypot2(bp[0] - d.center[0], bp[1] - d.center[1]) <= 0.5 * d.drill_diameter_m + tol_m
            {
                return Some(HoveredItem::Drill(i));
            }
        }

        // 2. Traces & Pads on front-to-back visible layers
        let n = self.board.layers.len();
        let front_to_back: Vec<usize> = if self.flip_bottom {
            (0..n).rev().collect()
        } else {
            (0..n).collect()
        };
        for &l_idx in &front_to_back {
            if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                continue;
            }
            for (f_idx, f) in self.board.layers[l_idx].features.iter().enumerate().rev() {
                if f.polarity != Polarity::Dark || f.role == FeatureRole::Pour {
                    continue;
                }
                if f.shape.distance_to_point(bp) <= tol_m {
                    return Some(HoveredItem::Feature {
                        layer_idx: l_idx,
                        feat_idx: f_idx,
                    });
                }
            }
        }

        // 3. Pours last (only if not cleared by a subsequent Clear cutout)
        for &l_idx in &front_to_back {
            if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                continue;
            }
            let feats = &self.board.layers[l_idx].features;
            let mut hit: Option<usize> = None;
            for (f_idx, f) in feats.iter().enumerate() {
                if f.shape.contains_point(bp) {
                    match f.polarity {
                        Polarity::Dark if f.role == FeatureRole::Pour => hit = Some(f_idx),
                        Polarity::Clear => hit = None,
                        _ => {}
                    }
                }
            }
            if let Some(f_idx) = hit {
                return Some(HoveredItem::Feature {
                    layer_idx: l_idx,
                    feat_idx: f_idx,
                });
            }
        }
        None
    }

    fn fit_board_to_rect(&mut self, rect: Rect) {
        let Some((min, max)) = self.board.bounds_m() else {
            self.view_center = [0.0, 0.0];
            self.view_scale = 30_000.0;
            return;
        };
        self.view_center = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])];
        let w = (max[0] - min[0]).max(1e-3);
        let h = (max[1] - min[1]).max(1e-3);
        let sx = (rect.width() as f64 * 0.86) / w;
        let sy = (rect.height() as f64 * 0.86) / h;
        self.view_scale = sx.min(sy).clamp(500.0, 2_000_000.0);
    }
}

/// Ray intersection against a finite vertical Z-aligned cylinder `(cx, cy, r, z_bot..z_top)`.
fn ray_hit_z_cylinder(
    orig: [f64; 3],
    dir: [f64; 3],
    cx: f64,
    cy: f64,
    r: f64,
    z_bot: f64,
    z_top: f64,
) -> Option<f64> {
    let ox = orig[0] - cx;
    let oy = orig[1] - cy;
    let a = dir[0] * dir[0] + dir[1] * dir[1];
    let mut best: Option<f64> = None;

    if a > 1e-12 {
        let b = 2.0 * (ox * dir[0] + oy * dir[1]);
        let c = ox * ox + oy * oy - r * r;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let s = disc.sqrt();
            for t in [(-b - s) / (2.0 * a), (-b + s) / (2.0 * a)] {
                if t > 0.0 {
                    let z = orig[2] + t * dir[2];
                    if z >= z_bot && z <= z_top {
                        best = Some(best.map_or(t, |bt| bt.min(t)));
                    }
                }
            }
        }
    }
    if dir[2].abs() > 1e-9 {
        for z_cap in [z_bot, z_top] {
            let t = (z_cap - orig[2]) / dir[2];
            if t > 0.0 {
                let dx = ox + t * dir[0];
                let dy = oy + t * dir[1];
                if dx * dx + dy * dy <= r * r {
                    best = Some(best.map_or(t, |bt| bt.min(t)));
                }
            }
        }
    }
    best
}
