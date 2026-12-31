//! The board in 2D or 3D: drawing it, moving the view, and picking what is under the cursor.

use egui::{Pos2, Rect, Sense, Stroke, Vec2};
use visualiser_ui::ui;

use super::{
    PcbImportPage, ViewMode,
    draw::{BoardColors, draw_copper_shape, draw_label_pill, draw_scale_bar, fill_polygon, layer_color},
    overlay::BoardView,
};
use crate::{
    highlight::{FADED, FADED_POUR, Highlight},
    preview3d::{Mesh3dOptions, Preview3dFrame},
};
use pcb_3d::BoardCrop3d;
use pcb_features::extract_trace_path;
use pcb_import::{FeatureRole, Polarity, geometry::hypot2};

/// How much of the board is shown around what the view moves to (metres).
const FOCUS_MARGIN_M: f64 = 1.0e-3;

/// Closer than this to a small thing counts as on it (points).
const REACH_PX: f64 = 8.0;

/// What the cursor is hovering over or has pinned on the 2D/3D board canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HoveredItem {
    Drill(usize),
    Feature { layer_idx: usize, feat_idx: usize },
}

impl PcbImportPage {
    /// The board and its size, the copper that is on, and what stands out. Names from the board are in quotes, as they
    /// can be anything.
    fn board_description(&self, highlight: &Highlight) -> String {
        let quoted = |names: &mut dyn Iterator<Item = &str>| {
            names.map(|name| format!("\"{name}\"")).collect::<Vec<_>>().join(", ")
        };
        let mut text = format!("Board \"{}\"", self.board.name);
        if let Some((min, max)) = self.board.bounds_m() {
            text += &format!(", {:.1} × {:.1} mm", (max[0] - min[0]) * 1e3, (max[1] - min[1]) * 1e3);
        }
        if self.view_mode == ViewMode::View2d {
            text += if self.flip_bottom { ", seen from the bottom" } else { ", seen from the top" };
        }
        let is_on = |i: usize| self.layer_visible.get(i).copied().unwrap_or(true);
        let layers = self.board.layers.iter().enumerate().filter(|(i, _)| is_on(*i));
        text += &format!(". Copper layers: {}", quoted(&mut layers.map(|(_, layer)| layer.name.as_str())));
        match highlight {
            Highlight::None | Highlight::Faded => {}
            Highlight::Nets(nets) => {
                text += &format!(". Highlighted nets: {}", quoted(&mut nets.iter().map(String::as_str)));
            }
            Highlight::Component(name) => text += &format!(". Highlighted component: \"{name}\""),
        }
        if self.shows_elements() {
            text += &format!(". {}", self.elements_description());
        } else if self.shows_patterns() {
            text += &format!(". {}", self.patterns_description());
        } else if self.shows_route() {
            text += &format!(". {}", self.route_description());
        } else if self.shows_structures() {
            text += &format!(". {}", self.structures_description());
        }
        text
    }

    /// The board under a bar with its tools. It fills the area.
    pub(super) fn board_canvas_ui(&mut self, ui: &mut egui::Ui, show_solver_overlay: bool) {
        let side = if self.view_mode == ViewMode::View3d {
            "3D View"
        } else if self.flip_bottom {
            "Bottom View"
        } else {
            "Top View"
        };
        let level = match () {
            () if self.shows_elements() => ", Elements",
            () if self.shows_patterns() => ", Patterns",
            () if self.shows_route() => ", Route",
            () if self.shows_structures() => ", Structures",
            () => "",
        };
        let title = format!("{} — {side}{level}", self.board.name);
        ui::title_bar(ui, &title, |ui| {
            // From the right
            ui.selectable_value(&mut self.view_mode, ViewMode::View3d, "3D");
            ui.selectable_value(&mut self.view_mode, ViewMode::View2d, "2D");
            ui.separator();
            if self.view_mode == ViewMode::View3d {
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
                self.trace_button_ui(ui, show_solver_overlay);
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
                if ui.button("Fit").on_hover_text("Show the whole board").clicked() {
                    self.needs_fit = true;
                }
                self.trace_button_ui(ui, show_solver_overlay);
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
                        if let Highlight::Nets(nets) = &self.highlight
                            && let [net] = nets.as_slice()
                            && ui
                                .button("Net")
                                .on_hover_text(format!("Crop tightly around net '{net}'"))
                                .clicked()
                            && let Ok(path) = extract_trace_path(&self.board, net, None, None)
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
        let is_typing = ui.memory(|m| m.focused().is_some());
        if !is_typing && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.clear_highlight();
            self.levels.clear_selection();
            self.is_focused = false;
        }
        self.poll_elements(ui.ctx());
        self.poll_route(ui.ctx());
        self.poll_structures(ui.ctx());
        let highlight = self.shown_highlight();

        // Both views move, so that the other one is there too when it is opened
        if let Some((min, max)) = self.focus.take()
            && let Some((bmin, bmax)) = self.board.bounds_m()
        {
            let center = [0, 1].map(|k| 0.5 * (min[k] + max[k] - bmin[k] - bmax[k]));
            let radius_m = 0.5 * hypot2(max[0] - min[0], max[1] - min[1]);
            self.preview3d.focus(center, 1.2 * radius_m + FOCUS_MARGIN_M);
            self.focus_2d = Some((min, max));
        }
        if self.view_mode == ViewMode::View3d {
            let colors = BoardColors::of_ui(ui);
            let volumes = if show_solver_overlay { self.via_volumes(&colors) } else { Vec::new() };
            let opts = Mesh3dOptions {
                layer_visible: &self.layer_visible,
                show_pth_drills: self.show_pth_drills,
                show_npth_drills: self.show_npth_drills,
                fill_pours: self.fill_pours,
                highlight: &highlight,
                z_scale: self.preview3d.z_scale,
                dielectric_alpha: self.preview3d.dielectric_alpha,
                theme: pcb_stackup::ui::active_pcb_theme(ui.ctx()),
                volumes: &volumes,
            };
            let frame = self.preview3d.ui(
                ui,
                size,
                &self.board,
                &self.poly_cache,
                &opts,
            );

            ui::describe_view(ui, &frame.response, "Board in 3D", || self.board_description(&highlight));

            // 3D hover ray picking + click-to-highlight (suppressed while over the axis triad)
            if !frame.triad_hovered
                && let Some(hpos) = frame.response.hover_pos()
            {
                let (hit, hit_xy) = self.hit_test_3d(&frame, hpos);
                self.hovered_item = hit.filter(|_| !self.shows_level() || self.shows_trace());
                self.cursor_board_m = hit_xy;
                let places = self.places_3d(&frame, hpos);
                self.hover_level(&places, (REACH_PX * frame.meters_per_pixel).min(0.5e-3), frame.meters_per_pixel);
            } else {
                self.hover_level(&[], 0.0, 0.0);
                self.hovered_item = None;
                self.cursor_board_m = None;
            }
            if !show_solver_overlay && !frame.triad_hovered && frame.response.clicked() {
                self.apply_inspector_click();
            }

            let painter = ui.painter_at(frame.rect);
            let view = BoardView {
                project: &|[x, y, z]| frame.project_unclipped(x, y, z),
                pixels_per_m: 1.0 / frame.meters_per_pixel,
                is_3d: true,
            };
            if self.shows_elements() {
                // The line of sight goes up if the eye is below the board
                let middle = frame.unproject_ray(frame.rect.center());
                self.draw_elements(&painter, &colors, &view, middle.is_some_and(|(_, dir)| dir[2] > 0.0));
            } else if self.shows_patterns() {
                self.draw_patterns(&painter, &colors, &view);
            } else if self.shows_route() {
                self.draw_route(&painter, &colors, &view);
            } else if self.shows_structures() {
                self.draw_structures(&painter, &colors, &view);
            }
            let pins = self.show_pad_labels.then(|| self.draw_pin_names(&painter, &colors, &view, show_solver_overlay));
            self.draw_selected_item(&painter, &colors, &view);
            if show_solver_overlay {
                self.draw_profile(&painter, &colors, &view, pins.unwrap_or_default());
                if !frame.triad_hovered
                    && frame.response.clicked()
                    && let Some(pos) = frame.response.interact_pointer_pos()
                {
                    self.click_on_trace_board(&view, pos);
                }
            }
            if let Some(hpos) = frame.response.hover_pos()
                && let Some(tag) = self.port_hint().filter(|_| show_solver_overlay).or_else(|| self.short_hover_tag())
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
        if let Some((min, max)) = self.focus_2d.take() {
            self.fitted_size = None;
            self.view_center = [0, 1].map(|k| 0.5 * (min[k] + max[k]));
            let scale = |pixels: f32, size_m: f64| f64::from(pixels) / (1.2 * size_m + 2.0 * FOCUS_MARGIN_M);
            let scales = [scale(rect.width(), max[0] - min[0]), scale(rect.height(), max[1] - min[1])];
            self.view_scale = scales[0].min(scales[1]).clamp(500.0, 2_000_000.0);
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

        let (center, scale) = (self.view_center, self.view_scale);
        let to_screen =
            move |p: [f64; 2]| -> Pos2 { board_to_screen(rect, center, scale, x_sign, p) };
        let to_board = move |sp: Pos2| -> [f64; 2] {
            [
                center[0] + ((sp.x - rect.center().x) as f64 / scale) * x_sign,
                center[1] - (sp.y - rect.center().y) as f64 / scale,
            ]
        };

        // Update hover cursor & hit test
        self.cursor_board_m = resp.hover_pos().map(to_board);
        let hit = self.cursor_board_m.and_then(|bp| self.hit_test(bp, REACH_PX / self.view_scale));
        // On a trace, that is another one to go on to
        self.hovered_item = hit.filter(|_| !self.shows_level() || self.shows_trace());
        if self.shows_level() {
            let places = self.cursor_board_m.map(|p| self.places_2d(p)).unwrap_or_default();
            self.hover_level(&places, REACH_PX / self.view_scale, 1.0 / self.view_scale);
        }

        ui::describe_view(ui, &resp, "Board in 2D", || self.board_description(&highlight));

        let painter = ui.painter_at(rect);
        let colors = BoardColors::of_ui(ui);
        painter.rect_filled(rect, 0.0, colors.canvas);

        // 1. Board outline (`Edge.Cuts`) + dimension labels
        if self.show_outline && self.board.outline.len() >= 3 {
            let pts: Vec<Pos2> = self.board.outline.iter().map(|&p| to_screen(p)).collect();
            fill_polygon(&painter, &self.outline_poly, colors.substrate, &to_screen);
            painter.add(egui::Shape::closed_line(pts, Stroke::new(1.5, colors.edge)));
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

        let fades_others = highlight.is_some();
        let pcb_theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());

        // What is highlighted goes over all layers
        let on_top = layer_order.iter().map(|&idx| (true, idx)).filter(|_| fades_others);
        let passes = layer_order.iter().map(|&idx| (false, idx)).chain(on_top);
        for (is_on_top, idx) in passes {
            if !self.layer_visible.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let base = layer_color(pcb_theme, idx);
            for (f_idx, feat) in self.board.layers[idx].features.iter().enumerate() {
                let is_highlighted = highlight.has_feature(feat);
                // A pour stays below what is cut out of it
                let goes_on_top = is_highlighted && feat.role != FeatureRole::Pour;
                if goes_on_top != is_on_top {
                    continue;
                }
                let is_hovered = matches!(
                    self.hovered_item,
                    Some(HoveredItem::Feature { layer_idx, feat_idx })
                        if layer_idx == idx && feat_idx == f_idx
                );
                let alpha = if feat.polarity == Polarity::Clear {
                    255
                } else if is_highlighted || is_hovered {
                    if feat.role == FeatureRole::Pour { 145 } else { 245 }
                } else if fades_others {
                    let opacity = if feat.role == FeatureRole::Pour { FADED_POUR } else { FADED };
                    (255.0 * opacity) as u8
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
            let ends = d.ends().map(to_screen);
            let r_px = (0.5 * d.drill_diameter_m * self.view_scale).max(2.0) as f32;
            let is_hl = highlight.has_drill(d);
            let is_hov = matches!(self.hovered_item, Some(HoveredItem::Drill(i)) if i == d_idx);
            let ring_col = if is_hov {
                colors.hover
            } else if is_hl {
                colors.via_highlight
            } else if fades_others {
                colors.via.gamma_multiply(FADED)
            } else if d.plated {
                colors.via
            } else {
                colors.text_muted
            };
            for (radius, color) in [(r_px + 1.4, ring_col), ((r_px * 0.65).max(1.0), colors.canvas)] {
                painter.circle_filled(ends[0], radius, color);
                if d.slot_half_m.is_some() {
                    painter.line_segment(ends, Stroke::new(2.0 * radius, color));
                    painter.circle_filled(ends[1], radius, color);
                }
            }
        }

        // 4. Cut-outs, over the copper and vias that they take away
        if self.show_outline {
            for (ring, polygon) in self.board.cutouts.iter().zip(&self.cutout_polys) {
                fill_polygon(&painter, polygon, colors.canvas, &to_screen);
                let ring = ring.iter().map(|&p| to_screen(p)).collect();
                painter.add(egui::Shape::closed_line(ring, Stroke::new(1.5, colors.edge)));
            }
        }

        // 5. What was found on the board, then the solver overlay (only on Impedance tab)
        let view = BoardView {
            project: &|[x, y, _]| Some(to_screen([x, y])),
            pixels_per_m: self.view_scale,
            is_3d: false,
        };
        if self.shows_elements() {
            self.draw_elements(&painter, &colors, &view, self.flip_bottom);
        } else if self.shows_patterns() {
            self.draw_patterns(&painter, &colors, &view);
        } else if self.shows_route() {
            self.draw_route(&painter, &colors, &view);
        } else if self.shows_structures() {
            self.draw_structures(&painter, &colors, &view);
        }
        let has_names = self.show_pad_labels && self.view_scale >= 12_000.0;
        let pins = has_names.then(|| self.draw_pin_names(&painter, &colors, &view, show_solver_overlay));
        self.draw_selected_item(&painter, &colors, &view);
        if show_solver_overlay {
            self.draw_profile(&painter, &colors, &view, pins.unwrap_or_default());
            if let Some(at) = resp.hover_pos()
                && let Some(hint) = self.port_hint()
            {
                draw_label_pill(&painter, at + Vec2::new(12.0, -14.0), &hint, colors.plate, colors.hover);
            }
        }

        // 6. Auto-scaling metric scale bar in bottom-left corner
        draw_scale_bar(&painter, rect, self.view_scale, colors.text);

        // 6b. 2D Ruler measurement overlay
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

        // 7. Click interaction
        let mut clicked = None;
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
            } else if show_solver_overlay {
                clicked = resp.interact_pointer_pos();
            } else {
                self.apply_inspector_click();
            }
        }
        if let Some(pos) = clicked {
            // The view borrows the page's own
            let (center, scale) = (self.view_center, self.view_scale);
            let project = move |[x, y, _]: [f64; 3]| Some(board_to_screen(rect, center, scale, x_sign, [x, y]));
            let view = BoardView { project: &project, pixels_per_m: scale, is_3d: false };
            self.click_on_trace_board(&view, pos);
        }
    }

    fn apply_inspector_click(&mut self) {
        if self.shows_elements() {
            self.levels.click();
            if !self.levels.is_anything_hovered() {
                self.clear_highlight();
            }
            return;
        }
        if self.shows_patterns() {
            self.levels.patterns.click();
            if !self.levels.patterns.is_anything_hovered() {
                self.clear_highlight();
            }
            return;
        }
        if self.shows_route() {
            self.click_on_route();
            return;
        }
        if self.shows_structures() {
            self.click_on_structures();
            return;
        }
        match self.hovered_item.clone() {
            Some(item) if self.selected_item.as_ref() != Some(&item) => self.highlight_item(item),
            _ => self.clear_highlight(),
        }
    }

    fn short_hover_tag(&self) -> Option<String> {
        if self.shows_level() {
            return self.hovered_level_text();
        }
        match self.hovered_item.as_ref()? {
            HoveredItem::Drill(i) => {
                let d = self.board.drills.get(*i)?;
                let net = d.net.as_deref().unwrap_or("—");
                Some(format!(
                    "{} {} ({net})",
                    if d.plated { "Via" } else { "Hole" },
                    d.size_label()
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
            let r = 0.5 * d.drill_diameter_m + 0.5 * tol_m;
            // A slot as a row of holes that overlap
            let [a, b] = d.ends();
            let steps = (hypot2(b[0] - a[0], b[1] - a[1]) / r).ceil().clamp(0.0, 64.0) as usize;
            for step in 0..=steps {
                let t = step as f64 / steps.max(1) as f64;
                let cx = a[0] + t * (b[0] - a[0]) - frame.center[0];
                let cy = a[1] + t * (b[1] - a[1]) - frame.center[1];
                if let Some(t) = ray_hit_z_cylinder(orig, dir, cx, cy, r, z_bot, z_top) {
                    consider(t, 0, HoveredItem::Drill(d_idx), d.center);
                }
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
            if d.shape().distance_to_point(bp) <= tol_m {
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

    /// The way back to the trace from anywhere on the board.
    fn trace_button_ui(&mut self, ui: &mut egui::Ui, is_trace_board: bool) {
        if is_trace_board
            && self.solved().is_some()
            && ui.button("Trace").on_hover_text("Show the whole trace").clicked()
        {
            self.look_at_trace();
        }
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

fn board_to_screen(rect: Rect, view_center: [f64; 2], scale: f64, x_sign: f64, p: [f64; 2]) -> Pos2 {
    Pos2::new(
        rect.center().x + ((p[0] - view_center[0]) * x_sign * scale) as f32,
        rect.center().y - ((p[1] - view_center[1]) * scale) as f32,
    )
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
