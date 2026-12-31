//! The board as the tabs show it: the tools above it, what each tab puts on it, and what a click does.

use std::collections::BTreeMap;

use egui::{Pos2, Rect, Stroke, Vec2};
use visualiser_ui::ui;

use super::{
    BoardTab, PcbImportPage,
    board_canvas::{CanvasFrame, HoveredItem, OnBoard, ViewMode},
    draw::{BoardColors, draw_label_pill},
};
use crate::highlight::Highlight;
use pcb_import::{BoardCrop3d, extract_trace_path};

/// With less room above the board, the maps of the Power tab are in a list.
const ROOM_FOR_MAPS: f32 = 720.0;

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
        if self.canvas.view_mode == ViewMode::View2d {
            text += if self.canvas.flip_bottom { ", seen from the bottom" } else { ", seen from the top" };
        }
        let is_on = |i: usize| self.canvas.layer_visible.get(i).copied().unwrap_or(true);
        let layers = self.board.layers.iter().enumerate().filter(|(i, _)| is_on(*i));
        text += &format!(". Copper layers: {}", quoted(&mut layers.map(|(_, layer)| layer.name.as_str())));
        match highlight {
            Highlight::None => {}
            Highlight::Nets(nets) => {
                text += &format!(". Highlighted nets: {}", quoted(&mut nets.iter().map(String::as_str)));
            }
            Highlight::Component(name) => text += &format!(". Highlighted component: \"{name}\""),
        }
        text
    }

    /// The board under a bar with its tools. It fills the area.
    pub(super) fn board_canvas_ui(&mut self, ui: &mut egui::Ui, tab: BoardTab) {
        self.board_tools_ui(ui, tab);
        let is_typing = ui.memory(|m| m.focused().is_some());
        if !is_typing && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.clear_highlight();
            self.is_focused = false;
            self.power.clear_selection();
        }

        let colors = BoardColors::of_ui(ui);
        let highlight = self.shown_highlight();
        let is_3d = self.canvas.is_3d();
        let is_cropping = self.crop_mode && tab == BoardTab::Inspector;
        let volumes = if tab == BoardTab::Trace && is_3d { self.via_volumes(&colors) } else { Vec::new() };
        let pictured = (tab == BoardTab::Power).then(|| self.pictured_power(ui)).flatten();
        let vias = if tab == BoardTab::Power { self.via_paints(ui) } else { BTreeMap::new() };
        let on_board = OnBoard {
            highlight: &highlight,
            maps: pictured.as_ref().map(|pictured| &pictured.maps),
            vias: &vias,
            volumes: &volumes,
            drag_moves: !is_cropping,
            // The size of the crop goes in the same place
            shows_width: !is_cropping,
        };
        let frame = self.canvas.show(ui, &self.board, &on_board);

        let name = if is_3d { "Board in 3D" } else { "Board in 2D" };
        ui::describe_view(ui, &frame.response, name, || {
            let power = if tab == BoardTab::Power { self.power_description() } else { String::new() };
            self.board_description(&highlight) + &power
        });
        let (painter, view) = (&frame.painter, &frame.view);
        let has_names = self.canvas.show_pad_labels && (is_3d || view.pixels_per_m >= 12_000.0);
        let pins = has_names.then(|| self.draw_pin_names(painter, &colors, view, tab == BoardTab::Trace));
        self.draw_selected_item(painter, &colors, view);

        let clicked = frame.response.clicked() && !frame.is_on_axes;
        let hint = match tab {
            BoardTab::Inspector => {
                if !is_3d {
                    self.ruler_and_crop_ui(&frame, &colors);
                }
                if clicked && (is_3d || !self.measure_mode) {
                    self.apply_inspector_click();
                }
                self.short_hover_tag().filter(|_| is_3d)
            }
            BoardTab::Trace => {
                self.draw_profile(painter, &colors, view, pins.unwrap_or_default());
                let hint = self.port_hint().or_else(|| self.short_hover_tag().filter(|_| is_3d));
                if clicked && let Some(at) = frame.response.interact_pointer_pos() {
                    self.click_on_trace_board(view, at);
                }
                hint
            }
            BoardTab::Power => self.power_on_board_ui(ui, &frame, &colors, clicked),
        };
        if let Some(at) = frame.response.hover_pos()
            && let Some(hint) = hint
        {
            draw_label_pill(painter, at + Vec2::new(12.0, -14.0), &hint, colors.plate, colors.hover);
        }
    }

    fn board_tools_ui(&mut self, ui: &mut egui::Ui, tab: BoardTab) {
        let (is_inspector, is_trace) = (tab == BoardTab::Inspector, tab == BoardTab::Trace);
        let is_3d = self.canvas.is_3d();
        let side = if is_3d {
            "3D View"
        } else if self.canvas.flip_bottom {
            "Bottom View"
        } else {
            "Top View"
        };
        let title = format!("{} — {side}", self.board.name);
        ui::title_bar(ui, &title, |ui| {
            // From the right. With little room, they are closer together
            let has_room = tab != BoardTab::Power || ui.available_width() > ROOM_FOR_MAPS;
            if !has_room {
                ui.spacing_mut().item_spacing.x *= 0.5;
            }
            let gap = |ui: &mut egui::Ui| {
                if has_room {
                    ui.separator();
                }
            };
            ui.selectable_value(&mut self.canvas.view_mode, ViewMode::View3d, "3D");
            ui.selectable_value(&mut self.canvas.view_mode, ViewMode::View2d, "2D");
            if tab == BoardTab::Power {
                gap(ui);
                self.map_picker_ui(ui, has_room);
            }
            gap(ui);
            if is_3d {
                // The maps take up the room on the Power tab, and the axes on the board do the same
                if tab != BoardTab::Power {
                    if ui.button("Side").clicked() {
                        self.canvas.preview3d.set_side();
                    }
                    if ui.button("Front").clicked() {
                        self.canvas.preview3d.set_front();
                    }
                    if ui.button("Top").clicked() {
                        self.canvas.preview3d.set_top();
                    }
                }
                if ui.button("Iso").clicked() {
                    self.canvas.preview3d.set_iso();
                }
                self.trace_button_ui(ui, is_trace);
                gap(ui);
                let mut diel_pct = (self.canvas.preview3d.dielectric_alpha * 100.0).round();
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
                    self.canvas.preview3d.dielectric_alpha = diel_pct / 100.0;
                    self.canvas.preview3d.invalidate();
                }
                let mut z_scale = self.canvas.preview3d.z_scale;
                if ui
                    .add(
                        egui::DragValue::new(&mut z_scale)
                            .prefix("Z×")
                            .speed(0.1)
                            .range(1.0..=20.0),
                    )
                    .changed()
                {
                    self.canvas.preview3d.z_scale = z_scale;
                    self.canvas.preview3d.invalidate();
                }
            } else {
                if ui.button("Fit").on_hover_text("Show the whole board").clicked() {
                    self.canvas.needs_fit = true;
                }
                self.trace_button_ui(ui, is_trace);
                if ui
                    .button(if self.canvas.flip_bottom { "Top" } else { "Flip" })
                    .on_hover_text("Flip board between Top and Bottom view")
                    .clicked()
                {
                    self.canvas.flip_bottom = !self.canvas.flip_bottom;
                }
                if is_inspector {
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
    }

    /// Measures between two points, and chooses the part of the board for a 3D simulation.
    fn ruler_and_crop_ui(&mut self, frame: &CanvasFrame, colors: &BoardColors) {
        let CanvasFrame { response: resp, painter, view, .. } = frame;
        let at = |[x, y]: [f64; 2]| view.project([x, y, 0.0]).unwrap_or_default();
        if self.measure_mode
            && resp.clicked()
            && let Some(cursor) = self.canvas.cursor_board_m
        {
            if self.measure_start.is_none() || self.measure_end.is_some() {
                self.measure_start = Some(cursor);
                self.measure_end = None;
            } else {
                self.measure_end = Some(cursor);
            }
        }
        if self.measure_mode
            && let Some(p0) = self.measure_start
            && let Some(p1) = self.measure_end.or(self.canvas.cursor_board_m)
        {
            let s0 = at(p0);
            let s1 = at(p1);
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
                painter,
                mid,
                &format!("{dist:.3} mm (Δx={dx:+.3}, Δy={dy:+.3}, {ang:.1}°)"),
                colors.plate,
                col,
            );
        }

        if !self.crop_mode {
            return;
        }
        let pointer = resp.interact_pointer_pos().and_then(|at| view.to_board(at));
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(from) = pointer
        {
            self.crop_drag_start = Some(from);
            self.crop_rect_m = Some((from, from));
        }
        if resp.dragged_by(egui::PointerButton::Primary)
            && let (Some(start), Some(cur)) = (self.crop_drag_start, pointer)
        {
            self.crop_rect_m = Some((
                [start[0].min(cur[0]), start[1].min(cur[1])],
                [start[0].max(cur[0]), start[1].max(cur[1])],
            ));
        }
        if resp.drag_stopped_by(egui::PointerButton::Primary) {
            self.crop_drag_start = None;
        }

        if let Some((c_lo, c_hi)) = self.crop_rect_m
            && (c_hi[0] - c_lo[0]) > 1e-6
            && (c_hi[1] - c_lo[1]) > 1e-6
        {
            let p0 = at(c_lo);
            let p1 = at(c_hi);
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
                painter,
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
    }

    fn apply_inspector_click(&mut self) {
        match self.canvas.hovered_item.clone() {
            Some(item) if self.selected_item.as_ref() != Some(&item) => self.highlight_item(item),
            _ => self.clear_highlight(),
        }
    }

    fn short_hover_tag(&self) -> Option<String> {
        match self.canvas.hovered_item.as_ref()? {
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

    /// The way back to the trace from anywhere on the board.
    fn trace_button_ui(&mut self, ui: &mut egui::Ui, is_trace_board: bool) {
        if is_trace_board
            && self.solved().is_some()
            && ui.button("Trace").on_hover_text("Show the whole trace").clicked()
        {
            self.look_at_trace();
        }
    }
}
