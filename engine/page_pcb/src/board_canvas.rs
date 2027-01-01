//! The board in 2D or 3D, without anything of the tabs that show it: what is on, where the view is, and what is under the
//! pointer. A tab says what stands out and which maps lie on the copper, and then draws its own on top with the
//! [`BoardView`] that it gets back.

use std::collections::BTreeMap;

use egui::{Color32, Painter, Pos2, Rect, Response, Sense, Stroke, Vec2};
use visualiser_ui::ui;

use pcb_import::{CopperShape, FeatureRole, PcbBoard, Polarity, geometry::hypot2};

use crate::{
    draw::{BoardColors, draw_copper_shape, draw_scale_bar, fill_polygon, layer_color},
    highlight::{FADED, FADED_POUR, Highlight},
    layer_maps::LayerMaps,
    preview3d::{BarrelPart, BoardPreview3d, CachedPolygon, Mesh3dOptions, Preview3dFrame, Volume},
    search::Bounds,
};

/// How much of the board is shown around what the view moves to (metres).
const FOCUS_MARGIN_M: f64 = 1.0e-3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewMode {
    View2d,
    View3d,
}

/// What the cursor is hovering over or has pinned on the 2D/3D board canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HoveredItem {
    Drill(usize),
    Feature { layer_idx: usize, feat_idx: usize },
}

/// How a via is painted.
pub(super) struct ViaPaint {
    /// Of its ring, seen from above.
    pub(super) color: Color32,
    /// Of its barrel, seen from the side.
    pub(super) parts: Vec<BarrelPart>,
}

/// What a tab puts on the board.
pub(super) struct OnBoard<'a> {
    pub(super) highlight: &'a Highlight,
    /// The rest of the board is faint under them. They take the place of the highlight.
    pub(super) maps: Option<&'a LayerMaps>,
    /// Vias that aren't in the usual colour, by the index of their hole.
    pub(super) vias: &'a BTreeMap<usize, ViaPaint>,
    /// In 3D.
    pub(super) volumes: &'a [Volume],
    /// Dragging with the main button moves the 2D view.
    pub(super) drag_moves: bool,
    /// The width of the board is written above it.
    pub(super) shows_width: bool,
}

/// Where the board is on the screen.
pub(super) struct BoardView {
    kind: ViewKind,
    pub(super) pixels_per_m: f64,
    pub(super) is_3d: bool,
}

enum ViewKind {
    Flat { middle: Pos2, center: [f64; 2], x_sign: f64 },
    Space(Box<Preview3dFrame>),
}

impl BoardView {
    /// Seen from above, with `center` on the board at `middle` on the screen.
    pub(super) fn flat(middle: Pos2, center: [f64; 2], pixels_per_m: f64, is_flipped: bool) -> Self {
        let x_sign = if is_flipped { -1.0 } else { 1.0 };
        Self { kind: ViewKind::Flat { middle, center, x_sign }, pixels_per_m, is_3d: false }
    }

    /// Where `(x, y, z)` in the board is on the screen (metres, `z` from its bottom). `None` if it is behind the camera.
    pub(super) fn project(&self, [x, y, z]: [f64; 3]) -> Option<Pos2> {
        match &self.kind {
            ViewKind::Flat { .. } => Some(self.seen_from_above([x, y])),
            ViewKind::Space(frame) => frame.project_unclipped(x, y, z),
        }
    }

    /// The points at height `z`, or nothing if one of them can't be seen.
    pub(super) fn project_all(&self, points: &[[f64; 2]], z: f64) -> Option<Vec<Pos2>> {
        points.iter().map(|p| self.project([p[0], p[1], z])).collect()
    }

    pub(super) fn seen_from_above(&self, p: [f64; 2]) -> Pos2 {
        let ViewKind::Flat { middle, center, x_sign } = self.kind else { return Pos2::ZERO };
        Pos2::new(
            middle.x + ((p[0] - center[0]) * x_sign * self.pixels_per_m) as f32,
            middle.y - ((p[1] - center[1]) * self.pixels_per_m) as f32,
        )
    }

    /// Where the line of sight through a point of the 3D view is at height `z`.
    pub(super) fn at_height(&self, at: Pos2, z: f64) -> Option<[f64; 2]> {
        let ViewKind::Space(frame) = &self.kind else { return None };
        let (from, way) = frame.unproject_ray(at)?;
        let along = (z * frame.z_scale - frame.center[2] - from[2]) / way[2];
        (along > 0.0).then(|| [0, 1].map(|k| from[k] + along * way[k] + frame.center[k]))
    }

    /// Where the 3D view is seen from (metres, like in [`Self::project`]).
    pub(super) fn eye(&self) -> Option<[f64; 3]> {
        let ViewKind::Space(frame) = &self.kind else { return None };
        Some(frame.eye)
    }

    /// The place on the board at a point of the 2D view.
    pub(super) fn to_board(&self, at: Pos2) -> Option<[f64; 2]> {
        let ViewKind::Flat { middle, center, x_sign } = self.kind else { return None };
        let [x, y] = [at.x - middle.x, at.y - middle.y].map(|pixels| f64::from(pixels) / self.pixels_per_m);
        Some([center[0] + x * x_sign, center[1] - y])
    }
}

/// The view that was drawn, for a tab to go on with.
pub(super) struct CanvasFrame {
    pub(super) response: Response,
    pub(super) painter: Painter,
    pub(super) view: BoardView,
    /// The pointer is on the axes in the corner of the 3D view, not on the board.
    pub(super) is_on_axes: bool,
    /// Where to paint what goes over the board, but below the labels.
    pub(super) below_labels: egui::layers::ShapeIdx,
}

pub(super) struct BoardCanvas {
    /// Per-layer, per-feature cached polygon triangulation (`Some` for `CopperShape::Polygon`).
    poly_cache: Vec<Vec<Option<CachedPolygon>>>,
    /// The board's outline, to fill it.
    outline_poly: CachedPolygon,
    cutout_polys: Vec<CachedPolygon>,

    pub(super) view_mode: ViewMode,
    pub(super) preview3d: BoardPreview3d,
    pub(super) layer_visible: Vec<bool>,
    pub(super) show_pth_drills: bool,
    pub(super) show_npth_drills: bool,
    pub(super) show_outline: bool,
    pub(super) show_pad_labels: bool,
    pub(super) fill_pours: bool,
    pub(super) flip_bottom: bool,

    pub(super) hovered_item: Option<HoveredItem>,
    pub(super) cursor_board_m: Option<[f64; 2]>,

    /// Moves the view to this part of the board in the next frame.
    pub(super) focus: Option<Bounds>,
    /// The same for the 2D view, until it is open.
    focus_2d: Option<Bounds>,
    /// What is in the middle of the 2D view (metres).
    pub(super) view_center: [f64; 2],
    pub(super) view_scale: f64,
    pub(super) needs_fit: bool,
    /// The size that the board was fitted to, until it is moved or zoomed.
    fitted_size: Option<Vec2>,
}

impl BoardCanvas {
    pub(super) fn new() -> Self {
        Self {
            poly_cache: Vec::new(),
            outline_poly: CachedPolygon::default(),
            cutout_polys: Vec::new(),
            view_mode: ViewMode::View2d,
            preview3d: BoardPreview3d::new(),
            layer_visible: Vec::new(),
            show_pth_drills: true,
            show_npth_drills: true,
            show_outline: true,
            show_pad_labels: true,
            fill_pours: true,
            flip_bottom: false,
            hovered_item: None,
            cursor_board_m: None,
            focus: None,
            focus_2d: None,
            view_center: [0.0, 0.0],
            view_scale: 40_000.0,
            needs_fit: true,
            fitted_size: None,
        }
    }

    /// Shows all of another board. What is on besides its layers stays.
    pub(super) fn set_board(&mut self, board: &PcbBoard) {
        let ring = |ring: &Vec<[f64; 2]>| CachedPolygon::of_polygon(ring, &[]);
        self.poly_cache = build_poly_cache(board);
        self.outline_poly = ring(&board.outline);
        self.cutout_polys = board.cutouts.iter().map(ring).collect();
        self.layer_visible = vec![true; board.layers.len()];
        self.hovered_item = None;
        self.focus = None;
        self.focus_2d = None;
        self.needs_fit = true;
        self.preview3d.set_iso();
        self.preview3d.invalidate();
    }

    pub(super) fn is_3d(&self) -> bool {
        self.view_mode == ViewMode::View3d
    }

    pub(super) fn is_layer_on(&self, layer: usize) -> bool {
        self.layer_visible.get(layer) != Some(&false)
    }

    /// The layers that are on, from the front of the 2D view to its back.
    pub(super) fn layers_from_front(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = (0..self.layer_visible.len()).filter(|&layer| self.is_layer_on(layer)).collect();
        if self.flip_bottom {
            layers.reverse();
        }
        layers
    }

    /// Draws the board in all that is left of `ui`, and moves the view.
    pub(super) fn show(&mut self, ui: &mut egui::Ui, board: &PcbBoard, on_board: &OnBoard<'_>) -> CanvasFrame {
        let size = ui.available_size().max(Vec2::new(200.0, 160.0));
        // Both views move, so that the other one is there too when it is opened
        if let Some((min, max)) = self.focus.take()
            && let Some((bmin, bmax)) = board.bounds_m()
        {
            let center = [0, 1].map(|k| 0.5 * (min[k] + max[k] - bmin[k] - bmax[k]));
            let radius_m = 0.5 * hypot2(max[0] - min[0], max[1] - min[1]);
            self.preview3d.focus(center, 1.2 * radius_m + FOCUS_MARGIN_M);
            self.focus_2d = Some((min, max));
        }
        if self.is_3d() { self.show_3d(ui, size, board, on_board) } else { self.show_2d(ui, size, board, on_board) }
    }

    fn show_3d(&mut self, ui: &mut egui::Ui, size: Vec2, board: &PcbBoard, on_board: &OnBoard<'_>) -> CanvasFrame {
        let barrels = on_board.vias.iter().map(|(&hole, via)| (hole, via.parts.clone())).collect();
        let opts = Mesh3dOptions {
            layer_visible: &self.layer_visible,
            show_pth_drills: self.show_pth_drills,
            show_npth_drills: self.show_npth_drills,
            fill_pours: self.fill_pours,
            highlight: on_board.highlight,
            z_scale: self.preview3d.z_scale,
            dielectric_alpha: self.preview3d.dielectric_alpha,
            theme: pcb_stackup::ui::active_pcb_theme(ui.ctx()),
            volumes: on_board.volumes,
            maps: on_board.maps.map(|maps| &maps.on_copper),
            barrels: &barrels,
        };
        let frame = self.preview3d.ui(ui, size, board, &self.poly_cache, &opts);
        let over = frame.response.hover_pos().filter(|_| !frame.triad_hovered);
        (self.hovered_item, self.cursor_board_m) =
            over.map_or((None, None), |at| self.hit_test_3d(board, &frame, at));
        let painter = ui.painter_at(frame.rect);
        CanvasFrame {
            response: frame.response.clone(),
            below_labels: painter.add(egui::Shape::Noop),
            painter,
            is_on_axes: frame.triad_hovered,
            view: BoardView { pixels_per_m: 1.0 / frame.meters_per_pixel, is_3d: true, kind: ViewKind::Space(Box::new(frame)) },
        }
    }

    fn show_2d(&mut self, ui: &mut egui::Ui, size: Vec2, board: &PcbBoard, on_board: &OnBoard<'_>) -> CanvasFrame {
        let highlight = on_board.highlight;
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        self.move_2d(ui, rect, &resp, board, on_board.drag_moves);

        let view = BoardView::flat(rect.center(), self.view_center, self.view_scale, self.flip_bottom);
        let to_screen = |p: [f64; 2]| view.seen_from_above(p);
        self.cursor_board_m = resp.hover_pos().and_then(|at| view.to_board(at));
        self.hovered_item = self.cursor_board_m.and_then(|at| self.hit_test(board, at, 8.0 / self.view_scale));

        let painter = ui.painter_at(rect);
        let colors = BoardColors::of_ui(ui);
        painter.rect_filled(rect, 0.0, colors.canvas);

        // 1. Board outline (`Edge.Cuts`) + dimension labels
        if self.show_outline && board.outline.len() >= 3 {
            let pts: Vec<Pos2> = board.outline.iter().map(|&p| to_screen(p)).collect();
            fill_polygon(&painter, &self.outline_poly, colors.substrate, &to_screen);
            painter.add(egui::Shape::closed_line(pts, Stroke::new(1.5, colors.edge)));
            if on_board.shows_width && let Some((bmin, bmax)) = board.bounds_m() {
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

        // 2. Copper layers from the back to the front
        let layer_order: Vec<usize> = self.layers_from_front().into_iter().rev().collect();
        let has_map = on_board.maps.is_some();
        let fades_others = highlight.is_some() || has_map;
        let pcb_theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());

        // The cells of a mesh take the place of the copper
        let is_mesh = on_board.maps.is_some_and(|maps| maps.is_cells);
        // What is highlighted goes over all layers
        let on_top = layer_order.iter().map(|&idx| (true, idx)).filter(|_| fades_others);
        let passes = layer_order.iter().map(|&idx| (false, idx)).chain(on_top);
        for (is_on_top, idx) in passes.filter(|_| !is_mesh) {
            let base = layer_color(pcb_theme, idx);
            for (f_idx, feat) in board.layers[idx].features.iter().enumerate() {
                let is_highlighted = !has_map && highlight.has_feature(feat);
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
        if let Some(maps) = on_board.maps {
            self.draw_maps(&painter, &colors, board, maps, &layer_order, &to_screen);
        }

        // 3. Drills (PTH / NPTH)
        for (d_idx, d) in board.drills.iter().enumerate() {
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
            let ring = on_board.vias.get(&d_idx).map(|via| via.color);
            let ring_col = if let (Some(color), false) = (ring, is_hov) {
                color
            } else if is_hov {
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
            if is_mesh {
                // The cells in it are part of the mesh
                let stroke = Stroke::new(if ring.is_some() { 2.0 } else { 1.0 }, ring_col);
                let round_ends = if d.slot_half_m.is_some() { 2 } else { 1 };
                ends[..round_ends].iter().for_each(|&end| _ = painter.circle_stroke(end, r_px, stroke));
                continue;
            }
            let ring_px = if ring.is_some() { 3.0 } else { 1.4 };
            for (radius, color) in [(r_px + ring_px, ring_col), ((r_px * 0.65).max(1.0), colors.canvas)] {
                painter.circle_filled(ends[0], radius, color);
                if d.slot_half_m.is_some() {
                    painter.line_segment(ends, Stroke::new(2.0 * radius, color));
                    painter.circle_filled(ends[1], radius, color);
                }
            }
        }

        // 4. Cut-outs, over the copper and vias that they take away
        if self.show_outline {
            for (ring, polygon) in board.cutouts.iter().zip(&self.cutout_polys) {
                fill_polygon(&painter, polygon, colors.canvas, &to_screen);
                let ring = ring.iter().map(|&p| to_screen(p)).collect();
                painter.add(egui::Shape::closed_line(ring, Stroke::new(1.5, colors.edge)));
            }
        }

        // 5. Auto-scaling metric scale bar in bottom-left corner
        let below_labels = painter.add(egui::Shape::Noop);
        draw_scale_bar(&painter, rect, self.view_scale, colors.text);
        CanvasFrame { response: resp, painter, view, is_on_axes: false, below_labels }
    }

    fn move_2d(&mut self, ui: &egui::Ui, rect: Rect, resp: &Response, board: &PcbBoard, drag_moves: bool) {
        if self.needs_fit || self.fitted_size.is_some_and(|size| size != rect.size()) {
            self.fit_to(board, rect);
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
        if resp.dragged() && (drag_moves || !resp.dragged_by(egui::PointerButton::Primary)) {
            let d = resp.drag_delta();
            let x_sign = if self.flip_bottom { -1.0 } else { 1.0 };
            self.fitted_size = None;
            self.view_center[0] -= f64::from(d.x) / self.view_scale * x_sign;
            self.view_center[1] += f64::from(d.y) / self.view_scale;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.fitted_size = None;
                let factor = (1.0 + f64::from(scroll) * 0.002).clamp(0.5, 2.0);
                self.view_scale = (self.view_scale * factor).clamp(500.0, 2_000_000.0);
            }
        }
    }

    /// `layers` are from the back to the front.
    fn draw_maps(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        board: &PcbBoard,
        maps: &LayerMaps,
        layers: &[usize],
        to_screen: &impl Fn([f64; 2]) -> Pos2,
    ) {
        let shown = if maps.is_everywhere { &layers[layers.len().saturating_sub(1)..] } else { layers };
        for &layer in shown {
            maps.draw(painter, board.layers[layer].stackup_row, to_screen);
        }
        if !maps.is_everywhere || maps.is_cells {
            return;
        }
        // Where on the board it is
        for &layer in shown {
            let color = ui::with_alpha(colors.text, 36);
            for (index, feature) in board.layers[layer].features.iter().enumerate() {
                if feature.polarity == Polarity::Dark && feature.role != FeatureRole::Pour {
                    let polygon = self.poly_cache[layer][index].as_ref();
                    let (shape, role) = (&feature.shape, feature.role);
                    draw_copper_shape(painter, shape, role, polygon, true, color, self.view_scale, to_screen);
                }
            }
        }
    }

    fn hit_test_3d(
        &self,
        board: &PcbBoard,
        frame: &Preview3dFrame,
        screen_pos: Pos2,
    ) -> (Option<HoveredItem>, Option<[f64; 2]>) {
        let Some((orig, dir)) = frame.unproject_ray(screen_pos) else {
            return (None, None);
        };
        let z_spans = board.stackup.z_spans_from_bottom();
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
        for (d_idx, d) in board.drills.iter().enumerate() {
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
            for (l_idx, layer) in board.layers.iter().enumerate() {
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

    fn hit_test(&self, board: &PcbBoard, bp: [f64; 2], tol_m: f64) -> Option<HoveredItem> {
        // 1. Drills first (small targets, highest priority)
        for (i, d) in board.drills.iter().enumerate() {
            if (d.plated && !self.show_pth_drills) || (!d.plated && !self.show_npth_drills) {
                continue;
            }
            if d.shape().distance_to_point(bp) <= tol_m {
                return Some(HoveredItem::Drill(i));
            }
        }

        // 2. Traces & Pads on front-to-back visible layers
        let n = board.layers.len();
        let front_to_back: Vec<usize> = if self.flip_bottom {
            (0..n).rev().collect()
        } else {
            (0..n).collect()
        };
        for &l_idx in &front_to_back {
            if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                continue;
            }
            for (f_idx, f) in board.layers[l_idx].features.iter().enumerate().rev() {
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
            let feats = &board.layers[l_idx].features;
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

    fn fit_to(&mut self, board: &PcbBoard, rect: Rect) {
        let Some((min, max)) = board.bounds_m() else {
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

fn build_poly_cache(board: &PcbBoard) -> Vec<Vec<Option<CachedPolygon>>> {
    let polygon = |shape: &CopperShape| match shape {
        CopperShape::Polygon { outer, holes } => Some(CachedPolygon::of_polygon(outer, holes)),
        _ => None,
    };
    board.layers.iter().map(|layer| layer.features.iter().map(|feature| polygon(&feature.shape)).collect()).collect()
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
