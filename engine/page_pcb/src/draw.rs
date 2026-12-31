//! Colours and shapes of the board views.

use std::sync::Arc;

use egui::{Color32, Galley, Pos2, Rect, Stroke, Vec2};
use visualiser_ui::ui::{self, Tone};

use crate::preview3d::CachedPolygon;
use pcb_import::{
    CopperShape, FeatureRole,
    geometry::{hypot2, sample_arc_points},
};

/// The colours of the board view, from the shared palettes so that they follow the light or dark theme
/// and the chosen PCB colours.
pub(super) struct BoardColors {
    pub(super) canvas: Color32,
    /// Behind labels.
    pub(super) plate: Color32,
    /// Behind labels that have to cover what is below them.
    pub(super) label: Color32,
    pub(super) text: Color32,
    pub(super) text_muted: Color32,
    pub(super) substrate: Color32,
    /// The board's outline and its size.
    pub(super) edge: Color32,
    /// The feature under the pointer.
    pub(super) hover: Color32,
    /// The highlighted net.
    pub(super) highlight: Color32,
    pub(super) via: Color32,
    pub(super) via_highlight: Color32,
    /// The ruler, and where the selected cross-section cuts.
    pub(super) measure: Color32,
    /// Vias on the way of an analysed trace.
    pub(super) via_jump: Color32,
    /// The part of such a via that leads nowhere.
    pub(super) stub: Color32,
    /// Gaps in the planes under such a trace.
    pub(super) plane_gap: Color32,
    pub(super) crop: Color32,
    /// Impedances on, below and above the target.
    pub(super) on_target: Color32,
    pub(super) below_target: Color32,
    pub(super) above_target: Color32,
    /// For each [`Kind`](super::elements::Kind) of element, in its order.
    pub(super) elements: [Color32; 7],
    /// The traces that are a pair.
    pub(super) pair: Color32,
}

impl BoardColors {
    pub(super) fn of_ui(ui: &egui::Ui) -> Self {
        let vp = ui::ViewportPalette::of_ui(ui);
        let pcb = pcb_stackup::ui::active_pcb_theme(ui.ctx()).palette();
        let rgb = pcb_stackup::ui::rgb_to_color32;
        let canvas = vp.canvas();
        let [r, g, b, _] = pcb.dielectric_core;
        let [er, eg, eb, _] = vp.ink(pcb.via_rgba());
        Self {
            canvas,
            plate: vp.plate,
            label: vp.plate.to_opaque(),
            text: vp.text,
            text_muted: vp.text_muted,
            substrate: canvas.lerp_to_gamma(rgb([r, g, b]), 0.15),
            edge: rgb([er, eg, eb]),
            hover: vp.highlight,
            highlight: rgb(pcb.highlight),
            via: rgb(pcb.via_gold),
            via_highlight: rgb(pcb.via_highlight),
            measure: vp.probe(0),
            via_jump: vp.probe(6),
            stub: Tone::Warn.in_ui(ui),
            plane_gap: Tone::Warn.in_ui(ui),
            crop: Tone::Warn.in_ui(ui),
            on_target: Tone::Pass.in_ui(ui),
            below_target: vp.axis_z,
            above_target: Tone::Fail.in_ui(ui),
            elements: [6, 3, 7, 2, 0, 1, 4].map(|i| vp.probe(i)),
            pair: vp.probe(0),
        }
    }

    /// `tolerance` is a fraction.
    pub(super) fn impedance(&self, z: f64, target: f64, tolerance: f64) -> Color32 {
        let rel = (z - target) / target.max(1.0);
        if rel.abs() <= tolerance {
            self.on_target
        } else if rel < 0.0 {
            self.below_target
        } else {
            self.above_target
        }
    }
}

pub(super) fn layer_color(theme: pcb_stackup::PcbTheme, idx: usize) -> Color32 {
    pcb_stackup::ui::rgb_to_color32(theme.palette().copper_layer_rgb(idx))
}

/// Fills a polygon of any shape. egui's own fill is only for convex ones.
pub(super) fn fill_polygon(
    painter: &egui::Painter,
    polygon: &CachedPolygon,
    color: Color32,
    to_screen: &impl Fn([f64; 2]) -> Pos2,
) {
    if polygon.tris.is_empty() {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(polygon.verts.len());
    for &v in &polygon.verts {
        mesh.colored_vertex(to_screen(v), color);
    }
    mesh.indices.reserve(polygon.tris.len() * 3);
    for &[a, b, c] in &polygon.tris {
        mesh.add_triangle(a as u32, b as u32, c as u32);
    }
    painter.add(egui::Shape::mesh(mesh));
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_copper_shape(
    painter: &egui::Painter,
    shape: &CopperShape,
    role: FeatureRole,
    cached_poly: Option<&CachedPolygon>,
    fill_pours: bool,
    color: Color32,
    scale: f64,
    to_screen: &impl Fn([f64; 2]) -> Pos2,
) {
    match shape {
        CopperShape::Segment { a, b, width_m } => {
            let w_px = (width_m * scale).max(1.5) as f32;
            let pa = to_screen(*a);
            let pb = to_screen(*b);
            painter.line_segment([pa, pb], Stroke::new(w_px, color));
            if w_px >= 2.5 {
                painter.circle_filled(pa, 0.5 * w_px, color);
                painter.circle_filled(pb, 0.5 * w_px, color);
            }
        }
        CopperShape::Arc {
            center,
            radius_m,
            start_rad,
            sweep_rad,
            width_m,
        } => {
            let w_px = (width_m * scale).max(1.5) as f32;
            let pts: Vec<Pos2> = sample_arc_points(*center, *radius_m, *start_rad, *sweep_rad)
                .into_iter()
                .map(to_screen)
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(w_px, color)));
        }
        CopperShape::Circle { center, radius_m } => {
            let r_px = (radius_m * scale).max(1.5) as f32;
            painter.circle_filled(to_screen(*center), r_px, color);
        }
        CopperShape::RoundedRect {
            center,
            width_m,
            height_m,
            corner_radius_m,
            rotation_rad,
        } => {
            if rotation_rad.abs() <= 1e-4 {
                let min = to_screen([center[0] - 0.5 * width_m, center[1] + 0.5 * height_m]);
                let max = to_screen([center[0] + 0.5 * width_m, center[1] - 0.5 * height_m]);
                let r_px = (corner_radius_m * scale) as f32;
                painter.rect_filled(Rect::from_two_pos(min, max), r_px, color);
            } else {
                let (s, c) = rotation_rad.sin_cos();
                let hx = 0.5 * width_m;
                let hy = 0.5 * height_m;
                let corners = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]
                    .into_iter()
                    .map(|[lx, ly]| {
                        to_screen([center[0] + lx * c - ly * s, center[1] + lx * s + ly * c])
                    })
                    .collect();
                painter.add(egui::Shape::convex_polygon(corners, color, Stroke::NONE));
            }
        }
        CopperShape::Polygon { outer, holes } => {
            let should_fill = fill_pours || role != FeatureRole::Pour;
            if should_fill
                && let Some(poly) = cached_poly
            {
                fill_polygon(painter, poly, color, to_screen);
            }
            let rings = std::iter::once(outer).chain(holes).filter(|_| role == FeatureRole::Pour && !fill_pours);
            for ring in rings {
                let mut pts: Vec<Pos2> = Vec::with_capacity(ring.len());
                for &p in ring {
                    let sp = to_screen(p);
                    if pts.last().is_none_or(|last| {
                        hypot2((sp.x - last.x) as f64, (sp.y - last.y) as f64) >= 0.75
                    }) {
                        pts.push(sp);
                    }
                }
                if pts.len() >= 3 {
                    painter.add(egui::Shape::closed_line(pts, Stroke::new(1.0, color)));
                }
            }
        }
    }
}

/// The convex outline around circles of `radius` at one point, or at two.
pub(super) fn around(centers: &[[f64; 2]], radius: f64) -> Vec<[f64; 2]> {
    const STEPS: usize = 48;
    let (Some(&a), Some(&b)) = (centers.first(), centers.last()) else {
        return Vec::new();
    };
    let apart = [b[0] - a[0], b[1] - a[1]];
    (0..STEPS)
        .map(|k| {
            let (sin, cos) = (std::f64::consts::TAU * k as f64 / STEPS as f64).sin_cos();
            // The half that faces away from `a` is around `b`
            let c = if cos * apart[0] + sin * apart[1] > 0.0 { b } else { a };
            [c[0] + radius * cos, c[1] + radius * sin]
        })
        .collect()
}

pub(super) fn draw_scale_bar(painter: &egui::Painter, rect: Rect, scale_px_per_m: f64, col: Color32) {
    const STEPS_MM: [f64; 9] = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0];
    let target_px = 90.0;
    let best_mm = STEPS_MM
        .iter()
        .copied()
        .min_by(|&a, &b| {
            ((a * 1e-3 * scale_px_per_m) - target_px)
                .abs()
                .total_cmp(&((b * 1e-3 * scale_px_per_m) - target_px).abs())
        })
        .unwrap_or(1.0);
    let bar_px = (best_mm * 1e-3 * scale_px_per_m) as f32;
    if bar_px < 15.0 || bar_px > rect.width() * 0.4 {
        return;
    }
    let x0 = rect.left() + 14.0;
    let y0 = rect.bottom() - 16.0;
    painter.line_segment([Pos2::new(x0, y0), Pos2::new(x0 + bar_px, y0)], Stroke::new(2.0, col));
    painter.line_segment(
        [Pos2::new(x0, y0 - 4.0), Pos2::new(x0, y0 + 4.0)],
        Stroke::new(1.5, col),
    );
    painter.line_segment(
        [Pos2::new(x0 + bar_px, y0 - 4.0), Pos2::new(x0 + bar_px, y0 + 4.0)],
        Stroke::new(1.5, col),
    );
    let lbl = if best_mm < 1.0 {
        format!("{best_mm:.1} mm")
    } else {
        format!("{best_mm:.0} mm")
    };
    painter.text(
        Pos2::new(x0 + 0.5 * bar_px, y0 - 6.0),
        egui::Align2::CENTER_BOTTOM,
        lbl,
        egui::FontId::proportional(11.0),
        col,
    );
}

pub(super) fn draw_label_pill(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    bg: Color32,
    fg: Color32,
) {
    Pill::new(painter, pos, text, fg).draw(painter, bg);
}

/// A short text on a plate, to be drawn once it is known what else is there.
pub(super) struct Pill {
    pub(super) rect: Rect,
    text: Arc<Galley>,
}

impl Pill {
    pub(super) fn new(painter: &egui::Painter, center: Pos2, text: &str, color: Color32) -> Self {
        let text = painter.layout_no_wrap(text.to_owned(), egui::FontId::proportional(10.0), color);
        Self { rect: Rect::from_center_size(center, text.size() + Vec2::new(8.0, 3.0)), text }
    }

    pub(super) fn draw(self, painter: &egui::Painter, plate: Color32) {
        painter.rect_filled(self.rect, 3.0, plate);
        painter.galley(self.rect.center() - 0.5 * self.text.size(), self.text, Color32::PLACEHOLDER);
    }
}
