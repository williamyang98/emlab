//! Small drawings that say what the symbols of a form measure. Nothing in them is to scale, and they don't change
//! with a size.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2};
use pcb_stackup::{
    PcbStackup,
    ui::{active_pcb_theme, layer_color, rgb_to_color32},
};

use super::Palette;

/// A picture with symbols, in the colours of the board.
pub struct Sketch<'a> {
    pub painter: Painter,
    rect: Rect,
    pub pal: &'a Palette,
    /// The symbol of the field in use, which stands out.
    marked: Option<&'a str>,
    pub signal: Color32,
    pub ground: Color32,
    pub dielectric: Color32,
    pub gold: Color32,
}

impl<'a> Sketch<'a> {
    pub fn new(
        ui: &Ui,
        rect: Rect,
        stackup: &PcbStackup,
        signal_layer: Option<usize>,
        marked: Option<&'a str>,
    ) -> Self {
        let pal = Palette::of_ui(ui);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 2, pal.well);
        let layer = |is: &dyn Fn(usize) -> bool| (0..stackup.layers.len()).find(|&i| is(i));
        let color = |layer: Option<usize>| layer.map_or(pal.text_muted, |i| layer_color(ui, stackup, i));
        Self {
            painter,
            rect,
            pal,
            marked,
            signal: color(signal_layer),
            ground: color(layer(&|i| stackup.layers[i].is_ground() && Some(i) != signal_layer)),
            dielectric: color(layer(&|i| stackup.layers[i].is_dielectric())),
            gold: rgb_to_color32(active_pcb_theme(ui.ctx()).palette().via_gold),
        }
    }

    /// The point `x` right of the middle and `y` below the top.
    pub fn at(&self, x: f32, y: f32) -> Pos2 {
        pos2(self.rect.center().x + x, self.rect.top() + y)
    }

    /// Fills from `x0` to `x1` and from `y0` to `y1`, as in [`Self::at`].
    pub fn fill(&self, [x0, x1]: [f32; 2], [y0, y1]: [f32; 2], color: Color32) {
        self.painter.rect_filled(Rect::from_min_max(self.at(x0, y0), self.at(x1, y1)), 0, color);
    }

    pub fn half_width(&self) -> f32 {
        0.5 * self.rect.width()
    }

    pub fn color(&self, symbol: &str) -> Color32 {
        if self.marked == Some(symbol) { self.pal.accent } else { self.pal.text }
    }

    pub fn line(&self, symbol: &str) -> Stroke {
        Stroke::new(if self.marked == Some(symbol) { 2.0 } else { 1.0 }, self.color(symbol))
    }

    pub fn text(&self, symbol: &str, at: Pos2, align: Align2) {
        let galley = self.painter.layout_no_wrap(symbol.to_owned(), FontId::proportional(12.0), self.color(symbol));
        let rect = align.anchor_size(at, galley.size());
        self.painter.rect_filled(rect.expand2(vec2(2.0, 0.0)), 2, self.pal.well);
        self.painter.galley(rect.min, galley, self.color(symbol));
    }

    /// From an edge to the end of a dimension line.
    pub fn witness(&self, from: Pos2, to: Pos2) {
        self.painter.extend(Shape::dashed_line(&[from, to], Stroke::new(1.0, self.pal.text_muted), 3.0, 2.0));
    }

    pub fn arrow_head(&self, tip: Pos2, towards: Vec2, stroke: Stroke) {
        let back = tip - 5.0 * towards;
        let side = 2.5 * towards.rot90();
        self.painter.add(Shape::convex_polygon(vec![tip, back + side, back - side], stroke.color, Stroke::NONE));
    }

    /// A line with an arrow at both ends.
    pub fn arrows(&self, symbol: &str, from: Pos2, to: Pos2) {
        let stroke = self.line(symbol);
        let along = (to - from).normalized();
        self.painter.line_segment([from, to], stroke);
        self.arrow_head(from, -along, stroke);
        self.arrow_head(to, along, stroke);
    }

    /// [`Self::arrows`] with the symbol in the middle.
    pub fn dimension(&self, symbol: &str, from: Pos2, to: Pos2) {
        self.arrows(symbol, from, to);
        self.text(symbol, from.lerp(to, 0.5), Align2::CENTER_CENTER);
    }

    /// The width of something narrow between `from` and `to`: arrows from outside, then the symbol `away` from it.
    pub fn narrow_dimension(&self, symbol: &str, from: Pos2, to: Pos2, away: f32) {
        let stroke = self.line(symbol);
        for (tip, towards, length) in [(from, vec2(1.0, 0.0), 9.0), (to, vec2(-1.0, 0.0), away)] {
            self.painter.line_segment([tip - length * towards, tip], stroke);
            self.arrow_head(tip, towards, stroke);
        }
        self.text(symbol, to + vec2(away + 3.0, 0.0), Align2::LEFT_CENTER);
    }

    /// A plane from above, over the whole picture. Fainter than from the side, for the lines on it.
    pub fn plane(&self) {
        self.painter.rect_filled(self.rect, 2, self.ground.lerp_to_gamma(self.pal.well, 0.6));
    }

    /// A ground via from above.
    pub fn ground_via(&self, at: Pos2, radius: f32, is_square: bool) {
        let edge = Stroke::new(1.0, self.pal.well);
        if is_square {
            let rect = Rect::from_center_size(at, Vec2::splat(1.8 * radius));
            self.painter.rect(rect, 0, self.gold, edge, StrokeKind::Outside);
        } else {
            self.painter.circle(at, radius, self.gold, edge);
        }
    }
}
