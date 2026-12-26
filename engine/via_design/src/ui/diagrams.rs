//! The diagram of each panel of the via: what its symbols measure. Nothing in them is to scale, and they don't change
//! with a size: the 3D preview shows those.

use std::f32::consts::TAU;

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2};
use pcb_stackup::ui::{active_pcb_theme, layer_color, rgb_to_color32};
use visualiser_ui::ui::Palette;

use crate::{AntipadShape, FeedEnd, ViaConfig, ViaShape};

/// Half the height of a copper layer seen from the side.
const COPPER: f32 = 3.0;

struct Sketch<'a> {
    painter: Painter,
    rect: Rect,
    pal: &'a Palette,
    /// The symbol of the field in use, which stands out.
    marked: Option<&'a str>,
    signal: Color32,
    ground: Color32,
    dielectric: Color32,
    gold: Color32,
}

impl<'a> Sketch<'a> {
    fn new(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&'a str>) -> Self {
        let pal = Palette::of_ui(ui);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 2, pal.well);
        let stackup = &config.stackup;
        let layer = |is: &dyn Fn(usize) -> bool| (0..stackup.layers.len()).find(|&i| is(i));
        let color = |layer: Option<usize>| layer.map_or(pal.text_muted, |i| layer_color(ui, stackup, i));
        let feed = config.feed_idx(FeedEnd::Entry);
        Self {
            painter,
            rect,
            pal,
            marked,
            signal: color(feed),
            ground: color(layer(&|i| stackup.layers[i].is_ground() && Some(i) != feed)),
            dielectric: color(layer(&|i| stackup.layers[i].is_dielectric())),
            gold: rgb_to_color32(active_pcb_theme(ui.ctx()).palette().via_gold),
        }
    }

    /// The point `x` right of the middle and `y` below the top.
    fn at(&self, x: f32, y: f32) -> Pos2 {
        pos2(self.rect.center().x + x, self.rect.top() + y)
    }

    /// Fills from `x0` to `x1` and from `y0` to `y1`, as in [`Self::at`].
    fn fill(&self, [x0, x1]: [f32; 2], [y0, y1]: [f32; 2], color: Color32) {
        self.painter.rect_filled(Rect::from_min_max(self.at(x0, y0), self.at(x1, y1)), 0, color);
    }

    fn half_width(&self) -> f32 {
        0.5 * self.rect.width()
    }

    fn color(&self, symbol: &str) -> Color32 {
        if self.marked == Some(symbol) { self.pal.accent } else { self.pal.text }
    }

    fn line(&self, symbol: &str) -> Stroke {
        Stroke::new(if self.marked == Some(symbol) { 2.0 } else { 1.0 }, self.color(symbol))
    }

    fn text(&self, symbol: &str, at: Pos2, align: Align2) {
        let galley = self.painter.layout_no_wrap(symbol.to_owned(), FontId::proportional(12.0), self.color(symbol));
        let rect = align.anchor_size(at, galley.size());
        self.painter.rect_filled(rect.expand2(vec2(2.0, 0.0)), 2, self.pal.well);
        self.painter.galley(rect.min, galley, self.color(symbol));
    }

    /// From an edge to the end of a dimension line.
    fn witness(&self, from: Pos2, to: Pos2) {
        self.painter.extend(Shape::dashed_line(&[from, to], Stroke::new(1.0, self.pal.text_muted), 3.0, 2.0));
    }

    fn arrow_head(&self, tip: Pos2, towards: Vec2, stroke: Stroke) {
        let back = tip - 5.0 * towards;
        let side = 2.5 * towards.rot90();
        self.painter.add(Shape::convex_polygon(vec![tip, back + side, back - side], stroke.color, Stroke::NONE));
    }

    /// A line with an arrow at both ends.
    fn arrows(&self, symbol: &str, from: Pos2, to: Pos2) {
        let stroke = self.line(symbol);
        let along = (to - from).normalized();
        self.painter.line_segment([from, to], stroke);
        self.arrow_head(from, -along, stroke);
        self.arrow_head(to, along, stroke);
    }

    /// [`Self::arrows`] with the symbol in the middle.
    fn dimension(&self, symbol: &str, from: Pos2, to: Pos2) {
        self.arrows(symbol, from, to);
        self.text(symbol, from.lerp(to, 0.5), Align2::CENTER_CENTER);
    }

    /// The width of something narrow between `from` and `to`: arrows from outside, then the symbol `away` from it.
    fn narrow_dimension(&self, symbol: &str, from: Pos2, to: Pos2, away: f32) {
        let stroke = self.line(symbol);
        for (tip, towards, length) in [(from, vec2(1.0, 0.0), 9.0), (to, vec2(-1.0, 0.0), away)] {
            self.painter.line_segment([tip - length * towards, tip], stroke);
            self.arrow_head(tip, towards, stroke);
        }
        self.text(symbol, to + vec2(away + 3.0, 0.0), Align2::LEFT_CENTER);
    }

    /// A plane from above, over the whole picture. Fainter than from the side, for the lines on it.
    fn plane(&self) {
        self.painter.rect_filled(self.rect, 2, self.ground.lerp_to_gamma(self.pal.well, 0.6));
    }

    /// A ground via from above.
    fn ground_via(&self, at: Pos2, radius: f32, shape: ViaShape) {
        let edge = Stroke::new(1.0, self.pal.well);
        match shape {
            ViaShape::Round => {
                self.painter.circle(at, radius, self.gold, edge);
            }
            ViaShape::Square => {
                let rect = Rect::from_center_size(at, Vec2::splat(1.8 * radius));
                self.painter.rect(rect, 0, self.gold, edge, StrokeKind::Outside);
            }
        }
    }
}

/// The via from the side, with a pad on the outer layers and an antipad in a plane between them.
pub(super) fn signal_via(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&str>) {
    /// Half the widths of the drill, the pad and the antipad.
    const HALVES: [f32; 3] = [8.0, 20.0, 32.0];
    /// From the middle to each via of a pair.
    const PAIR: f32 = 47.0;
    let s = Sketch::new(ui, rect, config, marked);
    let [drill, pad, antipad] = HALVES;
    let is_pair = config.is_differential();
    let vias = if is_pair { vec![-PAIR, PAIR] } else { vec![0.0] };
    let (top, bottom) = (39.0, rect.height() - if is_pair { 24.0 } else { 10.0 });
    let plane = 0.5 * (top + bottom) + 6.0;
    let edge = s.half_width();
    s.fill([-edge, edge], [top, bottom], s.dielectric);
    s.fill([-edge, edge], [plane - COPPER, plane + COPPER], s.ground);
    // The shape that this panel sets, not that of single layers
    if is_pair && config.antipad_shape == AntipadShape::Slot {
        s.fill([-PAIR, PAIR], [plane - COPPER, plane + COPPER], s.dielectric);
    }
    for &x in &vias {
        s.fill([x - antipad, x + antipad], [plane - COPPER, plane + COPPER], s.dielectric);
        s.fill([x - pad, x + pad], [top - 2.0 * COPPER, top], s.signal);
        s.fill([x - pad, x + pad], [bottom, bottom + 2.0 * COPPER], s.signal);
        s.fill([x - drill, x + drill], [top - 2.0 * COPPER, bottom + 2.0 * COPPER], s.gold);
    }

    let x = vias[0];
    for (symbol, half, y, from) in [("Da", antipad, 9.0, plane - COPPER), ("Dp", pad, 24.0, top - 2.0 * COPPER)] {
        for x in [x - half, x + half] {
            s.witness(s.at(x, from), s.at(x, y));
        }
        s.dimension(symbol, s.at(x - half, y), s.at(x + half, y));
    }
    let y = 0.5 * (top + plane - COPPER);
    s.narrow_dimension("Dd", s.at(x - drill, y), s.at(x + drill, y), 9.0);
    if is_pair {
        let y = rect.height() - 9.0;
        for x in [-PAIR, PAIR] {
            s.witness(s.at(x, bottom), s.at(x, y));
        }
        s.dimension("P", s.at(-PAIR, y), s.at(PAIR, y));
    }
}

/// The return vias from above, at their angles round the signal via.
pub(super) fn return_vias(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&str>) {
    const VIA: f32 = 5.0;
    let s = Sketch::new(ui, rect, config, marked);
    let is_pair = config.is_differential();
    let (ring, apart, antipad) = if is_pair { (28.0, 20.0, 17.0) } else { (42.0, 0.0, 24.0) };
    let (middle, edge) = (0.5 * rect.height(), s.half_width());
    s.plane();
    let barrels = if is_pair { vec![(-apart, 1.0), (apart, -1.0)] } else { vec![(0.0, 1.0)] };
    for &(y, _) in &barrels {
        s.painter.circle_filled(s.at(0.0, middle + y), antipad, s.dielectric);
    }
    if config.has_slots() {
        s.fill([-antipad, antipad], [middle - apart, middle + apart], s.dielectric);
    }
    for &(y, _) in &barrels {
        let y = middle + y;
        s.fill([-edge, edge], [y - 3.0, y + 3.0], s.signal);
        s.painter.circle_filled(s.at(0.0, y), 9.0, s.signal);
        s.painter.circle_filled(s.at(0.0, y), 5.0, s.gold);
    }
    let angles = config.return_via_angles_deg().unwrap_or_default();
    let at = |(y, up): (f32, f32), degrees: f64| {
        let (sin, cos) = (degrees as f32).to_radians().sin_cos();
        s.at(ring * cos, middle + y - up * ring * sin)
    };
    for &barrel in &barrels {
        let centre = s.at(0.0, middle + barrel.0);
        let points: Vec<_> = (0..=48).map(|k| centre + ring * Vec2::angled(TAU * k as f32 / 48.0)).collect();
        s.painter.extend(Shape::dashed_line(&points, Stroke::new(1.0, s.pal.text_muted), 3.0, 3.0));
        for &angle in &angles {
            s.ground_via(at(barrel, angle), VIA, config.return_vias.via.shape);
        }
    }

    // At the topmost, where there are no traces
    let height = |angle: &f64| angle.to_radians().sin();
    if let Some(&angle) = angles.iter().max_by(|a, b| height(a).total_cmp(&height(b))) {
        let (centre, via) = (s.at(0.0, middle + barrels[0].0), at(barrels[0], angle));
        s.arrows("Rc", centre, via);
        s.text("Rc", centre.lerp(via, 0.5) + vec2(6.0, 0.0), Align2::LEFT_CENTER);
        s.narrow_dimension("Dr", via - vec2(VIA, 0.0), via + vec2(VIA, 0.0), ring);
    }
}

/// The traces from the side, over a plane, and the pour beside them. The symbols are those in the titles of the table.
pub(super) fn traces(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&str>) {
    /// Of a trace, the gap of a pair and that to the pour, in a picture that is `FULL` wide.
    const WIDTHS: [f32; 3] = [30.0, 34.0, 28.0];
    const FULL: f32 = 190.0;
    let s = Sketch::new(ui, rect, config, marked);
    let edge = s.half_width();
    let [width, pair_gap, pour_gap] = WIDTHS.map(|x| x * (2.0 * edge / FULL).min(1.0));
    let bottom = 0.5 * rect.height() + 30.0;
    let surface = bottom - 24.0;
    let copper = [surface - 2.0 * COPPER, surface];
    s.fill([-edge, edge], [surface, bottom], s.dielectric);
    s.fill([-edge, edge], [bottom, bottom + 2.0 * COPPER], s.ground);

    let size = |symbol: &str, from: f32, to: f32| {
        let y = copper[0] - 9.0;
        for x in [from, to] {
            s.witness(s.at(x, copper[0]), s.at(x, y));
        }
        s.arrows(symbol, s.at(from, y), s.at(to, y));
        s.text(symbol, s.at(0.5 * (from + to), y - 4.0), Align2::CENTER_BOTTOM);
    };
    // The left edges of the traces
    let traces = if config.is_differential() {
        size("S", -0.5 * pair_gap, 0.5 * pair_gap);
        vec![-0.5 * pair_gap - width, 0.5 * pair_gap]
    } else {
        vec![-0.5 * width]
    };
    for &x in &traces {
        s.fill([x, x + width], copper, s.signal);
    }
    let last = traces[traces.len() - 1];
    size("W", last, last + width);
    if FeedEnd::ALL.into_iter().any(|end| config.coplanar_gap_at(end).is_some()) {
        let outer = last + width;
        s.fill([-edge, -outer - pour_gap], copper, s.ground);
        s.fill([outer + pour_gap, edge], copper, s.ground);
        size("G", outer, outer + pour_gap);
    }
}

/// The fence from above, beside the traces.
pub(super) fn via_fence(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&str>) {
    const VIA: f32 = 5.0;
    const PITCH: f32 = 40.0;
    let s = Sketch::new(ui, rect, config, marked);
    let shape = config.pour.fence.map_or(ViaShape::Round, |fence| fence.via.shape);
    let (middle, edge) = (0.5 * rect.height(), s.half_width());
    s.plane();
    let traces: &[f32] = if config.is_differential() { &[-5.0, 5.0] } else { &[0.0] };
    let opening = traces[traces.len() - 1] + 9.0;
    s.fill([-edge, edge], [middle - opening, middle + opening], s.dielectric);
    for y in traces {
        s.fill([-edge, edge], [middle + y - 2.5, middle + y + 2.5], s.signal);
    }
    let rows = [middle - opening - 9.0 - VIA, middle + opening + 9.0 + VIA];
    let count = (edge / PITCH) as i32;
    for y in rows {
        for k in -count..=count {
            s.ground_via(s.at(k as f32 * PITCH, y), VIA, shape);
        }
    }
    s.narrow_dimension("Df", s.at(-PITCH - VIA, rows[0]), s.at(-PITCH + VIA, rows[0]), 9.0);
    s.dimension("Pf", s.at(0.0, rows[1]), s.at(PITCH, rows[1]));
    let offset = [s.at(PITCH, rows[0] + VIA), s.at(PITCH, middle - opening)];
    s.arrows("Ef", offset[0], offset[1]);
    s.text("Ef", offset[0].lerp(offset[1], 0.5) + vec2(6.0, 0.0), Align2::LEFT_CENTER);
}
