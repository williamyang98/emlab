//! The diagrams of the traces, the return vias and the via fence: what their symbols measure. Nothing in them
//! is to scale, and they don't change with a size: the 3D preview shows those.

use std::f32::consts::TAU;

use egui::{Align2, Rect, Shape, Stroke, Ui, Vec2, vec2};
use visualiser_ui::ui::sketch::Sketch;

use crate::{FeedEnd, ViaConfig, ViaShape};

/// Half the height of a copper layer seen from the side.
const COPPER: f32 = 3.0;

fn sketch<'a>(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&'a str>) -> Sketch<'a> {
    Sketch::new(ui, rect, &config.stackup, config.feed_idx(FeedEnd::Entry), marked)
}

/// The return vias from above, at their angles round the signal via.
pub(super) fn return_vias(ui: &Ui, rect: Rect, config: &ViaConfig, marked: Option<&str>) {
    const VIA: f32 = 5.0;
    let s = sketch(ui, rect, config, marked);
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
            s.ground_via(at(barrel, angle), VIA, config.return_vias.via.shape == ViaShape::Square);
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
    let s = sketch(ui, rect, config, marked);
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
    let s = sketch(ui, rect, config, marked);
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
            s.ground_via(s.at(k as f32 * PITCH, y), VIA, shape == ViaShape::Square);
        }
    }
    s.narrow_dimension("Df", s.at(-PITCH - VIA, rows[0]), s.at(-PITCH + VIA, rows[0]), 9.0);
    s.dimension("Pf", s.at(0.0, rows[1]), s.at(PITCH, rows[1]));
    let offset = [s.at(PITCH, rows[0] + VIA), s.at(PITCH, middle - opening)];
    s.arrows("Ef", offset[0], offset[1]);
    s.text("Ef", offset[0].lerp(offset[1], 0.5) + vec2(6.0, 0.0), Align2::LEFT_CENTER);
}
