//! The antenna from above, to scale. It shows the shapes that are simulated, so it can't differ from them.

use antenna_3d::{AntennaConfig, AntennaDesign as _, InvertedFShape, SlotConfig, SlotFeed};
use ec_fdtd_3d::{ContinuousScene, SceneId};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2};
use pcb_stackup::{LengthUnit, ui::PcbMaterialPalette};
use phased_array_3d::PhasedArrayConfig;
use visualiser_ui::ui::{self, Palette};

use crate::design::{AntennaDesign, AntennaKind};

/// Room for the sizes around the board.
const MARGIN: Vec2 = vec2(50.0, 30.0);
/// From an edge to the line that measures it.
const AWAY: f32 = 13.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Board,
    Ground,
    Copper,
}

/// From `min` to `max`, in metres on the board.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Area {
    min: [f64; 2],
    max: [f64; 2],
}

impl Area {
    fn size(&self) -> [f64; 2] {
        [self.max[0] - self.min[0], self.max[1] - self.min[1]]
    }
}

/// A size between two points of the board.
#[derive(Clone, Debug, PartialEq)]
struct Dimension {
    symbol: &'static str,
    from: [f64; 2],
    to: [f64; 2],
    /// Moves the line off the board, in points on the screen.
    shift: Vec2,
    /// It always shows, and not only while its field is in use.
    is_main: bool,
}

/// A part of the board with the sizes in it.
#[derive(Clone, Debug, PartialEq)]
struct View {
    area: Area,
    dimensions: Vec<Dimension>,
    /// How much of the height it gets.
    share: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Drawing {
    pub kind: AntennaKind,
    parts: Vec<(Part, Area)>,
    /// Where the antenna is fed.
    feeds: Vec<[f64; 2]>,
    /// Where the beam leans to, seen from above. Its length is 1 along the board.
    beam: Option<[f64; 2]>,
    views: Vec<View>,
}

impl Drawing {
    /// `None` for an antenna that can't be made.
    pub fn of(design: &AntennaDesign) -> Option<Self> {
        match design.single() {
            Some(config) => Some(Self::new(design.kind, &config.build().ok()?, single_views(&config), None)),
            None => {
                let array = &design.array;
                let (theta, phi) = (array.steer_theta_deg.to_radians(), array.steer_phi_deg.to_radians());
                let beam = [theta.sin() * phi.cos(), theta.sin() * phi.sin()];
                Some(Self::new(design.kind, &array.build().ok()?, vec![array_view(array)], Some(beam)))
            }
        }
    }

    fn new(kind: AntennaKind, scene: &ContinuousScene, views: Vec<View>, beam: Option<[f64; 2]>) -> Self {
        let area = |bounds: ec_fdtd_3d::Aabb| Area { min: [bounds.min.x, bounds.min.y], max: [bounds.max.x, bounds.max.y] };
        let parts = scene.shape_ids().filter_map(|id| {
            let label = scene.label_of(id).unwrap_or_default();
            let part = match label {
                "substrate" => Part::Board,
                // Below the board. An antenna at the end of a board has ground on top too, which hides it
                "ground" if kind != AntennaKind::InvertedF => Part::Ground,
                "ground" => return None,
                // It shows the board above it
                "slot" => Part::Board,
                _ if label.starts_with("ground_top") => Part::Ground,
                _ => Part::Copper,
            };
            Some((part, area(scene.bounds_of(id)?)))
        });
        let is_feed = |id: &SceneId| matches!(id, SceneId::Port(_) | SceneId::Source(_));
        let feeds = scene.feature_ids().filter(is_feed).filter_map(|id| {
            let center = scene.bounds_of(id)?.center();
            Some([center.x, center.y])
        });
        Self { kind, parts: parts.collect(), feeds: feeds.collect(), beam, views }
    }

    /// What it shows, for those who can't see it.
    fn describe(&self, unit: LengthUnit) -> String {
        let sizes = self.views.iter().flat_map(|view| &view.dimensions).filter(|dimension| dimension.is_main);
        let sizes = sizes.map(|dimension| format!("{} {}", dimension.symbol, unit.format(dimension.length_m())));
        format!("{} from above, to scale: {}", self.kind.name(), sizes.collect::<Vec<_>>().join(", "))
    }

    /// The drawing with its sizes, as high as `height`. `marked` is the symbol of the field in use, which stands out.
    pub fn ui(&self, ui: &mut Ui, height: f32, unit: LengthUnit, has_numbers: bool, marked: Option<&str>) {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), egui::Sense::hover());
        ui::describe_view(ui, &response, "Antenna from above", || self.describe(unit));
        let pal = Palette::of_ui(ui);
        ui.painter().rect_filled(rect, 2, pal.well);
        let mut top = rect.top();
        for view in &self.views {
            let bottom = top + view.share * rect.height();
            let part = Rect::from_x_y_ranges(rect.x_range(), top..=bottom);
            let place = Place::new(view.area, part.shrink2(MARGIN));
            self.paint(&ui.painter_at(part), PcbMaterialPalette::of_ui(ui), &place);
            for dimension in &view.dimensions {
                let is_marked = marked == Some(dimension.symbol);
                if is_marked || dimension.is_main {
                    dimension.paint(&ui.painter_at(part), pal, &place, unit, has_numbers, is_marked);
                }
            }
            top = bottom;
        }
    }

    /// Only the antenna, in `rect`.
    pub fn thumbnail(&self, ui: &Ui, rect: Rect) {
        if let Some(view) = self.views.first() {
            self.paint(&ui.painter_at(rect), PcbMaterialPalette::of_ui(ui), &Place::new(view.area, rect.shrink(12.0)));
        }
    }

    fn paint(&self, painter: &Painter, colors: &PcbMaterialPalette, place: &Place) {
        let ground = colors.copper_plane.lerp_to_gamma(colors.core, 0.55);
        let painter = painter.with_clip_rect(painter.clip_rect().intersect(place.rect));
        for (part, area) in &self.parts {
            let rect = place.rect_of(area);
            match part {
                Part::Board => painter.rect_filled(rect, 0, colors.core),
                Part::Ground => painter.rect_filled(rect, 0, ground),
                Part::Copper => painter.rect_filled(rect, 0, colors.copper_signal),
            };
        }
        for &feed in &self.feeds {
            painter.circle(place.at(feed), 3.0, Color32::WHITE, Stroke::new(1.5, Color32::BLACK));
        }
        if let Some([x, y]) = self.beam.filter(|[x, y]| x.hypot(*y) > 0.02) {
            let length = 0.45 * place.rect.size().min_elem();
            let (from, along) = (place.rect.center(), length * vec2(x as f32, -y as f32));
            for (width, color) in [(5.0, Color32::BLACK), (2.5, Color32::WHITE)] {
                painter.arrow(from, along, Stroke::new(width, color));
            }
        }
    }
}

/// Where a part of the board is on the screen.
struct Place {
    area: Area,
    rect: Rect,
    /// Points per metre.
    scale: f32,
}

impl Place {
    /// As large as fits into `room`, in its middle.
    fn new(area: Area, room: Rect) -> Self {
        let [width, height] = area.size().map(|size| size.max(1e-6) as f32);
        let scale = (room.width() / width).min(room.height() / height).max(0.0);
        Self { area, rect: Rect::from_center_size(room.center(), scale * vec2(width, height)), scale }
    }

    fn at(&self, [x, y]: [f64; 2]) -> Pos2 {
        let from_left = (x - self.area.min[0]) as f32;
        let from_top = (self.area.max[1] - y) as f32;
        pos2(self.rect.left() + self.scale * from_left, self.rect.top() + self.scale * from_top)
    }

    fn rect_of(&self, area: &Area) -> Rect {
        Rect::from_two_pos(self.at(area.min), self.at(area.max))
    }
}

impl Dimension {
    fn length_m(&self) -> f64 {
        (self.to[0] - self.from[0]).hypot(self.to[1] - self.from[1])
    }

    fn paint(&self, painter: &Painter, pal: &Palette, place: &Place, unit: LengthUnit, has_numbers: bool, is_marked: bool) {
        let (from, to) = (place.at(self.from), place.at(self.to));
        let stroke = Stroke::new(if is_marked { 2.0 } else { 1.0 }, if is_marked { pal.accent } else { pal.text_strong });
        if self.shift != Vec2::ZERO {
            for edge in [from, to] {
                painter.extend(Shape::dashed_line(&[edge, edge + self.shift], Stroke::new(1.0, pal.text_muted), 3.0, 2.0));
            }
        }
        let (from, to) = (from + self.shift, to + self.shift);
        let along = (to - from).normalized();
        let is_wide = from.distance(to) > 16.0;
        let head = |tip: Pos2, towards: Vec2| {
            let (back, side) = (tip - 5.0 * towards, 2.5 * towards.rot90());
            painter.add(Shape::convex_polygon(vec![tip, back + side, back - side], stroke.color, Stroke::NONE));
        };
        // Of something narrow, the arrows are outside
        let (start, end) = if is_wide { (from, to) } else { (from - 9.0 * along, to + 9.0 * along) };
        painter.line_segment([start, end], stroke);
        head(from, if is_wide { -along } else { along });
        head(to, if is_wide { along } else { -along });

        let text = match has_numbers || is_marked {
            true => format!("{} {}", self.symbol, unit.format(self.length_m())),
            false => self.symbol.to_owned(),
        };
        let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), stroke.color);
        let size = galley.size() + vec2(4.0, 0.0);
        let reach = if along.x.abs() > 0.5 { size.x } else { size.y };
        let middle = if from.distance(to) > reach + 14.0 { from.lerp(to, 0.5) } else { end + (0.5 * reach + 2.0) * along };
        // On the board all the way, also beside an edge
        let bounds = painter.clip_rect().shrink(2.0);
        let rect = Align2::CENTER_CENTER.anchor_size(middle, size);
        let inside = rect.translate((bounds.min - rect.min).max(Vec2::ZERO) + (bounds.max - rect.max).min(Vec2::ZERO));
        painter.rect(inside, 2, pal.well, Stroke::NONE, StrokeKind::Inside);
        painter.galley(inside.min + vec2(2.0, 0.0), galley, stroke.color);
    }
}

fn size(symbol: &'static str, from: [f64; 2], to: [f64; 2], shift: Vec2) -> Dimension {
    Dimension { symbol, from, to, shift, is_main: true }
}

/// One that only shows while its field is in use.
fn minor(symbol: &'static str, from: [f64; 2], to: [f64; 2]) -> Dimension {
    Dimension { symbol, from, to, shift: Vec2::ZERO, is_main: false }
}

const UP: Vec2 = vec2(0.0, -AWAY);
const DOWN: Vec2 = vec2(0.0, AWAY);
const RIGHT: Vec2 = vec2(AWAY, 0.0);

fn single_views(config: &AntennaConfig) -> Vec<View> {
    match config {
        AntennaConfig::Patch(c) => {
            let (width, height) = c.ground_size_m();
            let middle = 0.5 * height;
            let left = c.launch_x_m() + c.feed_length_m;
            let right = left + c.patch_length_m;
            let (top, bottom) = (middle + 0.5 * c.patch_width_m, middle - 0.5 * c.patch_width_m);
            let feed = 0.5 * c.feed_width_m;
            let (on_feed, notch) = (c.launch_x_m() + 0.35 * c.feed_length_m, left + 0.5 * c.inset_length_m);
            let dimensions = vec![
                size("L", [left, height], [right, height], UP),
                size("W", [width, bottom], [width, top], RIGHT),
                size("Li", [left, middle], [left + c.inset_length_m, middle], Vec2::ZERO),
                minor("Wf", [on_feed, middle - feed], [on_feed, middle + feed]),
                minor("G", [notch, middle + feed], [notch, middle + feed + c.inset_gap_m]),
                minor("Lf", [c.launch_x_m(), middle - 2.0 * feed], [left, middle - 2.0 * feed]),
                minor("Gs", [0.5 * (left + right), top], [0.5 * (left + right), height]),
                minor("Ga", [right, middle], [width, middle]),
                minor("Gb", [0.0, middle], [c.launch_x_m(), middle]),
            ];
            vec![View { area: Area { min: [0.0; 2], max: [width, height] }, dimensions, share: 1.0 }]
        }
        AntennaConfig::InvertedF(c) => {
            let (shape, start, edge) = (&c.shape, c.side_gap_m, c.ground_length_m);
            let (end, arm_end) = (c.board_length_m(), start + shape.length_m());
            let top = edge + shape.height_m();
            let away = |part: f64| edge + part * shape.height_m();
            let mut dimensions = vec![
                size("L", [start, end], [arm_end, end], UP),
                size("H", [arm_end, edge], [arm_end, top], RIGHT),
                minor("Gs", [0.0, away(0.5)], [start, away(0.5)]),
                minor("Ge", [start + 0.3 * shape.length_m(), top], [start + 0.3 * shape.length_m(), end]),
            ];
            let legs_and_arm = match shape {
                InvertedFShape::Straight(arm) => Some((arm.ground_leg_width_m, 0.7 * arm.arm_length_m, arm.arm_width_m)),
                InvertedFShape::Meandered(arm) => Some((arm.ground_leg_width_m, 0.5 * arm.first_run_m, arm.arm_width_m)),
                InvertedFShape::TiSwru120 => None,
            };
            if let Some((leg_width, on_arm, arm_width)) = legs_and_arm {
                let (feed, gap) = (shape.feed_m(), shape.ground_gap_m());
                let (leg, at) = (start + leg_width, start + on_arm);
                dimensions.extend([
                    size("S", [leg, away(0.35)], [start + feed.0, away(0.35)], Vec2::ZERO),
                    minor("W", [at, top - arm_width], [at, top]),
                    minor("Wg", [start, away(0.35)], [leg, away(0.35)]),
                    minor("Wf", [start + feed.0, away(0.35)], [start + feed.1, away(0.35)]),
                    minor("C", [start + feed.1, away(-0.15)], [start + gap.1, away(-0.15)]),
                ]);
            }
            if let InvertedFShape::Meandered(arm) = shape {
                let (width, underside) = (arm.arm_width_m, top - arm.arm_width_m);
                // The first fold, and the run after it
                let down = start + arm.first_run_m;
                let up = down + arm.fold_gap_m;
                let in_fold = 0.5 * (down + up);
                dimensions.extend([
                    size("D", [in_fold, underside], [in_fold, underside - arm.fold_depth_m], Vec2::ZERO),
                    minor("F", [start, top - 0.5 * width], [down, top - 0.5 * width]),
                    minor("Gf", [down, top - 0.5 * width], [up, top - 0.5 * width]),
                    minor("T", [up, top - 0.5 * width], [up + arm.top_run_m, top - 0.5 * width]),
                    minor("Lt", [arm_end - 0.5 * width, underside], [arm_end - 0.5 * width, underside - arm.tip_length_m]),
                ]);
            }
            let antenna = Area { min: [0.0, (edge - 0.8 * shape.height_m()).max(0.0)], max: [c.board_width_m, end] };
            let board = Area { min: [0.0; 2], max: [c.board_width_m, end] };
            let board_sizes = vec![
                size("Wb", [0.0; 2], [c.board_width_m, 0.0], DOWN),
                size("Lg", [c.board_width_m, 0.0], [c.board_width_m, edge], RIGHT),
            ];
            vec![
                View { area: antenna, dimensions, share: 0.55 },
                View { area: board, dimensions: board_sizes, share: 0.45 },
            ]
        }
        AntennaConfig::Slot(c) => vec![slot_view(c)],
    }
}

/// Of a slot with a trace that crosses it.
fn slot_view(c: &SlotConfig) -> View {
    let (width, height) = c.ground_size_m();
    let [x, y] = c.slot_center_m();
    let (left, right) = (x - 0.5 * c.slot_length_m, x + 0.5 * c.slot_length_m);
    let (bottom, top) = (y - 0.5 * c.slot_width_m, y + 0.5 * c.slot_width_m);
    let mut dimensions = vec![
        size("L", [left, height], [right, height], UP),
        size("W", [width, bottom], [width, top], RIGHT),
        minor("Ge", [0.0, y], [left, y]),
        minor("Gb", [x, top], [x, height]),
    ];
    if let SlotFeed::Microstrip(line) = &c.feed {
        let feed = x + line.feed_offset_m;
        let (edge, end) = (feed + 0.5 * line.feed_width_m, y + line.stub_length_m);
        let (below, beside) = (y - 0.3 * c.ground_beside_m, edge + 0.5 * line.feed_width_m);
        dimensions.extend([
            size("O", [x, below], [feed, below], Vec2::ZERO),
            size("Ls", [beside, y], [beside, end], Vec2::ZERO),
            minor("Wf", [edge - line.feed_width_m, 0.5 * y], [edge, 0.5 * y]),
        ]);
    }
    View { area: Area { min: [0.0; 2], max: [width, height] }, dimensions, share: 1.0 }
}

fn array_view(c: &PhasedArrayConfig) -> View {
    let (width, height) = c.ground_size_m();
    let (margin, spacing) = (c.gnd_margin_m, c.spacing_m());
    let (right, top) = (margin + c.patch_length_m, margin + c.patch_width_m);
    let middle = 0.5 * (margin + top);
    let mut dimensions = vec![
        size("L", [margin, 0.0], [right, 0.0], DOWN),
        size("W", [width, margin], [width, top], RIGHT),
        minor("Li", [margin, middle], [margin + c.feed_inset_m, middle]),
        minor("Gm", [0.0, middle], [margin, middle]),
    ];
    // Between the same edges of two patches beside each other
    if c.nx_elements > 1 {
        dimensions.push(size("d", [margin, height], [margin + spacing, height], UP));
    } else {
        dimensions.push(size("d", [0.0, margin], [0.0, margin + spacing], -RIGHT));
    }
    View { area: Area { min: [0.0; 2], max: [width, height] }, dimensions, share: 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::{
        ARM_SIZES, ARRAY_BOARD_SIZES, ARRAY_PATCH_SIZES, INVERTED_F_BOARD_SIZES, MEANDER_SIZES, PATCH_BOARD_SIZES, PATCH_SIZES,
        SLOT_BOARD_SIZES, SLOT_FEED_SIZES, SLOT_SIZES, Setup, Size,
    };

    fn check<C: Clone>(drawing: &Drawing, sizes: &[Size<C>], config: &C) {
        // The thickness can't be seen from above
        for size in sizes.iter().filter(|size| size.symbol != "h") {
            let found = drawing.views.iter().flat_map(|view| &view.dimensions).find(|d| d.symbol == size.symbol);
            let drawn = found.unwrap_or_else(|| panic!("{} isn't in the drawing", size.symbol)).length_m();
            let value = *(size.of)(&mut config.clone());
            assert!((drawn - value).abs() < 1e-9, "{}: {drawn} instead of {value}", size.symbol);
        }
    }

    #[test]
    fn every_size_of_the_forms_is_drawn_as_long_as_it_is() {
        for setup in Setup::all() {
            let design = &setup.design;
            let drawing = Drawing::of(design).unwrap();
            match design.kind {
                AntennaKind::Patch => {
                    check(&drawing, PATCH_SIZES, &design.patch);
                    check(&drawing, PATCH_BOARD_SIZES, &design.patch);
                }
                AntennaKind::InvertedF => {
                    check(&drawing, INVERTED_F_BOARD_SIZES, &design.inverted_f);
                    match &design.inverted_f.shape {
                        InvertedFShape::Straight(arm) => check(&drawing, ARM_SIZES, arm),
                        InvertedFShape::Meandered(arm) => check(&drawing, MEANDER_SIZES, arm),
                        InvertedFShape::TiSwru120 => {}
                    }
                }
                AntennaKind::Slot => {
                    check(&drawing, SLOT_SIZES, &design.slot);
                    check(&drawing, SLOT_BOARD_SIZES, &design.slot);
                    let SlotFeed::Microstrip(line) = &design.slot.feed else { panic!("{} has no trace", setup.name) };
                    check(&drawing, SLOT_FEED_SIZES, line);
                }
                AntennaKind::Array => {
                    check(&drawing, ARRAY_PATCH_SIZES, &design.array);
                    check(&drawing, ARRAY_BOARD_SIZES, &design.array);
                }
            }
        }
    }

    #[test]
    fn all_copper_and_every_feed_is_on_the_board() {
        for setup in Setup::all() {
            let drawing = Drawing::of(&setup.design).unwrap();
            let (_, board) = drawing.parts.iter().find(|(part, _)| *part == Part::Board).unwrap();
            let is_inside = |at: [f64; 2]| (0..2).all(|i| (board.min[i] - 1e-9..=board.max[i] + 1e-9).contains(&at[i]));
            assert!(drawing.parts.iter().all(|(_, area)| is_inside(area.min) && is_inside(area.max)), "{}", setup.name);
            let array = &setup.design.array;
            let feeds = if setup.design.kind == AntennaKind::Array { array.nx_elements * array.ny_elements } else { 1 };
            assert_eq!(drawing.feeds.len(), feeds, "{}", setup.name);
            assert!(drawing.feeds.iter().all(|&feed| is_inside(feed)));
        }
    }
}
