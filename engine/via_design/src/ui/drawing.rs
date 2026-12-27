//! The via in its stackup, seen from the side, beside the rows of the copper layers. A pair is cut through both vias.
//!
//! It shows what is on each layer and what the symbols of the via measure, not how large anything is: that is for the
//! 3D preview. The ends of the drill can be dragged.

use egui::{Color32, CursorIcon, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, UiBuilder, pos2, vec2};
use pcb_stackup::ui::layer_color;
use visualiser_ui::ui::{Palette, cells::name, sketch::Sketch};

use crate::{BoardSide, FeedEnd, ViaConfig, preview3d::Editing};

/// Half the height of a copper layer.
const COPPER: f32 = 4.0;
/// How far the drill reaches past the copper layer it ends on, and a backdrilled barrel past its trace.
const PAST: f32 = 7.0;
// Half their widths, as a share of the room of one via
const DRILL: f32 = 0.1;
const BACKDRILL: f32 = 0.16;
const PAD: f32 = 0.22;
const ANTIPAD: f32 = 0.34;
/// Between the vias of a pair, as a share of the same.
const PITCH: f32 = 0.8;
/// The least room of one via that has some for the symbols.
const LABELLED_WIDTH: f32 = 72.0;
/// Between two dimension lines above the board.
const LINE: f32 = 18.0;

/// Where the drawing goes, once the cells that it follows are there.
pub(super) struct Place {
    pub rect: Rect,
    /// What shows of the table.
    pub clip: Rect,
    /// The copper layers and the middle of their rows.
    pub rows: Vec<(usize, f32)>,
    pub row_height: f32,
}

impl Place {
    /// The top of the first row: what is above the board is over it.
    fn board_top(&self) -> f32 {
        self.rows.first().map_or(self.rect.top(), |&(_, y)| y - 0.5 * self.row_height)
    }

    fn y_of(&self, layer: usize) -> f32 {
        self.rows.iter().find(|&&(i, _)| i == layer).map_or(self.board_top(), |&(_, y)| y)
    }
}

/// The least and most width of the drawing beside a table with `available` for both. It has room for the symbols unless
/// the columns would then be too narrow.
pub(super) fn width(config: &ViaConfig, available: f32) -> [f32; 2] {
    let (rooms, narrow, most, columns) =
        if config.is_differential() { (1.0 + PITCH, 40.0, 200.0, 470.0) } else { (1.0, 26.0, 108.0, 400.0) };
    let labelled = (rooms * LABELLED_WIDTH).ceil();
    [if available >= labelled + columns { labelled } else { narrow }, most]
}

/// Where the vias are, and the room that each has.
struct Vias {
    x: Vec<f32>,
    room: f32,
}

impl Vias {
    fn new(rect: Rect, config: &ViaConfig) -> Self {
        let middle = rect.center().x;
        if config.is_differential() {
            let room = rect.width() / (1.0 + PITCH);
            Self { x: [-0.5, 0.5].map(|side| middle + side * PITCH * room).to_vec(), room }
        } else {
            Self { x: vec![middle], room: rect.width() }
        }
    }
}

/// Draws the via in `place`. `marked` is the symbol that stands out, and `used` what is edited or pointed at.
pub(super) fn drawing_ui(
    ui: &mut Ui,
    place: &Place,
    config: &mut ViaConfig,
    selected: &mut Option<usize>,
    marked: Option<&str>,
    used: Option<Editing>,
) {
    let ui = &mut ui.new_child(UiBuilder::new().max_rect(place.rect));
    ui.set_clip_rect(place.clip.intersect(ui.clip_rect()));
    let sketch = Sketch::new(ui, place.rect, &config.stackup, config.feed_idx(FeedEnd::Entry), marked);
    if place.rows.is_empty() {
        return;
    }
    let vias = Vias::new(place.rect, config);
    board_ui(ui, &sketch, place, config, selected);
    copper(ui, &sketch, place, &vias, config, *selected);
    let Some((top, bottom)) = config.drill_indices() else {
        return;
    };
    let drill = [place.y_of(top) - PAST, place.y_of(bottom) + PAST];
    let barrel = barrels(&sketch, place, &vias, config, drill);
    if vias.room >= LABELLED_WIDTH {
        symbols(&sketch, place, &vias, config, barrel, *selected, used);
    }
    for (side, y) in [(BoardSide::Top, drill[0]), (BoardSide::Bottom, drill[1])] {
        for (nth, &x) in vias.x.iter().enumerate() {
            drill_grip_ui(ui, pos2(x, y), nth, side, &place.rows, config, sketch.pal);
        }
    }
}

/// The dielectrics, and what a click on each layer selects.
fn board_ui(ui: &mut Ui, s: &Sketch, place: &Place, config: &ViaConfig, selected: &mut Option<usize>) {
    let Place { rect, rows, .. } = place;
    let mut area = |ui: &mut Ui, layer: usize, y: egui::Rangef| {
        let band = Rect::from_x_y_ranges(rect.x_range(), y);
        if config.stackup.layers[layer].is_dielectric() {
            s.painter.rect_filled(band, 0, layer_color(ui, &config.stackup, layer));
        }
        let hit = ui.interact(band, ui.scope_id().with(("drawing", layer)), Sense::click());
        name(&hit, format!("L{layer} in the drawing"));
        if hit.clicked() {
            *selected = Some(layer);
        }
        if *selected == Some(layer) && config.stackup.layers[layer].is_dielectric() {
            s.painter.rect_stroke(band, 0, Stroke::new(2.0, s.pal.accent), StrokeKind::Inside);
        }
    };
    // The dielectrics between two copper layers share the height between their rows
    let layer_count = config.stackup.layers.len();
    let ends = |k: usize| rows.get(k).map_or((layer_count, rect.bottom()), |&(layer, y)| (layer, y));
    for k in 0..=rows.len() {
        let (from, y0) = if k == 0 { (0, place.board_top()) } else { (rows[k - 1].0 + 1, rows[k - 1].1) };
        let (to, y1) = ends(k);
        let height = (y1 - y0) / (to - from).max(1) as f32;
        for (nth, layer) in (from..to).enumerate() {
            let y = y0 + nth as f32 * height;
            area(ui, layer, egui::Rangef::new(y, y + height));
        }
    }
    for &(layer, y) in rows {
        area(ui, layer, egui::Rangef::new(y - COPPER, y + COPPER));
    }
}

/// The planes with their antipads, the traces and the pads.
///
/// The trace of a single via comes from the left and goes on to the right. Those of a pair join their vias from
/// outside, on both layers, so that nothing seems to join the two vias.
fn copper(ui: &Ui, s: &Sketch, place: &Place, vias: &Vias, config: &ViaConfig, selected: Option<usize>) {
    let rect = place.rect;
    let antipads = config.antipad_layers();
    let [first, last] = [vias.x[0], vias.x[vias.x.len() - 1]];
    for &(layer, y) in &place.rows {
        let color = layer_color(ui, &config.stackup, layer);
        let across = |from: f32, to: f32| Rect::from_x_y_ranges(from..=to, y - COPPER..=y + COPPER);
        let fill = |from: f32, to: f32| s.painter.rect_filled(across(from, to), 0, color);
        let feed = FeedEnd::ALL.into_iter().find(|&end| config.feed_idx(end) == Some(layer));
        let is_pair = config.is_differential();
        // Whether a trace is left and right of the via or vias
        let has_trace = [FeedEnd::Entry, FeedEnd::Exit].map(|end| feed.is_some_and(|feed| is_pair || feed == end));
        if config.stackup.layers[layer].is_ground() {
            let opening = if antipads.contains(&layer) { ANTIPAD * vias.room } else { 0.0 };
            if !has_trace[0] {
                fill(rect.left(), first - opening);
            }
            if !has_trace[1] {
                fill(last + opening, rect.right());
            }
            if is_pair && !(opening > 0.0 && config.has_slot_at(layer)) {
                fill(first + opening, last - opening);
            }
        }
        if has_trace[0] {
            fill(rect.left(), first);
        }
        if has_trace[1] {
            fill(last, rect.right());
        }
        if config.has_pad(layer) {
            for x in &vias.x {
                fill(x - PAD * vias.room, x + PAD * vias.room);
            }
        }
        if selected == Some(layer) {
            let bar = across(rect.left(), rect.right());
            s.painter.rect_stroke(bar, 0, Stroke::new(1.5, s.pal.accent), StrokeKind::Inside);
        }
    }
}

/// The barrels, and what the backdrills took of them. Returns where they start and end.
fn barrels(s: &Sketch, place: &Place, vias: &Vias, config: &ViaConfig, drill: [f32; 2]) -> [f32; 2] {
    let mut barrel = drill;
    let mut holes = Vec::new();
    if config.backdrill_top.is_some() {
        barrel[0] = place.y_of(config.entry_layer) - PAST;
        holes.push(egui::Rangef::new(place.rows[0].1 - COPPER, barrel[0]));
    }
    if config.backdrill_bottom.is_some() {
        barrel[1] = place.y_of(config.exit_layer) + PAST;
        holes.push(egui::Rangef::new(barrel[1], place.rows[place.rows.len() - 1].1 + COPPER));
    }
    let across = |x: f32, half: f32| x - half * vias.room..=x + half * vias.room;
    for &x in &vias.x {
        for &hole in &holes {
            let hole = Rect::from_x_y_ranges(across(x, BACKDRILL), hole);
            s.painter.rect_filled(hole, 0, s.pal.well);
            let outline = [hole.left_top(), hole.right_top(), hole.right_bottom(), hole.left_bottom(), hole.left_top()];
            s.painter.extend(egui::Shape::dashed_line(&outline, Stroke::new(1.0, s.pal.text_muted), 4.0, 3.0));
        }
        s.painter.rect_filled(Rect::from_x_y_ranges(across(x, DRILL), barrel[0]..=barrel[1]), 1, s.gold);
    }
    barrel
}

/// What Da, Dp, Dd and the pitch P measure. Da and Dp are of the layer in use, or else of the first that has one.
fn symbols(
    s: &Sketch,
    place: &Place,
    vias: &Vias,
    config: &ViaConfig,
    barrel: [f32; 2],
    selected: Option<usize>,
    used: Option<Editing>,
) {
    let (x, room) = (vias.x[0], vias.room);
    let line = |nth: f32| place.board_top() - nth * LINE;
    if let [first, second] = vias.x[..] {
        for x in [first, second] {
            s.witness(pos2(x, barrel[0]), pos2(x, line(3.0)));
        }
        s.dimension("P", pos2(first, line(3.0)), pos2(second, line(3.0)));
    }

    let of_layer = match used {
        Some(Editing::LayerAntipad { layer } | Editing::PadGap { layer } | Editing::LayerPad { layer }) => Some(layer),
        _ => None,
    };
    let antipad = {
        let is_default = used == Some(Editing::AntipadDiameter);
        let in_use = [of_layer, selected].into_iter().flatten().filter(|_| !is_default);
        layer_shown(&config.antipad_layers(), in_use, |layer| config.has_own_antipad(layer))
    };
    let pad = {
        let is_default = used == Some(Editing::PadDiameter);
        let in_use = [of_layer, selected].into_iter().flatten().filter(|_| !is_default);
        let layers: Vec<_> = place.rows.iter().map(|&(layer, _)| layer).filter(|&i| config.has_pad(i)).collect();
        layer_shown(&layers, in_use, |layer| config.has_own_pad_size(layer))
    };
    for (symbol, layer, half, y) in [("Da", antipad, ANTIPAD, line(2.0)), ("Dp", pad, PAD, line(1.0))] {
        let Some(layer) = layer else { continue };
        let [left, right] = [x - half * room, x + half * room];
        for x in [left, right] {
            s.witness(pos2(x, place.y_of(layer) - COPPER), pos2(x, y));
        }
        s.dimension(symbol, pos2(left, y), pos2(right, y));
    }

    // In the first dielectric that the barrel is drilled through
    let is_passed = |ys: &&[(usize, f32)]| barrel[0] <= ys[0].1 && ys[1].1 <= barrel[1];
    if let Some(ys) = place.rows.windows(2).find(is_passed) {
        let y = 0.5 * (ys[0].1 + ys[1].1);
        s.narrow_dimension("Dd", pos2(x - DRILL * room, y), pos2(x + DRILL * room, y), 9.0);
    }
}

/// The one of `layers` whose size the drawing points at: that `in_use`, or else the first that follows the Default row.
fn layer_shown(
    layers: &[usize],
    mut in_use: impl Iterator<Item = usize>,
    has_own: impl Fn(usize) -> bool,
) -> Option<usize> {
    let used = in_use.find(|layer| layers.contains(layer));
    let follows = || layers.iter().copied().find(|&layer| !has_own(layer));
    used.or_else(follows).or(layers.first().copied())
}

/// The handle at one end of the drill of the `nth` via, where there is more than one layer that it can end on.
fn drill_grip_ui(
    ui: &Ui,
    at: Pos2,
    nth: usize,
    side: BoardSide,
    rows: &[(usize, f32)],
    config: &mut ViaConfig,
    pal: &Palette,
) {
    let options = config.drill_end_layers(side);
    if options.len() < 2 {
        return;
    }
    let (what, end) = match side {
        BoardSide::Top => ("Drag to choose the layer that the drill starts on", "Start of the drill"),
        BoardSide::Bottom => ("Drag to choose the layer that the drill stops on", "End of the drill"),
    };
    let grip = Rect::from_center_size(at, vec2(20.0, 14.0));
    let response = ui.interact(grip, ui.scope_id().with(("grip", end, nth)), Sense::drag());
    name(&response, if nth == 0 { end.to_owned() } else { format!("{end}, second via") });
    let is_held = response.hovered() || response.dragged();
    let fill: Color32 = if is_held { pal.accent } else { pal.panel };
    ui.painter().circle(at, 4.0, fill, Stroke::new(1.5, pal.accent));
    let response = response.on_hover_cursor(CursorIcon::ResizeVertical).on_hover_text(what);
    if response.dragged()
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let distance = |y: f32| (y - pointer.y).abs();
        let allowed = rows.iter().filter(|(layer, _)| options.contains(layer));
        if let Some(&(layer, _)) = allowed.min_by(|a, b| distance(a.1).total_cmp(&distance(b.1))) {
            config.set_drill_end(side, layer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_symbols_are_of_the_layer_in_use_or_of_one_that_follows_the_default() {
        let own = |layer| layer == 2;
        let shown = |in_use: &[usize]| layer_shown(&[2, 4, 6], in_use.iter().copied(), own);
        assert_eq!(shown(&[]), Some(4));
        assert_eq!(shown(&[2]), Some(2));
        assert_eq!(shown(&[3, 6]), Some(6), "L3 has no such size");
        assert_eq!(layer_shown(&[2], std::iter::empty(), own), Some(2));
        assert_eq!(layer_shown(&[], [2].into_iter(), own), None);
    }
}
