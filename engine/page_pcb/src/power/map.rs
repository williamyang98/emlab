//! What the Power tab adds to the board: a map of the voltage, the current or the temperature on each layer, how much
//! the vias carry, and where the current goes in and out.
//!
//! @design(board_power)

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2, pos2, vec2};
use visualiser_ui::ui::{self, ViewportPalette};

use super::{SolvedPower, load_tone};
use crate::{
    PcbImportPage,
    board_canvas::{BoardView, CanvasFrame, HoveredItem, ViaPaint},
    draw::{BoardColors, draw_label_pill},
    layer_maps::{CellMap, LayerMaps},
    preview3d::BarrelPart,
};
use board_power::{LayerMap, PowerResults, TemperatureMap, ViaResult, ViaStretch};

/// The current density goes from its peak down to this part of it.
const LOWEST_SHARE: f32 = 0.01;

/// The part of the copper with more current than the end of its scale: it has no limit at sharp corners.
const ABOVE_SCALE: f64 = 0.002;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PowerMap {
    /// Only the board.
    Copper,
    Voltage,
    Current,
    Temperature,
    /// The resistors that it was solved as.
    Mesh,
}

impl PowerMap {
    pub(super) const ALL: [Self; 5] = [Self::Copper, Self::Voltage, Self::Current, Self::Temperature, Self::Mesh];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Copper => "Copper",
            Self::Voltage => "Voltage",
            Self::Current => "Current",
            Self::Temperature => "Temperature",
            Self::Mesh => "Mesh",
        }
    }

    /// Of what its colours stand for.
    fn title(self) -> &'static str {
        if self == Self::Mesh { "Copper" } else { self.label() }
    }

    fn help(self) -> &'static str {
        match self {
            Self::Copper => "The board without a map",
            Self::Voltage => "The voltage of the copper, from where the current goes in to where it comes out",
            Self::Current => "How much current flows through each square millimetre of copper, on a logarithmic scale. Grey: not known",
            Self::Temperature => "The temperature of the upper layer that is shown, or in 3D of all copper",
            Self::Mesh => "The cells that the copper was split into. Zoom in to see and click the resistors between them",
        }
    }
}

/// How much the axes in the corner of the 3D view take up, from the top and from the right.
pub(super) const AXES_PX: f32 = 96.0;

/// What the colours stand for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Scale {
    /// In the unit that is shown.
    range: [f32; 2],
    is_log: bool,
    factor: f32,
    unit: &'static str,
}

impl Scale {
    /// Of a map in SI units. From 0 to 1, or a little beyond.
    pub(super) fn position(&self, value: f32) -> f32 {
        let [low, high] = self.range;
        let value = value * self.factor;
        if self.is_log { (value / low).ln() / (high / low).ln() } else { (value - low) / (high - low) }
    }

    /// In the unit that is shown.
    fn value_at(&self, position: f32) -> f32 {
        let [low, high] = self.range;
        if self.is_log { low * (high / low).powf(position) } else { low + position * (high - low) }
    }

    fn text(&self, value: f32) -> String {
        // Enough digits to tell the ends apart
        let step = if self.is_log { value } else { self.range[1] - self.range[0] };
        let decimals = (1.0 - step.abs().max(1e-6).log10().floor()).clamp(0.0, 4.0) as usize;
        format!("{value:.decimals$}")
    }
}

fn layers_of<'a>(solved: &'a SolvedPower, map: PowerMap) -> Vec<CellMap<'a>> {
    let results = &solved.results;
    if map == PowerMap::Temperature {
        return results.heat.iter().flat_map(|heat| &heat.layers).map(of_temperature).collect();
    }
    let layer = |(m, share): (&'a LayerMap, &'a Vec<f32>)| {
        let values = match map {
            PowerMap::Voltage => &m.sheet.voltage_v,
            PowerMap::Current => &m.sheet.current_density_a_m2,
            PowerMap::Mesh => share,
            PowerMap::Copper | PowerMap::Temperature => return None,
        };
        // All of a pad or a hole is one node, so nobody knows how the current flows in it
        let joined = m.sheet.joined.iter().filter(|_| map == PowerMap::Current);
        let unknown = joined.map(|&(node, _)| node).collect();
        Some(CellMap { row: m.row, net: Some(&m.net), origin_m: m.sheet.grid.origin, cell_m: m.sheet.grid.cell_m, nx: m.sheet.grid.nx, values, unknown })
    };
    results.layers.iter().zip(&solved.copper_shares).filter_map(layer).collect()
}

fn of_temperature(m: &TemperatureMap) -> CellMap<'_> {
    CellMap { row: m.row, net: None, origin_m: m.origin_m, cell_m: m.cell_m, nx: m.nx, values: &m.celsius, unknown: Vec::new() }
}

/// Of the board at a place on one of its copper layers (°C).
pub(super) fn temperature_at(results: &PowerResults, row: usize, at: [f64; 2]) -> Option<f32> {
    let heat = results.heat.as_ref()?;
    heat.layers.iter().find(|map| map.row == row).and_then(|map| of_temperature(map).at(at))
}

fn scale_of(layers: &[CellMap<'_>], map: PowerMap) -> Scale {
    let values: Vec<f32> = layers.iter().flat_map(|layer| layer.values).copied().filter(|v| v.is_finite()).collect();
    let (is_log, factor, unit) = match map {
        PowerMap::Current => (true, 1e-6, "A/mm²"),
        PowerMap::Temperature | PowerMap::Copper => (false, 1.0, "°C"),
        PowerMap::Mesh => return Scale { range: [0.0, 100.0], is_log: false, factor: 100.0, unit: "%" },
        PowerMap::Voltage => {
            let largest = values.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            if largest < 1.0 { (false, 1e3, "mV") } else { (false, 1.0, "V") }
        }
    };
    scale_of_values(values, is_log, factor, unit)
}

fn scale_of_values(mut values: Vec<f32>, is_log: bool, factor: f32, unit: &'static str) -> Scale {
    let [low, high] = if is_log {
        values.retain(|&v| v > 0.0);
        let rank = ((1.0 - ABOVE_SCALE) * values.len() as f64) as usize;
        let peak = match values.len() {
            0 => 1.0,
            n => *values.select_nth_unstable_by(rank.min(n - 1), f32::total_cmp).1,
        };
        [LOWEST_SHARE * peak, peak]
    } else {
        values.iter().fold([f32::INFINITY, f32::NEG_INFINITY], |[low, high], &v| [low.min(v), high.max(v)])
    };
    let range = if low < high { [low * factor, high * factor] } else { [0.0, 1.0] };
    Scale { range, is_log, factor, unit }
}

pub(super) fn scale_color(position: f32) -> Color32 {
    let [r, g, b, _] = ui::viridis(position).map(|c| (255.0 * c).round() as u8);
    Color32::from_rgb(r, g, b)
}

/// A map as it is on the board.
pub(crate) struct Pictured {
    pub(crate) maps: LayerMaps,
    scale: Scale,
    /// What the map is coloured with, from 0 to 1.
    color: Box<dyn Fn(f32) -> Color32>,
    /// Of the current in the resistors of the mesh.
    resistor_scale: Option<Scale>,
}

/// The maps that were looked at so far, in the light and the dark theme.
#[derive(Default)]
pub(crate) struct Pictures(RefCell<HashMap<(PowerMap, bool), Rc<Pictured>>>);

/// Of the current in each resistor.
fn resistor_scale(results: &PowerResults) -> Scale {
    let of_all = results.layers.iter().flat_map(|layer| &layer.sheet.resistors);
    scale_of_values(of_all.flat_map(|of| &of.current_a).map(|current| current.abs()).collect(), true, 1e3, "mA")
}

impl PcbImportPage {
    /// The result, if a map of it is chosen.
    fn mapped_power(&self) -> Option<&SolvedPower> {
        self.power.solved.as_ref().filter(|_| self.power.map != PowerMap::Copper)
    }

    /// The map that is chosen, if there is a result.
    pub(crate) fn pictured_power(&self, ui: &egui::Ui) -> Option<Rc<Pictured>> {
        let (solved, map) = (self.mapped_power()?, self.power.map);
        let make = || {
            let layers = layers_of(solved, map);
            let scale = scale_of(&layers, map);
            let vp = ViewportPalette::of_ui(ui);
            let [none, all] = [0.12, 0.5].map(|share| vp.canvas().lerp_to_gamma(vp.text_muted, share));
            let color: Box<dyn Fn(f32) -> Color32> = match map {
                // The resistors stand out on it
                PowerMap::Mesh => Box::new(move |position| none.lerp_to_gamma(all, position.clamp(0.0, 1.0))),
                _ => Box::new(scale_color),
            };
            let maps = LayerMaps::new(ui.ctx(), &layers, |value| color(scale.position(value)));
            let resistor_scale = (map == PowerMap::Mesh).then(|| resistor_scale(&solved.results));
            Rc::new(Pictured { maps, scale, color, resistor_scale })
        };
        let mut made = solved.pictures.0.borrow_mut();
        Some(made.entry((map, ui.visuals().dark_mode)).or_insert_with(make).clone())
    }

    /// Which map is on the board, from the right: beside each other, or in a list.
    pub(crate) fn map_picker_ui(&mut self, ui: &mut egui::Ui, has_room: bool) {
        ui.add_enabled_ui(self.power.solved.is_some(), |ui| {
            if !has_room {
                let picker = egui::ComboBox::from_id_salt("pcb_power:map").selected_text(self.power.map.label());
                let picker = picker.show_ui(ui, |ui| {
                    for map in PowerMap::ALL {
                        ui.selectable_value(&mut self.power.map, map, map.label()).on_hover_text(map.help());
                    }
                });
                picker.response.on_hover_text("What the colours on the copper show");
                return;
            }
            for map in PowerMap::ALL.into_iter().rev() {
                let choice = ui.selectable_value(&mut self.power.map, map, map.label());
                choice.on_hover_text(map.help()).on_disabled_hover_text("Calculate a current first");
            }
        });
    }

    /// The value under the pointer: seen from above, on the upper layer that has one, and in 3D on the copper itself.
    pub(super) fn power_map_value(&self) -> Option<String> {
        let (solved, at) = (self.mapped_power()?, self.canvas.cursor_board_m?);
        let shown = match self.canvas.hovered_item {
            Some(HoveredItem::Feature { layer_idx, .. }) if self.canvas.is_3d() => vec![layer_idx],
            _ if self.canvas.is_3d() => return None,
            _ => self.canvas.layers_from_front(),
        };
        let made = solved.pictures.0.borrow();
        let scale = made.iter().find(|((map, _), _)| *map == self.power.map)?.1.scale;
        let layers = layers_of(solved, self.power.map);
        shown.into_iter().map(|i| &self.board.layers[i]).find_map(|board_layer| {
            let of_row = layers.iter().filter(|layer| layer.row == board_layer.stackup_row);
            let value = of_row.filter_map(|layer| layer.at(at)).next()?;
            Some(format!("{} {} on {}", scale.text(value * scale.factor), scale.unit, board_layer.name))
        })
    }

    /// The vias of the result in the colour of how they stand with their limit. Seen from the side, each part between two
    /// layers has its own.
    pub(crate) fn via_paints(&self, ui: &egui::Ui) -> BTreeMap<usize, ViaPaint> {
        let spans = self.board.stackup.z_spans_from_bottom();
        let paint = |via: &ViaResult| {
            let color = |current_a: f64| load_tone(current_a.abs() / via.limit_a).in_ui(ui);
            let last = via.stretches.len().saturating_sub(1);
            let part = |(index, stretch): (usize, &ViaStretch)| {
                let [upper, lower] = stretch.rows.map(|row| spans[row]);
                let middle = |(low, high): (f64, f64)| 0.5 * (low + high);
                let z_m = [
                    if index == last { lower.0 } else { middle(lower) },
                    if index == 0 { upper.1 } else { middle(upper) },
                ];
                let [r, g, b, _] = color(stretch.current_a).to_array().map(|c| f32::from(c) / 255.0);
                BarrelPart { z_m, color: [r, g, b] }
            };
            let parts = via.stretches.iter().enumerate().map(part).collect();
            (via.drill, ViaPaint { color: color(via.current_a), parts })
        };
        self.power.solved.iter().flat_map(|solved| &solved.results.vias).map(paint).collect()
    }

    /// What the Power tab draws over the board, what a click does there, and the text for the pointer.
    pub(crate) fn power_on_board_ui(
        &mut self,
        ui: &egui::Ui,
        frame: &CanvasFrame,
        colors: &BoardColors,
        is_clicked: bool,
    ) -> Option<String> {
        let (painter, view) = (&frame.painter, &frame.view);
        let pictured = self.pictured_power(ui);
        let resistors = pictured.as_ref().and_then(|pictured| pictured.resistor_scale);
        let mesh = resistors.map(|scale| self.draw_mesh(painter, colors, view, &scale)).unwrap_or_default();
        self.draw_power_marks(painter, colors, view);
        if let Some(pictured) = pictured {
            // Once the resistors are there, the colours are about them
            let (title, scale) = match resistors.filter(|_| !mesh.is_empty()) {
                Some(scale) => ("Resistors", scale),
                None => (self.power.map.title(), pictured.scale),
            };
            let is_of_resistors = !mesh.is_empty();
            let color = |at: f32| if is_of_resistors { scale_color(at) } else { (pictured.color)(at) };
            draw_color_bar(ui, painter, frame.response.rect, view.is_3d, title, &scale, color);
        }

        let pointer = frame.response.hover_pos().filter(|_| !frame.is_on_axes);
        let part = pointer.and_then(|at| mesh.at(at));
        if is_clicked {
            match part {
                Some(part) => self.power.select_part(part),
                None => self.click_on_power_board(),
            }
        }
        match part {
            Some(part) => self.mesh_part_text(part),
            None => self.power_hint(),
        }
    }

    /// Where the current goes in and out, the hottest place, and the selected via.
    fn draw_power_marks(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        view: &BoardView,
    ) {
        let spans = self.board.stackup.z_spans_from_bottom();
        let on_screen = |[x, y]: [f64; 2], row: usize| view.project([x, y, spans.get(row).map_or(0.0, |span| span.1)]);
        let mut labels = Vec::new();
        let mut mark = |at: Pos2, radius: f32, label_away: f32, text: String| {
            painter.circle_stroke(at, radius + 1.5, Stroke::new(1.5, colors.canvas));
            painter.circle_stroke(at, radius, Stroke::new(2.0, colors.measure));
            labels.push((at + vec2(0.0, label_away), text));
        };
        if let Some(solved) = self.mapped_power().filter(|_| self.power.map == PowerMap::Temperature)
            && let Some(heat) = &solved.results.heat
            && let Some(at) = on_screen(heat.hottest.position_m, heat.hottest.row)
        {
            let text = format!("Hottest: {:.1} °C", heat.hottest.celsius);
            // Below, as those of the ends are above
            mark(at, 5.0, 16.0, text);
        }
        for (end, name) in self.power.ends.iter().zip(["In", "Out"]) {
            if let Some(end) = end
                && let Some(at) = on_screen(end.position_m, end.row)
            {
                mark(at, 6.0, -17.0, name.to_owned());
            }
        }
        if let Some(index) = self.power.selected_via
            && let Some(via) = self.power.solved.as_ref().and_then(|solved| solved.results.vias.get(index))
            && let Some(text) = self.via_text(index)
            && let Some(at) = on_screen(via.position_m, via.stretches.first().map_or(0, |stretch| stretch.rows[0]))
        {
            let radius = (0.5 * via.drill_diameter_m * view.pixels_per_m) as f32 + 6.0;
            mark(at, radius, -radius - 11.0, text);
        }
        // Over all rings
        for (at, text) in labels {
            draw_label_pill(painter, at, &text, colors.label, colors.text);
        }
    }
}

/// What the colours of a map stand for, in the upper right corner. In 3D it is below the axes.
fn draw_color_bar(
    ui: &egui::Ui,
    painter: &Painter,
    area: Rect,
    is_3d: bool,
    title: &str,
    scale: &Scale,
    color: impl Fn(f32) -> Color32,
) {
    const BAR: Vec2 = vec2(14.0, 120.0);
    const PLATE: Vec2 = vec2(116.0, 160.0);
    const STEPS: usize = 32;
    let vp = ViewportPalette::of_ui(ui);
    let top = area.top() + 10.0 + if is_3d { AXES_PX } else { 0.0 };
    let plate = Rect::from_min_size(pos2(area.right() - PLATE.x - 10.0, top), PLATE);
    painter.rect_filled(plate, 6.0, vp.plate);
    painter.rect_stroke(plate, 6.0, Stroke::new(1.0, vp.plate_border), StrokeKind::Inside);
    let font = FontId::proportional(11.0);
    let title = format!("{title} ({})", scale.unit);
    painter.text(plate.min + vec2(8.0, 7.0), Align2::LEFT_TOP, title, font.clone(), vp.text);

    let bar = Rect::from_min_size(plate.min + vec2(10.0, 30.0), BAR);
    let height = BAR.y / STEPS as f32;
    for step in 0..STEPS {
        let top = bar.bottom() - (step + 1) as f32 * height;
        let part = Rect::from_min_size(pos2(bar.left(), top), vec2(BAR.x, height + 0.5));
        painter.rect_filled(part, 0.0, color((step as f32 + 0.5) / STEPS as f32));
    }
    painter.rect_stroke(bar, 0.0, Stroke::new(1.0, vp.colorbar_frame), StrokeKind::Outside);
    for position in [0.0, 0.5, 1.0] {
        let text = scale.text(scale.value_at(position));
        // The scale ends below the peak at sharp corners, and above the copper with hardly any current
        let text = match position {
            0.0 if scale.is_log => format!("< {text}"),
            1.0 if scale.is_log => format!("> {text}"),
            _ => text,
        };
        let at = pos2(bar.right() + 8.0, bar.bottom() - position * BAR.y);
        painter.text(at, Align2::LEFT_CENTER, text, font.clone(), vp.text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(values: &[f32]) -> CellMap<'_> {
        CellMap { row: 0, net: None, origin_m: [1.0, 2.0], cell_m: 0.5, nx: 2, values, unknown: Vec::new() }
    }

    #[test]
    fn the_scale_covers_the_map() {
        let volts = scale_of(&[layer(&[0.0, 0.004, f32::NAN, 0.02])], PowerMap::Voltage);
        assert_eq!((volts.range, volts.unit), ([0.0, 20.0], "mV"));
        assert_eq!([0.0, 0.01, 0.02].map(|v| volts.position(v)), [0.0, 0.5, 1.0]);
        let current = scale_of(&[layer(&[0.0, 1e3, 1e8, 1e7])], PowerMap::Current);
        assert_eq!(current.unit, "A/mm²");
        assert!((current.range[1] - 100.0).abs() < 1e-3 && (current.position(1e7) - 0.5).abs() < 1e-5, "{current:?}");
        assert!((current.value_at(0.5) - 10.0).abs() < 1e-3);
        let flat = scale_of(&[layer(&[25.0; 4])], PowerMap::Temperature);
        assert!(flat.position(25.0).is_finite(), "a cold board has one temperature");
    }
}
