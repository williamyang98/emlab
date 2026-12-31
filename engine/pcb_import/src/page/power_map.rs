//! What the Power tab adds to the board: a map of the voltage, the current or the temperature on each layer, how much
//! the vias carry, and where the current goes in and out.
//!
//! @design(board_power)

use std::{cell::RefCell, collections::HashMap};

use egui::{
    Align2, Color32, ColorImage, FontId, Mesh, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Vec2, pos2, vec2,
};
use visualiser_ui::ui::{self, Tone, ViewportPalette};

use super::{
    PcbImportPage,
    draw::{BoardColors, draw_copper_shape, draw_label_pill},
    power::{SolvedPower, load_tone},
};
use crate::{FeatureRole, Polarity, power::{LayerMap, PowerResults}};

/// The current density goes from its peak down to this part of it.
const LOWEST_SHARE: f32 = 0.01;

/// The part of the copper with more current than the end of its scale: it has no limit at sharp corners.
const ABOVE_SCALE: f64 = 0.002;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PowerMap {
    /// Only the board.
    Copper,
    Voltage,
    Current,
    Temperature,
}

impl PowerMap {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Copper => "Copper",
            Self::Voltage => "Voltage",
            Self::Current => "Current",
            Self::Temperature => "Temperature",
        }
    }

    fn help(self) -> &'static str {
        match self {
            Self::Copper => "The board without a map",
            Self::Voltage => "The voltage of the copper, from where the current goes in to where it comes out",
            Self::Current => "How much current flows through each square millimetre of copper, on a logarithmic scale",
            Self::Temperature => "The temperature of the upper layer that is shown",
        }
    }
}

/// What the colours stand for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scale {
    /// In the unit that is shown.
    range: [f32; 2],
    is_log: bool,
    factor: f32,
    unit: &'static str,
}

impl Scale {
    /// Of a map in SI units. From 0 to 1, or a little beyond.
    fn position(&self, value: f32) -> f32 {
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

/// One layer of a map: values row by row from the lowest y.
struct Layer<'a> {
    row: usize,
    origin_m: [f64; 2],
    cell_m: f64,
    nx: usize,
    values: &'a [f32],
}

impl Layer<'_> {
    fn at(&self, [x, y]: [f64; 2]) -> Option<f32> {
        let cell = |x: f64, k: usize| ((x - self.origin_m[k]) / self.cell_m).round();
        let (i, j) = (cell(x, 0), cell(y, 1));
        if i < 0.0 || j < 0.0 || i >= self.nx as f64 {
            return None;
        }
        self.values.get(j as usize * self.nx + i as usize).copied().filter(|value| value.is_finite())
    }
}

fn layers_of<'a>(results: &'a PowerResults, map: PowerMap) -> Vec<Layer<'a>> {
    if map == PowerMap::Temperature {
        let layers = results.heat.iter().flat_map(|heat| &heat.layers);
        return layers
            .map(|m| Layer { row: m.row, origin_m: m.origin_m, cell_m: m.cell_m, nx: m.nx, values: &m.celsius })
            .collect();
    }
    let layer = |m: &'a LayerMap| {
        let values = match map {
            PowerMap::Voltage => &m.voltage_v,
            PowerMap::Current => &m.current_density_a_m2,
            PowerMap::Copper | PowerMap::Temperature => return None,
        };
        Some(Layer { row: m.row, origin_m: m.origin_m, cell_m: m.cell_m, nx: m.nx, values })
    };
    results.layers.iter().filter_map(layer).collect()
}

fn scale_of(layers: &[Layer<'_>], map: PowerMap) -> Scale {
    let mut values: Vec<f32> = layers.iter().flat_map(|layer| layer.values).copied().filter(|v| v.is_finite()).collect();
    let (is_log, factor, unit) = match map {
        PowerMap::Current => (true, 1e-6, "A/mm²"),
        PowerMap::Temperature | PowerMap::Copper => (false, 1.0, "°C"),
        PowerMap::Voltage => {
            let largest = values.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            if largest < 1.0 { (false, 1e3, "mV") } else { (false, 1.0, "V") }
        }
    };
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

struct Picture {
    row: usize,
    texture: TextureHandle,
    /// The lowest and the highest corner on the board.
    corners_m: [[f64; 2]; 2],
}

impl Picture {
    fn new(ctx: &egui::Context, layer: &Layer<'_>, scale: &Scale) -> Self {
        let ny = layer.values.len() / layer.nx;
        // Several cells for a pixel if the graphics card can't have more
        let step = layer.nx.max(ny).div_ceil(ctx.input(|i| i.max_texture_side));
        let size = [layer.nx.div_ceil(step), ny.div_ceil(step)];
        let mut most = vec![f32::NEG_INFINITY; size[0] * size[1]];
        for (index, &value) in layer.values.iter().enumerate().filter(|(_, value)| value.is_finite()) {
            let pixel = &mut most[index / layer.nx / step * size[0] + index % layer.nx / step];
            *pixel = pixel.max(value);
        }
        let color = |&value: &f32| match value {
            f32::NEG_INFINITY => Color32::TRANSPARENT,
            value => scale_color(scale.position(value)),
        };
        let image = ColorImage::new(size, most.iter().map(color).collect());
        let texture = ctx.load_texture("board power map", image, TextureOptions::LINEAR);
        let low = layer.origin_m.map(|x| x - 0.5 * layer.cell_m);
        let high = [0, 1].map(|k| low[k] + (size[k] * step) as f64 * layer.cell_m);
        Self { row: layer.row, texture, corners_m: [low, high] }
    }

    fn draw(&self, painter: &Painter, to_screen: &impl Fn([f64; 2]) -> Pos2) {
        let [low, high] = self.corners_m;
        let mut mesh = Mesh::with_texture(self.texture.id());
        for uv in [[0, 0], [1, 0], [1, 1], [0, 1]] {
            let corner = [0, 1].map(|k| if uv[k] == 0 { low[k] } else { high[k] });
            let uv = pos2(uv[0] as f32, uv[1] as f32);
            mesh.vertices.push(egui::epaint::Vertex { pos: to_screen(corner), uv, color: Color32::WHITE });
        }
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);
        painter.add(Shape::mesh(mesh));
    }
}

fn scale_color(position: f32) -> Color32 {
    let [r, g, b, _] = ui::viridis(position).map(|c| (255.0 * c).round() as u8);
    Color32::from_rgb(r, g, b)
}

struct Pictured {
    scale: Scale,
    layers: Vec<Picture>,
}

/// The maps that were looked at so far.
#[derive(Default)]
pub(super) struct Pictures(RefCell<HashMap<PowerMap, Pictured>>);

impl Pictures {
    fn with<R>(&self, ctx: &egui::Context, results: &PowerResults, map: PowerMap, look: impl FnOnce(&Pictured) -> R) -> R {
        let mut made = self.0.borrow_mut();
        look(made.entry(map).or_insert_with(|| {
            let layers = layers_of(results, map);
            let scale = scale_of(&layers, map);
            Pictured { scale, layers: layers.iter().map(|layer| Picture::new(ctx, layer, &scale)).collect() }
        }))
    }
}

impl PcbImportPage {
    /// The result, if a map of it is chosen.
    fn mapped_power(&self) -> Option<&SolvedPower> {
        self.power.solved.as_ref().filter(|_| self.power.map != PowerMap::Copper)
    }

    pub(super) fn has_power_map(&self) -> bool {
        self.mapped_power().is_some()
    }

    /// Which map is on the board, from the right.
    pub(super) fn map_picker_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_enabled_ui(self.power.solved.is_some(), |ui| {
            for map in [PowerMap::Temperature, PowerMap::Current, PowerMap::Voltage, PowerMap::Copper] {
                let choice = ui.selectable_value(&mut self.power.map, map, map.label());
                choice.on_hover_text(map.help()).on_disabled_hover_text("Calculate a current first");
            }
        });
    }

    /// `shown` are the layers from the back to the front.
    pub(super) fn draw_power_map(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        shown: &[usize],
        to_screen: &impl Fn([f64; 2]) -> Pos2,
    ) {
        let Some(solved) = self.mapped_power() else { return };
        // The temperature is everywhere, so that a layer covers those behind it
        let is_everywhere = self.power.map == PowerMap::Temperature;
        let shown = if is_everywhere { &shown[shown.len().saturating_sub(1)..] } else { shown };
        solved.pictures.with(painter.ctx(), &solved.results, self.power.map, |pictured| {
            for &layer in shown {
                let row = self.board.layers[layer].stackup_row;
                pictured.layers.iter().filter(|picture| picture.row == row).for_each(|p| p.draw(painter, to_screen));
            }
        });
        if !is_everywhere {
            return;
        }
        // Where on the board it is
        for &layer in shown {
            let color = ui::with_alpha(colors.text, 36);
            for (index, feature) in self.board.layers[layer].features.iter().enumerate() {
                if feature.polarity == Polarity::Dark && feature.role != FeatureRole::Pour {
                    let polygon = self.poly_cache[layer][index].as_ref();
                    let (shape, role) = (&feature.shape, feature.role);
                    draw_copper_shape(painter, shape, role, polygon, true, color, self.view_scale, to_screen);
                }
            }
        }
    }

    /// The value under the pointer, on the upper layer that has one.
    pub(super) fn power_map_value(&self) -> Option<String> {
        let (solved, at) = (self.mapped_power()?, self.cursor_board_m?);
        let made = solved.pictures.0.borrow();
        let scale = made.get(&self.power.map)?.scale;
        let layers = layers_of(&solved.results, self.power.map);
        let mut order: Vec<usize> = (0..self.board.layers.len()).collect();
        if self.flip_bottom {
            order.reverse();
        }
        let shown = order.into_iter().filter(|&i| self.layer_visible.get(i) != Some(&false));
        shown.map(|i| &self.board.layers[i]).find_map(|board_layer| {
            let of_row = layers.iter().filter(|layer| layer.row == board_layer.stackup_row);
            let value = of_row.filter_map(|layer| layer.at(at)).next()?;
            Some(format!("{} {} on {}", scale.text(value * scale.factor), scale.unit, board_layer.name))
        })
    }

    /// How the vias of the result stand with their limits, by the index of their hole.
    pub(super) fn via_loads(&self) -> HashMap<usize, Tone> {
        let vias = self.power.solved.iter().flat_map(|solved| &solved.results.vias);
        vias.map(|via| (via.drill, load_tone(via.current_a / via.limit_a))).collect()
    }

    /// Where the current goes in and out, the hottest place, and the selected via.
    pub(super) fn draw_power_marks(
        &self,
        painter: &Painter,
        colors: &BoardColors,
        to_screen: &impl Fn([f64; 2]) -> Pos2,
    ) {
        let mut labels = Vec::new();
        let mut mark = |at: Pos2, radius: f32, label_away: f32, text: String| {
            painter.circle_stroke(at, radius + 1.5, Stroke::new(1.5, colors.canvas));
            painter.circle_stroke(at, radius, Stroke::new(2.0, colors.measure));
            labels.push((at + vec2(0.0, label_away), text));
        };
        if let Some(solved) = self.mapped_power().filter(|_| self.power.map == PowerMap::Temperature)
            && let Some(heat) = &solved.results.heat
        {
            let text = format!("Hottest: {:.1} °C", heat.hottest.celsius);
            // Below, as those of the ends are above
            mark(to_screen(heat.hottest.position_m), 5.0, 16.0, text);
        }
        for (end, name) in self.power.ends.iter().zip(["In", "Out"]) {
            if let Some(end) = end {
                mark(to_screen(end.position_m), 6.0, -17.0, name.to_owned());
            }
        }
        if let Some(index) = self.power.selected_via
            && let Some(via) = self.power.solved.as_ref().and_then(|solved| solved.results.vias.get(index))
            && let Some(text) = self.via_text(index)
        {
            let radius = (0.5 * via.drill_diameter_m * self.view_scale) as f32 + 6.0;
            mark(to_screen(via.position_m), radius, -radius - 11.0, text);
        }
        // Over all rings
        for (at, text) in labels {
            draw_label_pill(painter, at, &text, colors.label, colors.text);
        }
    }

    /// What the colours of the map stand for, in the upper right corner.
    pub(super) fn draw_color_bar(&self, ui: &egui::Ui, painter: &Painter, area: Rect) {
        const BAR: Vec2 = vec2(14.0, 120.0);
        const PLATE: Vec2 = vec2(116.0, 160.0);
        const STEPS: usize = 32;
        let Some(solved) = self.mapped_power() else { return };
        let vp = ViewportPalette::of_ui(ui);
        let scale = solved.pictures.with(ui.ctx(), &solved.results, self.power.map, |pictured| pictured.scale);
        let plate = Rect::from_min_size(pos2(area.right() - PLATE.x - 10.0, area.top() + 10.0), PLATE);
        painter.rect_filled(plate, 6.0, vp.plate);
        painter.rect_stroke(plate, 6.0, Stroke::new(1.0, vp.plate_border), StrokeKind::Inside);
        let font = FontId::proportional(11.0);
        let title = format!("{} ({})", self.power.map.label(), scale.unit);
        painter.text(plate.min + vec2(8.0, 7.0), Align2::LEFT_TOP, title, font.clone(), vp.text);

        let bar = Rect::from_min_size(plate.min + vec2(10.0, 30.0), BAR);
        let height = BAR.y / STEPS as f32;
        for step in 0..STEPS {
            let top = bar.bottom() - (step + 1) as f32 * height;
            let part = Rect::from_min_size(pos2(bar.left(), top), vec2(BAR.x, height + 0.5));
            painter.rect_filled(part, 0.0, scale_color((step as f32 + 0.5) / STEPS as f32));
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(values: &[f32]) -> Layer<'_> {
        Layer { row: 0, origin_m: [1.0, 2.0], cell_m: 0.5, nx: 2, values }
    }

    #[test]
    fn a_layer_gives_the_value_of_the_nearest_cell() {
        let layer = layer(&[1.0, 2.0, 3.0, f32::NAN]);
        assert_eq!(layer.at([1.2, 2.1]), Some(1.0));
        assert_eq!(layer.at([1.3, 2.0]), Some(2.0));
        assert_eq!(layer.at([0.9, 2.6]), Some(3.0));
        for beside in [[1.5, 2.5], [0.7, 2.0], [1.8, 2.0], [1.0, 3.1], [1.0, 1.7]] {
            assert_eq!(layer.at(beside), None, "{beside:?}");
        }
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
