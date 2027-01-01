//! What DC Power adds to the board: a map of the voltage, the current or the temperature on each layer, how much
//! the vias carry, and where the current goes in and out.
//!
//! @design(analysis/board_power#on-the-page)

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2, pos2, vec2};
use visualiser_ui::ui::{self, ViewportPalette};

use super::{
    End, PreviewedMesh, SolvedPower, Task, load_tone,
    mesh_view::{NetLayer, Network, ShownMesh, flows, link_pictures},
    milli,
    setup::Row,
};
use crate::{
    PcbImportPage, Tool, ToolTab,
    board_canvas::{BoardView, CanvasFrame, HoveredItem, ViaPaint},
    draw::{BoardColors, draw_label_pill, layer_color},
    layer_maps::{CellLook, CellMap, LayerMaps, UNKNOWN},
    preview3d::BarrelPart,
};
use board_power::{HeatLayer, LayerMap, PowerResults, TemperatureMap, ViaResult, rows_reached};
use pcb_import::PcbBoard;
use pcb_stackup::{PcbTheme, ui::active_pcb_theme};

/// The current density goes from its peak down to this part of it.
const LOWEST_SHARE: f32 = 0.01;

/// The part of the copper with more current than the end of its scale: it has no limit at sharp corners.
const ABOVE_SCALE: f64 = 0.002;

/// The part of the cells that conduct heat far better than copper, as they are beside a via.
const VIA_CELLS: f64 = 0.1;

/// At the place where a selected supply or load returns to ground.
const RETURN: &str = "Return";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PowerMap {
    /// Only the board.
    Copper,
    Voltage,
    Current,
    Temperature,
    /// The resistors that the current was solved in. Only on the Mesh tab, as the next one.
    Mesh,
    /// Those for the heat.
    HeatMesh,
}

impl PowerMap {
    /// Those that the Viewer has to choose from.
    pub(super) const ALL: [Self; 4] = [Self::Copper, Self::Voltage, Self::Current, Self::Temperature];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Copper => "Copper",
            Self::Voltage => "Voltage",
            Self::Current => "Current",
            Self::Temperature => "Temperature",
            Self::Mesh => "Mesh",
            Self::HeatMesh => "Heat mesh",
        }
    }

    fn is_mesh(self) -> bool {
        matches!(self, Self::Mesh | Self::HeatMesh)
    }

    /// Of what its colours stand for.
    fn title(self) -> &'static str {
        match self {
            Self::Mesh => "Copper",
            Self::HeatMesh => "Conducts",
            _ => self.label(),
        }
    }

    fn help(self) -> &'static str {
        match self {
            Self::Copper => "The board without a map",
            Self::Voltage => "The voltage of the copper, from where the current goes in to where it comes out",
            Self::Current => "How much current flows through each square millimetre of copper, on a logarithmic scale. Grey: not known",
            Self::Temperature => "The temperature of the upper layer that is shown, or in 3D of all copper",
            Self::Mesh => "The cells that the copper was split into",
            Self::HeatMesh => "The cells that the board was split into for the heat",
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

/// What a map is of: a result, or the mesh before there is one.
pub(super) struct Shown<'a> {
    pub(super) layers: &'a [LayerMap],
    pub(super) copper_shares: &'a [Vec<f32>],
    pub(super) network_size: [usize; 2],
    pub(super) board: &'a PcbBoard,
    pub(super) solved: Option<&'a SolvedPower>,
    /// The network for the heat, if this is about it.
    heat: Option<(&'a PreviewedMesh, &'a [HeatLayer])>,
    pictures: &'a Pictures,
}

impl<'a> Shown<'a> {
    fn of_result(solved: &'a SolvedPower) -> Self {
        Self {
            layers: &solved.results.layers,
            copper_shares: &solved.copper_shares,
            network_size: solved.network_size,
            board: &solved.board,
            solved: Some(solved),
            heat: None,
            pictures: &solved.pictures,
        }
    }

    /// Those of the network that this is about.
    pub(super) fn network_layers(&self) -> Vec<NetLayer<'a>> {
        let Some((_, layers)) = self.heat else { return self.layers.iter().map(NetLayer::Current).collect() };
        let maps = self.solved.and_then(|solved| solved.results.heat.as_ref()).map_or(&[][..], |heat| &heat.layers);
        let layer = |layer: &'a HeatLayer| {
            let map = maps.iter().find(|map| map.row == layer.row);
            NetLayer::Heat { layer, celsius: map.map(|map| map.celsius.as_slice()), below: map.and_then(|map| map.below.as_deref()) }
        };
        layers.iter().map(layer).collect()
    }
}

fn layers_of<'a>(shown: &Shown<'a>, map: PowerMap) -> Vec<CellMap<'a>> {
    if map == PowerMap::Temperature {
        let heat = shown.solved.iter().filter_map(|solved| solved.results.heat.as_ref());
        return heat.flat_map(|heat| &heat.layers).map(of_temperature).collect();
    }
    if map == PowerMap::HeatMesh {
        let Some((made, layers)) = shown.heat else { return Vec::new() };
        let layer = |(layer, values): (&'a HeatLayer, &'a Vec<f32>)| {
            let grid = &layer.sheet.grid;
            CellMap { row: layer.row, net: None, origin_m: grid.origin, cell_m: grid.cell_m, nx: grid.nx, values, unknown: Vec::new() }
        };
        return layers.iter().zip(&made.heat_conductances).map(layer).collect();
    }
    let layer = |(m, share): (&'a LayerMap, &'a Vec<f32>)| {
        let values = match map {
            PowerMap::Voltage => &m.sheet.voltage_v,
            PowerMap::Current => &m.sheet.current_density_a_m2,
            PowerMap::Mesh => share,
            PowerMap::Copper | PowerMap::Temperature | PowerMap::HeatMesh => return None,
        };
        // All of a pad or a hole is one node, so nobody knows how the current flows in it
        let joined = m.sheet.joined.iter().filter(|_| map == PowerMap::Current);
        let unknown = joined.map(|&(node, _)| node).collect();
        Some(CellMap { row: m.row, net: Some(&m.net), origin_m: m.sheet.grid.origin, cell_m: m.sheet.grid.cell_m, nx: m.sheet.grid.nx, values, unknown })
    };
    shown.layers.iter().zip(shown.copper_shares).filter_map(layer).collect()
}

fn of_temperature(m: &TemperatureMap) -> CellMap<'_> {
    CellMap { row: m.row, net: None, origin_m: m.origin_m, cell_m: m.cell_m, nx: m.nx, values: &m.celsius, unknown: Vec::new() }
}

/// Of the board at a place on one of its copper layers (°C).
pub(super) fn temperature_at(results: &PowerResults, row: usize, at: [f64; 2]) -> Option<f32> {
    let heat = results.heat.as_ref()?;
    heat.layers.iter().find(|map| map.row == row).and_then(|map| of_temperature(map).at(at))
}

/// In degrees. Less would look like a hot spot where there is none.
const LEAST_RISE_C: f32 = 10.0;

/// From the air up, so that a board that hardly warms up is all in one colour.
fn temperature_scale(layers: &[CellMap<'_>], ambient_c: f32) -> Scale {
    let values = layers.iter().flat_map(|layer| layer.values).copied().filter(|v| v.is_finite());
    let range = values.fold([ambient_c, ambient_c + LEAST_RISE_C], |[low, high], v| [low.min(v), high.max(v)]);
    Scale { range, is_log: false, factor: 1.0, unit: "°C" }
}

fn scale_of(layers: &[CellMap<'_>], map: PowerMap) -> Scale {
    let values: Vec<f32> = layers.iter().flat_map(|layer| layer.values).copied().filter(|v| v.is_finite()).collect();
    let (is_log, factor, unit) = match map {
        PowerMap::Current => (true, 1e-6, "A/mm²"),
        PowerMap::Temperature | PowerMap::Copper => (false, 1.0, "°C"),
        PowerMap::Mesh => return Scale { range: [0.0, 100.0], is_log: false, factor: 100.0, unit: "%" },
        PowerMap::HeatMesh => {
            // From a via to a node right beside it, it is a thousand times more than elsewhere
            (true, 1e3, "mW/K")
        }
        PowerMap::Voltage => {
            let largest = values.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            if largest < 1.0 { (false, 1e3, "mV") } else { (false, 1.0, "V") }
        }
    };
    let above = if map == PowerMap::HeatMesh { VIA_CELLS } else { ABOVE_SCALE };
    scale_of_values(values, above, is_log, factor, unit)
}

/// A scale that goes by factors ends where a share of `above` is more than that.
fn scale_of_values(mut values: Vec<f32>, above: f64, is_log: bool, factor: f32, unit: &'static str) -> Scale {
    let [low, high] = if is_log {
        values.retain(|&v| v > 0.0);
        let rank = ((1.0 - above) * values.len() as f64) as usize;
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
    /// Of the current in the resistors of the mesh, if it is solved.
    resistor_scale: Option<Scale>,
}

/// The maps that were looked at so far, in the light and the dark theme, and each choice of PCB colours.
#[derive(Default)]
pub(crate) struct Pictures(RefCell<HashMap<(PowerMap, bool, PcbTheme), Rc<Pictured>>>);

/// Of what flows in each resistor: current, or heat.
fn resistor_scale(shown: &Shown<'_>) -> Scale {
    let values = shown.network_layers().iter().flat_map(flows).map(f32::abs).collect();
    scale_of_values(values, ABOVE_SCALE, true, 1e3, if shown.heat.is_some() { "mW" } else { "mA" })
}

/// Of the cells of a layer, from those that hardly conduct to the best ones. The resistors stand out on them.
struct CellColors([Color32; 2]);

impl CellColors {
    fn at(&self, position: f32) -> Color32 {
        self.0[0].lerp_to_gamma(self.0[1], position.clamp(0.0, 1.0))
    }

    /// Of those that are one node with others.
    fn joined(ui: &egui::Ui) -> Color32 {
        let vp = ViewportPalette::of_ui(ui);
        vp.canvas().lerp_to_gamma(vp.probe(0), 0.7)
    }
}

impl PcbImportPage {
    /// What the board is coloured by on the tab that is open.
    pub(super) fn power_map(&self) -> PowerMap {
        match self.power.network {
            _ if !self.nav.is_at(Tool::Power, ToolTab::Mesh) => self.power.map,
            Network::Current => PowerMap::Mesh,
            Network::Heat => PowerMap::HeatMesh,
        }
    }

    /// What that map shows, if it is there.
    fn shown_power(&self) -> Option<Shown<'_>> {
        match self.power_map() {
            PowerMap::Copper => None,
            PowerMap::Mesh | PowerMap::HeatMesh => self.shown_network(),
            _ => self.power.solved.as_ref().map(Shown::of_result),
        }
    }

    /// The network that is chosen on the Mesh tab, of what is on the board now, with what flows in it if that was solved.
    pub(super) fn shown_network(&self) -> Option<Shown<'_>> {
        let solved = self.power.solved.as_ref().filter(|solved| self.is_mesh_of_now(solved));
        let is_heat = self.power.network == Network::Heat;
        if let Some(solved) = solved.filter(|_| !is_heat) {
            return Some(Shown::of_result(solved));
        }
        let made = self.power.previewed_mesh(&self.board)?.ok()?;
        let heat = if is_heat { Some(made.mesh.heat.as_ref()?) } else { None };
        Some(Shown {
            layers: &made.mesh.layers,
            copper_shares: &made.copper_shares,
            network_size: heat.map_or(made.network_size, |heat| heat.size),
            board: &made.board,
            solved,
            heat: heat.map(|heat| (made, heat.layers.as_slice())),
            // The colours of the resistors are those of a result
            pictures: solved.map_or(&made.pictures, |solved| &solved.pictures),
        })
    }

    /// The map that is chosen, if there is a result.
    pub(crate) fn pictured_power(&self, ui: &egui::Ui) -> Option<Rc<Pictured>> {
        let (shown, map) = (self.shown_power()?, self.power_map());
        let make = || {
            let layers = layers_of(&shown, map);
            let heat = shown.solved.and_then(|solved| solved.config.heat.as_ref());
            let scale = match heat.filter(|_| map == PowerMap::Temperature) {
                Some(heat) => temperature_scale(&layers, heat.ambient_c as f32),
                None => scale_of(&layers, map),
            };
            let resistor_scale = shown.solved.filter(|_| map.is_mesh()).map(|_| resistor_scale(&shown));
            let maps = if map.is_mesh() {
                let network = shown.network_layers();
                let colors: Vec<CellColors> = layers.iter().map(|layer| self.cell_colors(ui, layer.row)).collect();
                let flows = resistor_scale.as_ref();
                let links = network.iter().map(|layer| link_pictures(layer, flows, ViewportPalette::of_ui(ui).text_muted));
                let look = CellLook { joined: CellColors::joined(ui), links: links.collect() };
                LayerMaps::new(ui.ctx(), &layers, Some(look), |index, cell, value| {
                    if network[index].is_joined(cell) { CellColors::joined(ui) } else { colors[index].at(scale.position(value)) }
                })
            } else {
                LayerMaps::new(ui.ctx(), &layers, None, |_, _, value| scale_color(scale.position(value)))
            };
            Rc::new(Pictured { maps, scale, resistor_scale })
        };
        let mut made = shown.pictures.0.borrow_mut();
        Some(made.entry((map, ui.visuals().dark_mode, active_pcb_theme(ui.ctx()))).or_insert_with(make).clone())
    }

    /// Of the cells on a row of the stackup.
    fn cell_colors(&self, ui: &egui::Ui, row: usize) -> CellColors {
        let layer = self.board.layers.iter().position(|layer| layer.stackup_row == row).unwrap_or(0);
        let canvas = ViewportPalette::of_ui(ui).canvas();
        let full = layer_color(active_pcb_theme(ui.ctx()), layer);
        CellColors([0.14, 0.6].map(|share| canvas.lerp_to_gamma(full, share)))
    }

    /// Which map is on the board, from the right: beside each other, or in a list.
    pub(crate) fn map_picker_ui(&mut self, ui: &mut egui::Ui, has_room: bool) {
        let has_result = self.power.solved.is_some();
        let is_there = |map: PowerMap| has_result || map == PowerMap::Copper;
        // Without a result, the board is there as it is
        let shown = |map: PowerMap| if is_there(map) { map } else { PowerMap::Copper };
        ui.scope(|ui| {
            if !has_room {
                let picker = egui::ComboBox::from_id_salt("pcb_power:map").selected_text(shown(self.power.map).label());
                let picker = picker.show_ui(ui, |ui| {
                    for map in PowerMap::ALL {
                        let choice = egui::Button::selectable(map == shown(self.power.map), map.label());
                        if ui.add_enabled(is_there(map), choice).on_hover_text(map.help()).clicked() {
                            self.power.map = map;
                        }
                    }
                });
                picker.response.on_hover_text("What the colours on the copper show");
                return;
            }
            for map in PowerMap::ALL.into_iter().rev() {
                let choice = egui::Button::selectable(map == shown(self.power.map), map.label());
                let choice = ui.add_enabled(is_there(map), choice).on_hover_text(map.help());
                if choice.on_disabled_hover_text("Calculate a current first").clicked() {
                    self.power.map = map;
                }
            }
        });
    }

    /// Which of the two networks is on the board, from the right.
    pub(crate) fn network_picker_ui(&mut self, ui: &mut egui::Ui) {
        for (network, name, help) in [
            (Network::Heat, "Thermal", "What the heat flows in: all of the board, with its dielectrics"),
            (Network::Current, "Electrical", "What the current flows in: the copper of the nets that something is put on"),
        ] {
            if ui.selectable_label(self.power.network == network, name).on_hover_text(help).clicked() {
                self.power.network = network;
                // It is a part of the other one
                self.power.selected_part = None;
            }
        }
    }

    /// The value under the pointer: seen from above, on the upper layer that has one, and in 3D on the copper itself.
    pub(super) fn power_map_value(&self) -> Option<String> {
        let (source, at) = (self.shown_power()?, self.canvas.cursor_board_m?);
        let shown = match self.canvas.hovered_item {
            Some(HoveredItem::Feature { layer_idx, .. }) if self.canvas.is_3d() => vec![layer_idx],
            _ if self.canvas.is_3d() => return None,
            _ => self.canvas.layers_from_front(),
        };
        let made = source.pictures.0.borrow();
        let scale = made.iter().find(|((map, ..), _)| *map == self.power_map())?.1.scale;
        let layers = layers_of(&source, self.power_map());
        shown.into_iter().map(|i| &self.board.layers[i]).find_map(|board_layer| {
            let of_row = layers.iter().filter(|layer| layer.row == board_layer.stackup_row);
            let value = of_row.filter_map(|layer| layer.at(at)).next()?;
            Some(format!("{} {} on {}", scale.text(value * scale.factor), scale.unit, board_layer.name))
        })
    }

    /// The vias of the result in the colour of how they stand with their limit. Seen from the side, each part between two
    /// layers has its own. Where contacts join them, the current isn't known.
    pub(crate) fn via_paints(&self, ui: &egui::Ui) -> BTreeMap<usize, ViaPaint> {
        let spans = self.board.stackup.z_spans_from_bottom();
        let paint = |via: &ViaResult| {
            let color = |current_a: f64| load_tone(current_a.abs() / via.limit_a).in_ui(ui);
            let drill = via.drill?;
            let [top, bottom] = rows_reached(&self.board, &self.board.drills[drill])?;
            let mut rows: Vec<usize> = self.board.layers.iter().map(|layer| layer.stackup_row).collect();
            rows.retain(|row| (top..=bottom).contains(row));
            rows.sort_unstable();
            rows.dedup();
            let last = rows.len() - 2;
            let part = |(index, rows): (usize, &[usize])| {
                let [upper, lower] = [spans[rows[0]], spans[rows[1]]];
                let middle = |(low, high): (f64, f64)| 0.5 * (low + high);
                let z_m = [
                    if index == last { lower.0 } else { middle(lower) },
                    if index == 0 { upper.1 } else { middle(upper) },
                ];
                let stretch = via.stretches.iter().find(|stretch| stretch.rows == rows);
                let color = stretch.map_or(UNKNOWN, |stretch| color(stretch.current_a));
                let [r, g, b, _] = color.to_array().map(|c| f32::from(c) / 255.0);
                BarrelPart { z_m, color: [r, g, b] }
            };
            let parts = rows.windows(2).enumerate().map(part).collect();
            let ring = if via.is_joined() { UNKNOWN } else { color(via.current_a) };
            Some((drill, ViaPaint { color: ring, parts }))
        };
        self.power.solved.iter().flat_map(|solved| &solved.results.vias).filter_map(paint).collect()
    }

    /// What DC Power draws over the board, what a click does there, and the text for the pointer.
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
        let map = self.power_map();
        let is_mesh = pictured.is_some() && map.is_mesh();
        let mesh = if is_mesh { self.draw_mesh(frame, colors, resistors.as_ref()) } else { ShownMesh::default() };
        self.draw_power_marks(painter, colors, view);
        self.power.shows_resistors = mesh.is_close;
        if let Some(pictured) = pictured {
            let area = frame.response.rect;
            let mut top = area.top() + 10.0 + if view.is_3d { AXES_PX } else { 0.0 };
            let front = self.front_mesh_row(view).filter(|_| is_mesh).map(|row| self.cell_colors(ui, row));
            // Once the resistors are there, the colours of the scale are about them
            match (resistors.filter(|_| mesh.has_resistors), &front) {
                (Some(scale), _) => top = draw_color_bar(ui, painter, area, top, "Resistors", &scale, scale_color),
                (None, None) => _ = draw_color_bar(ui, painter, area, top, map.title(), &pictured.scale, scale_color),
                (None, Some(cells)) if map == PowerMap::HeatMesh => {
                    top = draw_color_bar(ui, painter, area, top, map.title(), &pictured.scale, |at| cells.at(at));
                }
                _ => {}
            }
            if let Some(cells) = front {
                let joined = (CellColors::joined(ui), "One node");
                let kinds = [(cells.at(1.0), "Copper"), (cells.at(0.25), "Partly copper"), joined];
                draw_legend(ui, painter, area, top, if map == PowerMap::Mesh { &kinds } else { &kinds[2..] });
            }
        }

        let part = mesh.pointed_at;
        if is_clicked {
            match part {
                Some(part) => self.power.select_part(part),
                // There, nothing is put on the board
                None if map.is_mesh() => self.power.selected_part = None,
                None => self.click_on_power_board(),
            }
        }
        match part {
            Some(part) => self.mesh_part_text(part),
            None if map.is_mesh() => self.power_map_value(),
            None => self.power_hint(),
        }
    }

    /// Where something is put on the board, how large its ring is, and what it says.
    pub(super) fn marked_ends(&self) -> Vec<(&End, f32, String)> {
        let power = &self.power;
        if power.task == Task::Path {
            let ends = power.ends.iter().zip(["In", "Out"]);
            return ends.filter_map(|(end, name)| Some((end.as_ref()?, 6.0, name.to_owned()))).collect();
        }
        let circuit = &power.circuit;
        let mut marks = Vec::new();
        for (row, pins, backs) in circuit.rows() {
            let text = match row {
                Row::Supply(index) => format!("{} V", circuit.supplies[index].volts),
                Row::Load(index) => milli(circuit.loads[index].amps, "A"),
            };
            let is_selected = circuit.selected == Some(row);
            let size = |large: f32, small: f32| if is_selected { large } else { small };
            // Only the first one of each side says what it is
            for (index, back) in backs.iter().enumerate().filter(|_| circuit.has_return) {
                let text = if is_selected && index == 0 { RETURN } else { "" };
                marks.push((back, size(6.0, 3.0), text.to_owned()));
            }
            marks.extend(pins.iter().skip(1).map(|pin| (pin, size(6.0, 3.0), String::new())));
            marks.extend(pins.first().map(|first| (first, size(9.0, 6.0), text)));
        }
        marks
    }

    /// What is put on the board, the hottest place, the gaps that the mesh closes, and the selected via.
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
            if !text.is_empty() {
                labels.push((at + vec2(0.0, label_away), text));
            }
        };
        if let Some(solved) = self.power.solved.as_ref().filter(|_| matches!(self.power_map(), PowerMap::Temperature | PowerMap::HeatMesh))
            && let Some(heat) = &solved.results.heat
            && let Some(at) = on_screen(heat.hottest.position_m, heat.hottest.row)
        {
            let text = format!("Hottest: {:.1} °C", heat.hottest.celsius);
            // Below, as those of the ends are above
            mark(at, 5.0, 16.0, text);
        }
        for (end, radius, text) in self.marked_ends() {
            if let Some(at) = on_screen(end.position_m, end.row) {
                // Below, as it is often right beside the pad that it belongs to
                let side = if text == RETURN { 1.0 } else { -1.0 };
                mark(at, radius, side * (radius + 11.0), text);
            }
        }
        if self.power_map() == PowerMap::Mesh
            && let Some(Ok(made)) = self.power.previewed_mesh(&self.board)
        {
            for gap in &made.mesh.gaps {
                if let Some(at) = on_screen(gap.position_m, gap.row) {
                    let radius = (0.5 * gap.length_m * view.pixels_per_m) as f32 + 5.0;
                    // From far away, the ring is enough among all the others
                    let text = if radius > 12.0 { "Gap" } else { "" };
                    mark(at, radius, radius + 11.0, text.to_owned());
                }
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

/// Of what explains the colours, in the upper right corner.
const PLATE_WIDTH: f32 = 116.0;

/// What the colours of a map stand for, below `top`. Returns where there is room again.
fn draw_color_bar(
    ui: &egui::Ui,
    painter: &Painter,
    area: Rect,
    top: f32,
    title: &str,
    scale: &Scale,
    color: impl Fn(f32) -> Color32,
) -> f32 {
    const BAR: Vec2 = vec2(14.0, 120.0);
    const PLATE: Vec2 = vec2(PLATE_WIDTH, 160.0);
    const STEPS: usize = 32;
    let vp = ViewportPalette::of_ui(ui);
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
    plate.bottom() + 6.0
}

/// What the colours of the cells stand for, below `top` at the right.
fn draw_legend(ui: &egui::Ui, painter: &Painter, area: Rect, top: f32, kinds: &[(Color32, &str)]) {
    const LINE: f32 = 18.0;
    let vp = ViewportPalette::of_ui(ui);
    let size = vec2(PLATE_WIDTH, 10.0 + LINE * kinds.len() as f32);
    let plate = Rect::from_min_size(pos2(area.right() - size.x - 10.0, top), size);
    painter.rect_filled(plate, 6.0, vp.plate);
    painter.rect_stroke(plate, 6.0, Stroke::new(1.0, vp.plate_border), StrokeKind::Inside);
    for (index, (color, name)) in kinds.iter().enumerate() {
        let middle = plate.min + vec2(15.0, 5.0 + (index as f32 + 0.5) * LINE);
        let cell = Rect::from_center_size(middle, vec2(11.0, 11.0));
        painter.rect_filled(cell, 0.0, *color);
        painter.rect_stroke(cell, 0.0, Stroke::new(1.0, vp.colorbar_frame), StrokeKind::Outside);
        painter.text(middle + vec2(12.0, 0.0), Align2::LEFT_CENTER, name, FontId::proportional(11.0), vp.text);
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
        // A board that is as warm as the air is all in the lowest colour, and 30 K are the whole scale
        let warm = |rise: f32| temperature_scale(&[layer(&[25.0, 25.0 + rise, f32::NAN, 25.0])], 25.0);
        assert_eq!((warm(0.2).range, warm(30.0).range), ([25.0, 35.0], [25.0, 55.0]));
        let current = scale_of(&[layer(&[0.0, 1e3, 1e8, 1e7])], PowerMap::Current);
        assert_eq!(current.unit, "A/mm²");
        assert!((current.range[1] - 100.0).abs() < 1e-3 && (current.position(1e7) - 0.5).abs() < 1e-5, "{current:?}");
        assert!((current.value_at(0.5) - 10.0).abs() < 1e-3);
        let flat = scale_of(&[layer(&[25.0; 4])], PowerMap::Temperature);
        assert!(flat.position(25.0).is_finite(), "a cold board has one temperature");
    }
}
