//! The Mesh tab: the resistors that the current or the heat is solved in, over the board when it is close enough to see them,
//! and what there is to know about the one that is selected.
//!
//! @design(board_power)

use std::collections::HashSet;

use board_power::{Grid, HeatLayer, JoinedBy, LayerMap, PowerResults, Resistor, Side};
use egui::{Painter, Pos2, Rect, Shape, Stroke, Vec2, pos2};
use visualiser_ui::ui::{self, Tone};

use super::{
    SolvedPower,
    map::{AXES_PX, Scale, Shown, scale_color, temperature_at},
    mesh_key, milli, view_around,
};
use crate::{BOARD_MIN_WIDTH, BoardTab, InspectorLeftTab, PcbImportPage, board_canvas::BoardView, draw::BoardColors};

/// How large a cell has to be on the screen to show its resistors (pixels).
const SHOWN_FROM_PX: f64 = 10.0;
/// And to draw them as in a circuit diagram.
const ZIGZAG_FROM_PX: f64 = 34.0;

/// Copper with fewer cells across is narrow.
const NARROW_CELLS: f64 = 3.0;

/// The cells are looked through in blocks of this many, to skip those that aren't on the screen.
const BLOCK: usize = 16;

/// The two that the power is solved in, one after the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Network {
    Current,
    Heat,
}

/// A layer of one of the networks.
#[derive(Clone, Copy)]
pub(super) enum NetLayer<'a> {
    /// One net on it.
    Current(&'a LayerMap),
    Heat {
        layer: &'a HeatLayer,
        /// If it is solved: of its nodes, and of those of the layer below.
        celsius: Option<&'a [f32]>,
        below: Option<&'a [f32]>,
    },
}

/// From a node to another one. What flows is a current (A) or heat (W), and is positive towards the other one.
struct Link {
    to: usize,
    resistance: f64,
    flow: Option<f64>,
}

impl<'a> NetLayer<'a> {
    fn row(&self) -> usize {
        match self {
            Self::Current(layer) => layer.row,
            Self::Heat { layer, .. } => layer.row,
        }
    }

    fn grid(&self) -> &'a Grid {
        match self {
            Self::Current(layer) => &layer.sheet.grid,
            Self::Heat { layer, .. } => &layer.sheet.grid,
        }
    }

    fn is_node(&self, node: usize) -> bool {
        match self {
            Self::Current(layer) => layer.sheet.voltage_v.get(node).is_some_and(|volts| volts.is_finite()),
            Self::Heat { layer, .. } => layer.sheet.is_there.get(node).is_some_and(|&is| is),
        }
    }

    /// Whether the node is one with others, as they are in a pad or a via.
    fn is_joined(&self, node: usize) -> bool {
        match self {
            Self::Current(layer) => layer.sheet.joined_by(node).is_some(),
            Self::Heat { layer, .. } => layer.sheet.joined_by(node).is_some(),
        }
    }

    /// To the next node in x or in y, or for the heat to the one below.
    fn link(&self, node: usize, way: Way) -> Option<Link> {
        let to = node + [1, self.grid().nx, 0][way as usize];
        match *self {
            Self::Current(layer) => {
                let of = layer.sheet.resistors.get(way as usize)?;
                let resistance = of.resistance_ohm.get(node).copied().filter(|r| r.is_finite())?;
                Some(Link { to, resistance: resistance.into(), flow: Some(of.current_a[node].into()) })
            }
            Self::Heat { layer, celsius, below } => {
                let resistance = layer.sheet.resistance_k_w[way as usize].get(node).copied().filter(|r| r.is_finite())?;
                let there = if way == Way::Down { below } else { celsius };
                let fall = celsius.zip(there).map(|(here, there)| f64::from(here[node]) - f64::from(there[to]));
                Some(Link { to, resistance: resistance.into(), flow: fall.map(|fall| fall / f64::from(resistance)) })
            }
        }
    }

    /// How wide to draw a resistor, from 0 to 1.
    fn weight(&self, node: usize, is_y: bool) -> f32 {
        match self {
            Self::Current(layer) => f32::from(layer.sheet.resistors[usize::from(is_y)].covered[node]) / 255.0,
            Self::Heat { .. } => 0.5,
        }
    }
}

/// From a node to one of those after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    X,
    Y,
    Down,
}

impl Way {
    fn along(is_y: bool) -> Self {
        if is_y { Self::Y } else { Self::X }
    }
}

/// What flows in all resistors along a layer, if it is solved.
pub(super) fn flows(layer: &NetLayer<'_>) -> Vec<f32> {
    let nodes = 0..layer.grid().nodes();
    let ways = nodes.flat_map(|node| [(node, Way::X), (node, Way::Y)]);
    ways.filter_map(|(node, way)| Some(layer.link(node, way)?.flow? as f32)).collect()
}

/// How well each cell of the heat network conducts to the next one (W/K). NaN where there is nothing.
pub(super) fn conductances(layer: &HeatLayer) -> Vec<f32> {
    let [x, y, _] = &layer.sheet.resistance_k_w;
    let of = |(node, &is_there): (usize, &bool)| {
        // The last one of a row has only one before it
        let before = node.checked_sub(1).map(|before| x[before]);
        let sides = [Some(x[node]), Some(y[node]), before];
        let resistance = sides.into_iter().flatten().find(|resistance| resistance.is_finite());
        if is_there { resistance.map_or(0.0, |resistance| 1.0 / resistance) } else { f32::NAN }
    };
    layer.sheet.is_there.iter().enumerate().map(of).collect()
}

/// A part of the network that can be selected. `layer` is an index into [`Shown::network_layers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MeshPart {
    Cell { layer: usize, node: usize },
    Resistor { layer: usize, node: usize, is_y: bool },
}

impl MeshPart {
    fn layer(self) -> usize {
        match self {
            Self::Cell { layer, .. } | Self::Resistor { layer, .. } => layer,
        }
    }

    /// Another mesh may not have it.
    fn is_in(self, layers: &[NetLayer<'_>]) -> bool {
        let Some(layer) = layers.get(self.layer()) else { return false };
        match self {
            Self::Cell { node, .. } => layer.is_node(node),
            Self::Resistor { node, is_y, .. } => layer.link(node, Way::along(is_y)).is_some(),
        }
    }
}

/// The parts on the screen, to pick one from.
#[derive(Default)]
pub(super) struct ShownMesh {
    parts: Vec<(MeshPart, [Pos2; 2])>,
    cell_px: f32,
}

impl ShownMesh {
    pub(super) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The closest one, if it isn't further away than its cell is wide. A cell is only its middle.
    pub(super) fn at(&self, pointer: Pos2) -> Option<MeshPart> {
        let distance = |&(part, [a, b]): &(MeshPart, [Pos2; 2])| match part {
            MeshPart::Cell { .. } => {
                let distance = a.distance(pointer);
                // Before the resistors that begin there
                if distance < 0.2 * self.cell_px { distance - self.cell_px } else { f32::INFINITY }
            }
            MeshPart::Resistor { .. } => {
                let along = b - a;
                let t = ((pointer - a).dot(along) / along.length_sq().max(1e-6)).clamp(0.0, 1.0);
                (a + t * along).distance(pointer)
            }
        };
        let near = self.parts.iter().map(|part| (distance(part), part.0));
        near.min_by(|a, b| a.0.total_cmp(&b.0)).filter(|(d, _)| *d < 0.5 * self.cell_px).map(|(_, part)| part)
    }
}

/// Lines from `a` to `b` as the symbol of a resistor.
fn zigzag(a: Pos2, b: Pos2) -> Vec<Pos2> {
    let along = b - a;
    let side = 0.09 * Vec2::new(-along.y, along.x);
    let turns = (0..6).map(|i| a + (0.275 + 0.09 * i as f32) * along + if i % 2 == 0 { side } else { -side });
    [a, a + 0.23 * along].into_iter().chain(turns).chain([a + 0.77 * along, b]).collect()
}

/// `(0.10, 2.35) mm`
fn place(grid: &Grid, node: usize) -> String {
    let [x, y] = grid.position(node).map(|x| 1e3 * x);
    format!("({x:.2}, {y:.2}) mm")
}

/// Which way along an axis something flows that is positive or negative.
fn direction(is_y: bool, flow: f64) -> &'static str {
    match (is_y, flow >= 0.0) {
        (false, true) => "to the right",
        (false, false) => "to the left",
        (true, true) => "up",
        (true, false) => "down",
    }
}

impl PcbImportPage {
    /// The nodes and resistors on the screen, coloured by what flows in them if it is known. There are none if the view isn't
    /// close enough. Seen from above, only the upper one of those behind each other.
    pub(super) fn draw_mesh(&self, painter: &Painter, colors: &BoardColors, view: &BoardView, scale: Option<&Scale>) -> ShownMesh {
        let layers = self.shown_network().map_or_else(Vec::new, |shown| shown.network_layers());
        let Some(cell_px) = layers.first().map(|layer| layer.grid().cell_m * view.pixels_per_m) else { return ShownMesh::default() };
        if cell_px < SHOWN_FROM_PX {
            return ShownMesh::default();
        }
        let spans = self.board.stackup.z_spans_from_bottom();
        let mut shown = ShownMesh { parts: Vec::new(), cell_px: cell_px as f32 };
        let mut taken: HashSet<(usize, Option<bool>)> = HashSet::new();
        let mut is_free = |key| view.is_3d || taken.insert(key);
        let mut area = painter.clip_rect();
        let axes = Rect::from_min_max(pos2(area.right() - AXES_PX, area.top()), pos2(area.right(), area.top() + AXES_PX));
        if view.is_3d {
            // Above the line of text there
            area.max.y -= 22.0;
        }
        let painter = &painter.with_clip_rect(area);
        for board_layer in self.canvas.layers_from_front() {
            let row = self.board.layers[board_layer].stackup_row;
            let z = spans[row].1;
            for (index, layer) in layers.iter().enumerate().filter(|(_, layer)| layer.row() == row) {
                let at = |node: usize| {
                    let [x, y] = layer.grid().position(node);
                    view.project([x, y, z])
                };
                for node in nodes_near(layer.grid(), |p, reach_m| {
                    let near = view.project([p[0], p[1], z]);
                    // In 3D the closest ones are larger than those in the middle
                    near.is_some_and(|at| area.expand((3.0 * reach_m * view.pixels_per_m) as f32).contains(at))
                }) {
                    if !layer.is_node(node) {
                        continue;
                    }
                    let Some(from) = at(node) else { continue };
                    if !area.expand(shown.cell_px).contains(from) || view.is_3d && axes.contains(from) {
                        continue;
                    }
                    if is_free((node, None)) {
                        shown.parts.push((MeshPart::Cell { layer: index, node }, [from; 2]));
                    }
                    for is_y in [false, true] {
                        let Some(link) = layer.link(node, Way::along(is_y)) else { continue };
                        if is_free((node, Some(is_y)))
                            && let Some(to) = at(link.to)
                        {
                            shown.parts.push((MeshPart::Resistor { layer: index, node, is_y }, [from, to]));
                        }
                    }
                }
            }
        }

        let widest = (0.3 * shown.cell_px).min(6.0);
        for &(part, [a, b]) in &shown.parts {
            let MeshPart::Resistor { layer, node, is_y } = part else { continue };
            let flow = layers[layer].link(node, Way::along(is_y)).and_then(|link| link.flow);
            let color = scale.zip(flow).map(|(scale, flow)| scale_color(scale.position(flow.abs() as f32)));
            let color = color.unwrap_or(colors.text_muted);
            if cell_px >= ZIGZAG_FROM_PX {
                painter.add(Shape::line(zigzag(a, b), Stroke::new(2.0, color)));
            } else {
                let width = 1.0 + (widest - 1.0) * layers[layer].weight(node, is_y);
                painter.line_segment([a, b], Stroke::new(width, color));
            }
        }
        for &(part, [at, _]) in &shown.parts {
            let MeshPart::Cell { layer, node } = part else { continue };
            if layers[layer].is_joined(node) {
                painter.circle_filled(at, 0.28 * shown.cell_px.min(40.0), colors.measure);
            } else {
                painter.circle_filled(at, 0.1 * shown.cell_px.min(30.0), colors.text);
            }
        }
        if let Some(part) = self.power.selected_part
            && let Some(&(_, [a, b])) = shown.parts.iter().find(|(other, _)| *other == part)
        {
            let around = 0.4 * a.distance(b) + 8.0;
            painter.circle_stroke(a + 0.5 * (b - a), around, Stroke::new(4.0, colors.canvas));
            painter.circle_stroke(a + 0.5 * (b - a), around, Stroke::new(2.0, colors.hover));
        }
        shown
    }

    /// In a few words, for the pointer.
    pub(super) fn mesh_part_text(&self, part: MeshPart) -> Option<String> {
        let shown = self.shown_network()?;
        let on = layer_name(&shown, part);
        let layer = *shown.network_layers().get(part.layer())?;
        let [resistance, flow] = units(&layer);
        Some(match part {
            MeshPart::Cell { .. } if shown.solved.is_none() => format!("Node on {on}"),
            MeshPart::Cell { node, .. } => match layer {
                NetLayer::Current(layer) => format!("{} on {on}", milli(layer.sheet.voltage_v[node].into(), "V")),
                NetLayer::Heat { celsius, .. } => format!("{:.2} °C on {on}", celsius?[node]),
            },
            MeshPart::Resistor { node, is_y, .. } => {
                let link = layer.link(node, Way::along(is_y))?;
                let flow = link.flow.filter(|_| shown.solved.is_some()).map(|amount| format!(" · {}", milli(amount.abs(), flow)));
                format!("{}{} on {on}", milli(link.resistance, resistance), flow.unwrap_or_default())
            }
        })
    }

    /// Whether the cells of a result are those of what is chosen now.
    pub(super) fn is_mesh_of_now(&self, solved: &SolvedPower) -> bool {
        solved.board.stackup == self.board.stackup && self.power.mesh_config() == Some(mesh_key(&solved.config))
    }

    /// The board with the network that is chosen, its size, the gaps that it closes, and all about the part of it that is
    /// selected.
    pub(crate) fn power_mesh_ui(&mut self, ui: &mut egui::Ui) {
        const DETAILS_MIN_WIDTH: f32 = 290.0;
        ui::Split::left("pcb_power_mesh:layers")
            .default_size(250.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH + DETAILS_MIN_WIDTH)
            .show(ui, |ui| {
                self.board_tabs_ui(ui, &[InspectorLeftTab::Layers, InspectorLeftTab::Search]);
            });
        self.follow_mesh(ui.ctx());
        let mut focus = None;
        ui::Split::right("pcb_power_mesh:details")
            .default_size(330.0)
            .min_size(DETAILS_MIN_WIDTH)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_power_mesh:details_scroll", |ui| {
                    ui::panel(ui, "Network", |ui| self.mesh_size_ui(ui));
                    self.mesh_part_ui(ui);
                    if self.power.network == Network::Current {
                        ui::panel(ui, "Closed Gaps", |ui| focus = self.gaps_ui(ui));
                    }
                });
            });
        if let Some(at) = focus {
            self.canvas.focus = Some(view_around(at));
        }
        ui::main_area(ui, |ui| self.board_canvas_ui(ui, BoardTab::PowerMesh));
    }

    fn mesh_size_ui(&self, ui: &mut egui::Ui) {
        let Some(shown) = self.shown_network() else {
            let why = match self.power.previewed_mesh(&self.board) {
                Some(Err(why)) => why,
                _ if self.power.mesh.running.is_some() => "Splitting the board into cells…",
                _ => "Pick a pad on the Viewer tab first",
            };
            ui.weak(why);
            return;
        };
        let layers = shown.network_layers();
        let Some(grid) = layers.first().map(NetLayer::grid) else { return };
        let [nodes, resistors] = shown.network_size;
        let mut rows = vec![
            ("Cell width", format!("{:.0} µm", 1e6 * grid.cell_m)),
            ("Grid", format!("{} × {}", grid.nx, grid.ny)),
            ("Layers", layers.iter().map(NetLayer::row).collect::<HashSet<_>>().len().to_string()),
            ("Nodes", nodes.to_string()),
            ("Resistors", resistors.to_string()),
        ];
        let narrow = shown.solved.filter(|_| self.power.network == Network::Current).map(|solved| solved.narrow_share);
        rows.extend(narrow.map(|share| ("In narrow copper", format!("{:.0} % of the power", 100.0 * share))));
        ui::info_grid(ui, "pcb_power:mesh", rows);
        if narrow.is_some() {
            ui.weak(format!(
                "Copper is narrow if it has fewer than {NARROW_CELLS:.0} cells across. The more of the power is lost there, \
                 the more a corner can be off."
            ));
        }
        if shown.solved.is_none() {
            ui.weak("Nothing is solved in it yet. Calculate on the Viewer tab to see what flows.");
        }
    }

    /// Where the view should go.
    fn gaps_ui(&self, ui: &mut egui::Ui) -> Option<[f64; 2]> {
        let made = match self.power.previewed_mesh(&self.board) {
            Some(Ok(made)) => made,
            Some(Err(_)) => return None,
            None => {
                if self.power.mesh.running.is_some() {
                    ui.spinner();
                }
                return None;
            }
        };
        if made.mesh.gaps.is_empty() {
            ui::tone_label(ui, Tone::Pass, "None");
            return None;
        }
        ui.weak("Within a net, these are too narrow for the cells, so current crosses them in the result but not on the board.");
        let mut focus = None;
        for gap in &made.mesh.gaps {
            let layer = made.board.layer_by_row(gap.row).map_or("the board", |layer| layer.name.as_str());
            let [x, y] = gap.position_m.map(|x| 1e3 * x);
            let text = format!("{:.1} mm of {} on {layer}, at {x:.2}, {y:.2}", 1e3 * gap.length_m, gap.net);
            if ui.add(egui::Button::selectable(false, text).wrap()).on_hover_text("Show it on the board").clicked() {
                focus = Some(gap.position_m);
            }
        }
        focus
    }

    fn mesh_part_ui(&self, ui: &mut egui::Ui) {
        let shown = self.shown_network();
        let layers = shown.as_ref().map_or_else(Vec::new, Shown::network_layers);
        let part = self.power.selected_part.zip(shown.as_ref()).filter(|(part, _)| part.is_in(&layers));
        let Some((part, shown)) = part else {
            ui::panel(ui, "Selected", |ui| ui.weak("Zoom in until the resistors show, then click one of them or a node."));
            return;
        };
        let title = if matches!(part, MeshPart::Cell { .. }) { "Node" } else { "Resistor" };
        let rows = match layers[part.layer()] {
            NetLayer::Current(layer) => current_part_rows(shown, layer, part),
            layer @ NetLayer::Heat { .. } => heat_part_rows(&layer, part),
        };
        ui::panel(ui, &format!("{title} on {}", layer_name(shown, part)), |ui| ui::info_grid(ui, "pcb_power:mesh_part", rows));
    }
}

/// Of a resistance, and of what flows through it.
fn units(layer: &NetLayer<'_>) -> [&'static str; 2] {
    match layer {
        NetLayer::Current(_) => ["Ω", "A"],
        NetLayer::Heat { .. } => ["K/W", "W"],
    }
}

fn layer_name<'a>(shown: &Shown<'a>, part: MeshPart) -> &'a str {
    let row = shown.network_layers().get(part.layer()).map(NetLayer::row);
    row.and_then(|row| shown.board.layer_by_row(row)).map_or("the board", |layer| layer.name.as_str())
}

/// What flows to each side of a node, or the resistors there if nothing is solved.
fn side_rows(layer: &NetLayer<'_>, node: usize, is_solved: bool) -> Vec<(&'static str, String)> {
    let nx = layer.grid().nx;
    let sides = [
        ("Right", Some(node), Way::X, 1.0),
        ("Left", (!node.is_multiple_of(nx)).then(|| node - 1), Way::X, -1.0),
        ("Up", Some(node), Way::Y, 1.0),
        ("Down", node.checked_sub(nx), Way::Y, -1.0),
        ("Through the board", Some(node), Way::Down, 1.0),
    ];
    let [resistance, unit] = units(layer);
    let text = |link: Link, sign: f64| match link.flow.filter(|_| is_solved) {
        Some(flow) => format!("{} {}", milli(flow.abs(), unit), if sign * flow >= 0.0 { "out" } else { "in" }),
        None => milli(link.resistance, resistance),
    };
    sides.into_iter().filter_map(|(side, of, way, sign)| Some((side, text(layer.link(of?, way)?, sign)))).collect()
}

fn current_part_rows(shown: &Shown<'_>, layer: &LayerMap, part: MeshPart) -> Vec<(&'static str, String)> {
    let results = shown.solved.map(|solved| &solved.results);
    let grid = &layer.sheet.grid;
    let celsius = |at: [f64; 2]| {
        let celsius = results.and_then(|results| temperature_at(results, layer.row, at));
        celsius.map(|celsius| ("Temperature", format!("{celsius:.1} °C")))
    };
    let mut rows = Vec::new();
    match part {
        MeshPart::Resistor { node, is_y, .. } => {
            let Some(resistor) = layer.sheet.resistor(node, is_y) else { return rows };
            let Resistor { nodes: [from, to], current_a, .. } = resistor;
            rows.push(("From", place(grid, from)));
            rows.push(("To", place(grid, to)));
            rows.push(("Resistance", milli(resistor.resistance_ohm, "Ω")));
            if results.is_some() {
                rows.push(("Current", format!("{} {}", milli(current_a.abs(), "A"), direction(is_y, current_a))));
                rows.push(("Voltage across", milli(resistor.drop_v().abs(), "V")));
                rows.push(("Power lost", milli(resistor.power_w(), "W")));
            }
            let [a, b] = [from, to].map(|node| grid.position(node));
            rows.extend(celsius([0, 1].map(|k| 0.5 * (a[k] + b[k]))));
            rows.push(("Copper", format!("{:.0} % of the side", 100.0 * resistor.covered)));
            let cells = resistor.width_m / grid.cell_m;
            rows.push(("Copper across", format!("{:.2} mm, {cells:.1} cells", 1e3 * resistor.width_m)));
        }
        MeshPart::Cell { node, .. } => {
            rows.push(("At", place(grid, node)));
            if results.is_some() {
                rows.push(("Voltage", milli(layer.sheet.voltage_v[node].into(), "V")));
            }
            rows.extend(celsius(grid.position(node)));
            if let Some(joined) = layer.sheet.joined_by(node) {
                let of = match joined {
                    JoinedBy::Port(id, side) => {
                        let of = results.map(|results| results.ports[id.index()].label.as_str());
                        let what = if side == Side::Plus { "the pins of" } else { "the return of" };
                        format!("{what} {}", of.unwrap_or("a supply or load"))
                    }
                    JoinedBy::Resistor(_) => "the pad of a part".to_owned(),
                    JoinedBy::Barrel(_) => "a via".to_owned(),
                };
                rows.push(("One node with", of));
            }
            rows.extend(side_rows(&NetLayer::Current(layer), node, results.is_some()));
        }
    }
    rows
}

fn heat_part_rows(layer: &NetLayer<'_>, part: MeshPart) -> Vec<(&'static str, String)> {
    let NetLayer::Heat { celsius, .. } = *layer else { return Vec::new() };
    let grid = layer.grid();
    let mut rows = Vec::new();
    match part {
        MeshPart::Resistor { node, is_y, .. } => {
            let Some(link) = layer.link(node, Way::along(is_y)) else { return rows };
            rows.push(("From", place(grid, node)));
            rows.push(("To", place(grid, link.to)));
            rows.push(("Resistance", milli(link.resistance, "K/W")));
            if let Some(flow) = link.flow {
                rows.push(("Heat", format!("{} {}", milli(flow.abs(), "W"), direction(is_y, flow))));
                rows.push(("Cooler by", milli((flow * link.resistance).abs(), "K")));
            }
        }
        MeshPart::Cell { node, .. } => {
            rows.push(("At", place(grid, node)));
            rows.extend(celsius.map(|celsius| ("Temperature", format!("{:.2} °C", celsius[node]))));
            if layer.is_joined(node) {
                rows.push(("One node with", "a via".to_owned()));
            }
            rows.extend(side_rows(layer, node, celsius.is_some()));
        }
    }
    rows
}

pub(super) fn narrow_share(results: &PowerResults) -> f64 {
    results.narrow_share(NARROW_CELLS)
}

/// The nodes in all blocks that `is_near` lets through. It gets the middle of the block, and how far it reaches from there
/// (metres).
fn nodes_near<F: Fn([f64; 2], f64) -> bool>(grid: &Grid, is_near: F) -> impl Iterator<Item = usize> + use<F> {
    let Grid { nx, ny, cell_m, .. } = *grid;
    let half = 0.5 * BLOCK as f64 * cell_m;
    let blocks = (0..ny.div_ceil(BLOCK)).flat_map(|j| (0..nx.div_ceil(BLOCK)).map(move |i| [i * BLOCK, j * BLOCK]));
    let near: Vec<[usize; 2]> = blocks
        .filter(|&[i, j]| {
            let low = grid.position(j * nx + i);
            is_near(low.map(|x| x + half), half * std::f64::consts::SQRT_2)
        })
        .collect();
    near.into_iter().flat_map(move |[i, j]| {
        (j..(j + BLOCK).min(ny)).flat_map(move |j| (i..(i + BLOCK).min(nx)).map(move |i| j * nx + i))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_is_picked_only_near_its_middle() {
        let node = MeshPart::Cell { layer: 0, node: 0 };
        let right = MeshPart::Resistor { layer: 0, node: 0, is_y: false };
        let [a, b] = [Pos2::new(0.0, 0.0), Pos2::new(20.0, 0.0)];
        let shown = ShownMesh { parts: vec![(node, [a; 2]), (right, [a, b])], cell_px: 20.0 };
        assert_eq!(shown.at(Pos2::new(2.0, 1.0)), Some(node));
        assert_eq!(shown.at(Pos2::new(9.0, 3.0)), Some(right));
        assert_eq!(shown.at(Pos2::new(9.0, 14.0)), None);
    }
}
