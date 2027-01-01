//! The resistors that the copper was solved as, over the board when it is close enough to see them, and what there is to
//! know about the one that is selected.
//!
//! @design(board_power)

use std::collections::HashSet;

use board_power::{JoinedBy, LayerMap, PowerResults, Resistor, Side};
use egui::{Painter, Pos2, Rect, Shape, Stroke, Vec2, pos2};
use visualiser_ui::ui::{self, Tone};

use super::{
    SolvedPower,
    map::{AXES_PX, PowerMap, Scale, Shown, scale_color, temperature_at},
    mesh_key, milli, view_around,
};
use crate::{PcbImportPage, board_canvas::BoardView, draw::BoardColors};

/// How large a cell has to be on the screen to show its resistors (pixels).
const SHOWN_FROM_PX: f64 = 10.0;
/// And to draw them as in a circuit diagram.
const ZIGZAG_FROM_PX: f64 = 34.0;

/// Copper with fewer cells across is narrow.
const NARROW_CELLS: f64 = 3.0;

/// The cells are looked through in blocks of this many, to skip those that aren't on the screen.
const BLOCK: usize = 16;

/// A part of the network that can be selected. `layer` is an index into [`PowerResults::layers`].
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
    fn is_in(self, layers: &[LayerMap]) -> bool {
        let Some(layer) = layers.get(self.layer()) else { return false };
        match self {
            Self::Cell { node, .. } => layer.sheet.voltage_v.get(node).is_some_and(|volts| volts.is_finite()),
            Self::Resistor { node, is_y, .. } => layer.sheet.resistor(node, is_y).is_some(),
        }
    }

    /// The nodes that it is between, or its own twice.
    fn nodes(self, layers: &[LayerMap]) -> [usize; 2] {
        match self {
            Self::Cell { node, .. } => [node; 2],
            Self::Resistor { layer, node, is_y } => [node, node + if is_y { layers[layer].sheet.grid.nx } else { 1 }],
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
fn place(layer: &LayerMap, node: usize) -> String {
    let [x, y] = layer.sheet.grid.position(node).map(|x| 1e3 * x);
    format!("({x:.2}, {y:.2}) mm")
}

/// Which way along an axis a positive current goes, and a negative one.
fn direction(is_y: bool, current_a: f64) -> &'static str {
    match (is_y, current_a >= 0.0) {
        (false, true) => "to the right",
        (false, false) => "to the left",
        (true, true) => "up",
        (true, false) => "down",
    }
}

impl PcbImportPage {
    /// The nodes and resistors on the screen, coloured by their current if it is known, if the view is close enough. Seen from above, only
    /// the upper one of those behind each other.
    pub(super) fn draw_mesh(&self, painter: &Painter, colors: &BoardColors, view: &BoardView, scale: Option<&Scale>) -> ShownMesh {
        let Some(Shown { layers, .. }) = self.shown_mesh() else { return ShownMesh::default() };
        let Some(cell_px) = layers.first().map(|layer| layer.sheet.grid.cell_m * view.pixels_per_m) else { return ShownMesh::default() };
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
            for (index, layer) in layers.iter().enumerate().filter(|(_, layer)| layer.row == row) {
                let at = |node: usize| {
                    let [x, y] = layer.sheet.grid.position(node);
                    view.project([x, y, z])
                };
                for node in nodes_near(layer, |p, reach_m| {
                    let near = view.project([p[0], p[1], z]);
                    // In 3D the closest ones are larger than those in the middle
                    near.is_some_and(|at| area.expand((3.0 * reach_m * view.pixels_per_m) as f32).contains(at))
                }) {
                    if layer.sheet.voltage_v[node].is_nan() {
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
                        if !layer.sheet.resistors[usize::from(is_y)].resistance_ohm[node].is_finite() || !is_free((node, Some(is_y))) {
                            continue;
                        }
                        if let Some(to) = at(node + if is_y { layer.sheet.grid.nx } else { 1 }) {
                            shown.parts.push((MeshPart::Resistor { layer: index, node, is_y }, [from, to]));
                        }
                    }
                }
            }
        }

        let widest = (0.3 * shown.cell_px).min(6.0);
        for &(part, [a, b]) in &shown.parts {
            let MeshPart::Resistor { layer, node, is_y } = part else { continue };
            let resistors = &layers[layer].sheet.resistors[usize::from(is_y)];
            let color = scale.map_or(colors.text_muted, |scale| scale_color(scale.position(resistors.current_a[node].abs())));
            if cell_px >= ZIGZAG_FROM_PX {
                painter.add(Shape::line(zigzag(a, b), Stroke::new(2.0, color)));
            } else {
                let width = 1.0 + (widest - 1.0) * f32::from(resistors.covered[node]) / 255.0;
                painter.line_segment([a, b], Stroke::new(width, color));
            }
        }
        for &(part, [at, _]) in &shown.parts {
            let MeshPart::Cell { layer, node } = part else { continue };
            match layers[layer].sheet.joined_by(node) {
                Some(_) => painter.circle_filled(at, 0.28 * shown.cell_px.min(40.0), colors.measure),
                None => painter.circle_filled(at, 0.1 * shown.cell_px.min(30.0), colors.text),
            };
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
        let shown = self.shown_mesh()?;
        let on = layer_name(&shown, part);
        let layer = shown.layers.get(part.layer())?;
        Some(match part {
            MeshPart::Cell { .. } if shown.solved.is_none() => format!("Node on {on}"),
            MeshPart::Cell { node, .. } => format!("{} on {on}", milli(layer.sheet.voltage_v[node].into(), "V")),
            MeshPart::Resistor { node, is_y, .. } => {
                let Resistor { resistance_ohm, current_a, .. } = layer.sheet.resistor(node, is_y)?;
                if shown.solved.is_none() {
                    return Some(format!("{} on {on}", milli(resistance_ohm, "Ω")));
                }
                format!("{} · {} on {on}", milli(resistance_ohm, "Ω"), milli(current_a.abs(), "A"))
            }
        })
    }

    /// Whether the cells of a result are those of what is chosen now.
    pub(super) fn is_mesh_of_now(&self, solved: &SolvedPower) -> bool {
        solved.board.stackup == self.board.stackup && self.power.mesh_config() == Some(mesh_key(&solved.config))
    }

    /// The size of the network, the gaps that it closes, and all about the part of it that is selected.
    pub(super) fn mesh_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut focus = None;
        ui.columns(3, |columns| {
            // Columns stretch their text otherwise
            columns[0].vertical(|ui| {
                ui.strong("Network");
                self.mesh_size_ui(ui);
            });
            columns[1].vertical(|ui| {
                ui.strong("Closed Gaps");
                focus = self.gaps_ui(ui);
            });
            columns[2].vertical(|ui| self.mesh_part_ui(ui));
        });
        if let Some(at) = focus {
            self.power.map = PowerMap::Mesh;
            self.canvas.focus = Some(view_around(at));
        }
    }

    fn mesh_size_ui(&self, ui: &mut egui::Ui) {
        let Some(shown) = self.shown_mesh() else {
            let why = match self.power.previewed_mesh(&self.board) {
                Some(Err(why)) => why,
                _ if self.power.mesh.running.is_some() => "Splitting the copper into cells",
                _ => "Pick a pad first",
            };
            ui.weak(why);
            return;
        };
        let Some(first) = shown.layers.first() else { return };
        let [nodes, resistors] = shown.network_size;
        let mut rows = vec![
            ("Cell width", format!("{:.0} µm", 1e6 * first.sheet.grid.cell_m)),
            ("Nodes", nodes.to_string()),
            ("Resistors", resistors.to_string()),
        ];
        rows.extend(shown.solved.map(|solved| ("In narrow copper", format!("{:.0} % of the power", 100.0 * solved.narrow_share))));
        ui::info_grid(ui, "pcb_power:mesh", rows);
        if shown.solved.is_some() {
            ui.weak(format!(
                "Copper is narrow if it has fewer than {NARROW_CELLS:.0} cells across. The more of the power is lost there, \
                 the more a corner can be off."
            ));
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
        let shown = self.shown_mesh();
        let part = self.power.selected_part.zip(shown.as_ref()).filter(|(part, shown)| part.is_in(shown.layers));
        let Some((part, shown)) = part else {
            ui.strong("Selected");
            ui.weak("On the Mesh map, zoom in until the resistors show, then click one of them or a node.");
            return;
        };
        let title = if matches!(part, MeshPart::Cell { .. }) { "Node" } else { "Resistor" };
        ui.strong(format!("{title} on {}", layer_name(shown, part)));
        ui::info_grid(ui, "pcb_power:mesh_part", mesh_part_rows(shown, part));
    }

}

fn layer_name<'a>(shown: &Shown<'a>, part: MeshPart) -> &'a str {
    let row = shown.layers.get(part.layer()).map(|layer| layer.row);
    row.and_then(|row| shown.board.layer_by_row(row)).map_or("the board", |layer| layer.name.as_str())
}

fn mesh_part_rows(shown: &Shown<'_>, part: MeshPart) -> Vec<(&'static str, String)> {
    let results = shown.solved.map(|solved| &solved.results);
    let layer = &shown.layers[part.layer()];
    let [from, to] = part.nodes(shown.layers);
    let [a, b] = [from, to].map(|node| layer.sheet.grid.position(node));
    let middle = [0, 1].map(|k| 0.5 * (a[k] + b[k]));
    let celsius = results.and_then(|results| temperature_at(results, layer.row, middle));
    let celsius = celsius.map(|celsius| ("Temperature", format!("{celsius:.1} °C")));
    let mut rows = Vec::new();
    match part {
        MeshPart::Resistor { node, is_y, .. } => {
            let Some(resistor) = layer.sheet.resistor(node, is_y) else { return rows };
            rows.push(("From", place(layer, from)));
            rows.push(("To", place(layer, to)));
            rows.push(("Resistance", milli(resistor.resistance_ohm, "Ω")));
            let current = resistor.current_a;
            if results.is_some() {
            rows.push(("Current", format!("{} {}", milli(current.abs(), "A"), direction(is_y, current))));
            rows.push(("Voltage across", milli(resistor.drop_v().abs(), "V")));
            rows.push(("Power lost", milli(resistor.power_w(), "W")));
            }
            rows.extend(celsius);
            rows.push(("Copper", format!("{:.0} % of the side", 100.0 * resistor.covered)));
            let cells = resistor.width_m / layer.sheet.grid.cell_m;
            rows.push(("Copper across", format!("{:.2} mm, {cells:.1} cells", 1e3 * resistor.width_m)));
        }
        MeshPart::Cell { node, .. } => {
            rows.push(("At", place(layer, node)));
            if results.is_some() {
                rows.push(("Voltage", milli(layer.sheet.voltage_v[node].into(), "V")));
            }
            rows.extend(celsius);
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
            let sides = [
                ("Right", Some(node), false, 1.0),
                ("Left", (!node.is_multiple_of(layer.sheet.grid.nx)).then(|| node - 1), false, -1.0),
                ("Up", Some(node), true, 1.0),
                ("Down", node.checked_sub(layer.sheet.grid.nx), true, -1.0),
            ];
            for (side, of, is_y, sign) in sides {
                let Some(resistor) = of.and_then(|of| layer.sheet.resistor(of, is_y)) else { continue };
                let out = sign * resistor.current_a;
                let text = match results {
                    Some(_) => format!("{} {}", milli(out.abs(), "A"), if out >= 0.0 { "out" } else { "in" }),
                    None => milli(resistor.resistance_ohm, "Ω"),
                };
                rows.push((side, text));
            }
        }
    }
    rows
}

pub(super) fn narrow_share(results: &PowerResults) -> f64 {
    results.narrow_share(NARROW_CELLS)
}

/// The nodes in all blocks that `is_near` lets through. It gets the middle of the block, and how far it reaches from there
/// (metres).
fn nodes_near(layer: &LayerMap, is_near: impl Fn([f64; 2], f64) -> bool) -> impl Iterator<Item = usize> {
    let (nx, ny) = (layer.sheet.grid.nx, layer.sheet.nodes() / layer.sheet.grid.nx);
    let half = 0.5 * BLOCK as f64 * layer.sheet.grid.cell_m;
    let blocks = (0..ny.div_ceil(BLOCK)).flat_map(move |j| (0..nx.div_ceil(BLOCK)).map(move |i| [i * BLOCK, j * BLOCK]));
    let near: Vec<[usize; 2]> = blocks
        .filter(|&[i, j]| {
            let low = layer.sheet.grid.position(j * nx + i);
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
