//! What is put on the board: a supply with its loads, or a current between two places. A click on a pad is enough for most
//! of it, as the net and the pads nearby tell what is likely meant.
//!
//! @design(analysis/board_power#on-the-page)

use std::collections::HashMap;

use board_power::{Drive, Place, Port, PowerConfig, SeriesPart};
use egui::DragValue;
use visualiser_ui::ui::{self, icon_button, icons};

use super::{End, Given, PowerTab, view_around};
use crate::{
    PcbImportPage,
    ports::{middle, pads, pin_name},
};
use pcb_import::{PcbBoard, geometry::hypot2, path::part_of, reference::is_ground_name};

/// How many ground pins a list of returns has.
const RETURNS: usize = 24;

const DEFAULT_LOAD_A: f64 = 0.5;
/// Of a part that the current goes through, about that of an inductor or a ferrite (Ω).
const DEFAULT_PART_OHM: f64 = 0.02;

/// What the user wants to know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Task {
    /// Whether the board can feed its loads.
    Loads,
    /// What is between two places on one net.
    Path,
}

/// Each side has at least one pin, and all of its pins are of one part and net.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SupplyRow {
    pub(super) pins: Vec<End>,
    pub(super) volts: f64,
    pub(super) backs: Vec<End>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct LoadRow {
    pub(super) pins: Vec<End>,
    pub(super) amps: f64,
    pub(super) backs: Vec<End>,
    pub(super) heats_board: bool,
}

/// A part with two nets, which leads the current of a supply on.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PartRow {
    name: String,
    ends: [End; 2],
    resistance_ohm: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Row {
    Supply(usize),
    Load(usize),
}

/// What a click on a pad does.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Click {
    AddSupply,
    AddLoad,
    Select(Row),
    /// The supply or load has this pin too.
    AddPin(Row),
    /// It is no longer one of its pins.
    RemovePin(Row),
    /// It returns there, also through all ground pins of that part if it returned to another part before.
    ReturnTo(Row),
    /// It also returns there.
    AddReturn(Row),
    RemoveReturn(Row),
    /// It is ground, and nothing is selected that could return there.
    Nothing,
}

/// A pin on ground.
#[derive(Clone, Debug, PartialEq)]
struct Ground {
    end: End,
    /// The net on the other side of it, if it is of a capacitor. What holds that net steady returns there.
    bypassed: Option<String>,
}

/// All pins of each part on each net.
#[derive(Clone, Debug, Default, PartialEq)]
struct PartPins(HashMap<(String, String), Vec<End>>);

impl PartPins {
    fn of_board(board: &PcbBoard) -> Self {
        let mut of_parts: HashMap<(String, String), Vec<End>> = HashMap::new();
        for layer in &board.layers {
            for feature in &layer.features {
                let (Some(pin), Some(net)) = (pin_name(feature), &feature.net) else { continue };
                let pins = of_parts.entry((part_of(&pin).to_owned(), net.clone())).or_default();
                let place = Place::Pin(pin);
                // One through a hole is on several layers
                if pins.iter().all(|other| other.place != place) {
                    pins.push(End { place, net: net.clone(), position_m: middle(feature), row: layer.stackup_row });
                }
            }
        }
        for pins in of_parts.values_mut() {
            pins.sort_by_cached_key(|pin| (pin.name().len(), pin.name()));
        }
        Self(of_parts)
    }

    /// The pins of its part on its net, which the part most likely joins.
    fn beside(&self, end: &End) -> &[End] {
        let of_part = end.part().and_then(|part| self.0.get(&(part.to_owned(), end.net.clone())));
        of_part.map_or(&[], Vec::as_slice)
    }

    /// `end` first, and then the others beside it, but not those that only hold the part to the board.
    fn with(&self, end: &End) -> Vec<End> {
        let others = self.beside(end).iter().filter(|other| other.place != end.place && !other.is_mounting_pad());
        [end].into_iter().chain(others).cloned().collect()
    }
}

/// `U4.1 +3`, for a side of a supply or a load.
pub(super) fn label_of(pins: &[End]) -> String {
    let first = pins.first().map_or_else(String::new, End::name);
    if pins.len() > 1 { format!("{first} +{}", pins.len() - 1) } else { first }
}

fn names_of(pins: &[End]) -> String {
    pins.iter().map(End::name).collect::<Vec<_>>().join(", ")
}

/// Takes a pin away if it is there, unless it is the last one. Adds it if it is of the same part, or else goes to its part.
fn toggle(pins: &mut Vec<End>, end: &End, of_parts: &PartPins) {
    if let Some(index) = pins.iter().position(|pin| pin.place == end.place) {
        if pins.len() > 1 {
            pins.remove(index);
        }
    } else if pins.first().is_some_and(|first| first.is_beside(end)) {
        pins.push(end.clone());
    } else {
        *pins = of_parts.with(end);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Circuit {
    pub(super) supplies: Vec<SupplyRow>,
    pub(super) loads: Vec<LoadRow>,
    pub(super) parts: Vec<PartRow>,
    /// Whether the way back through ground is solved too.
    pub(super) has_return: bool,
    pub(super) selected: Option<Row>,
    /// All pins on ground.
    grounds: Vec<Ground>,
    of_parts: PartPins,
}

impl Default for Circuit {
    fn default() -> Self {
        Self {
            supplies: vec![],
            loads: vec![],
            parts: vec![],
            has_return: true,
            selected: None,
            grounds: vec![],
            of_parts: PartPins::default(),
        }
    }
}

/// Each pin of a net once, by name.
pub(super) fn ends_of_net(board: &PcbBoard, net: &str) -> Vec<End> {
    let mut ends: Vec<End> = pads(board, net)
        .map(|(pin, layer, pad)| End {
            place: Place::Pin(pin),
            net: net.to_owned(),
            position_m: middle(pad),
            row: board.layers[layer].stackup_row,
        })
        .collect();
    ends.sort_by_key(End::name);
    ends.dedup_by(|a, b| a.place == b.place);
    ends
}

/// `3.3` of `+3.3V`, `3V3` or `VDD_3V3`. `None` if the name doesn't say.
fn volts_in_name(net: &str) -> Option<f64> {
    let net = net.to_ascii_uppercase();
    let is_number = |c: char| c.is_ascii_digit() || c == '.';
    net.match_indices('V').find_map(|(at, _)| {
        let before = &net[net[..at].rfind(|c| !is_number(c)).map_or(0, |i| i + 1)..at];
        let after = &net[at + 1..];
        let after = &after[..after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len())];
        // Not the 1 in `V1`
        let number = if before.contains('.') { before.to_owned() } else { format!("{before}.{after}0") };
        let volts: f64 = number.parse().ok()?;
        (!before.is_empty() && volts > 0.0).then_some(volts)
    })
}

/// The net of each capacitor that isn't ground.
fn capacitor_nets(board: &PcbBoard) -> HashMap<String, String> {
    let features = board.layers.iter().flat_map(|layer| &layer.features);
    let of_capacitors = features.filter_map(|feature| {
        let name = feature.refdes.as_ref().filter(|name| letters(name) == "C")?;
        Some((name.clone(), feature.net.clone().filter(|net| !is_ground_name(net))?))
    });
    of_capacitors.collect()
}

/// `LED` of `LED3.1`.
fn letters(name: &str) -> &str {
    &name[..name.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(name.len())]
}

/// Chips, transistors, resistors, diodes and modules turn into heat what they draw. Connectors pass it on.
fn is_likely_hot(place: &Place) -> bool {
    let Place::Pin(pin) = place else { return false };
    ["U", "IC", "Q", "R", "D", "LED", "M"].contains(&letters(pin))
}

/// The ground pins where a current from `end` may go back: those of its own part, then of the capacitors on its net, then the
/// closest ones. Before all, they are on the net that the others go back to.
fn returns_near<'a>(grounds: &'a [Ground], usual: Option<&str>, end: &End) -> Vec<&'a End> {
    let own = end.part();
    let rank = |ground: &Ground| {
        let likely = if own.is_some() && ground.end.part() == own {
            0
        } else if ground.bypassed.as_ref() == Some(&end.net) {
            1
        } else {
            2
        };
        let [x, y] = [0, 1].map(|k| ground.end.position_m[k] - end.position_m[k]);
        (usual.is_some_and(|net| net != ground.end.net), likely, hypot2(x, y))
    };
    let mut near: Vec<_> = grounds.iter().map(|ground| (rank(ground), &ground.end)).collect();
    near.sort_by(|(a, _), (b, _)| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
    near.into_iter().take(RETURNS).map(|(_, end)| end).collect()
}

impl Circuit {
    pub(super) fn of_board(board: &PcbBoard) -> Self {
        let others = capacitor_nets(board);
        let nets = board.net_names();
        let ends = nets.iter().filter(|net| is_ground_name(net)).flat_map(|net| ends_of_net(board, net));
        let ground = |end: End| Ground { bypassed: others.get(part_of(&end.name())).cloned(), end };
        let grounds: Vec<Ground> = ends.map(ground).collect();
        Self { has_return: !grounds.is_empty(), grounds, of_parts: PartPins::of_board(board), ..Self::default() }
    }

    /// The nets that a supply feeds, also through parts.
    pub(super) fn fed_nets(&self) -> Vec<&str> {
        let mut nets: Vec<&str> = Vec::new();
        for first in self.supplies.iter().filter_map(|supply| supply.pins.first()) {
            if !nets.contains(&first.net.as_str()) {
                nets.push(&first.net);
            }
        }
        let mut next = 0;
        while let Some(&net) = nets.get(next) {
            next += 1;
            for part in &self.parts {
                let [a, b] = [&part.ends[0].net, &part.ends[1].net].map(String::as_str);
                for (from, to) in [(a, b), (b, a)] {
                    if from == net && !nets.contains(&to) {
                        nets.push(to);
                    }
                }
            }
        }
        nets
    }

    pub(super) fn is_fed(&self, net: &str) -> bool {
        self.fed_nets().contains(&net)
    }

    fn returns_near(&self, end: &End) -> Vec<&End> {
        returns_near(&self.grounds, self.usual_ground().as_deref(), end)
    }

    /// The net that the currents go back to.
    fn usual_ground(&self) -> Option<String> {
        self.supplies.iter().find_map(|supply| supply.backs.first()).map(|back| back.net.clone())
    }

    /// All ground pins of the part where a current from `end` most likely goes back, with the closest first. Mounting pads are
    /// left out, unless the board has no other ground.
    fn backs_of(&self, end: &End) -> Vec<End> {
        let near = self.returns_near(end);
        let back = near.iter().find(|back| !back.is_mounting_pad()).or(near.first());
        back.map_or_else(Vec::new, |back| self.of_parts.with(back))
    }

    /// All supplies and loads, with their pins and where they return.
    pub(super) fn rows(&self) -> impl Iterator<Item = (Row, &[End], &[End])> {
        let supplies = self.supplies.iter().enumerate().map(|(i, row)| (Row::Supply(i), &row.pins[..], &row.backs[..]));
        supplies.chain(self.loads.iter().enumerate().map(|(i, row)| (Row::Load(i), &row.pins[..], &row.backs[..])))
    }

    pub(super) fn what_click_does(&self, end: &End) -> Click {
        if let Some((row, pins, _)) = self.rows().find(|(_, pins, _)| pins.iter().any(|pin| pin.place == end.place)) {
            return if pins.len() > 1 && self.selected == Some(row) { Click::RemovePin(row) } else { Click::Select(row) };
        }
        if is_ground_name(&end.net) {
            let Some((row, _, backs)) = self.rows().find(|(row, ..)| self.has_return && self.selected == Some(*row)) else {
                return Click::Nothing;
            };
            return match backs.iter().any(|back| back.place == end.place) {
                true if backs.len() > 1 => Click::RemoveReturn(row),
                true => Click::Nothing,
                false if backs.first().is_some_and(|first| first.is_beside(end)) => Click::AddReturn(row),
                false => Click::ReturnTo(row),
            };
        }
        if let Some((row, ..)) = self.rows().find(|(_, pins, _)| pins.first().is_some_and(|first| first.is_beside(end))) {
            Click::AddPin(row)
        } else if self.is_fed(&end.net) {
            Click::AddLoad
        } else {
            Click::AddSupply
        }
    }

    pub(super) fn click(&mut self, end: End) {
        match self.what_click_does(&end) {
            Click::AddSupply => self.add_supply(end),
            Click::AddLoad => self.add_load(end),
            Click::Select(row) => self.selected = (self.selected != Some(row)).then_some(row),
            Click::AddPin(row) | Click::RemovePin(row) => {
                self.selected = Some(row);
                if let Some(([pins, _], of_parts)) = self.sides_mut(row) {
                    toggle(pins, &end, of_parts);
                }
            }
            Click::ReturnTo(row) | Click::AddReturn(row) | Click::RemoveReturn(row) => {
                if let Some(([_, backs], of_parts)) = self.sides_mut(row) {
                    toggle(backs, &end, of_parts);
                }
            }
            Click::Nothing => {}
        }
    }

    /// The pins and the returns.
    fn sides_mut(&mut self, row: Row) -> Option<([&mut Vec<End>; 2], &PartPins)> {
        let sides = match row {
            Row::Supply(index) => self.supplies.get_mut(index).map(|row| [&mut row.pins, &mut row.backs]),
            Row::Load(index) => self.loads.get_mut(index).map(|row| [&mut row.pins, &mut row.backs]),
        };
        Some((sides?, &self.of_parts))
    }

    pub(super) fn pins_of(&self, row: Row) -> &[End] {
        self.rows().find(|(other, ..)| *other == row).map_or(&[], |(_, pins, _)| pins)
    }

    fn add_supply(&mut self, end: End) {
        let volts = volts_in_name(&end.net).unwrap_or(5.0);
        let (pins, backs) = (self.of_parts.with(&end), self.backs_of(&end));
        self.supplies.push(SupplyRow { pins, volts, backs });
        self.selected = Some(Row::Supply(self.supplies.len() - 1));
    }

    fn add_load(&mut self, end: End) {
        let amps = self.loads.last().map_or(DEFAULT_LOAD_A, |last| last.amps);
        let (pins, backs) = (self.of_parts.with(&end), self.backs_of(&end));
        self.loads.push(LoadRow { pins, amps, backs, heats_board: is_likely_hot(&end.place) });
        self.selected = Some(Row::Load(self.loads.len() - 1));
    }

    /// Why it can't be calculated.
    pub(super) fn check(&self) -> Result<(), String> {
        if self.supplies.is_empty() {
            return Err("Click the pad that feeds a net, such as the output of a regulator".to_owned());
        }
        if self.loads.is_empty() {
            return Err("Click a pad of each load on that net".to_owned());
        }
        match self.loads.iter().filter_map(|load| load.pins.first()).find(|first| !self.is_fed(&first.net)) {
            Some(first) => Err(format!(
                "{} is on {}, which no supply feeds. Add a supply there, or the part that leads to it",
                first.name(),
                first.net
            )),
            None => Ok(()),
        }
    }

    /// Puts everything in a config. Loads that nothing feeds are left out.
    pub(super) fn add_to(&self, config: &mut PowerConfig) {
        let places = |pins: &[End]| pins.iter().map(|pin| pin.place.clone()).collect::<Vec<_>>();
        let backs = |backs: &[End]| if self.has_return { places(backs) } else { Vec::new() };
        let supply = |row: &SupplyRow| Port::supply(row.volts, places(&row.pins), backs(&row.backs));
        let load = |row: &LoadRow| Port {
            heats_board: row.heats_board,
            ..Port::load(row.amps, places(&row.pins), backs(&row.backs))
        };
        let part = |row: &PartRow| SeriesPart {
            ends: [row.ends[0].place.clone(), row.ends[1].place.clone()],
            resistance_ohm: row.resistance_ohm,
        };
        let is_fed = |row: &&LoadRow| row.pins.first().is_some_and(|first| self.is_fed(&first.net));
        config.ports = self.supplies.iter().map(supply).chain(self.loads.iter().filter(is_fed).map(load)).collect();
        config.parts = self.parts.iter().map(part).collect();
    }

    /// The parts with two nets that lead on from one that is fed, with those that are there to do so first.
    fn parts_to_add(&self, board: &PcbBoard) -> Vec<PartRow> {
        let fed = self.fed_nets();
        let mut rows: Vec<PartRow> = Vec::new();
        for from in fed.iter().flat_map(|net| ends_of_net(board, net)) {
            let Place::Pin(pin) = &from.place else { continue };
            let name = part_of(pin);
            let is_known = self.parts.iter().chain(&rows).any(|row| row.name == name);
            // No steady current gets through a capacitor
            if is_known || letters(name) == "C" {
                continue;
            }
            let features = board.layers.iter().enumerate().flat_map(|(layer, of)| of.features.iter().map(move |f| (layer, f)));
            let others: Vec<End> = features
                .filter(|(_, f)| f.refdes.as_deref() == Some(name) && f.net.as_ref() != Some(&from.net))
                .filter_map(|(layer, f)| {
                    let place = Place::Pin(format!("{name}.{}", f.pin.as_ref()?));
                    let row = board.layers[layer].stackup_row;
                    Some(End { place, net: f.net.clone()?, position_m: middle(f), row })
                })
                .collect();
            let Some(to) = others.first().filter(|to| others.iter().all(|other| other.net == to.net)) else { continue };
            if !is_ground_name(&to.net) && !fed.contains(&to.net.as_str()) {
                let ends = [from.clone(), to.clone()];
                rows.push(PartRow { name: name.to_owned(), ends, resistance_ohm: DEFAULT_PART_OHM });
            }
        }
        // Most resistors only pull a signal up
        rows.sort_by_key(|row| match letters(&row.name) {
            "L" | "FB" | "F" => 0,
            "R" | "RM" | "RN" => 2,
            _ => 1,
        });
        rows
    }
}

fn header(ui: &mut egui::Ui, titles: impl IntoIterator<Item = (&'static str, &'static str)>) {
    for (title, help) in titles {
        let title = ui.weak(title);
        if !help.is_empty() {
            title.on_hover_text(help);
        }
    }
    ui.end_row();
}

/// A bold label with a button at the right that opens a list of what can be added.
fn group_ui(ui: &mut egui::Ui, title: &str, add: &str, why_not: Option<&str>, add_list: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.strong(title);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_enabled_ui(why_not.is_none(), |ui| {
                let button = egui::containers::menu::MenuButton::from_button(icon_button(icons::ICON_ADD));
                let (response, _) = button.ui(ui, |ui| {
                    egui::ScrollArea::vertical().max_height(320.0).show(ui, add_list);
                });
                response.accessible_name(add).on_hover_text(add).on_disabled_hover_text(why_not.unwrap_or_default());
            });
        });
    });
}

fn remove_button(ui: &mut egui::Ui, name: &str) -> bool {
    ui.add(icon_button(icons::ICON_CLOSE)).accessible_name(format!("Remove {name}")).on_hover_text("Remove").clicked()
}

/// The ground pins where a current may go back. Several of one part can be picked.
fn return_list(ui: &mut egui::Ui, pins: &[End], backs: &mut Vec<End>, grounds: &[Ground], usual: Option<&str>, of_parts: &PartPins) {
    let Some(first) = pins.first() else { return };
    let text = if backs.is_empty() { "none".to_owned() } else { label_of(backs) };
    let list = egui::ComboBox::from_id_salt(("pcb_power:return", first.name())).width(86.0).selected_text(text).truncate();
    let list = list.close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show_ui(ui, |ui| {
        for pin in returns_near(grounds, usual, first) {
            let is_current = backs.iter().any(|back| back.place == pin.place);
            if ui.selectable_label(is_current, format!("{}  ({})", pin.name(), pin.net)).clicked() {
                toggle(backs, pin, of_parts);
            }
        }
    });
    let help = format!(
        "Where the current goes back into ground: {}. With this row selected, a click on a ground pad picks it too, and \
         another pin of the same part is added.",
        names_of(backs)
    );
    list.response.accessible_name(format!("Return of {}", first.name())).on_hover_text(help);
}

/// Which pins of its part the selected supply or load has, if there is a choice.
fn pins_ui(ui: &mut egui::Ui, pins: &mut Vec<End>, of_parts: &PartPins) {
    let Some(part) = pins.first().and_then(|first| first.part()).map(str::to_owned) else { return };
    let all = pins.first().map_or(&[][..], |first| of_parts.beside(first));
    if all.len() < 2 {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        let help = "They share the current by how well each is connected, as the part joins them. A click on a pad does the same.";
        ui.weak(format!("Pins of {part}")).on_hover_text(help);
        for pin in all {
            let (name, is_in) = (pin.name(), pins.iter().any(|other| other.place == pin.place));
            let number = name.rsplit_once('.').map_or(name.as_str(), |(_, number)| number);
            let choice = ui.selectable_label(is_in, number).on_hover_text(if is_in { "Leave it out" } else { "Add it" });
            if choice.accessible_name(format!("Use {name}")).clicked() {
                toggle(pins, pin, of_parts);
            }
        }
    });
}

impl PcbImportPage {
    /// What to put on the board, above `Calculate`.
    pub(super) fn setup_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let tasks = [
                (Task::Loads, "Supply and Loads", "Whether the board can feed what is on it, and how warm that makes it"),
                (Task::Path, "Two Places", "The resistance between two places on one net, and what a current does there"),
            ];
            for (task, name, help) in tasks {
                if ui.selectable_label(self.power.task == task, name).on_hover_text(help).clicked() {
                    self.power.task = task;
                }
            }
        });
        match self.power.task {
            Task::Loads => self.circuit_ui(ui),
            Task::Path => self.path_ui(ui),
        }
    }

    fn circuit_ui(&mut self, ui: &mut egui::Ui) {
        let (board, power) = (&self.board, &mut self.power);
        let PowerTab { circuit, nets, .. } = power;
        let (mut selected, mut removed, mut added) = (None, None, None);
        let has_return = circuit.has_return;

        group_ui(ui, "Supplies", "Add a supply", nets.is_empty().then_some("No net has two named pins"), |ui| {
            for net in nets.iter().filter(|net| !is_ground_name(net) && !circuit.is_fed(net)) {
                ui.menu_button(net.as_str(), |ui| {
                    egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                        for end in ends_of_net(board, net) {
                            if ui.button(end.name()).clicked() {
                                added = Some(end);
                            }
                        }
                    });
                });
            }
        });
        let usual = circuit.usual_ground();
        if !circuit.supplies.is_empty() {
            egui::Grid::new("pcb_power:supplies").num_columns(4).spacing([8.0, 6.0]).show(ui, |ui| {
                let back = ("Return", "Where the current comes back to it. Voltages are measured against it.");
                let volts = ("Voltage", "What it holds its pad at");
                header(ui, [("Pin", "")].into_iter().chain(has_return.then_some(back)).chain([volts]));
                for (index, row) in circuit.supplies.iter_mut().enumerate() {
                    let Some(first) = row.pins.first() else { continue };
                    let (this, name) = (Row::Supply(index), first.name());
                    let label = ui.selectable_label(circuit.selected == Some(this), label_of(&row.pins));
                    let help = format!("{} feeds {}. Click to show it.", names_of(&row.pins), first.net);
                    if label.on_hover_text(help).clicked() {
                        selected = Some(this);
                    }
                    if has_return {
                        return_list(ui, &row.pins, &mut row.backs, &circuit.grounds, usual.as_deref(), &circuit.of_parts);
                    }
                    let field = DragValue::new(&mut row.volts).speed(0.05).range(0.01..=1000.0).max_decimals(3).suffix(" V");
                    ui.add(field).accessible_name(format!("Voltage of {name}"));
                    if remove_button(ui, &name) {
                        removed = Some(this);
                    }
                    ui.end_row();
                }
            });
            if let Some(Row::Supply(index)) = circuit.selected
                && let Some(row) = circuit.supplies.get_mut(index)
            {
                pins_ui(ui, &mut row.pins, &circuit.of_parts);
            }
        }

        let why_not = circuit.supplies.is_empty().then_some("Add a supply first");
        group_ui(ui, "Loads", "Add a load", why_not, |ui| {
            let fed = circuit.fed_nets().into_iter().flat_map(|net| ends_of_net(board, net));
            for end in fed.filter(|end| circuit.what_click_does(end) == Click::AddLoad) {
                // All pins of a part are one load
                let pins = circuit.of_parts.with(&end);
                let is_first = circuit.of_parts.beside(&end).first().is_none_or(|first| first.place == end.place);
                if is_first && ui.button(format!("{}  ({})", label_of(&pins), end.net)).clicked() {
                    added = Some(end);
                }
            }
        });
        if !circuit.loads.is_empty() {
            egui::Grid::new("pcb_power:loads").num_columns(5).spacing([8.0, 6.0]).show(ui, |ui| {
                let back = ("Return", "Where the current leaves the load, such as its ground pin");
                let rest = [
                    ("Draws", "The current that it takes, all the time"),
                    ("Heat", "Tick it if the load turns what it draws into heat on this board, as a chip does. What is plugged \
                              into a connector doesn't."),
                ];
                header(ui, [("Pin", "")].into_iter().chain(has_return.then_some(back)).chain(rest));
                for (index, row) in circuit.loads.iter_mut().enumerate() {
                    let Some(first) = row.pins.first() else { continue };
                    let (this, name) = (Row::Load(index), first.name());
                    let label = ui.selectable_label(circuit.selected == Some(this), label_of(&row.pins));
                    let help = format!("{} on {}. Click to show it.", names_of(&row.pins), first.net);
                    if label.on_hover_text(help).clicked() {
                        selected = Some(this);
                    }
                    if has_return {
                        return_list(ui, &row.pins, &mut row.backs, &circuit.grounds, usual.as_deref(), &circuit.of_parts);
                    }
                    let field = DragValue::new(&mut row.amps).speed(0.01).range(0.0..=1000.0).max_decimals(3).suffix(" A");
                    ui.add(field).accessible_name(format!("Current of {name}"));
                    let tick = ui::checkbox(ui, &mut row.heats_board, "");
                    tick.accessible_name(format!("{name} heats the board")).on_hover_text("Turns into heat on this board");
                    if remove_button(ui, &name) {
                        removed = Some(this);
                    }
                    ui.end_row();
                }
            });
            if let Some(Row::Load(index)) = circuit.selected
                && let Some(row) = circuit.loads.get_mut(index)
            {
                pins_ui(ui, &mut row.pins, &circuit.of_parts);
            }
        }

        let mut added_part = None;
        group_ui(ui, "Parts on the Way", "Add a part that leads the current on", why_not, |ui| {
            let parts = circuit.parts_to_add(board);
            if parts.is_empty() {
                ui.weak("No part leads from there to another net");
            }
            for part in parts {
                if ui.button(format!("{} to {}", part.name, part.ends[1].net)).clicked() {
                    added_part = Some(part);
                }
            }
        });
        if circuit.parts.is_empty() {
            ui.weak("Such as an inductor, a ferrite or a fuse");
        } else {
            let mut removed = None;
            egui::Grid::new("pcb_power:parts").num_columns(4).spacing([8.0, 6.0]).show(ui, |ui| {
                header(ui, [("Part", ""), ("Leads to", ""), ("Resistance", "Of the part itself, for a steady current")]);
                for (index, row) in circuit.parts.iter_mut().enumerate() {
                    ui.label(&row.name);
                    ui.add(egui::Label::new(&row.ends[1].net).truncate());
                    let mut milliohm = 1e3 * row.resistance_ohm;
                    let field = DragValue::new(&mut milliohm).speed(0.2).range(0.001..=1e6).max_decimals(3).suffix(" mΩ");
                    if ui.add(field).accessible_name(format!("Resistance of {}", row.name)).changed() {
                        row.resistance_ohm = 1e-3 * milliohm;
                    }
                    if remove_button(ui, &row.name) {
                        removed = Some(index);
                    }
                    ui.end_row();
                }
            });
            if let Some(index) = removed {
                circuit.parts.remove(index);
            }
        }
        circuit.parts.extend(added_part);

        ui.add_space(8.0);
        let help = "Solves the way back through ground too, which loses about as much as the way there. Without it, ground has no \
                    resistance.";
        let has_grounds = !circuit.grounds.is_empty();
        ui.add_enabled_ui(has_grounds, |ui| {
            ui::checkbox(ui, &mut circuit.has_return, "Back through ground")
                .on_hover_text(help)
                .on_disabled_hover_text("No pin of this board is on a net that is named as ground");
        });

        if let Some(end) = added {
            circuit.click(end);
        }
        match removed {
            Some(Row::Supply(index)) => _ = circuit.supplies.remove(index),
            Some(Row::Load(index)) => _ = circuit.loads.remove(index),
            None => {}
        }
        if removed.is_some() {
            circuit.selected = None;
        }
        if let Some(row) = selected {
            circuit.selected = Some(row);
            self.canvas.focus = circuit.pins_of(row).first().map(|first| view_around(first.position_m));
        }
    }

    /// The net, its pins that the current goes in and out at, and how much.
    fn path_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        let mut net = self.power.net.clone();
        let help = "The copper that the current flows in. A click on a pad picks it too.";
        ui::setting_row(ui, "Net", help, |ui| {
            egui::ComboBox::from_id_salt("pcb_power:net")
                .selected_text(if net.is_empty() { "click a pad" } else { net.as_str() })
                .truncate()
                .show_ui(ui, |ui| {
                    for name in &self.power.nets {
                        ui.selectable_value(&mut net, name.clone(), name);
                    }
                })
                .response
        });
        let pins = ends_of_net(&self.board, &net);
        if net != self.power.net {
            self.power.ends = match &pins[..] {
                [from, to] => [Some(from.clone()), Some(to.clone())],
                _ => [None, None],
            };
            self.power.net = net;
        }
        let power = &mut self.power;
        for (i, label) in ["In", "Out"].into_iter().enumerate() {
            let help = [
                "Where the current enters the board, such as a connector or the output of a regulator. The first click on \
                 the board picks it: a pad, or any other copper.",
                "Where the current leaves the board, such as the pin of a load. The second click picks it.",
            ][i];
            let text = power.ends[i].as_ref().map_or_else(|| "click a pad".to_owned(), End::name);
            ui::setting_row(ui, label, help, |ui| {
                egui::ComboBox::from_id_salt(("pcb_power:end", i))
                    .selected_text(text)
                    .show_ui(ui, |ui| {
                        for pin in &pins {
                            let is_current = power.ends[i].as_ref().is_some_and(|end| end.place == pin.place);
                            if ui.selectable_label(is_current, pin.name()).clicked() {
                                power.ends[i] = Some(pin.clone());
                            }
                        }
                    })
                    .response
            });
        }
        let help = "What is known. With a current, the voltage lost on the way is a result. With a voltage between the \
                    two places, the current is.";
        ui::setting_row(ui, "Given", help, |ui| {
            let label = |given| if given == Given::Current { "Current" } else { "Voltage" };
            egui::ComboBox::from_id_salt("pcb_power:given")
                .selected_text(label(power.given))
                .show_ui(ui, |ui| {
                    for given in [Given::Current, Given::Voltage] {
                        ui.selectable_value(&mut power.given, given, label(given));
                    }
                })
                .response
        });
        match power.given {
            Given::Current => {
                let help = "What flows from the first place to the second, all the time";
                let field = DragValue::new(&mut power.amps).speed(0.05).range(0.001..=1000.0).suffix(" A");
                ui::setting_row(ui, "Amount", help, |ui| ui.add(field));
            }
            Given::Voltage => {
                let help = "Between the two places. Copper has little resistance, so a few millivolts drive a large current.";
                let mut mv = 1e3 * power.volts;
                let field = DragValue::new(&mut mv).speed(0.1).range(0.001..=1e5).suffix(" mV");
                if ui::setting_row(ui, "Amount", help, |ui| ui.add(field)).changed() {
                    power.volts = 1e-3 * mv;
                }
            }
        }
    }
}

/// From one place to the other. One alone is enough for its mesh.
pub(super) fn path_port(ends: &[Option<End>; 2], given: Given, amps: f64, volts: f64) -> Option<Port> {
    let mut places = ends.iter().flatten().map(|end| end.place.clone());
    let drive = match given {
        Given::Current => Drive::Current(amps),
        Given::Voltage => Drive::Voltage(volts),
    };
    Some(Port { plus: vec![places.next()?], minus: places.collect(), drive, heats_board: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(pin: &str, net: &str, x_mm: f64) -> End {
        End { place: Place::pin(pin), net: net.to_owned(), position_m: [1e-3 * x_mm, 0.0], row: 0 }
    }

    fn circuit() -> Circuit {
        let ground = |pin: &str, x_mm: f64, bypassed: Option<&str>| Ground {
            end: end(pin, "GND", x_mm),
            bypassed: bypassed.map(str::to_owned),
        };
        let grounds = vec![
            ground("R7.2", 0.5, None),
            ground("C8.2", 1.0, Some("VREF")),
            ground("C1.2", 2.0, Some("+3.3V")),
            ground("J1.2", 30.0, None),
            ground("U2.3", 21.0, None),
            ground("U2.9", 25.0, None),
        ];
        let mut of_parts = PartPins::default();
        let others = [end("U2.1", "+3.3V", 20.0), end("U2.4", "+3.3V", 22.0)];
        for end in grounds.iter().map(|ground| ground.end.clone()).chain(others) {
            of_parts.0.entry((end.part().unwrap().to_owned(), end.net.clone())).or_default().push(end);
        }
        Circuit { grounds, of_parts, ..Circuit::default() }
    }

    fn backs(circuit: &Circuit) -> Vec<String> {
        circuit.rows().map(|(.., backs)| names_of(backs)).collect()
    }

    #[test]
    fn the_first_pad_of_a_net_feeds_it_and_the_others_are_loads() {
        let mut circuit = circuit();
        for pad in [end("L2.2", "+3.3V", 0.0), end("U2.1", "+3.3V", 20.0), end("J1.1", "+3.3V", 29.0)] {
            circuit.click(pad);
        }
        assert_eq!((circuit.supplies.len(), circuit.loads.len()), (1, 2));
        assert_eq!(circuit.supplies[0].volts, 3.3);
        // The inductor has no ground pin, so it is that of the capacitor on its net, and the others have their own
        assert_eq!(backs(&circuit), ["C1.2", "U2.3, U2.9", "J1.2"]);
        assert_eq!(circuit.loads.iter().map(|load| load.heats_board).collect::<Vec<_>>(), [true, false]);

        // Ground is where the selected one returns, and a pad that is there already is only selected
        circuit.click(end("J1.1", "+3.3V", 29.0));
        assert_eq!(circuit.selected, None);
        assert_eq!(circuit.what_click_does(&end("U2.9", "GND", 25.0)), Click::Nothing);
        circuit.click(end("U2.1", "+3.3V", 20.0));
        circuit.click(end("J1.2", "GND", 30.0));
        assert_eq!(backs(&circuit), ["C1.2", "J1.2", "J1.2"]);
        assert_eq!(circuit.loads.len(), 2);
    }

    #[test]
    fn a_chip_has_all_of_its_pins_until_one_is_clicked_away() {
        let mut circuit = circuit();
        circuit.click(end("L2.2", "+3.3V", 0.0));
        circuit.click(end("U2.4", "+3.3V", 22.0));
        assert_eq!(label_of(&circuit.loads[0].pins), "U2.4 +1");
        circuit.click(end("U2.1", "+3.3V", 20.0));
        circuit.click(end("U2.3", "GND", 21.0));
        assert_eq!((names_of(&circuit.loads[0].pins), names_of(&circuit.loads[0].backs)), ("U2.4".into(), "U2.9".into()));
        // One has to stay
        assert_eq!(circuit.what_click_does(&end("U2.9", "GND", 25.0)), Click::Nothing);
        assert_eq!(circuit.what_click_does(&end("U2.4", "+3.3V", 22.0)), Click::Select(Row::Load(0)));
        // Without a selection, another pin of the chip is still one of this load
        circuit.selected = None;
        circuit.click(end("U2.1", "+3.3V", 20.0));
        circuit.click(end("U2.3", "GND", 21.0));
        assert_eq!(names_of(&circuit.loads[0].pins), "U2.4, U2.1");

        let mut config = PowerConfig::default();
        circuit.add_to(&mut config);
        assert_eq!((config.ports[1].plus.len(), config.ports[1].minus.len()), (2, 2));
    }

    #[test]
    fn mounting_pads_are_no_returns_unless_picked() {
        // The closest one of a connector is its mounting pad
        let pins = [("J3.1", "VBUS", 0.0), ("J3.MP", "GND", 0.5), ("J3.4", "GND", 1.0), ("J3.5", "GND", 2.0), ("J4.MP1", "GND", 9.0)];
        let pins = pins.map(|(pin, net, x_mm)| end(pin, net, x_mm));
        let mut of_parts = PartPins::default();
        for end in &pins {
            of_parts.0.entry((end.part().unwrap().to_owned(), end.net.clone())).or_default().push(end.clone());
        }
        let ground = |end: &End| Ground { end: end.clone(), bypassed: None };
        let of = |grounds: &[End]| Circuit {
            grounds: grounds.iter().map(ground).collect(),
            of_parts: of_parts.clone(),
            ..Circuit::default()
        };
        let mut circuit = of(&pins[1..]);
        circuit.click(pins[0].clone());
        assert_eq!(backs(&circuit), ["J3.4, J3.5"]);
        circuit.click(pins[1].clone());
        assert_eq!(backs(&circuit), ["J3.4, J3.5, J3.MP"]);
        circuit.click(pins[1].clone());
        assert_eq!(backs(&circuit), ["J3.4, J3.5"]);
        // A connector without another ground pin returns elsewhere, and only a board without any uses such a pad
        circuit.click(end("J4.1", "VBUS", 9.0));
        assert_eq!(backs(&circuit)[1], "J3.5, J3.4");
        let mut circuit = of(&pins[4..]);
        circuit.click(end("J4.1", "VBUS", 9.0));
        assert_eq!(backs(&circuit), ["J4.MP1"]);
    }

    #[test]
    fn parts_lead_on_to_other_nets() {
        let mut circuit = circuit();
        circuit.click(end("J1.1", "VIN", 0.0));
        assert!(circuit.check().unwrap_err().contains("each load"));
        let ends = [end("FB1.1", "VIN", 3.0), end("FB1.2", "VDD", 4.0)];
        assert_eq!(circuit.what_click_does(&ends[1]), Click::AddSupply);
        circuit.parts.push(PartRow { name: "FB1".into(), ends, resistance_ohm: 0.1 });
        assert_eq!(circuit.fed_nets(), ["VIN", "VDD"]);
        circuit.click(end("U2.1", "VDD", 20.0));
        assert_eq!((circuit.loads.len(), circuit.check()), (1, Ok(())));

        let mut config = PowerConfig::default();
        circuit.add_to(&mut config);
        assert_eq!((config.ports.len(), config.parts.len()), (2, 1));
        assert!(config.ports.iter().all(|port| !port.minus.is_empty()));
        circuit.has_return = false;
        circuit.parts.clear();
        circuit.add_to(&mut config);
        assert!(config.ports.len() == 1 && config.ports[0].minus.is_empty());
        assert!(circuit.check().unwrap_err().contains("VDD, which no supply feeds"));
    }

    #[test]
    fn the_name_of_a_net_often_has_its_voltage() {
        let volts = ["+3.3V", "3V3", "VDD_1V8", "+5V", "P12V", "VIN", "V1", "VCC"].map(volts_in_name);
        assert_eq!(volts, [Some(3.3), Some(3.3), Some(1.8), Some(5.0), Some(12.0), None, None, None]);
    }
}
