//! What is put on the board: a supply with its loads, or a current between two places. A click on a pad is enough for most
//! of it, as the net and the pads nearby tell what is likely meant.

use std::collections::HashMap;

use board_power::{Load, Place, PowerConfig, SeriesPart, Supply, Terminal};
use egui::DragValue;
use visualiser_ui::ui::{self, icon_button, icons};

use super::{End, Given, PowerTab, view_around};
use crate::{
    PcbImportPage,
    ports::{middle, pads},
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

#[derive(Clone, Debug, PartialEq)]
pub(super) struct SupplyRow {
    pub(super) end: End,
    pub(super) volts: f64,
    pub(super) back: Option<End>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct LoadRow {
    pub(super) end: End,
    pub(super) amps: f64,
    pub(super) back: Option<End>,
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
    /// The return of a supply or a load is there.
    ReturnOf(Row),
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
}

impl Default for Circuit {
    fn default() -> Self {
        Self { supplies: vec![], loads: vec![], parts: vec![], has_return: true, selected: None, grounds: vec![] }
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
    let part = |end: &End| if let Place::Pin(pin) = &end.place { Some(part_of(pin).to_owned()) } else { None };
    let own = part(end);
    let rank = |ground: &Ground| {
        let likely = if own.is_some() && part(&ground.end) == own {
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
        Self { has_return: !grounds.is_empty(), grounds, ..Self::default() }
    }

    /// The nets that a supply feeds, also through parts.
    pub(super) fn fed_nets(&self) -> Vec<&str> {
        let mut nets: Vec<&str> = Vec::new();
        for supply in &self.supplies {
            if !nets.contains(&supply.end.net.as_str()) {
                nets.push(&supply.end.net);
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
        self.supplies.iter().find_map(|supply| supply.back.as_ref()).map(|back| back.net.clone())
    }

    fn back_of(&self, end: &End) -> Option<End> {
        self.returns_near(end).first().map(|&back| back.clone())
    }

    pub(super) fn what_click_does(&self, end: &End) -> Click {
        let supply = self.supplies.iter().position(|row| row.end.place == end.place).map(Row::Supply);
        let load = || self.loads.iter().position(|row| row.end.place == end.place).map(Row::Load);
        if let Some(row) = supply.or_else(load) {
            Click::Select(row)
        } else if is_ground_name(&end.net) {
            self.selected.filter(|_| self.has_return).map_or(Click::Nothing, Click::ReturnOf)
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
            Click::ReturnOf(row) => {
                if let Some(back) = self.back_mut(row) {
                    *back = Some(end);
                }
            }
            Click::Nothing => {}
        }
    }

    fn back_mut(&mut self, row: Row) -> Option<&mut Option<End>> {
        match row {
            Row::Supply(index) => self.supplies.get_mut(index).map(|row| &mut row.back),
            Row::Load(index) => self.loads.get_mut(index).map(|row| &mut row.back),
        }
    }

    pub(super) fn end_of(&self, row: Row) -> Option<&End> {
        match row {
            Row::Supply(index) => self.supplies.get(index).map(|row| &row.end),
            Row::Load(index) => self.loads.get(index).map(|row| &row.end),
        }
    }

    fn add_supply(&mut self, end: End) {
        let volts = volts_in_name(&end.net).unwrap_or(5.0);
        let back = self.back_of(&end);
        self.supplies.push(SupplyRow { end, volts, back });
        self.selected = Some(Row::Supply(self.supplies.len() - 1));
    }

    fn add_load(&mut self, end: End) {
        let amps = self.loads.last().map_or(DEFAULT_LOAD_A, |last| last.amps);
        let (back, heats_board) = (self.back_of(&end), is_likely_hot(&end.place));
        self.loads.push(LoadRow { end, amps, back, heats_board });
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
        match self.loads.iter().find(|load| !self.is_fed(&load.end.net)) {
            Some(load) => Err(format!(
                "{} is on {}, which no supply feeds. Add a supply there, or the part that leads to it",
                load.end.name(),
                load.end.net
            )),
            None => Ok(()),
        }
    }

    /// Puts everything in a config. Loads that nothing feeds are left out.
    pub(super) fn add_to(&self, config: &mut PowerConfig) {
        let back = |end: &Option<End>| end.as_ref().filter(|_| self.has_return).map(|end| end.place.clone());
        let supply = |row: &SupplyRow| Supply { place: row.end.place.clone(), volts: row.volts, back: back(&row.back) };
        let load = |row: &LoadRow| Load {
            place: row.end.place.clone(),
            amps: row.amps,
            back: back(&row.back),
            heats_board: row.heats_board,
        };
        let part = |row: &PartRow| SeriesPart {
            ends: [row.ends[0].place.clone(), row.ends[1].place.clone()],
            resistance_ohm: row.resistance_ohm,
        };
        config.supplies = self.supplies.iter().map(supply).collect();
        config.loads = self.loads.iter().filter(|row| self.is_fed(&row.end.net)).map(load).collect();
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

fn return_list(ui: &mut egui::Ui, of: &End, back: &mut Option<End>, grounds: &[Ground], usual: Option<&str>) {
    let text = back.as_ref().map_or_else(|| "none".to_owned(), End::name);
    let list = egui::ComboBox::from_id_salt(("pcb_power:return", of.name())).width(92.0).selected_text(text).truncate();
    let list = list.show_ui(ui, |ui| {
        for pin in returns_near(grounds, usual, of) {
            let is_current = back.as_ref().is_some_and(|back| back.place == pin.place);
            if ui.selectable_label(is_current, format!("{}  ({})", pin.name(), pin.net)).clicked() {
                *back = Some(pin.clone());
            }
        }
    });
    let help = "Where the current goes back into ground. With this row selected, a click on a ground pad picks it too.";
    list.response.accessible_name(format!("Return of {}", of.name())).on_hover_text(help);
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
                    let (this, name) = (Row::Supply(index), row.end.name());
                    let label = ui.selectable_label(circuit.selected == Some(this), &name);
                    if label.on_hover_text(format!("Feeds {}. Click to show it.", row.end.net)).clicked() {
                        selected = Some(this);
                    }
                    if has_return {
                        return_list(ui, &row.end, &mut row.back, &circuit.grounds, usual.as_deref());
                    }
                    let field = DragValue::new(&mut row.volts).speed(0.05).range(0.01..=1000.0).max_decimals(3).suffix(" V");
                    ui.add(field).accessible_name(format!("Voltage of {name}"));
                    if remove_button(ui, &name) {
                        removed = Some(this);
                    }
                    ui.end_row();
                }
            });
        }

        let why_not = circuit.supplies.is_empty().then_some("Add a supply first");
        group_ui(ui, "Loads", "Add a load", why_not, |ui| {
            let fed = circuit.fed_nets().into_iter().flat_map(|net| ends_of_net(board, net));
            for end in fed.filter(|end| circuit.what_click_does(end) == Click::AddLoad) {
                if ui.button(format!("{}  ({})", end.name(), end.net)).clicked() {
                    added = Some(end.clone());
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
                    let (this, name) = (Row::Load(index), row.end.name());
                    let label = ui.selectable_label(circuit.selected == Some(this), &name);
                    if label.on_hover_text(format!("On {}. Click to show it.", row.end.net)).clicked() {
                        selected = Some(this);
                    }
                    if has_return {
                        return_list(ui, &row.end, &mut row.back, &circuit.grounds, usual.as_deref());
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
            self.canvas.focus = circuit.end_of(row).map(|end| view_around(end.position_m));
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

/// The two terminals of a path. One alone is enough for its mesh.
pub(super) fn path_terminals(ends: &[Option<End>; 2], given: Given, amps: f64, volts: f64) -> Vec<Terminal> {
    let input = |end: &End| match given {
        Given::Current => Terminal::current(end.place.clone(), amps),
        Given::Voltage => Terminal::voltage(end.place.clone(), volts),
    };
    let output = |end: &End| Terminal::voltage(end.place.clone(), 0.0);
    ends[0].as_ref().map(input).into_iter().chain(ends[1].as_ref().map(output)).collect()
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
        Circuit { grounds, ..Circuit::default() }
    }

    fn backs(circuit: &Circuit) -> Vec<String> {
        let all = circuit.supplies.iter().map(|row| &row.back).chain(circuit.loads.iter().map(|row| &row.back));
        all.map(|back| back.as_ref().map_or_else(String::new, End::name)).collect()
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
        assert_eq!(backs(&circuit), ["C1.2", "U2.3", "J1.2"]);
        assert_eq!(circuit.loads.iter().map(|load| load.heats_board).collect::<Vec<_>>(), [true, false]);

        // Ground is where the selected one returns, and a pad that is there already is only selected
        circuit.click(end("J1.1", "+3.3V", 29.0));
        assert_eq!(circuit.selected, None);
        assert_eq!(circuit.what_click_does(&end("U2.9", "GND", 25.0)), Click::Nothing);
        circuit.click(end("U2.1", "+3.3V", 20.0));
        circuit.click(end("U2.9", "GND", 25.0));
        assert_eq!(backs(&circuit), ["C1.2", "U2.9", "J1.2"]);
        assert_eq!(circuit.loads.len(), 2);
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
        assert_eq!((config.supplies.len(), config.loads.len(), config.parts.len()), (1, 1, 1));
        assert!(config.loads[0].back.is_some());
        circuit.has_return = false;
        circuit.parts.clear();
        circuit.add_to(&mut config);
        assert!(config.loads.is_empty() && config.supplies[0].back.is_none());
        assert!(circuit.check().unwrap_err().contains("VDD, which no supply feeds"));
    }

    #[test]
    fn the_name_of_a_net_often_has_its_voltage() {
        let volts = ["+3.3V", "3V3", "VDD_1V8", "+5V", "P12V", "VIN", "V1", "VCC"].map(volts_in_name);
        assert_eq!(volts, [Some(3.3), Some(3.3), Some(1.8), Some(5.0), Some(12.0), None, None, None]);
    }
}
