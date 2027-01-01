//! What comes of a current: the verdict beside the board, and the tables of loads, vias and problems below it.

use board_power::{Feed, PinResult, Place, PortResult, PowerResults, Problem};
use egui_extras::{Column, TableBuilder};
use visualiser_ui::ui::{self, Tone};

use super::{End, SolvedPower, load_tone, milli, view_around};
use crate::{PcbImportPage, count};

const ROW_HEIGHT: f32 = 24.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResultTab {
    Loads,
    Vias,
    Problems,
    Mesh,
}

impl ResultTab {
    const ALL: [Self; 4] = [Self::Loads, Self::Vias, Self::Problems, Self::Mesh];

    /// Whether a result has something to show there.
    pub(super) fn is_of(self, results: &PowerResults) -> bool {
        match self {
            Self::Loads => results.loads().next().is_some(),
            Self::Vias | Self::Problems | Self::Mesh => true,
        }
    }

    pub(super) fn first_of(results: &PowerResults) -> Self {
        if Self::Loads.is_of(results) { Self::Loads } else { Self::Vias }
    }

    fn title(self, results: Option<&PowerResults>) -> String {
        let (name, rows) = match self {
            Self::Loads => ("Loads", results.map(|results| results.loads().count())),
            Self::Vias => ("Vias", results.map(|results| results.vias.len())),
            Self::Problems => ("Problems", results.map(|results| results.problems.len())),
            Self::Mesh => ("Mesh", None),
        };
        rows.map_or_else(|| name.to_owned(), |rows| format!("{name} ({rows})"))
    }
}

/// What a click in a table shows on the board.
#[derive(Clone, Copy)]
struct Picked {
    at: [f64; 2],
    via: Option<usize>,
}

/// The share of the voltage of its supply that a load lacks.
fn share_lost(feed: &Feed) -> f64 {
    feed.lost_v() / feed.supply_v
}

fn pin_text(pin: &PinResult) -> String {
    format!("{}, {}", pin.label, milli(pin.current_a.abs(), "A"))
}

/// What each pin of a supply or a load carries.
fn all_pins(port: &PortResult) -> String {
    let side = |title: &str, pins: &[PinResult]| {
        let pins: Vec<String> = pins.iter().map(pin_text).collect();
        format!("{title}:\n{}", pins.join("\n"))
    };
    let back = port.minus.as_ref().map(|minus| side("Back", &minus.pins));
    [side("There", &port.plus.pins)].into_iter().chain(back).collect::<Vec<_>>().join("\n")
}

fn percent(share: f64) -> String {
    let percent = 100.0 * share;
    if percent < 1.0 { format!("{percent:.2} %") } else { format!("{percent:.1} %") }
}

/// A table of `rows`, where `add_cell` draws a cell from its row and column. `titles` have a name and a help text each.
fn table(
    ui: &mut egui::Ui,
    id: &str,
    titles: &[(&str, &str)],
    widths: &[f32],
    rows: usize,
    mut add_cell: impl FnMut(&mut egui::Ui, usize, usize),
) {
    let mut table = TableBuilder::new(ui)
        .id_salt(id)
        .striped(true)
        .auto_shrink(false)
        .cell_layout(egui::Layout::left_to_right(egui::Align::Center));
    for &width in widths {
        table = table.column(Column::initial(width).at_least(40.0).clip(true).resizable(true));
    }
    let table = table.header(ROW_HEIGHT, |mut header| {
        for (title, help) in titles {
            header.col(|ui| {
                ui.add_space(4.0);
                let title = ui.weak(*title);
                if !help.is_empty() {
                    title.on_hover_text(*help);
                }
            });
        }
    });
    table.body(|body| {
        body.rows(ROW_HEIGHT, rows, |mut row| {
            let index = row.index();
            for column in 0..titles.len() {
                row.col(|ui| {
                    ui.add_space(4.0);
                    add_cell(ui, index, column);
                });
            }
        });
    });
}

impl PcbImportPage {
    /// Whether all is well, and the few numbers that say how far it is from not being so.
    pub(super) fn verdict_ui(&mut self, ui: &mut egui::Ui) {
        let Some(solved) = &self.power.solved else { return };
        let is_outdated = self.is_power_outdated(solved);
        let results = &solved.results;
        ui::title_bar(ui, "Result", |ui| {
            if is_outdated {
                let help = "What is on the board, the settings or the stackup have changed. Calculate it again.";
                ui::tone_chip(ui, Tone::Warn, "Outdated").on_hover_text(help);
            }
        });
        let mut opened = None;
        ui::panel_body(ui, |ui| {
            ui.strong(&solved.title);
            if results.problems.is_empty() {
                ui::tone_label(ui, Tone::Pass, "Within all limits");
            } else {
                let text = egui::RichText::new(count(results.problems.len(), "problem")).color(Tone::Fail.in_ui(ui)).strong();
                let button = ui.add(egui::Button::selectable(false, text));
                if button.on_hover_text("List them below the board").clicked() {
                    opened = Some(ResultTab::Problems);
                }
            }
            ui::info_grid(ui, "pcb_power:numbers", verdict_rows(solved));
        });
        if let Some(tab) = opened {
            self.power.tab = tab;
        }
    }

    /// The tabs below the board.
    pub(super) fn results_ui(&mut self, ui: &mut egui::Ui) {
        let results = self.power.solved.as_ref().map(|solved| &solved.results);
        let is_there = |tab: ResultTab| tab == ResultTab::Mesh || results.is_some_and(|results| tab.is_of(results));
        let shown = if is_there(self.power.tab) { self.power.tab } else { ResultTab::Mesh };
        let mut opened = shown;
        ui::page_tabs(ui, |ui| {
            for tab in ResultTab::ALL.into_iter().filter(|&tab| is_there(tab)) {
                if ui::tab(ui, tab == shown, tab.title(results)).clicked() {
                    opened = tab;
                }
            }
        });
        self.power.tab = opened;
        let mut picked = None;
        ui::padded(ui, |ui| match (&self.power.solved, opened) {
            (Some(solved), ResultTab::Loads) => picked = self.loads_table_ui(ui, solved),
            (Some(solved), ResultTab::Vias) => picked = self.vias_table_ui(ui, &solved.results),
            (Some(solved), ResultTab::Problems) => picked = self.problems_list_ui(ui, solved),
            _ => {
                egui::ScrollArea::vertical().id_salt("pcb_power:mesh_scroll").auto_shrink(false).show(ui, |ui| self.mesh_tab_ui(ui));
            }
        });
        if let Some(Picked { at, via }) = picked {
            self.power.selected_via = via;
            self.canvas.focus = Some(view_around(at));
        }
    }

    fn loads_table_ui(&self, ui: &mut egui::Ui, solved: &SolvedPower) -> Option<Picked> {
        let results = &solved.results;
        let titles = [
            ("Load", ""),
            ("Net", ""),
            ("Draws", ""),
            ("Gets", "The voltage between its pin and its return"),
            ("Lost there", "On the way from the supply, with the parts on it"),
            ("Lost back", "On the way back through ground"),
            ("In all", "Of the voltage of the supply"),
            ("Busiest pin", "The one of its pins that carries the most. Point at it to see them all."),
            ("Heat", "What it turns into heat on the board"),
        ];
        let loads: Vec<(usize, &PortResult, &Feed)> =
            results.ports.iter().enumerate().filter_map(|(index, port)| Some((index, port, port.feed.as_ref()?))).collect();
        let mut picked = None;
        let limit = solved.config.limits.drop_v;
        table(ui, "pcb_power:loads_table", &titles, &[80.0, 70.0, 65.0, 70.0, 75.0, 75.0, 60.0, 125.0, 60.0], loads.len(), |ui, row, column| {
            let (index, load, feed) = loads[row];
            match column {
                0 => {
                    let name = ui.selectable_label(false, &load.label);
                    if name.on_hover_text("Show it on the board").clicked() {
                        picked = self.position_of(solved, index).map(|at| Picked { at, via: None });
                    }
                }
                1 => _ = ui.label(&load.plus.net),
                2 => _ = ui.label(milli(-load.current_a, "A")),
                3 => _ = ui.label(format!("{:.3} V", load.voltage_v)),
                4 => _ = ui.label(milli(feed.lost_out_v, "V")),
                5 => _ = ui.label(if solved.has_return() { milli(feed.lost_back_v, "V") } else { "not solved".to_owned() }),
                6 => match limit {
                    Some(limit) => _ = ui::tone_label(ui, load_tone(feed.lost_v() / limit), percent(share_lost(feed))),
                    None => _ = ui.label(percent(share_lost(feed))),
                },
                7 => {
                    if let Some(pin) = load.busiest_pin() {
                        ui.label(pin_text(pin)).on_hover_text(all_pins(load));
                    }
                }
                _ => _ = ui.label(if load.heat_w > 0.0 { milli(load.heat_w, "W") } else { "none".to_owned() }),
            }
        });
        picked
    }

    fn vias_table_ui(&self, ui: &mut egui::Ui, results: &PowerResults) -> Option<Picked> {
        let titles = [
            ("At (mm)", ""),
            ("Net", ""),
            ("Hole", "The diameter of the drill"),
            ("Current", "Between the two layers where it carries the most"),
            ("Limit", "From IPC-2221, or as it was set"),
            ("Of limit", ""),
            ("Lost", "The power that it turns into heat"),
            ("Temperature", "Where it is hottest"),
        ];
        let mut picked = None;
        table(ui, "pcb_power:vias_table", &titles, &[110.0, 90.0, 70.0, 75.0, 75.0, 65.0, 75.0, 85.0], results.vias.len(), |ui, row, column| {
            let via = &results.vias[row];
            let share = via.current_a / via.limit_a;
            match column {
                0 => {
                    let [x, y] = via.position_m.map(|x| 1e3 * x);
                    let place = ui.selectable_label(self.power.selected_via == Some(row), format!("{x:.2}, {y:.2}"));
                    if place.on_hover_text("Show this via on the board").clicked() {
                        picked = Some(Picked { at: via.position_m, via: Some(row) });
                    }
                }
                1 => _ = ui.label(&via.net),
                2 => _ = ui.label(format!("{:.2} mm", 1e3 * via.drill_diameter_m)),
                3 => _ = ui.label(milli(via.current_a, "A")),
                4 => _ = ui.label(milli(via.limit_a, "A")),
                5 => _ = ui::tone_label(ui, load_tone(share), format!("{:.0} %", 100.0 * share)),
                6 => _ = ui.label(milli(via.power_w, "W")),
                _ => _ = ui.label(via.temperature_c.map_or_else(String::new, |celsius| format!("{celsius:.1} °C"))),
            }
        });
        picked
    }

    fn problems_list_ui(&self, ui: &mut egui::Ui, solved: &SolvedPower) -> Option<Picked> {
        let problems = &solved.results.problems;
        if problems.is_empty() {
            ui::tone_label(ui, Tone::Pass, "None, all is within the limits");
            return None;
        }
        let mut picked = None;
        egui::ScrollArea::vertical().id_salt("pcb_power:problems").auto_shrink(false).show_rows(ui, ROW_HEIGHT, problems.len(), |ui, rows| {
            for problem in &problems[rows] {
                let (text, place) = self.problem_row(solved, problem);
                let text = egui::RichText::new(text).color(Tone::Fail.in_ui(ui));
                let Some(place) = place else {
                    ui.label(text);
                    continue;
                };
                let is_selected = place.via.is_some() && place.via == self.power.selected_via;
                let row = ui.add(egui::Button::selectable(is_selected, text).truncate());
                if row.on_hover_text(format!("{problem}\nClick to show it on the board")).clicked() {
                    picked = Some(place);
                }
            }
        });
        picked
    }

    /// What a problem is in a few words, and where.
    fn problem_row(&self, solved: &SolvedPower, problem: &Problem) -> (String, Option<Picked>) {
        match problem {
            Problem::Runaway => ("It heats up without end".to_owned(), None),
            Problem::TooHot { hottest, limit_c } => {
                let layer = solved.board.layer_by_row(hottest.row).map_or("the board", |layer| layer.name.as_str());
                let text = format!("{:.0} °C on {layer}, above {limit_c:.0} °C", hottest.celsius);
                (text, Some(Picked { at: hottest.position_m, via: None }))
            }
            Problem::ViaCurrent { via } => {
                let index = solved.results.vias.iter().position(|other| other.drill == via.drill);
                let [x, y] = via.position_m.map(|x| 1e3 * x);
                let amps = [via.current_a, via.limit_a].map(|amps| milli(amps, "A"));
                let text = format!("{} in the via of {} at {x:.2}, {y:.2}, above {}", amps[0], via.net, amps[1]);
                (text, Some(Picked { at: via.position_m, via: index }))
            }
            Problem::Drop { drop_v, limit_v, net } => {
                (format!("{} lost along {net}, above {}", milli(*drop_v, "V"), milli(*limit_v, "V")), None)
            }
            Problem::LoadDrop { load, feed, limit_v } => {
                let text = format!("{} lost on the way to {} and back, above {}", milli(feed.lost_v(), "V"), load.label, milli(*limit_v, "V"));
                let index = solved.results.ports.iter().position(|port| port.label == load.label && port.feed.is_some());
                let at = index.and_then(|index| self.position_of(solved, index));
                (text, at.map(|at| Picked { at, via: None }))
            }
        }
    }

    /// Of the first pin of a port.
    fn position_of(&self, solved: &SolvedPower, port: usize) -> Option<[f64; 2]> {
        match solved.config.ports.get(port)?.plus.first()? {
            Place::Pin(pin) => self.end_of_pin(&solved.results.ports[port].plus.net, pin).map(|End { position_m, .. }| position_m),
            Place::Spot { position_m, .. } => Some(*position_m),
            Place::Part(_) => None,
        }
    }
}

fn verdict_rows(solved: &SolvedPower) -> Vec<(&'static str, String)> {
    let results = &solved.results;
    let mut rows = Vec::new();
    if let Some((load, feed)) = results.loads().max_by(|(_, a), (_, b)| share_lost(a).total_cmp(&share_lost(b))) {
        rows.push(("Weakest load", load.label.clone()));
        rows.push(("It gets", format!("{:.3} V, {} lost", load.voltage_v, percent(share_lost(feed)))));
        let amps: f64 = results.loads().map(|(load, _)| -load.current_a).sum();
        rows.push(("All loads", milli(amps, "A")));
        // Also those of the supplies
        let busiest = results.ports.iter().filter_map(PortResult::busiest_pin);
        rows.extend(busiest.max_by(|a, b| a.current_a.abs().total_cmp(&b.current_a.abs())).map(|pin| ("Busiest pin", pin_text(pin))));
    } else if let [port, ..] = &results.ports[..] {
        rows.push(("Current", milli(port.current_a, "A")));
        rows.push(("Voltage lost", milli(port.voltage_v, "V")));
        rows.push(("Resistance", milli(results.resistance_ohm(0), "Ω")));
    }
    rows.push(("Lost in copper", format!("{}, {} of it in vias", milli(results.copper_w + results.vias_w, "W"), milli(results.vias_w, "W"))));
    if !results.parts.is_empty() {
        rows.push(("Lost in parts", milli(results.parts.iter().map(|part| part.power_w).sum(), "W")));
    }
    let heat_of_loads: f64 = results.ports.iter().map(|port| port.heat_w).sum();
    if heat_of_loads > 0.0 {
        rows.push(("Heat of loads", milli(heat_of_loads, "W")));
    }
    if let Some(heat) = &results.heat {
        let celsius = heat.hottest.celsius;
        let ambient_c = solved.config.heat.as_ref().map_or(0.0, |heat| heat.ambient_c);
        rows.push(("Hottest", format!("{celsius:.1} °C, {:.1} K above the air", celsius - ambient_c)));
    }
    if let Some(headroom) = results.headroom {
        // The loads heat the board whatever the copper does, so only the vias are known to carry more
        let what = if heat_of_loads > 0.0 { "Vias could carry" } else { "Could carry" };
        rows.push((what, format!("about {headroom:.2} times as much")));
    }
    rows
}
