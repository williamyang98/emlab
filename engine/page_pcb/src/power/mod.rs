//! The Power tab: which current goes into the board and where, what it may reach, and what comes of it. The maps on the
//! board are in [`map`], and the resistors behind them in [`mesh_view`].
//!
//! @design(board_power)

mod map;
mod mesh_view;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod view_tests;

use egui::DragValue;
use job_pool::{JobHandle, Priority, Shared, submit_with};
use visualiser_ui::{
    solver_report::{SolverReport, SolverState, Starts},
    ui::{self, CalculateAction, Tone},
};

use crate::{
    BOARD_MIN_WIDTH, BoardTab, InspectorLeftTab, PcbImportPage,
    board_canvas::HoveredItem,
    count,
    highlight::Highlight,
    ports::{middle, pads, pin_name, pins},
};
use board_power::{AnalyzePower, HeatConfig, Place, PowerConfig, PowerResults, Problem, Terminal};
use map::{Pictures, PowerMap};
use mesh_view::MeshPart;
use pcb_import::{PcbBoard, Polarity};

/// The size of a place on the copper that isn't a pin (metres), such as the tip of a probe.
const SPOT_M: f64 = 0.5e-3;

/// How much of the board is shown around a place that was picked in a list (metres).
const AROUND_M: f64 = 2.0e-3;

const MAX_ROWS: usize = 12;

/// A place on the board that a row of a list is about, and the via there.
type PlaceToShow = ([f64; 2], Option<usize>);

/// Where the current goes in or out.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct End {
    pub(super) place: Place,
    net: String,
    pub(super) position_m: [f64; 2],
    /// In the stackup.
    row: usize,
}

impl End {
    fn name(&self) -> String {
        match &self.place {
            Place::Pin(name) => name.clone(),
            Place::Spot { position_m: [x, y], .. } => format!("({:.2}, {:.2}) mm", x * 1e3, y * 1e3),
        }
    }
}

/// Which of the two the user knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Given {
    Current,
    Voltage,
}

pub(super) struct SolvedPower {
    config: PowerConfig,
    /// The board as it was then: its stackup can be edited since.
    pub(super) board: Shared<PcbBoard>,
    title: String,
    pub(super) results: PowerResults,
    pub(super) pictures: Pictures,
    /// How much of each cell is copper, for each layer of the result.
    copper_shares: Vec<Vec<f32>>,
    /// The nodes and the resistors of the layers.
    network_size: [usize; 2],
    /// Of the power in the copper, what is lost where it is only a few cells wide.
    narrow_share: f64,
}

impl SolvedPower {
    fn new(config: PowerConfig, board: Shared<PcbBoard>, title: String, results: PowerResults) -> Self {
        Self {
            copper_shares: results.layers.iter().map(|layer| layer.sheet.copper_share()).collect(),
            network_size: results.network_size(),
            narrow_share: mesh_view::narrow_share(&results),
            pictures: Pictures::default(),
            config,
            board,
            title,
            results,
        }
    }
}

struct RunningPower {
    config: PowerConfig,
    board: Shared<PcbBoard>,
    title: String,
    job: JobHandle<AnalyzePower>,
}

pub(super) struct PowerTab {
    /// Without nets, nobody knows which copper the current is in.
    has_nets: bool,
    /// Those with two pins or more.
    nets: Vec<String>,
    /// The one whose pins are in the lists.
    net: String,
    /// Where the current goes in, and where it comes out.
    pub(super) ends: [Option<End>; 2],
    given: Given,
    amps: f64,
    volts: f64,
    /// All but the terminals.
    settings: PowerConfig,
    pub(super) map: PowerMap,
    running: Option<RunningPower>,
    pub(super) solved: Option<SolvedPower>,
    error: Option<String>,
    /// Index into [`PowerResults::vias`].
    pub(super) selected_via: Option<usize>,
    selected_part: Option<MeshPart>,
}

impl Default for PowerTab {
    fn default() -> Self {
        Self {
            has_nets: false,
            nets: Vec::new(),
            net: String::new(),
            ends: [None, None],
            given: Given::Current,
            amps: 1.0,
            volts: 0.01,
            settings: PowerConfig::default(),
            map: PowerMap::Temperature,
            running: None,
            solved: None,
            error: None,
            selected_via: None,
            selected_part: None,
        }
    }
}

impl PowerTab {
    /// Starts again with another board. The settings stay.
    pub(super) fn set_board(&mut self, board: &PcbBoard) {
        let mut nets = board.net_names();
        self.has_nets = !nets.is_empty();
        nets.retain(|net| pins(board, net).len() >= 2);
        self.nets = nets;
        self.net.clear();
        self.ends = [None, None];
        self.running = None;
        self.solved = None;
        self.error = None;
        self.clear_selection();
    }

    pub(super) fn clear_selection(&mut self) {
        self.selected_via = None;
        self.selected_part = None;
    }

    /// Selects a part of the mesh, or nothing if it was that one.
    fn select_part(&mut self, part: MeshPart) {
        self.selected_part = (self.selected_part != Some(part)).then_some(part);
    }

    /// The net that the current is in.
    pub(super) fn highlight(&self) -> Highlight {
        let net = self.ends.iter().flatten().next().map_or(&self.net, |end| &end.net);
        if net.is_empty() { Highlight::None } else { Highlight::Nets(vec![net.clone()]) }
    }

    /// Which end a click on `place` picks: first where the current goes in, then where it comes out. With both, it starts
    /// again. `None` clears the only one, if it is clicked again.
    fn next_end(&self, place: &Place) -> Option<usize> {
        match &self.ends {
            [Some(end), None] | [None, Some(end)] if end.place == *place => None,
            [Some(_), None] => Some(1),
            _ => Some(0),
        }
    }

    fn click(&mut self, end: End) {
        match self.next_end(&end.place) {
            Some(index) => {
                if self.ends.iter().all(Option::is_some) {
                    self.ends = [None, None];
                }
                self.net.clone_from(&end.net);
                self.ends[index] = Some(end);
            }
            None => self.ends = [None, None],
        }
    }

    fn title(&self) -> String {
        let name = |end: &Option<End>| end.as_ref().map_or_else(String::new, End::name);
        format!("{} to {}", name(&self.ends[0]), name(&self.ends[1]))
    }

    /// Why the current that is chosen can't be calculated.
    fn check(&self) -> Result<(), String> {
        match &self.ends {
            _ if !self.has_nets => Err("The files of this board name no nets, which the current is followed by".to_owned()),
            [None, _] => Err("Click the pad or copper where the current goes in".to_owned()),
            [_, None] => Err("Click the pad or copper where the current comes out".to_owned()),
            [Some(from), Some(to)] if from.net != to.net => Err(format!(
                "{} is on {} and {} on {}. The current needs one net from end to end",
                from.name(),
                from.net,
                to.name(),
                to.net
            )),
            [Some(from), Some(to)] if from.place == to.place => Err("Pick two different places".to_owned()),
            _ => Ok(()),
        }
    }

    fn config(&self) -> Option<PowerConfig> {
        let [Some(from), Some(to)] = &self.ends else { return None };
        let from = from.place.clone();
        let input = match self.given {
            Given::Current => Terminal::current(from, self.amps),
            Given::Voltage => Terminal::voltage(from, self.volts),
        };
        let terminals = vec![input, Terminal::voltage(to.place.clone(), 0.0)];
        Some(PowerConfig { terminals, ..self.settings.clone() })
    }

    /// Takes the result once it is there. Call it in each frame.
    pub(super) fn poll(&mut self) {
        let Some(result) = self.running.as_mut().and_then(|running| running.job.try_take()) else { return };
        let Some(RunningPower { config, board, title, .. }) = self.running.take() else { return };
        self.clear_selection();
        match result {
            Ok(results) => {
                self.solved = Some(SolvedPower::new(config, board, title, results));
            }
            Err(e) => {
                self.solved = None;
                self.error = Some(e.to_string());
            }
        }
    }

    #[cfg(test)]
    pub(super) fn set_amps(&mut self, amps: f64) {
        self.amps = amps;
    }

    #[cfg(test)]
    pub(super) fn is_running(&self) -> bool {
        self.running.is_some()
    }

    #[cfg(test)]
    pub(super) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

fn milli(value: f64, unit: &str) -> String {
    let (value, prefix) = match value.abs() {
        v if v >= 1.0 || v == 0.0 => (value, ""),
        v if v >= 1e-3 => (value * 1e3, "m"),
        _ => (value * 1e6, "µ"),
    };
    let decimals = if value.abs() >= 100.0 { 0 } else if value.abs() >= 10.0 { 1 } else { 2 };
    format!("{value:.decimals$} {prefix}{unit}")
}

/// How a via stands with its limit.
pub(super) fn load_tone(share: f64) -> Tone {
    match share {
        s if s > 1.0 => Tone::Fail,
        s if s > 0.8 => Tone::Warn,
        _ => Tone::Pass,
    }
}

impl PcbImportPage {
    fn end_of_pin(&self, net: &str, pin: &str) -> Option<End> {
        let (_, layer, pad) = pads(&self.board, net).find(|(name, ..)| name == pin)?;
        let row = self.board.layers[layer].stackup_row;
        Some(End { place: Place::pin(pin), net: net.to_owned(), position_m: middle(pad), row })
    }

    /// The pin under the pointer, or else the spot on the copper of a net.
    fn end_under_pointer(&self) -> Option<End> {
        let pin = self.pads_under_pointer().find_map(|f| self.end_of_pin(f.net.as_deref()?, &pin_name(f)?));
        if pin.is_some() {
            return pin;
        }
        let Some(HoveredItem::Feature { layer_idx, feat_idx }) = self.canvas.hovered_item else { return None };
        let layer = self.board.layers.get(layer_idx)?;
        let feature = layer.features.get(feat_idx).filter(|f| f.polarity == Polarity::Dark)?;
        let position_m = self.canvas.cursor_board_m.filter(|&at| feature.shape.contains_point(at))?;
        let net = feature.net.clone().filter(|net| !net.is_empty())?;
        Some(End { place: Place::Spot { position_m, row: layer.stackup_row, diameter_m: SPOT_M }, net, position_m, row: layer.stackup_row })
    }

    /// The via of the result under the pointer.
    fn power_via_under_pointer(&self) -> Option<usize> {
        let Some(HoveredItem::Drill(drill)) = self.canvas.hovered_item else { return None };
        let vias = &self.power.solved.as_ref()?.results.vias;
        vias.iter().position(|via| via.drill == drill)
    }

    /// A click on the Power tab: on a pad it picks where the current goes in or out, on a via of the result the via, and
    /// on other copper a spot. Beside everything, nothing is selected any more.
    pub(super) fn click_on_power_board(&mut self) {
        self.clear_highlight();
        let is_on_pin = self.pads_under_pointer().next().is_some();
        if let Some(via) = self.power_via_under_pointer().filter(|_| !is_on_pin) {
            let is_same = self.power.selected_via == Some(via);
            self.power.selected_via = (!is_same).then_some(via);
        } else if let Some(end) = self.end_under_pointer() {
            self.power.click(end);
        } else {
            self.power.clear_selection();
        }
    }

    /// What is under the pointer, and what a click on it does.
    pub(super) fn power_hint(&self) -> Option<String> {
        let is_on_pin = self.pads_under_pointer().next().is_some();
        if let Some(via) = self.power_via_under_pointer().filter(|_| !is_on_pin) {
            return self.via_text(via);
        }
        let end = self.end_under_pointer();
        let value = self.power_map_value();
        if end.is_none() && value.is_none() {
            return None;
        }
        let mut parts = Vec::from_iter(value);
        if let Some(end) = end {
            if let Place::Pin(pin) = &end.place {
                parts.push(pin.clone());
            }
            parts.push(end.net.clone());
            let does = match self.power.next_end(&end.place) {
                Some(0) => "click: current in",
                Some(_) => "click: current out",
                None => "click to clear",
            };
            parts.push(does.to_owned());
        }
        Some(parts.join(" · "))
    }

    /// The current in a via of the result, with its limit.
    pub(super) fn via_text(&self, via: usize) -> Option<String> {
        let via = self.power.solved.as_ref()?.results.vias.get(via)?;
        let mut text = format!("{} of {} allowed", milli(via.current_a, "A"), milli(via.limit_a, "A"));
        if let Some(celsius) = via.temperature_c {
            text += &format!(" · {celsius:.1} °C");
        }
        Some(text)
    }

    /// What there is to say about the result, after the description of the board.
    pub(super) fn power_description(&self) -> String {
        let name = |i: usize| self.power.ends[i].as_ref().map_or_else(|| "not picked yet".to_owned(), End::name);
        let mut text = format!(". Current in: {}, out: {}", name(0), name(1));
        if let Some(solved) = &self.power.solved {
            text += &format!(
                ". Map: {}. {} with current, {}",
                self.power.map.label(),
                count(solved.results.vias.len(), "via"),
                count(solved.results.problems.len(), "problem")
            );
        }
        text
    }

    pub(super) fn is_power_outdated(&self, solved: &SolvedPower) -> bool {
        self.power.config().as_ref() != Some(&solved.config) || solved.board.stackup != self.board.stackup
    }

    pub(super) fn start_power(&mut self, ctx: &egui::Context) {
        let Some(config) = self.power.config() else { return };
        // Another board clears the results, and only the stackup can be edited
        let earlier = self.power.solved.as_ref().map(|solved| &solved.board);
        let copy = earlier.filter(|board| board.stackup == self.board.stackup).cloned();
        let board = copy.unwrap_or_else(|| self.board.clone().into());
        let ctx = ctx.clone();
        let job = submit_with(Priority::First, AnalyzePower { board: board.clone(), config: config.clone() })
            .on_done(move || ctx.request_repaint());
        self.power.error = None;
        self.power.running = Some(RunningPower { config, board, title: self.power.title(), job });
    }

    pub(super) fn power_tab_ui(&mut self, ui: &mut egui::Ui) {
        const RESULTS_MIN_WIDTH: f32 = 290.0;
        ui::Split::left("pcb_power:layers")
            .default_size(250.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH + RESULTS_MIN_WIDTH)
            .show(ui, |ui| {
                self.board_tabs_ui(ui, &[InspectorLeftTab::Layers, InspectorLeftTab::Search]);
            });
        ui::Split::right("pcb_power:results")
            .default_size(330.0)
            .min_size(RESULTS_MIN_WIDTH)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_power:results_scroll", |ui| {
                    self.current_panel_ui(ui);
                    self.limits_panel_ui(ui);
                    self.incomplete_board_ui(ui);
                    if self.power.map == PowerMap::Mesh {
                        self.mesh_panel_ui(ui);
                    }
                    self.power_result_ui(ui);
                });
            });
        ui::main_area(ui, |ui| self.board_canvas_ui(ui, BoardTab::Power));
    }

    fn current_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel(ui, "Current", |ui| {
            self.end_rows_ui(ui);
            let power = &mut self.power;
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

            ui.add_space(6.0);
            let valid = self.power.check();
            let right_to_left = egui::Layout::right_to_left(egui::Align::Center);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 28.0), right_to_left, |ui| {
                let is_running = self.power.running.is_some();
                match ui::calculate_button(ui, is_running, &valid) {
                    Some(CalculateAction::Calculate) => self.start_power(ui.ctx()),
                    Some(CalculateAction::Cancel) => self.power.running = None,
                    None if is_running => {
                        ui.spinner();
                    }
                    None => {}
                }
            });
            if let Err(why) = valid {
                ui.weak(why);
            }
            if let Some(error) = &self.power.error {
                ui::tone_label(ui, Tone::Fail, error);
            }
        });
    }

    /// The net, and its pins that the current goes in and out at.
    fn end_rows_ui(&mut self, ui: &mut egui::Ui) {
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
        let pins = pins(&self.board, &net);
        if net != self.power.net {
            self.power.ends = match &pins[..] {
                [from, to] => [self.end_of_pin(&net, from), self.end_of_pin(&net, to)],
                _ => [None, None],
            };
            self.power.net = net;
        }
        let mut picked = None;
        for (i, label) in ["In", "Out"].into_iter().enumerate() {
            let help = [
                "Where the current enters the board, such as a connector or the output of a regulator. The first click on \
                 the board picks it: a pad, or any other copper.",
                "Where the current leaves the board, such as the pin of a load. The second click picks it.",
            ][i];
            let current = self.power.ends[i].as_ref();
            let text = current.map_or_else(|| "click a pad".to_owned(), End::name);
            ui::setting_row(ui, label, help, |ui| {
                egui::ComboBox::from_id_salt(("pcb_power:end", i))
                    .selected_text(text)
                    .show_ui(ui, |ui| {
                        for pin in &pins {
                            let is_current = current.is_some_and(|end| end.place == Place::pin(pin));
                            if ui.selectable_label(is_current, pin).clicked() {
                                picked = Some((i, pin.clone()));
                            }
                        }
                    })
                    .response
            });
        }
        if let Some((i, pin)) = picked {
            self.power.ends[i] = self.end_of_pin(&self.power.net, &pin);
        }
    }

    fn limits_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui::folded_panel(ui, "pcb_power:limits", "Cooling and Limits", |ui| {
            let PowerConfig { heat, limits, plating_m, .. } = &mut self.power.settings;
            let HeatConfig { ambient_c, to_air_w_m2k, .. } = heat.get_or_insert_default();
            let help = "The temperature of the air around the board";
            let field = DragValue::new(ambient_c).speed(0.5).range(-60.0..=150.0).suffix(" °C");
            ui::setting_row(ui, "Air", help, |ui| ui.add(field));
            let help = "How much heat each side of the board gives off to the air, for each square metre and degree. The \
                        temperature depends on it the most. Still air is about 5 to 15, a fan 20 to 50.";
            let mut to_air = to_air_w_m2k[0];
            let field = DragValue::new(&mut to_air).speed(0.2).range(1.0..=500.0).suffix(" W/m²K");
            if ui::setting_row(ui, "Cooling", help, |ui| ui.add(field)).changed() {
                *to_air_w_m2k = [to_air; 2];
            }
            let help = "The hottest place of the board may reach this. Usual FR-4 softens from about 130 °C.";
            let field = DragValue::new(&mut limits.temperature_c).speed(0.5).range(0.0..=300.0).suffix(" °C");
            ui::setting_row(ui, "Max temperature", help, |ui| ui.add(field));
            let help = "How much a via may warm up by its own current. IPC-2221 gives the current for that, without the planes \
                        that cool it. More lets each via carry more.";
            let field = DragValue::new(&mut limits.via_rise_k).speed(0.2).range(1.0..=100.0).suffix(" K");
            ui::setting_row(ui, "Via warming", help, |ui| ui.add(field));
            let help = "The voltage that may be lost between the two places. 0 is any.";
            let mut drop_mv = 1e3 * limits.drop_v.unwrap_or(0.0);
            let field = DragValue::new(&mut drop_mv).speed(0.5).range(0.0..=1e5).suffix(" mV");
            if ui::setting_row(ui, "Max drop", help, |ui| ui.add(field)).changed() {
                limits.drop_v = (drop_mv > 0.0).then_some(1e-3 * drop_mv);
            }
            let help = "The thickness of the copper in the vias. Most board makers plate 18 to 25 µm.";
            let mut plating_um = 1e6 * *plating_m;
            let field = DragValue::new(&mut plating_um).speed(0.2).range(5.0..=100.0).suffix(" µm");
            if ui::setting_row(ui, "Via plating", help, |ui| ui.add(field)).changed() {
                *plating_m = 1e-6 * plating_um;
            }
        });
    }

    fn power_result_ui(&mut self, ui: &mut egui::Ui) {
        let Some(solved) = &self.power.solved else { return };
        let is_outdated = self.is_power_outdated(solved);
        let results = &solved.results;
        let mut picked = None;
        ui::title_bar(ui, "Result", |ui| {
            if is_outdated {
                let help = "The places, the settings or the stackup have changed. Calculate it again.";
                ui::tone_chip(ui, Tone::Warn, "Outdated").on_hover_text(help);
            }
        });
        ui::panel_body(ui, |ui| {
            ui.strong(&solved.title);
            if let [from, to] = &results.terminals[..] {
                let mut rows = vec![
                    ("Current", milli(from.current_a, "A")),
                    ("Voltage lost", milli(from.voltage_v - to.voltage_v, "V")),
                    ("Resistance", milli(results.resistance_ohm(0, 1), "Ω")),
                    ("Power lost", milli(results.total_w(), "W")),
                    ("of it in vias", milli(results.vias_w, "W")),
                ];
                if let Some(heat) = &results.heat {
                    let celsius = heat.hottest.celsius;
                    let ambient_c = solved.config.heat.as_ref().map_or(0.0, |heat| heat.ambient_c);
                    rows.push(("Hottest", format!("{celsius:.1} °C, {:.1} K above the air", celsius - ambient_c)));
                }
                if let Some(headroom) = results.headroom {
                    let amps = milli(from.current_a * headroom, "A");
                    rows.push(("Could carry", format!("about {amps}, {headroom:.2} times as much")));
                }
                ui::info_grid(ui, "pcb_power:numbers", rows);
            }
        });

        ui::panel(ui, "Problems", |ui| {
            if results.problems.is_empty() {
                ui::tone_label(ui, Tone::Pass, "None, all is within the limits");
            }
            for problem in results.problems.iter().take(MAX_ROWS) {
                let (text, place) = self.problem_row(solved, problem);
                let text = egui::RichText::new(text).color(Tone::Fail.in_ui(ui));
                let Some((at, via)) = place else {
                    ui.label(text);
                    continue;
                };
                let row = ui.add(egui::Button::selectable(via.is_some() && via == self.power.selected_via, text).truncate());
                if row.on_hover_text(format!("{problem}\nClick to show it on the board")).clicked() {
                    picked = Some((at, via));
                }
            }
            more_ui(ui, results.problems.len());
        });

        if !results.vias.is_empty() {
            ui::panel(ui, "Vias", |ui| {
                egui::Grid::new("pcb_power:vias").num_columns(4).striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                    for title in ["At (mm)", "Current", "Of limit", "°C"] {
                        ui.weak(title);
                    }
                    ui.end_row();
                    for (i, via) in results.vias.iter().take(MAX_ROWS).enumerate() {
                        let [x, y] = via.position_m.map(|x| 1e3 * x);
                        let is_selected = self.power.selected_via == Some(i);
                        let row = ui.selectable_label(is_selected, format!("{x:.2}, {y:.2}"));
                        if row.on_hover_text("Show this via on the board").clicked() {
                            picked = Some((via.position_m, Some(i)));
                        }
                        ui.label(milli(via.current_a, "A"));
                        let share = via.current_a / via.limit_a;
                        ui::tone_label(ui, load_tone(share), format!("{:.0} %", 100.0 * share));
                        ui.label(via.temperature_c.map_or_else(String::new, |celsius| format!("{celsius:.0}")));
                        ui.end_row();
                    }
                });
                more_ui(ui, results.vias.len());
            });
        }
        if let Some(([x, y], via)) = picked {
            self.power.selected_via = via;
            self.canvas.focus = Some(([x - AROUND_M, y - AROUND_M], [x + AROUND_M, y + AROUND_M]));
        }
    }

    /// What a problem is in a few words, with where it is and its via.
    fn problem_row(&self, solved: &SolvedPower, problem: &Problem) -> (String, Option<PlaceToShow>) {
        match problem {
            Problem::Runaway => ("It heats up without end".to_owned(), None),
            Problem::TooHot { hottest, limit_c } => {
                let layer = solved.board.layer_by_row(hottest.row).map_or("the board", |layer| layer.name.as_str());
                let text = format!("{:.0} °C on {layer}, above {limit_c:.0} °C", hottest.celsius);
                (text, Some((hottest.position_m, None)))
            }
            Problem::ViaCurrent { via } => {
                let index = solved.results.vias.iter().position(|other| other.drill == via.drill);
                let text = format!("{} in a via, above {}", milli(via.current_a, "A"), milli(via.limit_a, "A"));
                (text, Some((via.position_m, index)))
            }
            Problem::Drop { drop_v, limit_v, .. } => {
                (format!("{} lost, above {}", milli(*drop_v, "V"), milli(*limit_v, "V")), None)
            }
        }
    }

    pub(super) fn power_report(&self) -> SolverReport {
        let state = if let Some(running) = &self.power.running {
            let is_of_now = self.power.config().as_ref() == Some(&running.config);
            let other = (!is_of_now).then(|| running.title.clone());
            SolverState::Running { fraction: None, is_paused: false, other }
        } else if let Err(why) = self.power.check() {
            SolverState::Impossible(why)
        } else if let Some(why) = &self.power.error {
            SolverState::Failed(why.clone())
        } else {
            match &self.power.solved {
                None => SolverState::NotStarted,
                Some(solved) if self.is_power_outdated(solved) => {
                    SolverState::Outdated("the places, the settings or the stackup".to_owned())
                }
                Some(_) => SolverState::Done,
            }
        };
        SolverReport { name: "Power", is_quick: false, starts: Starts::With("Calculate"), state }
    }
}

fn more_ui(ui: &mut egui::Ui, rows: usize) {
    if rows > MAX_ROWS {
        ui.weak(format!("and {} more", rows - MAX_ROWS));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(pin: &str, net: &str) -> End {
        End { place: Place::pin(pin), net: net.to_owned(), position_m: [0.0; 2], row: 0 }
    }

    fn after(clicks: &[End]) -> PowerTab {
        let mut tab = PowerTab { has_nets: true, ..PowerTab::default() };
        clicks.iter().for_each(|end| tab.click(end.clone()));
        tab
    }

    #[test]
    fn clicks_pick_in_then_out_then_start_again() {
        let [a, b, c] = ["J1.1", "U1.4", "U2.7"].map(|pin| end(pin, "VIN"));
        assert_eq!(after(std::slice::from_ref(&a)).ends, [Some(a.clone()), None]);
        assert_eq!(after(&[a.clone(), b.clone()]).ends, [Some(a.clone()), Some(b.clone())]);
        assert_eq!(after(&[a.clone(), b, c.clone()]).ends, [Some(c), None]);
        assert_eq!(after(&[a.clone(), a]).ends, [None, None]);
    }

    #[test]
    fn it_says_what_is_missing() {
        let why = |clicks: &[End]| after(clicks).check().unwrap_err();
        assert!(PowerTab::default().check().unwrap_err().contains("no nets"));
        assert!(why(&[]).contains("goes in"));
        assert!(why(&[end("J1.1", "VIN")]).contains("comes out"));
        assert!(why(&[end("J1.1", "VIN"), end("U1.2", "GND")]).contains("U1.2 on GND"));
        assert_eq!(after(&[end("J1.1", "VIN"), end("U1.4", "VIN")]).check(), Ok(()));
    }

    #[test]
    fn numbers_have_a_unit_that_fits() {
        let texts = [0.0, 2.5, 0.0123, 4.56e-6, 0.99999, 123.4].map(|value| milli(value, "A"));
        assert_eq!(texts, ["0.00 A", "2.50 A", "12.3 mA", "4.56 µA", "1000 mA", "123 A"]);
    }
}
