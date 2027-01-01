//! DC Power: what is put on the board is in [`setup`], what comes of it in [`outcome`], the maps on the board in [`map`], the
//! tab with all numbers in [`results`], the choice of a solver in [`solver_panel`], and the one with the resistors behind them in [`mesh_view`]. This runs the solver and
//! says what a click does.
//!
//! @design(analysis/board_power#on-the-page)

mod map;
mod mesh_view;
mod sight;
mod outcome;
mod results;
mod setup;
mod solver_panel;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod view_tests;

use egui::DragValue;
use gpu_common::profiler::{self, ProfileSession};
use job_pool::{JobHandle, Priority, Shared, submit_with};
use visualiser_ui::{
    solver_report::{SolverReport, SolverState, Starts},
    ui::{self, CalculateAction, Tone},
};

use crate::{
    count,
    BOARD_MIN_WIDTH, BoardTab, InspectorLeftTab, PcbImportPage, Tool, ToolTab,
    board_canvas::HoveredItem,
    highlight::Highlight,
    ports::{middle, pads, pin_name, pins},
    search::Bounds,
};
use board_power::{AnalyzePower, CopperUse, Drive, HeatConfig, Limits, MeshPower, MethodChoice, Place, PowerConfig, PowerMesh, PowerResults};
use map::{Pictures, PowerMap};
use mesh_view::{MeshPart, Network};
use outcome::ResultTab;
use setup::{Circuit, Click, Row, Task, label_of, path_port};
use pcb_import::{PcbBoard, Polarity, path::{is_mounting_pad, part_of}};

/// The size of a place on the copper that isn't a pin (metres), such as the tip of a probe.
const SPOT_M: f64 = 0.5e-3;

/// How much of the board is shown around a place that was picked in a list (metres).
const AROUND_M: f64 = 2.0e-3;

/// The part of the board around a place.
fn view_around([x, y]: [f64; 2]) -> Bounds {
    ([x - AROUND_M, y - AROUND_M], [x + AROUND_M, y + AROUND_M])
}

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
            Place::Pin(name) | Place::Part(name) => name.clone(),
            Place::Spot { position_m: [x, y], .. } => format!("({:.2}, {:.2}) mm", x * 1e3, y * 1e3),
        }
    }

    /// `U4` of the pin `U4.29`.
    fn part(&self) -> Option<&str> {
        if let Place::Pin(pin) = &self.place { Some(part_of(pin)) } else { None }
    }

    /// Whether it only holds its part to the board, so that no current goes through it.
    fn is_mounting_pad(&self) -> bool {
        matches!(&self.place, Place::Pin(pin) if is_mounting_pad(pin))
    }

    /// Whether both are of one part, and on one net.
    fn is_beside(&self, other: &Self) -> bool {
        self.part().is_some() && self.part() == other.part() && self.net == other.net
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
    /// What each net does on each layer.
    copper: Vec<CopperUse>,
}

impl SolvedPower {
    fn new(config: PowerConfig, board: Shared<PcbBoard>, title: String, results: PowerResults) -> Self {
        Self {
            copper_shares: results.layers.iter().map(|layer| layer.sheet.copper_share()).collect(),
            network_size: results.network_size(),
            narrow_share: mesh_view::narrow_share(&results),
            copper: results.copper_use(),
            pictures: Pictures::default(),
            config,
            board,
            title,
            results,
        }
    }
}

/// The mesh of what is chosen, before it is solved.
pub(super) struct PreviewedMesh {
    board: Shared<PcbBoard>,
    mesh: PowerMesh,
    copper_shares: Vec<Vec<f32>>,
    network_size: [usize; 2],
    /// How well each cell of the heat network conducts along the board (W/K), for each of its layers.
    heat_conductances: Vec<Vec<f32>>,
    pictures: Pictures,
}

impl PreviewedMesh {
    fn new(board: Shared<PcbBoard>, mesh: PowerMesh) -> Self {
        Self {
            copper_shares: mesh.layers.iter().map(|layer| layer.sheet.copper_share()).collect(),
            network_size: mesh.network_size(),
            heat_conductances: mesh.heat.iter().flat_map(|heat| &heat.layers).map(mesh_view::conductances).collect(),
            pictures: Pictures::default(),
            board,
            mesh,
        }
    }
}

/// The mesh follows what is chosen, as soon as somebody looks at it.
#[derive(Default)]
struct MeshOfChoice {
    /// What the last one was made for, and the board with the stackup that it had.
    made: Option<(PowerConfig, Shared<PcbBoard>, Result<PreviewedMesh, String>)>,
    running: Option<(PowerConfig, Shared<PcbBoard>, JobHandle<MeshPower>)>,
}

/// A config with only what its mesh depends on. Currents, voltages, the air and how it is
/// solved don't change it.
fn mesh_key(config: &PowerConfig) -> PowerConfig {
    let mut key = PowerConfig { limits: Limits::default(), method: MethodChoice::default(), ..config.clone() };
    if let Some(heat) = &mut key.heat {
        let HeatConfig { ambient_c, to_air_w_m2k, .. } = HeatConfig::default();
        (heat.ambient_c, heat.to_air_w_m2k) = (ambient_c, to_air_w_m2k);
    }
    for port in &mut key.ports {
        // It still has to be known which of them feed the others
        let is_load = matches!(port.drive, Drive::Current(amps) if amps <= 0.0);
        port.drive = if is_load { Drive::Current(0.0) } else { Drive::Voltage(0.0) };
        port.heats_board = false;
    }
    key.parts.iter_mut().for_each(|part| part.resistance_ohm = 1.0);
    key
}

impl SolvedPower {
    /// Whether the way back through ground was solved too.
    fn has_return(&self) -> bool {
        self.config.ports.iter().any(|port| !port.minus.is_empty())
    }
}

struct RunningPower {
    config: PowerConfig,
    board: Shared<PcbBoard>,
    title: String,
    job: JobHandle<AnalyzePower>,
    /// The profiler shows the run as one, until this is dropped.
    _session: ProfileSession,
}

/// What is chosen for the power, and what came of it.
pub(super) struct PowerTab {
    /// Without nets, nobody knows which copper the current is in.
    has_nets: bool,
    /// Without pins, any copper can be a supply or a load.
    has_pins: bool,
    /// Those with two pins or more.
    nets: Vec<String>,
    task: Task,
    circuit: Circuit,
    /// The one whose pins are in the lists.
    net: String,
    /// Of a path: where the current goes in, and where it comes out.
    pub(super) ends: [Option<End>; 2],
    given: Given,
    amps: f64,
    volts: f64,
    /// All but what is put on the board.
    settings: PowerConfig,
    pub(super) map: PowerMap,
    running: Option<RunningPower>,
    pub(super) solved: Option<SolvedPower>,
    mesh: MeshOfChoice,
    /// The network that the Mesh tab shows.
    network: Network,
    /// The view is close enough for them.
    shows_resistors: bool,
    /// The Solver panel is open, which says how large the mesh is.
    shows_solver: bool,
    /// Below the board.
    tab: ResultTab,
    /// On the Results tab.
    results_tab: ResultTab,
    error: Option<String>,
    /// Index into [`PowerResults::vias`].
    pub(super) selected_via: Option<usize>,
    selected_part: Option<MeshPart>,
}

impl Default for PowerTab {
    fn default() -> Self {
        Self {
            has_nets: false,
            has_pins: false,
            nets: Vec::new(),
            task: Task::Loads,
            circuit: Circuit::default(),
            net: String::new(),
            ends: [None, None],
            given: Given::Current,
            amps: 1.0,
            volts: 0.01,
            settings: PowerConfig::default(),
            map: PowerMap::Temperature,
            running: None,
            solved: None,
            mesh: MeshOfChoice::default(),
            network: Network::Current,
            shows_resistors: false,
            shows_solver: false,
            tab: ResultTab::Loads,
            results_tab: ResultTab::Loads,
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
        self.has_pins = !nets.is_empty();
        self.nets = nets;
        self.circuit = Circuit::of_board(board);
        self.mesh = MeshOfChoice::default();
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
        self.circuit.selected = None;
    }

    /// Selects a part of the mesh, or nothing if it was that one.
    fn select_part(&mut self, part: MeshPart) {
        self.selected_part = (self.selected_part != Some(part)).then_some(part);
    }

    /// The nets that the current is in. Ground would be nearly all of the board.
    pub(super) fn highlight(&self) -> Highlight {
        if self.task == Task::Loads {
            let fed: Vec<String> = self.circuit.fed_nets().into_iter().map(str::to_owned).collect();
            return if fed.is_empty() { Highlight::None } else { Highlight::Nets(fed) };
        }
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
        if self.task == Task::Loads {
            self.circuit.click(end);
            return;
        }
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
        if self.task == Task::Loads {
            let from: Vec<String> = self.circuit.supplies.iter().map(|row| label_of(&row.pins)).collect();
            return format!("{} from {}", count(self.circuit.loads.len(), "load"), from.join(", "));
        }
        format!("{} to {}", name(&self.ends[0]), name(&self.ends[1]))
    }

    /// Why the current that is chosen can't be calculated.
    fn check(&self) -> Result<(), String> {
        if !self.has_nets {
            return Err("The files of this board name no nets, which the current is followed by".to_owned());
        }
        if self.task == Task::Loads {
            return self.circuit.check();
        }
        match &self.ends {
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

    /// With all that is chosen so far.
    fn config(&self) -> PowerConfig {
        let mut config = self.settings.clone();
        match self.task {
            Task::Loads => self.circuit.add_to(&mut config),
            Task::Path => config.ports = path_port(&self.ends, self.given, self.amps, self.volts).into_iter().collect(),
        }
        config
    }

    /// What the mesh is for. `None` until there is a place.
    fn mesh_config(&self) -> Option<PowerConfig> {
        let config = self.config();
        (self.has_nets && !config.ports.is_empty()).then(|| mesh_key(&config))
    }

    /// The mesh of what is chosen now, or why there is none. `None` while it is made, or nothing is chosen.
    fn previewed_mesh(&self, board: &PcbBoard) -> Option<Result<&PreviewedMesh, &str>> {
        let (of, on, made) = self.mesh.made.as_ref()?;
        let is_current = on.stackup == board.stackup && self.mesh_config().as_ref() == Some(of);
        is_current.then(|| made.as_ref().map_err(String::as_str))
    }

    /// Takes the result once it is there. Call it in each frame.
    pub(super) fn poll(&mut self) {
        if let Some(result) = self.mesh.running.as_mut().and_then(|(.., job)| job.try_take())
            && let Some((config, board, _)) = self.mesh.running.take()
        {
            let made = result.map(|mesh| PreviewedMesh::new(board.clone(), mesh)).map_err(|e| e.to_string());
            self.mesh.made = Some((config, board, made));
        }
        let Some(result) = self.running.as_mut().and_then(|running| running.job.try_take()) else { return };
        let Some(RunningPower { config, board, title, .. }) = self.running.take() else { return };
        (self.selected_via, self.selected_part) = (None, None);
        match result {
            Ok(results) => {
                // What the user looked at last stays, if it is there
                for tab in [&mut self.tab, &mut self.results_tab] {
                    if !tab.is_of(&results) {
                        *tab = ResultTab::first_of(&results);
                    }
                }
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
        // A click on a plane shouldn't add a load
        if pin.is_some() || self.power.task == Task::Loads && self.power.has_pins {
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
        vias.iter().position(|via| via.drill == Some(drill))
    }

    /// A click on the board of the Viewer: on a pad it picks where the current goes in or out, on a via of the result the via, and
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
            parts.extend(self.what_click_does(&end));
        }
        Some(parts.join(" · "))
    }

    fn what_click_does(&self, end: &End) -> Option<String> {
        let power = &self.power;
        if power.task == Task::Path {
            let does = match power.next_end(&end.place) {
                Some(0) => "click: current in",
                Some(_) => "click: current out",
                None => "click to clear",
            };
            return Some(does.to_owned());
        }
        let name = |row: Row| label_of(power.circuit.pins_of(row));
        match power.circuit.what_click_does(end) {
            Click::AddSupply => Some("click: a supply feeds it here".to_owned()),
            Click::AddLoad => Some("click: a load".to_owned()),
            Click::Select(_) => Some("click to select".to_owned()),
            Click::AddPin(row) => Some(format!("click: one more pin of {}", name(row))),
            Click::RemovePin(_) => Some("click: leave this pin out".to_owned()),
            Click::ReturnTo(row) => Some(format!("click: return of {}", name(row))),
            Click::AddReturn(row) => Some(format!("click: one more return of {}", name(row))),
            Click::RemoveReturn(_) => Some("click: leave this return out".to_owned()),
            Click::Nothing => None,
        }
    }

    /// The current in a via of the result, with its limit.
    pub(super) fn via_text(&self, via: usize) -> Option<String> {
        let via = self.power.solved.as_ref()?.results.vias.get(via)?;
        let mut text = if via.is_joined() {
            "Joined on all layers".to_owned()
        } else {
            format!("{} of {} allowed", milli(via.current_a, "A"), milli(via.limit_a, "A"))
        };
        if let Some(celsius) = via.temperature_c {
            text += &format!(" · {celsius:.1} °C");
        }
        Some(text)
    }

    /// What there is to say about the result, after the description of the board.
    pub(super) fn power_description(&self) -> String {
        let mut text = match self.power.task {
            Task::Path => {
                let name = |i: usize| self.power.ends[i].as_ref().map_or_else(|| "not picked yet".to_owned(), End::name);
                format!(". Current in: {}, out: {}", name(0), name(1))
            }
            Task::Loads => {
                let names = |rows: Vec<String>| if rows.is_empty() { "none yet".to_owned() } else { rows.join(", ") };
                let Circuit { supplies, loads, .. } = &self.power.circuit;
                let (supplies, loads) = (supplies.iter().map(|row| label_of(&row.pins)), loads.iter().map(|row| label_of(&row.pins)));
                format!(". Supplies: {}. Loads: {}", names(supplies.collect()), names(loads.collect()))
            }
        };
        if let Some(solved) = &self.power.solved {
            text += &format!(
                ". Map: {}. {} with current, {}",
                self.power_map().label(),
                count(solved.results.vias.len(), "via"),
                count(solved.results.problems.len(), "problem")
            );
        }
        text
    }

    pub(super) fn is_power_outdated(&self, solved: &SolvedPower) -> bool {
        let config = self.power.config();
        // Another choice that leads to the same method changes nothing
        let has_other_method = [solved.results.current_solved_by, solved.results.heat_solved_by]
            .into_iter()
            .flatten()
            .any(|by| config.method.of_network(by.unknowns).method != by.method);
        let config = PowerConfig { method: solved.config.method, ..config };
        config != solved.config || has_other_method || solved.board.stackup != self.board.stackup
    }

    /// For a job. Another board clears all results, and only the stackup can be edited, so an earlier copy often still holds.
    fn shared_board(&self) -> Shared<PcbBoard> {
        let of_mesh = self.power.mesh.made.as_ref().map(|(_, board, _)| board);
        let earlier = self.power.solved.as_ref().map(|solved| &solved.board).into_iter().chain(of_mesh);
        let copy = earlier.into_iter().find(|board| board.stackup == self.board.stackup).cloned();
        copy.unwrap_or_else(|| self.board.clone().into())
    }

    /// Makes the mesh of what is chosen, if somebody looks at it, or a result should tell which gaps it has closed.
    fn follow_mesh(&mut self, ctx: &egui::Context) {
        let Self { nav, power, .. } = &*self;
        let is_needed =
            nav.is_at(Tool::Power, ToolTab::Mesh) || power.shows_solver || power.solved.is_some() || power.running.is_some();
        let Some(config) = self.power.mesh_config().filter(|_| is_needed) else { return };
        let is_of_now = |of: &PowerConfig, on: &PcbBoard| *of == config && on.stackup == self.board.stackup;
        let mesh = &self.power.mesh;
        let is_made = mesh.made.as_ref().is_some_and(|(of, on, _)| is_of_now(of, on));
        if is_made || mesh.running.as_ref().is_some_and(|(of, on, _)| is_of_now(of, on)) {
            return;
        }
        let board = self.shared_board();
        let ctx = ctx.clone();
        let job = submit_with(Priority::Normal, MeshPower { board: board.clone(), config: config.clone() });
        self.power.mesh.running = Some((config, board, job.on_done(move || ctx.request_repaint())));
    }

    pub(super) fn start_power(&mut self, ctx: &egui::Context) {
        let (config, board, title) = (self.power.config(), self.shared_board(), self.power.title());
        let session = profiler::session(format!("DC Power: {title}"));
        self.nav.has_run(Tool::Power, session.id());
        let ctx = ctx.clone();
        let job = submit_with(Priority::First, AnalyzePower { board: board.clone(), config: config.clone() })
            .on_done(move || ctx.request_repaint());
        self.power.error = None;
        self.power.running = Some(RunningPower { config, board, title, job, _session: session });
    }

    /// The board, what is put on it, and what comes of it in short.
    pub(super) fn power_tab_ui(&mut self, ui: &mut egui::Ui) {
        const SETUP_MIN_WIDTH: f32 = 345.0;
        ui::Split::left("pcb_power:layers")
            .default_size(250.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH + SETUP_MIN_WIDTH)
            .show(ui, |ui| {
                self.board_tabs_ui(ui, &[InspectorLeftTab::Layers, InspectorLeftTab::Search]);
            });
        ui::Split::right("pcb_power:setup")
            .default_size(SETUP_MIN_WIDTH)
            .min_size(SETUP_MIN_WIDTH)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_power:setup_scroll", |ui| {
                    self.current_panel_ui(ui);
                    if let Some(tab) = self.verdict_ui(ui) {
                        self.power.tab = tab;
                    }
                    self.incomplete_board_ui(ui);
                    self.cooling_panel_ui(ui);
                    self.limits_panel_ui(ui);
                    self.solver_panel_ui(ui);
                });
            });
        self.follow_mesh(ui.ctx());
        ui::main_area(ui, |ui| {
            if self.power.solved.is_some() {
                ui::Split::bottom("pcb_power:results")
                    .default_size(250.0)
                    .min_size(150.0)
                    .leave(220.0)
                    .show(ui, |ui| self.results_ui(ui));
            }
            ui::main_area(ui, |ui| self.board_canvas_ui(ui, BoardTab::Power));
        });
    }

    fn current_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel(ui, "Current", |ui| {
            self.setup_ui(ui);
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

    /// What the temperature depends on the most.
    fn cooling_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui::foldable_panel(ui, "pcb_power:cooling", "Cooling", false, |ui| {
            let HeatConfig { ambient_c, to_air_w_m2k, .. } = self.power.settings.heat.get_or_insert_default();
            let help = "The temperature of the air around the board";
            let field = DragValue::new(ambient_c).speed(0.5).range(-60.0..=150.0).suffix(" °C");
            ui::setting_row(ui, "Air", help, |ui| ui.add(field));
            let help = "How much heat each side of the board gives off to the air, for each square metre and degree. The \
                        temperature depends on it the most. Still air is about 5 to 15, a fan 20 to 50.";
            let mut to_air = to_air_w_m2k[0];
            let field = DragValue::new(&mut to_air).speed(0.2).range(1.0..=500.0).suffix(" W/m²K");
            if ui::setting_row(ui, "To the air", help, |ui| ui.add(field)).changed() {
                *to_air_w_m2k = [to_air; 2];
            }
        });
    }

    fn limits_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui::folded_panel(ui, "pcb_power:limits", "Limits", |ui| {
            let PowerConfig { limits, plating_m, has_soldered_pins, .. } = &mut self.power.settings;
            let help = "The hottest place of the board may reach this. Usual FR-4 softens from about 130 °C.";
            let field = DragValue::new(&mut limits.temperature_c).speed(0.5).range(0.0..=300.0).suffix(" °C");
            ui::setting_row(ui, "Max temperature", help, |ui| ui.add(field));
            let help = "How much a via may warm up by its own current. IPC-2221 gives the current for that, without the planes \
                        that cool it. More lets each via carry more.";
            let field = DragValue::new(&mut limits.via_rise_k).speed(0.2).range(1.0..=100.0).suffix(" K");
            ui::setting_row(ui, "Via warming", help, |ui| ui.add(field));
            let help = "The voltage that may be lost on the way to each load and back, or between the two places. 0 is any.";
            let mut drop_mv = 1e3 * limits.drop_v.unwrap_or(0.0);
            let field = DragValue::new(&mut drop_mv).speed(0.5).range(0.0..=1e5).suffix(" mV");
            if ui::setting_row(ui, "Max drop", help, |ui| ui.add(field)).changed() {
                limits.drop_v = (drop_mv > 0.0).then_some(1e-3 * drop_mv);
            }
            let help = "The thickness of the copper in the vias and the holes of pins. Most board makers plate 18 to 25 µm.";
            let mut plating_um = 1e6 * *plating_m;
            let field = DragValue::new(&mut plating_um).speed(0.2).range(5.0..=100.0).suffix(" µm");
            if ui::setting_row(ui, "Via plating", help, |ui| ui.add(field)).changed() {
                *plating_m = 1e-6 * plating_um;
            }
            let help = "The holes of pins are filled with solder and a lead of brass, which carry most of the current. Without it \
                        they are as empty as a via. This is for holes of 0.5 to 2 mm with a pad of a part at both ends, but not for those that cool a chip.";
            ui::checkbox(ui, has_soldered_pins, "Solder in the holes of pins").on_hover_text(help);
        });
    }

    pub(super) fn power_report(&self) -> SolverReport {
        let state = if let Some(running) = &self.power.running {
            let is_of_now = self.power.config() == running.config;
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
        SolverReport { name: "DC Power", is_quick: false, starts: Starts::With("Calculate"), state }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(pin: &str, net: &str) -> End {
        End { place: Place::pin(pin), net: net.to_owned(), position_m: [0.0; 2], row: 0 }
    }

    fn after(clicks: &[End]) -> PowerTab {
        let mut tab = PowerTab { has_nets: true, task: Task::Path, ..PowerTab::default() };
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
