//! The Results tab of DC Power: all tables with more room than below the board, a chart of each, and whether the power and the
//! heat add up.
//!
//! @design(analysis/board_power#on-the-page)

use board_power::{PortResult, PowerBalance};
use egui_plot::{Bar, BarChart, Legend, Plot};
use visualiser_ui::{
    report::{PlotExport, PlotSeries},
    ui,
};

use super::{End, SolvedPower, load_tone, milli, outcome::{Picked, ResultTab, percent}, solver_panel::text_of};
use crate::{
    BOARD_MIN_WIDTH, PcbImportPage, Tool, ToolTab,
    table::{Title, table},
};

/// The chart has the first ones of a table, as more bars couldn't be told apart.
const MOST_BARS: usize = 40;

/// What doesn't add up may be this part of the whole.
const ERROR_LIMIT: f64 = 1e-3;

/// What the chart below a table shows: a few values for each of its rows, on top of each other.
struct Chart {
    title: &'static str,
    unit: &'static str,
    rows: Vec<String>,
    /// With a name each.
    series: Vec<(&'static str, Vec<f64>)>,
}

impl Chart {
    /// `None` if there is nothing to compare.
    fn of(solved: &SolvedPower, tab: ResultTab) -> Option<Self> {
        let results = &solved.results;
        let chart = match tab {
            ResultTab::Loads => {
                let loads = || results.loads().take(MOST_BARS);
                let mut series = vec![("On the way there", loads().map(|(_, feed)| 1e3 * feed.lost_out_v).collect())];
                if solved.has_return() {
                    series.push(("On the way back", loads().map(|(_, feed)| 1e3 * feed.lost_back_v).collect()));
                }
                let rows = loads().map(|(load, _)| load.label.clone()).collect();
                Self { title: "Voltage Lost", unit: "mV", rows, series }
            }
            ResultTab::Pins => {
                let pins = || results.ports.iter().flat_map(PortResult::pins).take(MOST_BARS);
                let amps = pins().map(|pin| pin.current_a.abs()).collect();
                let rows = pins().map(|pin| pin.label.clone()).collect();
                Self { title: "Current of Each Pin", unit: "A", rows, series: vec![("Current", amps)] }
            }
            ResultTab::Vias => {
                let vias = || results.vias.iter().take(MOST_BARS);
                let shares = vias().map(|via| 100.0 * via.current_a / via.limit_a).collect();
                let rows = vias().map(|via| via.position_m.map(|x| format!("{:.1}", 1e3 * x)).join(", ")).collect();
                Self { title: "Current of the Busiest Vias", unit: "% of the limit", rows, series: vec![("Current", shares)] }
            }
            ResultTab::Copper => {
                let power = solved.copper.iter().take(MOST_BARS).map(|row| 1e3 * row.power_w).collect();
                let rows = solved.copper.iter().take(MOST_BARS);
                let rows = rows.map(|row| format!("{}, {}", row.net, solved.layer_name(row.row))).collect();
                Self { title: "Power Lost in Copper", unit: "mW", rows, series: vec![("Lost", power)] }
            }
            ResultTab::Problems => return None,
        };
        (!chart.rows.is_empty()).then_some(chart)
    }

    fn ui(&self, ui: &mut egui::Ui) {
        let y_label = format!("{} ({})", self.title, self.unit);
        let colors = ui::ViewportPalette::of_ui(ui);
        let mut charts: Vec<BarChart> = Vec::new();
        for (index, (name, values)) in self.series.iter().enumerate() {
            let bar = |(at, &value): (usize, &f64)| Bar::new(at as f64, value).name(&self.rows[at]).width(0.7);
            let bars = values.iter().enumerate().map(bar).collect();
            let unit = self.unit;
            let chart = BarChart::new(*name, bars)
                .color(colors.probe(index))
                .element_formatter(Box::new(move |bar, _| format!("{}\n{:.3} {unit}", bar.name, bar.value)));
            let below: Vec<&BarChart> = charts.iter().collect();
            let chart = chart.stack_on(&below);
            charts.push(chart);
        }
        let rows = self.rows.clone();
        // Names are only at whole numbers, which are the bars
        let name_of = move |at: f64| {
            let is_bar = at > -0.5 && (at - at.round()).abs() < 1e-6;
            rows.get(at.round().max(0.0) as usize).filter(|_| is_bar).cloned().unwrap_or_default()
        };
        // With other bars, a zoom would fit no more
        let mut plot = Plot::new(("pcb_power_results:chart", self.title, self.rows.len()))
            .grid_color(ui::Palette::of_ui(ui).plot_axis)
            .show_grid([false, true])
            .include_y(0.0)
            .y_axis_label(&y_label)
            .x_grid_spacer(egui_plot::uniform_grid_spacer(|_| [20.0, 5.0, 1.0]))
            .x_axis_formatter(move |mark, _| name_of(mark.value));
        if self.series.len() > 1 {
            plot = plot.legend(Legend::default());
        }
        let shown = plot.show(ui, |plot| charts.into_iter().for_each(|chart| plot.bar_chart(chart)));
        ui::copy_data_button(ui, &shown, self.title, || {
            let points = |values: &[f64]| values.iter().enumerate().map(|(at, &value)| [at as f64, value]).collect();
            let rows = self.rows.iter().enumerate().map(|(at, name)| format!("{at}: {name}"));
            PlotExport {
                x_label: rows.collect::<Vec<_>>().join("; "),
                y_label: y_label.clone(),
                curves: self.series.iter().map(|(name, values)| PlotSeries::solid(*name, points(values))).collect(),
                ..PlotExport::default()
            }
        });
    }
}

impl SolvedPower {
    pub(super) fn layer_name(&self, row: usize) -> &str {
        self.board.layer_by_row(row).map_or("the board", |layer| layer.name.as_str())
    }
}

impl PcbImportPage {
    pub(crate) fn power_results_ui(&mut self, ui: &mut egui::Ui) {
        let Some(solved) = &self.power.solved else {
            let is_running = self.power.running.is_some();
            let text = if is_running { "Solving…" } else { "Calculate a current on the Viewer tab first." };
            ui.centered_and_justified(|ui| ui.weak(text));
            return;
        };
        let mut opened = self.power.results_tab;
        ui::Split::left("pcb_power_results:summary")
            .default_size(345.0)
            .min_size(300.0)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_power_results:summary_scroll", |ui| {
                    opened = self.verdict_ui(ui).unwrap_or(opened);
                    balance_ui(ui, solved);
                    solver_ui(ui, solved);
                });
            });
        let picked = ui::main_area(ui, |ui| {
            ui::page_tabs(ui, |ui| {
                for tab in ResultTab::ALL.into_iter().filter(|tab| tab.is_of(&solved.results)) {
                    if ui::tab(ui, tab == opened, tab.title(&solved.results)).clicked() {
                        opened = tab;
                    }
                }
            });
            if let Some(chart) = Chart::of(solved, opened) {
                ui::Split::bottom("pcb_power_results:chart")
                    .default_size(0.45 * ui.available_height())
                    .min_size(180.0)
                    .leave(160.0)
                    .show(ui, |ui| {
                        ui::title_bar(ui, chart.title, |_| ());
                        ui::padded(ui, |ui| chart.ui(ui));
                    });
            }
            ui::main_area(ui, |ui| ui::padded(ui, |ui| self.result_table_ui(ui, solved, opened)))
        });
        self.power.results_tab = opened;
        if let Some(picked) = picked {
            self.open_tab(Tool::Power, ToolTab::Viewer);
            self.look_at(picked);
        }
    }

    /// What each pin of every supply and load carries.
    pub(super) fn pins_table_ui(&self, ui: &mut egui::Ui, solved: &SolvedPower) -> Option<Picked> {
        const TITLES: [Title; 6] = [
            ("Pin", "", 100.0),
            ("Of", "The supply or the load", 100.0),
            ("Side", "", 70.0),
            ("Net", "", 100.0),
            ("Current", "", 90.0),
            ("Share", "Of the current of its side. Pins that are closer to the source carry more.", 70.0),
        ];
        let mut rows = Vec::new();
        for port in &solved.results.ports {
            let toward = if port.feed.is_some() { "In" } else { "Out" };
            let sides = [Some((toward, &port.plus)), port.minus.as_ref().map(|minus| ("Return", minus))];
            for (name, side) in sides.into_iter().flatten() {
                rows.extend(side.pins.iter().map(|pin| (port, name, side, pin)));
            }
        }
        let mut picked = None;
        table(ui, "pcb_power:pins_table", &TITLES, rows.len(), |ui, row, column| {
            let (port, name, side, pin) = rows[row];
            match column {
                0 => {
                    let place = ui.selectable_label(false, &pin.label);
                    if place.on_hover_text("Show it on the board").clicked() {
                        picked = self.end_of_pin(&side.net, &pin.label).map(|End { position_m, .. }| Picked { at: position_m, via: None });
                    }
                }
                1 => _ = ui.label(&port.label),
                2 => _ = ui.label(name),
                3 => _ = ui.label(&side.net),
                4 => _ = ui.label(milli(pin.current_a.abs(), "A")),
                _ => _ = ui.label(percent((pin.current_a / port.current_a).abs())),
            }
        });
        picked
    }

    /// What each net does on each layer.
    pub(super) fn copper_table_ui(&self, ui: &mut egui::Ui, solved: &SolvedPower) -> Option<Picked> {
        const TITLES: [Title; 6] = [
            ("Net", "", 110.0),
            ("Layer", "", 90.0),
            ("Lost", "The power that it turns into heat", 80.0),
            ("Of all", "Of what is lost in the copper of all layers", 70.0),
            ("Voltage", "The lowest and the highest in it", 150.0),
            ("Density", "Nearly all of the copper carries less for each square millimetre. At sharp corners it has no limit.", 90.0),
        ];
        table(ui, "pcb_power:copper_table", &TITLES, solved.copper.len(), |ui, row, column| {
            let copper = &solved.copper[row];
            match column {
                0 => _ = ui.label(&copper.net),
                1 => _ = ui.label(solved.layer_name(copper.row)),
                2 => _ = ui.label(milli(copper.power_w, "W")),
                3 => _ = ui.label(percent(copper.power_w / solved.results.copper_w)),
                4 => _ = ui.label(copper.voltage_v.map(|volts| format!("{volts:.4}")).join(" to ") + " V"),
                _ => _ = ui.label(format!("{:.2} A/mm²", 1e-6 * copper.density_a_m2)),
            }
        });
        None
    }
}

fn error_ui(ui: &mut egui::Ui, what: &str, error: f64) {
    let text = format!("{what} in and out differ by {}", percent(error.abs()));
    ui::tone_label(ui, load_tone(error.abs() / ERROR_LIMIT), text).on_hover_text("What is missing between the two sides, as the solver stops when it is small enough");
}

/// Where the power and the heat go. If they don't add up, the result can't be trusted.
fn balance_ui(ui: &mut egui::Ui, solved: &SolvedPower) {
    let balance = solved.results.balance(&solved.config);
    let PowerBalance { given_w, taken_w, lost_w, heat_w, to_air_w } = balance;
    ui::panel(ui, "Power Balance", |ui| {
        let mut rows = vec![("Supplies give", milli(given_w, "W"))];
        if taken_w > 0.0 {
            rows.push(("Loads take", milli(taken_w, "W")));
        }
        rows.push(("Lost on the board", milli(lost_w, "W")));
        ui::info_grid(ui, "pcb_power_results:power", rows);
        error_ui(ui, "Power", balance.power_error());
        if let (Some(to_air_w), Some(heat), Some(error)) = (to_air_w, &solved.results.heat, balance.heat_error()) {
            ui.add_space(8.0);
            let [top, bottom] = heat.to_air_w.map(|power| milli(power, "W"));
            let rows = [
                ("Heats the board", milli(heat_w, "W")),
                ("Goes to the air", milli(to_air_w, "W")),
                ("From the top", top),
                ("From the bottom", bottom),
            ];
            ui::info_grid(ui, "pcb_power_results:heat", rows);
            error_ui(ui, "Heat", error);
        }
    });
}

/// How the numbers were found.
fn solver_ui(ui: &mut egui::Ui, solved: &SolvedPower) {
    ui::panel(ui, "Solver", |ui| {
        let [nodes, resistors] = solved.network_size;
        let mut rows = vec![
            ("Cells for current", format!("{:.2} mm", 1e3 * solved.config.cell_m)),
            ("Nodes", nodes.to_string()),
            ("Resistors", resistors.to_string()),
        ];
        rows.extend(solved.results.current_solved_by.map(|by| ("Current solved by", text_of(by))));
        if let Some((heat, config)) = solved.results.heat.as_ref().zip(solved.config.heat.as_ref()) {
            rows.push(("Cells for heat", format!("{:.2} mm", 1e3 * config.cell_m)));
            rows.extend(solved.results.heat_solved_by.map(|by| ("Heat solved by", text_of(by))));
            rows.push(("Solved again", format!("{} ×, as the copper is warmer", heat.rounds)));
        }
        rows.push(("In narrow copper", format!("{:.0} % of the power", 100.0 * solved.narrow_share)));
        ui::info_grid(ui, "pcb_power_results:solver", rows);
        ui.weak("The Mesh tab shows the cells, and the Profiler tab where the time went.");
    });
}
