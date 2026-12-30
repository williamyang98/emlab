//! The Calculator: the design, and the results of both solvers in one table.

use design_runs::{Fit, RUN_3D, Status};
use line_design::LineConfig;
use rf_math::{DbPerM, LineLoss, LineMode, LineModes, LineTarget};
use transmission_line_2d::LineNumbers;
use transmission_line_3d::Line3d;
use visualiser_ui::ui::{self, ComparedColumn, ComparedRow, Tone, icon_text, icons};

use crate::{LinePage, LOSS_GHZ, Source, designer::Searching, size_search::Goal};

/// Wide enough for a title, and for numbers such as `103.52`.
const COLUMN_WIDTH: f32 = 62.0;

const MIDDLE_OF_3D: &str =
    "3D gives the middle value over its frequencies, and 2D that of low ones. The Measurements show all of them.";

/// The numbers of a line that the solvers have in common.
fn mode_rows(line: &LineConfig, columns: &[Option<LineModes>]) -> Vec<ComparedRow<'static>> {
    type Read = fn(&LineModes) -> Option<LineMode>;
    let mut rows = Vec::new();
    let mut row = |label: String, help: &'static str, read: &dyn Fn(&LineModes) -> Option<String>| {
        let cell = |modes: &Option<LineModes>| Some(read(modes.as_ref()?).unwrap_or_else(|| "n/a".to_owned()));
        rows.push(ComparedRow { label, help, cells: columns.iter().map(cell).collect() });
    };
    for target in line.targets().into_iter().filter(|target| *target != LineTarget::EpsEff) {
        let help = match target {
            LineTarget::Z0 => MIDDLE_OF_3D,
            LineTarget::ZDiff => "Between the two traces, driven against each other. Twice Zodd",
            LineTarget::ZComm => "Of both traces together against ground. Half of Zeven",
            LineTarget::Z0Even => "Of one trace against ground, with both driven alike",
            LineTarget::Z0Odd => "Of one trace against ground, with both driven against each other",
            LineTarget::CouplingK => "(Zeven − Zodd) / (Zeven + Zodd)",
            LineTarget::EpsEff => "",
        };
        if target.is_impedance() {
            let read = |modes: &LineModes| target.read(modes).map(|ohms| format!("{ohms:.2}"));
            row(format!("{} ({})", target.name(), target.unit()), help, &read);
        } else {
            let read = |modes: &LineModes| target.read(modes).map(|share| format!("{:.1}", 100.0 * share));
            row(format!("{} (%)", target.name()), help, &read);
        }
    }
    let of_modes: &[(&str, Read)] = if !line.is_coupled() {
        &[("", |modes| modes.single)]
    } else if line.has_ground() {
        &[("odd ", |modes| modes.odd), ("even ", |modes| modes.even)]
    } else {
        &[("odd ", |modes| modes.odd)]
    };
    type Number = fn(LineMode) -> String;
    let numbers: [(&str, &str, &'static str, Number); 4] = [
        ("εr", "", MIDDLE_OF_3D, |m| format!("{:.3}", m.eps_eff)),
        ("delay", " (ps/cm)", "", |m| format!("{:.2}", m.delay_s_per_m() * 1e10)),
        ("L", " (nH/cm)", "Inductance per length", |m| format!("{:.3}", m.inductance_h_per_m() * 1e7)),
        ("C", " (pF/cm)", "Capacitance per length", |m| format!("{:.3}", m.capacitance_f_per_m() * 1e10)),
    ];
    for (name, unit, help, format) in numbers {
        for (mode, read) in of_modes {
            let label = match (name, mode.is_empty()) {
                ("εr", true) => "Effective εr".to_owned(),
                ("delay", true) => format!("Delay{unit}"),
                (_, true) => format!("{name}{unit}"),
                _ => format!("{}{name}{unit}", capitalised(mode)),
            };
            row(label, help, &|modes| read(modes).map(format));
        }
    }
    rows
}

fn capitalised(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or(String::new(), |first| first.to_uppercase().chain(chars).collect())
}

/// The loss of both solvers at `hz`: `measured` is what 3D found. `None` before there are results.
fn loss_rows(
    line: &LineConfig,
    numbers: Option<LineNumbers>,
    measured: Option<Option<LineLoss>>,
    hz: f64,
) -> Vec<ComparedRow<'static>> {
    let at_hz = |loss: Option<LineLoss>| loss.map(|loss| loss.db_per_m(hz));
    // 2D doesn't always know that of the copper
    let all = numbers.map(|numbers| at_hz(numbers.loss(line)));
    let dielectric = numbers.map(|numbers| at_hz(numbers.dielectric_loss()));
    let measured = measured.map(at_hz);
    let row = |label: &str, help: &'static str, losses: [Option<Option<DbPerM>>; 2], read: fn(&DbPerM) -> f64| {
        let text = |loss: Option<DbPerM>| loss.map_or_else(|| "n/a".to_owned(), |loss| format!("{:.2}", read(&loss)));
        ComparedRow { label: label.to_owned(), help, cells: losses.map(|loss| loss.map(text)).to_vec() }
    };
    vec![
        row("Loss (dB/m)", "How much weaker a signal gets for each metre. Of the odd mode of a pair", [all, measured], DbPerM::total),
        row("in dielectrics", "From their loss tangents", [dielectric, measured], |loss| loss.dielectric),
        row("in copper", "From the resistance of its skin, where the current flows", [all, measured], |loss| loss.copper),
    ]
}

impl LinePage {
    pub(crate) fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.designer.stackup_column(ui, &mut self.design);
        // Room for both columns of numbers
        ui::Split::designer_right("line:results").default_size(340.0).show(ui, |ui| self.results_ui(ui));
        ui::main_area(ui, |ui| {
            ui::panel_stack(ui, "line:params_scroll", |ui| {
                let can_start = !self.search.is_running() && self.is_valid();
                let searching = Searching { param: self.search.searched(), can_start };
                if let Some(param) = self.designer.parameter_panels(ui, &mut self.design, searching) {
                    self.find_size(ui.ctx(), param);
                }
                let profile_runs = self.fdtd.driver_mut().map(|driver| driver.profile_runs_mut());
                self.designer.mesher_3d_panel(ui, &mut self.design, profile_runs);
            });
        });
    }

    /// Looks for the size that gives the impedance the line is designed for.
    fn find_size(&mut self, ctx: &egui::Context, param: rf_math::LineParam) {
        let target = self.design.targets()[0];
        let goal = Goal { param, target, value: self.goals.value(target) };
        let repaint = ctx.clone();
        self.search.start(&self.design, goal, move || repaint.request_repaint());
    }

    fn results_ui(&mut self, ui: &mut egui::Ui) {
        let status = self.status(ui.input(|i| i.time));
        ui::panel_stack(ui, "line:results_scroll", |ui| {
            ui::title_bar(ui, "Impedance", |ui| {
                let (tone, text) = status.chip();
                ui::tone_chip(ui, tone, text);
            });
            ui::panel_body(ui, |ui| {
                self.target_ui(ui);
                ui.add_space(8.0);
                self.table_ui(ui, &status);
                self.notes_ui(ui, &status);
                ui.add_space(8.0);
                self.run_buttons_ui(ui, &status);
            });
        });
    }

    fn target_ui(&mut self, ui: &mut egui::Ui) {
        let target = self.design.targets()[0];
        let help = "What the search buttons beside the sizes aim for";
        ui::number_row(ui, &format!("{} target", target.name()), help, false, self.goals.field(target));
    }

    pub(crate) fn loss_frequency_ui(&mut self, ui: &mut egui::Ui) {
        let (from, to) = LOSS_GHZ;
        let number = egui::DragValue::new(&mut self.loss_ghz).speed(0.1).range(from..=to).max_decimals(2);
        ui::number_row(ui, "Loss at", "The frequency of the loss", false, number.suffix(" GHz"));
    }

    fn table_ui(&mut self, ui: &mut egui::Ui, status: &Status) {
        let dark = ui.visuals().dark_mode;
        let numbers = self.quick.results().filter(|_| self.quick_is_same_kind()).map(LineNumbers::from);
        let quick = numbers.map(|numbers| numbers.modes);
        // Results of a single trace have no numbers for a pair
        let fdtd = self.fdtd_run().filter(|run| run.is_pair == self.design.is_coupled());
        let columns = [
            (Source::Solver2d, status.quick == Fit::Current),
            (Source::Fdtd3d, fdtd.is_none_or(|run| run.is_current)),
        ]
        .map(|(source, is_current)| ComparedColumn {
            title: source.name(),
            help: source.help(),
            color: source.color(dark),
            is_current,
        });
        let modes = [quick, fdtd.map(|run| run.results.modes())];
        let rows = mode_rows(&self.design, &modes);
        let measured = fdtd.map(|run| run.results.signal_loss());
        ui::comparison_table(ui, COLUMN_WIDTH, &columns, &rows);

        ui.separator();

        self.loss_frequency_ui(ui);
        let rows = loss_rows(&self.design, numbers, measured, self.loss_ghz * 1e9);
        ui::comparison_table(ui, COLUMN_WIDTH, &columns, &rows);
    }

    /// What is wrong, and why a column is empty or grey.
    fn notes_ui(&self, ui: &mut egui::Ui, status: &Status) {
        let mut note = |tone: Option<Tone>, text: String| {
            ui.add_space(4.0);
            match tone {
                Some(tone) => ui.colored_label(tone.in_ui(ui), text),
                None => ui.weak(text),
            };
        };
        if status.fdtd == Fit::Outdated
            && let Some(changes) = self.changes_since_3d()
        {
            note(Some(Tone::Warn), format!("3D is of the design before: {changes}"));
        }
        if let Some(outcome) = self.search.outcome() {
            let (tone, text) = outcome_text(outcome, &self.design, self.designer.unit);
            note(Some(tone), text);
        }
        let valid = self.validate();
        if let Err(why) = &valid {
            note(Some(Tone::Fail), why.clone());
            return;
        }
        if let Some(why) = self.quick.error() {
            note(Some(Tone::Fail), why.to_owned());
        }
        match self.validate_3d() {
            Err(why) => note(None, icon_text(icons::ICON_INFO, format!("Not in 3D: {why}."))),
            Ok(()) => {
                if let Some(why) = self.fdtd.error() {
                    note(Some(Tone::Fail), why.to_owned());
                }
            }
        }
        let numbers = self.quick.results().map(LineNumbers::from);
        if numbers.is_some_and(|numbers| numbers.loss(&self.design).is_none()) {
            note(None, icon_text(icons::ICON_INFO, self.why_no_copper_loss()));
        } else if self.design.copper_surface().is_some() && self.has_copper_without_thickness() {
            let text = "2D takes copper without thickness as perfect, and 3D doesn't.";
            note(None, icon_text(icons::ICON_INFO, text));
        }
        if let Some((_, high_hz)) = Line3d(self.design.clone()).hatch_band_hz() {
            let text = format!(
                "Up to about {:.0} GHz, the hatch is much finer than the wave and the line has one impedance. 3D only \
                 measures up to there.",
                high_hz * 1e-9
            );
            note(None, icon_text(icons::ICON_INFO, &text));
        }
    }

    fn run_buttons_ui(&mut self, ui: &mut egui::Ui, status: &Status) {
        let is_paused = status.going.is_some_and(|going| going.is_paused);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
            if status.going.is_some() && ui::cancel_button(ui, "Cancel 3D").clicked() {
                self.cancel_3d();
            }
            if status.going.is_none() || is_paused {
                let text = if is_paused { "Continue 3D" } else { RUN_3D };
                let button = ui::filled_button(icon_text(icons::ICON_PLAY_ARROW, text));
                let can_run = self.validate_3d();
                let mut response = ui
                    .add_enabled(can_run.is_ok(), button)
                    .on_hover_text(
                    "Simulate the design as it is now in 3D. It goes on while you look at other tabs. A line with loss takes \
                     up to three times as long, as it is compared with itself without the loss.",
                );
                if let Err(why) = can_run {
                    response = response.on_disabled_hover_text(why);
                }
                if response.clicked() {
                    self.run_3d();
                    ui.ctx().request_repaint();
                }
            }
            if status.fdtd == Fit::Outdated {
                let hover = "Go back to the design that the 3D results are of";
                if ui.button("Restore design").on_hover_text(hover).clicked() {
                    self.restore_design();
                }
            } else if status.going.is_none() {
                ui.weak(format!("Cells of {}", self.designer.unit.format(self.design.settings_3d.resolution_m)));
            }
        });
    }
}

/// How the search for one size ended.
fn outcome_text(
    outcome: &crate::size_search::Outcome,
    line: &line_design::LineConfig,
    unit: pcb_stackup::LengthUnit,
) -> (Tone, String) {
    let Goal { param, target, value: goal } = outcome.goal;
    let symbol = line.param_symbol(param);
    let size = |size: f64| if param.is_length() { unit.format(size) } else { format!("{size:.2}") };
    match &outcome.found {
        Err(why) => (Tone::Fail, format!("{symbol} couldn't be found: {why}")),
        Ok((found, value)) => {
            let (from, to) = (size(outcome.from), size(*found));
            let change = if from == to { format!("{symbol} stays {to}") } else { format!("{symbol} {from} → {to}") };
            let value = format!("{} {value:.1} {}", target.name(), target.unit());
            if outcome.is_reached() {
                (Tone::Pass, format!("{change}: {value}"))
            } else {
                let goal = format!("{goal:.1} {}", target.unit());
                let why = if outcome.is_out_of_range {
                    format!("{symbol} alone doesn't reach {goal}")
                } else {
                    // The solver of the hatches jumps a little where it needs other cells
                    format!("It is the closest to {goal} that 2D found")
                };
                (Tone::Warn, format!("{change}: {value}. {why}"))
            }
        }
    }
}
