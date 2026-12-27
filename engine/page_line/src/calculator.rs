//! The Calculator: the design, and the results of both solvers and the formula in one table.

use design_runs::{Fit, Status};
use rf_math::{DbPerM, LineMode, LineModes, LineTarget};
use transmission_line_2d::LineNumbers;
use transmission_line_3d::{Line3d, LineResultKind, TransmissionLineResults};
use visualiser_ui::ui::{self, ComparedColumn, ComparedRow, Tone, icon_text, icons};

use crate::{LinePage, LOSS_GHZ, NO_COPPER_LOSS, NOT_IN_2D, Source, designer::Searching, size_search::Goal};

/// Wide enough for a title, and for numbers such as `103.52`.
const COLUMN_WIDTH: f32 = 62.0;

const MIDDLE_OF_3D: &str =
    "3D gives the middle value over its frequencies, and 2D that of low ones. The Curves show all of them.";

/// The numbers of a line that the solvers have in common.
fn mode_rows(line: &line_design::LineConfig, columns: &[Option<LineModes>]) -> Vec<ComparedRow<'static>> {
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

/// The loss that 2D works out: `None` before there are results, and `Some(None)` if it has none.
fn loss_rows(loss: Option<Option<DbPerM>>) -> Vec<ComparedRow<'static>> {
    let row = |label: &str, help: &'static str, read: fn(&DbPerM) -> f64| {
        let text = |loss: Option<DbPerM>| loss.map_or_else(|| "n/a".to_owned(), |loss| format!("{:.2}", read(&loss)));
        let none = || Some("n/a".to_owned());
        ComparedRow { label: label.to_owned(), help, cells: vec![loss.map(text), none(), none()] }
    };
    vec![
        row("Loss (dB/m)", "How much weaker a signal gets for each metre. Of the odd mode of a pair", DbPerM::total),
        row("in dielectrics", "From their loss tangents", |loss| loss.dielectric),
        row("in copper", "From the resistance of its skin, where the current flows", |loss| loss.copper),
    ]
}

/// What only a 3D run gives.
fn fdtd_rows(results: &TransmissionLineResults) -> Vec<ComparedRow<'static>> {
    let LineResultKind::SingleEnded(line) = &results.kind else {
        return Vec::new();
    };
    let row = |label: &str, help: &'static str, value: Option<f64>| {
        let none = || Some("n/a".to_owned());
        let value = value.map(|db| format!("{db:.2}"));
        ComparedRow { label: label.to_owned(), help, cells: vec![none(), value.or_else(none), none()] }
    };
    vec![
        row("Highest S11 (dB)", "The most that comes back from the line, over all frequencies", line.max_s11_db),
        row("Lowest S21 (dB)", "The least that arrives at its end, over all frequencies", line.min_s21_db),
    ]
}

impl LinePage {
    pub(crate) fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.designer.stackup_column(ui, &mut self.design);
        // Room for three columns of numbers
        ui::Split::designer_right("line:results").default_size(400.0).show(ui, |ui| self.results_ui(ui));
        ui::main_area(ui, |ui| {
            ui::panel_stack(ui, "line:params_scroll", |ui| {
                let can_start = !self.search.is_running() && self.is_valid() && !self.is_only_3d();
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
        self.loss_frequency_ui(ui);
    }

    pub(crate) fn loss_frequency_ui(&mut self, ui: &mut egui::Ui) {
        let (from, to) = LOSS_GHZ;
        let number = egui::DragValue::new(&mut self.loss_ghz).speed(0.1).range(from..=to).max_decimals(2);
        ui::number_row(ui, "Loss at", "The frequency of the loss", false, number.suffix(" GHz"));
    }

    fn table_ui(&self, ui: &mut egui::Ui, status: &Status) {
        let dark = ui.visuals().dark_mode;
        let numbers = self.quick.results().filter(|_| self.quick_is_same_kind()).map(LineNumbers::from);
        let loss_hz = self.loss_ghz * 1e9;
        let mut loss = numbers.map(|numbers| numbers.loss(&self.design).map(|loss| loss.db_per_m(loss_hz)));
        let mut quick = numbers.map(|numbers| numbers.modes);
        // Results of a single trace have no numbers for a pair
        let fdtd = self.fdtd_run().filter(|run| run.is_pair == self.design.is_coupled());
        let mut formula = self.design.analytics().and_then(Result::ok).map(|formula| formula.modes());
        if status.is_only_3d {
            // Not missing, but not to be had
            (quick, formula, loss) = (Some(LineModes::default()), Some(LineModes::default()), Some(None));
        }
        let columns = [
            (Source::Solver2d, status.is_only_3d || status.quick == Fit::Current),
            (Source::Fdtd3d, fdtd.is_none_or(|run| run.is_current)),
            (Source::Formula, true),
        ]
        .map(|(source, is_current)| ComparedColumn { title: source.name(), color: source.color(dark), is_current });
        let modes = [quick, fdtd.map(|run| run.results.modes()), formula];
        let mut rows = mode_rows(&self.design, &modes);
        rows.extend(loss_rows(loss));
        rows.extend(fdtd.iter().flat_map(|run| fdtd_rows(run.results)));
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
        if status.is_only_3d {
            note(None, icon_text(icons::ICON_INFO, NOT_IN_2D));
            if let Some((_, high_hz)) = Line3d(self.design.clone()).hatch_band_hz() {
                let text = format!(
                    "3D is up to {:.0} GHz here, while the hatch is much finer than the wave. With solid planes it goes \
                     higher, where a microstrip reads up to 4 % more. So compare with 2D of the solid plane.",
                    high_hz * 1e-9
                );
                note(None, icon_text(icons::ICON_INFO, &text));
            }
            if let Some(why) = self.fdtd.error() {
                note(Some(Tone::Fail), why.to_owned());
            }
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
        if self.design.analytics().is_none() {
            note(None, icon_text(icons::ICON_INFO, "No formula covers this kind of line."));
        }
        let numbers = self.quick.results().map(LineNumbers::from);
        if numbers.is_some_and(|numbers| numbers.loss(&self.design).is_none()) {
            note(None, icon_text(icons::ICON_INFO, NO_COPPER_LOSS));
        }
    }

    fn run_buttons_ui(&mut self, ui: &mut egui::Ui, status: &Status) {
        let is_paused = status.going.is_some_and(|going| going.is_paused);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
            if status.going.is_some() && ui::cancel_button(ui, "Cancel 3D").clicked() {
                self.cancel_3d();
            }
            if status.going.is_none() || is_paused {
                let text = if is_paused { "Continue 3D" } else { "Run 3D" };
                let button = ui::filled_button(icon_text(icons::ICON_PLAY_ARROW, text));
                let can_run = self.validate_3d();
                let mut response = ui
                    .add_enabled(can_run.is_ok(), button)
                    .on_hover_text("Simulate the design as it is now in 3D. It goes on while you look at other tabs.");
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
                (Tone::Warn, format!("{change}: {value}. {symbol} alone doesn't reach {goal}"))
            }
        }
    }
}
