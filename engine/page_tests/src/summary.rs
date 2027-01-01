//! The summary: every test in a table, what is known of the selected one, and the buttons that run them.

use egui::{Align, Button, ComboBox, Label, Layout, Sense, Ui, Vec2};
use egui_extras::{Column, TableBuilder, TableRow};
use sim_report::{ComparedWith, Tier};
use test_catalog::{Solver, TestId};
use visualiser_ui::{
    plot_panel::PolarPlotState,
    ui::{self, MetricRow, Tone, icon_text, icons},
};

use crate::{
    rows::{self, Filter, Outcome, Row, Totals, Verdict},
    running::Progress,
};

const ROW_HEIGHT: f32 = 26.0;
/// What the table needs for all of its columns, and without those that the details have too.
const ALL_COLUMNS: f32 = 904.0;
const FEW_COLUMNS: f32 = 680.0;

pub(crate) enum Action {
    Run(Vec<TestId>),
    Cancel,
    /// Show the test on its own page.
    Open(TestId),
}

#[derive(Default)]
pub(crate) struct Summary {
    filter: Filter,
    /// Whether "Run all" has the tests of [`Tier::Long`] too.
    has_long: bool,
    selected: Option<TestId>,
}

impl Summary {
    /// What the button that runs the tests in the table starts with.
    pub fn run_label(&self) -> &'static str {
        if self.filter.is_empty() { "Run all" } else { "Run shown" }
    }

    /// `gpu` is the name of the graphics card.
    pub fn ui(&mut self, ui: &mut Ui, rows: &[Row<'_>], progress: Option<Progress>, gpu: &str) -> Option<Action> {
        let mut action = None;
        ui::Split::right("tests:details")
            .default_size(420.0)
            .min_size(280.0)
            .leave(FEW_COLUMNS + 20.0)
            .show(ui, |ui| self.details_ui(ui, rows, &mut action));
        ui::main_area(ui, |ui| {
            let kept: Vec<Row<'_>> = rows.iter().filter(|row| self.filter.keeps(row)).copied().collect();
            ui::panel_body(ui, |ui| self.run_ui(ui, rows, &kept, progress, &mut action));
            ui::title_bar(ui, "Tests", |ui| {
                let copy = ui.add(ui::icon_button(icons::ICON_CONTENT_COPY));
                let copy = copy.accessible_name("Copy results");
                if copy.on_hover_text("Copy results: this table as Markdown, with the name of the GPU").clicked() {
                    ui.ctx().copy_text(rows::to_markdown(&kept, gpu));
                }
                ui.weak(format!("{} of {}", kept.len(), rows.len()));
            });
            ui::panel_body(ui, |ui| self.filter_ui(ui));
            self.table_ui(ui, &kept, &mut action);
        });
        action
    }

    /// The totals, and what runs the tests in the table.
    fn run_ui(
        &mut self,
        ui: &mut Ui,
        rows: &[Row<'_>],
        kept: &[Row<'_>],
        progress: Option<Progress>,
        action: &mut Option<Action>,
    ) {
        let totals = Totals::of(rows);
        ui.horizontal(|ui| {
            let tone = match totals {
                Totals { failed: 1.., .. } => Tone::Fail,
                Totals { not_run: 0, .. } => Tone::Pass,
                _ => Tone::Neutral,
            };
            ui::tone_chip(ui, tone, totals.label());
        });
        ui.horizontal(|ui| {
            if let Some(progress) = progress {
                if ui::cancel_button(ui, "Cancel").clicked() {
                    *action = Some(Action::Cancel);
                }
                let title = progress.running.map_or("", TestId::title);
                let text = format!("{} of {}: {title}", progress.n_done + 1, progress.n_all);
                ui.add(ui::progress_bar(progress.part).text(text));
                return;
            }
            let tests = rows::to_run(kept, self.has_long);
            let what = self.run_label();
            let button = ui::filled_button(icon_text(icons::ICON_PLAY_ARROW, format!("{what} ({})", tests.len())));
            let run = ui
                .add_enabled(!tests.is_empty(), button)
                .on_hover_text("Runs the tests in the table, one after the other. Each has the computer for itself.");
            if run.clicked() {
                *action = Some(Action::Run(tests));
            }
            let long = "Also run those that take over 20 seconds, such as most vias in 3D. All of them take about 15 \
                        minutes on a fast GPU";
            ui::checkbox(ui, &mut self.has_long, "Long tests").on_hover_text(long);
        });
    }

    fn filter_ui(&mut self, ui: &mut Ui) {
        let filter = &mut self.filter;
        ui.horizontal(|ui| {
            choice(ui, "Filter by solver", "Any solver", &mut filter.solver, &Solver::ALL, Solver::label);
            let sources = &ComparedWith::ALL;
            choice(ui, "Filter by comparison", "Any comparison", &mut filter.compared_with, sources, ComparedWith::label);
            choice(ui, "Filter by result", "Any result", &mut filter.outcome, &Outcome::ALL, Outcome::label);
            let help = "Words in the name, category or solver of a test, such as `coax 3d`";
            ui::search_box(ui, &mut filter.text, "Search tests", help);
        });
    }

    fn table_ui(&mut self, ui: &mut Ui, kept: &[Row<'_>], action: &mut Option<Action>) {
        if kept.is_empty() {
            ui::padded(ui, |ui| ui.weak("No test is like that."));
            return;
        }
        // A window can be too narrow for the few columns, too
        let scroll = egui::ScrollArea::horizontal().id_salt("tests:table_scroll").auto_shrink(false);
        ui::padded(ui, |ui| scroll.show(ui, |ui| {
            ui.set_min_width(FEW_COLUMNS);
            // A click on a text selects its row
            ui.style_mut().interaction.selectable_labels = false;
            let has_all_columns = ui.available_width() >= ALL_COLUMNS;
            let kinds = if has_all_columns { 2 } else { 0 };
            TableBuilder::new(ui)
                .id_salt("tests:table")
                .striped(true)
                .sense(Sense::click())
                .auto_shrink(false)
                .cell_layout(Layout::left_to_right(Align::Center))
                .column(Column::exact(84.0))
                .column(Column::remainder().at_least(150.0).clip(true))
                .columns(Column::exact(104.0), kinds)
                .column(Column::exact(52.0))
                .column(Column::exact(68.0))
                .column(Column::exact(114.0))
                .column(Column::exact(82.0))
                .column(Column::exact(56.0))
                .header(ROW_HEIGHT, |mut header| {
                    let kinds = [
                        ("Solver", ""),
                        ("Compared with", "Where the expected values come from, which says how much passing is worth"),
                    ];
                    let kinds = kinds.into_iter().filter(|_| has_all_columns);
                    let results = [
                        ("Checks", "How many of its checks passed"),
                        ("Time", "Building and running it"),
                        ("Ran on", "How much of the time the GPU was busy, or how many workers it could use"),
                        ("Memory", "The most that it used, of the kind that it used most"),
                        ("", ""),
                    ];
                    for (title, hover) in [("Result", ""), ("Test", "")].into_iter().chain(kinds).chain(results) {
                        header.col(|ui| {
                            let title = ui.strong(title);
                            if !hover.is_empty() {
                                title.on_hover_text(hover);
                            }
                        });
                    }
                })
                .body(|body| {
                    body.rows(ROW_HEIGHT, kept.len(), |mut table_row| {
                        let row = &kept[table_row.index()];
                        table_row.set_selected(self.selected == Some(row.id));
                        row_ui(&mut table_row, row, has_all_columns, action);
                        if table_row.response().clicked() {
                            self.selected = Some(row.id);
                        }
                    });
                });
        }));
    }

    fn details_ui(&self, ui: &mut Ui, rows: &[Row<'_>], action: &mut Option<Action>) {
        let Some(row) = rows.iter().find(|row| Some(row.id) == self.selected) else {
            ui::panel(ui, "Details", |ui| ui.weak("Select a test to see what it checks and how it went."));
            return;
        };
        let id = row.id;
        ui::title_bar(ui, id.title(), |ui| ui::tone_chip(ui, tone(row.verdict), row.verdict.label()));
        ui::panel_stack(ui, ("tests:details", id), |ui| {
            ui::panel_body(ui, |ui| {
                ui.weak(format!("{} · {} · {}", id.category(), id.solver().label(), id.slug()));
                let compared = match id.compared_with() {
                    ComparedWith::Formula => "Compared with a formula from the literature.",
                    ComparedWith::OtherSolver => "Compared with our other solver, which can share a mistake.",
                    ComparedWith::OtherProgram => {
                        "Compared with the solver of someone else, which shares no code with ours."
                    }
                    ComparedWith::Measurement => "Compared with a real board that someone measured.",
                    ComparedWith::OneThread => {
                        "Compared with the same solver on one thread. It says that the workers do the same, not that \
                         the result is right."
                    }
                    ComparedWith::Limits => "Only checks that the results are in a range.",
                };
                ui.label(compared);
                for why in rows::what_failed(row) {
                    if matches!(row.verdict, Verdict::Failed | Verdict::Error) {
                        ui.colored_label(Tone::Fail.in_ui(ui), why);
                    }
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    run_button(ui, row, Button::new(icon_text(icons::ICON_PLAY_ARROW, "Run")), "Run", action);
                    if has_page(id) {
                        let open = ui.button(icon_text(icons::ICON_OPEN_IN_NEW, "Show fields"));
                        if open.on_hover_text(OPEN_HELP).clicked() {
                            *action = Some(Action::Open(id));
                        }
                    }
                });
            });
            if row.report.is_some() {
                ui::panel(ui, "Last Run", |ui| last_run_ui(ui, row));
            }
            let Some(report) = row.report else { return };
            ui::panel(ui, "Checks", |ui| {
                let metrics = report.metrics.iter().map(MetricRow::from);
                ui::metrics_table(ui, "tests:metrics", "Check", metrics);
            });
            // The others show theirs on their own page
            for plot in report.plots.iter().filter(|_| !has_page(id)) {
                ui::panel(ui, &plot.title, |ui| {
                    let size = Vec2::new(ui.available_width(), PLOT_HEIGHT);
                    let item = ui::PlotItem::Cartesian(plot);
                    let mut polar = PolarPlotState::default();
                    ui.allocate_ui(size, |ui| ui::plot_view(ui, "tests:plot", item, &report.info, &mut polar));
                });
            }
            if !report.info.is_empty() {
                ui::panel(ui, "Setup", |ui| {
                    ui::info_grid(ui, "tests:setup", report.info.iter().map(|row| (&row.label, &row.value)));
                });
            }
        });
    }
}

const PLOT_HEIGHT: f32 = 220.0;
const OPEN_HELP: &str = "Show it on its own page, with its fields, mesh and plots";

/// Whether the fields of a test can be shown.
fn has_page(id: TestId) -> bool {
    match id {
        TestId::Fdtd3d(_) | TestId::Electrostatic2d(_) => true,
        TestId::Board(_) | TestId::Electrothermal25d(_) | TestId::Pool(_) => false,
    }
}

fn tone(verdict: Verdict) -> Tone {
    match verdict {
        Verdict::Passed => Tone::Pass,
        Verdict::Failed | Verdict::Error => Tone::Fail,
        Verdict::Running(_) => Tone::Active,
        Verdict::Waiting => Tone::Warn,
        Verdict::NotRun => Tone::Neutral,
    }
}

fn row_ui(table_row: &mut TableRow<'_, '_>, row: &Row<'_>, has_all_columns: bool, action: &mut Option<Action>) {
    let id = row.id;
    table_row.col(|ui| {
        let icon = match row.verdict {
            Verdict::Passed => icons::ICON_CHECK_CIRCLE,
            Verdict::Failed => icons::ICON_CANCEL,
            Verdict::Error => icons::ICON_ERROR,
            Verdict::Running(_) => icons::ICON_PLAY_ARROW,
            Verdict::Waiting => icons::ICON_SCHEDULE,
            Verdict::NotRun => icons::ICON_REMOVE,
        };
        ui::tone_label(ui, tone(row.verdict), icon_text(icon, row.verdict.label()));
    });
    table_row.col(|ui| {
        let hover = format!("{}\n{}", id.title(), id.slug());
        ui.add(Label::new(id.title()).truncate()).on_hover_text(hover);
        if id.tier() == Tier::Long {
            ui.weak("long");
        }
    });
    let kinds = [id.solver().label(), id.compared_with().label()].map(|kind| Some(kind.to_owned()));
    let kinds = kinds.into_iter().filter(|_| has_all_columns);
    let checks = row.checks().map(|(passed, all)| format!("{passed}/{all}"));
    let time = row.time_s().map(rows::time_label);
    for text in kinds.chain([checks, time, row.ran_on(), row.memory()]) {
        table_row.col(|ui| {
            match text {
                Some(text) => ui.add(Label::new(text).truncate()),
                None => ui.weak("–"),
            };
        });
    }
    table_row.col(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        run_button(ui, row, ui::icon_button(icons::ICON_PLAY_ARROW), &format!("Run {}", id.title()), action);
        if has_page(id) {
            let open = ui.add(ui::icon_button(icons::ICON_OPEN_IN_NEW)).accessible_name(format!("Open {}", id.title()));
            if open.on_hover_text(OPEN_HELP).clicked() {
                *action = Some(Action::Open(id));
            }
        }
    });
}

/// Runs one test, after those that wait.
fn run_button(ui: &mut Ui, row: &Row<'_>, button: Button<'_>, name: &str, action: &mut Option<Action>) {
    let is_queued = matches!(row.verdict, Verdict::Waiting | Verdict::Running(_));
    let is_available = row.id.is_available();
    let why = if is_available { "It is running or waiting" } else { "It reads a board that is only in the repository" };
    let run = ui
        .add_enabled(is_available && !is_queued, button)
        .accessible_name(name)
        .on_hover_text("Run this test")
        .on_disabled_hover_text(why);
    if run.clicked() {
        *action = Some(Action::Run(vec![row.id]));
    }
}

fn last_run_ui(ui: &mut Ui, row: &Row<'_>) {
    let Some(result) = row.result else {
        ui.weak("It ran on its own page, where drawing it takes time too. Run it here to see how long it takes.");
        return;
    };
    let mut facts = vec![("Built in", rows::time_label(result.build_s)), ("Ran in", rows::time_label(result.run_s))];
    facts.extend(result.steps.map(|steps| ("Steps", steps.to_string())));
    facts.extend(result.cells.map(|cells| {
        let cells: Vec<_> = cells.iter().filter(|&&n| n > 1).map(ToString::to_string).collect();
        ("Grid", format!("{} cells", cells.join(" × ")))
    }));
    facts.extend(row.ran_on().map(|on| ("Ran on", on)));
    let memory = row.own_memory().unwrap_or_default();
    for (label, bytes) in [("GPU memory", memory.gpu_bytes), ("CPU memory", memory.cpu_bytes)] {
        if bytes > 0 {
            facts.push((label, rows::bytes_label(bytes)));
        }
    }
    ui::info_grid(ui, "tests:last_run", facts);
}

/// A list to pick one of `options` from, or none, which is called `any`. Its `name` only shows on hover.
fn choice<T: Copy + PartialEq>(
    ui: &mut Ui,
    name: &str,
    any: &'static str,
    picked: &mut Option<T>,
    options: &[T],
    label: impl Fn(T) -> &'static str,
) {
    let shown = picked.map_or(any, &label);
    let list = ComboBox::from_id_salt(("tests:filter", name)).selected_text(shown).width(124.0).show_ui(ui, |ui| {
        ui.selectable_value(picked, None, any);
        for &option in options {
            ui.selectable_value(picked, Some(option), label(option));
        }
    });
    list.response.accessible_name(name).on_hover_text(name);
}
