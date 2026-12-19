//! `Optimiser` tab: parameter ranges, run control, the original-against-best summary, the TDR,
//! S-parameter and score graphs, and the table of saved runs for a [`ViaOptimiser`] driven by the
//! page's live simulation. The draft design only changes when a result is applied.

use egui_plot::{
    Axis, Corner, Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points, Span,
    uniform_grid_spacer,
};
use ec_fdtd_3d::PulsedRun as _;
use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{self, Palette, icons, theme};

use rf_math::SearchDesign as _;

use super::{
    Via3dDriver,
    tdr_view::{TdrCompare, TdrLine, TdrView, TdrViewState, tdr_view_ui},
};
use crate::{
    FeedEnd, ViaConfig, ViaOptimiseOutcome, ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStage,
    ViaOptimiseStatus, ViaOptimiser, ViaResults, ViaSearchParam, s11_limit_ghz,
};

/// One parameter row of the form. `bounds` stays `None` until edited, so untouched limits keep
/// following the draft geometry.
struct ParamRow {
    param: ViaSearchParam,
    enabled: bool,
    bounds: Option<(f64, f64)>,
}

/// Form and progress of the page's optimiser.
pub(super) struct OptimiserState {
    /// Topology `(differential, stitched)` the rows below were built for.
    rows_for: Option<(bool, bool)>,
    /// Trace parameters to tune: one of [`ViaOptimiseSpec::feed_choices`], or none.
    feed: Vec<ViaSearchParam>,
    /// Edited limits of those parameters; the others follow the draft geometry.
    feed_bounds: Vec<(ViaSearchParam, (f64, f64))>,
    body: Vec<ParamRow>,
    pub(super) max_runs: usize,
    /// Re-run the best design on a finer mesh at the end.
    pub(super) confirm: bool,
    engine: Option<ViaOptimiser>,
    start_error: Option<String>,
    /// Saved run shown in the Measurements tab instead of the live one.
    pub(super) inspected: Option<usize>,
    /// Selected tab of [`GRAPHS`].
    graph: usize,
    /// Plot S-parameters over all simulated frequencies, not just the scored range.
    full_band: bool,
}

const GRAPHS: [&str; 3] = ["TDR", "S-parameters", "Score per Run"];
const GRAPH_HEIGHT: f32 = 360.0;

impl Default for OptimiserState {
    fn default() -> Self {
        Self {
            rows_for: None,
            feed: ViaOptimiseSpec::TRACE_WIDTHS.to_vec(),
            feed_bounds: Vec::new(),
            body: Vec::new(),
            max_runs: 10,
            confirm: true,
            engine: None,
            start_error: None,
            inspected: None,
            graph: 0,
            full_band: false,
        }
    }
}

/// How one run is drawn in every graph.
struct RunLine<'a> {
    /// Empty for the runs that are only shown for context.
    name: String,
    point: &'a ViaOptimisePoint,
    color: egui::Color32,
    width: f32,
}

/// All runs, faint ones first, then the original, the best and the `shown` run.
fn run_lines(engine: &ViaOptimiser, shown: usize, dark: bool) -> Vec<RunLine<'_>> {
    let best = engine.best_index().unwrap_or(0);
    let mut lines: Vec<(u8, RunLine<'_>)> = (engine.points().iter().enumerate())
        .map(|(i, point)| {
            let (rank, name, color) = if i == 0 {
                (1, "Original".to_owned(), theme::series(0, dark))
            } else if i == best {
                (2, run_name(engine, i), theme::series(1, dark))
            } else if i == shown {
                (3, run_name(engine, i), theme::series(3, dark))
            } else {
                let grey = egui::Color32::GRAY;
                (0, String::new(), ui::with_alpha(grey, 90))
            };
            let width = if rank == 0 { 1.0 } else { 1.9 };
            let line = RunLine {
                name,
                point,
                color,
                width,
            };
            (rank, line)
        })
        .collect();
    lines.sort_by_key(|(rank, _)| *rank);
    lines.into_iter().map(|(_, line)| line).collect()
}

fn run_name(engine: &ViaOptimiser, index: usize) -> String {
    if index == 0 {
        "Original".to_owned()
    } else if engine.best_index() == Some(index) {
        format!("Best (run {})", index + 1)
    } else if engine.outcome(index) == Some(ViaOptimiseOutcome::MeshCheck) {
        format!("Run {} (fine mesh)", index + 1)
    } else {
        format!("Run {}", index + 1)
    }
}

fn outcome_label(stage: ViaOptimiseStage, outcome: ViaOptimiseOutcome) -> &'static str {
    match (outcome, stage) {
        (ViaOptimiseOutcome::Reference, _) => "Reference",
        (ViaOptimiseOutcome::NewBest, _) => "New best",
        (ViaOptimiseOutcome::NoGain, ViaOptimiseStage::Probe(_)) => "Measured effect",
        (ViaOptimiseOutcome::NoGain, _) => "No improvement",
        (ViaOptimiseOutcome::MeshCheck, _) => "Mesh check",
    }
}

fn tdr_graph_ui(ui: &mut egui::Ui, state: &mut TdrViewState, engine: &ViaOptimiser, shown: usize) {
    let dark = ui.visuals().dark_mode;
    let points = engine.points();
    let view = match (&points[0].results.tdr, &points[shown].results.tdr) {
        (Some(reference), Some(shaded)) => Some(TdrView {
            id: "via_3d_optimiser_plots",
            lines: run_lines(engine, shown, dark)
                .into_iter()
                .filter_map(|line| {
                    Some(TdrLine {
                        name: line.name,
                        tdr: line.point.results.tdr.as_ref()?,
                        color: line.color,
                        width: line.width,
                    })
                })
                .collect(),
            shaded,
            compare: Some(TdrCompare {
                reference_name: run_name(engine, 0),
                reference,
                shaded_name: run_name(engine, shown),
            }),
            target_ohms: Some(engine.spec().target_ohms),
        }),
        _ => None,
    };
    tdr_view_ui(ui, state, view);
}

fn sparam_names(config: &ViaConfig) -> [&'static str; 2] {
    if config.is_differential() {
        ["Sdd11", "Sdd21"]
    } else {
        ["S11", "S21"]
    }
}

/// `|S11|` and `|S21|` side by side, since their useful ranges are tens of dB apart.
fn sparam_graph_ui(ui: &mut egui::Ui, full_band: &mut bool, engine: &ViaOptimiser, shown: usize) {
    let dark = ui.visuals().dark_mode;
    let lines = run_lines(engine, shown, dark);
    let config = engine.original();
    let limit_ghz = s11_limit_ghz(config);
    let band = ui::with_alpha(Palette::of_ui(ui).text_muted, 28);
    ui.horizontal(|ui| {
        ui.label("Frequencies:");
        ui.selectable_value(full_band, false, format!("Scored (≤ {limit_ghz:.0} GHz)"))
            .on_hover_text("The range the worst-case values are taken from");
        ui.selectable_value(full_band, true, "All")
            .on_hover_text("Plane resonances take over above the shaded range");
        ui.weak("For comparison only: the optimiser minimises the TDR error.");
    });
    ui.add_space(4.0);
    let full_band = *full_band;
    let height = ui.available_height().max(160.0);
    ui.columns(2, |columns| {
        for (i, (ui, name)) in columns.iter_mut().zip(sparam_names(config)).enumerate() {
            // Where the curves are not: S11 starts low, S21 starts at the top.
            let corner = [Corner::RightBottom, Corner::LeftBottom][i];
            let mut plot = Plot::new(("via_3d_optimiser_sparams", i, full_band))
                .grid_color(ui::Palette::of_ui(ui).plot_axis)
                .legend(Legend::default().position(corner))
                .x_axis_label("Frequency (GHz)")
                .y_axis_label(format!("|{name}| (dB)"))
                .height(height);
            if !full_band {
                // The default grid only labels decades, which leaves one label in this range.
                let step = (limit_ghz / 8.0).ceil().max(1.0);
                plot = plot
                    .include_x(0.0)
                    .x_grid_spacer(uniform_grid_spacer(move |_| {
                        [step, 5.0 * step, 10.0 * step]
                    }));
            }
            plot.show(ui, |plot| {
                if full_band {
                    plot.span(
                        Span::new("", 0.0..=limit_ghz)
                            .axis(Axis::X)
                            .fill(band)
                            .border_width(0.0),
                    );
                }
                for line in &lines {
                    let Some(sparams) = &line.point.results.sparams else {
                        continue;
                    };
                    let mut curve = if i == 0 {
                        sparams.s11_db()
                    } else {
                        sparams.s21_db()
                    };
                    curve.retain(|&[f, _]| full_band || f <= limit_ghz);
                    plot.line(
                        Line::new(&line.name, PlotPoints::from(curve))
                            .width(line.width)
                            .color(line.color),
                    );
                }
            });
        }
    });
}

/// Overall error of every run, and the best so far, so each choice of best can be checked.
fn score_graph_ui(ui: &mut egui::Ui, engine: &ViaOptimiser, shown: usize) {
    let dark = ui.visuals().dark_mode;
    let muted = Palette::of_ui(ui).text_muted;
    let points = engine.points();
    let at = |i: usize| [(i + 1) as f64, points[i].metrics.score_ohms];
    let best_so_far: Vec<[f64; 2]> = (0..points.len())
        .filter_map(|i| Some([(i + 1) as f64, at(engine.best_after(i)?)[1]]))
        .collect();
    let kinds = [
        (
            "Original",
            ViaOptimiseOutcome::Reference,
            theme::series(0, dark),
            MarkerShape::Circle,
        ),
        (
            "New best",
            ViaOptimiseOutcome::NewBest,
            theme::series(2, dark),
            MarkerShape::Circle,
        ),
        (
            "No improvement",
            ViaOptimiseOutcome::NoGain,
            muted,
            MarkerShape::Circle,
        ),
        (
            "Finer-mesh check",
            ViaOptimiseOutcome::MeshCheck,
            theme::series(1, dark),
            MarkerShape::Diamond,
        ),
    ];
    Plot::new("via_3d_optimiser_scores")
        .grid_color(ui::Palette::of_ui(ui).plot_axis)
        .legend(Legend::default())
        .x_axis_label("Run")
        .y_axis_label("Overall error (Ω)")
        .x_grid_spacer(uniform_grid_spacer(|_| [1.0, 5.0, 10.0]))
        .x_axis_formatter(|mark, _| {
            if mark.value >= 1.0 && mark.value.fract() == 0.0 {
                format!("{:.0}", mark.value)
            } else {
                String::new()
            }
        })
        .include_y(0.0)
        .include_x(0.5)
        .include_x(points.len() as f64 + 0.5)
        .height(ui.available_height().max(160.0))
        .show(ui, |plot| {
            plot.line(
                Line::new("Best so far", PlotPoints::from(best_so_far))
                    .width(1.4)
                    .style(LineStyle::dashed_dense())
                    .color(theme::series(2, dark)),
            );
            for (name, outcome, color, shape) in kinds {
                let runs: Vec<[f64; 2]> = (0..points.len())
                    .filter(|&i| engine.outcome(i) == Some(outcome))
                    .map(at)
                    .collect();
                if !runs.is_empty() {
                    plot.points(
                        Points::new(name, PlotPoints::from(runs))
                            .radius(5.0)
                            .shape(shape)
                            .color(color),
                    );
                }
            }
            plot.points(
                Points::new("", PlotPoints::from(vec![at(shown)]))
                    .radius(9.0)
                    .filled(false)
                    .shape(MarkerShape::Circle)
                    .color(muted),
            );
        });
}

impl OptimiserState {
    pub(super) fn is_running(&self) -> bool {
        self.engine.as_ref().is_some_and(ViaOptimiser::is_running)
    }

    pub(super) fn stop(&mut self) {
        if let Some(engine) = &mut self.engine {
            engine.stop();
        }
    }

    /// Ends a running optimisation because its simulation failed.
    pub(super) fn fail(&mut self, message: &str) {
        if let Some(engine) = self.engine.as_mut().filter(|e| e.is_running()) {
            engine.fail(message.to_owned());
        }
    }

    pub(super) fn points(&self) -> &[ViaOptimisePoint] {
        self.engine.as_ref().map_or(&[], ViaOptimiser::points)
    }

    /// The saved run that simulated exactly `config`, and its index.
    pub(super) fn run_of(&self, config: &ViaConfig) -> Option<(usize, &ViaOptimisePoint)> {
        let engine = self.engine.as_ref()?;
        (engine.points().iter().enumerate())
            .find(|(i, p)| p.config == *config || engine.design(*i) == Some(config))
    }

    pub(super) fn inspected_point(&self) -> Option<&ViaOptimisePoint> {
        self.points().get(self.inspected?)
    }

    pub(super) fn tab_title(&self) -> String {
        match self.points().len() {
            0 => "Optimiser".to_owned(),
            n => format!("Optimiser ({n})"),
        }
    }

    /// `"Run 3: Probe antipad"` while optimising.
    pub(super) fn progress_label(&self) -> Option<String> {
        let engine = self.engine.as_ref()?;
        let (stage, _) = engine.next_candidate()?;
        Some(format!("Run {}: {}", engine.points().len() + 1, stage.label()))
    }

    fn sync_with_config(&mut self, config: &ViaConfig) {
        if !self.feed.is_empty() && !ViaOptimiseSpec::feed_choices(config).contains(&self.feed) {
            self.feed = ViaOptimiseSpec::TRACE_WIDTHS.to_vec();
        }
        let key = (config.is_differential(), config.return_vias.is_some());
        if self.rows_for == Some(key) {
            return;
        }
        self.rows_for = Some(key);
        self.feed = ViaOptimiseSpec::TRACE_WIDTHS.to_vec();
        self.feed_bounds.clear();
        self.body = ViaOptimiseSpec::body_params(config)
            .into_iter()
            .map(|(param, enabled)| ParamRow {
                param,
                enabled,
                bounds: None,
            })
            .collect();
    }

    fn spec(&self, config: &ViaConfig, target_ohms: f64) -> ViaOptimiseSpec {
        let body: Vec<_> = self
            .body
            .iter()
            .filter(|r| r.enabled)
            .map(|r| r.param)
            .collect();
        let mut spec = ViaOptimiseSpec::new(config, target_ohms, &self.feed, &body);
        for var in &mut spec.feed {
            if let Some((_, bounds)) = self.feed_bounds.iter().find(|(p, _)| *p == var.param) {
                var.bounds = *bounds;
            }
        }
        for var in &mut spec.body {
            if let Some(bounds) = self
                .body
                .iter()
                .find(|r| r.param == var.param)
                .and_then(|r| r.bounds)
            {
                var.bounds = bounds;
            }
        }
        spec.max_runs = self.max_runs;
        if !self.confirm {
            spec.confirm_resolution_m = None;
        }
        spec
    }
}

/// Edits a `min – max` range in display units, returning whether it changed.
fn bounds_ui(ui: &mut egui::Ui, unit: LengthUnit, bounds: &mut (f64, f64)) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let mut drag = |ui: &mut egui::Ui, value_m: &mut f64| {
            let mut v = unit.from_m(*value_m);
            let response = ui.add(
                egui::DragValue::new(&mut v)
                    .speed(unit.drag_speed_in_unit())
                    .range(0.01..=1000.0)
                    .max_decimals(3)
                    .suffix(format!(" {}", unit.label())),
            );
            if response.changed() {
                *value_m = unit.to_m(v);
                changed = true;
            }
        };
        drag(ui, &mut bounds.0);
        ui.label("to");
        drag(ui, &mut bounds.1);
    });
    changed
}

/// One line of the original-against-best summary.
struct SummaryRow {
    label: String,
    original: String,
    best: String,
    change: String,
    /// Whether the change is an improvement; `None` where neither direction is.
    better: Option<bool>,
}

fn summary_rows(
    spec: &ViaOptimiseSpec,
    original: &ViaOptimisePoint,
    best: &ViaOptimisePoint,
    unit: LengthUnit,
) -> Vec<SummaryRow> {
    let mut rows = Vec::new();
    for var in spec.feed.iter().chain(&spec.body) {
        let (Some(from), Some(to)) = 
            (original.config.param_value(var.param), best.config.param_value(var.param))
        else {
            continue;
        };
        rows.push(SummaryRow {
            label: var.param.label(&best.config),
            original: unit.format(from),
            best: unit.format(to),
            change: format!("{:+.1} %", 100.0 * (to / from - 1.0)),
            better: None,
        });
    }

    // Compared as printed, so the change always matches the two values next to it.
    let mut metric = |label: String,
                      from: Option<f64>,
                      to: Option<f64>,
                      suffix: &str,
                      cost: &dyn Fn(f64) -> f64| {
        let (Some(from), Some(to)) = (from, to) else {
            return;
        };
        let [from, to] = [from, to].map(|v| (100.0 * v).round() / 100.0);
        let gain = cost(from) - cost(to);
        rows.push(SummaryRow {
            label,
            original: format!("{from:.2} {suffix}"),
            best: format!("{to:.2} {suffix}"),
            change: format!("{:+.2} {suffix}", to - from),
            better: (gain.abs() >= 0.005).then_some(gain > 0.0),
        });
    };
    let off_target = |z: f64| (z - spec.target_ohms).abs();
    let (a, b) = (&original.metrics, &best.metrics);
    let ohms = "Ω";
    for end in FeedEnd::ALL {
        metric(
            format!("Port {} trace impedance", end.port()),
            Some(a.trace_ohms(end)),
            Some(b.trace_ohms(end)),
            ohms,
            &off_target,
        );
    }
    metric(
        "Via core impedance".to_owned(),
        a.core_ohms,
        b.core_ohms,
        ohms,
        &off_target,
    );
    metric(
        "Via peak error".to_owned(),
        Some(a.via_peak_ohms),
        Some(b.via_peak_ohms),
        ohms,
        &|e| e,
    );
    metric(
        "Overall error (minimised)".to_owned(),
        Some(a.score_ohms),
        Some(b.score_ohms),
        ohms,
        &|e| e,
    );
    let limit_ghz = s11_limit_ghz(&best.config);
    let [s11, s21] = sparam_names(&best.config);
    metric(
        format!("Worst |{s11}| (≤ {limit_ghz:.0} GHz)"),
        a.worst_s11_db,
        b.worst_s11_db,
        "dB",
        &|db| db,
    );
    metric(
        format!("Worst |{s21}| (≤ {limit_ghz:.0} GHz)"),
        a.worst_s21_db,
        b.worst_s21_db,
        "dB",
        &|db| -db,
    );
    rows
}

impl Via3dDriver {
    /// Starts optimising the draft configuration on the live simulation.
    pub(super) fn start_optimiser(&mut self) {
        self.optimiser.sync_with_config(&self.draft_config);
        self.clear_inspection();
        let spec = self
            .optimiser
            .spec(&self.draft_config, self.search.form.target_value);
        let original = self.reusable_original().cloned();
        match ViaOptimiser::new(&self.draft_config, spec) {
            Ok(mut engine) => {
                if let Some(results) = original {
                    engine.record(results);
                }
                self.optimiser.start_error = None;
                self.optimiser.engine = Some(engine);
                self.run_optimiser_candidate();
            }
            Err(err) => self.optimiser.start_error = Some(err),
        }
    }

    /// Results of the draft design from an earlier run, which save simulating it again.
    fn reusable_original(&self) -> Option<&ViaResults> {
        let same_ports = self.draft_config.port_ohms == self.search.form.target_value;
        let (results, _) = self.simulated_draft().filter(|_| same_ports)?;
        Some(results)
    }

    /// Makes `config` the draft design, with the impedance target it was made for.
    fn adopt_design(&mut self, config: ViaConfig) {
        self.search.form.target_value = config.port_ohms;
        self.draft_config = config;
    }

    /// Records the completed run and launches the next one, or selects the best design.
    pub(super) fn advance_optimiser(&mut self) {
        let Some(engine) = &mut self.optimiser.engine else {
            return;
        };
        engine.record(self.live.results().clone());
        if engine.is_running() {
            self.run_optimiser_candidate();
            return;
        }
        self.live.halt();
        if !matches!(engine.status(), ViaOptimiseStatus::Failed(_)) {
            self.optimiser.inspected = engine.best_index();
        }
    }

    fn run_optimiser_candidate(&mut self) {
        let Some((_, config)) = self
            .optimiser
            .engine
            .as_ref()
            .and_then(ViaOptimiser::next_candidate)
        else {
            return;
        };
        self.rebake_with_run_state(config.clone(), true, false);
        if let Some(err) = self.live.last_error.clone() {
            self.optimiser.fail(&err);
        }
    }

    pub(super) fn optimiser_tab_ui(&mut self, ui: &mut egui::Ui) {
        self.optimiser.sync_with_config(&self.draft_config);
        egui::ScrollArea::vertical()
            .id_salt("via_3d:optimiser_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Optimise Traces and Via Together"), |ui| {
                    ui.weak(
                        "Fits every selected parameter to the whole TDR curve at once. Each run \
                         is one full 3D FDTD simulation. Your design stays as it is until you \
                         apply a result.",
                    );
                    ui.add_space(4.0);
                    let idle = !self.is_searching() && !self.live.is_running();
                    ui.add_enabled_ui(idle, |ui| self.optimiser_form_ui(ui));
                    ui.add_space(6.0);
                    self.optimiser_controls_ui(ui);
                });
                if self.optimiser.points().is_empty() {
                    return;
                }
                ui.add_space(6.0);
                self.optimiser_summary_ui(ui);
                self.optimiser_graphs_ui(ui);
                self.optimiser_table_ui(ui);
            });
    }

    fn optimiser_form_ui(&mut self, ui: &mut egui::Ui) {
        let config = &self.draft_config;
        let unit = self.unit;
        let target = self.search.form.target_value;
        let mut new_target = target;
        let resolved = self.optimiser.spec(config, target);
        let original_known = self.reusable_original().is_some();
        let current = |param: ViaSearchParam| {
            config
                .param_value(param)
                .map_or_else(|| "—".to_owned(), |v| unit.format(v))
        };
        let state = &mut self.optimiser;

        egui::Grid::new("via_3d:optimiser_form")
            .num_columns(3)
            .spacing([16.0, 6.0])
            .show(ui, |ui| {
                ui.strong("Parameter");
                ui.strong("Draft");
                ui.strong("Allowed range");
                ui.end_row();

                let feed_label = |feed: &[ViaSearchParam]| match feed {
                    [] => "Keep traces as drawn".to_owned(),
                    [param] => param.label(config),
                    _ => "Trace widths W1 and W2".to_owned(),
                };
                egui::ComboBox::from_id_salt("via_3d:optimiser_feed")
                    .selected_text(feed_label(&state.feed))
                    .show_ui(ui, |ui| {
                        for feed in ViaOptimiseSpec::feed_choices(config).into_iter().chain([vec![]]) {
                            let label = feed_label(&feed);
                            ui.selectable_value(&mut state.feed, feed, label);
                        }
                    })
                    .response
                    .on_hover_text(
                        "Each width is matched to its own part of the TDR curve: W1 at port 1 and W2 \
                         at port 2",
                    );
                if resolved.feed.is_empty() {
                    ui.weak("—");
                    ui.weak("fixed");
                }
                for (i, feed) in resolved.feed.iter().enumerate() {
                    if i > 0 {
                        ui.label("");
                    }
                    ui.horizontal(|ui| {
                        if let ViaSearchParam::TraceWidth(end) = feed.param {
                            ui.weak(format!("W{}", end.port()));
                        }
                        ui.label(current(feed.param));
                    });
                    let mut bounds = feed.bounds;
                    if bounds_ui(ui, unit, &mut bounds) {
                        state.feed_bounds.retain(|(p, _)| *p != feed.param);
                        state.feed_bounds.push((feed.param, bounds));
                    }
                    if i + 1 < resolved.feed.len() {
                        ui.end_row();
                    }
                }
                ui.end_row();

                for row in &mut state.body {
                    ui::checkbox(ui, &mut row.enabled, row.param.label(config));
                    ui.label(current(row.param));
                    match resolved.body.iter().find(|v| v.param == row.param) {
                        Some(var) => {
                            let mut bounds = var.bounds;
                            if bounds_ui(ui, unit, &mut bounds) {
                                row.bounds = Some(bounds);
                            }
                        }
                        None => {
                            ui.weak("fixed");
                        }
                    }
                    ui.end_row();
                }
            });

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label("Target");
            ui.add(
                egui::DragValue::new(&mut new_target)
                    .speed(0.5)
                    .range(10.0..=200.0)
                    .suffix(" Ω"),
            );
            ui.add_space(12.0);
            ui.label("Max tuning runs");
            ui.add(egui::DragValue::new(&mut state.max_runs).range(2..=30));
            ui.add_space(12.0);
            let fine = ViaOptimiseSpec::new(config, target, &[], &[]).confirm_resolution_m;
            ui.add_enabled_ui(fine.is_some(), |ui| {
                ui::checkbox(ui, &mut state.confirm, "Confirm on a finer mesh")
                    .on_hover_text(match fine {
                        Some(r) => format!(
                            "Re-runs the best design once at {} cells (several times slower)",
                            unit.format(r)
                        ),
                        None => String::new(),
                    })
                    .on_disabled_hover_text("The draft already uses a fine mesh");
            });
        });
        let confirm = state.confirm && resolved.confirm_resolution_m.is_some();
        let mut plan = vec![format!("up to {} tuning runs", state.max_runs)];
        if confirm {
            plan.push("1 finer-mesh check".to_owned());
        }
        ui.weak(if original_known {
            format!(
                "Simulates {}. Your original design is already simulated and is reused.",
                plan.join(" and ")
            )
        } else {
            plan.insert(0, "your original design".to_owned());
            format!("Simulates {}.", plan.join(", then "))
        });
        if new_target != target {
            self.set_target_ohms(new_target);
        }
    }

    fn optimiser_controls_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(run) = self.optimiser.progress_label() {
            let cur = self.live.sim().current_step();
            let tot = self.live.run().total_steps().max(1);
            ui.horizontal(|ui| {
                if ui
                    .button(ui::icon_text(icons::ICON_STOP, "Stop"))
                    .clicked()
                {
                    self.stop_search();
                }
                ui.add(
                    ui::progress_bar((cur as f32 / tot as f32).clamp(0.0, 1.0))
                        .text(format!("{run} — {cur}/{tot} steps")),
                );
            });
            return;
        }
        let valid = self.draft_config.validate();
        let idle = !self.is_searching() && !self.live.is_running();
        if ui
            .add_enabled(
                idle && valid.is_ok(),
                egui::Button::new(ui::icon_text(icons::ICON_SEARCH, "Optimise")),
            )
            .clicked()
        {
            self.start_optimiser();
        }
        if let Err(err) = &valid {
            ui.colored_label(ui::Tone::Fail.in_ui(ui), err);
        }
        if let Some(err) = &self.optimiser.start_error {
            ui.colored_label(ui::Tone::Fail.in_ui(ui), err);
        }

        let Some(engine) = &self.optimiser.engine else {
            return;
        };
        let summary = match (engine.best_index(), engine.best(), engine.points().first()) {
            (Some(i), Some(best), Some(first)) => format!(
                "best is run {}, error {:.2} Ω (original {:.2} Ω)",
                i + 1,
                best.metrics.score_ohms,
                first.metrics.score_ohms
            ),
            _ => "no completed runs".to_owned(),
        };
        let (tone, text) = match engine.status() {
            ViaOptimiseStatus::Running => return,
            ViaOptimiseStatus::Converged => (ui::Tone::Pass, format!("Converged: {summary}")),
            ViaOptimiseStatus::Stopped => (ui::Tone::Warn, format!("Stopped: {summary}")),
            ViaOptimiseStatus::Failed(err) => (ui::Tone::Fail, format!("{err}; {summary}")),
        };
        ui.colored_label(tone.in_ui(ui), text);
        for caveat in engine.caveats() {
            ui.colored_label(ui::Tone::Warn.in_ui(ui), caveat);
        }
    }

    /// Original against best design, with the buttons that put either into the Calculator.
    fn optimiser_summary_ui(&mut self, ui: &mut egui::Ui) {
        let Some(engine) = &self.optimiser.engine else {
            return;
        };
        let (Some(best_index), Some(original)) = (engine.best_index(), engine.points().first())
        else {
            return;
        };
        let best = &engine.points()[best_index];
        let idle = !self.is_searching() && !self.live.is_running();
        let mut adopt = None;
        ui::card(
            ui,
            Some(if engine.is_running() {
                "Best Design So Far"
            } else {
                "Best Design Found"
            }),
            |ui| {
                if best_index == 0 {
                    ui.label(if engine.is_running() {
                        "No run has beaten your original design yet."
                    } else {
                        "No run beat your original design, so there is nothing to apply."
                    });
                } else {
                    let rows = summary_rows(engine.spec(), original, best, self.unit);
                    egui::Grid::new("via_3d:optimiser_summary")
                        .striped(true)
                        .num_columns(4)
                        .spacing([24.0, 4.0])
                        .show(ui, |ui| {
                            ui.strong("");
                            ui.strong("Original");
                            ui.strong(format!("Best (run {})", best_index + 1));
                            ui.strong("Change");
                            ui.end_row();
                            for row in rows {
                                ui.label(row.label);
                                ui.label(row.original);
                                ui.label(row.best);
                                match row.better {
                                    Some(true) => {
                                        ui.colored_label(ui::Tone::Pass.in_ui(ui), row.change)
                                    }
                                    Some(false) => {
                                        ui.colored_label(ui::Tone::Warn.in_ui(ui), row.change)
                                    }
                                    None => ui.label(row.change),
                                };
                                ui.end_row();
                            }
                        });
                }
                if let Some(check) =
                    (engine.points().iter()).find(|p| p.stage == ViaOptimiseStage::Confirm)
                {
                    let s11 = check
                        .metrics
                        .worst_s11_db
                        .map_or_else(String::new, |db| format!(", worst S11 {db:.1} dB"));
                    ui.add_space(4.0);
                    ui.label(format!(
                        "Finer-mesh check ({} cells): overall error {:.2} Ω{s11}.",
                        self.unit.format(check.config.resolution_m),
                        check.metrics.score_ohms,
                    ));
                }

                if let Some(i) = engine.better_s11_run()
                    && let Some(s11) = engine.points()[i].metrics.worst_s11_db
                {
                    ui.add_space(4.0);
                    ui.colored_label(
                        ui::Tone::Warn.in_ui(ui),
                        format!(
                            "Run {} has a lower worst S11 ({s11:.1} dB) but a larger TDR error.",
                            i + 1
                        ),
                    );
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    let mut button = |ui: &mut egui::Ui, index: usize, text: &str, done: &str| {
                        let Some(design) = engine.design(index) else {
                            return;
                        };
                        let current = *design == self.draft_config;
                        let label = if current { done } else { text };
                        if ui
                            .add_enabled(idle && !current, egui::Button::new(label))
                            .clicked()
                        {
                            adopt = Some(design.clone());
                        }
                    };
                    if best_index != 0 {
                        button(ui, best_index, "Apply Best Design", "Best Design in Use");
                    }
                    button(ui, 0, "Restore Original", "Original in Use");
                });
            },
        );
        ui.add_space(6.0);
        if let Some(config) = adopt {
            self.adopt_design(config);
        }
    }

    /// The run highlighted in the graphs: the inspected one, or else the best so far.
    fn shown_run(&self) -> usize {
        let best = self.optimiser.engine.as_ref().and_then(|e| e.best_index());
        let inspected = self.optimiser.inspected;
        inspected
            .filter(|&i| i < self.optimiser.points().len())
            .or(best)
            .unwrap_or(0)
    }

    fn optimiser_graphs_ui(&mut self, ui: &mut egui::Ui) {
        let shown = self.shown_run();
        let Some(engine) = &self.optimiser.engine else {
            return;
        };
        let title = format!("Graphs: {}", run_name(engine, shown));
        let graph = &mut self.optimiser.graph;
        let full_band = &mut self.optimiser.full_band;
        let tdr_view = &mut self.tdr_view;
        ui::card(ui, Some(&title), |ui| {
            ui::tab_bar(ui, |ui| {
                ui::tab_strip(ui, "via_3d:optimiser_graphs", GRAPHS, graph, true);
            });
            let size = egui::vec2(ui.available_width(), GRAPH_HEIGHT);
            let layout = egui::Layout::top_down(egui::Align::LEFT);
            ui.allocate_ui_with_layout(size, layout, |ui| match *graph {
                0 => tdr_graph_ui(ui, tdr_view, engine, shown),
                1 => sparam_graph_ui(ui, full_band, engine, shown),
                _ => score_graph_ui(ui, engine, shown),
            });
        });
        ui.add_space(6.0);
    }

    fn optimiser_table_ui(&mut self, ui: &mut egui::Ui) {
        let Some(engine) = &self.optimiser.engine else {
            return;
        };
        let unit = self.unit;
        let spec = engine.spec();
        let params: Vec<ViaSearchParam> = spec
            .feed
            .iter()
            .chain(&spec.body)
            .map(|v| v.param)
            .collect();
        let best = engine.best_index();
        let limit_ghz = s11_limit_ghz(engine.original());
        let shown = self.shown_run();
        let better_s11 = engine.better_s11_run();
        let or_dash = |v: Option<f64>, digits: usize, suffix: &str| {
            v.map_or_else(|| "—".to_owned(), |v| format!("{v:.digits$} {suffix}"))
        };
        let idle = !self.is_searching() && !self.live.is_running();
        let (mut inspect, mut apply) = (None, None);
        ui::card(ui, Some("Runs (Saved Configs)"), |ui| {
            egui::ScrollArea::horizontal()
                .id_salt("via_3d:optimiser_table_scroll")
                .show(ui, |ui| {
                    egui::Grid::new("via_3d:optimiser_table")
                        .striped(true)
                        .spacing([14.0, 4.0])
                        .show(ui, |ui| {
                            ui.strong("Run");
                            ui.strong("Use");
                            ui.strong("Outcome");
                            ui.strong("Overall error")
                                .on_hover_text("Minimised by the optimiser: the lowest wins");
                            ui.strong("vs best before").on_hover_text(
                                "Overall error minus that of the best run before this one",
                            );
                            for p in &params {
                                ui.strong(p.label(engine.original()));
                            }
                            for title in ["Port 1 trace Z", "Port 2 trace Z", "Core Z", "Via peak error"] {
                                ui.strong(title);
                            }
                            for name in sparam_names(engine.original()) {
                                ui.strong(format!("{name} ≤ {limit_ghz:.0} GHz"))
                                    .on_hover_text("Worst value in this range");
                            }
                            ui.end_row();

                            for (i, point) in engine.points().iter().enumerate() {
                                let m = &point.metrics;
                                let mut name = format!("{}. {}", i + 1, point.stage.label());
                                if best == Some(i) {
                                    name.push_str(" (best)");
                                }
                                if ui.selectable_label(shown == i, name).clicked() {
                                    inspect = Some(i);
                                }
                                if ui
                                    .add_enabled(idle, egui::Button::new("Apply").small())
                                    .on_hover_text("Copy this design into the Calculator")
                                    .clicked()
                                {
                                    apply = Some(i);
                                }
                                let outcome = engine.outcome(i);
                                let text = outcome.map_or("—", |o| outcome_label(point.stage, o));
                                match outcome {
                                    Some(ViaOptimiseOutcome::NewBest) => {
                                        ui.colored_label(ui::Tone::Pass.in_ui(ui), text)
                                    }
                                    _ => ui.weak(text),
                                };
                                ui.label(format!("{:.2} Ω", m.score_ohms));
                                ui.label(engine.best_before(i).map_or_else(
                                    || "—".to_owned(),
                                    |b| {
                                        let before = engine.points()[b].metrics.score_ohms;
                                        format!("{:+.2} Ω", m.score_ohms - before)
                                    },
                                ));
                                for p in &params {
                                    ui.label(
                                        point.config.param_value(*p)
                                            .map_or_else(|| "—".to_owned(), |v| unit.format(v)),
                                    );
                                }
                                for end in FeedEnd::ALL {
                                    ui.label(format!("{:.2} Ω", m.trace_ohms(end)));
                                }
                                ui.label(or_dash(m.core_ohms, 2, "Ω"));
                                ui.label(format!("{:.2} Ω", m.via_peak_ohms));
                                let s11 = or_dash(m.worst_s11_db, 1, "dB");
                                if better_s11 == Some(i) {
                                    ui.colored_label(ui::Tone::Warn.in_ui(ui), s11)
                                        .on_hover_text("Lower than the best design's");
                                } else {
                                    ui.label(s11);
                                }
                                ui.label(or_dash(m.worst_s21_db, 2, "dB"));
                                ui.end_row();
                            }
                        });
                });
            ui.weak(
                "Click a run to highlight it in the graphs. Its Z0(f) and port voltages are under \
                 Measurements. Probes change one parameter to measure its effect, so they need not \
                 improve the design.",
            );
        });

        if let Some(config) = apply.and_then(|i| engine.design(i)).cloned() {
            self.adopt_design(config);
        }
        if let Some(i) = inspect {
            self.clear_inspection();
            self.optimiser.inspected = Some(i);
        }
    }
}
