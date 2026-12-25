//! `Optimiser` tab: the parameters to tune, run control, the progress through every stage, the
//! original-against-best summary, and the TDR, S-parameter and score graphs for a [`ViaOptimiser`].
//! The page simulates each [`OptimiserPanel::next_config`] and hands back its results. The design
//! only changes when a result is applied.
//! The optimiser itself: @design(via_optimiser).

use egui_plot::{
    Axis, Corner, Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points, Span,
    uniform_grid_spacer,
};
use gpu_common::profiler::{self, ProfileSession};
use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{self, Palette, icons, theme};

use rf_math::SearchDesign as _;

use via_design::ui::tdr_view::{TdrCompare, TdrLine, TdrView, TdrViewState, tdr_view_ui};
use via_3d::{
    FeedEnd, ViaConfig, ViaOptimiseOutcome, ViaOptimisePhase, ViaOptimisePoint, ViaOptimiseSpec,
    ViaOptimiseStage, ViaOptimiseStatus, ViaOptimiser, ViaResults, ViaSearchParam, ViaSolver, s11_limit_ghz,
};
use via_25d::StartingOptimiser;

/// One parameter row of the form. `bounds` stays `None` until edited, so untouched limits keep
/// following the draft geometry.
struct ParamRow {
    param: ViaSearchParam,
    enabled: bool,
    bounds: Option<(f64, f64)>,
}

/// What the page tells [`OptimiserPanel::ui`] about itself.
pub struct OptimiserView<'a> {
    /// The design being edited, which the next start optimises.
    pub design: &'a ViaConfig,
    pub target_ohms: f64,
    pub unit: LengthUnit,
    /// Nothing else is running in 3D.
    pub is_idle: bool,
    pub is_paused: bool,
    /// How far the current run is, and how many steps it takes.
    pub steps: (usize, usize),
    /// `design` was simulated before.
    pub is_original_known: bool,
}

/// What the user asked for in [`OptimiserPanel::ui`].
#[derive(Clone, Debug, PartialEq)]
pub enum OptimiserAction {
    Start,
    /// End it for good, keeping its finished runs.
    Cancel,
    SetTarget(f64),
    /// Make this the design.
    Use(Box<ViaConfig>),
    /// A run was picked: [`OptimiserPanel::inspected`].
    Inspect,
}

/// The form, the optimiser that is running or ended last, and the run being looked at.
pub struct OptimiserPanel {
    /// Topology `(differential, with an antipad)` the rows below were built for.
    rows_for: Option<(bool, bool)>,
    /// Both widths, then the gap of a pair. The gap is never enabled together with a width.
    feed: Vec<ParamRow>,
    body: Vec<ParamRow>,
    pub max_runs: usize,
    /// Re-run the best design on a finer mesh at the end.
    pub confirm: bool,
    /// The next engine, while its first runs are worked out.
    preparing: Option<Preparing>,
    engine: Option<ViaOptimiser>,
    start_error: Option<String>,
    /// The saved run that the page should show instead of its latest one.
    pub inspected: Option<usize>,
    /// Selected tab of [`GRAPHS`].
    graph: usize,
    /// Show every value of each run in the progress table, not just its score.
    detailed: bool,
    /// Plot S-parameters over all simulated frequencies, not just the scored range.
    full_band: bool,
    tdr: TdrViewState,
}

struct Preparing {
    engine: StartingOptimiser,
    /// Results of the original, if it was simulated before.
    original: Option<ViaResults>,
    /// The profiler records while there is one.
    _session: ProfileSession,
}

const GRAPHS: [&str; 3] = ["TDR", "S-parameters", "Score per Run"];
const GRAPH_HEIGHT: f32 = 360.0;

impl Default for OptimiserPanel {
    fn default() -> Self {
        Self {
            rows_for: None,
            feed: Vec::new(),
            body: Vec::new(),
            max_runs: 10,
            confirm: true,
            preparing: None,
            engine: None,
            start_error: None,
            inspected: None,
            graph: 0,
            detailed: false,
            full_band: false,
            tdr: TdrViewState::default(),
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
        (ViaOptimiseOutcome::NoGain, ViaOptimiseStage::Probe(_)) => "Effect measured",
        (ViaOptimiseOutcome::NoGain, _) => "No improvement",
        (ViaOptimiseOutcome::MeshCheck, _) => "Check only",
    }
}

/// What `stage` does, in a few words.
fn stage_description(
    stage: ViaOptimiseStage,
    spec: &ViaOptimiseSpec,
    config: &ViaConfig,
) -> String {
    match stage {
        ViaOptimiseStage::Original => "Your design, as the reference".to_owned(),
        ViaOptimiseStage::WarmStart => "First guess from fast 2D models".to_owned(),
        ViaOptimiseStage::Probe(param) => {
            format!("Moves {} to measure its effect", param.symbol(config))
        }
        ViaOptimiseStage::Refine if spec.body.is_empty() => "Corrects the traces".to_owned(),
        ViaOptimiseStage::Refine => "Moves every ticked parameter together".to_owned(),
        ViaOptimiseStage::Confirm => "Repeats the best design on a finer mesh".to_owned(),
    }
}

/// The part of the TDR curve that `param` moves most, named as on the graph.
fn mostly_affects(param: ViaSearchParam) -> &'static str {
    match param {
        ViaSearchParam::TraceWidth(FeedEnd::Entry) => "Entry trace",
        ViaSearchParam::TraceWidth(FeedEnd::Exit) => "Exit trace",
        ViaSearchParam::TraceGap => "Both traces",
        ViaSearchParam::AntipadRadius | ViaSearchParam::PadDiameter => "Entry and exit transitions",
        _ => "Via core",
    }
}

/// How `to` differs from the run it stepped away from: `"Rc +10%, W0 -2.1%"`.
fn changes(spec: &ViaOptimiseSpec, from: &ViaConfig, to: &ViaConfig, unit: LengthUnit) -> String {
    let mut out: Vec<String> = (spec.feed.iter().chain(&spec.body))
        .filter_map(|v| {
            let percent = 100.0 * (to.param_value(v.param)? / from.param_value(v.param)? - 1.0);
            let digits = usize::from(percent.abs() < 10.0);
            (percent.abs() >= 0.05)
                .then(|| format!("{} {percent:+.digits$}%", v.param.symbol(to)))
        })
        .collect();
    if from.resolution_m != to.resolution_m {
        let [a, b] = [from, to].map(|c| unit.format(c.resolution_m));
        out.push(format!("Cells {a} → {b}"));
    }
    if out.is_empty() {
        "Nothing".to_owned()
    } else {
        out.join(", ")
    }
}

fn tdr_graph_ui(ui: &mut egui::Ui, state: &mut TdrViewState, engine: &ViaOptimiser, shown: usize) {
    let dark = ui.visuals().dark_mode;
    let points = engine.points();
    let view = match (&points[0].results.tdr, &points[shown].results.tdr) {
        (Some(reference), Some(shaded)) => Some(TdrView {
            id: "via_optimiser_plots",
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
                is_progress: true,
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
            let mut plot = Plot::new(("via_optimiser_sparams", i, full_band))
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

/// Score of every run, and the best so far, so each choice of best can be checked.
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
    Plot::new("via_optimiser_scores")
        .grid_color(ui::Palette::of_ui(ui).plot_axis)
        .legend(Legend::default())
        .x_axis_label("Run")
        .y_axis_label("Score (Ω), lower is better")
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

impl OptimiserPanel {
    /// Starts to optimise `design`. Its first runs are worked out in the background: see [`Self::poll_start`].
    /// `original` is what `design` gave before, which saves simulating it again.
    pub fn start(&mut self, design: &ViaConfig, target_ohms: f64, original: Option<ViaResults>) {
        self.sync_with_config(design);
        let spec = self.spec(design, target_ohms);
        // The page draws all the time while it searches, so it needs no call to do so
        let session = profiler::session("Via: first guess of the optimiser");
        match StartingOptimiser::new(design, spec, || ()) {
            Ok(engine) => {
                (self.engine, self.start_error, self.inspected) = (None, None, None);
                self.preparing = Some(Preparing { engine, original, _session: session });
            }
            Err(err) => self.start_error = Some(err),
        }
    }

    /// Returns whether the first run has just become ready.
    pub fn poll_start(&mut self) -> bool {
        let Some(engine) = self.preparing.as_mut().and_then(|p| p.engine.poll()) else {
            return false;
        };
        let original = self.preparing.take().and_then(|p| p.original);
        match engine {
            Ok(mut engine) => {
                if let Some(results) = original {
                    engine.record(results);
                }
                self.engine = Some(engine);
                true
            }
            Err(err) => {
                self.start_error = Some(err);
                false
            }
        }
    }

    /// The config to simulate next, while it is running.
    pub fn next_config(&self) -> Option<&ViaConfig> {
        Some(self.engine.as_ref()?.next_candidate()?.1)
    }

    /// Takes the results of [`Self::next_config`]. After the last run the best one is inspected.
    pub fn record(&mut self, results: ViaResults) {
        let Some(engine) = self.engine.as_mut().filter(|e| e.is_running()) else {
            return;
        };
        engine.record(results);
        if !engine.is_running() && !matches!(engine.status(), ViaOptimiseStatus::Failed(_)) {
            self.inspected = engine.best_index();
        }
    }

    /// Also while its first runs are worked out.
    pub fn is_running(&self) -> bool {
        self.is_preparing() || self.engine.as_ref().is_some_and(ViaOptimiser::is_running)
    }

    /// Whether there is no run to simulate yet.
    pub fn is_preparing(&self) -> bool {
        self.preparing.is_some()
    }

    /// Ends it early and keeps its runs.
    pub fn stop(&mut self) {
        self.preparing = None;
        if let Some(engine) = &mut self.engine {
            engine.stop();
        }
    }

    /// Ends a running optimisation because its simulation failed.
    pub fn fail(&mut self, message: &str) {
        if let Some(engine) = self.engine.as_mut().filter(|e| e.is_running()) {
            engine.fail(message.to_owned());
        }
    }

    pub fn points(&self) -> &[ViaOptimisePoint] {
        self.engine.as_ref().map_or(&[], ViaOptimiser::points)
    }

    /// The saved run that simulated exactly `config`, and its index.
    pub fn run_of(&self, config: &ViaConfig) -> Option<(usize, &ViaOptimisePoint)> {
        let engine = self.engine.as_ref()?;
        (engine.points().iter().enumerate())
            .find(|(i, p)| p.config == *config || engine.design(*i) == Some(config))
    }

    pub fn inspected_point(&self) -> Option<&ViaOptimisePoint> {
        self.points().get(self.inspected?)
    }

    /// Title for the tab, with the number of saved runs.
    pub fn tab_title(&self) -> String {
        match self.points().len() {
            0 => "Optimiser".to_owned(),
            n => format!("Optimiser ({n})"),
        }
    }

    /// `"Run 3: Probe antipad"` while optimising.
    pub fn progress_label(&self) -> Option<String> {
        if self.is_preparing() {
            return Some("Preparing".to_owned());
        }
        let engine = self.engine.as_ref()?;
        let (stage, _) = engine.next_candidate()?;
        Some(format!("Run {}: {}", engine.points().len() + 1, stage.label()))
    }

    fn sync_with_config(&mut self, config: &ViaConfig) {
        let key = (config.is_differential(), config.has_antipad());
        if self.rows_for != Some(key) {
            self.rows_for = Some(key);
            let row = |(param, enabled)| ParamRow {
                param,
                enabled,
                bounds: None,
            };
            let widths = ViaOptimiseSpec::TRACE_WIDTHS.map(|p| (p, true));
            let gap = config
                .is_differential()
                .then_some((ViaSearchParam::TraceGap, false));
            self.feed = widths.into_iter().chain(gap).map(row).collect();
            let body = ViaOptimiseSpec::body_params(config);
            self.body = body.into_iter().map(row).collect();
        }
        // The gap can't match two different lines, which the widths still can.
        let gap = ViaSearchParam::TraceGap;
        if !is_offered(gap, config) && self.feed.iter().any(|r| r.enabled && r.param == gap) {
            self.enable_feed(gap, false);
            for param in ViaOptimiseSpec::TRACE_WIDTHS {
                self.enable_feed(param, true);
            }
        }
    }

    /// Turns a trace parameter on or off, and off those it can't be tuned together with.
    fn enable_feed(&mut self, param: ViaSearchParam, enabled: bool) {
        let is_gap = |p| p == ViaSearchParam::TraceGap;
        for row in &mut self.feed {
            if row.param == param {
                row.enabled = enabled;
            } else if enabled && is_gap(row.param) != is_gap(param) {
                row.enabled = false;
            }
        }
    }

    pub fn spec(&self, config: &ViaConfig, target_ohms: f64) -> ViaOptimiseSpec {
        let [feed, body] = [&self.feed, &self.body].map(|rows| {
            let enabled = rows.iter().filter(|r| r.enabled);
            enabled.map(|r| r.param).collect::<Vec<_>>()
        });
        let mut spec = ViaOptimiseSpec::new(ViaSolver::Fdtd3d, config, target_ohms, &feed, &body);
        for var in spec.feed.iter_mut().chain(&mut spec.body) {
            let mut rows = self.feed.iter().chain(&self.body);
            let row = rows.find(|r| r.param == var.param);
            if let Some(bounds) = row.and_then(|r| r.bounds) {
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

/// Whether `param` can tune the traces of `config`.
fn is_offered(param: ViaSearchParam, config: &ViaConfig) -> bool {
    ViaOptimiseSpec::feed_choices(config)
        .iter()
        .any(|choice| choice.contains(&param))
}

/// Column widths of the parameter list.
const PARAM_COLUMNS: [f32; 5] = [220.0, 90.0, 210.0, 190.0, 90.0];
const PARAM_ROW_HEIGHT: f32 = 26.0;

/// One cell of the parameter list, in `column` of [`PARAM_COLUMNS`].
fn param_cell(ui: &mut egui::Ui, column: usize, add_contents: impl FnOnce(&mut egui::Ui)) {
    let size = egui::vec2(PARAM_COLUMNS[column], PARAM_ROW_HEIGHT);
    let layout = egui::Layout::left_to_right(egui::Align::Center);
    ui.allocate_ui_with_layout(size, layout, |ui| {
        ui.set_width(size.x);
        add_contents(ui);
    });
}

/// One parameter: a checkbox, its value in the draft, its range, what it does and its best value.
/// Returns the checkbox's new state when it was clicked.
fn param_row_ui(
    ui: &mut egui::Ui,
    row: &mut ParamRow,
    config: &ViaConfig,
    unit: LengthUnit,
    resolved: &ViaOptimiseSpec,
    best: Option<f64>,
) -> Option<bool> {
    let mut enabled = row.enabled;
    let or_dash = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |v| unit.format(v));
    ui.horizontal(|ui| {
        param_cell(ui, 0, |ui| {
            ui::checkbox(ui, &mut enabled, row.param.label(config));
        });
        param_cell(ui, 1, |ui| {
            ui.label(or_dash(config.param_value(row.param)));
        });
        param_cell(ui, 2, |ui| {
            let mut vars = resolved.feed.iter().chain(&resolved.body);
            match vars.find(|v| v.param == row.param) {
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
        });
        param_cell(ui, 3, |ui| {
            ui.weak(mostly_affects(row.param));
        });
        param_cell(ui, 4, |ui| {
            ui.label(or_dash(best));
        });
    });
    (enabled != row.enabled).then_some(enabled)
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
        "Score (minimised)".to_owned(),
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

impl OptimiserPanel {
    /// The whole tab.
    pub fn ui(&mut self, ui: &mut egui::Ui, view: &OptimiserView<'_>) -> Option<OptimiserAction> {
        self.sync_with_config(view.design);
        let mut action = None;
        ui::panel_stack(ui, "via_3d:optimiser_scroll", |ui| {
            ui::panel(ui, "What to Tune", |ui| {
                ui.weak(
                    "Fits every selected parameter to the whole TDR curve at once. Each run \
                     is one full 3D FDTD simulation. Your design stays as it is until you \
                     apply a result.",
                );
                ui.add_space(4.0);
                let target = ui.add_enabled_ui(self.is_idle(view), |ui| self.form_ui(ui, view)).inner;
                ui.add_space(6.0);
                action = self.controls_ui(ui, view).or(target.map(OptimiserAction::SetTarget));
            });
            action = self.progress_ui(ui, view).or(action.take());
            if self.points().is_empty() {
                return;
            }
            action = self.summary_ui(ui, view).map(OptimiserAction::Use).or(action.take());
            self.graphs_ui(ui);
        });
        action
    }

    /// Whether a design can be started or used.
    fn is_idle(&self, view: &OptimiserView<'_>) -> bool {
        view.is_idle && !self.is_running()
    }

    /// Returns the target, if it was changed.
    fn form_ui(&mut self, ui: &mut egui::Ui, view: &OptimiserView<'_>) -> Option<f64> {
        let &OptimiserView { design: config, target_ohms: target, unit, .. } = view;
        let mut new_target = target;
        let resolved = self.spec(config, target);
        let state = self;
        // The best values found, for the parameters that were tuned.
        let found: Vec<(ViaSearchParam, f64)> = match &state.engine {
            Some(engine) => (engine.spec().feed.iter().chain(&engine.spec().body))
                .filter_map(|v| Some((v.param, engine.best()?.config.param_value(v.param)?)))
                .collect(),
            None => Vec::new(),
        };
        let best = |param| found.iter().find(|(p, _)| *p == param).map(|(_, value)| *value);

        ui.horizontal(|ui| {
            let titles = ["Parameter", "Draft", "Allowed range", "Mostly affects", "Best found"];
            for (i, title) in titles.into_iter().enumerate() {
                param_cell(ui, i, |ui| {
                    ui.strong(title);
                });
            }
        });
        ui.weak("Traces: corrected on every run, so they need no runs of their own");
        let mut toggled = None;
        for row in &mut state.feed {
            if !is_offered(row.param, config) {
                continue;
            }
            if let Some(on) = param_row_ui(ui, row, config, unit, &resolved, best(row.param)) {
                toggled = Some((row.param, on));
            }
        }
        if let Some((param, on)) = toggled {
            state.enable_feed(param, on);
        }
        if is_offered(ViaSearchParam::TraceGap, config) {
            ui.weak("The gap sets both traces, so it is tuned instead of the widths.");
        }
        ui.add_space(6.0);
        ui.weak("Via body: one run each to measure the effect, then all moved together");
        for row in &mut state.body {
            if let Some(on) = param_row_ui(ui, row, config, unit, &resolved, best(row.param)) {
                row.enabled = on;
            }
        }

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
            let fine = ViaOptimiseSpec::new(ViaSolver::Fdtd3d, config, target, &[], &[]).confirm_resolution_m;
            ui.add_enabled_ui(fine.is_some(), |ui| {
                ui::checkbox(ui, &mut state.confirm, "Finer-mesh check")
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
        ui.weak(if view.is_original_known {
            format!(
                "Simulates {}. Your original design is already simulated and is reused.",
                plan.join(" and ")
            )
        } else {
            plan.insert(0, "your original design".to_owned());
            format!("Simulates {}.", plan.join(", then "))
        });
        (new_target != target).then_some(new_target)
    }

    fn controls_ui(&self, ui: &mut egui::Ui, view: &OptimiserView<'_>) -> Option<OptimiserAction> {
        if self.is_running() {
            let is_cancelled = ui::cancel_button(ui, "Cancel").clicked();
            if self.is_preparing() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak("Working out a first guess with the 2.5D model");
                });
            }
            return is_cancelled.then_some(OptimiserAction::Cancel);
        }
        let valid = view.design.validate();
        let button = egui::Button::new(ui::icon_text(icons::ICON_SEARCH, "Optimise"));
        let is_started = ui.add_enabled(view.is_idle && valid.is_ok(), button).clicked();
        if let Err(err) = &valid {
            ui.colored_label(ui::Tone::Fail.in_ui(ui), err);
        }
        if let Some(err) = &self.start_error {
            ui.colored_label(ui::Tone::Fail.in_ui(ui), err);
        }
        is_started.then_some(OptimiserAction::Start)
    }

    /// Original against best design, with the buttons that put either into the Calculator. Returns the design of the
    /// one clicked.
    fn summary_ui(&self, ui: &mut egui::Ui, view: &OptimiserView<'_>) -> Option<Box<ViaConfig>> {
        let engine = self.engine.as_ref()?;
        let (best_index, original) = (engine.best_index()?, engine.points().first()?);
        let best = &engine.points()[best_index];
        let idle = self.is_idle(view);
        let mut adopt = None;
        let title =
            if engine.is_running() { "Best Design So Far" } else { "Best Design Found" };
        ui::panel(ui, title, |ui| {
            if best_index == 0 {
                ui.label(if engine.is_running() {
                    "No run has beaten your original design yet."
                } else {
                    "No run beat your original design, so there is nothing to apply."
                });
            } else {
                let rows = summary_rows(engine.spec(), original, best, view.unit);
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
                    "Finer-mesh check ({} cells): score {:.2} Ω{s11}.",
                    view.unit.format(check.config.resolution_m),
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
                    let current = design == view.design;
                    let label = if current { done } else { text };
                    if ui
                        .add_enabled(idle && !current, egui::Button::new(label))
                        .clicked()
                    {
                        adopt = Some(Box::new(design.clone()));
                    }
                };
                if best_index != 0 {
                    button(ui, best_index, "Apply Best Design", "Best Design in Use");
                }
                button(ui, 0, "Restore Original", "Original in Use");
            });
        });
        adopt
    }

    /// The run highlighted in the graphs: the inspected one, or else the best so far.
    fn shown_run(&self) -> usize {
        let best = self.engine.as_ref().and_then(|e| e.best_index());
        self.inspected
            .filter(|&i| i < self.points().len())
            .or(best)
            .unwrap_or(0)
    }

    fn graphs_ui(&mut self, ui: &mut egui::Ui) {
        let shown = self.shown_run();
        let Some(engine) = &self.engine else {
            return;
        };
        let title = format!("Graphs: {}", run_name(engine, shown));
        let graph = &mut self.graph;
        let full_band = &mut self.full_band;
        let tdr_view = &mut self.tdr;
        ui::title_bar(ui, &title, |_| ());
        ui::page_tabs(ui, |ui| {
            ui::tab_strip(ui, "via_3d:optimiser_graphs", GRAPHS, graph, true);
        });
        let size = egui::vec2(ui.available_width(), GRAPH_HEIGHT);
        let layout = egui::Layout::top_down(egui::Align::LEFT);
        ui.allocate_ui_with_layout(size, layout, |ui| match *graph {
            0 => tdr_graph_ui(ui, tdr_view, engine, shown),
            1 => ui::padded(ui, |ui| sparam_graph_ui(ui, full_band, engine, shown)),
            _ => ui::padded(ui, |ui| score_graph_ui(ui, engine, shown)),
        });
    }

    /// Every stage of the optimiser: those done with their scores, the one running, and those to
    /// come. Without a run yet, the plan for the ticked parameters.
    fn progress_ui(&mut self, ui: &mut egui::Ui, view: &OptimiserView<'_>) -> Option<OptimiserAction> {
        let mut detailed = self.detailed;
        let (mut inspect, mut apply) = (None, None);
        ui::title_bar(ui, "Progress", |ui| {
            // From the right
            ui.selectable_value(&mut detailed, true, "Detailed")
                .on_hover_text("Adds the dimensions and measurements of each run");
            ui.selectable_value(&mut detailed, false, "Simple");
        });
        ui::panel_body(ui, |ui| {
            egui::ScrollArea::horizontal()
                .id_salt("via_3d:optimiser_table_scroll")
                .show(ui, |ui| inspect = self.table_ui(ui, view, detailed));
            ui.add_space(4.0);
            apply = self.outcome_ui(ui, view);
        });

        self.detailed = detailed;
        if inspect.is_some() {
            self.inspected = inspect;
            return Some(OptimiserAction::Inspect);
        }
        apply.map(OptimiserAction::Use)
    }

    /// The table of stages, with every measurement if `detailed`. Returns the run clicked.
    fn table_ui(&self, ui: &mut egui::Ui, view: &OptimiserView<'_>, detailed: bool) -> Option<usize> {
        let engine = self.engine.as_ref();
        let plan;
        let (spec, phases, config) = match engine {
            Some(engine) => (engine.spec(), engine.phases(), engine.original()),
            None => {
                plan = self.spec(view.design, view.target_ohms);
                (&plan, plan.phases(), view.design)
            }
        };
        let points = self.points();
        let best = engine.and_then(ViaOptimiser::best_index);
        let better_s11 = engine.and_then(ViaOptimiser::better_s11_run);
        let shown = (!points.is_empty()).then(|| self.shown_run());
        let reused = engine.is_none() && view.is_original_known;
        let unit = view.unit;
        let params: Vec<ViaSearchParam> = (spec.feed.iter().chain(&spec.body))
            .map(|v| v.param)
            .collect();
        let running = format!(
            "{}, {}/{} steps",
            if view.is_paused { "Paused" } else { "Running" },
            view.steps.0,
            view.steps.1
        );
        let cell = |ui: &mut egui::Ui, text: Option<String>| {
            match text {
                Some(text) => ui.label(text),
                None => ui.weak("—"),
            };
        };
        let ohms = |v: f64| format!("{v:.2} Ω");
        // In line with the names of the runs, which are buttons.
        let indented = |ui: &mut egui::Ui, add: &mut dyn FnMut(&mut egui::Ui)| {
            ui.horizontal(|ui| {
                ui.add_space(ui.spacing().button_padding.x);
                add(ui);
            });
        };
        let mut clicked = None;

        let grid = egui::Grid::new(("via_3d:optimiser_table", detailed))
            .striped(true)
            .spacing([if detailed { 12.0 } else { 18.0 }, 6.0]);
        grid.show(ui, |ui| {
            ui.strong("Phase");
            ui.strong("What it does");
            ui.strong("Changed").on_hover_text(
                "Compared with the best design before it, which every run steps away from",
            );
            if detailed {
                for param in &params {
                    ui.strong(param.symbol(config))
                        .on_hover_text(param.label(config));
                }
                for title in ["Port 1 Z", "Port 2 Z", "Core Z", "Via peak"] {
                    ui.strong(title);
                }
                for name in sparam_names(config) {
                    ui.strong(format!("{name} ≤ {:.0} GHz", s11_limit_ghz(config)))
                        .on_hover_text("Worst value in this range");
                }
            }
            ui.strong("Result");
            if detailed {
                ui.strong("vs best before")
                    .on_hover_text("Score minus that of the best run before this one");
            }
            let strong = ui.visuals().strong_text_color();
            ui::bold_label(ui, "Score", strong).on_hover_text(
                "Overall error of the TDR curve. The optimiser minimises it: lower is better.",
            );
            ui.end_row();

            for (stage, phase) in phases {
                let current = phase == ViaOptimisePhase::Current;
                let run = match phase {
                    ViaOptimisePhase::Run(i) => Some(i),
                    _ => None,
                };
                let metrics = run.map(|i| &points[i].metrics);
                let outcome = run.and_then(|i| engine?.outcome(i));
                let simulated = if current {
                    engine.and_then(|e| Some(e.next_candidate()?.1))
                } else {
                    run.map(|i| &points[i].config)
                };

                let description = stage_description(stage, spec, config);
                if let Some(i) = run {
                    let mut name = format!("{}. {}", i + 1, stage.label());
                    if best == Some(i) {
                        name.push_str(" (best)");
                    }
                    if ui.selectable_label(shown == Some(i), name).clicked() {
                        clicked = Some(i);
                    }
                    ui.label(description);
                } else if current {
                    let name = format!("{}. {}", points.len() + 1, stage.label());
                    indented(ui, &mut |ui| {
                        ui.strong(&name);
                    });
                    ui.strong(description);
                } else {
                    indented(ui, &mut |ui| {
                        ui.weak(stage.label());
                    });
                    ui.weak(description);
                }
                let origin = engine.and_then(|e| e.origin_of(run.unwrap_or(points.len())));
                let moved = origin
                    .zip(simulated)
                    .map(|(from, to)| changes(spec, &points[from].config, to, unit));
                cell(ui, moved);

                if detailed {
                    for param in &params {
                        let value = simulated.and_then(|c| c.param_value(*param));
                        cell(ui, value.map(|v| unit.format(v)));
                    }
                    for end in FeedEnd::ALL {
                        cell(ui, metrics.map(|m| ohms(m.trace_ohms(end))));
                    }
                    cell(ui, metrics.and_then(|m| m.core_ohms).map(ohms));
                    cell(ui, metrics.map(|m| ohms(m.via_peak_ohms)));
                    let s11 = metrics.and_then(|m| m.worst_s11_db);
                    let s11 = s11.map(|db| format!("{db:.1} dB"));
                    match s11 {
                        Some(text) if run == better_s11 => {
                            ui.colored_label(ui::Tone::Warn.in_ui(ui), text)
                                .on_hover_text("Lower than the best design's");
                        }
                        s11 => cell(ui, s11),
                    }
                    let s21 = metrics.and_then(|m| m.worst_s21_db);
                    cell(ui, s21.map(|db| format!("{db:.2} dB")));
                }

                match phase {
                    ViaOptimisePhase::Run(_) => {
                        let text = outcome.map_or("—", |o| outcome_label(stage, o));
                        if outcome == Some(ViaOptimiseOutcome::NewBest) {
                            ui.colored_label(ui::Tone::Pass.in_ui(ui), text);
                        } else {
                            ui.label(text);
                        }
                    }
                    ViaOptimisePhase::Current => {
                        ui.strong(&running);
                    }
                    ViaOptimisePhase::Waiting(runs) => {
                        ui.weak(match (stage, runs) {
                            (ViaOptimiseStage::Original, _) if reused => {
                                "Already simulated".to_owned()
                            }
                            (ViaOptimiseStage::Refine, 1) => "Waiting, up to 1 run".to_owned(),
                            (ViaOptimiseStage::Refine, _) => format!("Waiting, up to {runs} runs"),
                            _ => "Waiting".to_owned(),
                        });
                    }
                    ViaOptimisePhase::Skipped(reason) => {
                        ui.weak(format!("Skipped: {}", reason.to_lowercase()));
                    }
                }
                if detailed {
                    let competes = outcome != Some(ViaOptimiseOutcome::MeshCheck);
                    let before = run.filter(|_| competes).and_then(|i| engine?.best_before(i));
                    let change = before.zip(metrics).map(|(b, m)| {
                        format!("{:+.2} Ω", m.score_ohms - points[b].metrics.score_ohms)
                    });
                    cell(ui, change);
                }
                let score = metrics.map(|m| ohms(m.score_ohms));
                let strong = ui.visuals().strong_text_color();
                match (score, outcome) {
                    (None, _) => ui.weak("—"),
                    (Some(score), Some(ViaOptimiseOutcome::MeshCheck)) => ui
                        .weak(score)
                        .on_hover_text("On another mesh, so it doesn't compete"),
                    (Some(score), Some(ViaOptimiseOutcome::NewBest)) => {
                        ui::bold_label(ui, score, ui::Tone::Pass.in_ui(ui))
                    }
                    (Some(score), _) => ui::bold_label(ui, score, strong),
                };
                ui.end_row();
            }
        });
        clicked
    }

    /// Why the optimiser ended, what to know about its result, and the button to apply the run
    /// shown. Returns the design to apply.
    fn outcome_ui(&self, ui: &mut egui::Ui, view: &OptimiserView<'_>) -> Option<Box<ViaConfig>> {
        let Some(engine) = &self.engine else {
            ui.weak("This is the plan for the parameters ticked above. It fills in as it runs.");
            return None;
        };
        let ended = match engine.status() {
            ViaOptimiseStatus::Running => None,
            ViaOptimiseStatus::Converged => Some((
                ui::Tone::Pass,
                "Finished: no further step is expected to help.",
            )),
            ViaOptimiseStatus::RunLimit => Some((
                ui::Tone::Warn,
                "Finished: the run limit was reached. More runs may help.",
            )),
            ViaOptimiseStatus::Stopped => Some((ui::Tone::Warn, "Cancelled.")),
            ViaOptimiseStatus::Failed(err) => Some((ui::Tone::Fail, err.as_str())),
        };
        if let Some((tone, why)) = ended {
            let summary = match (engine.best_index(), engine.best(), engine.points().first()) {
                (Some(i), Some(best), Some(first)) => format!(
                    "The best is run {}, with a score of {:.2} Ω (original {:.2} Ω).",
                    i + 1,
                    best.metrics.score_ohms,
                    first.metrics.score_ohms
                ),
                _ => "No run was completed.".to_owned(),
            };
            ui.colored_label(tone.in_ui(ui), format!("{why} {summary}"));
            for caveat in engine.caveats() {
                ui.colored_label(ui::Tone::Warn.in_ui(ui), caveat);
            }
        }

        let shown = self.shown_run();
        let design = engine.design(shown)?;
        let idle = self.is_idle(view);
        ui.horizontal_wrapped(|ui| {
            let button = egui::Button::new(format!("Apply Run {}", shown + 1));
            let clicked = ui
                .add_enabled(idle && design != view.design, button)
                .on_hover_text("Copies this design into the Calculator")
                .clicked();
            ui.weak(
                "Click a run to show it in the graphs and under Measurements. A probe only measures \
                 an effect, so its score may go up.",
            );
            clicked.then(|| Box::new(design.clone()))
        })
        .inner
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;

    /// The stages are listed before anything runs, for the parameters that are ticked.
    #[test]
    fn the_tab_plans_the_ticked_parameters() {
        let config = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[0]);
        let design = config.clone();
        let mut h = Harness::builder()
            .with_size([1280.0, 1000.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                move |ui, panel: &mut OptimiserPanel| {
                    let view = OptimiserView {
                        design: &design,
                        target_ohms: 100.0,
                        unit: LengthUnit::Mm,
                        is_idle: true,
                        is_paused: false,
                        steps: (0, 0),
                        is_original_known: false,
                    };
                    egui::CentralPanel::default().show(ui, |ui| panel.ui(ui, &view));
                },
                OptimiserPanel::default(),
            );
        h.run();
        for label in ["Warm start", "Probe ring", "Probe antipad", "Waiting, up to 6 runs"] {
            assert!(h.query_by_label(label).is_some(), "no {label}");
        }
        assert!(h.query_by_label("Probe pad").is_none());

        // One width is enough. The gap replaces the widths, and a width replaces the gap.
        let [w_in, w_out] = ViaOptimiseSpec::TRACE_WIDTHS;
        let gap = ViaSearchParam::TraceGap;
        let steps = [
            (w_out, vec![w_in]),
            (gap, vec![gap]),
            (w_in, vec![w_in]),
            (w_in, vec![]),
        ];
        for (clicked, tuned) in steps {
            h.get_by_label(&clicked.label(&config)).click();
            h.run();
            let spec = h.state().spec(&config, 100.0);
            let feed: Vec<_> = spec.feed.iter().map(|v| v.param).collect();
            assert_eq!(feed, tuned, "after clicking {clicked:?}");
            assert_eq!(spec.body.len(), 3);
        }
        h.get_by_label("Pad diameter Dp").click();
        h.run();
        for label in ["Probe pad", "Waiting, up to 5 runs"] {
            assert!(h.query_by_label(label).is_some(), "no {label}");
        }
    }
}
