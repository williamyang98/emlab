use egui::{ComboBox, DragValue, Grid, Ui, Vec2};
use pcb_stackup::LengthUnit;
use rf_math::{
    FrequencyEval, Monotonicity, ParamSearch, SearchPoint, SearchSpec, SearchStatus, SpecOf,
};
use visualiser_ui::{
    report::{PlotData, PlotSeries},
    ui::{self, Tone, icons},
};

use crate::SearchPage;

/// Intervals at which the formula's curve is drawn.
const CURVE_INTERVALS: usize = 36;

/// Fixed texts of one design's search tab.
#[derive(Clone, Copy, Debug)]
pub struct SearchLabels {
    /// Prefix that keeps widget ids of different pages apart.
    pub id: &'static str,
    /// Names the solver in the plot's legend and on the form.
    pub solver: &'static str,
    /// Names the formula in the plot's legend.
    pub formula: &'static str,
    /// Where an inspected run can be looked at.
    pub inspect_hint: &'static str,
}

/// How to reduce a curve over frequency to the one number that is searched for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreqChoice {
    pub use_single: bool,
    pub single_ghz: f64,
    pub band_ghz: (f64, f64),
}

impl FreqChoice {
    fn eval(self) -> FrequencyEval {
        if self.use_single {
            FrequencyEval::SingleFrequency {
                freq_ghz: self.single_ghz,
            }
        } else {
            FrequencyEval::BandAverage {
                f_lo_ghz: self.band_ghz.0,
                f_hi_ghz: self.band_ghz.1,
            }
        }
    }
}

/// What the page tells [`SearchPanel::ui`] about itself.
pub struct SearchView<'a> {
    pub unit: LengthUnit,
    /// The config can be run.
    pub can_run: bool,
    /// Something else on the page is using the solver, and the stop button should end it.
    pub is_busy: bool,
    /// Progress of the current run, if it is worth showing.
    pub progress: Option<&'a str>,
}

/// What the user asked for in [`SearchPanel::ui`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchAction {
    /// Start a search.
    Run,
    Stop,
    /// Copy the config of this run into the page.
    Apply(usize),
}

/// The form, the search that is running or ended last, and the run being looked at.
pub struct SearchPanel<D: SearchPage> {
    /// What to search for next. `freq` is filled in when the search starts.
    pub form: SpecOf<D>,
    freq: Option<FreqChoice>,
    search: Option<ParamSearch<D>>,
    /// The formula over the whole range, calculated when the search starts.
    curve: Vec<[f64; 2]>,
    /// Why the last search did not start.
    error: Option<String>,
    inspected: Option<usize>,
}

impl<D: SearchPage> SearchPanel<D> {
    pub fn new(config: &D) -> Self {
        let target = config.targets()[0];
        Self {
            form: SearchSpec::new(
                config,
                config.first_param(),
                target,
                config.default_target(target),
                D::default_tolerance(target),
            ),
            freq: config.freq_choice(),
            search: None,
            curve: Vec::new(),
            error: None,
            inspected: None,
        }
    }

    /// Replaces a target or parameter that `config` no longer has.
    pub fn sync_with_config(&mut self, config: &D) {
        let targets = config.targets();
        if !targets.contains(&self.form.target) {
            self.select_target(targets[0], config);
        }
        let params = config.params();
        if !params.contains(&self.form.param) {
            self.select_param(params[0], config);
        }
    }

    /// Selects a parameter along with its usual range and direction.
    pub fn select_param(&mut self, param: D::Param, config: &D) {
        let (target, value, tolerance) = (
            self.form.target,
            self.form.target_value,
            self.form.tolerance,
        );
        self.form = SearchSpec {
            max_runs: self.form.max_runs,
            ..SearchSpec::new(config, param, target, value, tolerance)
        };
    }

    /// Selects a target along with its usual value, unless both have the same one. The user's own
    /// value is then kept.
    fn select_target(&mut self, target: D::Target, config: &D) {
        let value = config.default_target(target);
        if value != config.default_target(self.form.target) {
            self.form.target_value = value;
        }
        self.form.target = target;
        self.form.tolerance = D::default_tolerance(target);
        self.form.trend = config.param_trend(self.form.param, target);
    }

    /// Short description of what the form asks for.
    pub fn title(&self, config: &D) -> String {
        format!(
            "{} → {}",
            config.param_label(self.form.param),
            config.target_label(self.form.target)
        )
    }

    /// Starts a search around `base` and returns the first config to run.
    pub fn start(&mut self, base: &D) -> Result<D, String> {
        self.inspected = None;
        self.curve.clear();
        self.error = None;
        self.form.freq = self.freq.map(FreqChoice::eval);
        match ParamSearch::new(base, self.form) {
            Ok(search) => {
                self.curve = search.estimate_curve(CURVE_INTERVALS);
                let first = search
                    .next_config()
                    .expect("a new search has a first config");
                self.search = Some(search);
                Ok(first)
            }
            Err(error) => {
                self.search = None;
                self.error = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Takes the results of the last config from [`Self::start`] or this, and returns the next
    /// one. After the last run the best one is inspected.
    pub fn record(&mut self, results: D::Results) -> Result<Option<D>, String> {
        let config = self.search.as_ref().and_then(ParamSearch::next_config);
        self.record_adjusted(config.ok_or("no search is running")?, results)
    }

    /// Like [`Self::record`], for a page that adjusted the config before running it.
    pub fn record_adjusted(&mut self, config: D, results: D::Results) -> Result<Option<D>, String> {
        let search = self.search.as_mut().ok_or("no search is running")?;
        search.record(config, results)?;
        if let Some(best) = search.best_index() {
            self.inspected = Some(best);
        }
        Ok(search.next_config())
    }

    /// Ends the search early and keeps its runs.
    pub fn stop(&mut self) {
        if let Some(search) = &mut self.search {
            search.stop();
        }
    }

    /// Ends the search because a config could not be run.
    pub fn fail(&mut self, message: String) {
        if let Some(search) = &mut self.search {
            search.fail(message);
        }
    }

    pub fn is_running(&self) -> bool {
        self.search.as_ref().is_some_and(ParamSearch::is_running)
    }

    /// The number of the current run, and how many there can be.
    pub fn run_count(&self) -> Option<(usize, usize)> {
        let search = self.search.as_ref().filter(|s| s.is_running())?;
        Some((search.points().len() + 1, search.spec().max_runs))
    }

    /// Parameter of the search that is running or ended last.
    pub fn searched_param(&self) -> Option<D::Param> {
        self.search.as_ref().map(|s| s.spec().param)
    }

    pub fn points(&self) -> &[SearchPoint<D>] {
        self.search.as_ref().map_or(&[], ParamSearch::points)
    }

    /// The run closest to the target, once the search has ended.
    pub fn best(&self) -> Option<&SearchPoint<D>> {
        self.search.as_ref()?.best()
    }

    /// The saved run that the page should show instead of its latest one, and its index.
    pub fn inspected(&self) -> Option<(usize, &SearchPoint<D>)> {
        let index = self.inspected?;
        Some((index, self.points().get(index)?))
    }

    pub fn clear_inspection(&mut self) {
        self.inspected = None;
    }

    /// Title for the tab, with the number of saved runs.
    pub fn tab_title(&self) -> String {
        match self.points().len() {
            0 => "Parameter Search".to_owned(),
            n => format!("Parameter Search ({n})"),
        }
    }

    /// Where the formula reached the target.
    pub fn estimate_text(&self, config: &D, unit: LengthUnit) -> Option<String> {
        let search = self.search.as_ref()?;
        let (estimate, spec) = (search.estimate()?, search.spec());
        Some(format!(
            "Approx. warm-start: {} = {} → {}",
            config.param_label(spec.param),
            param_text::<D>(spec.param, estimate.param_value, unit),
            target_text::<D>(spec.target, estimate.target_value),
        ))
    }

    /// The whole tab.
    pub fn ui(&mut self, ui: &mut Ui, config: &D, view: SearchView<'_>) -> Option<SearchAction> {
        self.sync_with_config(config);
        let mut action = None;
        egui::ScrollArea::vertical()
            .id_salt(id::<D>("search_scroll"))
            .show(ui, |ui| {
                ui::card(ui, Some("Weighted Binary Parametric Search"), |ui| {
                    let is_busy = view.is_busy || self.is_running();
                    ui.add_enabled_ui(!is_busy, |ui| self.form_ui(ui, config, view.unit));
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| action = self.run_ui(ui, &view));
                    if let Some(text) = self.estimate_text(config, view.unit) {
                        ui.weak(text);
                    }
                    self.status_ui(ui, view.unit);
                });
                ui.add_space(6.0);

                if let Some(plot) = self.plot(config, view.unit) {
                    ui::card(ui, Some("Search Results Graph"), |ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), 240.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| ui::cartesian_plot(ui, id::<D>("search_plot"), &plot),
                        );
                    });
                    ui.add_space(6.0);
                }

                if !self.points().is_empty() {
                    ui::card(ui, Some("Evaluated Search Points (Saved Configs)"), |ui| {
                        action = self.points_ui(ui, config, view.unit).or(action);
                    });
                    self.inspected_ui(ui, view.unit);
                }
            });
        action
    }

    fn form_ui(&mut self, ui: &mut Ui, config: &D, unit: LengthUnit) {
        Grid::new(id::<D>("search_form"))
            .num_columns(4)
            .spacing([16.0, 6.0])
            .show(ui, |ui| {
                ui.label("Target metric");
                ComboBox::from_id_salt(id::<D>("search_target"))
                    .selected_text(config.target_label(self.form.target))
                    .show_ui(ui, |ui| {
                        for target in config.targets() {
                            let is_selected = target == self.form.target;
                            let label = config.target_label(target);
                            if ui.selectable_label(is_selected, label).clicked() && !is_selected {
                                self.select_target(target, config);
                            }
                        }
                    });
                ui.label("Target value");
                ui.horizontal(|ui| {
                    let suffix = format!(" {}", D::target_unit(self.form.target));
                    ui.add(
                        DragValue::new(&mut self.form.target_value)
                            .speed(0.5)
                            .suffix(suffix.clone()),
                    );
                    ui.label("±");
                    ui.add(
                        DragValue::new(&mut self.form.tolerance)
                            .speed(0.05)
                            .range(0.001..=50.0)
                            .suffix(suffix),
                    );
                });
                ui.end_row();

                ui.label("Search parameter");
                ComboBox::from_id_salt(id::<D>("search_param"))
                    .selected_text(config.param_label(self.form.param))
                    .show_ui(ui, |ui| {
                        for param in config.params() {
                            let is_selected = param == self.form.param;
                            let label = config.param_label(param);
                            if ui.selectable_label(is_selected, label).clicked() && !is_selected {
                                self.select_param(param, config);
                            }
                        }
                    });
                ui.label("Monotonicity");
                ComboBox::from_id_salt(id::<D>("search_mono"))
                    .selected_text(trend_label(self.form.trend))
                    .show_ui(ui, |ui| {
                        for trend in [
                            Monotonicity::Increasing,
                            Monotonicity::Decreasing,
                            Monotonicity::AutoDetect,
                        ] {
                            ui.selectable_value(&mut self.form.trend, trend, trend_label(trend));
                        }
                    });
                ui.end_row();

                ui.label("Search bounds");
                ui.horizontal(|ui| {
                    let is_length = D::is_length(self.form.param);
                    bound_ui(ui, &mut self.form.bounds.0, is_length, unit);
                    ui.label("to");
                    bound_ui(ui, &mut self.form.bounds.1, is_length, unit);
                });
                ui.label(format!("Max {} runs", D::LABELS.solver));
                ui.add(DragValue::new(&mut self.form.max_runs).range(2..=24));
                ui.end_row();

                if let Some(freq) = &mut self.freq {
                    freq_ui(ui, freq);
                }
            });
    }

    fn run_ui(&self, ui: &mut Ui, view: &SearchView<'_>) -> Option<SearchAction> {
        if !self.is_running() && !view.is_busy {
            let button = egui::Button::new(ui::icon_text(icons::ICON_SEARCH, "Run Search"));
            let clicked = ui.add_enabled(view.can_run, button).clicked();
            return clicked.then_some(SearchAction::Run);
        }
        let clicked = ui
            .button(ui::icon_text(icons::ICON_STOP, "Stop Search"))
            .clicked();
        if let Some(search) = &self.search
            && let (Some((run, max_runs)), Some(x)) = (self.run_count(), search.next_param())
        {
            let value = param_text::<D>(search.spec().param, x, view.unit);
            let progress = view.progress.map(|p| format!(" — {p}")).unwrap_or_default();
            ui.weak(format!("Running #{run}/{max_runs} ({value}){progress}..."));
        }
        clicked.then_some(SearchAction::Stop)
    }

    fn status_ui(&self, ui: &mut Ui, unit: LengthUnit) {
        if let Some(error) = &self.error {
            ui.colored_label(Tone::Fail.in_ui(ui), error);
        }
        let Some(search) = &self.search else { return };
        let best = |ui: &mut Ui, tone: Tone, outcome: &str| {
            let (Some(i), Some(point)) = (search.best_index(), search.best()) else {
                return;
            };
            let spec = search.spec();
            let text = format!(
                "{outcome} #{}: {} = {} → {} (Δ {:+.2})",
                i + 1,
                point.config.param_label(spec.param),
                param_text::<D>(spec.param, point.param_value, unit),
                target_text::<D>(spec.target, point.measured_value),
                point.target_error,
            );
            ui.colored_label(tone.in_ui(ui), text);
        };
        match search.status() {
            SearchStatus::Running => {}
            SearchStatus::Converged { .. } => best(ui, Tone::Pass, "Converged at"),
            SearchStatus::MaxIterationsReached { .. } => {
                best(ui, Tone::Warn, "Used every run — best");
            }
            SearchStatus::Stopped { .. } => best(ui, Tone::Warn, "Stopped — best"),
            SearchStatus::OutOfBounds { message, .. } => {
                ui.colored_label(Tone::Warn.in_ui(ui), message);
            }
            SearchStatus::Failed(error) => {
                ui.colored_label(Tone::Fail.in_ui(ui), error);
            }
        }
    }

    fn points_ui(&mut self, ui: &mut Ui, config: &D, unit: LengthUnit) -> Option<SearchAction> {
        let search = self.search.as_ref()?;
        let spec = search.spec();
        let mut action = None;
        Grid::new(id::<D>("search_points"))
            .striped(true)
            .num_columns(6)
            .spacing([10.0, 4.0])
            .show(ui, |ui| {
                ui.strong("#");
                ui.strong(config.param_label(spec.param));
                ui.strong(config.target_label(spec.target));
                ui.strong("Δ Target");
                ui.strong("Bracket");
                ui.strong("Actions");
                ui.end_row();

                let value = |x| param_text::<D>(spec.param, x, unit);
                for (i, point) in search.points().iter().enumerate() {
                    let is_inspected = self.inspected == Some(i);
                    let mut inspect = ui
                        .selectable_label(is_inspected, format!("#{}", i + 1))
                        .clicked();
                    ui.label(value(point.param_value));
                    ui.label(target_text::<D>(spec.target, point.measured_value));
                    ui.label(format!("{:+.2}", point.target_error));
                    ui.weak(format!(
                        "[{} .. {}]",
                        value(point.bracket.0),
                        value(point.bracket.1)
                    ));
                    ui.horizontal(|ui| {
                        inspect |= ui.small_button("Inspect").clicked();
                        if ui.small_button("Apply").clicked() {
                            action = Some(SearchAction::Apply(i));
                        }
                    });
                    ui.end_row();
                    if inspect {
                        self.inspected = Some(i);
                    }
                }
            });
        action
    }

    fn inspected_ui(&mut self, ui: &mut Ui, unit: LengthUnit) {
        let (Some(search), Some((i, point))) = (&self.search, self.inspected()) else {
            return;
        };
        let spec = search.spec();
        let summary = format!(
            "{} = {}  |  {} = {}  |  Grid: {}",
            point.config.param_label(spec.param),
            param_text::<D>(spec.param, point.param_value, unit),
            point.config.target_label(spec.target),
            target_text::<D>(spec.target, point.measured_value),
            D::grid_label(&point.results),
        );
        let mut clear = false;
        ui.add_space(6.0);
        ui::card(
            ui,
            Some(&format!("Saved Config — Search Point #{}", i + 1)),
            |ui| {
                ui.horizontal(|ui| {
                    ui.weak(summary);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        clear = ui.small_button("Clear Inspection").clicked();
                    });
                });
                ui.weak(D::LABELS.inspect_hint);
            },
        );
        if clear {
            self.clear_inspection();
        }
    }

    fn plot(&self, config: &D, unit: LengthUnit) -> Option<PlotData> {
        let search = self.search.as_ref()?;
        let spec = search.spec();
        let is_length = D::is_length(spec.param);
        let shown = |x: f64| if is_length { unit.from_m(x) } else { x };

        let mut series = Vec::new();
        let mut runs: Vec<[f64; 2]> = search
            .points()
            .iter()
            .map(|p| [shown(p.param_value), p.measured_value])
            .collect();
        runs.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if !runs.is_empty() {
            series.push(PlotSeries::solid(
                format!("{} Search", D::LABELS.solver),
                runs,
            ));
        }
        if self.curve.len() >= 2 {
            let curve = self.curve.iter().map(|&[x, y]| [shown(x), y]).collect();
            series.push(PlotSeries::dashed(D::LABELS.formula, curve));
        }
        series.push(PlotSeries::dashed(
            format!(
                "Target ({})",
                target_text::<D>(spec.target, spec.target_value)
            ),
            vec![
                [shown(spec.bounds.0), spec.target_value],
                [shown(spec.bounds.1), spec.target_value],
            ],
        ));

        let target_label = config.target_label(spec.target);
        Some(PlotData {
            title: format!("Parametric Search: {target_label}"),
            x_label: with_unit(
                &config.param_label(spec.param),
                if is_length { unit.label() } else { "" },
            ),
            y_label: with_unit(target_label, D::target_unit(spec.target)),
            series,
        })
    }
}

fn freq_ui(ui: &mut Ui, freq: &mut FreqChoice) {
    let ghz = |value| DragValue::new(value).speed(0.1).range(0.1..=200.0);
    ui.label("Frequency eval");
    ui.horizontal(|ui| {
        ui.selectable_value(&mut freq.use_single, false, "Band Average");
        ui.selectable_value(&mut freq.use_single, true, "Single Freq");
    });
    if freq.use_single {
        ui.label("Frequency (GHz)");
        ui.add(ghz(&mut freq.single_ghz).suffix(" GHz"));
    } else {
        ui.label("Band (GHz)");
        ui.horizontal(|ui| {
            ui.add(ghz(&mut freq.band_ghz.0));
            ui.label("–");
            ui.add(ghz(&mut freq.band_ghz.1).suffix(" GHz"));
        });
    }
    ui.end_row();
}

fn bound_ui(ui: &mut Ui, bound: &mut f64, is_length: bool, unit: LengthUnit) {
    if !is_length {
        ui.add(DragValue::new(bound).speed(0.05).range(1.0..=20.0));
        return;
    }
    let mut shown = unit.from_m(*bound);
    let drag = DragValue::new(&mut shown)
        .speed(unit.drag_speed_in_unit())
        .range(0.001..=1000.0)
        .suffix(format!(" {}", unit.label()));
    if ui.add(drag).changed() {
        *bound = unit.to_m(shown);
    }
}

fn trend_label(trend: Monotonicity) -> &'static str {
    match trend {
        Monotonicity::Increasing => "↑ Increasing",
        Monotonicity::Decreasing => "↓ Decreasing",
        Monotonicity::AutoDetect => "↔ Auto",
    }
}

fn id<D: SearchPage>(name: &str) -> String {
    format!("{}:{name}", D::LABELS.id)
}

fn param_text<D: SearchPage>(param: D::Param, value: f64, unit: LengthUnit) -> String {
    if D::is_length(param) {
        unit.format(value)
    } else {
        format!("{value:.3}")
    }
}

fn target_text<D: SearchPage>(target: D::Target, value: f64) -> String {
    format!("{value:.2} {}", D::target_unit(target))
        .trim_end()
        .to_owned()
}

fn with_unit(label: &str, unit: &str) -> String {
    if unit.is_empty() {
        label.to_owned()
    } else {
        format!("{label} ({unit})")
    }
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};
    use rf_math::SearchDesign;
    use visualiser_ui::ui::theme;

    use super::*;

    /// A wire in a tube, whose impedance rises with the size of the tube.
    #[derive(Clone, Debug, PartialEq)]
    struct Coax {
        tube_m: f64,
        epsilon_r: f64,
        is_pair: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Param {
        Tube,
        EpsilonR,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Target {
        Z0,
        ZMin,
        ZDiff,
    }

    impl SearchDesign for Coax {
        type Param = Param;
        type Target = Target;
        type Results = f64;
        const MIN_LENGTH_STEP_M: f64 = 1e-6;
        const MAX_RUNS: usize = 10;

        fn param_value(&self, param: Param) -> Option<f64> {
            Some(match param {
                Param::Tube => self.tube_m,
                Param::EpsilonR => self.epsilon_r,
            })
        }
        fn set_param(&mut self, param: Param, value: f64) {
            match param {
                Param::Tube => self.tube_m = value,
                Param::EpsilonR => self.epsilon_r = value,
            }
        }
        fn is_length(param: Param) -> bool {
            param == Param::Tube
        }
        fn param_bounds(&self, param: Param) -> (f64, f64) {
            if param == Param::Tube {
                (1e-3, 20e-3)
            } else {
                (1.0, 10.0)
            }
        }
        fn param_trend(&self, param: Param, _: Target) -> Monotonicity {
            if param == Param::Tube {
                Monotonicity::Increasing
            } else {
                Monotonicity::Decreasing
            }
        }
        fn measure(_: Target, z0: &f64, _: Option<FrequencyEval>) -> Option<f64> {
            Some(*z0)
        }
    }

    impl SearchPage for Coax {
        const LABELS: SearchLabels = SearchLabels {
            id: "coax",
            solver: "Test",
            formula: "Formula",
            inspect_hint: "",
        };

        fn params(&self) -> Vec<Param> {
            vec![Param::Tube, Param::EpsilonR]
        }
        fn targets(&self) -> Vec<Target> {
            if self.is_pair {
                vec![Target::ZDiff]
            } else {
                vec![Target::Z0, Target::ZMin]
            }
        }
        fn first_param(&self) -> Param {
            Param::Tube
        }
        fn param_label(&self, param: Param) -> String {
            format!("{param:?}")
        }
        fn target_label(&self, _: Target) -> &'static str {
            "Impedance"
        }
        fn default_target(&self, target: Target) -> f64 {
            if target == Target::ZDiff { 100.0 } else { 50.0 }
        }
        fn default_tolerance(_: Target) -> f64 {
            0.5
        }
        fn grid_label(_: &f64) -> String {
            "1×1".to_owned()
        }
    }

    fn coax() -> Coax {
        Coax {
            tube_m: 2e-3,
            epsilon_r: 1.0,
            is_pair: false,
        }
    }

    fn run(config: &Coax) -> f64 {
        60.0 / config.epsilon_r.sqrt() * (config.tube_m / 1e-3).ln()
    }

    #[test]
    fn the_form_follows_the_config_and_keeps_what_still_applies() {
        let mut config = coax();
        let mut panel = SearchPanel::new(&config);
        panel.form.target_value = 47.0;
        panel.select_target(Target::ZMin, &config);
        assert_eq!(panel.form.target_value, 47.0, "both targets start at 50 Ω");

        panel.select_param(Param::EpsilonR, &config);
        assert_eq!(panel.form.bounds, (1.0, 10.0));
        assert_eq!(panel.form.trend, Monotonicity::Decreasing);
        assert_eq!(panel.form.target, Target::ZMin);

        config.is_pair = true;
        panel.sync_with_config(&config);
        assert_eq!(
            (panel.form.target, panel.form.target_value),
            (Target::ZDiff, 100.0)
        );
        assert_eq!(panel.form.param, Param::EpsilonR);
    }

    #[test]
    fn a_failed_start_is_shown_and_runs_nothing() {
        let mut panel = SearchPanel::new(&coax());
        panel.form.bounds = (3e-3, 1e-3);
        assert!(panel.start(&coax()).is_err());
        assert!(panel.error.is_some() && !panel.is_running() && panel.points().is_empty());
        assert!(panel.record(50.0).is_err());
    }

    #[test]
    fn the_tab_drives_a_search_and_hands_back_its_runs() {
        struct Page {
            panel: SearchPanel<Coax>,
            draft: Coax,
            pending: Option<Coax>,
        }
        let mut h = Harness::builder()
            .with_size([1000.0, 900.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, page: &mut Page| {
                    let view = SearchView {
                        unit: LengthUnit::Mm,
                        can_run: true,
                        is_busy: false,
                        progress: None,
                    };
                    match page.panel.ui(ui, &page.draft, view) {
                        Some(SearchAction::Run) => {
                            page.pending = page.panel.start(&page.draft).ok()
                        }
                        Some(SearchAction::Stop) => page.panel.stop(),
                        Some(SearchAction::Apply(i)) => {
                            page.draft = page.panel.points()[i].config.clone();
                        }
                        None => {}
                    }
                },
                Page {
                    panel: SearchPanel::new(&coax()),
                    draft: coax(),
                    pending: None,
                },
            );
        h.run();
        h.get_by_label_contains("Run Search").click();
        h.run();
        assert!(h.state().panel.is_running());
        h.get_by_label_contains("Running #1/10");
        while let Some(config) = h.state_mut().pending.take() {
            let z0 = run(&config);
            h.state_mut().pending = h.state_mut().panel.record(z0).unwrap();
        }
        h.run();
        h.get_by_label_contains("Converged at");

        let best = h.state().panel.best().unwrap().config.clone();
        assert!((run(&best) - 50.0).abs() <= 0.5);
        let (inspected, _) = h.state().panel.inspected().unwrap();
        assert_eq!(
            inspected + 1,
            h.state().panel.points().len(),
            "the best run is shown"
        );
        h.get_all_by_label("Apply").last().unwrap().click();
        h.run();
        assert_eq!(h.state().draft, best);

        h.get_by_label_contains("Run Search").click();
        h.run();
        h.get_by_label_contains("Stop Search").click();
        h.run();
        assert!(!h.state().panel.is_running());
        h.get_by_label_contains("Run Search");
    }
}
