//! `Optimiser` tab of 2.5D: the parameters to tune, the runs with their scores, and the TDR of the original against the
//! best for a [`ViaOptimiser`]. The page solves each [`OptimiserPanel::next_config`] and hands back its results. The
//! design only changes when a result is applied.

use via_design::ui::tdr_view::{TdrCompare, TdrLine, TdrView, TdrViewState, tdr_view_ui};
use visualiser_ui::ui::{self, Tone, icon_text, icons, theme};

use via_25d::{Via25dConfig, Via25dResults};
use via_design::{ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStatus, ViaOptimiser, ViaSearchParam, ViaSolver};

/// What the user asked for in [`OptimiserPanel::ui`].
#[derive(Clone, Debug, PartialEq)]
pub enum OptimiserAction {
    Start,
    /// End it for good, keeping its finished runs.
    Cancel,
    /// Make this the design.
    Use(Box<Via25dConfig>),
    /// A run was picked: [`OptimiserPanel::inspected`].
    Inspect,
}

/// The form, the optimiser that is running or ended last, and the run being looked at.
pub struct OptimiserPanel {
    params: Vec<(ViaSearchParam, bool)>,
    pub max_runs: usize,
    /// Its settings of 2.5D are those of every run.
    cells: Via25dConfig,
    engine: Option<ViaOptimiser<Via25dResults>>,
    start_error: Option<String>,
    /// The saved run that the page should show instead of its latest one.
    pub inspected: Option<usize>,
    tdr: TdrViewState,
}

impl Default for OptimiserPanel {
    fn default() -> Self {
        Self {
            params: Vec::new(),
            max_runs: 10,
            cells: Via25dConfig::default(),
            engine: None,
            start_error: None,
            inspected: None,
            tdr: TdrViewState::default(),
        }
    }
}

impl OptimiserPanel {
    fn sync_with_config(&mut self, design: &Via25dConfig) {
        let wanted = ViaOptimiseSpec::body_params(&design.via);
        if !wanted.iter().map(|(p, _)| p).eq(self.params.iter().map(|(p, _)| p)) {
            self.params = wanted;
        }
    }

    /// Starts to optimise `design`. Solve [`Self::next_config`] next.
    pub fn start(&mut self, design: &Via25dConfig) {
        self.sync_with_config(design);
        let body: Vec<_> = self.params.iter().filter_map(|&(param, on)| on.then_some(param)).collect();
        let (solver, feed) = (ViaSolver::Cuts25d, ViaOptimiseSpec::TRACE_WIDTHS);
        let spec = ViaOptimiseSpec {
            max_runs: self.max_runs,
            ..ViaOptimiseSpec::new(solver, &design.via, design.via.port_ohms, &feed, &body)
        };
        self.cells = design.clone();
        match via_25d::start_optimiser(&design.via, spec) {
            Ok(engine) => (self.engine, self.start_error, self.inspected) = (Some(engine), None, None),
            Err(err) => self.start_error = Some(err),
        }
    }

    /// The config to solve next, while it is running.
    pub fn next_config(&self) -> Option<Via25dConfig> {
        let (_, via) = self.engine.as_ref()?.next_candidate()?;
        Some(Via25dConfig { via: via.clone(), ..self.cells.clone() })
    }

    /// Takes the results of [`Self::next_config`]. After the last run the best one is inspected.
    pub fn record(&mut self, results: Via25dResults) {
        let Some(engine) = self.engine.as_mut().filter(|e| e.is_running()) else {
            return;
        };
        engine.record(results);
        if !engine.is_running() && !matches!(engine.status(), ViaOptimiseStatus::Failed(_)) {
            self.inspected = engine.best_index();
        }
    }

    pub fn is_running(&self) -> bool {
        self.engine.as_ref().is_some_and(ViaOptimiser::is_running)
    }

    /// Ends it early and keeps its runs.
    pub fn stop(&mut self) {
        if let Some(engine) = &mut self.engine {
            engine.stop();
        }
    }

    /// Ends it because a config could not be solved.
    pub fn fail(&mut self, message: &str) {
        if let Some(engine) = self.engine.as_mut().filter(|e| e.is_running()) {
            engine.fail(message.to_owned());
        }
    }

    pub fn points(&self) -> &[ViaOptimisePoint<Via25dResults>] {
        self.engine.as_ref().map_or(&[], ViaOptimiser::points)
    }

    pub fn best(&self) -> Option<&ViaOptimisePoint<Via25dResults>> {
        self.engine.as_ref()?.best()
    }

    pub fn inspected_point(&self) -> Option<&ViaOptimisePoint<Via25dResults>> {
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
        self.is_running().then(|| format!("Run {} of up to {}", self.points().len() + 1, self.max_runs))
    }

    /// The whole tab. `is_idle` is whether nothing else runs in 2.5D.
    pub fn ui(&mut self, ui: &mut egui::Ui, design: &Via25dConfig, is_idle: bool) -> Option<OptimiserAction> {
        self.sync_with_config(design);
        let mut action = None;
        ui::Split::left("via_25d:optimiser").min_size(260.0).leave(600.0).show(ui, |ui| {
            ui::panel_stack(ui, "via_25d:optimiser_scroll", |ui| {
                ui::panel(ui, "What to Tune", |ui| action = self.form_ui(ui, design, is_idle));
                action = self.runs_ui(ui).or(action.take());
            });
        });
        ui::main_area(ui, |ui| self.graph_ui(ui));
        action
    }

    fn form_ui(&mut self, ui: &mut egui::Ui, design: &Via25dConfig, is_idle: bool) -> Option<OptimiserAction> {
        let is_running = self.is_running();
        ui.add_enabled_ui(is_idle && !is_running, |ui| {
            for (param, on) in &mut self.params {
                ui::checkbox(ui, on, param.label(&design.via));
            }
            ui.add_space(6.0);
            ui::setting_row(ui, "Max runs", "Maximum 2.5D evaluations", |ui| {
                ui.add(egui::DragValue::new(&mut self.max_runs).range(2..=30))
            });
        });
        ui.add_space(8.0);
        if is_running {
            return ui::cancel_button(ui, "Cancel").clicked().then_some(OptimiserAction::Cancel);
        }
        let valid = design.validate();
        let mut action = None;
        ui.horizontal_wrapped(|ui| {
            let button = egui::Button::new(icon_text(icons::ICON_SEARCH, "Optimise"));
            if ui.add_enabled(is_idle && valid.is_ok(), button).clicked() {
                action = Some(OptimiserAction::Start);
            }
            for (point, text) in [(self.best(), "Apply Best"), (self.points().first(), "Restore Original")] {
                let Some(config) = point.map(|p| &p.results.config) else { continue };
                if ui.add_enabled(is_idle && config != design, egui::Button::new(text)).clicked() {
                    action = Some(OptimiserAction::Use(Box::new(config.clone())));
                }
            }
        });
        for why in [valid.as_ref().err(), self.start_error.as_ref()].into_iter().flatten() {
            ui.colored_label(Tone::Fail.in_ui(ui), why);
        }
        action
    }

    fn runs_ui(&mut self, ui: &mut egui::Ui) -> Option<OptimiserAction> {
        let engine = self.engine.as_ref()?;
        let (tone, status) = match engine.status() {
            ViaOptimiseStatus::Running => (Tone::Active, "Running"),
            ViaOptimiseStatus::Converged => (Tone::Pass, "Converged"),
            ViaOptimiseStatus::RunLimit => (Tone::Warn, "Run limit reached"),
            ViaOptimiseStatus::Stopped => (Tone::Warn, "Cancelled"),
            ViaOptimiseStatus::Failed(_) => (Tone::Fail, "Failed"),
        };
        ui::title_bar(ui, "Runs", |ui| ui::tone_chip(ui, tone, status));
        let shown = self.shown_run();
        let mut picked = None;
        ui::panel_body(ui, |ui| {
            if let ViaOptimiseStatus::Failed(why) = engine.status() {
                ui.colored_label(Tone::Fail.in_ui(ui), why);
            }
            for (i, point) in engine.points().iter().enumerate() {
                let s11 = point.metrics.worst_s11_db.map_or_else(|| "—".to_owned(), |db| format!("{db:.1} dB"));
                let best = if engine.best_index() == Some(i) { " (best)" } else { "" };
                let score = point.metrics.score_ohms;
                let text = format!("{}. {}{best}: RMS {score:.2} Ω, S11 {s11}", i + 1, point.stage.label());
                if ui.selectable_label(i == shown, text).clicked() {
                    picked = Some(i);
                }
            }
            ui.weak("Click a run to show it in the graph and under Measurements.");
        });
        picked?;
        self.inspected = picked;
        Some(OptimiserAction::Inspect)
    }

    /// The run in the graph: the inspected one, or else the best so far.
    fn shown_run(&self) -> usize {
        let best = self.engine.as_ref().and_then(ViaOptimiser::best_index);
        self.inspected.filter(|&i| i < self.points().len()).or(best).unwrap_or(0)
    }

    fn graph_ui(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let shown = self.shown_run();
        let view = self.engine.as_ref().and_then(|engine| {
            let (first, point) = (engine.points().first()?, engine.points().get(shown)?);
            let name = if engine.best_index() == Some(shown) { "Best".to_owned() } else { format!("Run {}", shown + 1) };
            let mut lines = vec![TdrLine {
                name: "Original".to_owned(),
                tdr: &first.results.tdr,
                color: theme::series(0, dark),
                width: 1.5,
            }];
            if shown != 0 {
                lines.push(TdrLine {
                    name: name.clone(),
                    tdr: &point.results.tdr,
                    color: theme::series(1, dark),
                    width: 2.2,
                });
            }
            Some(TdrView {
                id: "via_25d:opt_tdr",
                lines,
                shaded: &point.results.tdr,
                compare: (shown != 0).then(|| TdrCompare {
                    reference_name: "Original".to_owned(),
                    reference: &first.results.tdr,
                    shaded_name: name,
                    is_progress: true,
                }),
                target_ohms: Some(engine.spec().target_ohms),
            })
        });
        tdr_view_ui(ui, &mut self.tdr, view);
    }
}
