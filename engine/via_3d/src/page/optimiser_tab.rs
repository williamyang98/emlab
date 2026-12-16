//! `Optimiser` tab: parameter ranges, run control, the before/after TDR overlay, and the table of
//! saved runs for a [`ViaOptimiser`] driven by the page's live simulation.

use pcb_stackup::LengthUnit;
use visualiser_ui::{
    report::{PlotData, PlotSeries},
    ui::{self, icons},
};

use super::Via3dDriver;
use crate::{
    ViaConfig, ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStage, ViaOptimiseStatus,
    ViaOptimiser, ViaSearchParam, s11_limit_ghz,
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
    feed: Option<ViaSearchParam>,
    feed_bounds: Option<(f64, f64)>,
    body: Vec<ParamRow>,
    pub(super) max_runs: usize,
    /// Re-run the best design on a finer mesh at the end.
    pub(super) confirm: bool,
    engine: Option<ViaOptimiser>,
    start_error: Option<String>,
    /// Saved run shown in the Measurements tab instead of the live one.
    pub(super) inspected: Option<usize>,
}

impl Default for OptimiserState {
    fn default() -> Self {
        Self {
            rows_for: None,
            feed: Some(ViaSearchParam::TraceWidth),
            feed_bounds: None,
            body: Vec::new(),
            max_runs: 10,
            confirm: true,
            engine: None,
            start_error: None,
            inspected: None,
        }
    }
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
        let key = (config.is_differential(), config.stitching.is_some());
        if self.rows_for == Some(key) {
            return;
        }
        self.rows_for = Some(key);
        self.feed = Some(ViaSearchParam::TraceWidth);
        self.feed_bounds = None;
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
        let mut spec = ViaOptimiseSpec::new(config, target_ohms, self.feed, &body);
        if let (Some(feed), Some(bounds)) = (&mut spec.feed, self.feed_bounds) {
            feed.bounds = bounds;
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

impl Via3dDriver {
    /// Starts optimising the draft configuration on the live simulation.
    pub(super) fn start_optimiser(&mut self) {
        self.optimiser.sync_with_config(&self.draft_config);
        self.clear_inspection();
        let spec = self
            .optimiser
            .spec(&self.draft_config, self.search_form.target_value);
        match ViaOptimiser::new(&self.draft_config, spec) {
            Ok(engine) => {
                self.optimiser.start_error = None;
                self.optimiser.engine = Some(engine);
                self.run_optimiser_candidate();
            }
            Err(err) => self.optimiser.start_error = Some(err),
        }
    }

    /// Records the completed run and launches the next one, or adopts the best design.
    pub(super) fn advance_optimiser(&mut self) {
        let Some(engine) = &mut self.optimiser.engine else {
            return;
        };
        engine.record(self.cached_results.clone());
        if engine.is_running() {
            self.run_optimiser_candidate();
            return;
        }
        self.is_running = false;
        if !matches!(engine.status(), ViaOptimiseStatus::Failed(_))
            && let Some(best) = engine.best()
        {
            self.draft_config = best.config.clone();
            self.search_form.target_value = engine.spec().target_ohms;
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
        if let Some(err) = self.last_error.clone() {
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
                         is one full 3D FDTD simulation.",
                    );
                    ui.add_space(4.0);
                    let idle = !self.is_searching() && !self.is_running;
                    ui.add_enabled_ui(idle, |ui| self.optimiser_form_ui(ui));
                    ui.add_space(6.0);
                    self.optimiser_controls_ui(ui);
                });
                if self.optimiser.points().is_empty() {
                    return;
                }
                ui.add_space(6.0);
                if let Some(plot) = self.build_optimiser_plot() {
                    ui::card(ui, Some("TDR Before and After"), |ui| {
                        ui.allocate_ui_with_layout(
                            egui::Vec2::new(ui.available_width(), 260.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| ui::cartesian_plot(ui, "via_3d_optimiser_plot", &plot),
                        );
                    });
                    ui.add_space(6.0);
                }
                self.optimiser_table_ui(ui);
            });
    }

    fn optimiser_form_ui(&mut self, ui: &mut egui::Ui) {
        let config = &self.draft_config;
        let unit = self.unit;
        let target = self.search_form.target_value;
        let mut new_target = target;
        let resolved = self.optimiser.spec(config, target);
        let current = |param: ViaSearchParam| {
            param
                .get(config)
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

                let feed_label = |feed: Option<ViaSearchParam>| {
                    feed.map_or_else(|| "Keep traces as drawn".to_owned(), |p| p.label(config))
                };
                egui::ComboBox::from_id_salt("via_3d:optimiser_feed")
                    .selected_text(feed_label(state.feed))
                    .show_ui(ui, |ui| {
                        let choices = ViaOptimiseSpec::feed_params(config);
                        for feed in choices.into_iter().map(Some).chain([None]) {
                            if ui
                                .selectable_value(&mut state.feed, feed, feed_label(feed))
                                .changed()
                            {
                                state.feed_bounds = None;
                            }
                        }
                    });
                match &resolved.feed {
                    Some(feed) => {
                        ui.label(current(feed.param));
                        let mut bounds = feed.bounds;
                        if bounds_ui(ui, unit, &mut bounds) {
                            state.feed_bounds = Some(bounds);
                        }
                    }
                    None => {
                        ui.weak("—");
                        ui.weak("fixed");
                    }
                }
                ui.end_row();

                for row in &mut state.body {
                    ui.checkbox(&mut row.enabled, row.param.label(config));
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
            ui.label("Max FDTD runs");
            ui.add(egui::DragValue::new(&mut state.max_runs).range(2..=30));
            ui.add_space(12.0);
            let fine = ViaOptimiseSpec::new(config, target, None, &[]).confirm_resolution_m;
            ui.add_enabled_ui(fine.is_some(), |ui| {
                ui.checkbox(&mut state.confirm, "Confirm on a finer mesh")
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
        if new_target != target {
            self.set_target_ohms(new_target);
        }
    }

    fn optimiser_controls_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(run) = self.optimiser.progress_label() {
            let cur = self.runner.sim().current_step();
            let tot = self.runner.total_steps().max(1);
            ui.horizontal(|ui| {
                if ui
                    .button(ui::icon_text(icons::ICON_STOP, "Stop"))
                    .clicked()
                {
                    self.stop_fdtd_search();
                }
                ui.add(
                    egui::ProgressBar::new((cur as f32 / tot as f32).clamp(0.0, 1.0))
                        .text(format!("{run} — {cur}/{tot} steps")),
                );
            });
            return;
        }
        let valid = self.draft_config.validate();
        let idle = !self.is_searching() && !self.is_running;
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
                "best is run {}, error {:.2} Ω (warm start {:.2} Ω)",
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

    /// TDR of the warm start, the best design and the inspected run against the target.
    fn build_optimiser_plot(&self) -> Option<PlotData> {
        let engine = self.optimiser.engine.as_ref()?;
        let points = engine.points();
        let curve = |i: usize| points.get(i)?.results.tdr.as_ref().map(|t| &t.by_time_ps);
        let mut series = vec![PlotSeries::solid("Warm start", curve(0)?.clone())];
        let best = engine.best_index().filter(|&i| i > 0);
        if let Some((i, trace)) = best.and_then(|i| Some((i, curve(i)?))) {
            series.push(PlotSeries::solid(
                format!("Best (run {})", i + 1),
                trace.clone(),
            ));
        }
        if let Some((i, trace)) = self
            .optimiser
            .inspected
            .filter(|&i| i > 0 && Some(i) != best)
            .and_then(|i| Some((i, curve(i)?)))
        {
            series.push(PlotSeries::solid(format!("Run {}", i + 1), trace.clone()));
        }
        let (first, last) = (curve(0)?.first()?[0], curve(0)?.last()?[0]);
        let target = engine.spec().target_ohms;
        series.push(PlotSeries::dashed(
            format!("Target ({target:.1} Ω)"),
            vec![[first, target], [last, target]],
        ));
        Some(PlotData {
            title: "Optimiser TDR".to_owned(),
            x_label: "Round-trip time (ps)".to_owned(),
            y_label: "Z (Ω)".to_owned(),
            series,
        })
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
        let s11_title = engine.points().first().map_or_else(String::new, |p| {
            format!("S11 < {:.0} GHz", s11_limit_ghz(&p.config))
        });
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
                            for p in &params {
                                ui.strong(p.label(&self.draft_config));
                            }
                            for title in ["Trace Z", "Core Z", "Via RMS error", "Via peak error"] {
                                ui.strong(title);
                            }
                            ui.strong(&s11_title);
                            ui.strong("Actions");
                            ui.end_row();

                            for (i, point) in engine.points().iter().enumerate() {
                                let m = &point.metrics;
                                let mut name = format!("{}. {}", i + 1, point.stage.label());
                                if best == Some(i) {
                                    name.push_str(" (best)");
                                }
                                let selected = self.optimiser.inspected == Some(i);
                                if ui.selectable_label(selected, name).clicked() {
                                    inspect = Some(i);
                                }
                                for p in &params {
                                    ui.label(
                                        p.get(&point.config)
                                            .map_or_else(|| "—".to_owned(), |v| unit.format(v)),
                                    );
                                }
                                ui.label(format!("{:.2} Ω", m.microstrip_ohms));
                                ui.label(
                                    m.core_ohms
                                        .map_or_else(|| "—".to_owned(), |z| format!("{z:.2} Ω")),
                                );
                                ui.label(format!("{:.2} Ω", m.via_rms_ohms));
                                ui.label(format!("{:.2} Ω", m.via_peak_ohms));
                                ui.label(
                                    m.worst_s11_db
                                        .map_or_else(|| "—".to_owned(), |s| format!("{s:.1} dB")),
                                );
                                ui.horizontal(|ui| {
                                    if ui.small_button("Inspect").clicked() {
                                        inspect = Some(i);
                                    }
                                    if ui
                                        .small_button("Apply")
                                        .on_hover_text("Copy this design into the Calculator")
                                        .clicked()
                                    {
                                        apply = Some(i);
                                    }
                                });
                                ui.end_row();
                            }
                        });
                });
            ui.weak("Inspect shows a run's full TDR, Z0(f) and S-parameters under Measurements.");
        });

        // A confirmation run only differs in mesh, so applying it must not slow the draft down.
        let applied = apply.and_then(|i| engine.points().get(i)).map(|p| {
            let mut config = p.config.clone();
            if p.stage == ViaOptimiseStage::Confirm {
                config.resolution_m = engine.points()[0].config.resolution_m;
            }
            config
        });
        if let Some(config) = applied {
            self.draft_config = config;
        }
        if let Some(i) = inspect {
            self.clear_inspection();
            self.optimiser.inspected = Some(i);
        }
    }
}
