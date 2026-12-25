//! The Optimiser and the Parameter Search, with a choice of the solver, and the runs of both that are looked at.

use search_ui::{SearchAction, SearchPage, SearchPanel, SearchView};
use via_25d::{Via25dConfig, Via25dResults, page::optimiser_tab::OptimiserAction as Action25d};
use via_3d::page::optimiser_tab::{OptimiserAction as Action3d, OptimiserView};
use via_design::{ComparedRun, ViaSearchParam, ViaSolver};
use visualiser_ui::ui::{self, Tone};

use crate::{Tab, ViaPage, fdtd::InspectedRun, status::short_list};

/// The panels with saved runs to look at. Only one of them has a run that is looked at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Panel {
    Search25d,
    Optimiser25d,
    Search3d,
    Optimiser3d,
}

impl Panel {
    const ALL: [Self; 4] = [Self::Search25d, Self::Optimiser25d, Self::Search3d, Self::Optimiser3d];
}

/// The title of a tab with a choice of its solver at the right.
fn solver_bar(ui: &mut egui::Ui, title: &str, solver: &mut ViaSolver, costs: [&str; 2]) {
    ui::title_bar(ui, title, |ui| {
        // From the right
        for (choice, cost) in [ViaSolver::Fdtd3d, ViaSolver::Cuts25d].into_iter().zip(costs) {
            ui.selectable_value(solver, choice, choice.name()).on_hover_text(cost);
        }
    });
}

fn search_ui<D: SearchPage>(
    panel: &mut SearchPanel<D>,
    ui: &mut egui::Ui,
    design: &D,
    view: SearchView<'_>,
) -> (Option<SearchAction>, Option<D>) {
    let action = panel.ui(ui, design, view);
    let applied = match action {
        Some(SearchAction::Apply(i)) => panel.points().get(i).map(|point| point.config.clone()),
        _ => None,
    };
    (action, applied)
}

impl ViaPage {
    /// Whether something runs that a new search would have to wait for.
    fn is_busy(&self, solver: ViaSolver) -> bool {
        match solver {
            ViaSolver::Cuts25d => self.searches_25d.is_running(),
            // A paused run of the design is given up for a search
            ViaSolver::Fdtd3d => {
                self.searches_3d.is_running() || self.going_3d().is_some_and(|going| !going.is_paused)
            }
        }
    }

    pub(crate) fn optimiser_title(&self) -> String {
        match self.optimiser_solver {
            ViaSolver::Cuts25d => self.searches_25d.optimiser.tab_title(),
            ViaSolver::Fdtd3d => self.searches_3d.optimiser.tab_title(),
        }
    }

    pub(crate) fn search_title(&self) -> String {
        match self.search_solver {
            ViaSolver::Cuts25d => self.searches_25d.search.tab_title(),
            ViaSolver::Fdtd3d => self.searches_3d.search.tab_title(),
        }
    }

    /// Searches with the solver that is chosen in the Parameter Search, and what its form says.
    pub fn start_search(&mut self, ctx: &egui::Context) {
        match self.search_solver {
            ViaSolver::Cuts25d => {
                let repaint = ctx.clone();
                self.searches_25d.start_search(&self.design, move || repaint.request_repaint());
            }
            ViaSolver::Fdtd3d => {
                if self.need_fdtd().is_some()
                    && let Some(shell) = &mut self.fdtd
                {
                    self.searches_3d.start_search(shell.driver_mut(), &self.design.via);
                }
            }
        }
        ctx.request_repaint();
    }

    /// Optimises the design with the solver that is chosen in the Optimiser.
    pub fn start_optimiser(&mut self, ctx: &egui::Context) {
        match self.optimiser_solver {
            ViaSolver::Cuts25d => {
                let repaint = ctx.clone();
                self.searches_25d.start_optimiser(&self.design, move || repaint.request_repaint());
            }
            ViaSolver::Fdtd3d => {
                if self.need_fdtd().is_some()
                    && let Some(shell) = &mut self.fdtd
                {
                    self.searches_3d.start_optimiser(shell.driver_mut(), &self.design.via);
                }
            }
        }
        ctx.request_repaint();
    }

    /// Starts the search of a button beside a parameter.
    pub(crate) fn search_param(&mut self, ctx: &egui::Context, param: ViaSearchParam) {
        match self.search_solver {
            ViaSolver::Cuts25d => self.searches_25d.search.select_param(param, &self.design),
            ViaSolver::Fdtd3d => self.searches_3d.search.select_param(param, &self.design.via),
        }
        self.has_inline_search = true;
        self.start_search(ctx);
    }

    /// The parameter that was searched last, and whether another can be now.
    pub(crate) fn inline_search(&self) -> (Option<ViaSearchParam>, bool) {
        let searched = match self.search_solver {
            ViaSolver::Cuts25d => self.searches_25d.search.searched_param(),
            ViaSolver::Fdtd3d => self.searches_3d.search.searched_param(),
        };
        (searched, !self.is_busy(self.search_solver) && self.design.validate().is_ok())
    }

    /// How the search of a button beside a parameter ended, until the design is edited.
    pub(crate) fn inline_search_outcome(&self) -> Option<(Tone, String)> {
        let unit = self.designer.unit;
        let (tone, text) = match self.search_solver {
            _ if !self.has_inline_search => None,
            ViaSolver::Cuts25d => self.searches_25d.search.outcome(unit),
            ViaSolver::Fdtd3d => self.searches_3d.search.outcome(unit),
        }?;
        Some((tone, format!("{} search: {text}", self.search_solver.name())))
    }

    /// Hands results to the searches, and takes the design that one has found.
    pub(crate) fn advance_searches(&mut self, ctx: &egui::Context) {
        let repaint = ctx.clone();
        if let Some(found) = self.searches_25d.advance(&self.design, move || repaint.request_repaint()) {
            self.design = found;
            self.follow_design();
        }
        if let Some(shell) = &mut self.fdtd {
            let driver = shell.driver_mut();
            if let Some(found) = self.searches_3d.advance(driver, &self.design.via) {
                self.design.via = found;
                self.follow_design();
            }
        }
        if let Some(shell) = &mut self.fdtd {
            // A design from a search has its results already, and so has one that was changed back to it
            let (driver, design) = (shell.driver_mut(), &self.design.via);
            if driver.results_of(design).is_none()
                && let Some((_, results)) = self.searches_3d.run_of(design)
            {
                driver.keep(design, results);
            }
        }
    }

    /// Keeps the forms in line with the design, and stops looking at runs that aren't it.
    pub(crate) fn follow_design(&mut self) {
        let design = &self.design;
        if design.via.port_ohms != self.followed_design.via.port_ohms {
            self.searches_25d.search.form.target_value = design.via.port_ohms;
            self.searches_3d.search.form.target_value = design.via.port_ohms;
        }
        if self.searches_25d.inspected().is_some_and(|(_, results)| results.config != *design) {
            self.clear_inspection(Panel::Search25d);
            self.clear_inspection(Panel::Optimiser25d);
        }
        if self.searches_3d.inspected().is_some_and(|(_, config, _)| *config != self.design.via) {
            self.clear_inspection(Panel::Search3d);
            self.clear_inspection(Panel::Optimiser3d);
        }
        self.followed_design = self.design.clone();
    }

    /// The run of each of [`Panel::ALL`] that is looked at.
    pub(crate) fn inspected_runs(&self) -> [Option<usize>; 4] {
        Panel::ALL.map(|panel| match panel {
            Panel::Search25d => self.searches_25d.search.inspected().map(|(i, _)| i),
            Panel::Optimiser25d => self.searches_25d.optimiser.inspected,
            Panel::Search3d => self.searches_3d.search.inspected().map(|(i, _)| i),
            Panel::Optimiser3d => self.searches_3d.optimiser.inspected,
        })
    }

    fn clear_inspection(&mut self, panel: Panel) {
        match panel {
            Panel::Search25d => self.searches_25d.search.clear_inspection(),
            Panel::Optimiser25d => self.searches_25d.optimiser.inspected = None,
            Panel::Search3d => self.searches_3d.search.clear_inspection(),
            Panel::Optimiser3d => self.searches_3d.optimiser.inspected = None,
        }
    }

    /// Keeps only the newest run that is looked at, where `before` is what was a frame ago.
    pub(crate) fn keep_newest_inspection(&mut self, before: [Option<usize>; 4]) {
        let now = self.inspected_runs();
        let newest = (0..Panel::ALL.len()).find(|&i| now[i].is_some() && now[i] != before[i]);
        if let Some(newest) = newest {
            self.clear_inspections(Some(Panel::ALL[newest]));
        }
    }

    /// Hands the 3D run that is looked at to the 3D Workbench, for its checks.
    pub(crate) fn show_inspected_checks(&mut self) {
        let Some(shell) = &mut self.fdtd else {
            return;
        };
        let shown = &mut shell.driver_mut().inspected;
        match self.searches_3d.inspected().filter(|(_, config, _)| **config != self.design.via) {
            None => *shown = None,
            // Copied only when it is another one. A new series can have a run of the same name
            Some((name, config, results)) => {
                if shown.as_ref().is_none_or(|run| run.name != name || run.config != *config) {
                    *shown = Some(InspectedRun { name, config: config.clone(), results: results.clone() });
                }
            }
        }
    }

    fn clear_inspections(&mut self, except: Option<Panel>) {
        for panel in Panel::ALL.into_iter().filter(|&panel| Some(panel) != except) {
            self.clear_inspection(panel);
        }
    }

    /// The 2.5D run that is looked at in place of the design, and its name.
    pub(crate) fn inspected_cuts(&self) -> Option<(String, &Via25dResults)> {
        self.searches_25d.inspected().filter(|(_, results)| results.config != self.design)
    }

    /// The run that is looked at in place of the design: its name, how it differs from the design, and its results.
    pub(crate) fn inspected_run(&self) -> Option<(String, String, ComparedRun<'_>)> {
        let (name, run) = match self.inspected_cuts() {
            Some((name, results)) => (name, results.measurements()),
            None => {
                let inspected = self.searches_3d.inspected();
                let (name, config, results) = inspected.filter(|(_, config, _)| **config != self.design.via)?;
                (name, results.measurements(config))
            }
        };
        let changes = short_list(&run.config.changes_since(&self.design.via, self.designer.unit));
        Some((name, changes, ComparedRun { run, is_current: true }))
    }

    /// Says which run is shown in place of the design, if one is. Returns whether to go back to the design.
    pub(crate) fn inspection_bar(ui: &mut egui::Ui, name: &str, changes: &str) -> bool {
        ui::title_bar(ui, name, |ui| {
            let is_done = ui.button("Back to the design").clicked();
            if !changes.is_empty() {
                ui.weak(format!("Compared with the design: {changes}"));
            }
            is_done
        })
    }

    pub(crate) fn back_to_design(&mut self) {
        self.clear_inspections(None);
    }

    pub(crate) fn optimiser_ui(&mut self, ui: &mut egui::Ui) {
        let costs = [
            "Each run is a full 3D simulation. It starts from a fit in 2.5D.",
            "Takes a second or two. Check the result in 3D.",
        ];
        solver_bar(ui, "Optimise With", &mut self.optimiser_solver, costs);
        match self.optimiser_solver {
            ViaSolver::Cuts25d => {
                match self.searches_25d.optimiser.ui(ui, &self.design, !self.searches_25d.search.is_running()) {
                    Some(Action25d::Start) => self.start_optimiser(&ui.ctx().clone()),
                    Some(Action25d::Cancel) => self.searches_25d.cancel(),
                    Some(Action25d::Use(config)) => self.use_design(*config),
                    Some(Action25d::Inspect) | None => {}
                }
            }
            ViaSolver::Fdtd3d => {
                self.fdtd_error_ui(ui);
                let view = OptimiserView {
                    design: &self.design.via,
                    target_ohms: self.design.via.port_ohms,
                    unit: self.designer.unit,
                    is_idle: self.searches_3d.optimiser.is_running() || !self.is_busy(ViaSolver::Fdtd3d),
                    is_paused: self.going_3d().is_some_and(|going| going.is_paused),
                    steps: self.driver().map_or((0, 0), |driver| driver.steps()),
                    is_original_known: self.driver().is_some_and(|d| d.results_of(&self.design.via).is_some()),
                };
                match self.searches_3d.optimiser.ui(ui, &view) {
                    Some(Action3d::Start) => self.start_optimiser(&ui.ctx().clone()),
                    Some(Action3d::Cancel) => self.cancel_3d(),
                    Some(Action3d::SetTarget(target)) => self.design.via.set_target_ohms(target),
                    Some(Action3d::Use(config)) => {
                        let design = Via25dConfig { via: *config, ..self.design.clone() };
                        self.use_design(design);
                    }
                    Some(Action3d::Inspect) | None => {}
                }
            }
        }
    }

    pub(crate) fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        let costs = [
            "Each run is a full 3D simulation.",
            "Takes less than a second. Check the result in 3D.",
        ];
        solver_bar(ui, "Search With", &mut self.search_solver, costs);
        let unit = self.designer.unit;
        let can_run = self.design.validate().is_ok();
        let (action, applied) = match self.search_solver {
            ViaSolver::Cuts25d => {
                let is_busy = self.searches_25d.optimiser.is_running();
                let view = SearchView { unit, can_run, is_busy, progress: None };
                search_ui(&mut self.searches_25d.search, ui, &self.design, view)
            }
            ViaSolver::Fdtd3d => {
                self.fdtd_error_ui(ui);
                let is_busy = self.is_busy(ViaSolver::Fdtd3d);
                let progress = self.driver().map(|driver| {
                    let (step, steps) = driver.steps();
                    format!("step {step}/{steps}")
                });
                let view = SearchView { unit, can_run, is_busy, progress: progress.as_deref() };
                let (action, applied) = search_ui(&mut self.searches_3d.search, ui, &self.design.via, view);
                (action, applied.map(|via| Via25dConfig { via, ..self.design.clone() }))
            }
        };
        match action {
            Some(SearchAction::Run) => self.start_search(&ui.ctx().clone()),
            Some(SearchAction::Cancel) if self.search_solver == ViaSolver::Cuts25d => self.searches_25d.cancel(),
            Some(SearchAction::Cancel) => self.cancel_3d(),
            Some(SearchAction::Apply(_)) | None => {}
        }
        if let Some(design) = applied {
            self.use_design(design);
            self.show(Tab::Calculator);
        }
    }

    fn use_design(&mut self, design: Via25dConfig) {
        self.design = design;
        self.follow_design();
    }

    fn fdtd_error_ui(&self, ui: &mut egui::Ui) {
        if let Some(why) = &self.fdtd_error {
            ui::panel_body(ui, |ui| ui.colored_label(Tone::Fail.in_ui(ui), why));
        }
    }
}
