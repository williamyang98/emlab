//! The Optimiser with a choice of the solver, the buttons that tune one size, and the runs of both that are looked at.

use design_runs::short_list;
use via_25d::{Via25dConfig, Via25dResults};
use via_design::{
    ComparedRun, OptimisedResults, ViaOptimiseStatus, ViaOptimiser, ViaSearchParam, ViaSolver,
};
use pcb_stackup::LengthUnit;
use visualiser_ui::{
    solver_report::{SolverReport, Starts},
    ui::{self, Tone},
};

use crate::{
    ViaPage,
    fdtd::InspectedRun,
    optimiser::{OPTIMISE, OptimiserAction, OptimiserView},
};

/// How far off the target one size may leave the via or the traces to have reached it.
const REACHED: f64 = 0.05;

/// The title of the tab with a choice of its solver at the right.
fn solver_bar(ui: &mut egui::Ui, title: &str, solver: &mut ViaSolver, costs: [&str; 2]) {
    ui::title_bar(ui, title, |ui| {
        // From the right
        for (choice, cost) in [ViaSolver::Fdtd3d, ViaSolver::Cuts25d].into_iter().zip(costs) {
            ui.selectable_value(solver, choice, choice.name()).on_hover_text(cost);
        }
    });
}

/// What tuning `param` alone came to.
fn tuned_outcome<R: OptimisedResults>(
    engine: &ViaOptimiser<R>,
    param: ViaSearchParam,
    unit: LengthUnit,
) -> Option<(Tone, String)> {
    let size = param.symbol(engine.original());
    if let ViaOptimiseStatus::Failed(why) = engine.status() {
        return Some((Tone::Fail, format!("{size} couldn't be tuned: {why}")));
    }
    let (best, target) = (engine.best_index()?, engine.spec().target_ohms);
    let length = |i: usize| Some(unit.format(engine.points().get(i)?.config.param_value(param)?));
    let (from, to) = (length(0)?, length(best)?);
    let mut text = if from == to { format!("{size} stays at {to}") } else { format!("{size} {from} → {to}") };
    if engine.at_limit().contains(&param) {
        text += ", the limit of its range";
    }
    let what = match (engine.spec().body.is_empty(), engine.spec().feed.len()) {
        (false, _) => "the via",
        (true, 1) => "the trace",
        (true, _) => "the traces",
    };
    let off = engine.miss_ohms(best)?;
    if off <= REACHED * target {
        return Some((Tone::Pass, format!("{text}. This brings {what} within {off:.1} Ω of {target} Ω.")));
    }
    // What was minimised, as the worst place alone can get worse meanwhile
    let [before, after] = [0, best].map(|i| engine.points()[i].metrics.score_ohms);
    let why = match engine.status() {
        ViaOptimiseStatus::RunLimit => "The run limit came first".to_owned(),
        _ => format!("Alone, it can't bring {what} to {target} Ω"),
    };
    let average = if best == 0 {
        format!("{after:.1} Ω off on average")
    } else {
        format!("{after:.1} Ω off on average, before {before:.1} Ω")
    };
    Some((Tone::Warn, format!("{text}. {why}: {average}.")))
}

impl ViaPage {
    /// Whether something runs that the optimiser would have to wait for.
    fn is_busy(&self, solver: ViaSolver) -> bool {
        match solver {
            ViaSolver::Cuts25d => self.optimiser_25d.is_running(),
            // A paused run of the design is given up for it
            ViaSolver::Fdtd3d => {
                self.optimiser_3d.is_running() || self.going_3d().is_some_and(|going| !going.is_paused)
            }
        }
    }

    pub(crate) fn optimiser_title(&self) -> String {
        match self.optimiser_solver {
            ViaSolver::Cuts25d => self.optimiser_25d.runs.tab_title(),
            ViaSolver::Fdtd3d => self.optimiser_3d.runs.tab_title(),
        }
    }

    /// Optimises the design with the solver that is chosen in the Optimiser.
    pub fn start_optimiser(&mut self, ctx: &egui::Context) {
        let spec = self.optimiser.spec(self.optimiser_solver, &self.design.via);
        match self.optimiser_solver {
            ViaSolver::Cuts25d => {
                let repaint = ctx.clone();
                self.optimiser_25d.start(&self.design, spec, move || repaint.request_repaint());
            }
            ViaSolver::Fdtd3d => {
                if self.need_fdtd().is_some()
                    && let Some(driver) = self.fdtd.driver_mut()
                {
                    self.optimiser_3d.start(driver, &self.design.via, spec);
                }
            }
        }
        ctx.request_repaint();
    }

    /// Tunes the size of a button beside it. Always in 2.5D, which takes a second at most.
    pub(crate) fn tune_one(&mut self, ctx: &egui::Context, param: ViaSearchParam) {
        let repaint = ctx.clone();
        self.optimiser_25d.start_one(&self.design, param, move || repaint.request_repaint());
        ctx.request_repaint();
    }

    /// The size that was tuned last by its button, and whether another can be now.
    pub(crate) fn tuned_one(&self) -> (Option<ViaSearchParam>, bool) {
        (self.optimiser_25d.tuned(), !self.is_busy(ViaSolver::Cuts25d) && self.design.validate().is_ok())
    }

    /// How tuning one size ended, until the design is edited.
    pub(crate) fn tuned_one_outcome(&self) -> Option<(Tone, String)> {
        let param = self.optimiser_25d.tuned().filter(|_| !self.optimiser_25d.is_running())?;
        let runs = &self.optimiser_25d.runs;
        let (tone, text) = match runs.start_error() {
            Some(why) => (Tone::Fail, format!("{} couldn't be tuned: {why}", param.symbol(&self.design.via))),
            None => tuned_outcome(runs.engine()?, param, self.designer.unit)?,
        };
        Some((tone, format!("2.5D: {text}")))
    }

    /// Hands results to the optimisers, and takes the design that tuning one size gave.
    pub(crate) fn advance_optimisers(&mut self, ctx: &egui::Context) {
        let repaint = ctx.clone();
        if let Some(found) = self.optimiser_25d.advance(&self.design, move || repaint.request_repaint()) {
            self.use_design(found);
        }
        if let Some(driver) = self.fdtd.driver_mut() {
            let design = &self.design.via;
            self.optimiser_3d.advance(driver);
            // A design from the optimiser has its results already, and so has one that was changed back to it
            if driver.results_of(design).is_none()
                && let Some((_, results)) = self.optimiser_3d.run_of(design)
            {
                driver.keep(design, results);
            }
        }
    }

    /// Stops looking at runs that aren't of the design, once that has changed.
    pub(crate) fn follow_design(&mut self) {
        let design = &self.design;
        if self.optimiser_25d.inspected().is_some_and(|(_, results)| results.config != *design) {
            self.optimiser_25d.runs.inspected = None;
        }
        if self.optimiser_3d.inspected().is_some_and(|(_, config, _)| *config != self.design.via) {
            self.optimiser_3d.runs.inspected = None;
        }
        self.followed_design = self.design.clone();
    }

    /// The runs that are looked at, in 2.5D and in 3D.
    pub(crate) fn inspected_runs(&self) -> [Option<usize>; 2] {
        [self.optimiser_25d.runs.inspected, self.optimiser_3d.runs.inspected]
    }

    /// Keeps only the newest run that is looked at, where `before` is what was a frame ago.
    pub(crate) fn keep_newest_inspection(&mut self, before: [Option<usize>; 2]) {
        let now = self.inspected_runs();
        let is_new = |i: usize| now[i].is_some() && now[i] != before[i];
        if is_new(0) {
            self.optimiser_3d.runs.inspected = None;
        } else if is_new(1) {
            self.optimiser_25d.runs.inspected = None;
        }
    }

    /// Hands the 3D run that is looked at to the 3D Workbench, for its checks.
    pub(crate) fn show_inspected_checks(&mut self) {
        let Some(driver) = self.fdtd.driver_mut() else {
            return;
        };
        let shown = &mut driver.inspected;
        match self.optimiser_3d.inspected().filter(|(_, config, _)| **config != self.design.via) {
            None => *shown = None,
            // Copied only when it is another one. A new series can have a run of the same name
            Some((name, config, results)) => {
                if shown.as_ref().is_none_or(|run| run.name != name || run.config != *config) {
                    *shown = Some(InspectedRun { name, config: config.clone(), results: results.clone() });
                }
            }
        }
    }

    /// The 2.5D run that is looked at in place of the design, and its name.
    pub(crate) fn inspected_cuts(&self) -> Option<(String, &Via25dResults)> {
        self.optimiser_25d.inspected().filter(|(_, results)| results.config != self.design)
    }

    /// The run that is looked at in place of the design: its name, how it differs from the design, and its results.
    pub(crate) fn inspected_run(&self) -> Option<(String, String, ComparedRun<'_>)> {
        let (name, run) = match self.inspected_cuts() {
            Some((name, results)) => (name, results.measurements()),
            None => {
                let inspected = self.optimiser_3d.inspected();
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
        (self.optimiser_25d.runs.inspected, self.optimiser_3d.runs.inspected) = (None, None);
    }

    /// How the optimiser is doing: the one that runs, or else the one that is chosen.
    pub(crate) fn optimiser_report(&self) -> SolverReport {
        let is_quick = match (self.optimiser_25d.is_running(), self.optimiser_3d.is_running()) {
            (is_25d, is_3d) if is_25d != is_3d => is_25d,
            _ => self.optimiser_solver == ViaSolver::Cuts25d,
        };
        let design = &self.design.via;
        let state = if is_quick {
            self.optimiser_25d.runs.state(design, false)
        } else {
            let is_paused = self.going_3d().is_some_and(|going| going.is_paused);
            self.optimiser_3d.runs.state(design, is_paused)
        };
        SolverReport { name: "Optimiser", is_quick, starts: Starts::With(OPTIMISE), state }
    }

    pub(crate) fn optimiser_ui(&mut self, ui: &mut egui::Ui) {
        let costs = [
            "Each run is a full 3D simulation. It starts from a fit in 2.5D.",
            "Takes a second or two. Check the result in 3D.",
        ];
        solver_bar(ui, "Optimise With", &mut self.optimiser_solver, costs);
        let solver = self.optimiser_solver;
        let (is_running, is_original_known) = match solver {
            ViaSolver::Cuts25d => (self.optimiser_25d.runs.is_running(), false),
            ViaSolver::Fdtd3d => {
                self.fdtd_error_ui(ui);
                let is_known = self.driver().is_some_and(|d| d.results_of(&self.design.via).is_some());
                (self.optimiser_3d.runs.is_running(), is_known)
            }
        };
        let in_3d = self.driver().filter(|_| solver == ViaSolver::Fdtd3d);
        let view = OptimiserView {
            design: &self.design.via,
            unit: self.designer.unit,
            solver,
            is_idle: is_running || !self.is_busy(solver),
            is_paused: in_3d.and_then(|driver| driver.going()).is_some_and(|going| going.is_paused),
            steps: in_3d.map(|driver| driver.steps()),
            is_original_known,
        };
        let action = match solver {
            ViaSolver::Cuts25d => self.optimiser.ui(ui, &mut self.optimiser_25d.runs, &view),
            ViaSolver::Fdtd3d => self.optimiser.ui(ui, &mut self.optimiser_3d.runs, &view),
        };
        match action {
            Some(OptimiserAction::Start) => self.start_optimiser(&ui.ctx().clone()),
            Some(OptimiserAction::Cancel) if solver == ViaSolver::Cuts25d => self.optimiser_25d.cancel(),
            Some(OptimiserAction::Cancel) => self.cancel_3d(),
            Some(OptimiserAction::SetTarget(target)) => self.design.via.set_target_ohms(target),
            Some(OptimiserAction::Use(via)) => self.use_design(Via25dConfig { via: *via, ..self.design.clone() }),
            Some(OptimiserAction::Inspect) | None => {}
        }
    }

    fn use_design(&mut self, design: Via25dConfig) {
        self.design = design;
        self.follow_design();
    }

    fn fdtd_error_ui(&self, ui: &mut egui::Ui) {
        if let Some(why) = self.fdtd.start_error() {
            ui::panel_body(ui, |ui| ui.colored_label(Tone::Fail.in_ui(ui), why));
        }
    }
}
