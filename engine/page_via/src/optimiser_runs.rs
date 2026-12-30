//! The optimiser of one solver that is running or ended last, with its runs. Draws nothing: see [`crate::optimiser`].

use gpu_common::profiler::{self, ProfileSession};
use via_25d::StartingOptimiser;
use via_design::{
    OptimisedResults, ViaConfig, ViaOptimisePoint, ViaOptimiseSpec, ViaOptimiseStatus, ViaOptimiser,
};
use visualiser_ui::solver_report::SolverState;

/// The page solves each [`Self::next_config`] and hands back its results.
pub struct OptimiserRuns<R> {
    /// The next engine, while its first runs are worked out.
    starting: Option<Starting<R>>,
    engine: Option<ViaOptimiser<R>>,
    start_error: Option<String>,
    /// The saved run that the page should show instead of its latest one.
    pub inspected: Option<usize>,
}

struct Starting<R> {
    engine: StartingOptimiser,
    /// Results of the original, if it was solved before.
    original: Option<R>,
    /// The profiler records while there is one.
    _session: ProfileSession,
}

impl<R> Default for OptimiserRuns<R> {
    fn default() -> Self {
        Self { starting: None, engine: None, start_error: None, inspected: None }
    }
}

impl<R: OptimisedResults> OptimiserRuns<R> {
    /// Starts to optimise `design`. Its first runs are worked out in the background: see [`Self::poll_start`].
    /// `original` is what `design` gave before, which saves solving it again.
    pub fn start(
        &mut self,
        design: &ViaConfig,
        spec: ViaOptimiseSpec,
        original: Option<R>,
        on_done: impl FnOnce() + Send + 'static,
    ) {
        let session = profiler::session("Via: start of the optimiser");
        match StartingOptimiser::new(design, spec, on_done) {
            Ok(engine) => {
                (self.engine, self.start_error, self.inspected) = (None, None, None);
                self.starting = Some(Starting { engine, original, _session: session });
            }
            Err(err) => self.start_error = Some(err),
        }
    }

    /// Returns whether the first run has just become ready.
    pub fn poll_start(&mut self) -> bool {
        let Some(engine) = self.starting.as_mut().and_then(|starting| starting.engine.poll()) else {
            return false;
        };
        let original = self.starting.take().and_then(|starting| starting.original);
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

    /// The config to solve next, while it is running.
    pub fn next_config(&self) -> Option<&ViaConfig> {
        Some(self.engine.as_ref()?.next_candidate()?.1)
    }

    /// Takes the results of [`Self::next_config`]. After the last run the best one is inspected.
    pub fn record(&mut self, results: R) {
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
        self.is_starting() || self.engine.as_ref().is_some_and(ViaOptimiser::is_running)
    }

    /// Whether there is no run to solve yet.
    pub fn is_starting(&self) -> bool {
        self.starting.is_some()
    }

    /// Ends it early and keeps its runs.
    pub fn stop(&mut self) {
        self.starting = None;
        if let Some(engine) = &mut self.engine {
            engine.stop();
        }
    }

    /// Ends a running optimisation because a design could not be solved.
    pub fn fail(&mut self, message: &str) {
        if let Some(engine) = self.engine.as_mut().filter(|e| e.is_running()) {
            engine.fail(message.to_owned());
        }
    }

    pub fn engine(&self) -> Option<&ViaOptimiser<R>> {
        self.engine.as_ref()
    }

    /// Why it didn't start, if it didn't.
    pub fn start_error(&self) -> Option<&str> {
        self.start_error.as_deref()
    }

    pub fn points(&self) -> &[ViaOptimisePoint<R>] {
        self.engine.as_ref().map_or(&[], ViaOptimiser::points)
    }

    /// The saved run that solved exactly `config`, and its index.
    pub fn run_of(&self, config: &ViaConfig) -> Option<(usize, &ViaOptimisePoint<R>)> {
        let engine = self.engine.as_ref()?;
        (engine.points().iter().enumerate())
            .find(|(i, p)| p.config == *config || engine.design(*i) == Some(config))
    }

    pub fn inspected_point(&self) -> Option<&ViaOptimisePoint<R>> {
        self.points().get(self.inspected?)
    }

    /// The run highlighted in the graphs: the inspected one, or else the best so far.
    pub fn shown_run(&self) -> usize {
        let best = self.engine.as_ref().and_then(ViaOptimiser::best_index);
        self.inspected.filter(|&i| i < self.points().len()).or(best).unwrap_or(0)
    }

    /// Title for the tab, with the number of saved runs.
    pub fn tab_title(&self) -> String {
        match self.points().len() {
            0 => "Optimiser".to_owned(),
            n => format!("Optimiser ({n})"),
        }
    }

    /// How it is doing with `design`. `is_paused` is of the solver that it runs on.
    pub fn state(&self, design: &ViaConfig, is_paused: bool) -> SolverState {
        if self.is_starting() {
            return SolverState::Running { fraction: None, is_paused, other: None };
        }
        if let Some(why) = self.start_error() {
            return SolverState::Failed(why.to_owned());
        }
        let Some(engine) = self.engine() else {
            return SolverState::NotStarted;
        };
        match engine.status() {
            ViaOptimiseStatus::Running => {
                // The original comes before the tuning runs. It can end earlier
                let most = 1 + engine.spec().max_runs;
                let fraction = (engine.points().len() as f32 / most as f32).min(1.0);
                SolverState::Running { fraction: Some(fraction), is_paused, other: None }
            }
            ViaOptimiseStatus::Failed(why) => SolverState::Failed(why.clone()),
            ViaOptimiseStatus::Stopped => SolverState::NotStarted,
            // Also once the design that it found is used
            ViaOptimiseStatus::Converged | ViaOptimiseStatus::RunLimit => match self.run_of(design) {
                Some(_) => SolverState::Done,
                None => SolverState::Outdated(String::new()),
            },
        }
    }

    /// `"Run 3: Probe antipad"` while optimising.
    pub fn progress_label(&self) -> Option<String> {
        if self.is_starting() {
            return Some("Preparing".to_owned());
        }
        let engine = self.engine.as_ref()?;
        let (stage, _) = engine.next_candidate()?;
        Some(format!("Run {}: {}", engine.points().len() + 1, stage.label()))
    }
}
