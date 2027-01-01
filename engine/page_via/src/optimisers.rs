//! The optimisers of both solvers, which solve one design after the other. Draws nothing by itself.
//!
//! The saved runs are in the [`OptimiserRuns`] of each solver. This hands them their results, and starts the next run.
//!
//! @design(analysis/via_tuning#who-runs-it)

use electrostatic_2d_ui::{ProfileSession, profile_session};
use via_25d::{RunningVia25d, Via25dConfig, Via25dResults};
use via_design::{ViaConfig, ViaOptimiseSpec, ViaResults, ViaSearchParam, ViaSolver};

use crate::{fdtd::FdtdDriver, optimiser_runs::OptimiserRuns};

/// In 2.5D, on other threads. It has nothing to do with the solves that follow the design.
pub struct Optimiser25d {
    pub runs: OptimiserRuns<Via25dResults>,
    /// The design that it started from. Its cells are those of every run.
    first: Via25dConfig,
    solve: Option<RunningVia25d>,
    /// The size of [`Self::start_one`], until the design is something else than what that gave.
    tuned: Option<ViaSearchParam>,
    session: Option<ProfileSession>,
}

impl Optimiser25d {
    pub fn new(design: &Via25dConfig) -> Self {
        Self { runs: OptimiserRuns::default(), first: design.clone(), solve: None, tuned: None, session: None }
    }

    pub fn is_running(&self) -> bool {
        self.runs.is_running()
    }

    /// `on_progress` is called when there is something for [`Self::advance`] to take.
    pub fn start(
        &mut self,
        design: &Via25dConfig,
        spec: ViaOptimiseSpec,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        self.cancel();
        self.first = design.clone();
        self.runs.start(&design.via, spec, None, on_progress);
        if self.runs.is_running() {
            self.session = Some(profile_session(format!("Via 2.5D optimiser: {}", design.via.label())));
        }
    }

    /// Tunes one size alone, for the impedance of the ports. Does nothing if the design has no such size.
    pub fn start_one(
        &mut self,
        design: &Via25dConfig,
        param: ViaSearchParam,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        if let Some(spec) = ViaOptimiseSpec::for_one(ViaSolver::Cuts25d, &design.via, param) {
            self.start(design, spec, on_progress);
            self.tuned = Some(param);
        }
    }

    /// The size that is tuned alone, or that was and gave the design as it is.
    pub fn tuned(&self) -> Option<ViaSearchParam> {
        self.tuned
    }

    /// Call it when the design was edited: what was tuned before it isn't about the design any more.
    pub fn forget_tuned(&mut self) {
        if !self.is_running() {
            self.tuned = None;
        }
    }

    /// Takes the results of the current run, and starts the next one. Call it once a frame. When
    /// [`Self::start_one`] has ended, returns the design that it gives, unless `design` was edited meanwhile.
    pub fn advance(
        &mut self,
        design: &Via25dConfig,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) -> Option<Via25dConfig> {
        if self.runs.is_starting() {
            self.runs.poll_start();
            // Also when that failed, which leaves nothing to run
            self.run_next(on_progress);
            return None;
        }
        let outcome = self.solve.as_mut()?.poll()?;
        self.solve = None;
        match outcome {
            Err(why) => self.runs.fail(&why),
            Ok(results) => self.runs.record(results),
        }
        self.run_next(on_progress);
        if self.is_running() || self.tuned.is_none() {
            return None;
        }
        // The best run is the design now, or of no interest
        self.runs.inspected = None;
        if self.first != *design {
            self.tuned = None;
            return None;
        }
        let via = self.runs.engine()?.tuned_design()?;
        Some(Via25dConfig { via, ..self.first.clone() })
    }

    fn run_next(&mut self, on_progress: impl Fn() + Clone + Send + 'static) {
        if let Some(via) = self.runs.next_config() {
            match (Via25dConfig { via: via.clone(), ..self.first.clone() }).start(on_progress) {
                Ok(solve) => self.solve = Some(solve),
                Err(why) => self.runs.fail(&why),
            }
        }
        if !self.is_running() {
            self.session = None;
        }
    }

    /// Ends what is running for good, and keeps its runs.
    pub fn cancel(&mut self) {
        self.runs.stop();
        (self.solve, self.tuned, self.session) = (None, None, None);
    }

    /// The saved run that was picked to look at, and its name.
    pub fn inspected(&self) -> Option<(String, &Via25dResults)> {
        let (i, point) = self.runs.inspected.zip(self.runs.inspected_point())?;
        Some((format!("2.5D optimiser run {}", i + 1), &point.results))
    }
}

/// In 3D, on the simulation of the 3D Workbench.
#[derive(Default)]
pub struct Optimiser3d {
    pub runs: OptimiserRuns<ViaResults>,
}

impl Optimiser3d {
    pub fn is_running(&self) -> bool {
        self.runs.is_running()
    }

    pub fn start(&mut self, driver: &mut FdtdDriver, design: &ViaConfig, spec: ViaOptimiseSpec) {
        self.cancel(driver);
        let original = driver.results_of(design).cloned();
        // The page draws all the time while it runs in 3D, so it needs no call to do so
        self.runs.start(design, spec, original, || ());
        if self.runs.is_running() {
            driver.begin_job("Preparing the optimiser");
        }
    }

    /// Takes the results of the current run, and starts the next one. Call it once a frame.
    pub fn advance(&mut self, driver: &mut FdtdDriver) {
        if !self.is_running() {
            return;
        }
        if !driver.has_job() {
            // Reset in the workbench ended it
            self.runs.stop();
            return;
        }
        if self.runs.poll_start() {
            self.run_next(driver);
        }
        if let Some(outcome) = driver.take_job_results() {
            match outcome {
                Err(why) => self.runs.fail(&why),
                Ok(results) => self.runs.record(results),
            }
            self.run_next(driver);
        }
        if !self.is_running() {
            driver.end_job();
        }
    }

    fn run_next(&mut self, driver: &mut FdtdDriver) {
        if let (Some(config), Some(label)) = (self.runs.next_config(), self.runs.progress_label()) {
            driver.run_in_job(config, label);
        }
    }

    /// Ends what is running for good, and keeps its runs.
    pub fn cancel(&mut self, driver: &mut FdtdDriver) {
        self.runs.stop();
        driver.end_job();
    }

    /// See [`Optimiser25d::inspected`].
    pub fn inspected(&self) -> Option<(String, &ViaConfig, &ViaResults)> {
        let (i, point) = self.runs.inspected.zip(self.runs.inspected_point())?;
        Some((format!("3D optimiser run {}", i + 1), &point.config, &point.results))
    }

    /// The saved run of exactly `design`, and its name.
    pub fn run_of(&self, design: &ViaConfig) -> Option<(String, &ViaResults)> {
        let (i, point) = self.runs.run_of(design)?;
        Some((format!("run {} of the optimiser", i + 1), &point.results))
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use via_design::ViaPreset;

    use super::*;

    fn run(optimiser: &mut Optimiser25d, design: &Via25dConfig) -> Option<Via25dConfig> {
        let started = Instant::now();
        loop {
            assert!(started.elapsed() < Duration::from_secs(60), "{:?}", optimiser.runs.progress_label());
            let found = optimiser.advance(design, || ());
            if !optimiser.is_running() {
                return found;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn one_size_gives_its_best_design_unless_the_design_was_edited_meanwhile() {
        let design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut optimiser = Optimiser25d::new(&design);
        let param = ViaSearchParam::RingDistance;
        optimiser.start_one(&design, param, || ());
        assert!(optimiser.is_running());
        let found = run(&mut optimiser, &design).expect("the best design");
        let best = optimiser.runs.engine().unwrap().best().unwrap();
        assert!(found.via.return_vias.distance_m < design.via.return_vias.distance_m);
        assert_eq!(found.via.param_value(param), best.config.param_value(param));
        assert_eq!(found.via.trace_width, design.via.trace_width, "the traces stay as they were drawn");
        assert!(optimiser.inspected().is_none(), "it is the design now");
        assert_eq!(optimiser.tuned(), Some(param));

        optimiser.start_one(&design, param, || ());
        let mut edited = design.clone();
        edited.via.drill_diameter_m *= 1.1;
        assert_eq!(run(&mut optimiser, &edited), None);
        assert_eq!(optimiser.tuned(), None);
        assert!(!optimiser.runs.points().is_empty(), "its runs are kept");
    }

    #[test]
    fn several_sizes_improve_the_design_and_can_be_cancelled() {
        let design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut optimiser = Optimiser25d::new(&design);
        let spec = ViaOptimiseSpec::default_for(ViaSolver::Cuts25d, &design.via);
        optimiser.start(&design, spec.clone(), || ());
        assert_eq!(run(&mut optimiser, &design), None, "its result waits to be applied");
        let points = optimiser.runs.points();
        let best = optimiser.runs.engine().unwrap().best().unwrap();
        assert!(best.metrics.score_ohms < points[0].metrics.score_ohms, "{}", best.metrics.score_ohms);
        assert_eq!(optimiser.inspected().unwrap().1.config, best.results.config);

        optimiser.start(&design, spec, || ());
        assert!(optimiser.is_running());
        optimiser.cancel();
        assert!(!optimiser.is_running() && optimiser.advance(&design, || ()).is_none());
    }

    #[test]
    fn a_design_that_cannot_be_solved_does_not_start() {
        let mut design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut optimiser = Optimiser25d::new(&design);
        design.via.antipad_diameter_m = 1.0;
        optimiser.start_one(&design, ViaSearchParam::RingDistance, || ());
        assert!(!optimiser.is_running() && optimiser.solve.is_none());
        assert!(optimiser.runs.start_error().is_some());
    }
}
