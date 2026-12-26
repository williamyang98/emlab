//! The searches and optimisers of both solvers, which solve one design after the other. Draws nothing by itself.
//!
//! The saved runs are in the panels of each solver. This hands them their results, and starts the next run.

use electrostatic_2d_ui::{ProfileSession, profile_session};
use search_ui::SearchPanel;
use via_25d::{RunningVia25d, Via25dConfig, Via25dResults};
use via_design::{ViaConfig, ViaOptimiseSpec, ViaResults};

use crate::{fdtd::FdtdDriver, optimiser_runs::OptimiserRuns};

/// In 2.5D, on other threads. It has nothing to do with the solves that follow the design.
pub struct Searches25d {
    pub search: SearchPanel<Via25dConfig>,
    pub optimiser: OptimiserRuns<Via25dResults>,
    /// The design that the optimiser started from. Its cells are those of every run.
    optimised: Via25dConfig,
    solve: Option<RunningVia25d>,
    /// The design that the search started from.
    searched: Option<Via25dConfig>,
    session: Option<ProfileSession>,
}

impl Searches25d {
    pub fn new(design: &Via25dConfig) -> Self {
        Self {
            search: SearchPanel::new(design),
            optimiser: OptimiserRuns::default(),
            optimised: design.clone(),
            solve: None,
            searched: None,
            session: None,
        }
    }

    pub fn is_running(&self) -> bool {
        self.search.is_running() || self.optimiser.is_running()
    }

    /// `on_progress` is called when there is something for [`Self::advance`] to take.
    pub fn start_search(&mut self, design: &Via25dConfig, on_progress: impl Fn() + Clone + Send + 'static) {
        self.cancel();
        // The panel shows why, if it doesn't start
        if self.search.start(design).is_ok() {
            self.searched = Some(design.clone());
            self.session = Some(profile_session(format!("Via 2.5D search: {}", self.search.title(design))));
            self.run_next(on_progress);
        }
    }

    /// See [`Self::start_search`].
    pub fn start_optimiser(
        &mut self,
        design: &Via25dConfig,
        spec: ViaOptimiseSpec,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        self.cancel();
        self.optimised = design.clone();
        self.optimiser.start(&design.via, spec, None, on_progress);
        if self.optimiser.is_running() {
            self.session = Some(profile_session(format!("Via 2.5D optimiser: {}", design.via.label())));
        }
    }

    /// Takes the results of the current run, and starts the next one. Call it once a frame. When a search has ended,
    /// returns the best design that it found, unless `design` isn't the one it started from any more.
    pub fn advance(
        &mut self,
        design: &Via25dConfig,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) -> Option<Via25dConfig> {
        if self.optimiser.is_starting() {
            self.optimiser.poll_start();
            // Also when that failed, which leaves nothing to run
            self.run_next(on_progress);
            return None;
        }
        let outcome = self.solve.as_mut()?.poll()?;
        self.solve = None;
        match outcome {
            Err(why) => self.fail(&why),
            Ok(results) if self.search.is_running() => {
                if let Err(why) = self.search.record(results) {
                    self.fail(&why);
                }
            }
            Ok(results) => self.optimiser.record(results),
        }
        self.run_next(on_progress);
        if self.is_running() {
            return None;
        }
        let is_unchanged = self.searched.take().is_some_and(|searched| searched == *design);
        Some(self.search.best().filter(|_| is_unchanged)?.config.clone())
    }

    fn run_next(&mut self, on_progress: impl Fn() + Clone + Send + 'static) {
        let optimised = || {
            let via = self.optimiser.next_config()?.clone();
            Some(Via25dConfig { via, ..self.optimised.clone() })
        };
        let next = self.search.next_config().or_else(optimised);
        if let Some(config) = next {
            match config.start(on_progress) {
                Ok(solve) => self.solve = Some(solve),
                Err(why) => self.fail(&why),
            }
        }
        if !self.is_running() {
            self.session = None;
        }
    }

    fn fail(&mut self, why: &str) {
        if self.search.is_running() {
            self.search.fail(why.to_owned());
        }
        self.optimiser.fail(why);
    }

    /// Ends what is running for good, and keeps its runs.
    pub fn cancel(&mut self) {
        self.search.stop();
        self.optimiser.stop();
        (self.solve, self.searched, self.session) = (None, None, None);
    }

    /// What is running, for a progress bar.
    pub fn progress_label(&self) -> Option<String> {
        search_label(self.search.run_count()).or_else(|| self.optimiser.progress_label())
    }

    /// The saved run that was picked to look at, and its name.
    pub fn inspected(&self) -> Option<(String, &Via25dResults)> {
        let optimised = self.optimiser.inspected.zip(self.optimiser.inspected_point());
        if let Some((i, point)) = optimised {
            return Some((format!("2.5D optimiser run {}", i + 1), &point.results));
        }
        let (i, point) = self.search.inspected()?;
        Some((format!("2.5D search run {}", i + 1), &point.results))
    }
}

/// In 3D, on the simulation of the 3D Workbench.
pub struct Searches3d {
    pub search: SearchPanel<ViaConfig>,
    pub optimiser: OptimiserRuns<ViaResults>,
    /// The design that the search started from.
    searched: Option<ViaConfig>,
}

impl Searches3d {
    pub fn new(design: &ViaConfig) -> Self {
        Self { search: SearchPanel::new(design), optimiser: OptimiserRuns::default(), searched: None }
    }

    pub fn is_running(&self) -> bool {
        self.search.is_running() || self.optimiser.is_running()
    }

    pub fn start_search(&mut self, driver: &mut FdtdDriver, design: &ViaConfig) {
        self.cancel(driver);
        if self.search.start(design).is_ok() {
            self.searched = Some(design.clone());
            driver.begin_job("Search");
            self.run_next(driver);
        }
    }

    pub fn start_optimiser(&mut self, driver: &mut FdtdDriver, design: &ViaConfig, spec: ViaOptimiseSpec) {
        self.cancel(driver);
        let original = driver.results_of(design).cloned();
        // The page draws all the time while it runs in 3D, so it needs no call to do so
        self.optimiser.start(design, spec, original, || ());
        if self.optimiser.is_running() {
            driver.begin_job("Preparing the optimiser");
        }
    }

    /// See [`Searches25d::advance`].
    pub fn advance(&mut self, driver: &mut FdtdDriver, design: &ViaConfig) -> Option<ViaConfig> {
        if !self.is_running() {
            return None;
        }
        if !driver.has_job() {
            // Reset in the workbench ended it
            self.stop();
            return None;
        }
        if self.optimiser.poll_start() {
            self.run_next(driver);
        }
        if let Some(outcome) = driver.take_job_results() {
            match outcome {
                Err(why) => self.fail(&why),
                Ok(results) if self.search.is_running() => {
                    if let Err(why) = self.search.record_adjusted(driver.live_design().clone(), results) {
                        self.fail(&why);
                    }
                }
                Ok(results) => self.optimiser.record(results),
            }
            self.run_next(driver);
        }
        if self.is_running() {
            return None;
        }
        driver.end_job();
        let is_unchanged = self.searched.take().is_some_and(|searched| searched == *design);
        Some(self.search.best().filter(|_| is_unchanged)?.config.clone())
    }

    fn run_next(&mut self, driver: &mut FdtdDriver) {
        let next = self.search.next_config().or_else(|| self.optimiser.next_config().cloned());
        let label = search_label(self.search.run_count()).or_else(|| self.optimiser.progress_label());
        if let (Some(config), Some(label)) = (next, label) {
            driver.run_in_job(&config, label);
        }
    }

    fn fail(&mut self, why: &str) {
        if self.search.is_running() {
            self.search.fail(why.to_owned());
        }
        self.optimiser.fail(why);
    }

    fn stop(&mut self) {
        self.search.stop();
        self.optimiser.stop();
        self.searched = None;
    }

    /// Ends what is running for good, and keeps its runs.
    pub fn cancel(&mut self, driver: &mut FdtdDriver) {
        self.stop();
        driver.end_job();
    }

    /// See [`Searches25d::inspected`].
    pub fn inspected(&self) -> Option<(String, &ViaConfig, &ViaResults)> {
        let optimised = self.optimiser.inspected.zip(self.optimiser.inspected_point());
        if let Some((i, point)) = optimised {
            return Some((format!("3D optimiser run {}", i + 1), &point.config, &point.results));
        }
        let (i, point) = self.search.inspected()?;
        Some((format!("3D search run {}", i + 1), &point.config, &point.results))
    }

    /// The saved run of exactly `design`, and its name.
    pub fn run_of(&self, design: &ViaConfig) -> Option<(String, &ViaResults)> {
        if let Some((i, point)) = self.optimiser.run_of(design) {
            return Some((format!("run {} of the optimiser", i + 1), &point.results));
        }
        let i = self.search.points().iter().position(|point| point.config == *design)?;
        Some((format!("run {} of the search", i + 1), &self.search.points()[i].results))
    }
}

fn search_label(run_count: Option<(usize, usize)>) -> Option<String> {
    run_count.map(|(run, most)| format!("Search {run}/{most}"))
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use via_design::{ViaPreset, ViaSearchParam, ViaSearchTarget, ViaSolver};

    use super::*;

    fn run(searches: &mut Searches25d, design: &Via25dConfig) -> Option<Via25dConfig> {
        let started = Instant::now();
        loop {
            assert!(started.elapsed() < Duration::from_secs(60), "{:?}", searches.progress_label());
            let found = searches.advance(design, || ());
            if !searches.is_running() {
                return found;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Looks for the antipad with a highest impedance of `ohms`.
    fn search_antipad(searches: &mut Searches25d, design: &Via25dConfig, ohms: f64) {
        searches.search.select_param(ViaSearchParam::AntipadDiameter, design);
        searches.search.form.target = ViaSearchTarget::TdrMaxZ;
        searches.search.form.target_value = ohms;
        searches.start_search(design, || ());
        assert!(searches.is_running() && searches.progress_label().unwrap().starts_with("Search 1/"));
    }

    #[test]
    fn a_search_gives_its_best_design_unless_the_design_was_edited_meanwhile() {
        let design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut searches = Searches25d::new(&design);
        search_antipad(&mut searches, &design, 59.0);
        let found = run(&mut searches, &design).expect("the best design");
        let best = searches.search.best().unwrap();
        assert_eq!(found, best.config);
        assert!(best.target_error.abs() <= searches.search.form.tolerance, "{}", best.target_error);
        assert!(searches.inspected().unwrap().0.starts_with("2.5D search run "));

        search_antipad(&mut searches, &design, 58.0);
        let mut edited = design.clone();
        edited.via.drill_diameter_m *= 1.1;
        assert_eq!(run(&mut searches, &edited), None);
        assert!(!searches.search.points().is_empty(), "its runs are kept");
    }

    #[test]
    fn the_optimiser_of_25d_improves_the_design_and_can_be_cancelled() {
        let design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut searches = Searches25d::new(&design);
        let spec = ViaOptimiseSpec::default_for(ViaSolver::Cuts25d, &design.via);
        searches.start_optimiser(&design, spec.clone(), || ());
        assert_eq!(run(&mut searches, &design), None, "its result waits to be applied");
        let points = searches.optimiser.points();
        let best = searches.optimiser.engine().unwrap().best().unwrap();
        assert!(best.metrics.score_ohms < points[0].metrics.score_ohms, "{}", best.metrics.score_ohms);
        assert_eq!(searches.inspected().unwrap().1.config, best.results.config);

        searches.start_optimiser(&design, spec, || ());
        assert!(searches.is_running());
        searches.cancel();
        assert!(!searches.is_running() && searches.advance(&design, || ()).is_none());
    }

    #[test]
    fn a_design_that_cannot_be_solved_ends_the_search_with_a_reason() {
        let mut design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut searches = Searches25d::new(&design);
        design.via.antipad_diameter_m = 1.0;
        searches.start_search(&design, || ());
        let spec = ViaOptimiseSpec::default_for(ViaSolver::Cuts25d, &design.via);
        searches.start_optimiser(&design, spec, || ());
        assert!(!searches.is_running() && searches.solve.is_none());
    }
}
