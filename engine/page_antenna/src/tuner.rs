//! Changes the length of the antenna until it resonates at the target, in the 3D of the page. Draws nothing.

use antenna_3d::{AntennaConfig, AntennaTuning};
use rf_math::SearchStatus;
use visualiser_ui::driver::SimSource as _;

use crate::{
    design::{AntennaDesign, AntennaKind, tuned_symbol},
    fdtd::FdtdDriver,
};

struct Running {
    /// The antenna that it started from.
    first: AntennaConfig,
    search: AntennaTuning,
}

/// The length that came closest to the target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub from_m: f64,
    pub to_m: f64,
    pub resonance_hz: f64,
    pub runs: usize,
    pub is_reached: bool,
    /// Even the last length that is possible doesn't get to the target.
    pub is_out_of_reach: bool,
}

/// How a tuning ended.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub found: Result<Found, String>,
    /// The antenna as it was left.
    pub config: AntennaConfig,
}

#[derive(Default)]
pub struct Tuner {
    running: Option<Running>,
    outcome: Option<Outcome>,
}

impl Tuner {
    /// Starts to tune `first`, in place of what `driver` is doing. Results that it already has aren't simulated again.
    pub fn start(&mut self, driver: &mut FdtdDriver, first: AntennaConfig) {
        self.outcome = None;
        match first.tuning() {
            Ok(search) => {
                driver.begin_job("Tuning");
                let mut running = Running { first, search };
                running.run_next(driver);
                self.running = Some(running);
            }
            Err(why) => self.outcome = Some(Outcome { found: Err(why), config: first }),
        }
    }

    /// Takes the results of a run, and starts the next one. Gives the tuned antenna, once. An edit in `design` of the
    /// antenna that is tuned ends it, also while another kind is shown. Call it once a frame.
    pub fn advance(&mut self, driver: &mut FdtdDriver, design: &AntennaDesign) -> Option<AntennaConfig> {
        let is_unchanged = |config: &AntennaConfig| design.single_of(AntennaKind::of(config)).as_ref() == Some(config);
        if self.outcome.as_ref().is_some_and(|outcome| !is_unchanged(&outcome.config)) {
            self.outcome = None;
        }
        let running = self.running.as_mut()?;
        if !driver.has_job() {
            // It was cancelled
            self.running = None;
            return None;
        }
        if !is_unchanged(&running.first) {
            self.running = None;
            driver.reset();
            return None;
        }
        if let Some(results) = driver.take_job_results() {
            running.record(driver, results);
            running.run_next(driver);
        }
        if running.search.is_running() {
            return None;
        }
        driver.end_job();
        let Running { first, search } = self.running.take()?;
        let (Some(best), None) = (search.best(), failure(&search)) else {
            let why = failure(&search).unwrap_or("there are no results").to_owned();
            self.outcome = Some(Outcome { found: Err(why), config: first });
            return None;
        };
        // The newest results are those of the design
        driver.keep(&best.config, &best.results);
        let found = Found {
            from_m: first.length_m()?,
            to_m: best.param_value,
            resonance_hz: best.measured_value,
            runs: search.points().len(),
            is_reached: best.target_error.abs() <= search.spec().tolerance,
            is_out_of_reach: matches!(search.status(), SearchStatus::OutOfBounds { .. }),
        };
        self.outcome = Some(Outcome { found: Ok(found), config: best.config.clone() });
        Some(best.config.clone())
    }

    pub fn is_running(&self) -> bool {
        self.running.is_some()
    }

    /// How the last one ended, until the antenna is edited.
    pub fn outcome(&self) -> Option<&Outcome> {
        self.outcome.as_ref()
    }
}

impl Running {
    fn run_next(&mut self, driver: &mut FdtdDriver) {
        while let Some(next) = self.search.next_config() {
            let Some(known) = driver.results_of(&next).cloned() else {
                let length = next.length_m().unwrap_or_default() * 1e3;
                let (run, symbol) = (self.search.points().len() + 1, tuned_symbol(&next));
                let label = format!("Tuning, run {run}: {symbol} {length:.2} mm");
                driver.run_in_job(&next, label);
                return;
            };
            self.record(driver, Ok(known));
        }
    }

    fn record(&mut self, driver: &mut FdtdDriver, results: Result<antenna_3d::AntennaResults, String>) {
        let Some(config) = self.search.next_config() else { return };
        match results {
            Ok(results) => {
                driver.keep(&config, &results);
                // Without a resonance, the search has ended and says why
                let _ = self.search.record(config, results);
            }
            Err(why) => self.search.fail(why),
        }
    }
}

fn failure(search: &AntennaTuning) -> Option<&str> {
    match search.status() {
        SearchStatus::Failed(why) => Some(why),
        _ => None,
    }
}
