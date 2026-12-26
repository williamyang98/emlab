//! A study that varies one dimension of a design until its results reach a target.
//!
//! It proposes a config and takes in the results. Running the design is left to the caller, so the
//! same search works in a test, in a script and in a window that draws between runs:
//!
//! ```text
//! let mut search = ParamSearch::new(&config, spec)?;
//! while let Some(config) = search.next_config() {
//!     let results = run_sync(&config)?;
//!     search.record(config, results)?;
//! }
//! let best = search.best();
//! ```

use std::fmt::Debug;

use crate::search::{DomainSpace, FrequencyEval, Monotonicity, SearchStatus, WeightedBinarySearch};

/// What a design's config says about itself so that [`ParamSearch`] can vary it.
pub trait SearchDesign: Clone {
    /// A dimension or material constant of the config.
    type Param: Copy + Debug + PartialEq;
    /// A number to read from the results.
    type Target: Copy + Debug + PartialEq;
    /// What one run gives.
    type Results: Clone + Debug;

    /// Length below which a change of a dimension no longer matters to this design's solver.
    const MIN_LENGTH_STEP_M: f64;
    /// How many runs [`SearchSpec::new`] allows.
    const MAX_RUNS: usize;

    /// `None` if the config has no such parameter.
    fn param_value(&self, param: Self::Param) -> Option<f64>;

    /// Does nothing if the config has no such parameter.
    fn set_param(&mut self, param: Self::Param, value: f64);

    /// Lengths are searched on a logarithmic scale and the rest, such as permittivities, on a
    /// linear one.
    fn is_length(param: Self::Param) -> bool;

    /// [`Self::MIN_LENGTH_STEP_M`] for `param`, if one matters less than the others.
    fn min_length_step_m(_param: Self::Param) -> f64 {
        Self::MIN_LENGTH_STEP_M
    }

    /// Range in which the rest of the config leaves room for the parameter.
    fn param_bounds(&self, param: Self::Param) -> (f64, f64);

    /// Whether the target rises or falls with the parameter.
    fn param_trend(&self, param: Self::Param, target: Self::Target) -> Monotonicity;

    /// Reads the target from a run, or gives `None` if the run doesn't have it. `freq` says how to
    /// reduce a curve over frequency to one number. A solver without frequencies ignores it.
    fn measure(
        target: Self::Target,
        results: &Self::Results,
        freq: Option<FrequencyEval>,
    ) -> Option<f64>;

    /// The target according to a quick formula, or `None` if there is none that depends on `param`.
    /// The search then starts close to the answer.
    fn estimate(&self, _param: Self::Param, _target: Self::Target) -> Option<f64> {
        None
    }
}

/// What to vary, and what to reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchSpec<P, T> {
    pub param: P,
    pub target: T,
    pub target_value: f64,
    /// Largest accepted distance from `target_value`.
    pub tolerance: f64,
    pub bounds: (f64, f64),
    pub trend: Monotonicity,
    /// See [`SearchDesign::measure`].
    pub freq: Option<FrequencyEval>,
    pub max_runs: usize,
    /// The search ends once the answer is known this closely, even if no run was within
    /// `tolerance`.
    pub min_param_step: f64,
}

/// The [`SearchSpec`] of a design.
pub type SpecOf<D> = SearchSpec<<D as SearchDesign>::Param, <D as SearchDesign>::Target>;

impl<P: Copy, T: Copy> SearchSpec<P, T> {
    /// A search with the range, direction and number of runs that `config` suggests.
    pub fn new<D>(config: &D, param: P, target: T, target_value: f64, tolerance: f64) -> Self
    where
        D: SearchDesign<Param = P, Target = T>,
    {
        Self {
            param,
            target,
            target_value,
            tolerance,
            bounds: config.param_bounds(param),
            trend: config.param_trend(param, target),
            freq: None,
            max_runs: D::MAX_RUNS,
            min_param_step: if D::is_length(param) {
                D::min_length_step_m(param)
            } else {
                1e-3
            },
        }
    }
}

/// Where a design's formula reaches the target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchEstimate {
    pub param_value: f64,
    /// The formula's value there. It differs from the target if that is out of reach.
    pub target_value: f64,
    /// Change of the target per unit of the parameter.
    pub slope: Option<f64>,
}

impl SearchEstimate {
    /// Searches the formula alone, without running the design. `None` if it has no formula for this.
    pub fn solve<D: SearchDesign>(config: &D, spec: &SpecOf<D>) -> Option<Self> {
        let mut probe = config.clone();
        let mut eval = |x: f64| {
            probe.set_param(spec.param, x);
            probe.estimate(spec.param, spec.target)
        };

        let start = config.param_value(spec.param)?;
        eval(start)?;
        let mut search = WeightedBinarySearch::new(
            spec.bounds,
            spec.target_value,
            (spec.tolerance * 0.05).max(1e-4),
            (spec.bounds.1 - spec.bounds.0) * 1e-6,
            64,
            spec.trend,
            domain_space::<D>(spec.param),
            Some(start),
            None,
        )
        .ok()?;
        let mut tried = Vec::new();
        while let Some(x) = search.next_candidate() {
            let y = eval(x)?;
            tried.push((x, y));
            search.record(x, y);
        }
        let (param_value, target_value) = tried[search.status().best_index()?];

        let dx = (param_value.abs() * 0.02).max(1e-6);
        let lo = (param_value - dx).max(spec.bounds.0);
        let hi = (param_value + dx).min(spec.bounds.1);
        let slope = (hi > lo)
            .then(|| Some((eval(hi)? - eval(lo)?) / (hi - lo)))
            .flatten();
        Some(Self {
            param_value,
            target_value,
            slope,
        })
    }
}

/// One run of a [`ParamSearch`], with everything needed to look at it again later.
#[derive(Clone, Debug)]
pub struct SearchPoint<D: SearchDesign> {
    pub config: D,
    pub results: D::Results,
    pub param_value: f64,
    pub measured_value: f64,
    /// `measured_value` minus the target.
    pub target_error: f64,
    /// Range that still held the answer after this run.
    pub bracket: (f64, f64),
}

/// A search in progress, or finished. See the [module](self) for how to drive it.
#[derive(Clone, Debug)]
pub struct ParamSearch<D: SearchDesign> {
    base: D,
    spec: SpecOf<D>,
    engine: WeightedBinarySearch,
    estimate: Option<SearchEstimate>,
    points: Vec<SearchPoint<D>>,
    /// Set when the search ended for a reason that the engine doesn't know of.
    ended: Option<SearchStatus>,
}

impl<D: SearchDesign> ParamSearch<D> {
    /// Starts at the answer of the design's formula, or at the value in `base` if there is none.
    pub fn new(base: &D, spec: SpecOf<D>) -> Result<Self, String> {
        let start = base
            .param_value(spec.param)
            .ok_or_else(|| format!("this design has no {:?}", spec.param))?;
        let estimate = SearchEstimate::solve(base, &spec);
        let engine = WeightedBinarySearch::new(
            spec.bounds,
            spec.target_value,
            spec.tolerance,
            spec.min_param_step,
            spec.max_runs,
            spec.trend,
            domain_space::<D>(spec.param),
            Some(estimate.map_or(start, |e| e.param_value)),
            estimate.and_then(|e| e.slope),
        )?;
        Ok(Self {
            base: base.clone(),
            spec,
            engine,
            estimate,
            points: Vec::new(),
            ended: None,
        })
    }

    pub fn spec(&self) -> &SpecOf<D> {
        &self.spec
    }

    pub fn estimate(&self) -> Option<&SearchEstimate> {
        self.estimate.as_ref()
    }

    /// The formula's `[param, target]` over the whole range, to compare with the runs. Empty without
    /// a formula.
    pub fn estimate_curve(&self, intervals: usize) -> Vec<[f64; 2]> {
        let (lo, hi) = self.spec.bounds;
        let mut probe = self.base.clone();
        (0..=intervals)
            .filter_map(|i| {
                let x = lo + i as f64 / intervals as f64 * (hi - lo);
                probe.set_param(self.spec.param, x);
                let y = probe.estimate(self.spec.param, self.spec.target)?;
                y.is_finite().then_some([x, y])
            })
            .collect()
    }

    pub fn status(&self) -> &SearchStatus {
        self.ended.as_ref().unwrap_or_else(|| self.engine.status())
    }

    pub fn is_running(&self) -> bool {
        !self.status().is_finished()
    }

    /// Value of the parameter in [`Self::next_config`].
    pub fn next_param(&self) -> Option<f64> {
        if self.is_running() {
            self.engine.next_candidate()
        } else {
            None
        }
    }

    /// The config to run next, or `None` once the search has ended. It stays the same until
    /// [`Self::record`] is called.
    pub fn next_config(&self) -> Option<D> {
        let mut config = self.base.clone();
        config.set_param(self.spec.param, self.next_param()?);
        Some(config)
    }

    /// Takes in the results of [`Self::next_config`]. `config` is what was run, in case the caller
    /// adjusted something else in it, such as the size of the domain.
    ///
    /// Results without the target end the search with an error.
    pub fn record(&mut self, config: D, results: D::Results) -> Result<&SearchStatus, String> {
        let param_value = self.next_param().ok_or("the search has already ended")?;
        let Some(measured_value) = D::measure(self.spec.target, &results, self.spec.freq) else {
            let message = format!("the results have no {:?}", self.spec.target);
            self.fail(message.clone());
            return Err(message);
        };
        self.engine.record(param_value, measured_value);
        self.points.push(SearchPoint {
            config,
            results,
            param_value,
            measured_value,
            target_error: measured_value - self.spec.target_value,
            bracket: self.engine.current_bracket(),
        });
        Ok(self.status())
    }

    /// Every run so far, in order.
    pub fn points(&self) -> &[SearchPoint<D>] {
        &self.points
    }

    /// Index of the run closest to the target, once the search has ended.
    pub fn best_index(&self) -> Option<usize> {
        self.status().best_index()
    }

    /// The run closest to the target, once the search has ended.
    pub fn best(&self) -> Option<&SearchPoint<D>> {
        self.points.get(self.best_index()?)
    }

    /// Ends the search early. Has no effect on one that has ended.
    pub fn stop(&mut self) {
        if self.is_running() {
            let best_index = self.engine.best_eval_index();
            self.ended = Some(SearchStatus::Stopped { best_index });
        }
    }

    /// Ends the search because a config could not be run. Has no effect on one that has ended.
    pub fn fail(&mut self, message: String) {
        if self.is_running() {
            self.ended = Some(SearchStatus::Failed(message));
        }
    }
}

fn domain_space<D: SearchDesign>(param: D::Param) -> DomainSpace {
    if D::is_length(param) {
        DomainSpace::Log
    } else {
        DomainSpace::Linear
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trace whose impedance falls with its width. The formula reads 1 % low.
    #[derive(Clone, Debug, PartialEq)]
    struct Trace {
        width_m: f64,
        has_formula: bool,
    }

    impl Trace {
        fn run(&self) -> f64 {
            37.0 * (6.0e-3 / self.width_m).ln()
        }
    }

    impl SearchDesign for Trace {
        type Param = ();
        type Target = &'static str;
        type Results = f64;
        const MIN_LENGTH_STEP_M: f64 = 1e-6;
        const MAX_RUNS: usize = 10;

        fn param_value(&self, _: ()) -> Option<f64> {
            Some(self.width_m)
        }
        fn set_param(&mut self, _: (), value: f64) {
            self.width_m = value;
        }
        fn is_length(_: ()) -> bool {
            true
        }
        fn param_bounds(&self, _: ()) -> (f64, f64) {
            (0.2e-3, 4e-3)
        }
        fn param_trend(&self, _: (), _: &'static str) -> Monotonicity {
            Monotonicity::Decreasing
        }
        fn measure(target: &'static str, z0: &f64, _: Option<FrequencyEval>) -> Option<f64> {
            (target == "z0").then_some(*z0)
        }
        fn estimate(&self, _: (), _: &'static str) -> Option<f64> {
            self.has_formula.then(|| 0.99 * self.run())
        }
    }

    fn search(has_formula: bool, target: &'static str) -> ParamSearch<Trace> {
        let base = Trace {
            width_m: 3e-3,
            has_formula,
        };
        ParamSearch::new(&base, SearchSpec::new(&base, (), target, 50.0, 0.1)).unwrap()
    }

    fn finish(search: &mut ParamSearch<Trace>) {
        while let Some(config) = search.next_config() {
            let z0 = config.run();
            search.record(config, z0).unwrap();
        }
    }

    #[test]
    fn it_reaches_the_target_and_keeps_every_run() {
        let mut plain = search(false, "z0");
        assert_eq!(
            plain.next_param(),
            Some(3e-3),
            "starts at the config's own value"
        );
        assert!(plain.best().is_none());
        finish(&mut plain);
        assert!(matches!(plain.status(), SearchStatus::Converged { .. }));
        let best = plain.best().unwrap();
        assert!(best.target_error.abs() <= 0.1);
        assert_eq!(best.config.run(), best.results);
        assert_eq!(best.config.width_m, best.param_value);
        assert!(plain.estimate().is_none() && plain.estimate_curve(8).is_empty());
    }

    #[test]
    fn a_formula_gives_a_head_start() {
        let (mut plain, mut warm) = (search(false, "z0"), search(true, "z0"));
        let estimate = *warm.estimate().unwrap();
        assert_eq!(warm.next_param(), Some(estimate.param_value));
        assert!((estimate.target_value - 50.0).abs() < 0.01);
        assert!(estimate.slope.unwrap() < 0.0);
        assert_eq!(warm.estimate_curve(8).len(), 9);
        finish(&mut plain);
        finish(&mut warm);
        let first_error = |s: &ParamSearch<Trace>| s.points()[0].target_error.abs();
        assert!(first_error(&warm) < 0.1 * first_error(&plain));
        assert!(warm.points().len() <= plain.points().len());
    }

    #[test]
    fn it_can_be_stopped_or_fail() {
        let mut stopped = search(false, "z0");
        let config = stopped.next_config().unwrap();
        let z0 = config.run();
        stopped.record(config.clone(), z0).unwrap();
        stopped.stop();
        assert_eq!(
            stopped.status(),
            &SearchStatus::Stopped {
                best_index: Some(0)
            }
        );
        assert!(stopped.next_config().is_none());
        assert!(stopped.record(config.clone(), z0).is_err());
        stopped.fail("too late".to_owned());
        assert!(stopped.best().is_some(), "the first reason counts");

        let mut missing = search(false, "delay");
        assert!(missing.record(config, z0).unwrap_err().contains("delay"));
        assert!(matches!(missing.status(), SearchStatus::Failed(_)));
    }
}
