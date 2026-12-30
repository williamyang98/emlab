//! Finds one size for a target, always in 2D. Draws nothing.

use electrostatic_2d::RunningSolve2d;
use gpu_common::profiler::{ProfileSession, session};
use line_design::LineConfig;
use rf_math::{LineParam, LineTarget, ParamSearch, SearchSpec, SearchStatus};
use transmission_line_2d::{Line2d, LineResults2d};

/// What to change, and what to reach with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    pub param: LineParam,
    pub target: LineTarget,
    pub value: f64,
}

impl Goal {
    /// How close is close enough.
    fn tolerance(&self) -> f64 {
        match self.target {
            LineTarget::CouplingK => 0.002,
            LineTarget::EpsEff => 0.01,
            _ => 0.1,
        }
    }
}

struct Running {
    /// The design that the search started from.
    design: LineConfig,
    goal: Goal,
    search: ParamSearch<Line2d>,
    solve: RunningSolve2d<LineResults2d>,
    /// For the profiler, for as long as the search runs.
    _session: ProfileSession,
}

/// How a search ended.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub goal: Goal,
    /// The size before.
    pub from: f64,
    /// The size that comes closest, and what 2D gives for it.
    pub found: Result<(f64, f64), String>,
    /// Even the last size of the range doesn't get to the target.
    pub is_out_of_range: bool,
    /// The design with that size.
    design: LineConfig,
}

impl Outcome {
    pub fn is_reached(&self) -> bool {
        self.found.as_ref().is_ok_and(|(_, value)| (value - self.goal.value).abs() <= self.goal.tolerance())
    }
}

#[derive(Default)]
pub struct SizeSearch {
    running: Option<Running>,
    outcome: Option<Outcome>,
}

impl SizeSearch {
    /// Starts to look for the size, in place of any search before. `on_progress` is called when there is something for
    /// [`Self::advance`].
    pub fn start(&mut self, design: &LineConfig, goal: Goal, on_progress: impl Fn() + Clone + Send + 'static) {
        self.outcome = None;
        let base = Line2d(design.clone());
        let spec = SearchSpec::new(&base, goal.param, goal.target, goal.value, goal.tolerance());
        let started = ParamSearch::new(&base, spec).and_then(|search| {
            let first = search.next_config().ok_or("there is nothing to search")?;
            Ok(Running {
                design: design.clone(),
                goal,
                search,
                solve: first.prepare()?.start(on_progress),
                _session: session(format!("Find {} in 2D", design.param_symbol(goal.param))),
            })
        });
        match started {
            Ok(running) => self.running = Some(running),
            Err(why) => self.fail(design, goal, why),
        }
    }

    fn fail(&mut self, design: &LineConfig, goal: Goal, why: String) {
        self.running = None;
        let from = design.param_value(goal.param).unwrap_or(0.0);
        self.outcome = Some(Outcome { goal, from, found: Err(why), is_out_of_range: false, design: design.clone() });
    }

    /// Takes in what was solved. Gives the design with the size that was found, once. An edit of `design` meanwhile
    /// ends the search, as it would be for another line.
    pub fn advance(
        &mut self,
        design: &LineConfig,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) -> Option<LineConfig> {
        if self.outcome.as_ref().is_some_and(|outcome| !outcome.design.is_same_in_2d(design)) {
            self.outcome = None;
        }
        let running = self.running.as_mut()?;
        if !running.design.is_same_in_2d(design) {
            self.running = None;
            return None;
        }
        let solved = running.solve.poll()?;
        let goal = running.goal;
        let next = solved.and_then(|results| {
            let config = running.search.next_config().ok_or("the search has ended")?;
            running.search.record(config, results)?;
            match running.search.next_config() {
                Some(config) => Ok(Some(config.prepare()?.start(on_progress))),
                None => Ok(None),
            }
        });
        match next {
            Err(why) => {
                self.fail(design, goal, why);
                None
            }
            Ok(Some(solve)) => {
                running.solve = solve;
                None
            }
            Ok(None) => {
                let best = running.search.best().map(|best| (best.param_value, best.measured_value));
                let why = match running.search.status() {
                    SearchStatus::Failed(why) => why.clone(),
                    _ => "nothing was found".to_owned(),
                };
                let Some((size, value)) = best else {
                    self.fail(design, goal, why);
                    return None;
                };
                let from = design.param_value(goal.param).unwrap_or(size);
                let is_out_of_range = matches!(running.search.status(), SearchStatus::OutOfBounds { .. });
                // Of the design as it is now, as what only 3D uses can have changed
                let mut design = design.clone();
                design.set_param(goal.param, size);
                let found = Ok((size, value));
                self.outcome = Some(Outcome { goal, from, found, is_out_of_range, design: design.clone() });
                self.running = None;
                Some(design)
            }
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.is_some()
    }

    /// The size that is being looked for.
    pub fn searched(&self) -> Option<LineParam> {
        self.running.as_ref().map(|running| running.goal.param)
    }

    /// How the last search ended, until the design is edited.
    pub fn outcome(&self) -> Option<&Outcome> {
        self.outcome.as_ref()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use line_design::{LinePreset, PlaneHatch};

    use super::*;

    fn finish(search: &mut SizeSearch, design: &LineConfig) -> Option<LineConfig> {
        while search.is_running() {
            if let Some(found) = search.advance(design, || ()) {
                return Some(found);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        None
    }

    #[test]
    fn it_finds_the_width_and_says_what_it_was() {
        let line = LineConfig::from_preset(LinePreset::MicrostripSingle);
        let mut search = SizeSearch::default();
        let goal = Goal { param: LineParam::TraceWidth, target: LineTarget::Z0, value: 60.0 };
        search.start(&line, goal, || ());
        assert_eq!(search.searched(), Some(LineParam::TraceWidth));
        let found = finish(&mut search, &line).expect("a width");
        let outcome = search.outcome().unwrap();
        assert!(outcome.is_reached() && outcome.from == line.trace_bottom_width_m(), "{outcome:?}");
        assert!(found.trace_bottom_width_m() < outcome.from, "a narrower trace has more impedance");
        let z0 = Line2d(found.clone()).solve().unwrap().modes().single.unwrap().z0_ohms;
        assert!((z0 - 60.0).abs() < 0.1, "{z0}");

        // It stays until the next edit. What only 3D uses isn't one
        let mut other = found.clone();
        other.settings_3d.resolution_m *= 2.0;
        search.advance(&other, || ());
        assert!(search.outcome().is_some());
        search.advance(&line, || ());
        assert!(search.outcome().is_none());
    }

    /// The two planes are changed together, and the pair stays over the middle of the openings.
    #[test]
    fn it_finds_the_bars_and_gaps_of_hatched_planes() {
        let hatch = PlaneHatch::default();
        let mut line = LineConfig::from_preset(LinePreset::StriplineDifferential);
        line.hatch_below = Some(PlaneHatch { shift_m: hatch.symmetric_shift_m(), ..hatch });
        line.hatch_above = Some(hatch);
        let z_diff = |line: &LineConfig| Line2d(line.clone()).solve().unwrap().modes().differential().unwrap().z0_ohms;
        let own = z_diff(&line);
        for (param, change, is_wider) in
            [(LineParam::HatchGap, 0.5, true), (LineParam::HatchGap, 1.5, true), (LineParam::HatchBar, 0.3, false)]
        {
            let mut search = SizeSearch::default();
            search.start(&line, Goal { param, target: LineTarget::ZDiff, value: own + change }, || ());
            let found = finish(&mut search, &line).expect("a size");
            let outcome = search.outcome().unwrap();
            assert!(!outcome.is_out_of_range, "{outcome:?}");
            assert_eq!(found.param_value(param).unwrap() > outcome.from, is_wider, "{outcome:?}");
            // The impedance jumps by up to 0.4 % where a hatch of another size gets other cells
            assert!((z_diff(&found) - own - change).abs() < 0.3, "{outcome:?}");
            let [below, above] = [found.hatch_below.unwrap(), found.hatch_above.unwrap()];
            assert_eq!((below.bar_m, below.gap_m, above.shift_m), (above.bar_m, above.gap_m, 0.0));
            assert!((below.shift_m - below.symmetric_shift_m()).abs() < 1e-12, "over the openings");
        }
    }

    #[test]
    fn it_says_when_the_target_is_out_of_reach_and_ends_with_an_edit() {
        let line = LineConfig::from_preset(LinePreset::MicrostripSingle);
        let mut search = SizeSearch::default();
        let goal = Goal { param: LineParam::TraceWidth, target: LineTarget::Z0, value: 400.0 };
        search.start(&line, goal, || ());
        finish(&mut search, &line);
        let outcome = search.outcome().unwrap();
        assert!(!outcome.is_reached() && outcome.is_out_of_range && outcome.found.is_ok(), "{outcome:?}");

        search.start(&line, Goal { param: LineParam::PairGap, ..goal }, || ());
        assert!(!search.is_running() && search.outcome().unwrap().found.is_err(), "it has no pair");

        search.start(&line, goal, || ());
        let mut edited = line.clone();
        edited.set_param(LineParam::TraceWidth, 1e-3);
        assert!(search.advance(&edited, || ()).is_none() && !search.is_running());
    }
}
