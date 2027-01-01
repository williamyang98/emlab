//! Feed trace widths and impedances from the [`transmission_line_2d`] solver.
//!
//! Each feed is solved as the 2D cross-section of its own line: the via's stackup, the feed's
//! signal layer, one trace or the pair, and the ground pour as grounded coplanar copper when that
//! layer is poured (the fence and return vias hold it at ground). That covers what the textbook
//! formulas don't: offset striplines between unequal dielectrics, coupled striplines, and coplanar
//! ground.
//!
//! A solve takes from a fraction of a second to a few seconds, so results are kept, keyed by the
//! cross-section and the width or target, in a cache shared by every thread. Anything that only
//! draws or checks the design uses the solved width when there is one and the formula until then
//! ([`ViaConfig::trace_width_at`]). [`ViaConfig::build`] solves first, so a simulation always gets
//! the solved width. [`FeedSizing`] runs a solve in the background, as a `SolveFeed` job.
//!
//! The cache is emptied when it is full, which can be at any time. So something with several steps that need the same
//! width takes it along as [`KnownFeeds`], or a later step would silently use the formula's.

use std::cell::RefCell;

use job_pool::{Job, JobContext, JobError, JobHandle, Priority, submit_with};
use pcb_stackup::CopperContent;
use rf_math::{LineParam, LineTarget, ParamSearch, SearchSpec, SearchStatus};
use serde::{Deserialize, Serialize};
use transmission_line_2d::{CoplanarGuard, Line2d, LineConfig, LineResults2d, LineTopology, Settings2d};

use crate::{
    config::{FeedEnd, TraceWidth, ViaConfig},
    kept::Kept,
};

/// Impedance tolerance of a width solve (ohms).
pub const FEED_WIDTH_TOLERANCE_OHMS: f64 = 0.25;

/// A feed line from the 2D solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedSolution {
    /// Trace width (metres): solved for the target, or as set.
    pub width_m: f64,
    /// `Z0`, or `Z_diff` for a pair (ohms).
    pub z_ohms: f64,
    /// Effective permittivity (of the odd mode for a pair).
    pub eps_eff: f64,
    /// Of the line as a whole. Lower than that of the board where a part of the field is in the air.
    pub loss_tangent: f64,
    /// Its resistance per metre for each ohm that a square of its copper has, see [`electrostatic_2d::TemResults2d::squares_per_m`].
    pub squares_per_m: f64,
}

impl FeedSolution {
    fn from_results(width_m: f64, results: &LineResults2d) -> Result<Self, String> {
        let modes = results.modes();
        let mode = modes
            .single
            .or_else(|| modes.differential())
            .ok_or("the 2D solve gave no line mode")?;
        Ok(Self {
            width_m,
            z_ohms: mode.z0_ohms,
            eps_eff: mode.eps_eff,
            loss_tangent: results.loss_tangent,
            squares_per_m: results
                .squares_per_m
                .ok_or("the copper beside the trace has a shape whose loss isn't known")?,
        })
    }

    pub fn phase_velocity_m_s(&self) -> f64 {
        rf_math::C0_SI / self.eps_eff.sqrt()
    }
}

/// What a feed solve is asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ask {
    /// The width that gives this impedance.
    Target(f64),
    /// The impedance of this width.
    Width(f64),
}

static SOLVED: Kept<Result<FeedSolution, String>> = Kept::new();

thread_local! {
    /// Those of each [`KnownFeeds::with`] that is running, the innermost last.
    static IN_USE: RefCell<Vec<KnownFeeds>> = const { RefCell::new(Vec::new()) };
}

fn find_solved(key: &str) -> Option<Result<FeedSolution, String>> {
    let in_use = IN_USE.with_borrow(|in_use| in_use.iter().rev().find_map(|known| known.get(key)));
    in_use.map(Ok).or_else(|| SOLVED.get(key))
}

/// Forgets the traces and barrels that were solved before, for a benchmark that solves the same via again.
pub fn forget_solutions() {
    SOLVED.clear();
    crate::config::forget_cores();
}

impl ViaConfig {
    /// The 2D cross-section of the feed at `end` with traces `width_m` wide.
    pub fn feed_line_2d(&self, end: FeedEnd, width_m: f64) -> Result<Line2d, String> {
        let layer = self.feed_idx(end).ok_or("the feed layer is not a signal layer")?;
        let feed = self.feed(end).ok_or("the feed has no reference plane")?;
        let topology = match self.trace_gap_at(end) {
            None => LineTopology::SingleEnded { width_m },
            Some(gap_m) => LineTopology::DifferentialPair { width_m, gap_m },
        };
        let coplanar_guard =
            self.coplanar_gap_at(end).map(|gap_m| CoplanarGuard { gap_m, guard_width_m: None, stitching: None });
        // Under the trace, other layers' ground is solid, pour or plane alike, so the cross-section
        // has planes there; its own layer's pour is the coplanar guard.
        let mut stackup = self.stackup.clone();
        let mut active = None;
        for i in 0..stackup.layers.len() {
            let content = if i == layer {
                CopperContent::SIGNAL
            } else if stackup.layers[i].is_ground() {
                CopperContent::GROUND
            } else {
                continue;
            };
            stackup.set_copper_content(i, content, &mut active);
        }
        let mut signal_layer_index = layer;
        if self.is_feed_turned_over(end) {
            stackup.layers.reverse();
            signal_layer_index = stackup.layers.len() - 1 - layer;
        }
        // Names don't change the line, and without them a board's matching top and bottom feeds
        // share one solve.
        for (i, l) in stackup.layers.iter_mut().enumerate() {
            l.name = format!("layer {i}");
        }
        // Cells fine enough for the trace's height above its plane, which sets its field.
        // Rounded to a nanometre: the error in subtracting heights differs from layer to layer, and would give
        // equal lines a solve each.
        let h = (((feed.z_m - feed.ref_z_m).abs() * 1e9).round() / 1e9).max(10e-6);
        Ok(Line2d(LineConfig {
            label: "via feed".to_owned(),
            stackup,
            signal_layer_index,
            topology,
            coplanar_guard,
            settings_2d: Settings2d {
                resolution_m: (h / 10.0).clamp(5e-6, 50e-6),
                max_cell_m: (4.0 * h).clamp(0.1e-3, 0.4e-3),
                side_margin_m: (12.0 * h).max(2.0e-3),
                air_above_m: (8.0 * h).max(1.6e-3),
                ..Settings2d::default()
            },
            ..LineConfig::default()
        }))
    }

    /// Whether [`Self::feed_line_2d`] has the board turned over. The 2D solver wants a plane below the trace, and a
    /// bottom-layer microstrip has its plane above. Turned over, it is the same line.
    pub fn is_feed_turned_over(&self, end: FeedEnd) -> bool {
        let below = self.feed_idx(end).and_then(|layer| self.stackup.layers.get(layer + 1..));
        // Under the trace, a pour is a plane too
        below.is_some_and(|below| !below.iter().any(|l| l.is_ground()))
    }

    fn feed_ask(&self, end: FeedEnd) -> Result<Ask, String> {
        match self.trace_width_setting(end) {
            TraceWidth::AutoTargetOhms(z) if z.is_finite() && z > 0.0 => Ok(Ask::Target(z)),
            TraceWidth::FixedM(w) if w.is_finite() && w > 0.0 => Ok(Ask::Width(w)),
            _ => Err("the trace width or target impedance must be positive".to_owned()),
        }
    }

    /// The cache key of the feed at `end`: its cross-section and what is asked of it.
    fn feed_key(&self, end: FeedEnd) -> Result<String, String> {
        let ask = self.feed_ask(end)?;
        let line = self.feed_line_2d(end, 1.0)?;
        Ok(format!("{ask:?} {line:?}"))
    }

    /// The 2D solution of the feed at `end` if it has been solved (`None` until then).
    pub fn solved_feed(&self, end: FeedEnd) -> Option<Result<FeedSolution, String>> {
        find_solved(&self.feed_key(end).ok()?)
    }

    /// Solves the feed at `end` on this thread (or returns the kept solution): the width for the
    /// target impedance, or the impedance of the set width.
    ///
    /// @design(solver/via_25d#arrive-on-the-trace)
    pub fn solve_feed_2d(&self, end: FeedEnd) -> Result<FeedSolution, String> {
        let key = self.feed_key(end)?;
        if let Some(hit) = find_solved(&key) {
            return hit;
        }
        let solution = self.solve_feed_anew(end, &JobContext::default());
        SOLVED.insert(key, solution.clone());
        solution
    }

    /// Gives up between two cross-sections if `context` is stopped.
    fn solve_feed_anew(&self, end: FeedEnd, context: &JobContext) -> Result<FeedSolution, String> {
        let solve = |line: &Line2d| {
            context.check_stop().map_err(|_| "the 2D feed solve was stopped".to_owned())?;
            line.prepare().and_then(|solve| solve.run()).map_err(|e| format!("2D feed solve failed: {e}"))
        };
        let target_ohms = match self.feed_ask(end)? {
            Ask::Width(width_m) => {
                return FeedSolution::from_results(width_m, &solve(&self.feed_line_2d(end, width_m)?)?);
            }
            Ask::Target(ohms) => ohms,
        };
        // Starts from the formula's width
        let base = self.feed_line_2d(end, self.formula_trace_width_at(end)?)?;
        let target = if self.is_differential() { LineTarget::ZDiff } else { LineTarget::Z0 };
        let spec = SearchSpec::new(&base, LineParam::TraceWidth, target, target_ohms, FEED_WIDTH_TOLERANCE_OHMS);
        let mut search = ParamSearch::new(&base, spec)?;
        while let Some(line) = search.next_config() {
            let results = solve(&line)?;
            search.record(line, results)?;
        }
        let best = search.best().ok_or("the width search found nothing")?;
        let is_converged = matches!(search.status(), SearchStatus::Converged { .. });
        if !is_converged && best.target_error.abs() > 2.0 * FEED_WIDTH_TOLERANCE_OHMS {
            return Err(format!(
                "no trace width gives {target_ohms:.1} Ω here: the nearest is {:.1} Ω",
                best.measured_value
            ));
        }
        FeedSolution::from_results(best.param_value, &best.results)
    }

    /// Sets both widths to those of `feeds`, solved for this design, so that they stay when it changes.
    pub fn pin_feeds(&mut self, [entry, exit]: [FeedSolution; 2]) {
        self.trace_width = TraceWidth::FixedM(entry.width_m);
        self.exit_trace_width = Some(TraceWidth::FixedM(exit.width_m));
        for (end, solution) in FeedEnd::ALL.into_iter().zip([entry, exit]) {
            if let Ok(key) = self.feed_key(end) {
                SOLVED.insert(key, Ok(solution));
            }
        }
    }

    /// Solves the traces whose width is for a target impedance, on this thread (see
    /// [`Self::solve_feed_2d`]).
    pub fn solve_auto_widths_2d(&self) -> Result<(), String> {
        KnownFeeds::solve_auto(self).map(|_| ())
    }
}

/// Solved feeds of a design that something takes along, so that it doesn't depend on what is still in the cache. A job
/// needs them too: a Web Worker has a cache of its own, and would otherwise solve them again, or take the formula's
/// widths.
///
/// @design(web_workers#what-a-worker-doesn-t-know)
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct KnownFeeds(Vec<(String, FeedSolution)>);

impl KnownFeeds {
    /// `solutions` are those of the entry and the exit of `config`, as far as they are solved.
    pub fn new(config: &ViaConfig, solutions: [Option<FeedSolution>; 2]) -> Self {
        let mut known = Self::default();
        for (end, solution) in FeedEnd::ALL.into_iter().zip(solutions) {
            // The width at the exit can be that of the entry
            if let Some(solution) = solution
                && let Ok(key) = known.with(|| config.feed_key(end))
            {
                known.0.push((key, solution));
            }
        }
        known
    }

    /// Those of `config` that were solved before.
    pub fn of(config: &ViaConfig) -> Self {
        let solved = |end| config.solved_feed(end)?.ok();
        let entry = solved(FeedEnd::Entry);
        let exit = Self::new(config, [entry, None]).with(|| solved(FeedEnd::Exit));
        Self::new(config, [entry, exit])
    }

    /// Solves the traces of `config` whose width is for a target impedance, on this thread. A trace with a set width is
    /// only among them if it was solved before.
    pub fn solve_auto(config: &ViaConfig) -> Result<Self, String> {
        let solve = |end| {
            if config.has_auto_width(end) {
                return config.solve_feed_2d(end).map(Some);
            }
            Ok(config.solved_feed(end).and_then(Result::ok))
        };
        let entry = solve(FeedEnd::Entry)?;
        let exit = Self::new(config, [entry, None]).with(|| solve(FeedEnd::Exit))?;
        Ok(Self::new(config, [entry, exit]))
    }

    fn get(&self, key: &str) -> Option<FeedSolution> {
        self.0.iter().find(|(known, _)| known == key).map(|(_, solution)| *solution)
    }

    /// Runs `f`, in which these are solved whatever happens to the cache. Only on this thread.
    pub fn with<R>(&self, f: impl FnOnce() -> R) -> R {
        /// Also after a panic, as a thread of the job pool goes on after one.
        struct Leave;
        impl Drop for Leave {
            fn drop(&mut self) {
                IN_USE.with_borrow_mut(Vec::pop);
            }
        }
        IN_USE.with_borrow_mut(|in_use| in_use.push(self.clone()));
        let _leave = Leave;
        f()
    }
}

/// [`ViaConfig::solve_feed_2d`] as a job.
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveFeed {
    config: ViaConfig,
    end: FeedEnd,
    /// The width at the exit can be that of the entry.
    known: KnownFeeds,
}

impl Job for SolveFeed {
    const NAME: &'static str = "solve a via's trace";
    type Output = FeedSolution;
    type Error = String;

    fn run(self, context: &JobContext) -> Result<FeedSolution, JobError<String>> {
        let solution = self.known.with(|| self.config.solve_feed_anew(self.end, context));
        context.check_stop()?;
        solution.map_err(JobError::Failed)
    }
}

/// A feed solve in the background. Dropping it stops it.
pub struct FeedSizing {
    key: String,
    job: JobHandle<SolveFeed>,
}

impl FeedSizing {
    /// Solves the feed at `end`. `on_done` is called when there is a result, for example to request a repaint.
    pub fn start(config: &ViaConfig, end: FeedEnd, on_done: impl FnOnce() + Send + 'static) -> Result<Self, String> {
        let key = config.feed_key(end)?;
        let job = SolveFeed { config: config.clone(), end, known: KnownFeeds::of(config) };
        Ok(Self { key, job: submit_with(Priority::First, job).on_done(on_done) })
    }

    /// The solution once it is done, and `None` before and after that. From then on, [`ViaConfig::solved_feed`]
    /// has it too. Never blocks.
    pub fn poll(&mut self) -> Option<Result<FeedSolution, String>> {
        let solution = self.job.try_take()?.map_err(|e| e.to_string());
        SOLVED.insert(self.key.clone(), solution.clone());
        Some(solution)
    }

    /// Names what is solved, to tell whether it is still what is wanted.
    pub fn key(&self) -> &str {
        &self.key
    }
}

/// The cache key of the feed at `end` of `config`, or `None` when it has no valid feed.
pub fn feed_key(config: &ViaConfig, end: FeedEnd) -> Option<String> {
    config.feed_key(end).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use job_pool::copy_through_bytes;

    /// A worker finds what the page sent under the same key. If it didn't, nothing would fail: it would use the
    /// formula's width.
    #[test]
    fn solved_feeds_are_known_after_they_were_sent_to_a_worker() {
        let mut config = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0]);
        // No other test has this target
        config.set_target_ohms(47.3);
        assert!(config.solved_feed(FeedEnd::Entry).is_none());

        let solution =
            FeedSolution { width_m: 0.123e-3, z_ohms: 47.3, eps_eff: 3.1, loss_tangent: 0.0, squares_per_m: 9.0e3 };
        let sent = KnownFeeds(vec![(config.feed_key(FeedEnd::Entry).unwrap(), solution)]);
        let known = copy_through_bytes(&sent).unwrap();

        let received: ViaConfig = copy_through_bytes(&config).unwrap();
        let is_known = || {
            received.solved_feed(FeedEnd::Entry) == Some(Ok(solution))
                && received.trace_width_at(FeedEnd::Entry) == Ok(solution.width_m)
        };
        assert!(known.with(is_known));
        assert!(!is_known(), "only in `with`");
    }
}
