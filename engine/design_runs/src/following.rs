//! The results of a quick solver, which follow the design. Draws nothing.

use gpu_common::profiler::{ProfileSession, session as profile_session};
use visualiser_ui::solver_report::{SolverReport, SolverState, Starts, report_solver};

use crate::status::Fit;

/// How a page's design is solved in a fraction of a second.
pub trait QuickSolver {
    type Design: Clone;
    /// Of a design, which [`Following`] keeps with them.
    type Results;
    /// In the background. Dropping it stops it.
    type Running;

    /// What the page calls it, such as "2D".
    const NAME: &'static str;

    /// `on_progress` is called when there is something to [`poll`](Self::poll).
    fn start(
        design: &Self::Design,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) -> Result<Self::Running, String>;

    /// The results, once.
    fn poll(running: &mut Self::Running) -> Option<Result<Self::Results, String>>;

    fn validate(design: &Self::Design) -> Result<(), String>;

    /// Whether both have the same results, as they only differ in what this solver doesn't use.
    fn gives_the_same(a: &Self::Design, b: &Self::Design) -> bool;

    /// For the profiler.
    fn session_name(design: &Self::Design) -> String;
}

/// A solve of an older design may take this long before it is stopped for the newest one. If each edit stopped it, no
/// results would show during a drag.
const STOP_OUTDATED_AFTER_S: f64 = 1.0;
/// Until then, the results of the design before still pass for those of this one, so that nothing flickers.
const SHOW_OUTDATED_AFTER_S: f64 = 0.3;

struct Running<S: QuickSolver> {
    design: S::Design,
    solve: S::Running,
    since_s: f64,
    _session: ProfileSession,
}

/// Solves the design in the background whenever it changes. If it changes faster than that, only the newest is solved.
pub struct Following<S: QuickSolver> {
    results: Option<(S::Design, S::Results)>,
    running: Option<Running<S>>,
    /// The design that couldn't be solved, and why.
    failed: Option<(S::Design, String)>,
    /// Since when nothing new came while there are no results of the design.
    outdated_since_s: Option<f64>,
}

impl<S: QuickSolver> Default for Following<S> {
    fn default() -> Self {
        Self { results: None, running: None, failed: None, outdated_since_s: None }
    }
}

impl<S: QuickSolver> Following<S> {
    /// [`Self::follow`] in the frame that `ctx` draws. Also reports how it is doing, so a page has nothing to do for that.
    pub fn follow_in(&mut self, ctx: &egui::Context, design: &S::Design) {
        let repaint = ctx.clone();
        self.follow(design, ctx.input(|i| i.time), move || repaint.request_repaint());
        report_solver(ctx, || {
            SolverReport { name: S::NAME, is_quick: true, starts: Starts::ByItself, state: self.state(design) }
        });
    }

    /// How it is doing with `design`. Unlike [`Self::fit`], old results never pass for new ones.
    fn state(&self, design: &S::Design) -> SolverState {
        if self.has_results_of(design) {
            SolverState::Done
        } else if let Err(why) = S::validate(design) {
            SolverState::Impossible(why)
        } else if let Some(why) = self.error() {
            SolverState::Failed(why.to_owned())
        } else {
            SolverState::Running { fraction: None, is_paused: false, other: None }
        }
    }

    /// Takes what is solved, and solves `design` if that isn't it. Call it once a frame. `on_progress` is called when
    /// there is something to take.
    pub fn follow(
        &mut self,
        design: &S::Design,
        now_s: f64,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        if let Some(running) = &mut self.running
            && let Some(outcome) = S::poll(&mut running.solve)
        {
            let solved = self.running.take().expect("it is running").design;
            match outcome {
                Ok(results) => {
                    (self.results, self.failed) = (Some((solved, results)), None);
                    self.outdated_since_s = Some(now_s);
                }
                Err(why) => self.failed = Some((solved, why)),
            }
        }
        if self.has_results_of(design) {
            // Also when the design was changed back before anything else was solved
            (self.running, self.failed, self.outdated_since_s) = (None, None, None);
            return;
        }
        self.outdated_since_s.get_or_insert(now_s);
        let is_this = |other: &S::Design| S::gives_the_same(other, design);
        if self.failed.as_ref().is_some_and(|(other, _)| is_this(other)) {
            return;
        }
        let is_slow = |r: &Running<S>| now_s - r.since_s > STOP_OUTDATED_AFTER_S;
        if self.running.as_ref().is_some_and(|r| !is_this(&r.design) && is_slow(r)) {
            self.running = None;
        }
        if self.running.is_some() || S::validate(design).is_err() {
            return;
        }
        let session = profile_session(S::session_name(design));
        match S::start(design, on_progress) {
            Ok(solve) => {
                self.running = Some(Running { design: design.clone(), solve, since_s: now_s, _session: session });
            },
            Err(why) => self.failed = Some((design.clone(), why)),
        }
    }

    /// The newest results, which can be of the design before.
    pub fn results(&self) -> Option<&S::Results> {
        self.results.as_ref().map(|(_, results)| results)
    }

    /// The design that the [results](Self::results) are of.
    pub fn solved(&self) -> Option<&S::Design> {
        self.results.as_ref().map(|(design, _)| design)
    }

    /// The results of `design`, if it is solved.
    pub fn results_of(&self, design: &S::Design) -> Option<&S::Results> {
        self.results().filter(|_| self.has_results_of(design))
    }

    /// How the [results](Self::results) fit `design`.
    pub fn fit(&self, design: &S::Design, now_s: f64) -> Fit {
        let is_there = self.results.is_some();
        Fit::new(is_there, is_there && self.is_current(design, now_s))
    }

    pub fn has_results_of(&self, design: &S::Design) -> bool {
        self.solved().is_some_and(|solved| S::gives_the_same(solved, design))
    }

    /// Whether the [results](Self::results) can be shown as those of `design`: they are, or will be in a moment.
    pub fn is_current(&self, design: &S::Design, now_s: f64) -> bool {
        let is_quick = self.outdated_since_s.is_none_or(|since_s| now_s - since_s < SHOW_OUTDATED_AFTER_S);
        self.has_results_of(design) || (self.running.is_some() && is_quick)
    }

    pub fn is_solving(&self) -> bool {
        self.running.is_some()
    }

    /// Why there are no results of the newest design.
    pub fn error(&self) -> Option<&str> {
        self.failed.as_ref().map(|(_, why)| why.as_str())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local!(static DONE: Cell<bool> = const { Cell::new(false) });

    /// The design is `(size, setting of 3D)`, and its results are the size. It is solved when [`DONE`] is set.
    struct Fake;

    impl QuickSolver for Fake {
        type Design = (i32, i32);
        type Results = i32;
        type Running = i32;

        const NAME: &'static str = "Fake";

        fn start(&(size, _): &(i32, i32), _: impl Fn() + Clone + Send + 'static) -> Result<i32, String> {
            Ok(size)
        }

        fn poll(running: &mut i32) -> Option<Result<i32, String>> {
            DONE.get().then(|| if *running == 13 { Err("unlucky".to_owned()) } else { Ok(*running) })
        }

        fn validate(&(size, _): &(i32, i32)) -> Result<(), String> {
            if size > 0 { Ok(()) } else { Err("too small".to_owned()) }
        }

        fn gives_the_same(a: &(i32, i32), b: &(i32, i32)) -> bool {
            a.0 == b.0
        }

        fn session_name(_: &(i32, i32)) -> String {
            "Fake".to_owned()
        }
    }

    /// Two frames: one that starts what is needed, and one that takes what was solved.
    fn solve(following: &mut Following<Fake>, design: (i32, i32), now_s: f64) {
        DONE.set(true);
        for _ in 0..2 {
            following.follow(&design, now_s, || ());
        }
        DONE.set(false);
    }

    #[test]
    fn only_the_newest_design_is_solved() {
        DONE.set(false);
        let mut quick = Following::<Fake>::default();
        quick.follow(&(1, 0), 0.0, || ());
        assert!(quick.is_solving() && quick.results().is_none());
        solve(&mut quick, (1, 0), 0.0);
        assert!(!quick.is_solving() && quick.fit(&(1, 0), 9.0) == Fit::Current);
        // What only 3D uses doesn't matter
        assert!(quick.has_results_of(&(1, 7)) && quick.results_of(&(2, 0)).is_none());

        // The first edit is solved to its end, then the last one: none of those between
        for size in [2, 3, 4] {
            quick.follow(&(size, 0), 10.0, || ());
        }
        assert_eq!(quick.running.as_ref().map(|r| r.design), Some((2, 0)));
        // The old results only pass for the new ones for a moment
        assert_eq!(quick.fit(&(4, 0), 10.1), Fit::Current);
        assert_eq!(quick.fit(&(4, 0), 10.5), Fit::Outdated);
        assert_eq!(quick.solved(), Some(&(1, 0)));
        solve(&mut quick, (4, 0), 10.2);
        assert_eq!(quick.results(), Some(&4));

        // A slow solve of an old design is given up
        quick.follow(&(5, 0), 20.0, || ());
        quick.follow(&(6, 0), 21.5, || ());
        assert_eq!(quick.running.as_ref().map(|r| r.design), Some((6, 0)));
        // Going back to what is solved needs nothing new
        quick.follow(&(4, 1), 21.6, || ());
        assert!(!quick.is_solving() && quick.is_current(&(4, 1), 30.0));
    }

    #[test]
    fn it_waits_for_a_design_that_is_possible() {
        let mut quick = Following::<Fake>::default();
        solve(&mut quick, (1, 0), 0.0);
        assert_eq!(quick.state(&(1, 0)), SolverState::Done);
        assert!(quick.state(&(2, 0)).is_running(), "also in the moment that the old results pass for the new ones");
        assert_eq!(quick.state(&(-1, 0)), SolverState::Impossible("too small".to_owned()));
        quick.follow(&(-1, 0), 1.0, || ());
        assert!(!quick.is_solving() && !quick.is_current(&(-1, 0), 1.0));
        assert_eq!(quick.results(), Some(&1), "the old numbers stay");

        // One that fails isn't tried again, until it is changed
        solve(&mut quick, (13, 0), 2.0);
        quick.follow(&(13, 0), 3.0, || ());
        assert!(!quick.is_solving() && quick.error() == Some("unlucky"));
        assert_eq!(quick.state(&(13, 0)), SolverState::Failed("unlucky".to_owned()));
        solve(&mut quick, (2, 0), 4.0);
        assert!(quick.error().is_none() && quick.results() == Some(&2));
    }
}
