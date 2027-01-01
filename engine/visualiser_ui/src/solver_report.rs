//! How the solvers of the open page are doing, for the assistant and tests. Whatever runs a solver reports it in every
//! frame, so no page has to describe its solvers a second time.
//!
//! @design(assistant#using-it)

use egui::{Context, Id};

#[derive(Clone, Debug, PartialEq)]
pub struct SolverReport {
    /// What the page calls it, such as "3D".
    pub name: &'static str,
    /// Whether it only takes a moment, so that anybody may start it and can wait for it.
    pub is_quick: bool,
    pub starts: Starts,
    pub state: SolverState,
}

/// What makes a solver run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Starts {
    /// Each change of what it solves.
    ByItself,
    /// The button with this name.
    With(&'static str),
    /// Several controls, which say so themselves.
    Elsewhere,
}

impl SolverReport {
    /// The button that starts it, if there is one.
    pub fn button(&self) -> Option<&'static str> {
        match self.starts {
            Starts::With(button) => Some(button),
            Starts::ByItself | Starts::Elsewhere => None,
        }
    }

    /// How it is doing, and what makes it run again, in a line.
    pub fn text(&self) -> String {
        let mut text = format!("{}: {}", self.name, self.state.text());
        if self.state.is_running() || matches!(self.state, SolverState::Impossible(_)) {
            return text;
        }
        text += &match self.starts {
            Starts::ByItself => " (runs by itself after each change)".to_owned(),
            Starts::With(button) if self.is_quick => format!(" (starts with \"{button}\")"),
            Starts::With(button) => format!(" (only the user starts it, with \"{button}\")"),
            Starts::Elsewhere => String::new(),
        };
        text
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SolverState {
    /// Without any results.
    NotStarted,
    Running {
        /// The part that is done, from 0 to 1, if it is known.
        fraction: Option<f32>,
        is_paused: bool,
        /// If it isn't for the design on the page: what it is for.
        other: Option<String>,
    },
    /// The results are of the design on the page.
    Done,
    /// The results are of a design before. With what was changed since.
    Outdated(String),
    /// With the reason.
    Failed(String),
    /// The design on the page can't be solved, with the reason.
    Impossible(String),
}

impl SolverState {
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running { .. })
    }

    /// Whether the results are of the design on the page.
    pub fn is_done(&self) -> bool {
        matches!(self, Self::Done)
    }

    /// Whether it can't get to results, unless something is changed.
    pub fn is_blocked(&self) -> bool {
        matches!(self, Self::Failed(_) | Self::Impossible(_))
    }

    /// Whether there is nothing to wait for, unless the design changes.
    pub fn is_settled(&self) -> bool {
        self.is_done() || self.is_blocked()
    }

    /// Whether both say the same, apart from how far it is and the reasons.
    pub fn is_like(&self, other: &Self) -> bool {
        self.name() == other.name()
    }

    /// The state in a word or two.
    pub fn name(&self) -> &'static str {
        match self {
            Self::NotStarted => "not started",
            Self::Running { is_paused: true, .. } => "paused",
            Self::Running { .. } => "running",
            Self::Done => "done",
            Self::Outdated(_) => "outdated",
            Self::Failed(_) => "failed",
            Self::Impossible(_) => "can't run",
        }
    }

    /// The state with all that is known of it.
    pub fn text(&self) -> String {
        let name = self.name();
        match self {
            Self::NotStarted | Self::Done => name.to_owned(),
            Self::Running { fraction, other, .. } => {
                let mut text = name.to_owned();
                if let Some(fraction) = fraction {
                    text += &format!(", {:.0} %", (100.0 * fraction).floor());
                }
                if let Some(other) = other {
                    text += &format!(", for {other}");
                }
                text
            }
            Self::Outdated(changes) if changes.is_empty() => format!("{name}, of a design before"),
            Self::Outdated(changes) => format!("{name}, of a design before. Changed since: {changes}"),
            Self::Failed(why) => format!("{name}: {why}"),
            Self::Impossible(why) => format!("{name}: {why}"),
        }
    }
}

fn reports_id() -> Id {
    Id::unique("solver_reports")
}

/// From now on, solvers report how they are doing. Something has to [take](take_solver_reports) that in every pass.
pub fn want_solver_reports(ctx: &Context) {
    ctx.data_mut(|data| data.insert_temp(reports_id(), Vec::<SolverReport>::new()));
}

/// The solvers that reported since the last call.
pub fn take_solver_reports(ctx: &Context) -> Vec<SolverReport> {
    ctx.data_mut(|data| data.get_temp_mut_or_default::<Vec<SolverReport>>(reports_id()).split_off(0))
}

/// Says how a solver is doing, once in a pass. `report` is only asked if something [wants](want_solver_reports) to know.
pub fn report_solver(ctx: &Context, report: impl FnOnce() -> SolverReport) {
    if ctx.data(|data| data.get_temp::<Vec<SolverReport>>(reports_id()).is_none()) {
        return;
    }
    let report = report();
    ctx.data_mut(|data| data.get_temp_mut_or_default::<Vec<SolverReport>>(reports_id()).push(report));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_asked_until_somebody_wants_to_know() {
        let ctx = Context::default();
        let report =
            || SolverReport { name: "2D", is_quick: true, starts: Starts::ByItself, state: SolverState::Done };
        assert_eq!(report().text(), "2D: done (runs by itself after each change)");
        let slow = SolverReport {
            name: "3D",
            is_quick: false,
            starts: Starts::With("Run 3D"),
            state: SolverState::NotStarted,
        };
        assert_eq!(slow.text(), "3D: not started (only the user starts it, with \"Run 3D\")");
        report_solver(&ctx, || unreachable!("nobody asked"));
        want_solver_reports(&ctx);
        report_solver(&ctx, report);
        assert_eq!(take_solver_reports(&ctx), [report()]);
        assert_eq!(take_solver_reports(&ctx), []);
        report_solver(&ctx, report);
        assert_eq!(take_solver_reports(&ctx), [report()], "it goes on after it was taken");
    }

    #[test]
    fn the_text_says_what_the_results_are_of() {
        let running = |fraction, is_paused, other: Option<&str>| SolverState::Running {
            fraction,
            is_paused,
            other: other.map(str::to_owned),
        };
        assert_eq!(running(Some(0.629), false, None).text(), "running, 62 %");
        assert_eq!(running(None, true, Some("the optimiser")).text(), "paused, for the optimiser");
        assert_eq!(
            SolverState::Outdated("W 0.30 → 0.34 mm".to_owned()).text(),
            "outdated, of a design before. Changed since: W 0.30 → 0.34 mm"
        );
        assert!(running(Some(0.1), false, None).is_like(&running(Some(0.9), false, None)));
        assert!(!running(None, false, None).is_like(&running(None, true, None)));
    }
}
