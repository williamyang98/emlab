//! What the model saw last, and what is different since.
//!
//! A model only hears something when a tool answers, so an event could be missed. The state can always be read, and is
//! compared with what the model saw last. The app remembers that, as small models get a number to hand back wrong. What
//! was changed and changed back in between isn't told.

use std::collections::HashMap;

use egui::{Context, FullOutput, Ui};
use visualiser_ui::solver_report::{
    SolverReport, SolverState, take_solver_reports, want_solver_reports,
};

use crate::outline::Outline;

/// More rows than this are for `look`.
const MOST_ROWS: usize = 30;

/// Keeps what the solvers of the open page reported in the last pass.
#[derive(Default)]
pub(crate) struct Solvers {
    reports: Vec<SolverReport>,
    /// How often each has ended. A quick one can run between two looks at the page.
    runs: HashMap<&'static str, usize>,
}

impl egui::Plugin for Solvers {
    fn debug_name(&self) -> &'static str {
        "assistant_solvers"
    }

    fn setup(&mut self, ctx: &Context) {
        want_solver_reports(ctx);
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        let now = take_solver_reports(ui.ctx());
        for solver in self.reports.iter().filter(|old| old.state.is_running()) {
            let is_it = |now: &&SolverReport| now.name == solver.name && !now.state.is_running();
            if now.iter().any(|now| is_it(&now)) {
                *self.runs.entry(solver.name).or_default() += 1;
            }
        }
        self.reports = now;
    }
}

/// The open page at one moment.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    pub page: Outline,
    pub solvers: Vec<SolverReport>,
    /// How often each solver has ended so far.
    pub runs: HashMap<&'static str, usize>,
    /// Where the user is in a guide, if there is one.
    pub guide: Option<String>,
    /// What became of a proposal, if the model doesn't know yet.
    pub proposal: Option<String>,
}

impl Seen {
    /// The page and its solvers in the frame that was just drawn, if egui made the tree of it.
    pub(crate) fn in_frame(ctx: &Context, output: &FullOutput) -> Option<Self> {
        let update = output.platform_output.accesskit_update.as_ref()?;
        Some(Self::new(ctx, Outline::new(update)))
    }

    /// `page` with the solvers as they are now.
    pub(crate) fn new(ctx: &Context, page: Outline) -> Self {
        let solvers = |solvers: &mut Solvers| (solvers.reports.clone(), solvers.runs.clone());
        let (solvers, runs) = ctx.with_plugin(solvers).unwrap_or_default();
        Self {
            page,
            solvers,
            runs,
            ..Self::default()
        }
    }

    /// The whole page.
    pub fn text(&self) -> String {
        self.with_solvers(self.page.text())
    }

    /// `text`, and then how the solvers are doing, and where the user is in a guide or with a proposal.
    pub fn with_solvers(&self, mut text: String) -> String {
        if let Some(guide) = &self.guide {
            text += &format!("\n\nGuide\n  {guide}");
        }
        if let Some(proposal) = &self.proposal {
            text += &format!("\n\nProposal\n  {proposal}");
        }
        if self.solvers.is_empty() {
            return text;
        }
        let solvers = self
            .solvers
            .iter()
            .map(|solver| format!("\n  {}", solver.text()));
        format!("{text}\n\nSolvers{}", solvers.collect::<String>())
    }

    pub fn solver(&self, name: &str) -> Option<&SolverReport> {
        let name = name.trim();
        self.solvers
            .iter()
            .find(|solver| solver.name.eq_ignore_ascii_case(name))
    }

    /// Whether a quick solver is at work, which is worth waiting for. A paused one could stay so.
    pub fn is_catching_up(&self) -> bool {
        self.solvers.iter().any(|solver| {
            solver.is_quick
                && matches!(
                    solver.state,
                    SolverState::Running {
                        is_paused: false,
                        ..
                    }
                )
        })
    }

    /// What the user did since `before`, and what became of the solvers, each in a line.
    pub fn changes_since(&self, before: &Self) -> Vec<String> {
        let mut changes = self.page.changes_since(&before.page);
        for solver in &self.solvers {
            let old = before.solver(solver.name).map(|old| &old.state);
            if let Some(old) = old
                && !old.is_like(&solver.state)
            {
                changes.push(format!(
                    "{}: {} → {}",
                    solver.name,
                    old.name(),
                    solver.state.name()
                ));
            }
        }
        if changes.is_empty() {
            // Such as tests that were run once more, with the same results
            let has_run = |solver: &&SolverReport| {
                before.solver(solver.name).is_some()
                    && self.runs.get(solver.name) > before.runs.get(solver.name)
            };
            let again = self.solvers.iter().filter(has_run);
            changes.extend(
                again.map(|solver| format!("{}: ran, now {}", solver.name, solver.state.name())),
            );
        }
        changes
    }

    /// The `changes` since `before`, with the rows of the page that are different now.
    pub fn text_since(&self, before: &Self, changes: &[String]) -> String {
        self.text_after(before, changes, &[])
    }

    /// [`Self::text_since`] after a proposal, with the settings that weren't in it but changed with it. Don't tell a model
    /// that they weren't in it: that made it put them back, and so undo its own change.
    pub fn text_after(&self, before: &Self, changes: &[String], follows: &[String]) -> String {
        let mut parts = Vec::new();
        if !changes.is_empty() {
            let changes = changes.join("\n  ");
            parts.push(format!("Changed since you last looked:\n  {changes}"));
        }
        if !follows.is_empty() {
            let follows = follows.join("\n  ");
            parts.push(format!(
                "Part of the same change, as the page works these out from what you set, or shows the same in another \
                 way. Leave them as they are:\n  {follows}"
            ));
        }
        if parts.is_empty() {
            parts.push("The settings and the solvers are as you last saw them.".to_owned());
        }
        let mut text = parts.join("\n\n");
        let old = before.page.text();
        let old: std::collections::HashSet<&str> = old.lines().collect();
        let new = self.page.text();
        let rows: Vec<&str> = new.lines().filter(|row| !old.contains(row)).collect();
        if rows.len() > MOST_ROWS {
            text += "\n\nMost of the page is different now: call `look` to see it";
        } else if !rows.is_empty() {
            text += &format!(
                "\n\nRows that are different now, with their new values:\n  {}",
                rows.join("\n  ")
            );
        }
        self.with_solvers(text)
    }
}

#[cfg(test)]
mod tests {
    use visualiser_ui::solver_report::Starts;

    use super::*;

    fn seen(name: &'static str, is_quick: bool, state: SolverState) -> Seen {
        Seen {
            solvers: vec![SolverReport {
                name,
                is_quick,
                starts: Starts::ByItself,
                state,
            }],
            ..Seen::default()
        }
    }

    fn running(fraction: f32) -> SolverState {
        SolverState::Running {
            fraction: Some(fraction),
            is_paused: false,
            other: None,
        }
    }

    #[test]
    fn a_solver_that_gets_further_is_no_change() {
        let half = seen("3D", false, running(0.5));
        assert!(
            half.changes_since(&seen("3D", false, running(0.1)))
                .is_empty()
        );
        assert!(!half.is_catching_up(), "3D takes too long to wait for");
        assert!(seen("2D", true, running(0.5)).is_catching_up());

        let done = seen("3D", false, SolverState::Done);
        let changes = done.changes_since(&half);
        assert_eq!(changes, ["3D: running → done"]);
        let text = done.text_since(&half, &changes);
        assert!(text.contains("Solvers\n  3D: done ("), "{text}");
        assert!(done.solver("3d ").is_some());
        let again = Seen {
            runs: HashMap::from([("3D", 1)]),
            ..done.clone()
        };
        assert_eq!(again.changes_since(&done), ["3D: ran, now done"]);
        // The solvers of another page aren't news
        assert!(
            done.changes_since(&seen("2.5D", true, SolverState::Done))
                .is_empty()
        );
    }
}
