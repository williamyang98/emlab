//! Which results fit the design, in words. Draws nothing.

use visualiser_ui::ui::Tone;

use crate::fdtd::Going;

/// The results of one solver, seen from the design that is being edited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Missing,
    /// Of a design before.
    Outdated,
    Current,
}

impl Fit {
    pub fn new(is_there: bool, is_current: bool) -> Self {
        match (is_there, is_current) {
            (_, true) => Self::Current,
            (true, false) => Self::Outdated,
            (false, false) => Self::Missing,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Status {
    /// What the page calls its quick solver.
    pub quick_name: &'static str,
    pub is_valid: bool,
    /// Whether only 3D can solve the design. The quick results then don't matter.
    pub is_only_3d: bool,
    pub quick: Fit,
    pub has_quick_failed: bool,
    pub fdtd: Fit,
    pub going: Option<Going>,
}

impl Status {
    /// The one thing to know about the numbers in the table.
    pub fn chip(&self) -> (Tone, String) {
        let percent = |going: Going| (100.0 * going.fraction).floor();
        let quick = self.quick_name;
        let (tone, text) = match (self.going, self.quick, self.fdtd) {
            _ if !self.is_valid => (Tone::Fail, "Not possible"),
            _ if self.has_quick_failed && !self.is_only_3d => return (Tone::Fail, format!("{quick} failed")),
            (Some(going), ..) if going.is_optimiser && going.is_paused => (Tone::Warn, "3D optimiser paused"),
            (Some(going), ..) if going.is_optimiser => (Tone::Active, "Optimising in 3D"),
            (Some(going), ..) if going.is_paused => {
                return (Tone::Warn, format!("3D paused: {:.0} %", percent(going)));
            }
            (Some(going), ..) => return (Tone::Active, format!("3D: {:.0} %", percent(going))),
            (None, _, Fit::Missing) if self.is_only_3d => (Tone::Neutral, "Needs 3D"),
            (None, _, Fit::Current) if self.is_only_3d => (Tone::Pass, "3D up to date"),
            (None, _, Fit::Outdated) if self.is_only_3d => (Tone::Warn, "3D outdated"),
            (None, Fit::Missing | Fit::Outdated, _) => return (Tone::Active, format!("Solving {quick}")),
            (None, Fit::Current, Fit::Missing) => return (Tone::Neutral, format!("{quick} only")),
            (None, Fit::Current, Fit::Outdated) => (Tone::Warn, "3D outdated"),
            (None, Fit::Current, Fit::Current) => (Tone::Pass, "Both up to date"),
        };
        (tone, text.to_owned())
    }
}

/// The first of `changes`, so that they fit in a line or two.
pub fn short_list(changes: &[String]) -> String {
    const SHOWN: usize = 3;
    let mut text = changes[..changes.len().min(SHOWN)].join(", ");
    if changes.len() > SHOWN {
        text += &format!(" and {} more", changes.len() - SHOWN);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chip_says_what_matters_most() {
        let good = Status {
            quick_name: "2.5D",
            is_valid: true,
            is_only_3d: false,
            quick: Fit::Current,
            has_quick_failed: false,
            fdtd: Fit::Current,
            going: None,
        };
        let text = |status: Status| status.chip().1;
        let going = |is_paused| Some(Going { fraction: 0.629, is_paused, is_optimiser: false });
        assert_eq!(good.chip(), (Tone::Pass, "Both up to date".to_owned()));
        assert_eq!(text(Status { fdtd: Fit::Missing, ..good }), "2.5D only");
        assert_eq!(text(Status { fdtd: Fit::Outdated, ..good }), "3D outdated");
        assert_eq!(text(Status { fdtd: Fit::Outdated, going: going(false), ..good }), "3D: 62 %");
        assert_eq!(text(Status { going: going(true), ..good }), "3D paused: 62 %");
        assert_eq!(text(Status { quick: Fit::Outdated, ..good }), "Solving 2.5D");
        let optimiser = Some(Going { fraction: 0.629, is_paused: false, is_optimiser: true });
        assert_eq!(text(Status { going: optimiser, ..good }), "Optimising in 3D");
        // Numbers that can't come are the first thing to say
        assert_eq!(text(Status { is_valid: false, quick: Fit::Outdated, going: going(false), ..good }), "Not possible");
        assert_eq!(text(Status { has_quick_failed: true, quick: Fit::Outdated, ..good }), "2.5D failed");
        // The quick solver can't do it, so nothing waits for that
        let only_3d = Status { is_only_3d: true, has_quick_failed: true, quick: Fit::Outdated, ..good };
        assert_eq!(only_3d.chip(), (Tone::Pass, "3D up to date".to_owned()));
        assert_eq!(text(Status { fdtd: Fit::Missing, ..only_3d }), "Needs 3D");
        assert_eq!(text(Status { fdtd: Fit::Outdated, ..only_3d }), "3D outdated");
        assert_eq!(text(Status { going: going(false), ..only_3d }), "3D: 62 %");
        assert_eq!(text(Status { is_valid: false, ..only_3d }), "Not possible");
    }

    #[test]
    fn long_lists_of_changes_are_cut() {
        let changes = ["a", "b", "c", "d", "e"].map(str::to_owned);
        assert_eq!(short_list(&changes[..2]), "a, b");
        assert_eq!(short_list(&changes), "a, b, c and 2 more");
    }
}
