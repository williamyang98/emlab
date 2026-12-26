//! The 2.5D results, which follow the design. Draws nothing.

use electrostatic_2d_ui::{ProfileSession, profile_session};
use via_25d::{RunningVia25d, Via25dConfig, Via25dResults};

/// A solve of an older design may take this long before it is stopped for the newest one. If each edit stopped it, no
/// results would show during a drag.
const STOP_OUTDATED_AFTER_S: f64 = 1.0;
/// Until then, the results of the design before still pass for those of this one, so that nothing flickers.
const SHOW_OUTDATED_AFTER_S: f64 = 0.3;

struct Running {
    config: Via25dConfig,
    solve: RunningVia25d,
    since_s: f64,
    _session: ProfileSession,
}

/// Solves the design in the background whenever it changes. If it changes faster than that, only the newest is solved.
#[derive(Default)]
pub struct FollowingCuts {
    results: Option<Via25dResults>,
    running: Option<Running>,
    /// The design that couldn't be solved, and why.
    failed: Option<(Via25dConfig, String)>,
    /// Since when nothing new came while there are no results of the design.
    outdated_since_s: Option<f64>,
}

/// Whether 2.5D gives the same for both: it doesn't use the settings of the 3D run.
pub(crate) fn gives_the_same(a: &Via25dConfig, b: &Via25dConfig) -> bool {
    let a = Via25dConfig { via: a.via.with_3d_settings_of(&b.via), ..a.clone() };
    a == *b
}

impl FollowingCuts {
    /// Takes what is solved, and solves `design` if that isn't it. Call it once a frame. `on_progress` is called when
    /// there is something to take.
    pub fn follow(
        &mut self,
        design: &Via25dConfig,
        now_s: f64,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        if let Some(running) = &mut self.running
            && let Some(outcome) = running.solve.poll()
        {
            let config = self.running.take().expect("it is running").config;
            match outcome {
                Ok(results) => {
                    (self.results, self.failed) = (Some(results), None);
                    self.outdated_since_s = Some(now_s);
                }
                Err(why) => self.failed = Some((config, why)),
            }
        }
        if self.has_results_of(design) {
            // Also when the design was changed back before anything else was solved
            (self.running, self.failed, self.outdated_since_s) = (None, None, None);
            return;
        }
        self.outdated_since_s.get_or_insert(now_s);
        let is_this = |config: &Via25dConfig| gives_the_same(config, design);
        if self.failed.as_ref().is_some_and(|(config, _)| is_this(config)) {
            return;
        }
        let is_slow = |r: &Running| now_s - r.since_s > STOP_OUTDATED_AFTER_S;
        if self.running.as_ref().is_some_and(|r| !is_this(&r.config) && is_slow(r)) {
            self.running = None;
        }
        if self.running.is_some() || design.validate().is_err() {
            return;
        }
        let session = profile_session(format!("Via 2.5D: {}", design.via.label()));
        match design.start(on_progress) {
            Ok(solve) => {
                self.running = Some(Running { config: design.clone(), solve, since_s: now_s, _session: session });
            },
            Err(why) => self.failed = Some((design.clone(), why)),
        }
    }

    /// The newest results, which can be of the design before.
    pub fn results(&self) -> Option<&Via25dResults> {
        self.results.as_ref()
    }

    pub fn has_results_of(&self, design: &Via25dConfig) -> bool {
        self.results.as_ref().is_some_and(|r| gives_the_same(&r.config, design))
    }

    /// Whether the [results](Self::results) can be shown as those of `design`: they are, or will be in a moment.
    pub fn is_current(&self, design: &Via25dConfig, now_s: f64) -> bool {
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
    use std::time::{Duration, Instant};

    use via_25d::run_sync;
    use via_design::{ViaConfig, ViaPreset};

    use super::*;

    fn wait(cuts: &mut FollowingCuts, design: &Via25dConfig, now_s: f64) {
        let started = Instant::now();
        while !cuts.has_results_of(design) {
            assert!(started.elapsed() < Duration::from_secs(60), "{:?}", cuts.error());
            cuts.follow(design, now_s, || ());
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn cuts_follow_the_newest_design() {
        let first = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut cuts = FollowingCuts::default();
        cuts.follow(&first, 0.0, || ());
        assert!(cuts.is_solving() && cuts.results().is_none());
        wait(&mut cuts, &first, 0.0);
        cuts.follow(&first, 0.0, || ());
        assert!(!cuts.is_solving() && cuts.is_current(&first, 9.0));

        // The first edit is solved to its end, then the last one: none of those between
        let with_antipad = |diameter_m: f64| {
            let mut design = first.clone();
            design.via.antipad_diameter_m = diameter_m;
            design
        };
        let edits = [1.02e-3, 1.04e-3, 1.06e-3].map(with_antipad);
        for edit in &edits {
            cuts.follow(edit, 10.0, || ());
        }
        assert!(cuts.running.as_ref().is_some_and(|r| r.config != edits[1]));
        // The old results only pass for the new ones for a moment
        assert!(cuts.is_current(&edits[2], 10.1) && !cuts.is_current(&edits[2], 10.5));
        assert_eq!(cuts.results().unwrap().config, first);
        wait(&mut cuts, &edits[2], 10.2);
        assert_eq!(cuts.results().unwrap().config, edits[2]);

        // A slow solve of an old design is given up
        cuts.follow(&edits[0], 20.0, || ());
        cuts.follow(&first, 21.5, || ());
        assert!(cuts.has_results_of(&edits[0]) || cuts.running.as_ref().is_some_and(|r| r.config == first));
    }

    #[test]
    fn cuts_wait_for_a_design_that_is_possible() {
        let good = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let mut cuts = FollowingCuts::default();
        wait(&mut cuts, &good, 0.0);
        let mut bad = good.clone();
        bad.via.antipad_diameter_m = 1.0;
        cuts.follow(&bad, 1.0, || ());
        assert!(!cuts.is_solving() && !cuts.is_current(&bad, 1.0));
        assert!(cuts.results().is_some(), "the old numbers stay");
        cuts.follow(&good, 2.0, || ());
        assert!(cuts.is_current(&good, 2.0) && !cuts.is_solving());
    }

    /// The page keeps the 2.5D results when only these are changed.
    #[test]
    fn settings_of_the_3d_run_change_nothing_in_25d() {
        let mut design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let other = ViaConfig {
            resolution_m: 0.05e-3,
            min_z_step_m: 0.031e-3,
            board_width_m: design.via.board_width_m + 1e-3,
            port_margin_m: design.via.port_margin_m + 0.3e-3,
            air_padding_m: design.via.air_padding_m + 0.5e-3,
            ..design.via.clone()
        };
        let before = run_sync(&design).unwrap();
        design.via = design.via.with_3d_settings_of(&other);
        assert_eq!(design.via, other);
        let after = run_sync(&design).unwrap();
        assert!(gives_the_same(&before.config, &after.config) && before.config != after.config);
        assert_eq!(before.tdr, after.tdr);
        assert_eq!(before.sparams, after.sparams);
        assert_eq!(before.via_impedance, after.via_impedance);
    }
}
