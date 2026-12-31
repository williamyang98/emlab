//! The impedance profiles calculated so far, one for each net or pair, and the list that switches between
//! them.
//!
//! @design(trace_impedance)

use egui::Sense;
use job_pool::Shared;
use pcb_features::TraceFeatures;
use visualiser_ui::ui::{self, Tone, icons};

use super::{
    PcbImportPage,
    field_view::CutFields,
    impedance::{RunningProfile, SolvedProfile, TraceMode},
    ports::Ports,
};
use pcb_import::PcbBoard;

/// In the order they were first calculated in.
#[derive(Default)]
pub(super) struct Profiles {
    items: Vec<SolvedProfile>,
    /// Index of the one in the panels. None is if the chosen nets have no result yet.
    shown: Option<usize>,
}

impl Profiles {
    pub(super) fn shown(&self) -> Option<&SolvedProfile> {
        self.items.get(self.shown?)
    }

    pub(super) fn others(&self) -> impl Iterator<Item = (usize, &SolvedProfile)> {
        self.items.iter().enumerate().filter(|(i, _)| Some(*i) != self.shown)
    }

    /// What each finished trace was made of, with its nets.
    pub(super) fn features(&self) -> impl Iterator<Item = (&[String], &TraceFeatures)> {
        self.items.iter().filter_map(|item| Some((&item.inputs.nets[..], item.features.as_deref()?)))
    }

    /// Adds and shows `profile`, in place of an earlier one of the same trace.
    pub(super) fn insert(&mut self, profile: SolvedProfile) {
        let index = self.find(&profile.inputs.nets).unwrap_or(self.items.len());
        self.shown = Some(index);
        if let Some(earlier) = self.items.get_mut(index) {
            *earlier = profile;
        } else {
            self.items.push(profile);
        }
    }

    /// The profile of `nets`, which can be in either order if they are a pair.
    fn find(&self, nets: &[String]) -> Option<usize> {
        self.items.iter().position(|p| {
            p.inputs.nets.len() == nets.len() && nets.iter().all(|net| p.inputs.nets.contains(net))
        })
    }

    /// Shows the profile of `nets`, or none if there isn't one.
    pub(super) fn show(&mut self, nets: &[String]) {
        self.shown = self.find(nets);
    }

    /// Removes the one that is shown, and shows the next one.
    fn remove_shown(&mut self) {
        if let Some(index) = self.shown {
            self.items.remove(index);
            self.shown = self.items.len().checked_sub(1).map(|last| index.min(last));
        }
    }

    /// The copy of `board` that a profile was calculated from, to hold big boards only once.
    pub(super) fn copy_of(&self, board: &PcbBoard) -> Option<Shared<PcbBoard>> {
        // Another board clears the list, and only the stackup can be edited
        let is_same = |p: &&SolvedProfile| p.board.stackup == board.stackup;
        self.items.iter().find(is_same).map(|p| p.board.clone())
    }
}

/// What there is of `running` if it is of `nets`, or else the one of `profiles`.
pub(super) fn shown_profile<'a>(
    profiles: &'a Profiles,
    running: Option<&'a RunningProfile>,
    nets: &[String],
) -> Option<&'a SolvedProfile> {
    match running.filter(|running| running.inputs.nets == nets) {
        // The panels need something to select
        Some(running) => running.partial().filter(|partial| !partial.results.samples.is_empty()),
        None => profiles.shown(),
    }
}

impl PcbImportPage {
    /// The profile that the panels are about, which can be only a part of it while it is being solved.
    pub(super) fn solved(&self) -> Option<&SolvedProfile> {
        shown_profile(&self.profiles, self.running.as_ref(), &self.profile_inputs().nets)
    }

    /// Whether the stackup or the settings have changed since `profile` was calculated. The target and
    /// the ports belong to the trace, so another one's don't count.
    pub(super) fn is_outdated(&self, profile: &SolvedProfile) -> bool {
        let mut now = self.profile_inputs();
        if now.nets != profile.inputs.nets {
            now.config.trace.target_z0_ohms = profile.inputs.config.trace.target_z0_ohms;
            now.config.trace.ends = profile.inputs.config.trace.ends.clone();
            now.config.trace.range_m = profile.inputs.config.trace.range_m;
        }
        now.config != profile.inputs.config || profile.board.stackup != self.board.stackup
    }

    /// Shows the profile of the nets that are chosen. Without one, the panels are empty, since another
    /// trace's would be taken for theirs.
    pub(super) fn show_profile_of_nets(&mut self) {
        if let Some(index) = self.profiles.find(&self.profile_inputs().nets) {
            self.show_profile(index);
        } else {
            self.profiles.shown = None;
            self.clear_selection();
        }
    }

    /// Shows a profile, with its trace in the controls.
    pub(super) fn show_profile(&mut self, index: usize) {
        self.profiles.shown = Some(index);
        self.clear_selection();
        self.clear_highlight();
        let Some(profile) = self.profiles.shown() else {
            return;
        };
        let inputs = &profile.inputs;
        match inputs.nets.as_slice() {
            [pos, neg] => {
                self.mode = TraceMode::Differential;
                (self.net_primary, self.net_secondary) = (pos.clone(), neg.clone());
            }
            nets => {
                self.mode = TraceMode::SingleEnded;
                self.net_primary = nets.first().cloned().unwrap_or_default();
            }
        }
        self.target_z0_ohms = inputs.config.trace.target_z0_ohms.unwrap_or(self.target_z0_ohms);
        self.ports = Ports::new(inputs.config.trace.ends.clone(), inputs.config.trace.range_m);
        self.profile_error = None;
    }

    /// Moves the view to all of the trace that is shown.
    pub(super) fn look_at_trace(&mut self) {
        self.focus = self.solved().and_then(|solved| solved.bounds).or(self.focus);
    }

    pub(super) fn clear_selection(&mut self) {
        self.selected_slice_idx = 0;
        self.selected_via = None;
        self.selected_part = None;
        self.is_focused = false;
        self.cut_fields = CutFields::default();
    }

    /// The calculated traces, if there is a choice.
    pub(super) fn results_list_ui(&mut self, ui: &mut egui::Ui) {
        if self.profiles.items.len() < 2 && self.profiles.others().next().is_none() {
            return;
        }
        let (mut clicked, mut is_removed) = (None, false);
        ui::panel(ui, "Results", |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            for (i, profile) in self.profiles.items.iter().enumerate() {
                let is_shown = Some(i) == self.profiles.shown;
                let is_outdated = self.is_outdated(profile);
                let share = profile.results.share_within(0.01 * self.tolerance_pct);
                let row = ui::list_row(ui, is_shown).show(ui, |ui| {
                    egui::Sides::new().shrink_left().truncate().show(
                        ui,
                        |ui| ui.label(profile.results.net_names.join(" / ")),
                        |ui| {
                            if is_shown {
                                let remove = ui.add(ui::icon_button(icons::ICON_CLOSE).small());
                                is_removed = remove.on_hover_text("Remove this result").clicked();
                            }
                            let tone = if share >= 1.0 { Tone::Pass } else { Tone::Warn };
                            // Rounded down, so that 100 % is all of it
                            let percent = (share * 100.0 + 1e-6).floor();
                            ui::tone_label(ui, tone, format!("{percent:.0} %"));
                            if is_outdated {
                                ui::tone_label(ui, Tone::Warn, icons::ICON_WARNING.codepoint);
                            }
                        },
                    );
                });
                if is_shown {
                    continue;
                }
                let target = profile.results.target_z0_ohms;
                let mut help = format!("Share of it within tolerance of {target:.0} Ω. Click to show it.");
                if is_outdated {
                    help += "\nOutdated: the settings or stackup have changed. Calculate it again.";
                }
                if row.response.interact(Sense::click()).on_hover_text(help).clicked() {
                    clicked = Some(i);
                }
            }
        });
        if is_removed {
            self.profiles.remove_shown();
            clicked = self.profiles.shown;
        }
        if let Some(index) = clicked {
            self.show_profile(index);
            if !is_removed {
                self.look_at_trace();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{super::impedance::ProfileInputs, *};
    use pcb_impedance::{ProfileConfig, analyze_trace_single_ended};

    #[test]
    fn a_trace_has_one_result() {
        let board = job_pool::Shared::new(PcbBoard::demo_4layer_single_ended());
        let config = ProfileConfig::with_step(5.0e-3);
        let results = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        let of = |nets: &[&str]| SolvedProfile {
            inputs: ProfileInputs {
                nets: nets.iter().map(|&n| n.to_owned()).collect(),
                config: config.clone(),
            },
            board: board.clone(),
            bounds: None,
            sections: results.sections(),
            gaps: Vec::new(),
            stops: Vec::new(),
            waiting: Vec::new(),
            beside: Vec::new(),
            features: None,
            results: results.clone(),
        };
        let nets = |p: &Profiles| p.shown().map(|p| p.inputs.nets.join(" "));

        let mut profiles = Profiles::default();
        assert!(profiles.shown().is_none());
        for trace in [&["P", "N"][..], &["P"], &["CLK"], &["N", "P"]] {
            profiles.insert(of(trace));
            assert_eq!(nets(&profiles), Some(trace.join(" ")));
        }
        assert_eq!(profiles.items.len(), 3, "the pair is the same in either order");
        assert_eq!(profiles.shown, Some(0));
        profiles.show(&["OTHER".to_owned()]);
        assert!(profiles.shown().is_none(), "another trace's result isn't its own");
        assert_eq!(profiles.others().count(), 3);

        // The board is held once, until the stackup is edited
        assert!(std::sync::Arc::ptr_eq(profiles.copy_of(&board).unwrap().as_arc(), board.as_arc()));
        let mut edited = PcbBoard::clone(&board);
        edited.stackup.layers[0].thickness_m *= 2.0;
        assert!(profiles.copy_of(&edited).is_none());

        profiles.shown = Some(2);
        for left in [Some("P"), Some("N P"), None] {
            profiles.remove_shown();
            assert_eq!(nets(&profiles).as_deref(), left);
        }
        profiles.remove_shown();
    }
}
