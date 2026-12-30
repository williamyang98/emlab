//! The 2D Cross-Section tab: the electric field at the place that the timeline is at, in a cut or in a via.
//!
//! @design(trace_impedance)

use std::sync::Arc;

use electrostatic_2d::RunningSolve2d;
use electrostatic_2d_ui::Workbench2dData;
use visualiser_ui::ui::{self, Tone};

use super::{
    PcbImportPage,
    impedance::{Picked, SolvedProfile},
    results::shown_profile,
    timeline::{self, Timeline},
};
use pcb_features::{CutLine, ReferenceNets, SliceSignature, measure_cut};
use pcb_impedance::{CutScene, SolvedSliceInspector, ViaField};

/// Cuts whose fields are kept, so that going back and forth doesn't solve them again.
const MAX_KEPT: usize = 24;

struct SolvedCut {
    signature: SliceSignature,
    fields: Arc<SolvedSliceInspector>,
}

/// The fields of cuts, which are solved in the background when they are looked at.
#[derive(Default)]
pub(super) struct CutFields {
    kept: Vec<SolvedCut>,
    running: Option<(SliceSignature, RunningSolve2d<SolvedSliceInspector>)>,
    /// What was asked for last, and what it looks like.
    wanted: Option<(usize, SliceSignature)>,
    /// The last one that was there to show.
    shown: Option<Arc<SolvedSliceInspector>>,
    /// Why one couldn't be solved.
    failed: Option<(SliceSignature, String)>,
}

/// What [`CutFields::poll`] has for a cut.
enum CutState {
    Solved,
    /// The field that is shown is that of an earlier cut.
    Solving,
    Failed(String),
}

impl CutFields {
    /// Looks for the fields of one of the cuts of `solved`, and solves them if they aren't kept. While one is being
    /// solved, no other is started, so that dragging along the trace shows what can be solved in time.
    fn poll(&mut self, solved: &SolvedProfile, index: usize, ctx: &egui::Context) -> CutState {
        if let Some((signature, running)) = &mut self.running
            && let Some(result) = running.poll()
        {
            let signature = signature.clone();
            self.running = None;
            match result {
                Ok(fields) => {
                    if self.kept.len() == MAX_KEPT {
                        self.kept.remove(0);
                    }
                    let fields = Arc::new(fields);
                    self.shown = Some(fields.clone());
                    self.kept.push(SolvedCut { signature, fields });
                }
                Err(why) => self.failed = Some((signature, why)),
            }
        }

        let cut = &solved.results.samples[index];
        let (nets, config) = (solved.inputs.signal_nets(), &solved.inputs.config);
        let line = CutLine { center: cut.pos, direction: cut.cut_dir, layer: cut.layer, nets };
        let references = || ReferenceNets::new(&solved.board, config.trace.reference_nets.as_deref());
        if self.wanted.as_ref().is_none_or(|(i, _)| *i != index) {
            let Ok(layout) = measure_cut(&solved.board, &references(), line, config.cuts.half_width_m) else {
                return CutState::Failed("There is no cross-section here".to_owned());
            };
            self.wanted = Some((index, layout.signature));
        }
        let Some((_, wanted)) = &self.wanted else {
            return CutState::Solving;
        };
        // Cuts that look the same have the same field
        if let Some(kept) = self.kept.iter().find(|kept| kept.signature == *wanted) {
            self.shown = Some(kept.fields.clone());
            return CutState::Solved;
        }
        if let Some((_, why)) = self.failed.as_ref().filter(|(signature, _)| signature == wanted) {
            return CutState::Failed(why.clone());
        }
        if self.running.is_none() {
            let scene = CutScene::measure(&solved.board, &references(), line, &config.cuts);
            match scene.and_then(CutScene::prepare_fields) {
                Ok(solve) => {
                    let ctx = ctx.clone();
                    self.running = Some((wanted.clone(), solve.start(move || ctx.request_repaint())));
                }
                Err(e) => self.failed = Some((wanted.clone(), e.to_string())),
            }
        }
        CutState::Solving
    }
}

/// The fields of a via, by their index in `TraceProfileResults::via_fields`. Only a pair with a slot has the last one.
const VIA_VIEWS: [(&str, &str); 3] = [
    ("Side", "Around one barrel, with the heights marked that the selected part stands for"),
    ("From above", "Across the barrels and their return vias"),
    ("Antipad", "The slot round both barrels, from above. The model has round antipads that hold as much charge"),
];

impl PcbImportPage {
    pub(super) fn field_view_ui(&mut self, ui: &mut egui::Ui) {
        let nets = self.profile_inputs().nets;
        let solved = shown_profile(&self.profiles, self.running.as_ref(), &nets);
        let Some(solved) = solved.filter(|solved| !solved.results.samples.is_empty()) else {
            ui.centered_and_justified(|ui| {
                ui.weak("Calculate a trace on the Impedance tab first. Then this shows the field at every place along it.");
            });
            return;
        };
        let selected = self.selected();
        let is_outdated = self.is_outdated(solved);
        let problems: Vec<String> = self
            .board
            .import_problems
            .iter()
            .filter(|p| p.affects_results())
            .map(|p| format!("{p}. {}", p.effect()))
            .collect();

        let mut state = CutState::Solved;
        let mut view = 0;
        let mut views = 0;
        let mut marked_m = None;
        let mut without_field = false;
        let cut;
        let data = match selected {
            Picked::Slice(i) => {
                state = self.cut_fields.poll(solved, i, ui.ctx());
                cut = self.cut_fields.shown.clone().filter(|_| !matches!(state, CutState::Failed(_)));
                cut.as_deref().map(|cut| Workbench2dData {
                    scene: Some(&cut.scene),
                    discrete: &cut.discrete,
                    report: &cut.report,
                    solutions: &cut.solutions,
                })
            }
            Picked::Via(via) | Picked::ViaPart(via, _) => {
                let fields = &solved.results.via_fields[via];
                views = fields.len();
                view = self.via_view.min(views.saturating_sub(1));
                if let Picked::ViaPart(_, part) = selected {
                    let part = &solved.results.via_jumps[via].parts[part];
                    without_field = part.field().is_none();
                    marked_m = part.z_m.filter(|_| Some(view) == ViaField::Side.slice());
                }
                fields.get(view).map(|field| Workbench2dData {
                    scene: Some(&field.scene),
                    discrete: &field.discrete,
                    report: &field.mesh,
                    solutions: &field.solutions,
                })
            }
        };
        // Each has a size of its own, so a zoom into one doesn't fit another
        let kind = if views == 0 { None } else { Some(view) };
        if std::mem::replace(&mut self.field_kind, kind) != kind {
            self.viewport.reset_camera();
        }
        self.viewport.mark_heights(marked_m);

        let timeline = Timeline {
            solved,
            selected,
            tolerance: 0.01 * self.tolerance_pct,
            margins: timeline::DEFAULT_MARGINS,
        };
        let (mut picked, mut picked_view) = (None, None);
        let is_solving = matches!(state, CutState::Solving);
        self.viewport.ui_with_header(ui, data, is_solving, |ui| {
            picked = timeline.show(ui, |ui| {
                if is_outdated {
                    ui::tone_chip(ui, Tone::Warn, "Outdated").on_hover_text(
                        "The nets, settings or stackup have changed. Calculate the trace again.",
                    );
                }
                if !problems.is_empty() {
                    ui::tone_chip(ui, Tone::Warn, "Incomplete board").on_hover_text(problems.join("\n"));
                }
                // From the right
                for i in (0..views.min(VIA_VIEWS.len())).rev() {
                    let (name, help) = VIA_VIEWS[i];
                    if ui.selectable_label(i == view, name).on_hover_text(help).clicked() {
                        picked_view = Some(i);
                    }
                }
                if without_field {
                    ui::tone_chip(ui, Tone::Neutral, "No field").on_hover_text(
                        "This part is calculated without one of these fields. They show the via around it.",
                    );
                }
                match &state {
                    CutState::Solved => {}
                    CutState::Solving => {
                        ui.spinner().on_hover_text("Solving. The field is still that of an earlier cross-section.");
                    }
                    CutState::Failed(why) => {
                        ui::tone_chip(ui, Tone::Fail, "Not solved").on_hover_text(why);
                    }
                }
            });
        });
        if let Some(picked) = picked {
            self.select(picked);
        }
        if let Some(view) = picked_view {
            self.via_view = view;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impedance::ProfileInputs;
    use pcb_impedance::{ProfileConfig, analyze_trace_single_ended};
    use pcb_import::PcbBoard;

    #[test]
    fn cuts_that_look_the_same_are_solved_once_and_never_block() {
        let board = job_pool::Shared::new(PcbBoard::demo_4layer_single_ended());
        let config = ProfileConfig::default();
        let results = analyze_trace_single_ended(&board, "SIG1", &config).unwrap();
        let solved = SolvedProfile {
            inputs: ProfileInputs { nets: vec!["SIG1".into()], config },
            board,
            sections: Vec::new(),
            bounds: None,
            gaps: Vec::new(),
            stops: Vec::new(),
            results,
            waiting: Vec::new(),
            beside: Vec::new(),
            features: None,
        };
        let ctx = egui::Context::default();
        let mut fields = CutFields::default();
        let mut poll = |index| fields.poll(&solved, index, &ctx);
        assert!(matches!(poll(0), CutState::Solving), "it is solved in the background");
        let started = std::time::Instant::now();
        while !matches!(poll(0), CutState::Solved) {
            assert!(started.elapsed().as_secs() < 60, "it is never done");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(matches!(poll(1), CutState::Solved), "it looks like the first");
        let over_gap = (0..).find(|&i| solved.results.gap_at(i).is_some()).unwrap();
        assert!(matches!(poll(over_gap), CutState::Solving), "it has no plane below it");
        assert!(fields.shown.is_some(), "that of the earlier cut stays until then");
    }
}
