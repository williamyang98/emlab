//! The Impedance tab: what to calculate, and the columns around the board.

use gpu_common::profiler::{self, ProfileSession};
use job_pool::{JobHandle, Priority, Shared, submit_with};
use visualiser_ui::{
    solver_report::{SolverReport, SolverState, Starts},
    ui::{self, CalculateAction, Tone},
};

use super::{
    BOARD_MIN_WIDTH, InspectorLeftTab, PcbImportPage, overlay::GapShape, ports::Ports,
    search::Bounds, timeline::{self, Stop},
};
use pcb_features::{ChosenBy, PairMiss, SignalNets, TraceFeatures, plane_nets, reference::is_ground_name, reference_nets};
use pcb_impedance::{
    ImpedanceError, LumpedPlan, PlanTrace, ProfileConfig, TraceAnalysis, TraceProfileResults, TraceSection, TraceSegment,
    ViaField,
};
use pcb_import::PcbBoard;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TraceMode {
    SingleEnded,
    Differential,
}

/// What a trace profile is calculated from, besides the board.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ProfileInputs {
    /// One net, or the two of a pair.
    pub(super) nets: Vec<String>,
    pub(super) config: ProfileConfig,
}

impl ProfileInputs {
    pub(super) fn signal_nets(&self) -> SignalNets<'_> {
        SignalNets::of(&self.nets)
    }
}

pub(super) struct RunningProfile {
    pub(super) inputs: ProfileInputs,
    board: Shared<PcbBoard>,
    stage: Stage,
    /// The view moves to the trace once its path is known.
    is_to_be_shown: bool,
    /// The profiler records while there is one.
    _session: ProfileSession,
}

enum Stage {
    Planning(JobHandle<PlanTrace>),
    Solving {
        analysis: Box<TraceAnalysis>,
        /// What there is of it so far.
        partial: Box<SolvedProfile>,
    },
}

impl RunningProfile {
    /// What there is of it so far. `None` until its path is known.
    pub(super) fn partial(&self) -> Option<&SolvedProfile> {
        match &self.stage {
            Stage::Planning(_) => None,
            Stage::Solving { partial, .. } => Some(partial),
        }
    }

    fn features(&self) -> Option<Box<TraceFeatures>> {
        match &self.stage {
            Stage::Planning(_) => None,
            Stage::Solving { analysis, .. } => Some(Box::new(analysis.plan().features.clone())),
        }
    }

    /// The part that is done, from 0 to 1.
    fn progress(&self) -> f32 {
        match &self.stage {
            Stage::Planning(_) => 0.0,
            Stage::Solving { analysis, .. } => analysis.progress(),
        }
    }

    /// Takes what is done. Gives the results once that is everything.
    fn poll(&mut self, ctx: &egui::Context) -> Result<Option<TraceProfileResults>, ImpedanceError> {
        let on_progress = {
            let ctx = ctx.clone();
            move || ctx.request_repaint()
        };
        if let Stage::Planning(job) = &mut self.stage {
            let Some(plan) = job.try_take() else { return Ok(None) };
            let analysis = Box::new(TraceAnalysis::new(plan?));
            let partial = Box::new(SolvedProfile::partial(&self.inputs, &self.board, &analysis));
            self.stage = Stage::Solving { analysis, partial };
        }
        let Stage::Solving { analysis, partial } = &mut self.stage else { return Ok(None) };
        let before = analysis.progress();
        if analysis.poll(on_progress)? {
            return analysis.results().map(Some);
        }
        if analysis.progress() != before {
            **partial = SolvedProfile::partial(&self.inputs, &self.board, analysis);
        }
        Ok(None)
    }
}

fn beside_of(analysis: &TraceAnalysis) -> Vec<(LumpedPlan, bool)> {
    analysis.beside().map(|(lumped, is_solved)| (lumped.clone(), is_solved)).collect()
}

pub(super) struct SolvedProfile {
    pub(super) inputs: ProfileInputs,
    /// The board as it was then: its stackup can be edited since.
    pub(super) board: Shared<PcbBoard>,
    /// Around the whole trace. `None` if it has no length.
    pub(super) bounds: Option<Bounds>,
    pub(super) results: TraceProfileResults,
    /// What the trace was found to be made of. `None` until it is solved.
    pub(super) features: Option<Box<TraceFeatures>>,
    pub(super) sections: Vec<TraceSection>,
    /// For each of its gaps in a plane.
    pub(super) gaps: Vec<GapShape>,
    /// What the timeline steps through.
    pub(super) stops: Vec<Stop>,
    /// What comes after them and isn't solved yet.
    pub(super) waiting: Vec<TraceSegment>,
    /// The pads, branches and gaps while it is being solved, and whether they are.
    pub(super) beside: Vec<(LumpedPlan, bool)>,
}

impl SolvedProfile {
    pub(super) fn new(
        inputs: ProfileInputs,
        board: Shared<PcbBoard>,
        bounds: Option<Bounds>,
        results: TraceProfileResults,
    ) -> Self {
        Self {
            inputs,
            board,
            bounds,
            sections: results.sections(),
            gaps: results.plane_gaps.iter().map(GapShape::new).collect(),
            stops: timeline::stops(&results),
            waiting: Vec::new(),
            beside: Vec::new(),
            features: None,
            results,
        }
    }

    /// What there is of `analysis` so far.
    fn partial(inputs: &ProfileInputs, board: &Shared<PcbBoard>, analysis: &TraceAnalysis) -> Self {
        Self {
            waiting: analysis.waiting().to_vec(),
            beside: beside_of(analysis),
            ..Self::new(inputs.clone(), board.clone(), analysis.plan().bounds_m(), analysis.partial())
        }
    }

    /// The TDR and the S-parameters come last, as they need the whole path.
    pub(super) fn is_complete(&self) -> bool {
        !self.results.tdr_by_distance_mm.is_empty()
    }

    /// The name of a row of the stackup.
    pub(super) fn layer_name(&self, row: usize) -> &str {
        self.board.stackup.layers.get(row).map_or("?", |layer| layer.name.as_str())
    }
}

/// A place along the trace that can be selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Picked {
    Slice(usize),
    /// A via as a whole.
    Via(usize),
    /// One of the parts of a via.
    ViaPart(usize, usize),
}

impl PcbImportPage {
    /// What the timeline is at, and the panels are about. There has to be a result.
    pub(super) fn selected(&self) -> Picked {
        match (self.selected_via, self.selected_part) {
            (None, _) => Picked::Slice(self.selected_slice_idx),
            (Some(via), None) => Picked::Via(via),
            (Some(via), Some(part)) => Picked::ViaPart(via, part),
        }
    }

    pub(super) fn select(&mut self, picked: Picked) {
        self.is_focused = true;
        match picked {
            Picked::Slice(index) => self.select_slice(index),
            Picked::Via(index) => self.select_via(Some(index)),
            Picked::ViaPart(via, part) => {
                self.select_via(Some(via));
                self.selected_part = Some(part);
                let field = self.solved().and_then(|solved| solved.results.via_jumps[via].parts[part].field());
                if let Some(view) = field.and_then(ViaField::slice) {
                    self.via_view = view;
                }
            }
        }
    }

    pub(super) fn auto_select_nets(&mut self) {
        self.ports = Ports::default();
        let nets = self.signal_nets();
        let pairs = &self.patterns.pairs;
        if let Some(pair) = pairs.iter().find(|pair| pair.chosen_by == ChosenBy::Names).or(pairs.first()) {
            self.mode = TraceMode::Differential;
            [self.net_primary, self.net_secondary] = pair.nets.clone();
            self.target_z0_ohms = 100.0;
            return;
        }
        self.mode = TraceMode::SingleEnded;
        self.net_primary = nets.first().cloned().unwrap_or_default();
        self.net_secondary = nets.get(1).cloned().unwrap_or_default();
        self.target_z0_ohms = 50.0;
    }

    /// The nets that a trace can be of.
    pub(super) fn signal_nets(&self) -> Vec<String> {
        let mut nets = self.board.net_names();
        nets.retain(|n| !is_ground_name(n));
        nets
    }

    pub(super) fn profile_inputs(&self) -> ProfileInputs {
        let mut config = self.config.clone();
        config.trace.target_z0_ohms = Some(self.target_z0_ohms);
        config.trace.ends = self.ports.ends();
        config.trace.range_m = self.ports.range_m();
        let mut nets = vec![self.net_primary.clone()];
        if self.mode == TraceMode::Differential {
            nets.push(self.net_secondary.clone());
        }
        ProfileInputs { nets, config }
    }

    pub(super) fn start_analysis(&mut self, ctx: &egui::Context) {
        let inputs = self.profile_inputs();
        let session = profiler::session(format!("Trace: {}", inputs.nets.join(" / ")));
        let copy = self.profiles.copy_of(&self.board);
        let board = copy.unwrap_or_else(|| self.board.clone().into());
        let plan = PlanTrace { board: board.clone(), nets: inputs.nets.clone(), config: inputs.config.clone() };
        let ctx = ctx.clone();
        let job = submit_with(Priority::First, plan).on_done(move || ctx.request_repaint());
        // With other settings for the same trace, the view stays as it was set
        let is_to_be_shown = self.solved().is_none_or(|shown| {
            let (shown, wanted) = (&shown.inputs, &inputs);
            shown.nets != wanted.nets || shown.config.trace.ends != wanted.config.trace.ends
        });
        let stage = Stage::Planning(job);
        self.running = Some(RunningProfile { inputs, board, stage, is_to_be_shown, _session: session });
        self.profile_error = None;
        self.clear_selection();
    }

    /// Takes what is solved of the running profile. Call it in each frame.
    pub(super) fn poll_analysis(&mut self, ctx: &egui::Context) {
        if self.running.is_none() {
            return;
        }
        let chosen = self.profile_inputs().nets;
        let Some(running) = &mut self.running else {
            return;
        };
        let progress = running.poll(ctx);
        if running.is_to_be_shown
            && let Some(bounds) = running.partial().map(|partial| partial.bounds)
        {
            running.is_to_be_shown = false;
            if running.inputs.nets == chosen {
                self.focus = bounds;
            }
        }
        match progress {
            Ok(None) => {}
            Ok(Some(results)) => {
                let Some(running) = self.running.take() else { return };
                let bounds = running.partial().and_then(|partial| partial.bounds);
                let features = running.features();
                let solved = SolvedProfile::new(running.inputs, running.board, bounds, results);
                self.profiles.insert(SolvedProfile { features, ..solved });
                self.levels.structures.forget_ignored();
                // Others may have been chosen since. What is selected stays, as it was in the partial results
                self.profiles.show(&self.profile_inputs().nets);
            }
            Err(e) => {
                self.running = None;
                self.profile_error = Some(e.to_string());
                self.clear_selection();
            }
        }
    }

    pub(super) fn select_via(&mut self, via: Option<usize>) {
        self.selected_via = via;
        self.selected_part = None;
    }

    pub(super) fn select_slice(&mut self, index: usize) {
        self.select_via(None);
        self.selected_slice_idx = index;
    }

    pub(super) fn impedance_tab_ui(&mut self, ui: &mut egui::Ui) {
        const RESULTS_MIN_WIDTH: f32 = 290.0;
        ui::Split::left("pcb_impedance:layers")
            .default_size(250.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH + RESULTS_MIN_WIDTH)
            .show(ui, |ui| {
                self.board_tabs_ui(ui, &[InspectorLeftTab::Layers, InspectorLeftTab::Search]);
            });
        ui::Split::right("pcb_impedance:results")
            .default_size(330.0)
            .min_size(RESULTS_MIN_WIDTH)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| self.results_column_ui(ui));
        ui::main_area(ui, |ui| {
            ui::Split::bottom("pcb_impedance:plots")
                .default_size(0.42 * ui.available_height())
                .min_size(270.0)
                .leave(220.0)
                .show(ui, |ui| self.plots_ui(ui));
            ui::main_area(ui, |ui| self.board_canvas_ui(ui, true));
        });
    }

    /// The trace to calculate, the details of what is selected, and what to know about the result.
    fn results_column_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel_stack(ui, "pcb_impedance:results_scroll", |ui| {
            self.trace_controls_ui(ui);
            self.incomplete_board_ui(ui);
            self.results_list_ui(ui);
            self.details_ui(ui);
            self.warnings_ui(ui);
        });
    }

    /// With the target that is usual for it.
    pub(super) fn set_mode(&mut self, mode: TraceMode) {
        if self.mode != mode {
            self.mode = mode;
            self.target_z0_ohms = if mode == TraceMode::Differential { 100.0 } else { 50.0 };
        }
    }

    /// Shows what there is of the nets that were just chosen.
    pub(super) fn nets_changed(&mut self) {
        self.ports = Ports::default();
        self.clear_highlight();
        self.show_profile_of_nets();
    }

    fn trace_controls_ui(&mut self, ui: &mut egui::Ui) {
        let nets_before = self.profile_inputs().nets;
        ui::panel(ui, "Trace", |ui| {
            ui.horizontal(|ui| {
                for (mode, name) in [(TraceMode::SingleEnded, "Single-Ended"), (TraceMode::Differential, "Differential")] {
                    if ui.selectable_label(self.mode == mode, name).clicked() {
                        self.set_mode(mode);
                    }
                }
            });
            let is_pair = self.mode == TraceMode::Differential;

            let nets = self.signal_nets();
            let net_before = self.net_primary.clone();
            let (label, help) = if is_pair {
                ("Net +", "The positive net of the pair. Its partner is picked if one was found beside it.")
            } else {
                ("Net", "The net whose trace is followed from end to end, through its vias")
            };
            net_row(ui, label, help, &nets, &mut self.net_primary);
            if is_pair {
                if self.net_primary != net_before
                    && let Some(pair) = self.patterns.pair_of(&self.net_primary)
                    && let Some(partner) = pair.nets.iter().find(|net| **net != self.net_primary)
                {
                    self.net_secondary = partner.clone();
                }
                let help = "The negative net of the pair. It has to run beside the positive one.";
                net_row(ui, "Net −", help, &nets, &mut self.net_secondary);
                let is_chosen = |miss: &&PairMiss| miss.nets.contains(&self.net_secondary);
                if let Some(miss) = self.patterns.misses_of(&self.net_primary).find(is_chosen) {
                    ui.add(egui::Label::new(egui::RichText::new(format!("Not found as a pair: {}.", miss.reason)).weak()).wrap());
                }
            }
            self.ports_ui(ui);
            ui::setting_row(
                ui,
                "Target",
                "The impedance the trace should have. It is also that of the ports.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.target_z0_ohms)
                            .speed(0.5)
                            .range(10.0..=200.0)
                            .suffix(" Ω"),
                    )
                },
            );
            ui::setting_row(
                ui,
                "Tolerance",
                "How far from the target the impedance may be. Most board makers promise 10 %.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.tolerance_pct)
                            .speed(0.1)
                            .range(1.0..=50.0)
                            .prefix("± ")
                            .suffix(" %"),
                    )
                },
            );
            let mut step_mm = self.config.cuts.sample_step_m * 1e3;
            let step = ui::setting_row(
                ui,
                "Sample step",
                "Distance between cross-sections. Anything shorter along the trace can be missed. \
                 Where the cross-section changes is found to 1/16 of it.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut step_mm)
                            .speed(0.05)
                            .range(0.1..=5.0)
                            .suffix(" mm"),
                    )
                },
            );
            if step.changed() {
                self.config.cuts.sample_step_m = step_mm * 1e-3;
            }
            self.reference_nets_ui(ui);
            let mut ignored_pct = self.config.trace.tolerance * 1e2;
            let ignored = ui::setting_row(
                ui,
                "Ignore below",
                "Leaves out copper, pads and branches that change the impedance by less than this, all at one place together. The \
                 Structures level of the Board Inspector lists them. With 0 %, everything is solved, in about half the time.",
                |ui| {
                    ui.add(egui::DragValue::new(&mut ignored_pct).speed(0.05).range(0.0..=20.0).max_decimals(2).suffix(" %"))
                },
            );
            if ignored.changed() {
                self.config.trace.tolerance = ignored_pct * 1e-2;
            }

            ui.add_space(6.0);
            let valid = self.check_trace();
            let right_to_left = egui::Layout::right_to_left(egui::Align::Center);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 28.0), right_to_left, |ui| {
                match ui::calculate_button(ui, self.running.is_some(), &valid) {
                    Some(CalculateAction::Calculate) => self.start_analysis(ui.ctx()),
                    Some(CalculateAction::Cancel) => {
                        self.running = None;
                        // An earlier result shows again, which can be shorter
                        self.clear_selection();
                    }
                    None => {}
                }
                if let Some(running) = &self.running {
                    ui.add(ui::progress_bar(running.progress()));
                }
            });
            if let Some(error) = &self.profile_error {
                ui::tone_label(ui, Tone::Fail, error);
            }
        });
        if self.profile_inputs().nets != nets_before {
            self.nets_changed();
        }
    }

    /// Why the trace that is chosen can't be calculated.
    fn check_trace(&self) -> Result<(), String> {
        let is_pair = self.mode == TraceMode::Differential;
        if self.net_primary.is_empty() {
            Err("Select a signal net".to_owned())
        } else if is_pair && self.net_secondary.is_empty() {
            Err("Select both + and − nets".to_owned())
        } else if is_pair && self.net_primary == self.net_secondary {
            Err("Select two different nets".to_owned())
        } else if let Some(missing) = self.ports.missing() {
            Err(format!("Click a pad of the net for port {}", missing + 1))
        } else {
            Ok(())
        }
    }

    /// How the profile of the chosen trace is doing.
    pub(super) fn report(&self) -> SolverReport {
        let state = if let Some(running) = &self.running {
            let now = self.profile_inputs();
            let is_of_now = running.inputs == now && running.board.stackup == self.board.stackup;
            let other = || match running.inputs.nets == now.nets {
                true => "the settings or stackup from before".to_owned(),
                false => running.inputs.nets.join(" / "),
            };
            SolverState::Running {
                fraction: Some(running.progress()),
                is_paused: false,
                other: (!is_of_now).then(other),
            }
        } else if let Err(why) = self.check_trace() {
            SolverState::Impossible(why)
        } else if let Some(why) = &self.profile_error {
            SolverState::Failed(why.clone())
        } else {
            match self.solved() {
                None => SolverState::NotStarted,
                Some(solved) if self.is_outdated(solved) => {
                    SolverState::Outdated("the settings or the stackup".to_owned())
                }
                Some(_) => SolverState::Done,
            }
        };
        SolverReport { name: "Impedance", is_quick: false, starts: Starts::With("Calculate"), state }
    }

    /// Which nets count as ground.
    fn reference_nets_ui(&mut self, ui: &mut egui::Ui) {
        let label = self.config.trace.reference_nets.as_ref().map_or("automatic".to_owned(), |nets| nets.join(", "));
        ui::setting_row(
            ui,
            "Ground nets",
            "The nets that carry the return current: ground, and the supplies that capacitors tie to it. \
             Planes of other nets float.",
            |ui| {
                egui::ComboBox::from_id_salt("pcb_import:reference_nets")
                    .width(ui.available_width().min(180.0))
                    .selected_text(label)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show_ui(ui, |ui| {
                        let automatic = reference_nets(&self.board);
                        let mut chosen = self.config.trace.reference_nets.clone().unwrap_or_else(|| automatic.clone());
                        let mut nets = plane_nets(&self.board);
                        nets.extend(automatic.iter().chain(&chosen).cloned());
                        nets.sort();
                        nets.dedup();
                        for net in nets {
                            let mut is_chosen = chosen.contains(&net);
                            if ui::checkbox(ui, &mut is_chosen, &net).changed() {
                                chosen.retain(|name| *name != net);
                                if is_chosen {
                                    chosen.push(net);
                                    chosen.sort();
                                }
                            }
                        }
                        self.config.trace.reference_nets = (chosen != automatic).then_some(chosen);
                    })
                    .response
            },
        );
    }
}

fn net_row(ui: &mut egui::Ui, label: &str, help: &str, nets: &[String], net: &mut String) {
    ui::setting_row(ui, label, help, |ui| {
        egui::ComboBox::from_id_salt(label)
            .selected_text(net.as_str())
            .show_ui(ui, |ui| {
                for n in nets {
                    ui.selectable_value(net, n.clone(), n);
                }
            })
            .response
    });
}
