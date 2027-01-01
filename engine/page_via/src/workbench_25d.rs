//! The 2.5D Workbench: the circuit of the via, the fields that its values come from, and how each was worked out.
//!
//! @design(solver/via_25d#looking-at-the-circuit)

use electrostatic_2d_ui::{Viewport2d, Workbench2dData};
use pcb_stackup::LengthUnit;
use via_25d::{GUIDE_STEP, SolvedSlice2d, Via25dResults, ViaField, ViaPart, ViaPartKind};
use via_design::{FeedEnd, ViaConfig, ViaSearchParam};
use visualiser_ui::ui::{self, Tone};

use crate::{
    ViaPage,
    circuit_strip::{CircuitStrip, Pick},
    part_fields::{MeasuredGuide, TraceFields},
};

/// So that the panels below it don't move with every part.
const DETAILS_MIN_HEIGHT: f32 = 300.0;
const MAX_MOVERS: usize = 6;
/// Less than this would show as 0.0.
const MIN_OHMS: f64 = 0.05;

/// A field that can be shown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FieldView {
    #[default]
    Side,
    Core,
    /// Across a slot, if a pair has one.
    Antipad,
    Trace(FeedEnd),
}

impl FieldView {
    const ALL: [Self; 5] =
        [Self::Side, Self::Core, Self::Antipad, Self::Trace(FeedEnd::Entry), Self::Trace(FeedEnd::Exit)];

    fn of(field: ViaField) -> Self {
        match field {
            ViaField::Side => Self::Side,
            ViaField::Core => Self::Core,
            ViaField::Trace(end) => Self::Trace(end),
        }
    }

    fn name_and_help(self) -> (&'static str, &'static str) {
        match self {
            Self::Side => ("Side", "Around one barrel. The capacitances of the pads and planes come from it"),
            Self::Core => {
                ("Core", "Across the barrels and return vias, from above. The impedance of the barrel comes from it")
            }
            Self::Antipad => (
                "Antipad",
                "The slot round both barrels, from above. The circuit has round antipads that hold as much charge",
            ),
            Self::Trace(FeedEnd::Entry) => ("In trace", "Across the trace from port 1"),
            Self::Trace(FeedEnd::Exit) => ("Out trace", "Across the trace to port 2"),
        }
    }

    /// Where it is in [`Via25dResults::slices`]. `None` for a trace.
    fn slice(self) -> Option<usize> {
        match self {
            Self::Side => ViaField::Side.slice(),
            Self::Core => ViaField::Core.slice(),
            Self::Antipad => Some(2),
            Self::Trace(_) => None,
        }
    }
}

/// The part that is selected. It stays selected when the design changes, if the new circuit has it too.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PartKey {
    kind: std::mem::Discriminant<ViaPartKind>,
    layer: usize,
}

impl PartKey {
    fn of(part: &ViaPart) -> Self {
        Self { kind: std::mem::discriminant(&part.kind), layer: part.layer }
    }
}

#[derive(Default)]
pub struct Workbench25d {
    viewport: Viewport2d,
    /// What was chosen, which can still be on its way.
    view: FieldView,
    /// What is on the canvas.
    shown: FieldView,
    selected: Option<PartKey>,
    traces: TraceFields,
    guide: MeasuredGuide,
}

impl Workbench25d {
    pub fn view(&self) -> FieldView {
        self.view
    }

    /// The heights that are marked in the field, if any are.
    pub fn marked_heights(&self) -> Option<[f64; 2]> {
        self.viewport.marked_heights()
    }

    /// Whether the chosen field is on the canvas.
    pub fn is_shown(&self) -> bool {
        self.view == self.shown
    }

    fn select(&mut self, parts: &[ViaPart], pick: Pick) {
        let part = match pick {
            Pick::Part(i) => parts.get(i),
            Pick::Nothing => None,
        };
        self.selected = part.map(PartKey::of);
        if let Some(field) = part.and_then(ViaPart::field) {
            self.view = FieldView::of(field);
        }
    }

    /// The index of the selected part in the circuit.
    fn selected_in(&self, parts: &[ViaPart]) -> Option<usize> {
        parts.iter().position(|part| Some(PartKey::of(part)) == self.selected)
    }

    /// Everything below the view bar. `add_header` goes right above the circuit.
    fn ui(
        &mut self,
        ui: &mut egui::Ui,
        results: Option<&Via25dResults>,
        is_solving: bool,
        unit: LengthUnit,
        add_header: impl FnOnce(&mut egui::Ui),
    ) {
        let Some(results) = results else {
            self.viewport.ui_with_header(ui, None, is_solving, add_header);
            return;
        };
        let parts = results.circuit();
        let index = self.selected_in(&parts);
        // Only a pair with a slot has the view of its antipad
        if self.view.slice().is_some_and(|i| i >= results.slices.len()) {
            self.view = FieldView::Side;
        }
        let ctx = ui.ctx().clone();
        let repaint = move || ctx.request_repaint();
        if let FieldView::Trace(end) = self.view {
            self.traces.follow(results, end, repaint.clone());
        }
        if index.is_some() {
            self.guide.follow(&results.config, repaint);
        }

        // What was there before stays until the field of a trace is solved
        let kept = |view: FieldView| -> Option<&SolvedSlice2d> {
            match view {
                FieldView::Trace(end) => self.traces.get(end),
                view => results.slices.get(view.slice()?),
            }
        };
        let [wanted, before] = [self.view, self.shown].map(kept);
        let field = wanted.or(before).or(results.slices.first());
        let shown = if wanted.is_some() { self.view } else { self.shown };
        if shown != self.shown {
            // Each has a size of its own, so a zoom into one doesn't fit another
            self.viewport.reset_camera();
        }
        self.shown = shown;
        let part = index.map(|i| &parts[i]);
        self.viewport.mark_heights(part.and_then(|part| part.z_m).filter(|_| {
            shown == FieldView::Side && part.and_then(ViaPart::field) == Some(ViaField::Side)
        }));

        let data = field.map(|field| Workbench2dData {
            scene: Some(&field.scene),
            discrete: &field.discrete,
            report: &field.mesh,
            solutions: &field.solutions,
        });
        let trace_state = match self.view {
            FieldView::Trace(end) => self.traces.state(&results.config, end),
            _ => Some(Ok(())),
        };
        let is_turned_over = matches!(shown, FieldView::Trace(end) if results.config.via.is_feed_turned_over(end));
        let (mut picked, mut view) = (None, self.view);
        let add_header = |ui: &mut egui::Ui| {
            add_header(ui);
            picked = CircuitStrip { via: &results.config.via, parts: &parts, selected: index }.show(ui);
            let views = FieldView::ALL.into_iter().filter(|v| v.slice().is_none_or(|i| i < results.slices.len()));
            ui::page_tabs_sides(
                ui,
                |ui| {
                    for this in views {
                        let (name, help) = this.name_and_help();
                        if ui::tab(ui, this == view, name).on_hover_text(help).clicked() {
                            view = this;
                        }
                    }
                },
                |ui| {
                    match trace_state {
                        None => {
                            ui.spinner().on_hover_text("Solving the field across the trace");
                        }
                        Some(Err(why)) => {
                            ui::tone_chip(ui, Tone::Fail, "Not solved").on_hover_text(why);
                        }
                        Some(Ok(())) => {}
                    }
                    if is_turned_over {
                        ui::tone_chip(ui, Tone::Neutral, "Turned over")
                            .on_hover_text("The bottom of the board is up here. This gives the same line.");
                    }
                    if part.is_some_and(|part| part.field().is_none()) {
                        ui::tone_chip(ui, Tone::Neutral, "No field").on_hover_text(
                            "The value of this part is from a formula. The fields show the via around it.",
                        );
                    }
                },
            );
        };
        let guide = &self.guide;
        let add_details = |ui: &mut egui::Ui| match index {
            Some(i) => details_ui(ui, results, &parts, i, guide, unit),
            None => {
                ui::panel(ui, "Circuit Part", |ui| {
                    ui.set_min_height(DETAILS_MIN_HEIGHT);
                    ui.weak("Click a part of the circuit to see how its value was worked out, which sizes move it, and \
                             where it shows in the TDR.");
                });
            }
        };
        self.viewport.ui_with_panels(ui, data, is_solving, add_header, add_details);
        self.view = view;
        if let Some(pick) = picked {
            self.select(&parts, pick);
        }
    }
}

fn detail_row(ui: &mut egui::Ui, label: &str, value: &str) {
    egui::Sides::new().height(18.0).shrink_left().truncate().show(ui, |ui| ui.label(label), |ui| ui.label(value));
}

/// The panel with the part `index` of the circuit.
fn details_ui(
    ui: &mut egui::Ui,
    results: &Via25dResults,
    parts: &[ViaPart],
    index: usize,
    guide: &MeasuredGuide,
    unit: LengthUnit,
) {
    let (via, part) = (&results.config.via, &parts[index]);
    ui::panel(ui, &part.title(via), |ui| {
        ui.set_min_height(DETAILS_MIN_HEIGHT);
        ui.spacing_mut().item_spacing.y = 2.0;
        let working = results.working(part, unit);
        for (name, value) in &working.inputs {
            detail_row(ui, name, value);
        }
        ui.separator();
        egui::Sides::new().height(18.0).show(ui, |ui| ui.strong("In the circuit"), |ui| ui.strong(part.value()));
        ui.weak(working.how);

        ui.add_space(12.0);
        ui.strong("Moved by");
        let guide = match guide.of(&results.config) {
            None => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak("Trying each size");
                });
                return;
            }
            Some(Err(why)) => {
                ui.weak(why);
                return;
            }
            Some(Ok(guide)) => guide,
        };
        let mut movers = guide.movers(index);
        movers.retain(|(_, moved)| moved.peak.ohms.abs() >= MIN_OHMS);
        let percent = 100.0 * GUIDE_STEP;
        if movers.is_empty() {
            ui.weak("No size moves it enough to see in the TDR.");
        } else {
            let title = format!("Size, {percent:.0} % larger");
            mover_row(ui, |ui| ui.weak(title), ["Value", "TDR"].map(egui::RichText::new));
        }
        for (size, moved) in movers.iter().take(MAX_MOVERS) {
            let mut label = symbol_and_name(size.param, via);
            // There was no room to make it larger
            if size.after_m < size.before_m {
                label.push_str(" (smaller)");
            }
            let tdr = format!("{:+.1} Ω", moved.peak.ohms).replace('-', "−");
            let values = [moved.before.change_to(&moved.after, unit), tdr];
            mover_row(ui, |ui| ui.label(&label).on_hover_text(&label), values.map(egui::RichText::new));
        }
        if let Some(shows) = guide.shows(index) {
            ui.add_space(12.0);
            ui.strong("Shows in the TDR");
            let ohms = format!("{:+.1}", shows.ohms).replace('-', "−");
            let text = if shows.ohms.abs() < MIN_OHMS {
                "It hardly does.".to_owned()
            } else {
                format!("{percent:.0} % more of it is {ohms} Ω {}.", shows.place.label())
            };
            ui.label(text);
        }
    });
}

/// The symbol first, as it tells sizes apart when there is no room for the rest: "Dp  Pad diameter".
fn symbol_and_name(param: ViaSearchParam, via: &ViaConfig) -> String {
    let (symbol, label) = (param.symbol(via), param.label(via));
    format!("{symbol}  {}", label.strip_suffix(&symbol).unwrap_or(&label).trim_end())
}

/// A name, and two numbers in columns at the right.
fn mover_row(ui: &mut egui::Ui, add_name: impl FnOnce(&mut egui::Ui) -> egui::Response, values: [egui::RichText; 2]) {
    egui::Sides::new().height(18.0).shrink_left().truncate().show(ui, add_name, |ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for value in values.into_iter().rev() {
            let right = egui::Layout::right_to_left(egui::Align::Center);
            ui.allocate_ui_with_layout(egui::vec2(62.0, 18.0), right, |ui| {
                ui.set_min_width(62.0);
                ui.label(value);
            });
        }
    });
}

impl ViaPage {
    pub fn workbench_25d(&self) -> &Workbench25d {
        &self.workbench_25d
    }

    pub(crate) fn workbench_25d_ui(&mut self, ui: &mut egui::Ui) {
        // Taken out, as it is drawn while the results are borrowed
        let mut workbench = std::mem::take(&mut self.workbench_25d);
        let mut is_done = false;
        let inspected = self.inspected_cuts().is_some().then(|| self.inspected_run()).flatten();
        // Of the run that is looked at, or else of the design
        let results = self.inspected_cuts().map(|(_, results)| results).or(self.cuts.results());
        workbench.ui(ui, results, self.cuts.is_solving(), self.designer.unit, |ui| {
            if let Some((name, changes, _)) = &inspected {
                is_done = Self::inspection_bar(ui, name, changes);
            }
        });
        self.workbench_25d = workbench;
        if is_done {
            self.back_to_design();
        }
    }
}
