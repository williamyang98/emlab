//! The structures of the chosen trace, drawn over the board: what each part of it is electrically, which elements it was made
//! from, and what no structure has.
//!
//! @design(pcb_visualisation)

use egui::{Color32, Painter, Sense, Stroke, Vec2};
use job_pool::{Job, JobContext, JobError, JobHandle, Priority, Shared, submit_with};
use serde::{Deserialize, Serialize};
use visualiser_ui::ui::{self, Tone, icons};

use super::{
    PageSubTab, PcbImportPage, count,
    draw::BoardColors,
    elements::{Found, Kind, Level},
    levels::{MissRow, Wanted, draw_near_miss, facts_ui, layer_name, list_ui, near_misses_ui, place, short_name, view_around},
    overlay::BoardView,
    route::{along_text, mm, stub_name},
    search::Bounds,
};
use pcb_features::{
    ElementId, OverOpening, Part, PartRole, Rest, Structure, StructureId, StructureKind, Structures, StubKind, TraceConfig,
    TraceFeatures, TraceSetup, ViaFeature, WayFeature, ignored::{IgnoredStretch, stretches_of},
};
use pcb_import::PcbBoard;
use pcb_stackup::PcbStackup;

/// What a trace is made of between its ports, and what that was made from.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct FoundStructures {
    pub(super) features: TraceFeatures,
    pub(super) structures: Structures,
}

impl FoundStructures {
    fn structure(&self, id: StructureId) -> Option<&Structure> {
        self.structures.get(id)
    }

    /// The openings that no structure has, with their number in the list of the trace and why.
    fn openings_left(&self) -> impl Iterator<Item = (usize, &OverOpening, &'static str)> {
        let all = self.features.openings.iter().enumerate();
        all.filter_map(|(i, one)| Some((i, one, one.role.reason()?)))
    }

    fn n_left(&self) -> usize {
        self.openings_left().count() + self.structures.rest.len()
    }
}

/// Which trace the structures are of.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct StructuresOf {
    nets: Vec<String>,
    config: TraceConfig,
    stackup: PcbStackup,
}

/// Finds the structures of a trace, which takes too long for one frame.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct FindStructures {
    board: Shared<PcbBoard>,
    of: StructuresOf,
}

impl Job for FindStructures {
    const NAME: &'static str = "find the structures of a trace";
    type Output = FoundStructures;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<FoundStructures, JobError<String>> {
        let StructuresOf { nets, config, .. } = &self.of;
        let find = || {
            let setup = match nets.as_slice() {
                [p, n] => TraceSetup::differential(&self.board, p, n, config)?,
                nets => TraceSetup::single_ended(&self.board, nets.first().map_or("", String::as_str), config)?,
            };
            let features = TraceFeatures::find(&self.board, &setup)?;
            let structures = Structures::of(&features, &pcb_features::Elements::find(&self.board));
            Ok(FoundStructures { features, structures })
        };
        find().map_err(|e: pcb_features::FeatureError| JobError::Failed(e.to_string()))
    }
}

/// What a click picks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum InTrace {
    Structure(StructureId),
    /// One of [`TraceFeatures::openings`] that no structure has.
    Opening(usize),
    /// One of [`Structures::rest`].
    Rest(usize),
    /// One of the stretches of what the impedance was solved without, see [`PcbImportPage::ignored`].
    Ignored(usize),
}

/// The structures of the trace that is chosen, and what was picked of them.
#[derive(Default)]
pub(super) struct StructureView {
    of: Option<StructuresOf>,
    running: Option<JobHandle<FindStructures>>,
    found: Option<Result<Box<FoundStructures>, String>>,
    /// All that is under the pointer, the most likely first.
    hovered: Vec<InTrace>,
    pub(super) selected: Option<InTrace>,
}

impl StructureView {
    pub(super) fn clear_selection(&mut self) {
        self.selected = None;
    }

    /// Clears the selection if it is of a profile that isn't the newest any more.
    pub(super) fn forget_ignored(&mut self) {
        self.selected = self.selected.filter(|one| !matches!(one, InTrace::Ignored(_)));
    }

    pub(super) fn found(&self) -> Option<&FoundStructures> {
        self.found.as_ref()?.as_ref().ok().map(|found| &**found)
    }

    pub(super) fn error(&self) -> Option<&str> {
        self.found.as_ref()?.as_ref().err().map(String::as_str)
    }

    /// The one under the pointer. What is selected stays that while the pointer is on it.
    fn hovered(&self) -> Option<InTrace> {
        self.selected.filter(|one| self.hovered.contains(one)).or(self.hovered.first().copied())
    }

    /// Selects what is under the pointer. Another click there goes on to what else is in the same place.
    fn click(&mut self) {
        let behind = self.selected.and_then(|one| self.hovered.iter().position(|other| *other == one));
        self.selected = self.hovered.get(behind.map_or(0, |i| i + 1)).copied();
    }
}

/// One of them, and many.
fn kind_names(kind: StructureKind) -> [&'static str; 2] {
    match kind {
        StructureKind::Line => ["Line", "Lines"],
        StructureKind::Transition => ["Change of Layer", "Changes of Layer"],
        StructureKind::Pad => ["Pad on the Way", "Pads on the Way"],
        StructureKind::Branch => ["Branch", "Branches"],
        StructureKind::Gap => ["Gap", "Gaps"],
    }
}

fn kind_color(kind: StructureKind, colors: &BoardColors) -> Color32 {
    match kind {
        StructureKind::Line => colors.pair,
        StructureKind::Transition => colors.via_jump,
        StructureKind::Pad => Kind::Pad.color(colors),
        StructureKind::Branch => colors.stub,
        StructureKind::Gap => colors.plane_gap,
    }
}

/// What it is, for a list or beside the pointer.
fn structure_name(board: &PcbBoard, features: &TraceFeatures, structure: &Structure) -> String {
    let on = |row: usize| layer_name(board, row);
    match structure.id {
        StructureId::Way(i) => match features.way.get(i) {
            Some(WayFeature::Via(via)) => format!("Via to {}", on(via.jump.exit_layer)),
            _ => format!("Line on {}", on(structure.layer)),
        },
        StructureId::Stub(i) => features.stubs.get(i).map_or_else(String::new, stub_name),
        StructureId::Gap(i) => {
            features.plane_gaps.get(i).map_or_else(String::new, |gap| format!("Gap in {}", on(gap.layer)))
        }
    }
}

/// How a trace uses an element, for the panel of that element.
pub(super) fn use_name(kind: StructureKind, role: PartRole) -> &'static str {
    match (kind, role) {
        (_, PartRole::ReturnVia) => "return via",
        (_, PartRole::OtherGroundVia) => "ground via that isn't used",
        (_, PartRole::Antipad) => "antipad",
        (_, PartRole::Plane) => "ground",
        (StructureKind::Line, _) => "line",
        (StructureKind::Transition, _) => "change of layers",
        (StructureKind::Pad, _) => "pad on the way",
        (StructureKind::Branch, _) => "branch",
        (StructureKind::Gap, _) => "gap under it",
    }
}

/// The planes that the return current of `via` moves between.
fn return_text(board: &PcbBoard, via: &ViaFeature) -> String {
    let [from, to] = via.return_layers.each_ref().map(|rows| {
        let names: Vec<&str> = rows.iter().map(|&row| layer_name(board, row)).collect();
        if names.is_empty() { "no plane".to_owned() } else { names.join(" and ") }
    });
    if from == to { format!("Stays on {from}") } else { format!("{from} to {to}") }
}

/// The heading of the parts with this role, and what they are.
fn role_title(role: PartRole) -> [&'static str; 2] {
    match role {
        PartRole::Trace => ["Traces", "The trace segments that the signal goes along"],
        PartRole::Via => ["Vias", "The holes that the signal goes through"],
        PartRole::Pad => ["Pads", "The pads of the signal"],
        PartRole::Antipad => ["Antipads", "The openings in the planes around the vias of the signal"],
        PartRole::Opening => ["Opening", "Where the plane has no copper under the trace"],
        PartRole::ReturnVia => ["Return Vias", "The return current changes layers in them"],
        PartRole::OtherGroundVia => [
            "Other Ground Vias",
            "As close, but they don't join the planes that the return current moves between, so they make no difference",
        ],
        PartRole::Plane => ["Planes", "The return current flows in them"],
    }
}

impl PcbImportPage {
    /// Whether the structures are drawn over the board now.
    pub(super) fn shows_structures(&self) -> bool {
        self.sub_tab == PageSubTab::Inspector && self.levels.level == Level::Structures
    }

    /// Follows the trace that is chosen, while its structures are shown. Call it in each frame.
    pub(super) fn poll_structures(&mut self, ctx: &egui::Context) {
        if !self.shows_structures() {
            return;
        }
        let inputs = self.profile_inputs();
        // What the ports are and up to which frequency doesn't change the board
        let TraceConfig { ends, range_m, reference_nets, branches, .. } = inputs.config.trace;
        let config = TraceConfig { ends, range_m, reference_nets, branches, ..Default::default() };
        let of = StructuresOf { nets: inputs.nets, config, stackup: self.board.stackup.clone() };
        let view = &mut self.levels.structures;
        if view.of.as_ref() != Some(&of) {
            let ctx = ctx.clone();
            let job = submit_with(Priority::First, FindStructures { board: self.board.clone().into(), of: of.clone() });
            let running = Some(job.on_done(move || ctx.request_repaint()));
            *view = StructureView { of: Some(of), running, ..Default::default() };
        }
        if let Some(result) = view.running.as_mut().and_then(JobHandle::try_take) {
            view.running = None;
            view.found = Some(result.map(Box::new).map_err(|e| e.to_string()));
        }
    }

    /// Finds the structures under the pointer, through the elements that are there.
    pub(super) fn hover_structures(&mut self, places: &[(usize, [f64; 2])], reach_m: f64) {
        let mut hovered: Vec<InTrace> = Vec::new();
        if let (Some(elements), Some(found)) = (self.levels.found(), self.levels.structures.found()) {
            let elements = &elements.elements;
            // How far along a trace segment the pointer is, from 0 to 1
            let along = |id: ElementId| {
                let ElementId::Trace(i) = id else { return None };
                let trace = &elements.traces[i];
                let (_, p) = places.iter().find(|(row, _)| *row == trace.layer)?;
                let [a, b] = trace.ends;
                let way = [b[0] - a[0], b[1] - a[1]];
                let length2 = (way[0] * way[0] + way[1] * way[1]).max(1e-24);
                Some((((p[0] - a[0]) * way[0] + (p[1] - a[1]) * way[1]) / length2).clamp(0.0, 1.0))
            };
            for id in elements.at(places, reach_m) {
                let along = along(id);
                let is_here = |share: Option<[f64; 2]>| {
                    share.zip(along).is_none_or(|([from, to], along)| (from - 1e-6..=to + 1e-6).contains(&along))
                };
                let is_it = |part: &&Part| part.element == id && part.role != PartRole::Plane && is_here(part.share);
                let users = found.structures.all.iter().filter(|one| one.parts.iter().any(|part| is_it(&part)));
                hovered.extend(users.map(|one| InTrace::Structure(one.id)));
                let rest = found.structures.rest.iter().enumerate();
                hovered.extend(
                    rest.filter(|(_, one)| one.element == id && is_here(one.share)).map(|(i, _)| InTrace::Rest(i)),
                );
                if let ElementId::Opening(i) = id {
                    let name = elements.openings[i].name();
                    let left = found.openings_left();
                    let is_it = |one: &OverOpening| one.opening.as_ref().is_some_and(|other| other.is_same(&name));
                    hovered.extend(left.filter(|(_, one, _)| is_it(one)).map(|(i, ..)| InTrace::Opening(i)));
                }
            }
        }
        let mut seen = Vec::new();
        hovered.retain(|one| {
            !seen.contains(one) && {
                seen.push(*one);
                true
            }
        });
        self.levels.structures.hovered = hovered;
    }

    /// Selects what is under the pointer, or goes on to the trace that is there.
    pub(super) fn click_on_structures(&mut self) {
        self.levels.structures.click();
        if !self.levels.structures.hovered.is_empty() {
            return;
        }
        self.clear_highlight();
        if let Some(net) = self.signal_under_pointer() {
            self.choose_nets(&self.nets_for(&net));
        }
    }

    fn in_trace_text(&self, found: &FoundStructures, one: InTrace) -> Option<String> {
        match one {
            InTrace::Structure(id) => {
                let structure = found.structure(id)?;
                let name = structure_name(&self.board, &found.features, structure);
                Some(format!("{} · {name}", along_text(structure.range_m)))
            }
            InTrace::Opening(i) => {
                let opening = found.features.openings.get(i)?;
                let on = layer_name(&self.board, opening.layer);
                Some(format!("{} · Opening in {on}", along_text(opening.range_m)))
            }
            InTrace::Rest(i) => {
                let rest = found.structures.rest.get(i)?;
                Some(short_name(&self.board, self.levels.found()?, rest.element))
            }
            InTrace::Ignored(i) => {
                let (features, stretches) = self.ignored()?;
                Some(self.ignored_text(features, stretches.get(i)?))
            }
        }
    }

    /// Why no structure has it.
    fn reason(found: &FoundStructures, one: InTrace) -> Option<String> {
        match one {
            InTrace::Structure(_) => None,
            InTrace::Opening(i) => found.features.openings.get(i)?.role.reason().map(str::to_owned),
            InTrace::Rest(i) => found.structures.rest.get(i).map(|rest| rest.reason.to_string()),
            InTrace::Ignored(_) => None,
        }
    }

    /// What the impedance of the chosen trace was solved without, along the trace. `None` if it isn't solved like that now.
    fn ignored(&self) -> Option<(&TraceFeatures, Vec<IgnoredStretch>)> {
        let solved = self.solved().filter(|solved| solved.inputs.nets == self.profile_inputs().nets)?;
        let features = solved.features.as_deref().filter(|_| !self.is_outdated(solved))?;
        Some((features, stretches_of(features.ignored.as_deref()?)))
    }

    fn ignored_text(&self, features: &TraceFeatures, one: &IgnoredStretch) -> String {
        format!("{} · {}", along_text(one.range_m), one.name(&self.board, features))
    }

    /// Everything that was too small to be solved, and why.
    pub(super) fn ignored_ui(&mut self, ui: &mut egui::Ui) {
        let rows: Vec<(String, String, Option<[f64; 2]>)> = self.ignored().map_or_else(Vec::new, |(features, stretches)| {
            let row = |one: &IgnoredStretch| {
                let middle = features.place_of(&one.most).map(|([a, b], _)| [0, 1].map(|k| 0.5 * (a[k] + b[k])));
                (self.ignored_text(features, one), one.most.reason(&self.board), middle)
            };
            stretches.iter().map(row).collect()
        });
        let none = if self.config.trace.tolerance == 0.0 {
            "Everything is solved. Set Ignore below on the Impedance tab to leave out what hardly matters."
        } else if self.ignored().is_some() {
            "Nothing is small enough."
        } else {
            "Calculate the impedance to see what it can do without."
        };
        let selected = match self.levels.structures.selected {
            Some(InTrace::Ignored(i)) => Some(i),
            _ => None,
        };
        let shown = rows.iter().map(|(name, reason, at)| MissRow { name: name.clone(), reason, at: at.unwrap_or_default() });
        if let Some((i, at)) = near_misses_ui(ui, "Ignored", shown, selected, none) {
            self.focus = Some(view_around(at));
            self.levels.structures.selected = Some(InTrace::Ignored(i));
        }
    }

    /// For the bar over the board and the label beside the pointer.
    pub(super) fn hovered_structure_text(&self) -> Option<String> {
        if let Some(one) = self.levels.structures.hovered() {
            let found = self.levels.structures.found()?;
            let text = self.in_trace_text(found, one)?;
            return Some(match one {
                InTrace::Structure(_) | InTrace::Ignored(_) => text,
                _ => format!("{text} · in no structure"),
            });
        }
        let net = self.signal_under_pointer()?;
        let is_chosen = self.profile_inputs().nets.contains(&net);
        (!is_chosen).then(|| format!("Click to go on to {}", self.nets_for(&net).join(" / ")))
    }

    /// What the trace is made of, for a screen reader.
    pub(super) fn structures_description(&self) -> String {
        let nets = self.profile_inputs().nets.join(" / ");
        let Some(found) = self.levels.structures.found() else {
            let is_failed = self.levels.structures.error().is_some();
            return format!("The structures of {nets} aren't found{}", if is_failed { "" } else { " yet" });
        };
        let all = &found.structures.all;
        let kinds = [StructureKind::Line, StructureKind::Transition, StructureKind::Gap, StructureKind::Pad, StructureKind::Branch];
        let counts = kinds.map(|kind| (kind, all.iter().filter(|one| one.kind == kind).count()));
        let counts = counts.into_iter().filter(|(_, n)| *n > 0);
        let counts: Vec<String> =
            counts.map(|(kind, n)| format!("{n} {}", kind_names(kind)[usize::from(n > 1)].to_lowercase())).collect();
        let length = mm(found.features.total_length_m);
        let mut text = format!("The structures of {nets}, {length} long: {}", counts.join(", "));
        text += &format!(". {} in no structure", count(found.n_left(), "thing"));
        if let Some(one) = self.levels.structures.selected.and_then(|one| self.in_trace_text(found, one)) {
            text += &format!(". Selected: {one}");
        }
        text
    }

    /// The parts of what was picked, without the planes, which are everywhere.
    fn parts_of(found: &FoundStructures, elements: &Found, one: InTrace) -> Vec<Part> {
        let part = |element: ElementId, share| Part { role: PartRole::Opening, element, share };
        match one {
            InTrace::Structure(id) => {
                let parts = found.structure(id).map_or(&[][..], |structure| &structure.parts);
                parts.iter().filter(|part| part.role != PartRole::Plane).copied().collect()
            }
            InTrace::Opening(i) => {
                let name = found.features.openings.get(i).and_then(|one| one.opening);
                let is_it = |one: &pcb_features::Opening| name.is_some_and(|name| one.name().is_same(&name));
                let opening = elements.elements.openings.iter().position(is_it);
                opening.map(|i| part(ElementId::Opening(i), None)).into_iter().collect()
            }
            InTrace::Rest(i) => {
                found.structures.rest.get(i).map(|rest| part(rest.element, rest.share)).into_iter().collect()
            }
            InTrace::Ignored(_) => Vec::new(),
        }
    }

    pub(super) fn draw_structures(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>) {
        let view_of = &self.levels.structures;
        let (Some(found), Some(elements)) = (view_of.found(), self.levels.found()) else { return };
        for Rest { element, share, .. } in &found.structures.rest {
            self.draw_part(painter, view, elements, *element, *share, colors.text_muted);
        }
        // Gaps are under the trace, and pads on top of it
        let order = [StructureKind::Gap, StructureKind::Line, StructureKind::Branch, StructureKind::Transition, StructureKind::Pad];
        for kind in order {
            for structure in found.structures.all.iter().filter(|one| one.kind == kind) {
                let color = kind_color(kind, colors);
                for part in &structure.parts {
                    let color = match part.role {
                        PartRole::Plane | PartRole::OtherGroundVia => continue,
                        PartRole::Antipad | PartRole::ReturnVia => color.gamma_multiply(0.5),
                        _ => color,
                    };
                    self.draw_part(painter, view, elements, part.element, part.share, color);
                }
            }
        }
        for (one, color, width) in [(view_of.hovered(), colors.hover, 1.5), (view_of.selected, colors.text, 2.5)] {
            let Some(one) = one else { continue };
            for part in Self::parts_of(found, elements, one) {
                self.mark_part(painter, view, elements, part.element, part.share, Stroke::new(width, color));
            }
        }
        if let Some(InTrace::Ignored(i)) = view_of.selected {
            self.draw_ignored(painter, colors, view, i);
        }
    }

    /// Where the cut across the trace goes through copper that is ignored, or a circle around a pad or branch.
    fn draw_ignored(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>, i: usize) {
        let place = self.ignored().and_then(|(features, stretches)| features.place_of(&stretches.get(i)?.most));
        let Some((ends, row)) = place else { return };
        let z = self.board.stackup.z_spans_from_bottom().get(row).map_or(0.0, |span| span.1);
        if ends[0] == ends[1] {
            draw_near_miss(painter, colors, view, ends[0], z);
        } else if let Some(points) = view.project_all(&ends, z) {
            painter.line_segment([points[0], points[1]], Stroke::new(5.0, colors.plane_gap));
        }
    }

    /// Which trace it is, and its structures in the order of the signal.
    pub(super) fn structures_list_ui(&mut self, ui: &mut egui::Ui) {
        ui.weak("Click a part of the trace to see what it was made from. Click another trace to go on to that one.");
        ui.add_space(12.0);
        ui.strong("Trace").on_hover_text("The one that is chosen on the Impedance tab, between its ports");
        ui.add(egui::Label::new(self.profile_inputs().nets.join(" / ")).wrap());
        if let Some(error) = self.levels.structures.error() {
            ui::tone_label(ui, Tone::Fail, error);
            return;
        }
        let Some(found) = self.levels.structures.found() else {
            ui.weak("Finding its structures…");
            return;
        };
        facts_ui(ui, vec![("Length", mm(found.features.total_length_m))]);
        ui.add_space(12.0);
        let all = &found.structures.all;
        ui.strong(format!("Structures ({})", all.len()))
            .on_hover_text("What is solved, in the order of the signal. A gap and what hangs on the trace are where a line is");
        let colors = BoardColors::of_ui(ui);
        let mut picked = None;
        for structure in all {
            let one = InTrace::Structure(structure.id);
            let Some(text) = self.in_trace_text(found, one) else { continue };
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter().rect_filled(rect, 2.0, kind_color(structure.kind, &colors));
                let is_selected = self.levels.structures.selected == Some(one);
                let row = ui.add(egui::Button::selectable(is_selected, text.as_str()).truncate());
                if row.on_hover_text(format!("{text}\nClick to show it")).clicked() {
                    picked = Some(one);
                }
            });
        }
        if let Some(one) = picked {
            self.focus = self.in_trace_bounds(one);
            self.levels.structures.selected = Some(one);
        }
    }

    /// What is on the trace, or of its nets, without being in a structure.
    pub(super) fn structures_left_ui(&mut self, ui: &mut egui::Ui) {
        let Some(found) = self.levels.structures.found() else { return };
        let openings = found.openings_left().map(|(i, one, _)| (InTrace::Opening(i), one.at));
        let rest = found.structures.rest.iter().enumerate().map(|(i, rest)| {
            let (min, max) = self.element_bounds(rest.element).unwrap_or_default();
            (InTrace::Rest(i), [0, 1].map(|k| 0.5 * (min[k] + max[k])))
        });
        let left: Vec<(InTrace, [f64; 2])> = openings.chain(rest).collect();
        let reasons: Vec<String> = left.iter().map(|(one, _)| Self::reason(found, *one).unwrap_or_default()).collect();
        let rows = left.iter().zip(&reasons).map(|((one, at), reason)| MissRow {
            name: self.in_trace_text(found, *one).unwrap_or_default(),
            reason,
            at: *at,
        });
        let selected = left.iter().position(|(one, _)| self.levels.structures.selected == Some(*one));
        let none = "All copper of the trace is in a structure.";
        if let Some((i, at)) = near_misses_ui(ui, "In No Structure", rows, selected, none) {
            self.focus = self.in_trace_bounds(left[i].0).or(Some(view_around(at)));
            self.levels.structures.selected = Some(left[i].0);
        }
    }

    /// The part of the board to show for it.
    fn in_trace_bounds(&self, one: InTrace) -> Option<Bounds> {
        let (found, elements) = (self.levels.structures.found()?, self.levels.found()?);
        let at = match one {
            InTrace::Structure(id) => found.structure(id)?.at,
            InTrace::Opening(i) => found.features.openings.get(i)?.at,
            InTrace::Rest(_) => [f64::NAN; 2],
            InTrace::Ignored(i) => {
                let (features, stretches) = self.ignored()?;
                let ([a, b], _) = features.place_of(&stretches.get(i)?.most)?;
                [0, 1].map(|k| 0.5 * (a[k] + b[k]))
            }
        };
        let parts = Self::parts_of(found, elements, one);
        let own = parts.iter().filter(|part| !matches!(part.role, PartRole::ReturnVia | PartRole::OtherGroundVia));
        let bounds = own.filter_map(|part| self.element_bounds(part.element));
        let around = bounds.reduce(|(a, b), (c, d)| {
            ([a[0].min(c[0]), a[1].min(c[1])], [b[0].max(d[0]), b[1].max(d[1])])
        });
        around.or_else(|| at[0].is_finite().then(|| view_around(at)))
    }

    fn structure_facts(&self, found: &FoundStructures, one: InTrace) -> Option<Vec<(&'static str, String)>> {
        let on = |row: usize| layer_name(&self.board, row).to_owned();
        let features = &found.features;
        let mut facts = Vec::new();
        match one {
            InTrace::Structure(id) => {
                let structure = found.structure(id)?;
                facts.push(("From port 1", along_text(structure.range_m)));
                match id {
                    StructureId::Way(i) => match features.way.get(i)? {
                        WayFeature::Line(line) => {
                            let widths = line.span.widths_m.iter().copied();
                            let least = widths.clone().fold(f64::INFINITY, f64::min) * 1e3;
                            let most = widths.fold(0.0, f64::max) * 1e3;
                            let is_one = most - least < 1e-3;
                            let width = if is_one { format!("{most:.3} mm") } else { format!("{least:.3} to {most:.3} mm") };
                            facts.extend([("Layer", on(structure.layer)), ("Length", mm(line.length_m())), ("Width", width)]);
                        }
                        WayFeature::Via(via) => {
                            facts.extend([
                                ("From", on(via.jump.entry_layer)),
                                ("To", on(via.jump.exit_layer)),
                                ("Return current", return_text(&self.board, via)),
                                ("Height", mm(via.length_m)),
                                ("Hole", via.jump.drill.size_label()),
                            ]);
                        }
                    },
                    StructureId::Stub(i) => {
                        let stub = features.stubs.get(i)?;
                        facts.extend([("Layer", on(stub.layer)), ("Net", stub.net.clone())]);
                        if let StubKind::Branch(branch) = &stub.kind {
                            facts.push(("Traces on it", mm(branch.length_m())));
                        }
                    }
                    StructureId::Gap(i) => {
                        let gap = features.plane_gaps.get(i)?;
                        facts.extend([("Trace on", on(gap.trace_layer)), ("Plane on", on(gap.layer))]);
                    }
                }
                facts.push(("Place", place(structure.at)));
            }
            InTrace::Opening(i) => {
                let opening = features.openings.get(i)?;
                facts.extend([
                    ("Why", Self::reason(found, one)?),
                    ("From port 1", along_text(opening.range_m)),
                    ("Trace on", on(opening.trace_layer)),
                    ("Plane on", on(opening.layer)),
                    ("Place", place(opening.at)),
                ]);
            }
            InTrace::Rest(_) => facts.push(("Why", Self::reason(found, one)?)),
            InTrace::Ignored(i) => {
                let (features, stretches) = self.ignored()?;
                let one = stretches.get(i)?;
                let ([a, b], row) = features.place_of(&one.most)?;
                facts.extend([
                    ("What", one.name(&self.board, features)),
                    ("Why", one.most.reason(&self.board)),
                    ("From port 1", along_text(one.range_m)),
                    ("Layer", on(row)),
                    ("Place", place([0, 1].map(|k| 0.5 * (a[k] + b[k])))),
                ]);
            }
        }
        Some(facts)
    }

    /// An element for a list under the title of its role, with what it is to the structure.
    fn part_text(&self, found: &FoundStructures, elements: &Found, one: InTrace, part: &Part) -> String {
        let name = short_name(&self.board, elements, part.element);
        let via = match one {
            InTrace::Structure(StructureId::Way(i)) => match found.features.way.get(i) {
                Some(WayFeature::Via(via)) => Some(via),
                _ => None,
            },
            InTrace::Structure(_) => None,
            // There is no title that says what it is
            _ => return name,
        };
        match (part.role, part.element, via) {
            (PartRole::Antipad, ElementId::Opening(i), Some(via)) => {
                let row = elements.elements.openings[i].layer;
                let on = layer_name(&self.board, row);
                let radius_m = via.layers.iter().find(|layer| layer.layer == row).and_then(|layer| layer.ground_radius_m);
                radius_m.map_or_else(|| name.clone(), |radius_m| format!("{on} · radius {}", mm(radius_m)))
            }
            (PartRole::ReturnVia | PartRole::OtherGroundVia, ElementId::Via(i), Some(via)) => {
                let hole = &elements.elements.vias[i].hole;
                let net = hole.net.as_deref().unwrap_or("no net");
                format!("{net} · {} away", mm(via.distance_to_barrel(hole.center)))
            }
            (PartRole::Trace, ..) => {
                let name = name.split_once(" · ").map_or(name.as_str(), |(_, rest)| rest);
                match part.share {
                    Some([from, to]) if to - from < 0.995 => format!("{name} · {:.0} %", (to - from) * 100.0),
                    _ => name.to_owned(),
                }
            }
            _ => name,
        }
    }

    /// The structure under the pointer, or else the selected one, down to the elements.
    pub(super) fn structure_ui(&mut self, ui: &mut egui::Ui) {
        let mut wanted = None;
        let view = &self.levels.structures;
        let one = view.hovered().or(view.selected);
        let shown = one.zip(view.found()).zip(self.levels.found());
        let shown =
            shown.and_then(|((one, found), elements)| Some((one, found, elements, self.structure_facts(found, one)?)));
        let Some((one, found, elements, facts)) = shown else {
            ui::panel(ui, "Structure", |ui| {
                ui.weak("Point at the trace on the board to see what a part of it is. Click to keep it here, with what it was made from.");
            });
            return;
        };
        let title = match one {
            InTrace::Structure(id) => found.structure(id).map_or("Structure", |one| kind_names(one.kind)[0]),
            InTrace::Ignored(_) => "Ignored",
            _ => "In No Structure",
        };
        ui::title_bar(ui, title, |ui| {
            if self.levels.structures.selected != Some(one) {
                return;
            }
            let close = ui.add(ui::icon_button(icons::ICON_CLOSE)).accessible_name("Clear the selection");
            if close.on_hover_text("Clear (Esc)").clicked() {
                wanted = Some(Wanted::Clear);
            }
            let view = ui.add(ui::icon_button(icons::ICON_VISIBILITY)).accessible_name("Move the view to it");
            if view.on_hover_text("Move the view to it").clicked() {
                wanted = self.in_trace_bounds(one).map(Wanted::View);
            }
        });
        ui::panel_body(ui, |ui| {
            facts_ui(ui, facts);
            let row = |part: &Part| (self.part_text(found, elements, one, part), Wanted::Element(part.element));
            let InTrace::Structure(id) = one else {
                let rows = Self::parts_of(found, elements, one).iter().map(row).collect();
                list_ui(ui, "Element", "What it is on the board", rows, &mut wanted);
                return;
            };
            let parts = found.structure(id).map_or(&[][..], |structure| &structure.parts);
            use PartRole::{Antipad, Opening, OtherGroundVia, Pad, Plane, ReturnVia, Trace, Via};
            for role in [Via, Pad, Antipad, Opening, ReturnVia, OtherGroundVia, Plane, Trace] {
                let [title, help] = role_title(role);
                let rows = parts.iter().filter(|part| part.role == role).map(row).collect();
                list_ui(ui, title, help, rows, &mut wanted);
            }
            if parts.is_empty() {
                ui.add_space(12.0);
                ui.weak("Its copper is in the other structures at this place.");
            }
        });
        match wanted {
            Some(Wanted::Clear) => self.levels.structures.clear_selection(),
            Some(Wanted::View(bounds)) => self.focus = Some(bounds),
            Some(Wanted::Element(id)) => {
                self.levels.level = Level::Elements;
                self.show_element(id);
                self.focus = self.element_bounds(id);
            }
            Some(Wanted::Item(_)) | None => {}
        }
    }
}
