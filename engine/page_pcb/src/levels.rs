//! The Levels tab beside the board, and the panel with what an element was made from and what uses it.
//!
//! @design(pcb_visualisation)

use egui::{Painter, Sense, Stroke, Vec2};
use visualiser_ui::ui::{self, Tone, icons};

use super::{
    PcbImportPage, canvas::HoveredItem, count,
    draw::BoardColors,
    elements::{Found, Kind, Level},
    overlay::BoardView,
    search::Bounds,
    structures::use_name,
};
use pcb_features::{AreaKind, ElementId, ElementKind, PartRole, Source};
use pcb_import::{PcbBoard, Polarity, geometry::hypot2};

/// More rows than this in a list aren't of use.
const MAX_ROWS: usize = 12;
/// How much of the board is shown around the place of a near miss (metres).
const NEAR_MISS_VIEW_M: f64 = 1.0e-3;

/// What a click in the details asks for.
pub(super) enum Wanted {
    Element(ElementId),
    /// On the level of the board.
    Item(HoveredItem),
    View(Bounds),
    Clear,
}

pub(super) fn layer_name(board: &PcbBoard, row: usize) -> &str {
    board.layer_by_row(row).map_or("?", |layer| &layer.name)
}

pub(super) fn place(at: [f64; 2]) -> String {
    // No -0.000
    let [x, y] = at.map(|v| (v * 1e6).round() / 1e3 + 0.0);
    format!("({x:.3}, {y:.3}) mm")
}

fn size((min, max): Bounds) -> String {
    format!("{:.2} × {:.2} mm", (max[0] - min[0]) * 1e3, (max[1] - min[1]) * 1e3)
}

fn middle((min, max): Bounds) -> [f64; 2] {
    [0, 1].map(|i| 0.5 * (min[i] + max[i]))
}

fn net_name(net: Option<&str>) -> &str {
    net.unwrap_or("no net")
}

fn names<'a>(items: impl IntoIterator<Item = &'a str>) -> String {
    let items: Vec<&str> = items.into_iter().collect();
    if items.is_empty() { "—".to_owned() } else { items.join(", ") }
}

/// One line for a list or beside the pointer: its kind, whose it is, its layer and how large it is.
pub(super) fn short_name(board: &PcbBoard, found: &Found, id: ElementId) -> String {
    let elements = &found.elements;
    let kind = found.kind(id).names()[0];
    let on = |row: usize| layer_name(board, row);
    match id {
        ElementId::Trace(i) => {
            let trace = &elements.traces[i];
            format!("{kind} · {} · {} · {:.3} mm wide", net_name(trace.net.as_deref()), on(trace.layer), trace.width_m * 1e3)
        }
        ElementId::Area(i) => {
            let area = &elements.areas[i];
            let pin = match &area.kind {
                AreaKind::Pad { pin: Some(pin) } => format!(" {pin}"),
                _ => String::new(),
            };
            format!("{kind}{pin} · {} · {} · {}", net_name(area.net.as_deref()), on(area.layer), size(area.shape.aabb()))
        }
        ElementId::Via(i) => {
            let hole = &elements.vias[i].hole;
            format!("{kind} · {} · {}", net_name(hole.net.as_deref()), hole.size_label())
        }
        ElementId::Plane(i) => {
            let plane = &elements.planes[i];
            format!("{kind} · {} · {}", net_name(plane.net.as_deref()), on(plane.layer))
        }
        ElementId::Opening(i) => {
            let opening = &elements.openings[i];
            let nets = names(opening.nets.iter().map(|net| net_name(net.as_deref())));
            format!("{kind} in {nets} · {} · {}", on(opening.layer), size(opening.region.bounds()))
        }
    }
}

/// Everything about it that is a number or a name.
fn facts(board: &PcbBoard, found: &Found, id: ElementId) -> Vec<(&'static str, String)> {
    let elements = &found.elements;
    let on = |row: usize| layer_name(board, row).to_owned();
    let net = |net: Option<&str>| ("Net", net_name(net).to_owned());
    let mm = |value_m: f64| format!("{:.3} mm", value_m * 1e3);
    let mm2 = |value_m2: f64| format!("{:.2} mm²", value_m2 * 1e6);
    match id {
        ElementId::Trace(i) => {
            let trace = &elements.traces[i];
            let [a, b] = trace.ends;
            vec![
                ("Layer", on(trace.layer)),
                net(trace.net.as_deref()),
                ("Width", mm(trace.width_m)),
                ("Length", mm(hypot2(b[0] - a[0], b[1] - a[1]))),
                ("From", place(a)),
                ("To", place(b)),
            ]
        }
        ElementId::Area(i) => {
            let area = &elements.areas[i];
            let bounds = area.shape.aabb();
            let mut facts = vec![("Layer", on(area.layer)), net(area.net.as_deref())];
            if let AreaKind::Pad { pin: Some(pin) } = &area.kind {
                facts.push(("Pin", pin.clone()));
            }
            facts.extend([("Size", size(bounds)), ("Middle", place(middle(bounds)))]);
            facts
        }
        ElementId::Via(i) => {
            let via = &elements.vias[i];
            let hole = &via.hole;
            let (first, last) = (hole.start_layer.min(hole.end_layer), hole.start_layer.max(hole.end_layer));
            let mut facts = vec![
                net(hole.net.as_deref()),
                ("Hole", hole.size_label()),
                ("From", on(first)),
                ("To", on(last)),
                ("Copper on", names(via.joins.iter().map(|&row| layer_name(board, row)))),
            ];
            facts.extend(via.pads.iter().map(|pad| ("Pad", format!("Ø{} on {}", mm(pad.diameter_m), on(pad.layer)))));
            facts.push(("Middle", place(hole.center)));
            facts
        }
        ElementId::Plane(i) => {
            let plane = &elements.planes[i];
            vec![
                ("Layer", on(plane.layer)),
                net(plane.net.as_deref()),
                ("Area", mm2(plane.area_m2)),
                ("Pieces", plane.pieces.len().to_string()),
            ]
        }
        ElementId::Opening(i) => {
            let opening = &elements.openings[i];
            let bounds = opening.region.bounds();
            let mut facts = vec![
                ("Layer", on(opening.layer)),
                ("Plane", names(opening.nets.iter().map(|net| net_name(net.as_deref())))),
                ("Size", size(bounds)),
                ("Area", mm2(opening.region.area_m2())),
                ("Middle", place(middle(bounds))),
            ];
            if !opening.region.islands.is_empty() {
                facts.push(("Planes in it", opening.region.islands.len().to_string()));
            }
            facts
        }
    }
}

/// The text of a source, and what a click on it shows.
fn source_row(board: &PcbBoard, found: &Found, source: Source) -> Option<(String, Wanted)> {
    match source {
        Source::Element(id) => Some((short_name(board, found, id), Wanted::Element(id))),
        Source::Copper { layer, feature } => {
            let layer_idx = board.layers.iter().position(|on| on.stackup_row == layer)?;
            let copper = board.layers[layer_idx].features.get(feature)?;
            let what = if copper.polarity == Polarity::Clear { "Cut-out" } else { "Copper" };
            let text = format!("{what} {feature} · {} · {}", layer_name(board, layer), size(copper.shape.aabb()));
            Some((text, Wanted::Item(HoveredItem::Feature { layer_idx, feat_idx: feature })))
        }
        Source::Hole(drill) => {
            let hole = board.drills.get(drill)?;
            Some((format!("Hole {drill} · {}", hole.size_label()), Wanted::Item(HoveredItem::Drill(drill))))
        }
    }
}

/// A list under a heading, with nothing if it is empty. A click on a row sets `wanted`.
pub(super) fn list_ui(ui: &mut egui::Ui, title: &str, help: &str, rows: Vec<(String, Wanted)>, wanted: &mut Option<Wanted>) {
    if rows.is_empty() {
        return;
    }
    ui.add_space(12.0);
    ui.strong(title).on_hover_text(help);
    let more = rows.len().saturating_sub(MAX_ROWS);
    for (text, target) in rows.into_iter().take(MAX_ROWS) {
        let row = egui::Button::selectable(false, text.as_str()).truncate();
        if ui.add(row).on_hover_text(format!("{text}\nClick to show it")).clicked() {
            *wanted = Some(target);
        }
    }
    if more > 0 {
        ui.weak(format!("{more} more"));
    }
}

fn along_text([from, to]: [f64; 2]) -> String {
    if from == to { format!("at {:.2} mm", from * 1e3) } else { format!("from {:.2} to {:.2} mm", from * 1e3, to * 1e3) }
}

/// Something that was nearly found, or that is left over.
pub(super) struct MissRow<'a> {
    pub(super) name: String,
    pub(super) reason: &'a str,
    /// In the board (metres).
    pub(super) at: [f64; 2],
}

/// Most questions are about something that isn't there, so this says why. Gives the row that was clicked, and its place.
pub(super) fn near_misses_ui<'a>(
    ui: &mut egui::Ui,
    title: &str,
    rows: impl ExactSizeIterator<Item = MissRow<'a>>,
    selected: Option<usize>,
    none: &str,
) -> Option<(usize, [f64; 2])> {
    const MAX_MISSES: usize = 100;
    let mut picked = None;
    let n_rows = rows.len();
    ui::panel(ui, &format!("{title} ({n_rows})"), |ui| {
        if n_rows == 0 {
            ui.weak(none);
        }
        for (i, miss) in rows.enumerate().take(MAX_MISSES) {
            let is_picked = selected == Some(i);
            let visuals = ui.visuals();
            let [strong, weak] = if is_picked {
                [visuals.selection.stroke.color; 2]
            } else {
                [visuals.text_color(), visuals.weak_text_color()]
            };
            let font = egui::TextStyle::Button.resolve(ui.style());
            let mut text = egui::text::LayoutJob::default();
            text.append(&miss.name, 0.0, egui::TextFormat::simple(font.clone(), strong));
            text.append(&format!("\n{}", miss.reason), 0.0, egui::TextFormat::simple(font, weak));
            let help = format!("At {}. Click to move the view there", place(miss.at));
            if ui.add(egui::Button::selectable(is_picked, text).wrap()).on_hover_text(help).clicked() {
                picked = Some((i, miss.at));
            }
        }
        if let Some(more @ 1..) = n_rows.checked_sub(MAX_MISSES) {
            ui.weak(format!("{more} more"));
        }
    });
    picked
}

/// The part of the board to show for a near miss.
pub(super) fn view_around(at: [f64; 2]) -> Bounds {
    (at.map(|v| v - NEAR_MISS_VIEW_M), at.map(|v| v + NEAR_MISS_VIEW_M))
}

/// Marks a near miss at height `z` in the board.
pub(super) fn draw_near_miss(painter: &Painter, colors: &BoardColors, view: &BoardView<'_>, at: [f64; 2], z: f64) {
    if let Some(at) = (view.project)([at[0], at[1], z]) {
        painter.circle_stroke(at, 12.0, Stroke::new(2.5, colors.plane_gap));
        painter.circle_filled(at, 2.5, colors.plane_gap);
    }
}

/// Names and their values, one below the other.
pub(super) fn facts_ui(ui: &mut egui::Ui, facts: Vec<(&'static str, String)>) {
    egui::Grid::new("pcb_import:facts").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        for (name, value) in facts {
            ui.weak(name);
            ui.add(egui::Label::new(value).wrap());
            ui.end_row();
        }
    });
}

impl PcbImportPage {
    /// Finds what is under the pointer on the level that is shown. `places` as in [`pcb_features::Elements::at`].
    pub(super) fn hover_level(&mut self, places: &[(usize, [f64; 2])], reach_m: f64, pixel_m: f64) {
        let on = |is_shown: bool| if is_shown { places } else { &[] };
        self.levels.hover(on(self.shows_elements()), reach_m);
        self.levels.patterns.hover(self.patterns.pairs_at(on(self.shows_patterns()), reach_m));
        self.hover_route(on(self.shows_route()), reach_m, pixel_m);
        self.hover_structures(on(self.shows_structures()), reach_m);
    }

    /// What is under the pointer on the level that is shown.
    pub(super) fn hovered_level_text(&self) -> Option<String> {
        match self.levels.level {
            _ if self.shows_elements() => self.hovered_element_text(),
            _ if self.shows_patterns() => self.hovered_pattern_text(),
            _ if self.shows_route() => self.hovered_route_text(),
            _ if self.shows_structures() => self.hovered_structure_text(),
            _ => None,
        }
    }

    /// For the bar over the board and the label beside the pointer.
    pub(super) fn hovered_element_text(&self) -> Option<String> {
        let found = self.levels.found()?;
        Some(short_name(&self.board, found, self.levels.hovered()?))
    }

    /// Which elements are on the board, for a screen reader.
    pub(super) fn elements_description(&self) -> String {
        let Some(found) = self.levels.found() else { return "Its elements aren't found yet".to_owned() };
        let shown = Kind::ALL.iter().filter(|kind| !self.levels.hidden.contains(kind));
        let shown: Vec<String> =
            shown.map(|kind| format!("{} {}", found.count(*kind), kind.names()[1].to_lowercase())).collect();
        let mut text = format!("Its elements are over it: {}", shown.join(", "));
        if let Some(id) = self.levels.selected {
            text += &format!(". Selected: {}", short_name(&self.board, found, id));
        }
        text
    }

    /// Which level is shown, what of it, and what was nearly found.
    pub(super) fn levels_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel_body(ui, |ui| {
            ui.strong("Level");
            ui.horizontal_wrapped(|ui| {
                let level = &mut self.levels.level;
                ui.selectable_value(level, Level::Board, "Board")
                    .on_hover_text("The copper, holes and nets, as they are in the files");
                ui.selectable_value(level, Level::Elements, "Elements")
                    .on_hover_text("What each piece of copper is, and where the planes are open. They are drawn over the board");
                ui.selectable_value(level, Level::Patterns, "Patterns")
                    .on_hover_text("What belongs together by its shape. So far that is the traces that run as a pair");
                ui.selectable_value(level, Level::Route, "Route")
                    .on_hover_text("What the signal of one trace meets on its way, and where its ports can be");
                ui.selectable_value(level, Level::Structures, "Structures")
                    .on_hover_text("What the trace is solved as: lines, changes of layer, gaps and branches, with what each was made from");
            });
            if self.levels.level == Level::Board {
                ui.weak("The board as it is in the files. Choose another level to see what was found on it.");
                return;
            }
            if self.levels.level == Level::Patterns {
                ui.weak("Click a pair to see how it runs, and what it was made from.");
                ui.add_space(12.0);
                self.pairs_list_ui(ui);
                return;
            }
            if self.levels.level == Level::Route {
                self.route_list_ui(ui);
                return;
            }
            if self.levels.level == Level::Structures {
                self.structures_list_ui(ui);
                return;
            }
            ui.weak("Click something to see what it was made from. Click again for what is behind it.");
            ui.add_space(12.0);
            ui.strong("Elements");
            if let Some(error) = &self.levels.error {
                ui::tone_label(ui, Tone::Fail, error);
            } else if self.levels.found().is_none() {
                ui.weak("Finding them…");
            }
            self.kinds_ui(ui);
        });
        match self.levels.level {
            Level::Board | Level::Route => {}
            Level::Elements => ui::panel_stack(ui, "pcb_import:near_misses", |ui| self.element_misses_ui(ui)),
            Level::Patterns => ui::panel_stack(ui, "pcb_import:pair_misses", |ui| self.pair_misses_ui(ui)),
            Level::Structures => ui::panel_stack(ui, "pcb_import:in_no_structure", |ui| {
                self.structures_left_ui(ui);
                self.ignored_ui(ui);
            }),
        }
    }

    fn kinds_ui(&mut self, ui: &mut egui::Ui) {
        let colors = BoardColors::of_ui(ui);
        let Some(counts) = self.levels.found().map(|found| Kind::ALL.map(|kind| (kind, found.count(kind)))) else { return };
        for (kind, n) in counts {
            let hidden = &mut self.levels.hidden;
            let mut is_shown = !hidden.contains(&kind);
            let name = kind.names()[1];
            ui.horizontal(|ui| {
                let shown = ui::checkbox(ui, &mut is_shown, "");
                // Its name is after the colour, where a screen reader doesn't find it
                shown.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, is_shown, name));
                if shown.on_hover_text(kind.help()).changed() {
                    hidden.retain(|other| *other != kind);
                    if !is_shown {
                        hidden.push(kind);
                    }
                }
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter().rect_filled(rect, 2.0, kind.color(&colors));
                ui.label(name).on_hover_text(kind.help());
                ui.weak(n.to_string());
            });
        }
    }

    fn element_misses_ui(&mut self, ui: &mut egui::Ui) {
        let Some(found) = self.levels.found() else { return };
        let rows = found.elements.near_misses.iter().map(|miss| {
            let kind = match miss.kind {
                ElementKind::Trace => "trace",
                ElementKind::Via => "via",
                ElementKind::Plane => "plane",
                ElementKind::Opening => "opening",
            };
            let on = miss.layer.map(|row| format!(" · {}", layer_name(&self.board, row))).unwrap_or_default();
            let net = miss.net.as_ref().map(|net| format!(" · {net}")).unwrap_or_default();
            MissRow { name: format!("No {kind}{net}{on}"), reason: &miss.reason, at: miss.at }
        });
        let picked = near_misses_ui(ui, "Near Misses", rows, self.levels.near_miss, "Nothing on the board is nearly an element.");
        if let Some((i, at)) = picked {
            self.levels.clear_selection();
            self.levels.near_miss = Some(i);
            self.focus = Some(view_around(at));
        }
    }

    /// The element under the pointer, or else the selected one.
    pub(super) fn element_ui(&mut self, ui: &mut egui::Ui) {
        let mut wanted = None;
        let id = self.levels.hovered().or(self.levels.selected);
        let Some((found, id)) = self.levels.found().zip(id) else {
            ui::panel(ui, "Element", |ui| {
                ui.weak("Point at the board to see what a piece of it is. Click to keep it here, with what it was made from and what uses it.");
            });
            return;
        };
        ui::title_bar(ui, found.kind(id).names()[0], |ui| {
            if self.levels.selected != Some(id) {
                return;
            }
            if ui.add(ui::icon_button(icons::ICON_CLOSE)).accessible_name("Clear the selection").on_hover_text("Clear (Esc)").clicked() {
                wanted = Some(Wanted::Clear);
            }
            let view = ui.add(ui::icon_button(icons::ICON_VISIBILITY)).accessible_name("Move the view to it");
            if view.on_hover_text("Move the view to it").clicked() {
                wanted = self.element_bounds(id).map(Wanted::View);
            }
        });
        ui::panel_body(ui, |ui| {
            facts_ui(ui, facts(&self.board, found, id));
            let elements = &found.elements;
            let element_rows = |ids: Vec<ElementId>| -> Vec<(String, Wanted)> {
                ids.into_iter().map(|id| (short_name(&self.board, found, id), Wanted::Element(id))).collect()
            };
            let sources = elements.sources(&self.board, id);
            let (through, users) = (elements.through(id), elements.made_of(id));
            let is_listed = |other: &ElementId| {
                *other == id || through.contains(other) || users.contains(other) || sources.contains(&Source::Element(*other))
            };
            let here: Vec<ElementId> = self.levels.clicked.iter().copied().filter(|other| !is_listed(other)).collect();
            let sources = sources.into_iter().filter_map(|source| source_row(&self.board, found, source)).collect();
            list_ui(ui, "Made From", "What it was found from. Copper, cut-outs and holes have their number on the layer or board", sources, &mut wanted);

            let (title, help) = match id {
                ElementId::Opening(_) => ("Vias in It", "The plated holes that go through it"),
                _ => ("Goes Through", "The openings in the planes around it"),
            };
            list_ui(ui, title, help, element_rows(through), &mut wanted);
            list_ui(ui, "Used By", "The elements that were made from it", element_rows(users), &mut wanted);
            self.traces_that_use_ui(ui, found, id);

            if self.levels.selected == Some(id) {
                list_ui(ui, "Also Here", "What else is at the place of the click. Another click there goes on to the next one", element_rows(here), &mut wanted);
            }
        });
        match wanted {
            None => {}
            Some(Wanted::Clear) => self.levels.clear_selection(),
            Some(Wanted::View(bounds)) => self.focus = Some(bounds),
            Some(Wanted::Element(id)) => self.show_element(id),
            Some(Wanted::Item(item)) => {
                self.levels.level = Level::Board;
                self.show_item(item);
            }
        }
    }

    /// The parts of the calculated traces that use `id`.
    fn traces_that_use_ui(&self, ui: &mut egui::Ui, found: &Found, id: ElementId) {
        ui.add_space(12.0);
        ui.strong("Traces").on_hover_text("The parts of the traces on the Impedance tab that use it");
        let mut n_traces = 0;
        let mut has_uses = false;
        for (nets, features) in self.profiles.features() {
            n_traces += 1;
            let (ground, uses): (Vec<_>, Vec<_>) =
                features.uses_of(&found.elements, id).into_iter().partition(|one| one.role == PartRole::Plane);
            has_uses |= !ground.is_empty();
            if !ground.is_empty() {
                let text = format!("{}: ground of {}", nets.join(" / "), count(ground.len(), "structure"));
                ui.add(egui::Label::new(text).wrap());
            }
            for one in uses {
                has_uses = true;
                ui.add(egui::Label::new(format!("{}: {} {}", nets.join(" / "), use_name(one.kind, one.role), along_text(one.range_m))).wrap());
            }
        }
        if n_traces == 0 {
            ui.weak("Calculate a trace on the Impedance tab to see where it uses this.");
        } else if !has_uses {
            ui.weak(format!("Not used by the {} that {} calculated.", count(n_traces, "trace"), if n_traces == 1 { "is" } else { "are" }));
        }
    }
}
