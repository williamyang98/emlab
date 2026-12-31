//! The patterns of the board, drawn over it: which traces `pcb_features` found to be pairs, and what each was made from.
//!
//! @design(pcb_visualisation)

use egui::{Color32, Mesh, Painter, Shape, Stroke};
use visualiser_ui::ui::{self, icons};

use super::{
    PageSubTab, PcbImportPage, count,
    draw::BoardColors,
    elements::Level,
    levels::{MissRow, Wanted, facts_ui, layer_name, list_ui, near_misses_ui, short_name, view_around},
    overlay::BoardView,
    search::Bounds,
};
use crate::highlight::FADED;
use pcb_features::{ChosenBy, ElementId, Pair, PairPart, PairStretch};

/// What was picked of the patterns, as numbers in their lists.
#[derive(Default)]
pub(super) struct PatternView {
    /// All pairs under the pointer, the closest first.
    hovered: Vec<usize>,
    pub(super) selected: Option<usize>,
    pub(super) near_miss: Option<usize>,
}

impl PatternView {
    pub(super) fn clear_selection(&mut self) {
        (self.selected, self.near_miss) = (None, None);
    }

    pub(super) fn hover(&mut self, pairs: Vec<usize>) {
        self.hovered = pairs;
    }

    pub(super) fn hovered(&self) -> Option<usize> {
        self.selected.filter(|pair| self.hovered.contains(pair)).or(self.hovered.first().copied())
    }

    /// Selects what is under the pointer. Another click there goes on to what is behind it.
    pub(super) fn click(&mut self) {
        let behind = self.selected.and_then(|pair| self.hovered.iter().position(|other| *other == pair));
        let next = self.hovered.get(behind.map_or(0, |i| i + 1)).copied();
        self.clear_selection();
        self.selected = next;
    }

    pub(super) fn is_anything_hovered(&self) -> bool {
        !self.hovered.is_empty()
    }
}

fn mm(value_m: f64) -> String {
    format!("{:.2} mm", value_m * 1e3)
}

/// `0.229 mm`, or `0.152 to 0.154 mm`.
fn gap_text([min, max]: [f64; 2]) -> String {
    let [min, max] = [min, max].map(|gap_m| format!("{:.3}", gap_m * 1e3));
    if min == max { format!("{min} mm") } else { format!("{min} to {max} mm") }
}

fn gap_of(pair: &Pair) -> [f64; 2] {
    let gaps = pair.stretches.iter().map(PairStretch::gap_m);
    gaps.fold([f64::INFINITY, 0.0], |[min, max], gap| [min.min(gap[0]), max.max(gap[1])])
}

fn bounds_of<'a>(parts: impl IntoIterator<Item = &'a PairPart>) -> Option<Bounds> {
    let points = parts.into_iter().flat_map(|part| part.lines).flatten();
    points.map(|p| (p, p)).reduce(|(min, max), (p, _)| ([0, 1].map(|i| min[i].min(p[i])), [0, 1].map(|i| max[i].max(p[i]))))
}

fn title(pair: &Pair) -> String {
    pair.nets.join(" / ")
}

fn draw_pair(painter: &Painter, view: &BoardView<'_>, stretch: &PairStretch, z: f64, color: Color32) {
    // It goes on round a bend, where the parts leave out the corner
    let corners = stretch.parts.windows(2).map(|parts| [0, 1].map(|i| [parts[0].lines[i][1], parts[1].lines[i][0]]));
    for [first, second] in stretch.parts.iter().map(|part| part.lines).chain(corners) {
        let Some(points) = view.project_all(&[first[0], first[1], second[1], second[0]], z) else { continue };
        let mut mesh = Mesh::default();
        for point in &points {
            mesh.colored_vertex(*point, color.gamma_multiply(0.45));
        }
        mesh.indices = vec![0, 1, 2, 0, 2, 3];
        painter.add(Shape::mesh(mesh));
        for line in [[points[0], points[1]], [points[2], points[3]]] {
            painter.line_segment(line, Stroke::new(2.0, color));
        }
    }
}

impl PcbImportPage {
    /// Whether the patterns are drawn over the board now.
    pub(super) fn shows_patterns(&self) -> bool {
        self.sub_tab == PageSubTab::Inspector && self.levels.level == Level::Patterns
    }

    /// For the bar over the board and the label beside the pointer.
    pub(super) fn hovered_pattern_text(&self) -> Option<String> {
        let pair = self.patterns.pairs.get(self.levels.patterns.hovered()?)?;
        Some(format!("Pair · {} · gap {}", title(pair), gap_text(gap_of(pair))))
    }

    /// Which patterns are on the board, for a screen reader.
    pub(super) fn patterns_description(&self) -> String {
        let names: Vec<String> = self.patterns.pairs.iter().map(title).collect();
        let mut text = match names.len() {
            0 => "No pairs were found on it".to_owned(),
            n => format!("The {} found on it: {}", count(n, "pair"), names.join(", ")),
        };
        if let Some(pair) = self.levels.patterns.selected.and_then(|i| self.patterns.pairs.get(i)) {
            text += &format!(". Selected: {}", title(pair));
        }
        text
    }

    pub(super) fn draw_patterns(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>) {
        let spans = self.board.stackup.z_spans_from_bottom();
        let height = |row: usize| spans.get(row).map_or(0.0, |(low, high)| 0.5 * (low + high));
        let is_on = |row: usize| self.places_2d([0.0; 2]).iter().any(|(on, _)| *on == row);
        let picked = &self.levels.patterns;
        for (i, pair) in self.patterns.pairs.iter().enumerate() {
            let is_faded = self.highlight.is_some() && !pair.nets.iter().any(|net| self.highlight.has_net(Some(net)));
            let color = if picked.selected == Some(i) {
                colors.text
            } else if picked.hovered() == Some(i) {
                colors.hover
            } else {
                colors.pair.gamma_multiply(if is_faded { FADED } else { 1.0 })
            };
            for stretch in pair.stretches.iter().filter(|stretch| is_on(stretch.layer)) {
                draw_pair(painter, view, stretch, height(stretch.layer), color);
            }
        }
        if let Some(miss) = picked.near_miss.and_then(|i| self.patterns.near_misses.get(i)) {
            super::levels::draw_near_miss(painter, colors, view, miss.at, height(miss.layer));
        }
    }

    /// The pairs of the board and those that are nearly one, for the Levels tab.
    pub(super) fn pairs_list_ui(&mut self, ui: &mut egui::Ui) {
        let mut picked = None;
        ui.strong(format!("Pairs ({})", self.patterns.pairs.len()))
            .on_hover_text("Two nets whose traces run side by side, close to each other and with nothing in between");
        if self.patterns.pairs.is_empty() {
            ui.weak("No two traces on the board run side by side as a pair does.");
        }
        for (i, pair) in self.patterns.pairs.iter().enumerate() {
            let is_selected = self.levels.patterns.selected == Some(i);
            let help = format!("{} side by side, with a gap of {}\nClick to show it", mm(pair.length_m()), gap_text(gap_of(pair)));
            let row = egui::Button::selectable(is_selected, title(pair)).truncate();
            if ui.add(row).on_hover_text(help).clicked() {
                picked = Some(i);
            }
        }
        if let Some(i) = picked {
            self.levels.patterns.clear_selection();
            self.levels.patterns.selected = Some(i);
            let stretches = &self.patterns.pairs[i].stretches;
            self.focus = bounds_of(stretches.iter().flat_map(|stretch| &stretch.parts));
        }
    }

    pub(super) fn pair_misses_ui(&mut self, ui: &mut egui::Ui) {
        let rows = self.patterns.near_misses.iter().map(|miss| MissRow {
            name: format!("No pair · {}", miss.nets.join(" / ")),
            reason: &miss.reason,
            at: miss.at,
        });
        let none = "No other nets on the board are nearly a pair.";
        if let Some((i, at)) = near_misses_ui(ui, "Near Misses", rows, self.levels.patterns.near_miss, none) {
            self.levels.patterns.clear_selection();
            self.levels.patterns.near_miss = Some(i);
            self.focus = Some(view_around(at));
        }
    }

    /// The pair under the pointer, or else the selected one.
    pub(super) fn pattern_ui(&mut self, ui: &mut egui::Ui) {
        let mut wanted = None;
        let id = self.levels.patterns.hovered().or(self.levels.patterns.selected);
        let Some((id, pair)) = id.and_then(|id| Some((id, self.patterns.pairs.get(id)?))) else {
            ui::panel(ui, "Pattern", |ui| {
                ui.weak("Point at a pair on the board to see how it runs. Click to keep it here, with what it was made from.");
            });
            return;
        };
        ui::title_bar(ui, "Pair", |ui| {
            if self.levels.patterns.selected != Some(id) {
                return;
            }
            if ui.add(ui::icon_button(icons::ICON_CLOSE)).accessible_name("Clear the selection").on_hover_text("Clear (Esc)").clicked() {
                wanted = Some(Wanted::Clear);
            }
            let view = ui.add(ui::icon_button(icons::ICON_VISIBILITY)).accessible_name("Move the view to it");
            if view.on_hover_text("Move the view to it").clicked() {
                wanted = bounds_of(pair.stretches.iter().flat_map(|stretch| &stretch.parts)).map(Wanted::View);
            }
        });
        ui::panel_body(ui, |ui| {
            let of = |i: usize| format!("{} of {}", mm(pair.beside_m[i]), mm(pair.traces_m[i]));
            let (names, chosen_by) = match pair.chosen_by {
                ChosenBy::Names => (["Net +", "Net −"], "The names match"),
                ChosenBy::Alone => (["First net", "Second net"], "Beside no other trace"),
            };
            facts_ui(ui, vec![
                (names[0], pair.nets[0].clone()),
                ("Side by side", of(0)),
                (names[1], pair.nets[1].clone()),
                ("Side by side", of(1)),
                ("Gap", gap_text(gap_of(pair))),
                ("Chosen by", chosen_by.to_owned()),
            ]);
            let stretch_row = |stretch: &PairStretch| {
                let (on, gap) = (layer_name(&self.board, stretch.layer), gap_text(stretch.gap_m()));
                Some((format!("{on} · {} · gap {gap}", mm(stretch.length_m())), Wanted::View(bounds_of(&stretch.parts)?)))
            };
            let mut stretches: Vec<&PairStretch> = pair.stretches.iter().collect();
            stretches.sort_by(|a, b| b.length_m().total_cmp(&a.length_m()));
            let rows = stretches.into_iter().filter_map(stretch_row).collect();
            list_ui(ui, "Stretches", "Where the two run side by side without a break, the longest first", rows, &mut wanted);

            if let Some(found) = self.levels.found() {
                let traces = pair.traces().into_iter().map(ElementId::Trace);
                let rows = traces.map(|id| (short_name(&self.board, found, id), Wanted::Element(id))).collect();
                list_ui(ui, "Made From", "The trace segments that are beside each other", rows, &mut wanted);
            }
            ui.add_space(12.0);
            ui.strong("Traces").on_hover_text("Whether it is calculated on the Impedance tab");
            let mut calculated = self.profiles.features().filter(|(nets, _)| nets.len() == 2 && nets.iter().all(|net| pair.has(net)));
            match calculated.next() {
                Some((nets, features)) => {
                    let length_m: f64 = features.lines().map(|line| line.length_m()).sum();
                    ui.label(format!("{}: calculated along {}", nets.join(" / "), mm(length_m)));
                }
                None => {
                    ui.weak("Not calculated yet. Do that on the Impedance tab, where a click on one of its nets chooses both.");
                }
            }
        });
        match wanted {
            Some(Wanted::Clear) => self.levels.patterns.clear_selection(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::levels::place;
    use pcb_features::{Elements, Patterns};
    use pcb_import::PcbBoard;

    #[test]
    fn a_pair_says_its_gap_and_place() {
        assert_eq!(gap_text([0.2286e-3, 0.2287e-3]), "0.229 mm");
        assert_eq!(gap_text([0.15e-3, 0.4e-3]), "0.150 to 0.400 mm");
        let board = PcbBoard::demo_4layer_differential();
        let found = Patterns::find(&board, &Elements::copper_of(&board));
        let pair = &found.pairs[0];
        assert_eq!(title(pair), "USB_DP / USB_DN");
        let (min, max) = bounds_of(pair.stretches.iter().flat_map(|stretch| &stretch.parts)).unwrap();
        assert_eq!([min[0], max[0]], [0.0, 20.0e-3]);
        assert!(place(min).starts_with("(0.000, -0.2"), "{}", place(min));
    }
}
