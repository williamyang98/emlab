//! The Search tab beside the board: its nets, components, vias, ports and copper, and what of it is
//! highlighted.
//!
//! @design(pcb_visualisation)

use std::collections::{BTreeMap, BTreeSet};

use egui::{Painter, Shape, Stroke};
use visualiser_ui::ui::{self, SearchQuery, icons};

use super::{
    NetStats, PageSubTab, PcbImportPage, build_net_stats,
    canvas::HoveredItem,
    count,
    draw::{BoardColors, around},
    impedance::TraceMode,
    overlay::BoardView,
};
use crate::highlight::Highlight;
use pcb_import::{PcbBoard, Polarity, PortSpec};

/// More rows than this in a group aren't of use, and would take long to draw.
const MAX_ROWS: usize = 50;

pub(super) type Bounds = ([f64; 2], [f64; 2]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    Nets,
    Components,
    Drills,
    Ports,
    /// Single traces, pads and pours. There are many, so they need a query.
    Copper,
}

impl Group {
    const ALL: [Self; 5] = [Self::Nets, Self::Components, Self::Drills, Self::Ports, Self::Copper];

    fn label(self) -> &'static str {
        match self {
            Self::Nets => "Nets",
            Self::Components => "Components",
            Self::Drills => "Vias & Holes",
            Self::Ports => "Ports",
            Self::Copper => "Copper",
        }
    }
}

/// What a click on a row shows.
#[derive(Clone, Debug, PartialEq)]
enum Target {
    Highlight(Highlight),
    /// One via, hole or piece of copper, with its net.
    Item(HoveredItem),
}

/// Something on the board that can be found.
#[derive(Clone, Debug)]
struct BoardItem {
    group: Group,
    /// For `type:`, such as "via".
    kind: &'static str,
    name: String,
    detail: String,
    /// The detail in words, where it is only letters.
    in_words: Option<String>,
    /// What free text is searched in, in lower case like `nets` and `layers`.
    text: String,
    nets: Vec<String>,
    layers: Vec<String>,
    /// For `role:`, such as "pad".
    role: &'static str,
    bounds: Option<Bounds>,
    target: Target,
}

impl BoardItem {
    fn matches(&self, query: &SearchQuery) -> bool {
        let is = |value: &str, wanted: &Option<String>| {
            wanted.as_ref().is_none_or(|w| value.contains(w.as_str()))
        };
        let has = |values: &[String], wanted: &Option<String>| {
            wanted.is_none() || values.iter().any(|value| is(value, wanted))
        };
        is(self.kind, &query.kind)
            && is(self.role, &query.role)
            && has(&self.nets, &query.net)
            && has(&self.layers, &query.layer)
            && query.terms.iter().all(|term| self.text.contains(term.as_str()))
    }

    /// Prepares what is searched, because that is done in every frame.
    fn index(&mut self) {
        for name in self.nets.iter_mut().chain(&mut self.layers) {
            *name = name.to_lowercase();
        }
        // A net is on most layers, so those would only be in the way
        let layers = if self.group == Group::Nets { String::new() } else { self.layers.join(" ") };
        let nets = self.nets.join(" ");
        self.text = format!("{} {} {nets} {layers}", self.kind, self.name.to_lowercase());
    }
}

/// All that can be found on a board, and how it is searched.
#[derive(Default)]
pub(super) struct BoardSearch {
    query: String,
    /// Shows one group only.
    group: Option<Group>,
    items: Vec<BoardItem>,
}

impl BoardSearch {
    pub(super) fn of_board(board: &PcbBoard) -> Self {
        Self { items: collect_items(board), ..Self::default() }
    }

    fn found(&self, group: Group, query: &SearchQuery) -> Vec<&BoardItem> {
        self.items.iter().filter(|item| item.group == group && item.matches(query)).collect()
    }
}

/// "J2" is before "J10".
fn natural_key(name: &str) -> (String, u64, String) {
    let start = name.find(|c: char| c.is_ascii_digit()).unwrap_or(name.len());
    let (prefix, rest) = name.split_at(start);
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    let (number, suffix) = rest.split_at(end);
    (prefix.to_owned(), number.parse().unwrap_or(0), suffix.to_owned())
}

/// What is known of a net or component from its parts.
#[derive(Default)]
struct Parts {
    bounds: Option<Bounds>,
    /// Indices into the copper layers.
    layers: BTreeSet<usize>,
    nets: BTreeSet<String>,
    pins: BTreeSet<String>,
}

impl Parts {
    fn add(&mut self, (min, max): Bounds, layer: Option<usize>) {
        let (low, high) = self.bounds.get_or_insert((min, max));
        for k in 0..2 {
            low[k] = low[k].min(min[k]);
            high[k] = high[k].max(max[k]);
        }
        self.layers.extend(layer);
    }
}

fn collect_items(board: &PcbBoard) -> Vec<BoardItem> {
    let mut nets: BTreeMap<&str, Parts> = BTreeMap::new();
    let mut components: BTreeMap<&str, Parts> = BTreeMap::new();
    let mut copper = Vec::new();
    for (layer_idx, layer) in board.layers.iter().enumerate() {
        for (feat_idx, f) in layer.features.iter().enumerate() {
            if f.polarity != Polarity::Dark {
                continue;
            }
            let bounds = f.shape.aabb();
            let net = f.net.as_deref().filter(|net| !net.is_empty());
            if let Some(net) = net {
                nets.entry(net).or_default().add(bounds, Some(layer_idx));
            }
            if let Some(refdes) = f.refdes.as_deref().filter(|refdes| !refdes.is_empty()) {
                let parts = components.entry(refdes).or_default();
                parts.add(bounds, Some(layer_idx));
                parts.nets.extend(net.map(str::to_owned));
                parts.pins.extend(f.pin.clone());
            }
            let role = f.role.label();
            let name = match (&f.refdes, &f.pin) {
                (Some(refdes), Some(pin)) => format!("{refdes}:{pin}"),
                (Some(refdes), None) => refdes.clone(),
                _ => role.to_owned(),
            };
            copper.push(BoardItem {
                group: Group::Copper,
                in_words: None,
                kind: role,
                detail: format!("{} · {}", net.unwrap_or("no net"), layer.name),
                name,
                nets: net.map(str::to_owned).into_iter().collect(),
                layers: vec![layer.name.clone()],
                role,
                bounds: Some(bounds),
                text: String::new(),
                target: Target::Item(HoveredItem::Feature { layer_idx, feat_idx }),
            });
        }
    }

    let layer_name = |row: usize| board.layer_by_row(row).map_or("?", |layer| layer.name.as_str());
    let mut drills = Vec::new();
    for (i, d) in board.drills.iter().enumerate() {
        let bounds = d.shape().aabb();
        let (start, end) = (d.start_layer.min(d.end_layer), d.start_layer.max(d.end_layer));
        if let Some(net) = d.net.as_deref().filter(|net| !net.is_empty()) {
            nets.entry(net).or_default().add(bounds, None);
        }
        let kind = if d.plated { "via" } else { "hole" };
        let spans = |row: usize| (start..=end).contains(&row);
        drills.push(BoardItem {
            group: Group::Drills,
            in_words: None,
            kind,
            name: d.net.clone().unwrap_or_else(|| kind.to_owned()),
            detail: format!(
                "({:.2}, {:.2}) · {} · {} – {}",
                d.center[0] * 1e3,
                d.center[1] * 1e3,
                d.size_label(),
                layer_name(start),
                layer_name(end)
            ),
            nets: d.net.clone().into_iter().collect(),
            layers: board.layers.iter().filter(|l| spans(l.stackup_row)).map(|l| l.name.clone()).collect(),
            role: kind,
            bounds: Some(bounds),
            text: String::new(),
            target: Target::Item(HoveredItem::Drill(i)),
        });
    }

    let names = |layers: &BTreeSet<usize>| -> Vec<String> {
        layers.iter().map(|&i| board.layers[i].name.clone()).collect()
    };
    let stats = build_net_stats(board);
    let mut items: Vec<BoardItem> = nets
        .into_iter()
        .map(|(net, parts)| BoardItem {
            group: Group::Nets,
            kind: "net",
            name: net.to_owned(),
            detail: stats.get(net).map(NetStats::to_string).unwrap_or_default(),
            in_words: stats.get(net).map(NetStats::in_words),
            nets: vec![net.to_owned()],
            layers: names(&parts.layers),
            role: "",
            bounds: parts.bounds,
            text: String::new(),
            target: Target::Highlight(Highlight::Nets(vec![net.to_owned()])),
        })
        .collect();
    let mut components: Vec<(&str, Parts)> = components.into_iter().collect();
    components.sort_by_cached_key(|(refdes, _)| natural_key(refdes));
    items.extend(components.into_iter().map(|(refdes, parts)| {
        let layers = names(&parts.layers);
        BoardItem {
            group: Group::Components,
            in_words: None,
            kind: "component",
            name: refdes.to_owned(),
            detail: format!("{} · {}", count(parts.pins.len(), "pin"), layers.join(", ")),
            nets: parts.nets.into_iter().collect(),
            layers,
            role: "",
            bounds: parts.bounds,
            text: String::new(),
            target: Target::Highlight(Highlight::Component(refdes.to_owned())),
        }
    }));
    items.extend(drills);
    items.extend(board.ports.iter().map(|port| port_item(port, layer_name)));
    items.extend(copper);
    items.iter_mut().for_each(BoardItem::index);
    items
}

fn port_item<'a>(port: &PortSpec, layer_name: impl Fn(usize) -> &'a str) -> BoardItem {
    let (name, layer, z0, nets, [a, b]) = match port {
        PortSpec::SingleEnded { name, pos, layer, z0_ohms, net } => {
            (name, *layer, *z0_ohms, vec![net.clone()], [*pos, *pos])
        }
        PortSpec::Differential { name, pos_p, pos_n, layer, z_diff_ohms, net_p, net_n } => {
            (name, *layer, *z_diff_ohms, vec![net_p.clone(), net_n.clone()], [*pos_p, *pos_n])
        }
    };
    let nets: Vec<String> = nets.into_iter().flatten().collect();
    let layer = layer_name(layer);
    BoardItem {
        group: Group::Ports,
        in_words: None,
        kind: "port",
        name: name.clone(),
        detail: format!("{z0:.0} Ω · {} · {layer}", nets.join(" / ")),
        layers: vec![layer.to_owned()],
        role: "",
        bounds: Some(([a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])])),
        text: String::new(),
        target: Target::Highlight(Highlight::Nets(nets.clone())),
        nets,
    }
}

impl PcbImportPage {
    /// What stands out on the board: what was picked, or else the trace in the controls of the Impedance tab.
    pub(super) fn shown_highlight(&self) -> Highlight {
        let is_trace = self.sub_tab == PageSubTab::Impedance && self.highlight_trace;
        if (self.shows_elements() || self.shows_patterns()) && !self.highlight.is_some() {
            return Highlight::Faded;
        }
        if self.highlight.is_some() || !is_trace {
            return self.highlight.clone();
        }
        let pair = [&self.net_primary, &self.net_secondary];
        let nets = &pair[..if self.mode == TraceMode::Differential { 2 } else { 1 }];
        let nets: Vec<String> = nets.iter().filter(|net| !net.is_empty()).map(|&net| net.clone()).collect();
        // A board may have no nets, and shouldn't be dimmed for that
        if nets.is_empty() { Highlight::None } else { Highlight::Nets(nets) }
    }

    pub(super) fn clear_highlight(&mut self) {
        self.highlight = Highlight::None;
        self.selected_item = None;
    }

    /// Highlights `item` with its net, and marks it.
    pub(super) fn highlight_item(&mut self, item: HoveredItem) {
        let net = match &item {
            HoveredItem::Drill(i) => self.board.drills.get(*i).and_then(|d| d.net.clone()),
            HoveredItem::Feature { layer_idx, feat_idx } => {
                let layer = self.board.layers.get(*layer_idx);
                layer.and_then(|l| l.features.get(*feat_idx)).and_then(|f| f.net.clone())
            }
        };
        self.highlight = net.map_or(Highlight::None, |net| Highlight::Nets(vec![net]));
        self.selected_item = Some(item);
    }

    fn is_target_shown(&self, target: &Target) -> bool {
        match target {
            Target::Highlight(highlight) => self.selected_item.is_none() && self.highlight == *highlight,
            Target::Item(item) => self.selected_item.as_ref() == Some(item),
        }
    }

    fn show_target(&mut self, target: Target) {
        match target {
            Target::Highlight(highlight) => {
                self.clear_highlight();
                self.highlight = highlight;
            }
            Target::Item(item) => self.show_item(item),
        }
    }

    /// Highlights `item`, and shows its layer if that is off.
    pub(super) fn show_item(&mut self, item: HoveredItem) {
        // It can't be seen on a hidden layer
        if let HoveredItem::Feature { layer_idx, .. } = item
            && let Some(is_visible) = self.layer_visible.get_mut(layer_idx)
            && !*is_visible
        {
            *is_visible = true;
            self.preview3d.invalidate();
        }
        self.highlight_item(item);
    }

    /// The search box, which stays in place, over a list of what was found.
    pub(super) fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel_body(ui, |ui| {
            ui::search_box(
                ui,
                &mut self.search.query,
                "Search nets, parts, vias…",
                "Text, or one of these: net:, layer:, role: (trace, pad, pour), \
                 type: (net, component, via, hole, port)",
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.search.group, None, "All");
                for group in Group::ALL {
                    if self.search.items.iter().any(|item| item.group == group) {
                        ui.selectable_value(&mut self.search.group, Some(group), group.label());
                    }
                }
            });
            // Always there, so that the list doesn't move under the pointer
            let can_clear = self.highlight.is_some() || self.selected_item.is_some();
            let clear = egui::Button::new(ui::icon_text(icons::ICON_CLOSE, "Clear highlight")).small();
            if ui.add_enabled(can_clear, clear).on_hover_text("Esc").clicked() {
                self.clear_highlight();
            }
        });

        let query = SearchQuery::parse(&self.search.query);
        let mut picked: Option<(Target, Option<Bounds>)> = None;
        ui::panel_stack(ui, "pcb_import:search_results", |ui| {
            let mut has_results = false;
            for group in Group::ALL {
                let is_wanted = match self.search.group {
                    Some(only) => only == group,
                    None => group != Group::Copper || !query.is_empty(),
                };
                let found = if is_wanted { self.search.found(group, &query) } else { Vec::new() };
                if found.is_empty() {
                    continue;
                }
                has_results = true;
                ui::panel(ui, &format!("{} ({})", group.label(), found.len()), |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for item in found.iter().take(MAX_ROWS) {
                        if let Some(focus) = self.item_row_ui(ui, item) {
                            picked = Some((item.target.clone(), focus));
                        }
                    }
                    if let Some(more @ 1..) = found.len().checked_sub(MAX_ROWS) {
                        ui.weak(format!("{more} more. Search for something narrower."));
                    }
                });
            }
            if !has_results {
                ui::panel_body(ui, |ui| ui.weak("Nothing on the board matches."));
            }
        });
        if let Some((target, focus)) = picked {
            if focus.is_none() && self.is_target_shown(&target) {
                self.clear_highlight();
            } else {
                self.show_target(target);
            }
            self.focus = focus.or(self.focus);
        }
    }

    /// Returns what was clicked: the row, or its button for moving the view to these bounds.
    fn item_row_ui(&self, ui: &mut egui::Ui, item: &BoardItem) -> Option<Option<Bounds>> {
        let is_shown = self.is_target_shown(&item.target);
        let (is_clicked, is_focused) = egui::Sides::new().shrink_left().truncate().show(
            ui,
            |ui| {
                let mut text = egui::text::LayoutJob::default();
                let font = egui::TextStyle::Button.resolve(ui.style());
                let visuals = ui.visuals();
                let [strong, weak] = if is_shown {
                    [visuals.selection.stroke.color; 2]
                } else {
                    [visuals.text_color(), visuals.weak_text_color()]
                };
                text.append(&item.name, 0.0, egui::TextFormat::simple(font.clone(), strong));
                text.append(&item.detail, 8.0, egui::TextFormat::simple(font, weak));
                let help = format!("{}\n{}", item.name, item.in_words.as_ref().unwrap_or(&item.detail));
                ui.selectable_label(is_shown, text).on_hover_text(help).clicked()
            },
            |ui| {
                let button = ui.small_button(icons::ICON_VISIBILITY);
                let button = button.accessible_name(format!("Move the view to {}, {}", item.name, item.detail));
                item.bounds.is_some() && button.on_hover_text("Move the view to it").clicked()
            },
        );
        if is_focused {
            Some(item.bounds)
        } else {
            is_clicked.then_some(None)
        }
    }

    /// A frame around the via or copper that was picked.
    pub(super) fn draw_selected_item(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>) {
        let spans = self.board.stackup.z_spans_from_bottom();
        // So that it is beside the copper, not on it
        let margin = 3.0 / view.pixels_per_m;
        let (outline, row) = match self.selected_item {
            Some(HoveredItem::Drill(i)) => {
                let Some(d) = self.board.drills.get(i) else { return };
                let row = d.start_layer.min(d.end_layer);
                let measured = || self.board.measure_pad_diameter_m(d.center, row, d.net.as_deref());
                let pad = d.pad_diameter_m.or_else(measured).unwrap_or(d.drill_diameter_m);
                (around(&d.ends(), 0.5 * pad + margin), row)
            }
            Some(HoveredItem::Feature { layer_idx, feat_idx }) => {
                let Some(layer) = self.board.layers.get(layer_idx) else { return };
                let Some(f) = layer.features.get(feat_idx) else { return };
                let (min, max) = f.shape.aabb();
                let (min, max) = (min.map(|c| c - margin), max.map(|c| c + margin));
                (vec![min, [max[0], min[1]], max, [min[0], max[1]]], layer.stackup_row)
            }
            None => return,
        };
        let z = spans.get(row).map_or(0.0, |(_, high)| *high);
        let points: Option<Vec<_>> = outline.iter().map(|p| (view.project)([p[0], p[1], z])).collect();
        if let Some(points) = points {
            painter.add(Shape::closed_line(points, Stroke::new(2.0, colors.text)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(search: &BoardSearch, group: Group, query: &str) -> Vec<String> {
        let found = search.found(group, &SearchQuery::parse(query));
        found.into_iter().map(|item| item.name.clone()).collect()
    }

    #[test]
    fn finds_every_kind_of_thing_on_the_board() {
        let mut board = PcbBoard::demo_4layer_differential();
        for (i, f) in board.layers[0].features.iter_mut().filter(|f| f.net.is_some()).enumerate() {
            f.refdes = Some(if i % 2 == 0 { "J10" } else { "J2" }.to_owned());
            f.pin = Some(i.to_string());
        }
        let search = BoardSearch::of_board(&board);
        assert_eq!(names(&search, Group::Nets, "usb"), ["USB_DN", "USB_DP"]);
        assert_eq!(names(&search, Group::Components, ""), ["J2", "J10"]);
        assert_eq!(names(&search, Group::Drills, "net:usb_dp").len(), 1);
        assert_eq!(names(&search, Group::Drills, "type:via usb").len(), 2);
        assert_eq!(search.found(Group::Ports, &SearchQuery::default()).len(), board.ports.len());

        let bottom = &board.layers.last().unwrap().name;
        let query = format!("role:trace layer:{bottom} net:usb_dn");
        let on_bottom = names(&search, Group::Copper, &query).len();
        let is_wanted = |f: &&pcb_import::CopperFeature| f.net.as_deref() == Some("USB_DN");
        let traces = board.layers.last().unwrap().features.iter().filter(is_wanted);
        assert_eq!(on_bottom, traces.filter(|f| f.role == pcb_import::FeatureRole::Trace).count());
        assert!(on_bottom > 0);
        assert!(names(&search, Group::Nets, "nothing").is_empty());
    }
}
