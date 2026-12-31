//! Where the impedance profile starts and ends: the pins that are its ports, picked by a click on the board or
//! from a list.
//!
//! @design(trace_impedance)

use egui::{Painter, Pos2};

use super::{
    PcbImportPage,
    canvas::HoveredItem,
    draw::{BoardColors, Pill},
    impedance::TraceMode,
    overlay::BoardView,
};
use visualiser_ui::ui;
use pcb_features::{path::part_of, reference::is_ground_name};
use pcb_import::{CopperFeature, FeatureRole, PcbBoard, Polarity, geometry::hypot2};

/// The pins that were picked for port 1 and port 2, such as `U4.29`, and where the ports were moved to from there. Without
/// any, the longest way is taken.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Ports {
    pins: [Option<String>; 2],
    /// As [`TraceConfig::range_m`](pcb_features::TraceConfig::range_m).
    range_m: Option<[f64; 2]>,
}

impl Ports {
    pub(super) fn new(ends: Option<[String; 2]>, range_m: Option<[f64; 2]>) -> Self {
        Self { pins: ends.map_or([None, None], |ends| ends.map(Some)), range_m }
    }

    /// Where they were moved to. `None` if they are at the ends of the trace.
    pub(super) fn range_m(&self) -> Option<[f64; 2]> {
        self.range_m
    }

    pub(super) fn set_range(&mut self, range_m: Option<[f64; 2]>) {
        self.range_m = range_m;
    }

    /// Both of them, or `None` to find them.
    pub(super) fn ends(&self) -> Option<[String; 2]> {
        match &self.pins {
            [Some(start), Some(end)] => Some([start.clone(), end.clone()]),
            _ => None,
        }
    }

    pub(super) fn get(&self, index: usize) -> Option<&str> {
        self.pins[index].as_deref()
    }

    /// The port that still has to be picked, after the other one was.
    pub(super) fn missing(&self) -> Option<usize> {
        match self.pins {
            [Some(_), None] => Some(1),
            [None, Some(_)] => Some(0),
            _ => None,
        }
    }

    /// Puts port `index` at `pin`. `pins` are all of the net: if it has two, the other port is at the other one.
    pub(super) fn set(&mut self, index: usize, pin: &str, pins: &[String]) {
        // Another way, which the places aren't on
        self.range_m = None;
        let other = &mut self.pins[1 - index];
        if other.as_deref() == Some(pin) {
            *other = None;
        }
        if let ([a, b], None) = (pins, &other) {
            *other = Some(if a == pin { b } else { a }.clone());
        }
        self.pins[index] = Some(pin.to_owned());
    }

    /// The first click is port 1 and the second is port 2. With both picked, it starts again.
    pub(super) fn click(&mut self, pin: &str, pins: &[String]) {
        match self.missing() {
            // The same one again
            Some(missing) if self.get(1 - missing) == Some(pin) => *self = Self::default(),
            Some(missing) => self.set(missing, pin, pins),
            None => {
                *self = Self::default();
                self.set(0, pin, pins);
            }
        }
    }
}

/// `U4.29` if it is a pad of a part.
fn pin_name(feature: &CopperFeature) -> Option<String> {
    Some(format!("{}.{}", feature.refdes.as_ref()?, feature.pin.as_ref()?))
}

fn middle(feature: &CopperFeature) -> [f64; 2] {
    let (min, max) = feature.shape.aabb();
    [0, 1].map(|k| 0.5 * (min[k] + max[k]))
}

/// The pads of parts on `net`, with the index of their layer. One through a hole has several.
fn pads<'a>(board: &'a PcbBoard, net: &'a str) -> impl Iterator<Item = (String, usize, &'a CopperFeature)> {
    let layers = board.layers.iter().enumerate();
    layers.flat_map(move |(i, layer)| {
        let of_net = layer.features.iter().filter(move |f| f.net.as_deref() == Some(net));
        of_net.filter_map(move |f| Some((pin_name(f)?, i, f)))
    })
}

fn pins(board: &PcbBoard, net: &str) -> Vec<String> {
    let mut pins: Vec<String> = pads(board, net).map(|(pin, ..)| pin).collect();
    pins.sort();
    pins.dedup();
    pins
}

/// The pin of `net` on the same part that is closest to `at`.
fn pin_beside(board: &PcbBoard, net: &str, pin: &str, at: [f64; 2]) -> Option<String> {
    let away = |f: &CopperFeature| hypot2(middle(f)[0] - at[0], middle(f)[1] - at[1]);
    pads(board, net)
        .filter(|(name, ..)| part_of(name) == part_of(pin))
        .min_by(|a, b| away(a.2).total_cmp(&away(b.2)))
        .map(|(name, ..)| name)
}

impl PcbImportPage {
    /// The pad under the pointer that a port can go on: its net and pin, and where it is.
    fn port_pad(&self) -> Option<(&str, String, [f64; 2])> {
        let is_on_layer = |i: usize| match self.hovered_item {
            Some(HoveredItem::Feature { layer_idx, .. }) => i == layer_idx,
            // Through all of them
            Some(HoveredItem::Drill(_)) => true,
            None => false,
        };
        let at = self.cursor_board_m?;
        let layers = self.board.layers.iter().enumerate().filter(|(i, _)| is_on_layer(*i));
        layers.flat_map(|(_, layer)| &layer.features).find_map(|f| {
            let net = f.net.as_deref().filter(|net| !is_ground_name(net))?;
            let is_pad = f.polarity == Polarity::Dark && f.refdes.is_some() && f.shape.contains_point(at);
            is_pad.then(|| Some((net, pin_name(f)?, middle(f)))).flatten()
        })
    }

    /// The net of the trace, pad or via under the pointer, if a signal can be on it.
    pub(super) fn signal_under_pointer(&self) -> Option<String> {
        let net = match self.hovered_item.as_ref()? {
            HoveredItem::Drill(i) => self.board.drills.get(*i)?.net.clone(),
            HoveredItem::Feature { layer_idx, feat_idx } => {
                let feature = self.board.layers.get(*layer_idx)?.features.get(*feat_idx)?;
                feature.net.clone().filter(|_| feature.role != FeatureRole::Pour)
            }
        };
        net.filter(|net| !net.is_empty() && !is_ground_name(net))
    }

    /// The pin of the first net that a click on a pad is for. A pair has its ports on its positive net.
    fn pin_on_first_net(&self, pin: &str, at: [f64; 2], first: &str) -> Option<String> {
        let is_own = pads(&self.board, first).any(|(name, ..)| name == pin);
        if is_own { Some(pin.to_owned()) } else { pin_beside(&self.board, first, pin, at) }
    }

    /// The nets that are chosen if `net` is clicked: itself, and its partner if it is one of a pair.
    pub(super) fn nets_for(&self, net: &str) -> Vec<String> {
        let chosen = self.profile_inputs().nets;
        if chosen.iter().any(|name| name == net) {
            return chosen;
        }
        self.patterns.pair_of(net).map_or_else(|| vec![net.to_owned()], |pair| pair.nets.to_vec())
    }

    pub(super) fn choose_nets(&mut self, nets: &[String]) {
        if self.profile_inputs().nets == nets {
            return;
        }
        let mode = if nets.len() == 2 { TraceMode::Differential } else { TraceMode::SingleEnded };
        self.set_mode(mode);
        self.net_primary = nets[0].clone();
        if let Some(partner) = nets.get(1) {
            self.net_secondary = partner.clone();
        }
        self.nets_changed();
    }

    /// A click on the Impedance tab: on a pad it picks a port, on a result its cross-section or via, and on
    /// other copper the net. Beside everything, it shows all labels again.
    pub(super) fn click_on_trace_board(&mut self, view: &BoardView<'_>, pos: Pos2) {
        if let Some((net, pin, at)) = self.port_pad().map(|(net, pin, at)| (net.to_owned(), pin, at)) {
            let nets = self.nets_for(&net);
            self.choose_nets(&nets);
            if let Some(pin) = self.pin_on_first_net(&pin, at, &nets[0]) {
                self.ports.click(&pin, &pins(&self.board, &nets[0]));
            }
            self.clear_highlight();
            return;
        }
        let hit = self.pick_on_profiles(view, pos);
        if hit.is_none()
            && let Some(net) = self.signal_under_pointer()
        {
            self.choose_nets(&self.nets_for(&net));
        }
        self.select_on_board(hit);
    }

    /// What a click on the pad under the pointer does.
    pub(super) fn port_hint(&self) -> Option<String> {
        let (net, pin, at) = self.port_pad()?;
        let nets = self.nets_for(net);
        let Some(own) = self.pin_on_first_net(&pin, at, &nets[0]) else {
            return Some(format!("{pin} · {net}"));
        };
        let is_chosen = self.profile_inputs().nets == nets;
        let mut ports = if is_chosen { self.ports.clone() } else { Ports::default() };
        ports.click(&own, &pins(&self.board, &nets[0]));
        let does = match (0..2).find(|&i| ports.get(i) == Some(&own)) {
            Some(i) => format!("click for port {}", i + 1),
            None => "click to clear the ports".to_owned(),
        };
        Some(format!("{pin} · {net} · {does}"))
    }

    /// The pins that the path goes between: the picked ones, or those that were found for the result.
    pub(super) fn shown_ports(&self) -> [Option<&str>; 2] {
        let found = self.solved().filter(|p| {
            self.ports == Ports::default()
                && p.inputs.config.trace.ends.is_none()
                && p.inputs.nets.first() == Some(&self.net_primary)
        });
        let found = found.and_then(|p| p.results.coverage.first());
        [0, 1].map(|i| self.ports.get(i).or_else(|| found?.ends[i].as_deref()))
    }

    /// The marks of the ports on the board.
    pub(super) fn port_pills(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>) -> Vec<Pill> {
        let spans = self.board.stackup.z_spans_from_bottom();
        let mut pills = Vec::new();
        if let Some(places) = self.moved_ports() {
            for (i, ([x, y], row)) in places.into_iter().enumerate() {
                if let Some(point) = (view.project)([x, y, spans.get(row).map_or(0.0, |span| span.1)]) {
                    pills.push(Pill::new(painter, point - egui::vec2(0.0, 18.0), &format!("Port {}", i + 1), colors.label));
                }
            }
            return pills;
        }
        for (i, pin) in self.shown_ports().into_iter().enumerate() {
            let Some((_, layer, pad)) = pin.and_then(|pin| {
                pads(&self.board, &self.net_primary).find(|(name, ..)| name == pin)
            }) else {
                continue;
            };
            let at = middle(pad);
            // The pad of the other net has its name beside it
            let is_pair = self.mode == TraceMode::Differential;
            let partner = pads(&self.board, &self.net_secondary)
                .filter(|(name, i, _)| is_pair && *i == layer && pin.map(part_of) == Some(part_of(name)))
                .map(|(.., pad)| middle(pad))
                .min_by(|a, b| {
                    let away = |p: &[f64; 2]| hypot2(p[0] - at[0], p[1] - at[1]);
                    away(a).total_cmp(&away(b))
                });
            let (_, max) = pad.shape.aabb();
            let z = spans.get(self.board.layers[layer].stackup_row).map_or(0.0, |span| span.1);
            let project = |[x, y]: [f64; 2]| (view.project)([x, y, z]);
            if let (Some(point), Some(edge)) = (project(at), project([at[0], max[1]])) {
                let is_partner_above = partner.and_then(project).is_some_and(|p| p.y < point.y - 1.0);
                let side = if is_partner_above { 1.0 } else { -1.0 };
                // Clear of the pad's own name too
                let label = Pos2::new(point.x, point.y + side * (point.distance(edge) + 14.0));
                let text = format!("Port {}", i + 1);
                pills.push(Pill::new(painter, label, &text, colors.label));
            }
        }
        pills
    }

    /// The two ends, below the nets. Boards without named pins have nothing to pick.
    pub(super) fn ports_ui(&mut self, ui: &mut egui::Ui) {
        if let Some([from, to]) = self.ports.range_m() {
            let help = "The ports were moved along the trace, on the Route level of the Board Inspector. The distances are along \
                        the trace from its first pin, without the vias.";
            ui::setting_row(ui, "Moved to", help, |ui| {
                ui.horizontal(|ui| {
                    ui.label(format!("{:.2} to {:.2} mm", from * 1e3, to * 1e3));
                    let back = ui.add(ui::icon_button(ui::icons::ICON_CLOSE)).accessible_name("Put both ports at the ends of the trace");
                    if back.on_hover_text("Put both ports at the ends of the trace").clicked() {
                        self.ports.set_range(None);
                    }
                })
                .response
            });
        }
        let pins = pins(&self.board, &self.net_primary);
        if pins.len() < 2 {
            return;
        }
        let mut picked = None;
        let shown = self.shown_ports().map(|pin| pin.map(str::to_owned));
        for (i, found) in shown.into_iter().enumerate() {
            let text = match (self.ports.get(i), found) {
                (Some(pin), _) => pin.to_owned(),
                (None, Some(found)) => format!("automatic ({found})"),
                (None, None) if self.ports.missing().is_some() => "click a pad".to_owned(),
                (None, None) => "automatic".to_owned(),
            };
            let help = "The pin where the trace starts or ends. Click a pad on the board to pick it: the first click \
                        is port 1, the second port 2. Automatic is the longest way between two pins. A port can be moved from \
                        its pin along the trace, on the Route level of the Board Inspector.";
            ui::setting_row(ui, ["Port 1", "Port 2"][i], help, |ui| {
                egui::ComboBox::from_id_salt(("pcb_import:port", i))
                    .selected_text(text)
                    .show_ui(ui, |ui| {
                        let current = self.ports.get(i);
                        if ui.selectable_label(current.is_none(), "automatic").clicked() {
                            picked = Some((i, None));
                        }
                        for pin in &pins {
                            if ui.selectable_label(current == Some(pin), pin).clicked() {
                                picked = Some((i, Some(pin.clone())));
                            }
                        }
                    })
                    .response
            });
        }
        match picked {
            Some((i, Some(pin))) => self.ports.set(i, &pin, &pins),
            // One alone isn't enough
            Some((_, None)) => self.ports = Ports::default(),
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picked(clicks: &[&str], pins: &[&str]) -> [Option<String>; 2] {
        let pins: Vec<String> = pins.iter().map(|&pin| pin.to_owned()).collect();
        let mut ports = Ports::default();
        clicks.iter().for_each(|pin| ports.click(pin, &pins));
        ports.pins
    }

    #[test]
    fn clicks_pick_port_1_then_port_2_then_start_again() {
        let ports = |a: &str, b: &str| [a, b].map(|pin| (!pin.is_empty()).then(|| pin.to_owned()));
        let three = ["R1.1", "U1.4", "U2.7"];
        assert_eq!(picked(&["U1.4"], &three), ports("U1.4", ""));
        assert_eq!(picked(&["U1.4", "R1.1"], &three), ports("U1.4", "R1.1"));
        assert_eq!(picked(&["U1.4", "R1.1", "U2.7"], &three), ports("U2.7", ""));
        assert_eq!(picked(&["U1.4", "U1.4"], &three), ports("", ""));

        // With two pins, one click is enough, and one on the other turns it round
        let two = ["U1.4", "U2.7"];
        assert_eq!(picked(&["U2.7"], &two), ports("U2.7", "U1.4"));
        assert_eq!(picked(&["U2.7", "U1.4"], &two), ports("U1.4", "U2.7"));
    }

    #[test]
    fn a_port_from_the_list_keeps_the_other_one() {
        let pins = ["R1.1", "U1.4", "U2.7"].map(String::from);
        let mut ports = Ports::new(Some(["U1.4".into(), "R1.1".into()]), Some([1.0e-3, 2.0e-3]));
        ports.set(1, "U2.7", &pins);
        assert_eq!(ports.range_m(), None, "it was on the way to the other pin");
        assert_eq!(ports.ends(), Some(["U1.4".into(), "U2.7".into()]));
        ports.set(0, "U2.7", &pins);
        assert_eq!((ports.get(0), ports.missing()), (Some("U2.7"), Some(1)), "both can't be at one pin");
    }
}
