//! The route of the chosen trace, drawn over the board: what the signal meets on its way, and where its ports can be.
//!
//! @design(pcb_visualisation)

use egui::{Painter, Pos2, Shape, Stroke};
use job_pool::{Job, JobContext, JobError, JobHandle, Priority, Shared, submit_with};
use serde::{Deserialize, Serialize};
use visualiser_ui::ui::{self, Tone, icons};

use super::{
    PageSubTab, PcbImportPage, count,
    draw::BoardColors,
    elements::Level,
    levels::{Wanted, facts_ui, layer_name, list_ui, place, short_name, view_around},
    overlay::BoardView,
    search::Bounds,
};
use pcb_features::{AreaKind, ElementId, Met, PortFit, PortPlaces, Route, Stop, StubFeature, StubKind, TraceConfig, TraceSetup};
use pcb_import::{PcbBoard, geometry::hypot2};
use pcb_stackup::PcbStackup;

/// How far the pointer may be from the mark of a stop (pixels).
const MARK_REACH_PX: f64 = 8.0;

/// The whole way of a trace, from pin to pin, with all places for its ports.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct FoundRoute {
    pub(super) route: Route,
    pub(super) places: PortPlaces,
}

/// Which trace a route is of. It doesn't depend on where the ports were moved to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct RouteOf {
    nets: Vec<String>,
    /// Only with the pins and the ground.
    config: TraceConfig,
    stackup: PcbStackup,
}

/// Follows a trace and looks for places for its ports, which takes too long for one frame.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct FindRoute {
    board: Shared<PcbBoard>,
    of: RouteOf,
}

impl Job for FindRoute {
    const NAME: &'static str = "find the route of a trace";
    type Output = FoundRoute;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<FoundRoute, JobError<String>> {
        let RouteOf { nets, config, .. } = &self.of;
        let find = || {
            let setup = match nets.as_slice() {
                [p, n] => TraceSetup::differential(&self.board, p, n, config)?,
                nets => TraceSetup::single_ended(&self.board, nets.first().map_or("", String::as_str), config)?,
            };
            Ok(FoundRoute { route: Route::find(&self.board, &setup)?, places: setup.port_places(&self.board)? })
        };
        find().map_err(|e: pcb_features::FeatureError| JobError::Failed(e.to_string()))
    }
}

/// What a click on the route picks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum OnRoute {
    /// One of [`Route::stops`].
    Stop(usize),
    /// A place on the trace, along the whole first one as for a port (metres).
    Place(f64),
}

/// The route of the trace that is chosen, and what was picked on it.
#[derive(Default)]
pub(super) struct RouteView {
    of: Option<RouteOf>,
    running: Option<JobHandle<FindRoute>>,
    found: Option<Result<Box<FoundRoute>, String>>,
    /// All that is under the pointer: the stops, the closest first, and then the place.
    hovered: Vec<OnRoute>,
    pub(super) selected: Option<OnRoute>,
}

impl RouteView {
    pub(super) fn clear_selection(&mut self) {
        self.selected = None;
    }

    pub(super) fn found(&self) -> Option<&FoundRoute> {
        self.found.as_ref()?.as_ref().ok().map(|found| &**found)
    }

    pub(super) fn error(&self) -> Option<&str> {
        self.found.as_ref()?.as_ref().err().map(String::as_str)
    }

    /// The one under the pointer. What is selected stays that while the pointer is on it.
    fn hovered(&self) -> Option<OnRoute> {
        // A place has no size, so the one under the pointer is always another one
        self.selected.filter(|one| self.hovered.contains(one)).or(self.hovered.first().copied())
    }

    /// Selects what is under the pointer. Another click there goes on to what else is in the same place.
    fn click(&mut self) {
        let behind = self.selected.and_then(|one| self.hovered.iter().position(|other| *other == one));
        self.selected = self.hovered.get(behind.map_or(0, |i| i + 1)).copied();
    }
}

pub(super) fn mm(value_m: f64) -> String {
    format!("{:.2} mm", value_m * 1e3)
}

pub(super) fn along_text([from, to]: [f64; 2]) -> String {
    if to - from < 5e-6 { mm(from) } else { format!("{:.2} to {}", from * 1e3, mm(to)) }
}

pub(super) fn stub_name(stub: &StubFeature) -> String {
    match &stub.kind {
        StubKind::Pad(_) => format!("Pad on {}", stub.net),
        StubKind::Branch(branch) if branch.length_m() > 0.0 => {
            format!("Branch of {}, {}", stub.net, mm(branch.length_m()))
        }
        StubKind::Branch(_) => format!("Branch of {}", stub.net),
    }
}

/// What it is, for a list or beside the pointer.
fn stop_name(board: &PcbBoard, stop: &Stop<'_>) -> String {
    let on = |row: usize| layer_name(board, row);
    match stop.met {
        Met::Via(jump) => format!("Via to {}", on(jump.exit_layer)),
        Met::Bend(bend) => {
            let side = if bend.angle_rad > 0.0 { "left" } else { "right" };
            format!("Bend, {:.0}° to the {side}", bend.angle_rad.abs().to_degrees())
        }
        Met::Width(change) => format!("Width {:.3} to {:.3} mm", change.before_m * 1e3, change.after_m * 1e3),
        Met::Stub(stub) => stub_name(stub),
        Met::Opening(crossing) if crossing.opening.is_some() => format!("Opening in {}", on(crossing.layer)),
        Met::Opening(crossing) => format!("Past the edge of {}", on(crossing.layer)),
    }
}

fn kind_name(stop: &Stop<'_>) -> &'static str {
    match stop.met {
        Met::Via(_) => "Change of Layer",
        Met::Bend(_) => "Bend",
        Met::Width(_) => "Change of Width",
        Met::Stub(stub) if matches!(stub.kind, StubKind::Pad(_)) => "Pad on the Way",
        Met::Stub(_) => "Branch",
        Met::Opening(_) => "Crossing",
    }
}

impl PcbImportPage {
    /// Whether the route is drawn over the board now.
    pub(super) fn shows_route(&self) -> bool {
        self.sub_tab == PageSubTab::Inspector && self.levels.level == Level::Route
    }

    fn route_wanted(&self) -> RouteOf {
        let inputs = self.profile_inputs();
        let trace = inputs.config.trace;
        let config = TraceConfig { ends: trace.ends, reference_nets: trace.reference_nets, ..Default::default() };
        RouteOf { nets: inputs.nets, config, stackup: self.board.stackup.clone() }
    }

    /// Follows the trace that is chosen, while its route is shown. Call it in each frame.
    pub(super) fn poll_route(&mut self, ctx: &egui::Context) {
        if !self.shows_route() {
            return;
        }
        let of = self.route_wanted();
        let view = &mut self.levels.route;
        if view.of.as_ref() != Some(&of) {
            let ctx = ctx.clone();
            let job = submit_with(Priority::First, FindRoute { board: self.board.clone().into(), of: of.clone() });
            let running = Some(job.on_done(move || ctx.request_repaint()));
            *view = RouteView { of: Some(of), running, ..Default::default() };
        }
        if let Some(result) = view.running.as_mut().and_then(JobHandle::try_take) {
            view.running = None;
            view.found = Some(result.map(Box::new).map_err(|e| e.to_string()));
        }
    }

    /// Where the ports are, along the whole first trace (metres).
    fn port_range(&self, found: &FoundRoute) -> [f64; 2] {
        self.ports.range_m().unwrap_or(found.route.ends.each_ref().map(|end| end.along_m))
    }

    /// Where the ports were moved to on the board, with the stackup row. `None` if they are at the ends of the trace, or if
    /// that isn't known.
    pub(super) fn moved_ports(&self) -> Option<[([f64; 2], usize); 2]> {
        let range_m = self.ports.range_m()?;
        if self.levels.route.of.as_ref() == Some(&self.route_wanted())
            && let Some(found) = self.levels.route.found()
        {
            let [a, b] = range_m.map(|along_m| found.route.place_at(along_m));
            return Some([a?, b?].map(|(at, row, _)| (at, row)));
        }
        let solved = self.solved().filter(|solved| solved.inputs.config.trace.range_m == Some(range_m))?;
        solved.features.as_ref()?.setup.paths.first()?.ends()
    }

    /// Finds what of the route is under the pointer.
    pub(super) fn hover_route(&mut self, places: &[(usize, [f64; 2])], reach_m: f64, pixel_m: f64) {
        let mut hovered = Vec::new();
        if let Some(found) = self.levels.route.found() {
            let route = &found.route;
            let stops = route.stops();
            for &(row, p) in places {
                let mut near: Vec<(f64, usize)> = stops
                    .iter()
                    .enumerate()
                    .filter(|(_, stop)| match stop.met {
                        Met::Via(jump) => [jump.entry_layer, jump.exit_layer].contains(&row),
                        _ => stop.layer() == row,
                    })
                    .map(|(i, stop)| (hypot2(stop.at()[0] - p[0], stop.at()[1] - p[1]), i))
                    .filter(|(away_m, _)| *away_m <= MARK_REACH_PX * pixel_m)
                    .collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                hovered.extend(near.into_iter().map(|(_, i)| OnRoute::Stop(i)));
                if let Some((along_m, away_m)) = route.along_at(row, p)
                    && route.place_at(along_m).is_some_and(|(.., width_m)| away_m <= 0.5 * width_m + reach_m)
                {
                    hovered.push(OnRoute::Place(along_m));
                }
                if !hovered.is_empty() {
                    break;
                }
            }
        }
        // A via has its mark on both layers
        let mut seen = Vec::new();
        hovered.retain(|one| {
            !seen.contains(one) && {
                seen.push(*one);
                true
            }
        });
        self.levels.route.hovered = hovered;
    }

    /// Selects what is under the pointer, or follows the trace that is there.
    pub(super) fn click_on_route(&mut self) {
        self.levels.route.click();
        if !self.levels.route.hovered.is_empty() {
            return;
        }
        self.clear_highlight();
        if let Some(net) = self.signal_under_pointer() {
            self.choose_nets(&self.nets_for(&net));
        }
    }

    fn on_route_text(&self, found: &FoundRoute, one: OnRoute) -> Option<String> {
        match one {
            OnRoute::Stop(i) => {
                let stops = found.route.stops();
                let stop = stops.get(i)?;
                Some(format!("{} · {}", along_text(stop.range_m), stop_name(&self.board, stop)))
            }
            OnRoute::Place(along_m) => {
                let fit = found.places.at(along_m)?.fit;
                let port = if fit.fits() { "a port fits".to_owned() } else { format!("no port: {fit}") };
                Some(format!("{} · {port}", mm(found.route.from_port_m(along_m)?)))
            }
        }
    }

    /// For the bar over the board and the label beside the pointer.
    pub(super) fn hovered_route_text(&self) -> Option<String> {
        if let Some(one) = self.levels.route.hovered() {
            return self.on_route_text(self.levels.route.found()?, one);
        }
        let net = self.signal_under_pointer()?;
        let is_chosen = self.profile_inputs().nets.contains(&net);
        Some(if is_chosen {
            format!("{net} · not on the route")
        } else {
            format!("Click to follow {}", self.nets_for(&net).join(" / "))
        })
    }

    /// What the signal meets, for a screen reader.
    pub(super) fn route_description(&self) -> String {
        let nets = self.profile_inputs().nets.join(" / ");
        let Some(found) = self.levels.route.found() else {
            return format!(
                "The route of {nets} isn't found{}",
                if self.levels.route.error().is_some() { "" } else { " yet" }
            );
        };
        let route = &found.route;
        let mut text =
            format!("The route of {nets}, {} long, meets {}", mm(route.length_m), count(route.stops().len(), "thing"));
        let [a, b] = self.port_range(found).map(|along_m| route.from_port_m(along_m).map_or("?".to_owned(), mm));
        text += &format!(". Port 1 is at {a}, and port 2 at {b}");
        if let Some(one) = self.levels.route.selected.and_then(|one| self.on_route_text(found, one)) {
            text += &format!(". Selected: {one}");
        }
        text
    }

    pub(super) fn draw_route(&self, painter: &Painter, colors: &BoardColors, view: &BoardView<'_>) {
        let Some(found) = self.levels.route.found() else { return };
        let route = &found.route;
        let spans = self.board.stackup.z_spans_from_bottom();
        let height = |row: usize| spans.get(row).map_or(0.0, |(low, high)| 0.5 * (low + high));
        let is_on = |row: usize| self.places_2d([0.0; 2]).iter().any(|(on, _)| *on == row);
        let line = |points: &[[f64; 2]], row: usize, stroke: Stroke| {
            if let Some(points) = view.project_all(points, height(row)).filter(|_| is_on(row)) {
                painter.add(Shape::line(points, stroke));
            }
        };
        let ports = self.port_range(found);
        for stretch in &found.places.stretches {
            let color = if stretch.fit.fits() { colors.on_target } else { colors.text_muted };
            for (row, points) in route.lines_between(stretch.range_m) {
                line(&points, row, Stroke::new(2.0, color.gamma_multiply(0.5)));
            }
            // What is between the ports stands out
            let between = [stretch.range_m[0].max(ports[0]), stretch.range_m[1].min(ports[1])];
            for (row, points) in route.lines_between(between) {
                line(&points, row, Stroke::new(4.0, color));
            }
        }
        for crossing in &route.crossings {
            line(&crossing.over, crossing.trace_layer, Stroke::new(1.5, colors.plane_gap));
        }
        let picked = &self.levels.route;
        let is_marked = |one: OnRoute| {
            let color = (picked.selected == Some(one)).then_some(colors.text);
            color.or((picked.hovered() == Some(one)).then_some(colors.hover))
        };
        for (i, stop) in route.stops().iter().enumerate() {
            let rows = match stop.met {
                Met::Via(jump) => vec![jump.entry_layer, jump.exit_layer],
                _ => vec![stop.layer()],
            };
            let at = stop.at();
            let points: Vec<Pos2> = rows
                .iter()
                .filter(|&&row| is_on(row))
                .filter_map(|&row| (view.project)([at[0], at[1], height(row)]))
                .collect();
            let color = match stop.met {
                Met::Via(_) => colors.via_jump,
                Met::Bend(_) => colors.pair,
                Met::Width(_) => colors.measure,
                Met::Stub(_) => colors.stub,
                Met::Opening(_) => colors.plane_gap,
            };
            if let [a, b] = points[..] {
                painter.line_segment([a, b], Stroke::new(2.0, color));
            }
            for point in points {
                painter.circle(point, 3.5, color, Stroke::new(1.0, colors.plate));
                if let Some(color) = is_marked(OnRoute::Stop(i)) {
                    painter.circle_stroke(point, 7.0, Stroke::new(2.0, color));
                }
            }
        }
        for one in [picked.hovered(), picked.selected].into_iter().flatten() {
            let OnRoute::Place(along_m) = one else { continue };
            if let Some((at, row, _)) = route.place_at(along_m)
                && let Some(point) = (view.project)([at[0], at[1], height(row)])
            {
                painter.circle_stroke(point, 6.0, Stroke::new(2.0, is_marked(one).unwrap_or(colors.hover)));
            }
        }
        for (i, along_m) in ports.into_iter().enumerate() {
            let Some((at, row, _)) = route.place_at(along_m) else { continue };
            let Some(point) = (view.project)([at[0], at[1], height(row)]) else { continue };
            super::draw::Pill::new(painter, point - egui::vec2(0.0, 18.0), &format!("Port {}", i + 1), colors.label)
                .draw(painter, colors.hover);
        }
    }

    /// Which trace is followed, where its ports are, and all that it meets.
    pub(super) fn route_list_ui(&mut self, ui: &mut egui::Ui) {
        ui.weak("Click the trace to see what is there, or to move a port to where it is green. Click another trace to follow that one.");
        ui.add_space(12.0);
        ui.strong("Trace").on_hover_text("The one that is chosen on the Impedance tab");
        ui.add(egui::Label::new(self.profile_inputs().nets.join(" / ")).wrap());
        if let Some(error) = self.levels.route.error() {
            ui::tone_label(ui, Tone::Fail, error);
            return;
        }
        let Some(found) = self.levels.route.found() else {
            ui.weak("Following it…");
            return;
        };
        let route = &found.route;
        let mut facts = vec![("Length", mm(route.length_m))];
        if let Some(longer_m) = route.partner_longer_m() {
            let nets = route.setup.nets();
            let longer = &nets[usize::from(longer_m > 0.0)];
            let skew = if longer_m.abs() < 5e-7 {
                "none".to_owned()
            } else {
                format!("{longer} is {:.3} mm longer", longer_m.abs() * 1e3)
            };
            facts.push(("Skew", skew));
            let beside: f64 = route.beside_m(&self.patterns).iter().map(|[from, to]| to - from).sum();
            facts.push(("Side by side", mm(beside)));
        }
        facts_ui(ui, facts);

        ui.add_space(12.0);
        ui.strong("Ports").on_hover_text(
            "Where the profile starts and ends. The 3D simulation needs bare trace there, with ground right above or below: that is \
             where the trace is drawn in green",
        );
        let ports = self.port_range(found);
        let mut picked = None;
        for (i, along_m) in ports.into_iter().enumerate() {
            let end = &route.ends[i];
            let is_at_end = (along_m - end.along_m).abs() < 1e-6;
            let at = route.from_port_m(along_m).map_or("?".to_owned(), mm);
            let pin = end.pin.as_ref().filter(|_| is_at_end).map(|pin| format!(" · {pin}")).unwrap_or_default();
            let fit = if is_at_end { Some(end.fit) } else { found.places.at(along_m).map(|stretch| stretch.fit) };
            let help = match fit {
                Some(fit) if fit.fits() => format!("It is on {fit}.\nClick to show it"),
                Some(fit) => format!("The 3D simulation can't have a port here: {fit}.\nClick to show it"),
                None => "Click to show it".to_owned(),
            };
            let row = egui::Button::selectable(false, format!("Port {} · {at}{pin}", i + 1)).truncate();
            if ui.add(row).on_hover_text(help).clicked() {
                picked = Some(OnRoute::Place(along_m));
            }
        }
        let is_moved = self.ports.range_m().is_some();
        let back = ui.add_enabled(is_moved, egui::Button::new("Back to the Ends"));
        let is_reset = back.on_hover_text("Put both ports at the ends of the trace").clicked();

        ui.add_space(12.0);
        let stops = route.stops();
        ui.strong(format!("On the Way ({})", stops.len()))
            .on_hover_text("What the signal meets, in its order, from the start of the trace");
        for (i, stop) in stops.iter().enumerate() {
            let is_selected = self.levels.route.selected == Some(OnRoute::Stop(i));
            let text = format!("{} · {}", along_text(stop.range_m), stop_name(&self.board, stop));
            if ui
                .add(egui::Button::selectable(is_selected, text.as_str()).truncate())
                .on_hover_text(format!("{text}\nClick to show it"))
                .clicked()
            {
                picked = Some(OnRoute::Stop(i));
            }
        }
        if is_reset {
            self.ports.set_range(None);
        }
        if let Some(one) = picked {
            self.focus = self.route_bounds(one);
            self.levels.route.selected = Some(one);
        }
    }

    /// The part of the board to show for something on the route.
    fn route_bounds(&self, one: OnRoute) -> Option<Bounds> {
        let route = &self.levels.route.found()?.route;
        match one {
            OnRoute::Stop(i) => route.stops().get(i).map(|stop| view_around(stop.at())),
            OnRoute::Place(along_m) => route.place_at(along_m).map(|(at, ..)| view_around(at)),
        }
    }

    /// The elements that something on the route was found from.
    fn elements_on_route(&self, one: OnRoute) -> Vec<ElementId> {
        let (Some(elements), Some(found)) =
            (self.levels.found().map(|found| &found.elements), self.levels.route.found())
        else {
            return Vec::new();
        };
        let route = &found.route;
        let nets = route.setup.nets();
        let is_its = |net: Option<&str>| net.is_some_and(|net| nets.iter().any(|own| own == net));
        let here = |row: usize, at: [f64; 2], wants: &dyn Fn(ElementId) -> bool| -> Vec<ElementId> {
            elements.at(&[(row, at)], 1e-6).into_iter().filter(|id| wants(*id)).collect()
        };
        let is_trace = |id: ElementId| matches!(id, ElementId::Trace(i) if is_its(elements.traces[i].net.as_deref()));
        let is_pad = |id: ElementId| matches!(id, ElementId::Area(i) if is_its(elements.areas[i].net.as_deref()) && elements.areas[i].kind != AreaKind::Pour);
        match one {
            OnRoute::Place(along_m) => route
                .place_at(along_m)
                .map_or_else(Vec::new, |(at, row, _)| here(row, at, &|id| is_trace(id) || is_pad(id))),
            OnRoute::Stop(i) => {
                let stops = route.stops();
                let Some(stop) = stops.get(i) else { return Vec::new() };
                match stop.met {
                    Met::Via(jump) => {
                        here(jump.entry_layer, jump.center, &|id| matches!(id, ElementId::Via(_)) || is_pad(id))
                    }
                    Met::Opening(crossing) => {
                        let name = crossing.opening.as_ref();
                        let openings =
                            elements.openings.iter().position(|one| name.is_some_and(|name| one.name().is_same(name)));
                        openings
                            .map(ElementId::Opening)
                            .into_iter()
                            .chain(here(stop.layer(), stop.at(), &is_trace))
                            .collect()
                    }
                    _ => here(stop.layer(), stop.at(), &|id| is_trace(id) || is_pad(id)),
                }
            }
        }
    }

    fn route_facts(&self, found: &FoundRoute, one: OnRoute) -> Option<Vec<(&'static str, String)>> {
        let route = &found.route;
        let on = |row: usize| layer_name(&self.board, row).to_owned();
        let nets = route.setup.nets();
        let of = |trace: Option<usize>| trace.map(|i| ("Only", nets[i].clone()));
        Some(match one {
            OnRoute::Place(along_m) => {
                let (at, row, width_m) = route.place_at(along_m)?;
                let fit = found.places.at(along_m)?.fit;
                let mut facts = vec![
                    ("From the start", mm(route.from_port_m(along_m)?)),
                    ("Layer", on(row)),
                    ("Width", format!("{:.3} mm", width_m * 1e3)),
                    ("Place", place(at)),
                    ("3D port", if fit.fits() { "Fits".to_owned() } else { format!("Doesn't fit: {fit}") }),
                ];
                if let PortFit::Fits { reference_layer } = fit {
                    facts.push(("Its ground", on(reference_layer)));
                }
                facts
            }
            OnRoute::Stop(i) => {
                let stops = route.stops();
                let stop = stops.get(i)?;
                let mut facts = vec![("From the start", along_text(stop.range_m))];
                match stop.met {
                    Met::Via(jump) => {
                        facts.extend([
                            ("From", on(jump.entry_layer)),
                            ("To", on(jump.exit_layer)),
                            ("Hole", jump.drill.size_label()),
                        ]);
                    }
                    Met::Bend(bend) => {
                        let side = if bend.angle_rad > 0.0 { "left" } else { "right" };
                        facts.extend([
                            ("Layer", on(bend.layer)),
                            ("Angle", format!("{:.1}° to the {side}", bend.angle_rad.abs().to_degrees())),
                        ]);
                        facts.extend(of(bend.trace));
                        if let Some(longer_m) = bend.partner_longer_m {
                            let outer = &nets[usize::from(longer_m > 0.0)];
                            facts.push(("Outer trace", format!("{outer}, {:.3} mm longer", longer_m.abs() * 1e3)));
                        }
                        if bend.is_on_pad {
                            facts.push(("On a pad", "Yes".to_owned()));
                        }
                    }
                    Met::Width(change) => {
                        let width = |width_m: f64| format!("{:.3} mm", width_m * 1e3);
                        facts.extend([
                            ("Layer", on(change.layer)),
                            ("Before", width(change.before_m)),
                            ("After", width(change.after_m)),
                        ]);
                        facts.extend(of(change.trace));
                    }
                    Met::Stub(stub) => {
                        facts.extend([("Layer", on(stub.layer)), ("Net", stub.net.clone())]);
                        if let StubKind::Branch(branch) = &stub.kind {
                            facts.push(("Traces on it", mm(branch.length_m())));
                        }
                    }
                    Met::Opening(crossing) => {
                        facts.extend([("Trace on", on(crossing.trace_layer)), ("Plane on", on(crossing.layer))]);
                        let goes_on = match crossing.has_plane {
                            [true, true] => "Before and after it",
                            [true, false] => "Before it only",
                            [false, _] => "After it only",
                        };
                        facts.push(("Plane is there", goes_on.to_owned()));
                    }
                }
                facts.push(("Place", place(stop.at())));
                facts
            }
        })
    }

    /// Why port `index` can't go to `along_m`.
    fn port_problem(&self, found: &FoundRoute, index: usize, along_m: f64) -> Option<String> {
        let fit = found.places.at(along_m)?.fit;
        if !fit.fits() {
            return Some(format!("No port fits here: {fit}"));
        }
        let other_m = self.port_range(found)[1 - index];
        let is_in_order = if index == 0 { along_m < other_m } else { along_m > other_m };
        (!is_in_order).then(|| format!("Port {} comes {} it", 2 - index, if index == 0 { "before" } else { "after" }))
    }

    /// What is under the pointer on the route, or else what is selected.
    pub(super) fn route_ui(&mut self, ui: &mut egui::Ui) {
        let mut wanted = None;
        let mut moved = None;
        let view = &self.levels.route;
        let one = view.hovered().or(view.selected);
        let shown = one.zip(view.found()).and_then(|(one, found)| Some((one, found, self.route_facts(found, one)?)));
        let Some((one, found, facts)) = shown else {
            ui::panel(ui, "Route", |ui| {
                ui.weak("Point at the trace on the board to see what is there. Click to keep it here, or to move a port to it.");
            });
            return;
        };
        let title = match one {
            OnRoute::Place(_) => "Place on the Trace",
            OnRoute::Stop(i) => found.route.stops().get(i).map_or("Route", kind_name),
        };
        ui::title_bar(ui, title, |ui| {
            if self.levels.route.selected != Some(one) {
                return;
            }
            if ui
                .add(ui::icon_button(icons::ICON_CLOSE))
                .accessible_name("Clear the selection")
                .on_hover_text("Clear (Esc)")
                .clicked()
            {
                wanted = Some(Wanted::Clear);
            }
            let view = ui.add(ui::icon_button(icons::ICON_VISIBILITY)).accessible_name("Move the view to it");
            if view.on_hover_text("Move the view to it").clicked() {
                wanted = self.route_bounds(one).map(Wanted::View);
            }
        });
        ui::panel_body(ui, |ui| {
            facts_ui(ui, facts);
            if let OnRoute::Place(along_m) = one {
                ui.add_space(12.0);
                ui.strong("Move a Port").on_hover_text("The profile and the 3D simulation then start or end here");
                ui.horizontal(|ui| {
                    for index in [0, 1] {
                        let problem = self.port_problem(found, index, along_m);
                        let button =
                            ui.add_enabled(problem.is_none(), egui::Button::new(format!("Port {} Here", index + 1)));
                        let button = match problem {
                            Some(problem) => button.on_disabled_hover_text(problem),
                            None => button.on_hover_text("The other port stays where it is"),
                        };
                        if button.clicked() {
                            let mut range_m = self.port_range(found);
                            range_m[index] = along_m;
                            moved = Some(range_m);
                        }
                    }
                });
            }
            if let Some(elements) = self.levels.found() {
                let ids = self.elements_on_route(one);
                let rows =
                    ids.into_iter().map(|id| (short_name(&self.board, elements, id), Wanted::Element(id))).collect();
                list_ui(ui, "Made From", "The elements that are there", rows, &mut wanted);
            }
        });
        if moved.is_some() {
            self.ports.set_range(moved);
        }
        match wanted {
            Some(Wanted::Clear) => self.levels.route.clear_selection(),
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
