//! The 2D Workbench of a line with hatched planes. A cut across the line can't show their openings, so this has the
//! steps from the impedance over solid planes to that over hatched ones, and the charge and the current behind them from
//! above.
//!
//! @design(line_page)

use design_runs::Following;
use egui::{Align2, Key, Rect, Sense, Stroke, StrokeKind, WidgetInfo, vec2};
use electrostatic_2d_ui::{Viewport2d, Workbench2dData};
use line_design::LineConfig;
use pcb_stackup::LengthUnit;
use rf_math::LineModes;
use transmission_line_2d::{PlanarMode, SheetPlace};
use visualiser_ui::ui::{self, Tone, icons};

use crate::{
    hatch_canvas::{HatchCanvas, Quantity, Shown, short_number},
    hatch_steps::{HatchSteps, Seen, SolvedPictures, SolverPictures},
};

const DOCK_MIN_WIDTH: f32 = 220.0;
const CANVAS_MIN_WIDTH: f32 = 300.0;
/// So that the panel below doesn't move with every step.
const DETAILS_MIN_HEIGHT: f32 = 300.0;
const STEPS_HEIGHT: f32 = 58.0;
const GROUP_GAP: f32 = 16.0;

/// A step on the way to the impedance of a hatched line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Solid,
    Capacitance,
    Inductance,
    Hatched,
}

impl Step {
    const ALL: [Self; 4] = [Self::Solid, Self::Capacitance, Self::Inductance, Self::Hatched];

    fn name(self) -> &'static str {
        match self {
            Self::Solid => "Solid planes",
            Self::Capacitance => "Capacitance",
            Self::Inductance => "Inductance",
            Self::Hatched => "Hatched planes",
        }
    }

    /// The title of its panel.
    fn title(self) -> &'static str {
        match self {
            Self::Solid => "Solid Planes",
            Self::Hatched => "Hatched Planes",
            Self::Capacitance | Self::Inductance => self.name(),
        }
    }

    fn value(self, steps: &HatchSteps) -> String {
        match self {
            Self::Solid => format!("{:.1} Ω", steps.solid.z0_ohms),
            Self::Capacitance => format!("× {:.3}", steps.factors.capacitance),
            Self::Inductance => format!("× {:.3}", steps.factors.inductance),
            Self::Hatched => format!("{:.1} Ω", steps.hatched.z0_ohms),
        }
    }

    fn help(self) -> &'static str {
        match self {
            Self::Solid => "The impedance as if the planes had no openings, from a cut across the line",
            Self::Capacitance => "How much of the capacitance is left with the openings",
            Self::Inductance => "How much the inductance grows, as the current has to go around the openings",
            Self::Hatched => "The impedance with the openings, which the Calculator shows",
        }
    }

    /// The view that shows it first.
    fn view(self) -> HatchedView {
        match self {
            Self::Solid => HatchedView::Across,
            Self::Capacitance => HatchedView::Above(Quantity::Charge),
            Self::Inductance => HatchedView::Above(Quantity::Current),
            Self::Hatched => HatchedView::Above(Quantity::Copper),
        }
    }
}

/// What the 2D Workbench shows of a hatched line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HatchedView {
    /// A cut across the line, with solid planes.
    #[default]
    Across,
    /// From above, with the openings.
    Above(Quantity),
}

impl HatchedView {
    const ALL: [Self; 7] = [
        Self::Across,
        Self::Above(Quantity::Charge),
        Self::Above(Quantity::Voltage),
        Self::Above(Quantity::VoltageError),
        Self::Above(Quantity::Current),
        Self::Above(Quantity::Flux),
        Self::Above(Quantity::Copper),
    ];

    fn step(self) -> Step {
        match self {
            Self::Across => Step::Solid,
            Self::Above(Quantity::Charge | Quantity::Voltage | Quantity::VoltageError) => Step::Capacitance,
            Self::Above(Quantity::Current | Quantity::Flux) => Step::Inductance,
            Self::Above(Quantity::Copper) => Step::Hatched,
        }
    }

    fn name_and_help(self) -> (&'static str, &'static str) {
        match self {
            Self::Across => ("Across", "A cut across the line, with solid planes"),
            Self::Above(quantity) => {
                let help = match quantity {
                    Quantity::Copper => "The copper, in the cells that the solver uses",
                    Quantity::Charge => "Where the charge sits with 1 V on the trace",
                    Quantity::Voltage => "The voltage that the charge makes, on the copper and in the openings",
                    Quantity::VoltageError => {
                        "How far the voltage on the copper is from what it should be. The solver moves charge until \
                         this is gone"
                    }
                    Quantity::Current => "Where 1 A along the trace flows, and how it comes back in the planes",
                    Quantity::Flux => {
                        "The magnetic field that goes through the openings. The solver moves current until none goes \
                         through the copper"
                    }
                };
                (quantity.unit().0, help)
            }
        }
    }
}

/// How the traces are driven, in words.
struct Driven {
    name: &'static str,
    volts: &'static str,
    amps: &'static str,
}

impl Driven {
    fn new(mode: PlanarMode, is_pair: bool) -> Self {
        let [name, volts, amps] = match (mode, is_pair) {
            (PlanarMode::Even, _) => ["Even mode", "Both traces have 1 V", "Both traces carry 1 A"],
            (PlanarMode::Signal, true) => ["Odd mode", "The traces have 1 V and −1 V", "The traces carry 1 A and −1 A"],
            (PlanarMode::Signal, false) => ["Single trace", "The trace has 1 V", "The trace carries 1 A"],
        };
        Self { name, volts, amps }
    }
}

fn place_name(place: SheetPlace, is_pair: bool) -> &'static str {
    match place {
        SheetPlace::PlaneBelow => "Plane below",
        SheetPlace::Traces if is_pair => "Traces",
        SheetPlace::Traces => "Trace",
        SheetPlace::PlaneAbove => "Plane above",
    }
}

pub(crate) struct HatchView {
    pictures: Following<SolverPictures>,
    /// Those of the last design for which both solvers were done.
    steps: Option<HatchSteps>,
    pub view: HatchedView,
    place: SheetPlace,
    mode: PlanarMode,
    is_solid: bool,
    /// The round of the solver that shows, or the last one.
    round: Option<usize>,
    canvas: HatchCanvas,
}

impl Default for HatchView {
    fn default() -> Self {
        Self {
            pictures: Following::default(),
            steps: None,
            view: HatchedView::default(),
            place: SheetPlace::PlaneBelow,
            mode: PlanarMode::Signal,
            is_solid: false,
            round: None,
            canvas: HatchCanvas::default(),
        }
    }
}

/// The 2D solve of the line, to go with the pictures.
pub(crate) struct Cut<'a> {
    pub data: Option<Workbench2dData<'a>>,
    /// The line that it is of, and its modes.
    pub solved: Option<(&'a LineConfig, LineModes)>,
    pub is_solving: bool,
}

impl HatchView {
    /// Whether the pictures of `line` are there.
    pub fn is_solved(&self, line: &LineConfig) -> bool {
        self.pictures.has_results_of(&Seen { line: line.clone(), mode: self.mode })
    }

    /// The workbench of `line`, which has a hatched plane.
    pub fn ui(&mut self, ui: &mut egui::Ui, line: &LineConfig, cut: Cut<'_>, viewport: &mut Viewport2d, unit: LengthUnit) {
        let is_pair = line.is_coupled();
        if !is_pair {
            self.mode = PlanarMode::Signal;
        }
        let ctx = ui.ctx().clone();
        let now_s = ctx.input(|i| i.time);
        let seen = Seen { line: line.clone(), mode: self.mode };
        self.pictures.follow(&seen, now_s, move || ctx.request_repaint());
        if let (Some(of), Some(solved), Some((line, modes))) =
            (self.pictures.solved(), self.pictures.results(), &cut.solved)
            && of.line.is_same_in_2d(line)
        {
            self.steps = HatchSteps::new(modes, of.mode, &solved.pictures);
        }

        // Of what the numbers are, which can be of the mode before for a moment
        let mode = self.pictures.solved().map_or(self.mode, |seen| seen.mode);
        let driven = Driven::new(mode, is_pair);
        let HatchedView::Above(quantity) = self.view else {
            let steps = self.steps;
            let mut view = self.view;
            let add_header = |ui: &mut egui::Ui| header_ui(ui, steps.as_ref(), &mut view, self.pictures.error());
            let add_details = |ui: &mut egui::Ui| details_ui(ui, Step::Solid, steps.as_ref(), None, &driven);
            viewport.ui_with_panels(ui, cut.data, cut.is_solving, add_header, add_details);
            self.view = view;
            return;
        };

        ui::Split::left("line:hatch_drawn")
            .default_size(280.0)
            .min_size(DOCK_MIN_WIDTH)
            .leave(CANVAS_MIN_WIDTH + DOCK_MIN_WIDTH)
            .show(ui, |ui| ui::panel_stack(ui, "line:hatch_drawn", |ui| self.drawing_dock_ui(ui)));
        ui::Split::right("line:hatch_details")
            .default_size(280.0)
            .min_size(DOCK_MIN_WIDTH)
            .leave(CANVAS_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "line:hatch_details", |ui| {
                    details_ui(ui, self.view.step(), self.steps.as_ref(), self.pictures.results(), &driven);
                    self.probe_ui(ui, quantity, unit);
                });
            });
        ui::main_area(ui, |ui| {
            let mut view = self.view;
            header_ui(ui, self.steps.as_ref(), &mut view, self.pictures.error());
            self.scene_ui(ui, is_pair, quantity);
            self.view = view;
            let Some(solved) = self.pictures.results() else {
                ui.centered_and_justified(|ui| match self.pictures.error() {
                    Some(why) => ui.label(format!("There are no pictures of this line: {why}.")),
                    None => ui.label("Solving the line from above..."),
                });
                return;
            };
            let solve = if self.is_solid { &solved.pictures.solid } else { &solved.pictures.hatched };
            let last = quantity.last_round(solve);
            let shown = Shown {
                quantity,
                place: self.place,
                is_solid: self.is_solid,
                round: self.round.unwrap_or(last).min(last),
            };
            self.canvas.ui(ui, solved, shown);
        });
    }

    /// What is on the canvas: which copper, of which line, and after how many rounds.
    fn scene_ui(&mut self, ui: &mut egui::Ui, is_pair: bool, quantity: Quantity) {
        let solved = self.pictures.results();
        let places: Vec<SheetPlace> =
            solved.map_or_else(Vec::new, |solved| solved.pictures.hatched.sheets.iter().map(|sheet| sheet.place).collect());
        if let Some(&first) = places.first()
            && !places.contains(&self.place)
        {
            // The plane on the other side of the trace, if this one has gone
            self.place = places.iter().copied().find(|&place| place != SheetPlace::Traces).unwrap_or(first);
        }
        ui::title_bar(ui, "From Above", |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            // From the right, with a gap between what belongs together. A framed group is higher than the bar
            for (is_solid, name, help) in [
                (true, "Solid", "The same line with solid planes, which the hatched one is compared with"),
                (false, "Hatched", "The line with the openings in its planes"),
            ] {
                if ui.selectable_label(self.is_solid == is_solid, name).on_hover_text(help).clicked() {
                    self.is_solid = is_solid;
                }
            }
            ui.add_space(GROUP_GAP);
            for &place in &places {
                let is_shown = self.place == place;
                let label = ui.selectable_label(is_shown, place_name(place, is_pair));
                if label.on_hover_text("The copper that is shown").clicked() {
                    self.place = place;
                }
            }
            if is_pair {
                ui.add_space(GROUP_GAP);
                for (mode, name, help) in [
                    (PlanarMode::Even, "Even", "Both traces have the same voltage and current"),
                    (PlanarMode::Signal, "Odd", "The second trace has the opposite voltage and current"),
                ] {
                    if ui.selectable_label(self.mode == mode, name).on_hover_text(help).clicked() {
                        self.mode = mode;
                    }
                }
            }
        });

        let Some(solved) = self.pictures.results() else { return };
        let solve = if self.is_solid { &solved.pictures.solid } else { &solved.pictures.hatched };
        let Some(rounds) = quantity.rounds(solve) else { return };
        let is_current = matches!(quantity, Quantity::Current | Quantity::Flux);
        let mut round = self.round.map_or(rounds, |round| round + 1).min(rounds);
        let before = round;
        ui::title_bar(ui, "Rounds of the Solver", |ui| {
            let (result, help) = if is_current {
                let inductance = short_number(1e9 * solve.inductance[round - 1]);
                (format!("L {inductance} nH/m"), "The inductance from the current after this round")
            } else {
                let capacitance = short_number(1e12 * solve.capacitance[round - 1]);
                (format!("C {capacitance} pF/m"), "The capacitance from the charge after this round")
            };
            ui.label(result).on_hover_text(help);
            ui.weak(format!("{round} of {rounds}"));
            for (icon, by, help) in
                [(icons::ICON_CHEVRON_RIGHT, 1, "Next round"), (icons::ICON_CHEVRON_LEFT, -1, "Previous round")]
            {
                let to = round.checked_add_signed(by).filter(|to| (1..=rounds).contains(to));
                if ui.add_enabled(to.is_some(), ui::icon_button(icon)).on_hover_text(help).clicked() {
                    round = to.unwrap_or(round);
                }
            }
            ui.spacing_mut().slider_width = (ui.available_width() - 16.0).clamp(60.0, 220.0);
            let help = if is_current {
                "The solver starts with current all over the planes. In each round, it moves current to where field still \
                 goes through the copper"
            } else {
                "The solver starts without charge. In each round, it moves charge to where the voltage on the copper is \
                 still wrong"
            };
            ui.add(ui::slider(&mut round, 1..=rounds).show_value(false)).on_hover_text(help);
        });
        if round != before {
            // The last one stays the last one when the line changes
            self.round = (round < rounds).then(|| round - 1);
        }
    }

    fn drawing_dock_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel(ui, "Lines", |ui| {
            ui::checkbox(ui, &mut self.canvas.show_edges, "Edges of the copper")
                .on_hover_text("The openings, and the traces above or below them (dashed)");
            ui::checkbox(ui, &mut self.canvas.show_period, "One period")
                .on_hover_text("The part that is solved. The rest of the line repeats it");
        });
        ui::panel(ui, "Camera", |ui| {
            let fit = ui.small_button(ui::icon_text(icons::ICON_FIT_SCREEN, "Fit"));
            if fit.on_hover_text("Shows the traces and the openings around them").clicked() {
                self.canvas.fit();
            }
            ui.weak("Drag: pan  ·  Scroll: zoom  ·  Double-click: fit");
        });
    }

    fn probe_ui(&self, ui: &mut egui::Ui, quantity: Quantity, unit: LengthUnit) {
        ui::panel(ui, "Cursor Probe", |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let Some(probe) = self.canvas.probe else {
                ui.weak("Move the pointer over the copper to read its values.");
                return;
            };
            let length = |m: f64| unit.format(m).replace('-', "−");
            detail_row(ui, "Along the line", &length(probe.at_m[0]));
            detail_row(ui, "From the middle", &length(probe.at_m[1]));
            let here = match probe.copper {
                copper if copper >= 1.0 => "Copper",
                copper if copper > 0.0 => "Edge of the copper",
                _ => "No copper",
            };
            detail_row(ui, "Here", here);
            let (name, unit, _) = quantity.unit();
            if let Some(value) = probe.value.filter(|_| quantity != Quantity::Copper) {
                detail_row(ui, name, &format!("{} {unit}", short_number(value)));
            }
        });
    }
}

fn detail_row(ui: &mut egui::Ui, label: &str, value: &str) {
    egui::Sides::new().height(18.0).shrink_left().truncate().show(ui, |ui| ui.label(label), |ui| ui.label(value));
}

/// The steps, and the tabs with what can be seen of them.
fn header_ui(ui: &mut egui::Ui, steps: Option<&HatchSteps>, view: &mut HatchedView, error: Option<&str>) {
    steps_ui(ui, steps, view);
    let mut picked = None;
    ui::page_tabs_sides(
        ui,
        |ui| {
            for this in HatchedView::ALL {
                let (name, help) = this.name_and_help();
                if ui::tab(ui, this == *view, name).on_hover_text(help).clicked() {
                    picked = Some(this);
                }
            }
        },
        |ui| {
            if let Some(why) = error {
                ui::tone_chip(ui, Tone::Fail, "Not solved").on_hover_text(why);
            }
            if *view == HatchedView::Across {
                ui::tone_chip(ui, Tone::Warn, "Solid planes").on_hover_text(
                    "A cut can't show a hatch, as it is another one at every place along the line. So this cut has solid \
                     planes. The other tabs show the openings.",
                );
            }
        },
    );
    *view = picked.unwrap_or(*view);
}

/// The way from the impedance over solid planes to that over hatched ones. A click, or a key, goes to a step.
fn steps_ui(ui: &mut egui::Ui, steps: Option<&HatchSteps>, view: &mut HatchedView) {
    let at = view.step() as usize;
    let mut to = None;
    let neighbour = |by: isize| at.checked_add_signed(by).filter(|&to| to < Step::ALL.len());
    if ui.memory(|m| m.focused().is_none()) {
        for (key, by) in [(Key::ArrowRight, 1), (Key::ArrowLeft, -1)] {
            if ui.input(|i| i.modifiers.is_none() && i.key_pressed(key)) {
                to = neighbour(by);
            }
        }
    }
    ui::title_bar(ui, "Hatched Planes", |ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (icon, by, help) in
            [(icons::ICON_CHEVRON_RIGHT, 1, "Next step (→)"), (icons::ICON_CHEVRON_LEFT, -1, "Previous step (←)")]
        {
            let next = neighbour(by);
            if ui.add_enabled(next.is_some(), ui::icon_button(icon)).on_hover_text(help).clicked() {
                to = next;
            }
        }
        ui.add_space(8.0);
        ui.weak("Only lines with a hatched plane have these steps and views from above");
    });

    let pal = ui::Palette::of_ui(ui);
    let (area, _) = ui.allocate_exact_size(vec2(ui.available_width(), STEPS_HEIGHT), Sense::hover());
    let painter = ui.painter_at(area);
    let width = area.width() / Step::ALL.len() as f32;
    for (i, step) in Step::ALL.into_iter().enumerate() {
        let min = area.min + vec2(i as f32 * width, 0.0);
        let cell = Rect::from_min_size(min, vec2(width, area.height())).shrink2(vec2(12.0, 5.0));
        let response = ui.interact(cell, ui.scope_id().with(("hatch_step", i)), Sense::click());
        let is_selected = i == at;
        if is_selected {
            painter.rect(cell, 4, pal.selection, Stroke::new(1.5, pal.accent), StrokeKind::Inside);
        } else if response.hovered() {
            painter.rect_filled(cell, 4, pal.surface_hover);
        }
        if i > 0 {
            painter.arrow(cell.left_center() - vec2(20.0, 0.0), vec2(16.0, 0.0), Stroke::new(1.0, pal.text_muted));
        }
        let value = steps.map_or_else(|| "…".to_owned(), |steps| step.value(steps));
        let ink = if is_selected { pal.text_strong } else { pal.text };
        let font = |style: egui::TextStyle| style.resolve(ui.style());
        let clipped = painter.with_clip_rect(cell);
        clipped.text(cell.center_top() + vec2(0.0, 5.0), Align2::CENTER_TOP, &value, font(egui::TextStyle::Heading), ink);
        let below = cell.center_bottom() - vec2(0.0, 5.0);
        clipped.text(below, Align2::CENTER_BOTTOM, step.name(), font(egui::TextStyle::Body), pal.text_muted);
        let label = format!("{} {value}", step.name());
        response.widget_info(|| WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), is_selected, &label));
        if response.on_hover_text(step.help()).clicked() {
            to = Some(i);
        }
    }
    if let Some(to) = to.filter(|&to| to != at) {
        *view = Step::ALL[to].view();
    }
}

/// How the number of a step was worked out.
fn details_ui(
    ui: &mut egui::Ui,
    step: Step,
    steps: Option<&HatchSteps>,
    solved: Option<&SolvedPictures>,
    driven: &Driven,
) {
    ui::panel(ui, step.title(), |ui| {
        ui.set_min_height(DETAILS_MIN_HEIGHT);
        ui.spacing_mut().item_spacing.y = 2.0;
        let Some(steps) = steps else {
            ui.weak("Solving the line with its openings.");
            return;
        };
        detail_row(ui, "Driven as", driven.name);
        let pf = |farads: f64| format!("{:.1} pF/m", 1e12 * farads);
        let nh = |henries: f64| format!("{:.1} nH/m", 1e9 * henries);
        let (solid, hatched, factors) = (&steps.solid, &steps.hatched, &steps.factors);
        let result = |ui: &mut egui::Ui, name: &str| {
            ui.separator();
            egui::Sides::new().height(18.0).show(ui, |ui| ui.strong(name), |ui| ui.strong(step.value(steps)));
        };
        let pictures = solved.map(|solved| &solved.pictures);
        match step {
            Step::Solid => {
                detail_row(ui, "Capacitance", &pf(solid.capacitance_f_per_m()));
                detail_row(ui, "Inductance", &nh(solid.inductance_h_per_m()));
                result(ui, "Impedance");
                ui.weak(
                    "From the cut across the line. It takes the line as endless and the same all along, which is only true \
                     with solid planes.",
                );
            }
            Step::Capacitance => {
                if let Some(pictures) = pictures {
                    detail_row(ui, "With openings", &pf(pictures.hatched.last_capacitance()));
                    detail_row(ui, "With solid planes", &pf(pictures.solid.last_capacitance()));
                    let thickness = factors.capacitance / pictures.flat_factors().capacitance;
                    detail_row(ui, "Copper thickness", &format!("× {thickness:.3}"));
                }
                result(ui, "What is left");
                ui.weak(format!(
                    "{}, and the planes 0 V. The solver looks for the charge on the copper that makes these voltages. The \
                     openings have no copper to hold charge, so there is less of it.",
                    driven.volts,
                ));
                ui.add_space(12.0);
                ui.strong("In the line");
                detail_row(ui, "Solid planes", &pf(solid.capacitance_f_per_m()));
                detail_row(ui, "Hatched planes", &pf(hatched.capacitance_f_per_m()));
                ui.weak("The solver from above takes copper as flat, and corrects how much less the openings change with \
                     its thickness. Only the ratio of its two results is used.");
            }
            Step::Inductance => {
                if let Some(pictures) = pictures {
                    detail_row(ui, "With openings", &nh(pictures.hatched.last_inductance()));
                    detail_row(ui, "With solid planes", &nh(pictures.solid.last_inductance()));
                    let thickness = factors.inductance / pictures.flat_factors().inductance;
                    detail_row(ui, "Copper thickness", &format!("× {thickness:.3}"));
                }
                result(ui, "How much it grows");
                ui.weak(format!(
                    "{}, and the planes bring it back. The solver looks for the current that lets no field through the \
                     copper. It has to go around the openings, and field goes through them. 0.1 A flows between each \
                     line and the next.",
                    driven.amps,
                ));
                ui.add_space(12.0);
                ui.strong("In the line");
                detail_row(ui, "Solid planes", &nh(solid.inductance_h_per_m()));
                detail_row(ui, "Hatched planes", &nh(hatched.inductance_h_per_m()));
            }
            Step::Hatched => {
                detail_row(ui, "With solid planes", &format!("{:.1} Ω", solid.z0_ohms));
                detail_row(ui, "Capacitance", &format!("× {:.3}", factors.capacitance));
                detail_row(ui, "Inductance", &format!("× {:.3}", factors.inductance));
                detail_row(ui, "Root of L over C", &format!("× {:.3}", factors.impedance()));
                result(ui, "Impedance");
                ui.weak("The impedance is the root of the inductance over the capacitance, so both raise it.");
            }
        }
    });
}
