//! The canvas that shows a line with hatched planes from above: the charge or the current on one layer of copper, for the
//! period that is solved or for as many as fit.

use egui::{Align2, Color32, ColorImage, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, TextureHandle, pos2, vec2};
use pcb_stackup::ui::PcbMaterialPalette;
use transmission_line_2d::{
    HatchPictures, PlanarHatch, PlanarLayer, PlanarLine, PlanarMode, PlanarSolve, SheetPicture, SheetPlace,
};
use visualiser_ui::ui::{Palette, ViewportPalette, describe_view};

/// How much current flows between a line and the next (A).
const AMPS_PER_LINE: f64 = 0.1;
/// Errors beyond this look the same (V).
const ERROR_V: f64 = 0.1;

/// What is drawn on the copper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    Copper,
    Charge,
    Voltage,
    VoltageError,
    Current,
    Flux,
}

impl Quantity {
    fn is_signed(self) -> bool {
        self != Self::Current
    }

    /// Whether it is also in the openings.
    fn is_everywhere(self) -> bool {
        matches!(self, Self::Voltage | Self::Flux)
    }

    /// Its name, its unit, and how many of that unit are in the SI unit.
    pub fn unit(self) -> (&'static str, &'static str, f64) {
        match self {
            Self::Copper => ("Copper", "", 1.0),
            Self::Charge => ("Charge", "nC/m²", 1e9),
            Self::Voltage => ("Voltage", "V", 1.0),
            Self::VoltageError => ("Voltage error", "V", 1.0),
            Self::Current => ("Current", "A/mm", 1e-3),
            Self::Flux => ("Field through", "mT", 1e3),
        }
    }

    /// The value of each cell, in SI units.
    pub fn values(self, solve: &PlanarSolve, sheet: &SheetPicture) -> Vec<f32> {
        match self {
            Self::Copper => sheet.copper.clone(),
            Self::Charge => sheet.charge.clone(),
            Self::Voltage => sheet.voltage.clone(),
            Self::VoltageError if sheet.place == SheetPlace::Traces => {
                sheet.voltage.iter().zip(&solve.target_v).map(|(voltage, target)| voltage - target).collect()
            }
            Self::VoltageError => sheet.voltage.clone(),
            Self::Current => solve.current(sheet),
            Self::Flux => sheet.flux.clone(),
        }
    }
}

/// What the canvas shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shown {
    pub quantity: Quantity,
    pub place: SheetPlace,
    pub mode: PlanarMode,
    /// The line with solid planes, instead of with openings.
    pub is_solid: bool,
}

impl Shown {
    fn solve(self, pictures: &HatchPictures) -> Option<&PlanarSolve> {
        let pictures = pictures.of(self.mode)?;
        Some(if self.is_solid { &pictures.solid } else { &pictures.hatched })
    }
}

/// The value under the pointer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Probe {
    /// Along the line and across it (metres).
    pub at_m: [f64; 2],
    /// In the unit of the quantity. `None` where there is none, as there is no copper.
    pub value: Option<f64>,
    /// The part of the cell that is copper.
    pub copper: f32,
}

/// What is drawn from the pictures, kept until something else is shown.
struct Drawn {
    of: (PlanarLine, Shown, bool),
    texture: TextureHandle,
    values: Vec<f32>,
    /// The value with the full colour.
    most: f64,
    lines: Vec<Vec<[f64; 2]>>,
}

pub(crate) struct HatchCanvas {
    zoom: f64,
    /// The place in the middle (metres).
    middle_m: [f64; 2],
    pub show_edges: bool,
    /// Shows copies of the period that is solved, all along the line.
    pub is_repeated: bool,
    pub probe: Option<Probe>,
    drawn: Option<Drawn>,
}

impl Default for HatchCanvas {
    fn default() -> Self {
        Self { zoom: 1.0, middle_m: [0.0; 2], show_edges: true, is_repeated: false, probe: None, drawn: None }
    }
}

/// The value that all but the highest one in 200 of the copper stay below. Charge and current have no limit at an edge.
fn most_of(values: &[f32], sheet: &SheetPicture, is_everywhere: bool) -> f64 {
    let on = values.iter().zip(&sheet.copper).filter(|(_, copper)| is_everywhere || **copper > 0.5);
    let mut sizes: Vec<f32> = on.map(|(value, _)| value.abs()).collect();
    if sizes.is_empty() {
        return 0.0;
    }
    let at = (sizes.len() - 1) * 199 / 200;
    f64::from(*sizes.select_nth_unstable_by(at, f32::total_cmp).1)
}

/// The value with the full colour: the same with solid planes as with hatched ones, so that they can be compared.
fn scale_of(pictures: &HatchPictures, shown: Shown) -> f64 {
    let Some(hatched) = (Shown { is_solid: false, ..shown }).solve(pictures) else { return 1.0 };
    let Some(sheet) = hatched.sheet(shown.place) else { return 1.0 };
    let quantity = shown.quantity;
    let most = || most_of(&quantity.values(hatched, sheet), sheet, quantity.is_everywhere());
    let most = match quantity {
        Quantity::Copper => 1.0,
        Quantity::VoltageError => ERROR_V,
        Quantity::Voltage if shown.place == SheetPlace::Traces => 1.0,
        Quantity::Voltage => most().max(ERROR_V),
        Quantity::Charge | Quantity::Current | Quantity::Flux => most(),
    };
    if most > 0.0 { most } else { 1.0 }
}

/// The colours of a quantity on this background: below zero, at zero on copper, and above zero.
struct Colors {
    canvas: Color32,
    copper: Color32,
    below: Color32,
    above: Color32,
}

impl Colors {
    fn new(ui: &egui::Ui, shown: Shown) -> Self {
        let vp = ViewportPalette::of_ui(ui);
        let canvas = vp.canvas();
        let copper = match (shown.quantity, shown.place) {
            (Quantity::Copper, SheetPlace::Traces) => PcbMaterialPalette::of_ui(ui).copper_signal,
            (Quantity::Copper, _) => PcbMaterialPalette::of_ui(ui).copper_plane,
            _ => canvas.lerp_to_gamma(vp.text_muted, 0.22),
        };
        let above = if shown.quantity.is_signed() { vp.axis_x } else { vp.lumped };
        Self { canvas, copper, below: vp.axis_z, above }
    }

    /// `part` is of the scale, and `copper` how much of the cell is copper.
    fn at(&self, quantity: Quantity, part: f64, copper: f32) -> Color32 {
        let base = self.canvas.lerp_to_gamma(self.copper, copper);
        if quantity == Quantity::Copper {
            return base;
        }
        let part = part.clamp(-1.0, 1.0) as f32 * if quantity.is_everywhere() { 1.0 } else { copper };
        base.lerp_to_gamma(if part < 0.0 { self.below } else { self.above }, part.abs())
    }
}

impl Drawn {
    fn new(ui: &egui::Ui, pictures: &HatchPictures, shown: Shown) -> Option<Self> {
        let solve = shown.solve(pictures)?;
        let sheet = solve.sheet(shown.place)?;
        let most = scale_of(pictures, shown);
        let values = shown.quantity.values(solve, sheet);
        let colors = Colors::new(ui, shown);
        // A pixel for each cell. The line goes from left to right
        let cells = (0..solve.ny).rev().flat_map(|across| (0..solve.nx).map(move |along| (along, across)));
        let pixels = cells.map(|(along, across)| {
            let cell = solve.cell(along, across);
            colors.at(shown.quantity, f64::from(values[cell]) / most, sheet.copper[cell])
        });
        let image = ColorImage::new([solve.nx, solve.ny], pixels.collect());
        let options = egui::TextureOptions {
            minification: egui::TextureFilter::Linear,
            wrap_mode: egui::TextureWrapMode::Repeat,
            ..egui::TextureOptions::NEAREST
        };
        let lines = match shown.quantity {
            Quantity::Current => solve.stream_lines(sheet, AMPS_PER_LINE),
            _ => Vec::new(),
        };
        let texture = ui.ctx().load_texture("line:hatch", image, options);
        let of = (pictures.line.clone(), shown, ui.visuals().dark_mode);
        Some(Self { of, texture, values, most, lines })
    }
}

/// The corners of an opening of `hatch` that is `i` and `j` further than the first (metres).
fn opening(hatch: &PlanarHatch, i: i32, j: i32) -> [[f64; 2]; 4] {
    let pitch_m = hatch.bar_m + hatch.gap_m;
    let half = 0.5 * hatch.gap_m;
    let [u, v] = [i, j].map(|at| (f64::from(at) + 0.5) * pitch_m);
    [[-half, -half], [half, -half], [half, half], [-half, half]].map(|[du, dv]| {
        let (u, v) = (u + du, v + dv);
        if hatch.is_diagonal {
            [(u - v) * std::f64::consts::FRAC_1_SQRT_2, (u + v) * std::f64::consts::FRAC_1_SQRT_2 - hatch.shift_m]
        } else {
            [u, v - hatch.shift_m]
        }
    })
}

/// What `strips` leave of an opening, each part with its corners. They are straight copper across it.
fn beside_strips(corners: &[[f64; 2]; 4], strips: &[[f64; 2]]) -> Vec<Vec<[f64; 2]>> {
    // The part of a shape on one side of `y`
    let cut = |shape: Vec<[f64; 2]>, y: f64, is_above: bool| {
        let is_in = |corner: &[f64; 2]| if is_above { corner[1] >= y } else { corner[1] <= y };
        let mut part = Vec::with_capacity(shape.len() + 1);
        for (i, a) in shape.iter().enumerate() {
            let b = &shape[(i + 1) % shape.len()];
            if is_in(a) {
                part.push(*a);
            }
            if is_in(a) != is_in(b) {
                part.push([a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]), y]);
            }
        }
        part
    };
    let starts = strips.iter().map(|strip| Some(strip[1]));
    let ends = strips.iter().map(|strip| Some(strip[0]));
    let between = [None].into_iter().chain(starts).zip(ends.chain([None]));
    let parts = between.map(|(from, to)| {
        let shape = from.map_or(corners.to_vec(), |y| cut(corners.to_vec(), y, true));
        to.map_or(shape.clone(), |y| cut(shape, y, false))
    });
    parts.filter(|part| part.len() > 2).collect()
}

/// The hatch of the plane next to the traces, on one side.
fn hatch_at(line: &PlanarLine, place: SheetPlace) -> Option<PlanarHatch> {
    let layers = &line.layers;
    let traces = layers.iter().position(|layer| *layer == PlanarLayer::Strips)?;
    let next = |layer: &PlanarLayer| match layer {
        PlanarLayer::HatchedPlane(hatch) => Some(Some(*hatch)),
        PlanarLayer::SolidPlane => Some(None),
        _ => None,
    };
    match place {
        SheetPlace::Traces => None,
        SheetPlace::PlaneBelow => layers[..traces].iter().rev().find_map(next)?,
        SheetPlace::PlaneAbove => layers[traces + 1..].iter().find_map(next)?,
    }
}

impl HatchCanvas {
    pub fn fit(&mut self) {
        (self.zoom, self.middle_m) = (1.0, [0.0; 2]);
    }

    /// How far from the middle of the line is still in view with [`Self::fit`].
    fn reach_m(line: &PlanarLine, solve: &PlanarSolve) -> f64 {
        let traces = line.strips.iter().filter(|strip| strip.is_signal).flat_map(|strip| strip.y_m);
        let reach = traces.fold(0.0_f64, |most, y| most.max(y.abs()));
        (reach + 1.2 * solve.period_m).min(0.5 * solve.width_m)
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, pictures: &HatchPictures, shown: Shown) {
        let vp = ViewportPalette::of_ui(ui);
        let is_drawn = |drawn: &Drawn| {
            let (line, what, is_dark) = &drawn.of;
            *line == pictures.line && *what == shown && *is_dark == ui.visuals().dark_mode
        };
        if !self.drawn.as_ref().is_some_and(is_drawn) {
            self.drawn = Drawn::new(ui, pictures, shown);
        }
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0, vp.canvas());
        self.probe = None;
        let Some(solve) = shown.solve(pictures) else { return };

        let fit_height = 0.5 * f64::from(rect.height()).max(1.0) / Self::reach_m(&pictures.line, solve);
        let fit_width = 0.9 * f64::from(rect.width()).max(1.0) / solve.period_m;
        let px_per_m = self.move_camera(ui, &response, rect, fit_height.min(fit_width));
        let middle_m = self.middle_m;
        let to_screen = |[x, y]: [f64; 2]| {
            rect.center() + vec2(((x - middle_m[0]) * px_per_m) as f32, ((middle_m[1] - y) * px_per_m) as f32)
        };
        let to_line = |pos: Pos2| {
            let from = pos - rect.center();
            [middle_m[0] + f64::from(from.x) / px_per_m, middle_m[1] - f64::from(from.y) / px_per_m]
        };
        // Bars cross in the middle of the period that is solved, as at both of its ends
        let half_period_m = 0.5 * solve.period_m;
        let [left_m, right_m] = if self.is_repeated {
            [rect.left_center(), rect.right_center()].map(|pos| to_line(pos)[0])
        } else {
            [-half_period_m, half_period_m]
        };
        let half_width_m = 0.5 * solve.width_m;
        let solved = Rect::from_min_max(to_screen([-half_period_m, half_width_m]), to_screen([half_period_m, -half_width_m]));

        let Some(drawn) = &self.drawn else { return };
        // The texture repeats along the line
        let picture = Rect::from_min_max(to_screen([left_m, half_width_m]), to_screen([right_m, -half_width_m]));
        let [from, to] = [left_m, right_m].map(|x| (x / solve.period_m) as f32);
        let inside = painter.with_clip_rect(rect.intersect(picture));
        inside.image(drawn.texture.id(), picture, Rect::from_min_max(pos2(from, 0.0), pos2(to, 1.0)), Color32::WHITE);

        let line = Stroke::new(1.2, vp.text);
        let periods = (left_m / solve.period_m).floor() as i32..=(right_m / solve.period_m).floor() as i32;
        for period in periods.filter(|_| !drawn.lines.is_empty()) {
            let start_m = f64::from(period) * solve.period_m;
            inside.extend(drawn.lines.iter().map(|points| {
                Shape::line(points.iter().map(|&[x, y]| to_screen([x + start_m, y])).collect(), line)
            }));
        }
        if self.show_edges {
            Self::edges_ui(&inside, rect, pictures, shown, vp, &to_screen, &to_line);
        }
        // Solid planes are the same at every length, so that isn't what the solver has
        let name = if shown.is_solid { "One period" } else { "Solved: one period" };
        Self::outline_ui(&painter, rect, solved, name, vp);
        Self::direction_ui(&painter, rect, vp);
        if shown.quantity != Quantity::Copper {
            Self::scale_ui(ui, &painter, rect, shown, drawn.most);
        }
        painter.rect_stroke(rect, 0, Stroke::new(1.0, Palette::of_ui(ui).border_strong), StrokeKind::Inside);

        if let (Some(pos), Some(sheet)) = (response.hover_pos(), solve.sheet(shown.place)) {
            let at_m = to_line(pos);
            let is_shown = self.is_repeated || at_m[0].abs() <= half_period_m;
            self.probe = solve.cell_at(at_m[0], at_m[1]).filter(|_| is_shown).map(|cell| {
                let copper = sheet.copper[cell];
                let has_value = copper > 0.0 || shown.quantity.is_everywhere();
                let value = f64::from(drawn.values[cell]) * shown.quantity.unit().2;
                Probe { at_m, value: has_value.then_some(value), copper }
            });
        }
        describe_view(ui, &response, "Hatch from above", || {
            let (name, unit, _) = shown.quantity.unit();
            let place = match shown.place {
                SheetPlace::PlaneBelow => "the plane below the traces",
                SheetPlace::Traces => "the layer of the traces",
                SheetPlace::PlaneAbove => "the plane above the traces",
            };
            let planes = if shown.is_solid { "solid planes" } else { "hatched planes" };
            let most = if unit.is_empty() { String::new() } else { format!(", up to {:.3} {unit}", drawn.most) };
            let part = if self.is_repeated { "Many periods" } else { "One period" };
            let period_mm = solve.period_m * 1e3;
            format!("{name} on {place}, with {planes}{most}. {part} of the hatch, each {period_mm:.3} mm along the line")
        });
    }

    /// Pans and zooms like the other canvases. Returns the scale.
    fn move_camera(&mut self, ui: &egui::Ui, response: &egui::Response, rect: Rect, fit_px_per_m: f64) -> f64 {
        if response.double_clicked() {
            self.fit();
        }
        if response.dragged() {
            let by = response.drag_delta();
            self.middle_m[0] -= f64::from(by.x) / (fit_px_per_m * self.zoom);
            self.middle_m[1] += f64::from(by.y) / (fit_px_per_m * self.zoom);
        }
        let turned = if response.hovered() { ui.input(|i| i.smooth_scroll_delta().y) } else { 0.0 };
        if turned != 0.0 {
            let before = self.zoom;
            self.zoom = (before * f64::from(turned * 0.003).exp()).clamp(0.2, 50.0);
            // What is under the pointer stays there
            if let Some(pos) = response.hover_pos() {
                let from = pos - rect.center();
                let moved = (1.0 / before - 1.0 / self.zoom) / fit_px_per_m;
                self.middle_m[0] += f64::from(from.x) * moved;
                self.middle_m[1] -= f64::from(from.y) * moved;
            }
        }
        fit_px_per_m * self.zoom
    }

    /// The openings of the hatch around the ground that links vias, and the traces above or below it.
    fn edges_ui(
        painter: &egui::Painter,
        rect: Rect,
        pictures: &HatchPictures,
        shown: Shown,
        vp: &ViewportPalette,
        to_screen: &impl Fn([f64; 2]) -> Pos2,
        to_line: &impl Fn(Pos2) -> [f64; 2],
    ) {
        let line = &pictures.line;
        let is_traces = shown.place == SheetPlace::Traces;
        if let Some(hatch) = hatch_at(line, shown.place).filter(|_| !shown.is_solid) {
            // Every corner of the view, in the directions of the bars
            let pitch_m = hatch.bar_m + hatch.gap_m;
            let half_width_m = 0.5 * pictures.signal.hatched.width_m;
            let corners = [rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom()].map(|corner| {
                let [x, y] = to_line(corner);
                let y = y.clamp(-half_width_m, half_width_m) + hatch.shift_m;
                let turned = [(x + y) * std::f64::consts::FRAC_1_SQRT_2, (y - x) * std::f64::consts::FRAC_1_SQRT_2];
                (if hatch.is_diagonal { turned } else { [x, y] }).map(|at| (at / pitch_m).floor() as i32)
            });
            let range = |axis: usize| {
                let along = corners.map(|corner| corner[axis]);
                along.into_iter().min().unwrap_or(0) - 1..=along.into_iter().max().unwrap_or(0) + 1
            };
            // Zoomed out so far that they would only be a grey area, they are left out
            if range(0).count() * range(1).count() < 20_000 {
                for (i, j) in range(0).flat_map(|i| range(1).map(move |j| (i, j))) {
                    let corners = opening(&hatch, i, j);
                    if corners.iter().all(|corner| corner[1].abs() >= half_width_m) {
                        continue;
                    }
                    for part in beside_strips(&corners, &line.plane_strips_m) {
                        let ends: Vec<Pos2> = part.into_iter().map(to_screen).collect();
                        if ends.iter().any(|&end| rect.expand(50.0).contains(end)) {
                            painter.add(Shape::closed_line(ends, Stroke::new(1.0, vp.guide)));
                        }
                    }
                }
            }
        }
        for strip in &line.strips {
            for y in strip.y_m.into_iter().filter(|y| y.is_finite()) {
                let y = to_screen([0.0, y]).y;
                let ends = [pos2(rect.left(), y), pos2(rect.right(), y)];
                if is_traces {
                    painter.line_segment(ends, Stroke::new(1.0, vp.guide));
                } else {
                    let color = if strip.is_signal { vp.text } else { vp.guide };
                    painter.extend(Shape::dashed_line(&ends, Stroke::new(1.0, color), 6.0, 5.0));
                }
            }
        }
    }

    /// Around what is solved: one period of the hatch, up to where the solver ends across the line.
    fn outline_ui(painter: &egui::Painter, rect: Rect, solved: Rect, name: &str, vp: &ViewportPalette) {
        // Zoomed in, only the dashes that show
        let seen = solved.intersect(rect.expand(20.0));
        if !seen.is_positive() {
            return;
        }
        let stroke = Stroke::new(1.5, vp.highlight);
        for ends in [
            [seen.left_top(), seen.left_bottom()],
            [seen.right_top(), seen.right_bottom()],
            [seen.left_top(), seen.right_top()],
            [seen.left_bottom(), seen.right_bottom()],
        ] {
            painter.extend(Shape::dashed_line(&ends, stroke, 8.0, 6.0));
        }
        let seen = solved.intersect(rect);
        if seen.width() >= 110.0 && seen.height() >= 60.0 {
            plate_text(painter, pos2(seen.center().x, seen.top() + 26.0), Align2::CENTER_CENTER, name, vp);
        }
    }

    fn direction_ui(painter: &egui::Painter, rect: Rect, vp: &ViewportPalette) {
        let start = pos2(rect.left() + 16.0, rect.bottom() - 20.0);
        let plate = plate_text(painter, start, Align2::LEFT_CENTER, "Along the line", vp);
        painter.arrow(plate.right_center() + vec2(4.0, 0.0), vec2(30.0, 0.0), Stroke::new(1.5, vp.text));
    }

    /// What the colours stand for, at the top right.
    fn scale_ui(ui: &egui::Ui, painter: &egui::Painter, rect: Rect, shown: Shown, most: f64) {
        let vp = ViewportPalette::of_ui(ui);
        let (name, unit, per_si) = shown.quantity.unit();
        let plate = Rect::from_min_size(pos2(rect.right() - 208.0, rect.top() + 10.0), vec2(196.0, 58.0));
        if plate.left() < rect.left() {
            return;
        }
        painter.rect(plate, 6, vp.plate, Stroke::new(1.0, vp.plate_border), StrokeKind::Inside);
        let font = FontId::proportional(12.0);
        painter.text(plate.left_top() + vec2(10.0, 6.0), Align2::LEFT_TOP, format!("{name} ({unit})"), font.clone(), vp.text);
        let bar = Rect::from_min_size(plate.left_top() + vec2(10.0, 25.0), vec2(176.0, 8.0));
        let colors = Colors::new(ui, shown);
        let is_signed = shown.quantity.is_signed();
        for x in 0..88 {
            let part = f64::from(x) / 87.0;
            let part = if is_signed { 2.0 * part - 1.0 } else { part };
            let cell = Rect::from_min_size(bar.min + vec2(2.0 * x as f32, 0.0), vec2(2.0, bar.height()));
            painter.rect_filled(cell, 0, colors.at(shown.quantity, part, 1.0));
        }
        painter.rect_stroke(bar, 0, Stroke::new(1.0, vp.colorbar_frame), StrokeKind::Outside);
        let y = bar.bottom() + 4.0;
        let ends = if is_signed { [-most, most] } else { [0.0, most] }.map(|end| short_number(end * per_si));
        for (x, align, text) in [(bar.left(), Align2::LEFT_TOP, &ends[0]), (bar.right(), Align2::RIGHT_TOP, &ends[1])] {
            painter.text(pos2(x, y), align, text, font.clone(), vp.text_muted);
        }
        if is_signed {
            painter.text(pos2(bar.center().x, y), Align2::CENTER_TOP, "0", font, vp.text_muted);
        }
    }
}

/// Text on a plate, so that it is legible over any colours. Returns the plate.
fn plate_text(painter: &egui::Painter, at: Pos2, align: Align2, text: &str, vp: &ViewportPalette) -> Rect {
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(12.0), vp.text);
    let plate = align.anchor_size(at, galley.size() + vec2(12.0, 6.0));
    painter.rect(plate, 4, vp.canvas(), Stroke::new(1.0, vp.plate_border), StrokeKind::Inside);
    painter.galley(plate.min + vec2(6.0, 3.0), galley, vp.text);
    plate
}

/// Three digits, without those after the point for large numbers.
pub(crate) fn short_number(value: f64) -> String {
    let text = match value.abs() {
        size if size >= 100.0 => format!("{value:.0}"),
        size if size >= 10.0 => format!("{value:.1}"),
        size if !(5e-5..0.1).contains(&size) => format!("{:.2}", if size < 0.1 { 0.0 } else { value }),
        _ => format!("{value:.4}"),
    };
    text.replace('-', "−")
}

#[cfg(test)]
mod tests {
    use line_design::{HatchAngle, LineConfig, LinePreset, PlaneHatch};
    use transmission_line_2d::Line2d;

    use super::*;

    fn solved(angle: HatchAngle) -> HatchPictures {
        let hatch = PlaneHatch { angle, shift_m: 0.1e-3, ..PlaneHatch::default() };
        let line = LineConfig { hatch_below: Some(hatch), ..LineConfig::from_preset(LinePreset::MicrostripSingle) };
        Line2d(line).solve().unwrap().hatch.unwrap().pictures
    }

    /// The edges are drawn from the sizes, and the cells come from the solver.
    #[test]
    fn the_openings_that_are_drawn_are_those_of_the_cells() {
        for angle in [HatchAngle::Straight, HatchAngle::Diagonal] {
            let solved = solved(angle);
            assert!(hatch_at(&solved.line, SheetPlace::PlaneAbove).is_none());
            let hatch = hatch_at(&solved.line, SheetPlace::PlaneBelow).unwrap();
            let solve = &solved.signal.hatched;
            let plane = solve.sheet(SheetPlace::PlaneBelow).unwrap();
            for (i, j) in [(0, 0), (1, 0), (-2, 1)] {
                let corners = opening(&hatch, i, j);
                let middle = [0, 1].map(|axis| corners.iter().map(|corner| corner[axis]).sum::<f64>() / 4.0);
                // From the middle past the corner, by as much of a cell as the corner of a square can cover
                let copper = |part: f64| {
                    let at = [0, 1].map(|axis| middle[axis] + part * (corners[0][axis] - middle[axis]));
                    plane.copper[solve.cell_at(at[0], at[1]).unwrap()]
                };
                assert!(copper(0.0) == 0.0 && copper(0.5) == 0.0 && copper(1.6) == 1.0, "{angle:?} {i} {j}");
            }
        }
    }

    #[test]
    fn strips_cut_the_openings_that_are_drawn() {
        let opening = [[0.0, -2.0], [2.0, 0.0], [0.0, 2.0], [-2.0, 0.0]];
        assert_eq!(beside_strips(&opening, &[]), [opening.to_vec()]);
        assert_eq!(beside_strips(&opening, &[[5.0, 6.0]]), [opening.to_vec()]);
        assert!(beside_strips(&opening, &[[-3.0, 3.0]]).is_empty());
        let parts = beside_strips(&opening, &[[-1.0, 1.0], [5.0, 6.0]]);
        assert_eq!(parts, [[[0.0, -2.0], [1.0, -1.0], [-1.0, -1.0]], [[1.0, 1.0], [0.0, 2.0], [-1.0, 1.0]]]);
    }

    #[test]
    fn solid_planes_have_the_scale_of_hatched_ones() {
        let solved = solved(HatchAngle::Diagonal);
        let place = SheetPlace::PlaneBelow;
        let shown = Shown { quantity: Quantity::Charge, place, mode: PlanarMode::Signal, is_solid: false };
        let hatched = scale_of(&solved, shown);
        assert!(hatched > 0.0);
        assert_eq!(scale_of(&solved, Shown { is_solid: true, ..shown }), hatched);
        // The trace has the 1 V that it is given
        let solve = &solved.signal.hatched;
        let sheet = solve.sheet(SheetPlace::Traces).unwrap();
        assert!(most_of(&Quantity::VoltageError.values(solve, sheet), sheet, false) < 0.1);
    }

    #[test]
    fn numbers_have_three_digits() {
        assert_eq!([0.0, -1e-6, -276.4, 27.64, 2.76, 0.012].map(short_number), ["0.00", "0.00", "−276", "27.6", "2.76", "0.0120"]);
    }
}
