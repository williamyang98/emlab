//! The circuit of a via as a strip: every part from port 1 to port 2 with its value, which can be clicked and stepped
//! through.

use egui::{Color32, Key, Painter, Pos2, Rect, Sense, Stroke, StrokeKind, WidgetInfo, pos2, vec2};
use via_25d::{ViaPart, ViaPartKind};
use via_design::ViaConfig;
use visualiser_ui::ui::{self, icons};

/// Of the row with the symbols, and of each row of text below it.
const SYMBOL_HEIGHT: f32 = 46.0;
const TEXT_HEIGHT: f32 = 16.0;
const PADDING: f32 = 8.0;
/// Between a text and the edges of its cell.
const TEXT_MARGIN: f32 = 3.0;

/// Parts whose value comes from the same field have the same colour. The figures of @design(analysis/via_tuning#what-each-size-does) have them too.
fn color_of(ui: &egui::Ui, part: &ViaPart) -> Color32 {
    let index = match part.kind {
        ViaPartKind::Trace { .. } => 0,
        ViaPartKind::Bend { .. } => 1,
        ViaPartKind::Barrel { .. } => 2,
        ViaPartKind::Pad { .. } | ViaPartKind::Stub { .. } | ViaPartKind::Coupling { .. } => 3,
    };
    ui::series(index, ui.visuals().dark_mode)
}

/// The value with fewer digits, for a narrow cell.
fn short_value(part: &ViaPart) -> String {
    let value = part.value();
    let (number, unit) = value.split_once(' ').unwrap_or((&value, ""));
    number.parse::<f64>().map_or(value.clone(), |number| format!("{number:.0} {unit}"))
}

/// What a click on the strip, or a key, selects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pick {
    Part(usize),
    Nothing,
}

pub(crate) struct CircuitStrip<'a> {
    pub(crate) via: &'a ViaConfig,
    pub(crate) parts: &'a [ViaPart],
    pub(crate) selected: Option<usize>,
}

impl CircuitStrip<'_> {
    /// A title bar with what is selected, and the circuit below it. Returns what was selected with it.
    pub(crate) fn show(&self, ui: &mut egui::Ui) -> Option<Pick> {
        let mut picked = self.title_ui(ui);
        // The keys belong to what is typed in, if there is anything
        if ui.memory(|m| m.focused().is_none()) {
            let is_pressed = |key| ui.input(|i| i.modifiers.is_none() && i.key_pressed(key));
            for (key, by) in [(Key::ArrowRight, 1), (Key::ArrowLeft, -1)] {
                if is_pressed(key) {
                    picked = self.step(by);
                }
            }
            if self.selected.is_some() && is_pressed(Key::Escape) {
                picked = Some(Pick::Nothing);
            }
        }
        self.parts_ui(ui).or(picked)
    }

    /// The part `by` steps further, or the first or last one if none is selected.
    fn step(&self, by: isize) -> Option<Pick> {
        let to = match self.selected {
            Some(at) => at.checked_add_signed(by)?,
            None if by > 0 => 0,
            None => self.parts.len().checked_sub(1)?,
        };
        (to < self.parts.len()).then_some(Pick::Part(to))
    }

    fn title_ui(&self, ui: &mut egui::Ui) -> Option<Pick> {
        let mut picked = None;
        ui::title_bar(ui, "Circuit", |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (icon, by, name, help) in [
                (icons::ICON_CHEVRON_RIGHT, 1, "Next part", "Next part (→)"),
                (icons::ICON_CHEVRON_LEFT, -1, "Previous part", "Previous part (←)"),
            ] {
                let to = self.step(by);
                let button = ui.add_enabled(to.is_some(), ui::icon_button(icon));
                if button.accessible_name(name).on_hover_text(help).clicked() {
                    picked = to;
                }
            }
            ui.add_space(8.0);
            match self.selected.and_then(|i| self.parts.get(i)) {
                Some(part) => {
                    ui.strong(part.value());
                    ui.weak(part.title(self.via));
                }
                None => {
                    ui.weak("Click a part to see where its value comes from");
                }
            }
        });
        picked
    }

    fn parts_ui(&self, ui: &mut egui::Ui) -> Option<Pick> {
        let pal = ui::Palette::of_ui(ui);
        let size = vec2(ui.available_width(), SYMBOL_HEIGHT + 2.0 * TEXT_HEIGHT + 2.0 * PADDING);
        let (area, _) = ui.allocate_exact_size(size, Sense::hover());
        let row = area.shrink(PADDING);
        let painter = ui.painter_at(area);
        let width = row.width() / self.parts.len().max(1) as f32;
        let line_y = row.top() + 14.0;
        let wire = Stroke::new(1.0, pal.text_muted);

        // All cells have the same texts, or those without would look like they had no value
        let font = egui::TextStyle::Body.resolve(ui.style());
        let layout = |text: String, ink: Color32| painter.layout_no_wrap(text, font.clone(), ink);
        let fits = |text: &dyn Fn(&ViaPart) -> String| {
            let is_narrow = |part| layout(text(part), pal.text).size().x <= width - 2.0 * TEXT_MARGIN;
            self.parts.iter().all(is_narrow)
        };
        let title = |part: &ViaPart| part.title(self.via);
        let values: Option<fn(&ViaPart) -> String> =
            if fits(&ViaPart::value) { Some(ViaPart::value) } else { fits(&short_value).then_some(short_value) };
        let has_titles = fits(&title);

        let mut picked = None;
        for (i, part) in self.parts.iter().enumerate() {
            let min = pos2(row.left() + i as f32 * width, row.top());
            let cell = Rect::from_min_size(min, vec2(width, row.height())).expand2(vec2(-1.0, 4.0));
            let response = ui.interact(cell, ui.scope_id().with(("circuit_part", i)), Sense::click());
            let is_selected = self.selected == Some(i);
            if is_selected {
                painter.rect_filled(cell, 4, pal.selection);
                painter.rect_stroke(cell, 4, Stroke::new(1.5, pal.accent), StrokeKind::Inside);
            } else if response.hovered() {
                painter.rect_filled(cell, 4, pal.surface_hover);
            }
            painter.hline(min.x..=min.x + width, line_y, wire);
            draw_symbol(&painter, part, pos2(cell.center().x, line_y), width, color_of(ui, part), wire);

            let ink = if is_selected { pal.text_strong } else { pal.text };
            let mut y = row.top() + SYMBOL_HEIGHT;
            let texts = [values.map(|value| (value(part), ink)), has_titles.then(|| (title(part), pal.text_muted))];
            for (text, ink) in texts.into_iter().flatten() {
                let galley = layout(text, ink);
                painter.galley(pos2(cell.center().x - 0.5 * galley.size().x, y), galley, ink);
                y += TEXT_HEIGHT;
            }

            let help = format!("{} · {}", title(part), part.value());
            response.widget_info(|| WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), is_selected, &help));
            if response.on_hover_text(help).clicked() {
                picked = Some(Pick::Part(i));
            }
        }
        picked
    }
}

/// The part on the wire at `at`, or hanging from it.
fn draw_symbol(painter: &Painter, part: &ViaPart, at: Pos2, width: f32, color: Color32, wire: Stroke) {
    let ink = Stroke::new(2.0, color);
    let line = |center: Pos2, width: f32| {
        painter.rect_filled(Rect::from_center_size(center, vec2(width, 12.0)), 3, color);
    };
    match part.kind {
        ViaPartKind::Trace { .. } => line(at, (0.8 * width).min(72.0)),
        ViaPartKind::Barrel { .. } => line(at, (0.6 * width).min(44.0)),
        ViaPartKind::Bend { .. } => {
            // Three humps on the wire
            let radius = (0.12 * width).clamp(3.0, 5.0);
            let points = (0..=36).map(|k| {
                let turn = std::f32::consts::PI * (k % 12) as f32 / 12.0;
                let hump = (k / 12) as f32;
                let x = if k == 36 { 3.0 * radius } else { (2.0 * hump - 2.0) * radius - radius * turn.cos() };
                at + vec2(x, -radius * if k == 36 { 0.0 } else { turn.sin() })
            });
            painter.line(points.collect(), ink);
        }
        ViaPartKind::Pad { .. } | ViaPartKind::Coupling { .. } => {
            let half = (0.3 * width).min(10.0);
            let plate = |dy: f32, half: f32| painter.hline(at.x - half..=at.x + half, at.y + dy, ink);
            painter.vline(at.x, at.y..=at.y + 10.0, ink);
            plate(10.0, half);
            plate(15.0, half);
            painter.vline(at.x, at.y + 15.0..=at.y + 25.0, ink);
            plate(25.0, 0.6 * half);
        }
        // Lines with an open end
        ViaPartKind::Stub { .. } => {
            let half = (0.35 * width).min(22.0);
            let y = at.y + 18.0;
            painter.vline(at.x - half, at.y..=y, wire);
            painter.hline(at.x - half..=at.x + half, y, wire);
            line(pos2(at.x, y), 1.2 * half);
            painter.circle_stroke(pos2(at.x + half + 2.0, y), 2.0, wire);
        }
    }
}
