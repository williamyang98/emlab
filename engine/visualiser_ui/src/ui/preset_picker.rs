//! A button that opens a grid of designs to start from, each with its drawing.

use egui::{
    Align2, Button, FontId, Key, Modal, Rect, ScrollArea, Sense, Stroke, StrokeKind, TextEdit, Ui,
    UiBuilder, class::HasClasses as _, vec2,
};
use crate::ui::{self, Palette, icon_text, icons, section_header};

const TILE_MIN_WIDTH: f32 = 290.0;
const DRAWING_HEIGHT: f32 = 220.0;
const TITLE_HEIGHT: f32 = 28.0;
const HEADER_HEIGHT: f32 = 36.0;
const GAP: f32 = 10.0;

/// Whether the grid is open, and what is typed in its search box.
#[derive(Clone, Debug, Default)]
pub struct PresetPicker {
    open: bool,
    search: String,
}

impl PresetPicker {
    /// Draws the button, labelled `current`, and the grid while it is open. Returns the preset that
    /// was clicked.
    ///
    /// `id` must be unique in the app. `presets` is only called while the grid is open, and `draw`
    /// paints a preset into a rectangle without taking any input.
    pub fn show<T>(
        &mut self,
        ui: &mut Ui,
        id: &str,
        current: &str,
        presets: impl FnOnce() -> Vec<T>,
        label: impl Fn(&T) -> &str,
        draw: impl Fn(&Ui, Rect, &T),
    ) -> Option<T> {
        let button = Button::new(current)
            .right_text(icon_text(icons::ICON_GRID_VIEW, ""))
            .min_size(vec2(ui.available_width(), 24.0))
            // It picks a value, so it looks like the drop-downs below it
            .with_class(egui::ComboBox::CLASS);
        let button = ui.add(button).on_hover_text("Start from a common setup");
        button.widget_info(|| {
            let mut info = egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Setup");
            info.current_text_value = Some(current.to_owned());
            info
        });
        let just_opened = button.clicked();
        if just_opened {
            self.open = true;
            self.search.clear();
        }
        if !self.open {
            // A click opens the grid instead. This is for who asks egui to open it as it does a `ComboBox`, such as the
            // assistant, which wants to know the names
            egui::Popup::from_response(&button).id(button.id.with("popup")).open_memory(None).show(|ui| {
                for preset in presets() {
                    let _ = ui.button(label(&preset));
                }
            });
            return None;
        }

        let screen = ui.ctx().content_rect().size();
        let size = vec2((screen.x - 80.0).min(1240.0), (screen.y - 100.0).min(760.0)).max(vec2(200.0, 150.0));
        let modal = Modal::new(egui::Id::unique(("preset_picker", id))).show(ui.ctx(), |ui| {
            // What it is for screen readers and the assistant
            ui.ctx().accesskit_node_builder(ui.unique_id(), |node| node.set_role(egui::Role::ListBox));
            ui.set_width(size.x);
            let mut presets = presets();
            let columns = (((size.x + GAP) / (TILE_MIN_WIDTH + GAP)) as usize).max(1);
            // As high as every tile needs, so that searching doesn't resize it
            let rows = presets.len().div_ceil(columns) as f32;
            let tiles_height = rows * (TITLE_HEIGHT + DRAWING_HEIGHT + GAP);
            ui.set_height((HEADER_HEIGHT + tiles_height).min(size.y));
            let mut close = false;
            egui::Sides::new().show(
                ui,
                |ui| section_header(ui, "Choose a setup"),
                |ui| {
                    close = ui
                        .add(ui::icon_button(icons::ICON_CLOSE))
                        .on_hover_text("Close")
                        .clicked();
                    let search = ui.add(
                        TextEdit::singleline(&mut self.search)
                            .hint_text("Search")
                            .desired_width((size.x * 0.4).min(320.0)),
                    );
                    if just_opened {
                        search.request_focus();
                    }
                },
            );
            ui.add_space(6.0);

            let words = self.search.to_lowercase();
            presets.retain(|preset| {
                let label = label(preset).to_lowercase();
                words.split_whitespace().all(|word| label.contains(word))
            });
            let enter = ui.input(|i| i.key_pressed(Key::Enter));
            let mut picked = (enter && !words.is_empty() && presets.len() == 1).then_some(0);
            ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                if presets.is_empty() {
                    ui.weak("No setup matches the search.");
                }
                ui.spacing_mut().item_spacing = vec2(GAP, GAP);
                let width = ui.available_width();
                let tile_width = (width - GAP * (columns - 1) as f32) / columns as f32;
                for (row, tiles) in presets.chunks(columns).enumerate() {
                    ui.horizontal(|ui| {
                        for (column, preset) in tiles.iter().enumerate() {
                            let title = label(preset);
                            if tile(ui, tile_width, title, title == current, |ui, rect| {
                                draw(ui, rect, preset);
                            }) {
                                picked = Some(row * columns + column);
                            }
                        }
                    });
                }
            });
            (close, picked.map(|index| presets.swap_remove(index)))
        });

        let should_close = modal.should_close();
        let (close, picked) = modal.inner;
        if should_close || close || picked.is_some() {
            self.open = false;
        }
        picked
    }
}

/// A titled drawing that acts as one button. Returns whether it was clicked.
fn tile(
    ui: &mut Ui,
    width: f32,
    title: &str,
    is_current: bool,
    draw: impl FnOnce(&Ui, Rect),
) -> bool {
    let size = vec2(width, TITLE_HEIGHT + DRAWING_HEIGHT);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, true, is_current, title)
    });
    if !ui.is_rect_visible(rect) {
        return response.clicked();
    }
    let palette = Palette::of_ui(ui);
    let (title_rect, drawing) = rect.split_top_bottom_at_y(rect.top() + TITLE_HEIGHT);
    ui.painter().rect_filled(rect, 6.0, palette.surface);
    ui.painter().text(
        title_rect.center(),
        Align2::CENTER_CENTER,
        title,
        FontId::proportional(13.0),
        ui.visuals().strong_text_color(),
    );
    draw(&ui.new_child(UiBuilder::new().max_rect(drawing)), drawing);
    let outline = if is_current || response.hovered() || response.has_focus() {
        Stroke::new(if is_current { 2.0 } else { 1.0 }, ui.visuals().selection.stroke.color)
    } else {
        Stroke::new(1.0, palette.border)
    };
    ui.painter().rect_stroke(rect, 6.0, outline, StrokeKind::Inside);
    response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}
