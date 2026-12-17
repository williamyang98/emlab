//! Workbench chrome: underlined tabs, cards with section headers and segmented toolbar groups.
//!
//! Colours come from the [`Palette`], so every piece follows the light/dark mode.

use egui::{
    Color32, CornerRadius, Frame, InnerResponse, Margin, Rect, Response, RichText, Role, Sense,
    Shape, Stroke, TextStyle, TextWrapMode, Ui, WidgetInfo, WidgetText, pos2, vec2,
};

use super::theme::{CARD_GAP, CARD_RADIUS, ITEM_RADIUS, Palette, Tone, WIDGET_RADIUS, with_alpha};

/// Height of the accent line under the selected tab.
const TAB_UNDERLINE: f32 = 3.0;
const TAB_PADDING: egui::Vec2 = vec2(12.0, 7.0);

/// A flat tab: muted text, brighter on hover, and when `selected` in the accent colour over an
/// underline as wide as its title.
pub fn tab(ui: &mut Ui, selected: bool, text: impl Into<WidgetText>) -> Response {
    let galley = text.into().into_galley(
        ui,
        Some(TextWrapMode::Extend),
        f32::INFINITY,
        TextStyle::Button,
    );
    let size = galley.size() + 2.0 * TAB_PADDING;
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let enabled = ui.is_enabled();
    let label = galley.text().to_owned();
    response.widget_info(|| WidgetInfo::selected(Role::Tab, enabled, selected, &label));

    if ui.is_rect_visible(rect) {
        let pal = Palette::of_ui(ui);
        let painter = ui.painter();
        if response.hovered() && !selected {
            let radius = CornerRadius {
                nw: WIDGET_RADIUS,
                ne: WIDGET_RADIUS,
                sw: 0,
                se: 0,
            };
            painter.rect_filled(rect, radius, with_alpha(pal.text, 16));
        }
        let color = if selected {
            pal.accent
        } else if response.hovered() {
            pal.text
        } else {
            pal.text_muted
        };
        painter.galley(rect.min + TAB_PADDING, galley, color);
        if selected {
            let line = Rect::from_min_max(
                pos2(rect.left() + TAB_PADDING.x, rect.bottom() - TAB_UNDERLINE),
                pos2(rect.right() - TAB_PADDING.x, rect.bottom()),
            );
            let radius = CornerRadius { nw: 3, ne: 3, sw: 0, se: 0 };
            painter.rect_filled(line, radius, pal.accent);
        }
    }
    response
}

/// A row of [`tab`]s over a hairline that spans the whole width, so the selected tab's
/// underline sits on it.
pub fn tab_bar<R>(ui: &mut Ui, add_tabs: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
    // Reserve the hairline's place first so it paints under the tabs' underlines.
    let hairline = ui.painter().add(Shape::Noop);
    let inner = ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        add_tabs(ui)
    });
    let pal = Palette::of_ui(ui);
    let y = inner.response.rect.bottom() - 0.5;
    ui.painter().set(
        hairline,
        Shape::hline(ui.max_rect().x_range(), y, Stroke::new(1.0, pal.border)),
    );
    ui.add_space(4.0);
    inner
}

/// A row of [`tab`]s on the left and auxiliary controls on the right, over a full-width hairline.
/// Reserves space for the right side first so it never overlaps the tabs or a scrollable strip.
pub fn tab_bar_sides(
    ui: &mut Ui,
    add_left: impl FnOnce(&mut Ui),
    add_right: impl FnOnce(&mut Ui),
) {
    let hairline = ui.painter().add(Shape::Noop);
    let (left_bottom, right_bottom) = egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            add_left(ui);
            ui.min_rect().bottom()
        },
        |ui| {
            add_right(ui);
            ui.min_rect().bottom()
        },
    );
    let pal = Palette::of_ui(ui);
    let y = left_bottom.max(right_bottom) - 0.5;
    ui.painter().set(
        hairline,
        Shape::hline(ui.max_rect().x_range(), y, Stroke::new(1.0, pal.border)),
    );
    ui.add_space(4.0);
}

/// The title of a card, or of a group of controls.
pub fn section_header(ui: &mut Ui, text: &str) -> Response {
    let pal = Palette::of_ui(ui);
    ui.label(RichText::new(text).size(15.0).color(pal.text_strong))
}

/// A raised, outlined panel holding one group of controls, under an optional [`section_header`].
/// It fills the available width so cards in a column line up, and leaves [`CARD_GAP`] below it.
pub fn card<R>(
    ui: &mut Ui,
    title: Option<&str>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<R> {
    let pal = Palette::of_ui(ui);
    let inner = Frame::new()
        .fill(pal.window)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CARD_RADIUS)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if let Some(title) = title {
                section_header(ui, title);
                ui.add_space(4.0);
            }
            add_contents(ui)
        });
    // egui adds the rest before the next widget
    ui.add_space((CARD_GAP - ui.spacing().item_spacing.y).max(0.0));
    inner
}

/// Controls joined into one segmented strip: a shared outline, flat buttons that only fill on
/// hover, and the selection colour on the chosen segment.
pub fn toolbar_group<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
    let pal = Palette::of_ui(ui);
    Frame::new()
        .stroke(Stroke::new(1.0, pal.outline))
        .corner_radius(WIDGET_RADIUS + 2)
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            let widgets = &mut ui.visuals_mut().widgets;
            widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
            widgets.inactive.bg_fill = Color32::TRANSPARENT;
            ui.horizontal(add_contents).inner
        })
}

/// A small label for one fact in a status line, such as the grid size.
pub fn chip(ui: &mut Ui, text: impl Into<WidgetText>) -> Response {
    let pal = Palette::of_ui(ui);
    Frame::new()
        .fill(pal.stripe)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(ITEM_RADIUS)
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| ui.label(text))
        .inner
}

/// A [`chip`] filled with the colour of `tone`, for a status.
pub fn tone_chip(ui: &mut Ui, tone: Tone, text: impl Into<String>) -> Response {
    Frame::new()
        .fill(tone.container(ui.visuals().dark_mode))
        .corner_radius(ITEM_RADIUS)
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| ui.label(super::theme::tone_text(ui, tone, text)))
        .inner
}

/// The background of one row in a list whose rows can be selected, such as the layers.
pub fn list_row(ui: &Ui, is_selected: bool) -> Frame {
    let pal = Palette::of_ui(ui);
    Frame::new()
        .fill(if is_selected { pal.selection } else { pal.stripe })
        .corner_radius(ITEM_RADIUS)
        .inner_margin(Margin::symmetric(6, 4))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(mut draw: impl FnMut(&mut Ui)) {
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx);
        for _ in 0..2 {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| draw(ui));
            out.textures_delta.clear();
        }
    }

    #[test]
    fn a_tab_is_at_least_as_wide_as_its_title() {
        run(|ui| {
            let plain = ui.label("Geometry").rect.width();
            let tab = tab(ui, true, "Geometry").rect.width();
            assert!(tab >= plain + 2.0 * TAB_PADDING.x - 0.5);
        });
    }

    #[test]
    fn cards_have_the_same_gap_beside_and_below_them() {
        run(|ui| {
            let first = card(ui, None, |ui| ui.label("x")).response.rect;
            let second = card(ui, None, |ui| ui.label("x")).response.rect;
            assert_eq!(second.top() - first.bottom(), CARD_GAP);
            assert_eq!(ui.spacing().item_spacing.x, CARD_GAP);
        });
    }

    #[test]
    fn a_card_spans_the_available_width() {
        run(|ui| {
            let width = ui.available_width();
            let card = card(ui, Some("Setup"), |ui| ui.label("x")).response;
            assert!((card.rect.width() - width).abs() < 1.0);
        });
    }
}
