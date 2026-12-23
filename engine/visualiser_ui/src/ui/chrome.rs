//! Workbench chrome: underlined tabs, titles and segmented toolbar groups.
//!
//! Colours come from the [`Palette`], so every piece follows the light/dark mode.

use egui::{
    Color32, CornerRadius, Frame, InnerResponse, Margin, Rect, Response, RichText, Role, Sense,
    Shape, Stroke, TextStyle, TextWrapMode, Ui, WidgetInfo, WidgetText, pos2, vec2,
};

use super::theme::{AREA_PADDING, ITEM_RADIUS, Palette, Tone, WIDGET_RADIUS, with_alpha};

/// Height of the accent line under the selected tab.
const TAB_UNDERLINE: f32 = 3.0;
const TAB_PADDING: egui::Vec2 = vec2(12.0, 7.0);
/// Height of a tab with one line of text.
const TAB_HEIGHT: f32 = 30.0;

/// A flat tab: muted text, brighter on hover, and when `selected` in the accent colour over an
/// underline as wide as its title.
pub fn tab(ui: &mut Ui, selected: bool, text: impl Into<WidgetText>) -> Response {
    tab_of_height(ui, selected, text, 0.0)
}

/// A [`tab`] that is at least `min_height` high.
pub(super) fn tab_of_height(
    ui: &mut Ui,
    selected: bool,
    text: impl Into<WidgetText>,
    min_height: f32,
) -> Response {
    let galley = text.into().into_galley(
        ui,
        Some(TextWrapMode::Extend),
        f32::INFINITY,
        TextStyle::Button,
    );
    let mut size = galley.size() + 2.0 * TAB_PADDING;
    size.y = size.y.max(min_height);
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
        let text_pos = pos2(rect.left() + TAB_PADDING.x, rect.center().y - galley.size().y / 2.0);
        painter.galley(text_pos, galley, color);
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
fn tab_row<R>(ui: &mut Ui, add_tabs: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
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
    inner
}

/// A row of [`tab`]s from edge to edge, for an area without padding. What is below touches it.
pub fn page_tabs(ui: &mut Ui, add_tabs: impl FnOnce(&mut Ui)) {
    let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
    tab_row(ui, |ui| {
        ui.add_space(f32::from(AREA_PADDING));
        add_tabs(ui);
    });
    ui.spacing_mut().item_spacing.y = spacing;
}

/// [`page_tabs`] with auxiliary controls at the right.
pub fn page_tabs_sides(
    ui: &mut Ui,
    add_left: impl FnOnce(&mut Ui),
    add_right: impl FnOnce(&mut Ui),
) {
    let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
    let padding = f32::from(AREA_PADDING);
    tab_row_sides(
        ui,
        |ui| {
            ui.add_space(padding);
            add_left(ui);
        },
        |ui| {
            ui.add_space(padding);
            add_right(ui);
        },
    );
    ui.spacing_mut().item_spacing.y = spacing;
}

/// A row of [`tab`]s on the left and auxiliary controls on the right, over a full-width hairline.
/// Reserves space for the right side first so it never overlaps the tabs or a scrollable strip.
pub(super) fn tab_row_sides(
    ui: &mut Ui,
    add_left: impl FnOnce(&mut Ui),
    add_right: impl FnOnce(&mut Ui),
) {
    let hairline = ui.painter().add(Shape::Noop);
    let (left_bottom, right_bottom) = egui::Sides::new().height(TAB_HEIGHT).shrink_left().show(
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
}

/// The title of a panel.
pub fn section_header(ui: &mut Ui, text: &str) -> Response {
    let pal = Palette::of_ui(ui);
    ui.label(RichText::new(text).size(15.0).color(pal.text_strong))
}

/// A [`section_header`] with actions or a status at its right, which are laid out from the right.
pub(super) fn section_header_row<R>(
    ui: &mut Ui,
    title: &str,
    add_actions: impl FnOnce(&mut Ui) -> R,
) -> R {
    egui::Sides::new()
        .shrink_left()
        .truncate()
        .show(ui, |ui| section_header(ui, title), add_actions)
        .1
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
}
