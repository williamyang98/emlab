//! The card that a guide or a proposal shows to the user.

use egui::{
    Align, Align2, Area, Context, Frame, Id, InnerResponse, Layout, Margin, Order, Rect, Stroke, Ui, Vec2,
    accesskit::Role, vec2,
};
use visualiser_ui::ui::{Palette, Tone, tone_label};

use crate::outline::CARD;

const WIDTH: f32 = 420.0;
/// Above the status bar that some pages have, and below the tabs.
const MARGIN: f32 = 48.0;

/// Shows a card at the bottom of the window. If it would cover one of `avoid` there, it is at the top, or else below one
/// of them. `size` is that of the card in the last frame.
pub(crate) fn show_card<R>(
    ctx: &Context,
    id: &'static str,
    tone: Tone,
    size: &mut Vec2,
    avoid: &[Rect],
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<R> {
    let window = ctx.content_rect();
    let is_free = |(side, offset): &(Align2, f32)| {
        let place = side.align_size_within_rect(*size, window);
        let place = place.translate(vec2(0.0, *offset));
        !avoid.iter().any(|rect| rect.expand(12.0).intersects(place))
    };
    let (bottom, top) = (
        (Align2::CENTER_BOTTOM, -MARGIN),
        (Align2::CENTER_TOP, MARGIN),
    );
    let below = avoid
        .iter()
        .map(|rect| (Align2::CENTER_TOP, rect.bottom() + 13.0 - window.top()));
    // What has to be avoided can be all over the window
    let (side, offset) = [bottom, top]
        .into_iter()
        .chain(below)
        .find(is_free)
        .unwrap_or(top);
    let card = Area::new(Id::unique(id))
        .order(Order::Foreground)
        .anchor(side, vec2(0.0, offset))
        .role(Role::Note)
        .accessible_name(CARD)
        .show(ctx, |ui| {
            Frame::popup(ui.style())
                .fill(Palette::of_ui(ui).window)
                .stroke(Stroke::new(1.0, tone.in_ui(ui)))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(WIDTH.min(window.width() - 64.0));
                    ui.spacing_mut().item_spacing.y = 6.0;
                    add_contents(ui)
                })
                .inner
        });
    *size = card.response.rect.size();
    card
}

/// The first line of a card, with the name of the agent at the right, if it has one.
pub(crate) fn card_title(ui: &mut Ui, tone: Tone, title: String, who: &str) {
    ui.horizontal(|ui| {
        tone_label(ui, tone, title);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(egui::Label::new(egui::RichText::new(who).weak()).truncate());
        });
    });
}
