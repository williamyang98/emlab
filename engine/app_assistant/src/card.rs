//! The card that a guide or a proposal shows to the user.

use egui::{
    Align2, Area, Context, Frame, Id, Margin, Order, Rect, Stroke, Ui, Vec2, accesskit::Role, vec2,
};
use visualiser_ui::ui::{Palette, Tone};

use crate::outline::CARD;

const WIDTH: f32 = 420.0;
/// Above the status bar that some pages have, and below the tabs.
const MARGIN: f32 = 48.0;

/// Shows a card at the bottom of the window, or at the top if it would cover `avoid` there. `size` is that of the card
/// in the last frame.
pub(crate) fn show_card<R>(
    ctx: &Context,
    id: &'static str,
    tone: Tone,
    size: &mut Vec2,
    avoid: Option<Rect>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    let window = ctx.content_rect();
    let at_bottom = Align2::CENTER_BOTTOM
        .align_size_within_rect(*size, window)
        .translate(vec2(0.0, -MARGIN));
    let is_covered = avoid.is_some_and(|rect| rect.expand(12.0).intersects(at_bottom));
    let (side, offset) = if is_covered {
        (Align2::CENTER_TOP, MARGIN)
    } else {
        (Align2::CENTER_BOTTOM, -MARGIN)
    };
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
    card.inner
}
