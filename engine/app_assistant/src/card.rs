//! Shows a [`Guide`] to the user: a ring around the control of the step, and a card with what to do.

use std::time::Duration;

use egui::{
    Align, Align2, Area, Context, Event, Frame, FullOutput, Id, Label, Layout, Margin, Order,
    RawInput, Rect, Response, RichText, Stroke, Ui, Vec2,
    accesskit::{Action, ActionRequest, NodeId, Role, TreeId},
    vec2,
};
use visualiser_ui::ui::{Palette, Tone, filled_button, icon_text, icons, tone_label, tone_text};

use crate::{
    guide::{End, Guide, Hands},
    outline::{CARD, Outline},
    ring::draw_ring,
    seen::{Seen, Solvers},
};

const WIDTH: f32 = 420.0;
/// Above the status bar that some pages have, and below the tabs.
const MARGIN: f32 = 48.0;
/// How long the card says that all is done.
const DONE_SHOWN_S: f64 = 4.0;
/// The whole page is read for it, so not in every frame.
const LOOK_EVERY_S: f64 = 0.1;

/// The guide that the user is on, or was last.
#[derive(Default)]
pub(crate) struct Lead {
    guide: Option<Guide>,
    /// Counts the guides, as a new one takes the place of the old one.
    number: u64,
    /// The model knows how it ended.
    is_told: bool,
    /// The model knows that this step can't go on.
    is_trouble_told: bool,
    has_pressed: bool,
    looked_at_s: f64,
    /// The step and control that the ring is around, and since when.
    ring: Option<(usize, NodeId, f64)>,
    scroll_to: Option<NodeId>,
    card_size: Vec2,
}

impl Lead {
    pub fn start(&mut self, guide: Guide) {
        *self = Self {
            guide: Some(guide),
            number: self.number + 1,
            card_size: self.card_size,
            ..Self::default()
        };
    }

    /// Something else takes its place.
    pub fn clear(&mut self) {
        (self.guide, self.number) = (None, self.number + 1);
    }

    /// The guide with its number, until the model knows how it ended.
    pub fn untold(&self) -> Option<(u64, &Guide)> {
        let guide = self.guide.as_ref().filter(|_| !self.is_told)?;
        Some((self.number, guide))
    }

    /// Whether the user can't go on, and the model doesn't know yet.
    pub fn has_news_of_trouble(&self, now_s: f64) -> bool {
        let guide = self.guide.as_ref();
        !self.is_trouble_told && guide.is_some_and(|guide| guide.trouble(now_s).is_some())
    }

    /// The model was told where the user is, which is news no more if that was the end.
    pub fn tell(&mut self) {
        self.is_trouble_told = true;
        self.is_told = self
            .guide
            .as_ref()
            .is_some_and(|guide| guide.end().is_some());
    }
}

/// The control of `node` as egui knows it, if it was drawn.
pub(crate) fn response(ctx: &Context, node: NodeId) -> Option<Response> {
    let id = ctx.viewport(|viewport| {
        let mut layers = viewport.this_pass.widgets.layers();
        layers.find_map(|(_, widgets)| {
            let mut ids = widgets.iter().map(|widget| widget.id);
            ids.find(|id| id.accesskit_id() == node)
        })
    })?;
    ctx.read_response(id)
}

impl egui::Plugin for Lead {
    fn debug_name(&self) -> &'static str {
        "assistant_guide"
    }

    fn input_hook(&mut self, _: &Context, input: &mut RawInput) {
        if let Some(target_node) = self.scroll_to.take() {
            input
                .events
                .push(Event::AccessKitActionRequest(ActionRequest {
                    action: Action::ScrollIntoView,
                    target_tree: TreeId::ROOT,
                    target_node,
                    data: None,
                }));
        }
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        let Some(guide) = &mut self.guide else {
            return;
        };
        let now_s = ui.input(|i| i.time);
        match guide.end() {
            Some((End::Stopped, _)) => return,
            Some((End::Done, at_s)) if now_s - at_s > DONE_SHOWN_S => return,
            _ => {}
        }
        let ctx = ui.ctx().clone();
        let control = guide.node().and_then(|node| response(&ctx, node));
        self.has_pressed |= control.as_ref().is_some_and(Response::clicked);
        // Only the part that isn't scrolled away
        let shown = control.as_ref().map(|control| control.interact_rect);
        let shown = shown.filter(|rect| rect.is_positive());
        let age_s = self
            .ring
            .map_or(f64::INFINITY, |(_, _, since_s)| now_s - since_s);
        if let Some(rect) = shown {
            draw_ring(ui, rect, age_s);
        }

        let is_hidden = control.is_some() && shown.is_none();
        let tone = if guide.end().is_some() {
            Tone::Pass
        } else {
            Tone::Active
        };
        let id = "assistant_guide_card";
        let wants_to_see = show_card(&ctx, id, tone, &mut self.card_size, shown, |ui| {
            card_ui(ui, guide, tone, now_s, is_hidden)
        });
        if wants_to_see {
            self.scroll_to = guide.node();
        }
        // Whether a step is done also depends on the time
        ctx.request_repaint_after(if age_s < 2.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(LOOK_EVERY_S)
        });
    }

    fn output_hook(&mut self, ctx: &Context, output: &mut FullOutput) {
        let Some(guide) = self.guide.as_mut().filter(|guide| guide.end().is_none()) else {
            return;
        };
        let (now_s, is_mouse_down) = ctx.input(|i| (i.time, i.pointer.any_down()));
        if !self.has_pressed && now_s - self.looked_at_s < LOOK_EVERY_S {
            return;
        }
        let Some(update) = &output.platform_output.accesskit_update else {
            return;
        };
        let page = Seen {
            page: Outline::new(update),
            solvers: ctx
                .with_plugin(|solvers: &mut Solvers| solvers.0.clone())
                .unwrap_or_default(),
            ..Seen::default()
        };
        let has_pressed = std::mem::take(&mut self.has_pressed);
        guide.follow(
            &page,
            Hands {
                is_mouse_down,
                has_pressed,
            },
            now_s,
        );
        self.looked_at_s = now_s;
        self.is_trouble_told &= guide.trouble(now_s).is_some();

        let at = guide.node().map(|node| (guide.step().1, node));
        if at != self.ring.map(|(step, node, _)| (step, node)) {
            self.ring = at.map(|(step, node)| (step, node, now_s));
            self.scroll_to = guide.node();
        }
    }
}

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

/// Draws what is in the card, and returns whether the user wants to see the control.
fn card_ui(ui: &mut Ui, guide: &mut Guide, tone: Tone, now_s: f64, is_hidden: bool) -> bool {
    let pal = Palette::of_ui(ui);
    let is_over = guide.end().is_some();
    let (step, number, count) = guide.step();
    let (say, value) = (step.say.clone(), step.value.clone());
    let mut wants_to_see = false;
    if is_over {
        tone_label(
            ui,
            tone,
            icon_text(icons::ICON_CHECK_CIRCLE, "All steps are done"),
        );
        return false;
    }
    let title = format!("Step {number} of {count}");
    tone_label(ui, tone, icon_text(icons::ICON_INFO, title));
    ui.add(Label::new(RichText::new(say).color(pal.text)).wrap());
    let mut note = guide.note().to_owned();
    if let (Some(value), Some(_), false) = (&value, guide.node(), guide.is_met()) {
        note += &format!(". It should be {value}");
    }
    if !note.is_empty() {
        let tone = if guide.is_met() {
            Tone::Pass
        } else if guide.is_running() {
            Tone::Active
        } else if guide.is_wrong() || guide.trouble(now_s).is_some() {
            Tone::Warn
        } else {
            Tone::Neutral
        };
        let note = tone_text(ui, tone, note);
        ui.add(Label::new(note).wrap());
    }
    ui.horizontal(|ui| {
        if ui
            .add_enabled(number > 1, egui::Button::new("Back"))
            .clicked()
        {
            guide.back();
        }
        if guide.is_met() {
            if ui.add(filled_button("Next")).clicked() {
                guide.next(now_s);
            }
        } else if ui.button("Skip").clicked() {
            guide.next(now_s);
        }
        if is_hidden {
            wants_to_see = ui
                .button("Show")
                .on_hover_text("Scrolls back to it")
                .clicked();
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Stop").on_hover_text("Ends the guide").clicked() {
                guide.stop(now_s);
            }
        });
    });
    wants_to_see
}
