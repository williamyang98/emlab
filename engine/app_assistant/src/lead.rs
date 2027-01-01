//! Shows a [`Guide`] to the user: a ring around the control of the step, and a card with what to do.

use std::time::Duration;

use egui::{
    Align, Context, FullOutput, Label, Layout, RawInput, Rect, Response, RichText, Ui, Vec2,
    accesskit::{Action, NodeId},
};
use visualiser_ui::ui::{Palette, Tone, filled_button, icon_text, icons, tone_label, tone_text};

use crate::{
    card::{card_title, show_card},
    controls::{act_on, response},
    guide::{End, Guide, Hands},
    ring::draw_ring,
    seen::Seen,
};

/// How long the card says that all is done.
const DONE_SHOWN_S: f64 = 4.0;
/// The whole page is read for it, so not in every frame.
const LOOK_EVERY_S: f64 = 0.1;

/// The guide that the user is on, or was last.
#[derive(Default)]
pub(crate) struct Lead {
    guide: Option<Guide>,
    /// The name of the agent, or empty.
    who: String,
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
    /// The card and the control of the step, as they are on the screen.
    shown: Vec<Rect>,
}

impl Lead {
    pub fn start(&mut self, guide: Guide, who: &str) {
        *self = Self {
            guide: Some(guide),
            who: who.to_owned(),
            number: self.number + 1,
            card_size: self.card_size,
            ..Self::default()
        };
    }

    /// Something else takes its place.
    pub fn clear(&mut self) {
        (self.guide, self.number) = (None, self.number + 1);
    }

    /// Whether the user is on it.
    pub fn is_busy(&self) -> bool {
        self.guide.as_ref().is_some_and(|guide| guide.end().is_none())
    }

    /// What nothing else should cover. Empty if the user isn't on a guide.
    pub fn shown(&self) -> &[Rect] {
        &self.shown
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

impl egui::Plugin for Lead {
    fn debug_name(&self) -> &'static str {
        "assistant_guide"
    }

    fn input_hook(&mut self, _: &Context, input: &mut RawInput) {
        if let Some(node) = self.scroll_to.take() {
            input
                .events
                .push(act_on(node, Action::ScrollIntoView, None));
        }
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        self.shown.clear();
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
        self.shown.extend(shown);
        let card = show_card(&ctx, id, tone, &mut self.card_size, &self.shown, |ui| {
            card_ui(ui, guide, &self.who, tone, now_s, is_hidden)
        });
        self.shown.push(card.response.rect);
        if card.inner {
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
        let Some(page) = Seen::in_frame(ctx, output) else {
            return;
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

/// Draws what is in the card, and returns whether the user wants to see the control.
fn card_ui(ui: &mut Ui, guide: &mut Guide, who: &str, tone: Tone, now_s: f64, is_hidden: bool) -> bool {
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
    card_title(ui, tone, icon_text(icons::ICON_INFO, title), who);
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
