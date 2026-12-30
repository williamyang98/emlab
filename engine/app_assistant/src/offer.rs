//! Shows a [`Proposal`] to the user, and applies or takes back what they decide.

use std::time::Duration;

use egui::{
    Align, Button, Context, Event, FullOutput, Grid, Label, Layout, RawInput, RichText, ScrollArea,
    Ui, Vec2,
    accesskit::{Action, ActionData, ActionRequest, NodeId, TreeId},
};
use visualiser_ui::{
    kept_state::{Copies, put_back, take_copies, want_copies},
    ui::{Palette, Tone, filled_button, icon_text, icons, tone_label, tone_text},
};

use crate::{
    card::{response, show_card},
    outline::Outline,
    proposal::{Act, Phase, Proposal},
    ring::draw_ring,
    seen::{Seen, Solvers},
};

/// How often the card is brought up to date while the user decides.
const LOOK_EVERY_S: f64 = 0.1;
/// How long the card says that all is as before.
const UNDONE_SHOWN_S: f64 = 4.0;

/// The proposal that the user has, or had last.
#[derive(Default)]
pub(crate) struct Offer {
    proposal: Option<Proposal>,
    /// Counts the proposals, as a new one takes the place of the old one.
    number: u64,
    /// What the model knows of it.
    told: Option<Phase>,
    is_closed: bool,
    copies: Copies,
    is_copying: bool,
    act: Option<Act>,
    looked_at_s: f64,
    changed_at_s: f64,
    card_size: Vec2,
}

impl Offer {
    pub fn start(&mut self, proposal: Proposal) {
        self.clear();
        self.proposal = Some(proposal);
    }

    /// Something else takes its place.
    pub fn clear(&mut self) {
        *self = Self {
            number: self.number + 1,
            card_size: self.card_size,
            ..Self::default()
        };
    }

    /// The proposal with its number, and whether the user is done with it. `None` once the model knows how it ended.
    pub fn untold(&self) -> Option<(u64, &Proposal, bool)> {
        let proposal = self.proposal.as_ref()?;
        let phase = proposal.phase();
        let is_over = !proposal.is_at_work() && phase != Phase::Asked;
        (!is_over || self.told != Some(phase)).then_some((self.number, proposal, is_over))
    }

    /// The model knows that the proposal got to `phase`.
    pub fn tell(&mut self, phase: Phase) {
        self.told = Some(phase);
    }
}

impl egui::Plugin for Offer {
    fn debug_name(&self) -> &'static str {
        "assistant_proposal"
    }

    fn input_hook(&mut self, _: &Context, input: &mut RawInput) {
        let (action, target_node, data) = match self.act.take() {
            None => return,
            Some(Act::Click(node)) => (Action::Click, node, None),
            Some(Act::SetNumber(node, number)) => {
                let data = ActionData::NumericValue(number);
                (Action::SetValue, node, Some(data))
            }
            Some(Act::SetText(node, text)) => {
                let data = ActionData::Value(text.into());
                (Action::SetValue, node, Some(data))
            }
            Some(Act::Copy | Act::PutBack) => unreachable!("they are no input"),
        };
        let target_tree = TreeId::ROOT;
        let request = ActionRequest {
            action,
            target_tree,
            target_node,
            data,
        };
        input.events.push(Event::AccessKitActionRequest(request));
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        let Some(proposal) = self.proposal.as_mut().filter(|_| !self.is_closed) else {
            return;
        };
        let now_s = ui.input(|i| i.time);
        let phase = proposal.phase();
        let is_all_back = phase == Phase::Undone && proposal.problem().is_none();
        if phase == Phase::Dismissed || (is_all_back && now_s - self.changed_at_s > UNDONE_SHOWN_S)
        {
            self.is_closed = true;
            return;
        }
        let ctx = ui.ctx().clone();
        let tone = match (phase, proposal.problem()) {
            (_, Some(_)) => Tone::Warn,
            (Phase::Applied | Phase::Undone, None) => Tone::Pass,
            _ => Tone::Active,
        };
        let shown = show_card(
            &ctx,
            "assistant_proposal_card",
            tone,
            &mut self.card_size,
            None,
            |ui| card_ui(ui, proposal, tone),
        );
        if let Some(control) = shown.hovered.and_then(|node| response(&ctx, node))
            && control.interact_rect.is_positive()
        {
            draw_ring(ui, control.interact_rect, f64::INFINITY);
        }
        self.is_closed |= shown.is_closed;
        if proposal.phase() != phase {
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(Duration::from_secs_f64(LOOK_EVERY_S));
        }
    }

    fn output_hook(&mut self, ctx: &Context, output: &mut FullOutput) {
        let Some(proposal) = &mut self.proposal else {
            return;
        };
        if self.is_copying {
            self.copies = take_copies(ctx);
            self.is_copying = false;
        }
        let now_s = ctx.input(|i| i.time);
        let is_asked = proposal.phase() == Phase::Asked;
        let is_early = now_s - self.looked_at_s < LOOK_EVERY_S;
        if !proposal.is_at_work() && (!is_asked || is_early) {
            return;
        }
        let Some(update) = &output.platform_output.accesskit_update else {
            return;
        };
        self.looked_at_s = now_s;
        let page = Seen {
            page: Outline::new(update),
            solvers: ctx
                .with_plugin(|solvers: &mut Solvers| solvers.0.clone())
                .unwrap_or_default(),
            ..Seen::default()
        };
        match proposal.follow(&page, now_s) {
            Some(Act::Copy) => {
                want_copies(ctx);
                self.is_copying = true;
            }
            Some(Act::PutBack) => put_back(ctx, std::mem::take(&mut self.copies)),
            act => self.act = act,
        }
        if proposal.is_at_work() {
            ctx.request_repaint();
        }
        self.changed_at_s = now_s;
    }
}

#[derive(Default)]
struct Shown {
    /// The control of the row that the mouse is on.
    hovered: Option<NodeId>,
    is_closed: bool,
}

fn card_ui(ui: &mut Ui, proposal: &mut Proposal, tone: Tone) -> Shown {
    let pal = Palette::of_ui(ui);
    let mut shown = Shown::default();
    let phase = proposal.phase();
    let (icon, title) = match (phase, proposal.problem()) {
        (Phase::Asked, _) => (icons::ICON_INFO, "Suggested changes"),
        (Phase::Applying, _) => (icons::ICON_INFO, "Applying…"),
        (Phase::Undoing, _) => (icons::ICON_INFO, "Undoing…"),
        (Phase::Applied, None) => (icons::ICON_CHECK_CIRCLE, "Changes are applied"),
        (Phase::Applied, Some(_)) => (icons::ICON_WARNING, "Not all changes are applied"),
        (_, None) => (icons::ICON_CHECK_CIRCLE, "All is as before"),
        (_, Some(_)) => (icons::ICON_WARNING, "Not all is as before"),
    };
    tone_label(ui, tone, icon_text(icon, title));
    if let Some(problem) = proposal.problem() {
        let problem = tone_text(ui, Tone::Warn, problem);
        ui.add(Label::new(problem).wrap());
    }
    if phase == Phase::Asked {
        if !proposal.say.is_empty() {
            ui.add(Label::new(RichText::new(&proposal.say).color(pal.text)).wrap());
        }
        ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
            Grid::new("assistant_changes")
                .num_columns(4)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    for row in proposal.rows() {
                        let name = ui.label(&row.control);
                        match &row.value {
                            Some(value) => {
                                ui.weak(if row.node.is_some() {
                                    &row.now
                                } else {
                                    "not there yet"
                                });
                                ui.weak("→");
                                ui.strong(value);
                            }
                            None => {
                                ui.weak("");
                                ui.weak("→");
                                ui.strong("press");
                            }
                        }
                        if name.hovered() {
                            shown.hovered = row.node;
                        }
                        ui.end_row();
                    }
                });
        });
    }
    ui.horizontal(|ui| match phase {
        Phase::Asked => {
            if ui.add(filled_button("Apply")).clicked() {
                proposal.apply(None);
            }
            if let Some(solver) = proposal.run()
                && ui.button(format!("Apply and run {solver}")).clicked()
            {
                proposal.apply(Some(solver));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button("Dismiss")
                    .on_hover_text("Changes nothing")
                    .clicked()
                {
                    proposal.dismiss();
                }
            });
        }
        Phase::Applied => {
            let hover = "Goes back to how it was before Apply, also what you changed since";
            if ui.add(Button::new("Undo")).on_hover_text(hover).clicked() {
                proposal.undo();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                shown.is_closed = ui
                    .button("Close")
                    .on_hover_text("Keeps the changes")
                    .clicked();
            });
        }
        Phase::Undone => shown.is_closed = ui.button("Close").clicked(),
        Phase::Applying | Phase::Undoing | Phase::Dismissed => {}
    });
    shown
}
