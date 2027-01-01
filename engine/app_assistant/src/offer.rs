//! Shows a [`Proposal`] to the user, and applies or takes back what they decide. They can let the model apply the next
//! ones without asking, see [`Auto`].
//!
//! @design(assistant#using-it)

use std::time::Duration;

use egui::{
    Align, Button, Context, FullOutput, Grid, Label, Layout, RawInput, Rect, RichText, ScrollArea,
    Ui, Vec2,
    accesskit::{Action, ActionData, NodeId},
};
use visualiser_ui::{
    kept_state::{Copies, put_back, take_copies, want_copies},
    ui::{Palette, Tone, checkbox, filled_button, icon_text, icons, tone_label, tone_text},
};

use crate::{
    card::{card_title, show_card},
    controls::{act_on, response},
    lead::Lead,
    outline::Outline,
    proposal::{Act, Change, Phase, Proposal, is_setting},
    ring::draw_ring,
    seen::Seen,
};

/// How often the card is brought up to date while the user decides.
const LOOK_EVERY_S: f64 = 0.1;
/// How long the card says that all is as before.
const UNDONE_SHOWN_S: f64 = 4.0;
/// How long the card lists what was applied without asking. After that, only the buttons stay.
const LISTED_S: f64 = 15.0;

/// Whether the model may apply without asking, on the tab where the user allowed it. Only they can, on the card, and
/// not for longer than the app runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Auto {
    #[default]
    Off,
    On,
    /// The user pressed Stop.
    Stopped,
    /// The user changed something themselves. Both would work against each other.
    Overruled,
}

/// What became of a proposal, for the model.
#[derive(Clone)]
pub(crate) struct News {
    /// Of the proposal.
    pub number: u64,
    pub text: String,
    /// Whether the user is done with it.
    pub is_over: bool,
    /// Whether it changes the page in this moment.
    pub is_at_work: bool,
    phase: Phase,
    /// Settings that changed with those of the proposal.
    pub follows: Vec<String>,
}

/// The proposal that the user has, or had last.
#[derive(Default)]
pub(crate) struct Offer {
    proposal: Option<Proposal>,
    /// The name of the agent, or empty.
    who: String,
    /// Counts the proposals, as a new one takes the place of the old one.
    number: u64,
    /// What the model knows of it.
    told: Option<Phase>,
    is_closed: bool,
    auto: Auto,
    /// The last one that was applied since the user allowed it. Its Undo takes back all of them.
    chain: Option<Proposal>,
    /// The user ticked that the next ones are applied without asking.
    is_ticked: bool,
    /// Whether they can. Only if Undo is exact.
    can_be_auto: bool,
    /// The model doesn't know that the user decides again.
    is_end_untold: bool,
    /// What the user changed themselves, which ended it. The model hears it with the next proposal, or it would take it
    /// for something that the proposal did.
    overruled_by: Option<String>,
    /// The page as it was last, to notice what the user changes.
    page_before: Option<Outline>,
    /// It was different in the last look. The next one has to agree: in the frame in which another tab opens, the old one
    /// is still marked as open.
    is_maybe_changed: bool,
    /// Why a proposal was refused that the model may still send again.
    warned: Option<String>,
    copies: Copies,
    is_copying: bool,
    act: Option<Act>,
    looked_at_s: f64,
    changed_at_s: f64,
    card_size: Vec2,
}

impl Offer {
    /// Asks the user about `proposal`, or applies it if they allowed that. `keeps_design` is whether the page can go back
    /// exactly.
    pub fn start(&mut self, mut proposal: Proposal, page: &Seen, keeps_design: bool, who: &str) {
        let before = self.page_before.take().filter(|_| self.is_maybe_changed);
        self.clear();
        self.can_be_auto = keeps_design && !proposal.needs_user(page);
        if let Some(last) = &self.chain {
            proposal.continue_from(last);
        }
        if let Some(before) = before
            && self.auto == Auto::On
            && proposal.is_chained()
        {
            self.overrule(&page.page.changes_of(&before, is_setting));
        }
        if self.auto == Auto::On && self.can_be_auto && proposal.is_chained() {
            proposal.apply_by_itself();
        }
        self.proposal = Some(proposal);
        self.who = who.to_owned();
    }

    /// Refuses once to put back what only followed from the last proposal.
    pub fn check(&mut self, changes: &[Change], page: &Outline) -> Result<(), String> {
        let last = self.proposal.as_ref();
        let why = last.and_then(|last| last.is_put_back_by(changes, page));
        if why == self.warned {
            return Ok(());
        }
        self.warned.clone_from(&why);
        why.map_or(Ok(()), Err)
    }

    /// Something else takes its place. What was applied without asking can still be taken back.
    pub fn clear(&mut self) {
        let mut cleared = Self {
            number: self.number + 1,
            card_size: self.card_size,
            who: std::mem::take(&mut self.who),
            overruled_by: self.overruled_by.take(),
            ..Self::default()
        };
        if self.auto != Auto::Off {
            cleared.auto = self.auto;
            cleared.chain = self.chain.take();
            cleared.copies = std::mem::take(&mut self.copies);
        }
        *self = cleared;
    }

    /// Whether the user has to decide, or lets the model go on by itself.
    pub fn is_busy(&self) -> bool {
        let is_open = |proposal: &Proposal| proposal.is_at_work() || proposal.phase() == Phase::Asked;
        self.auto == Auto::On || self.proposal.as_ref().is_some_and(is_open)
    }

    /// Another agent begins, so nothing goes on from here.
    pub fn forget(&mut self) {
        *self = Self { number: self.number + 1, card_size: self.card_size, ..Self::default() };
    }

    /// The agent is gone. What it applied stays, and can be taken back.
    pub fn withdraw(&mut self) {
        if let Some(proposal) = &mut self.proposal {
            proposal.halt();
        }
        if self.auto == Auto::On {
            self.end_auto(Auto::Stopped);
        }
        if self.proposal.as_ref().is_some_and(|proposal| proposal.phase() == Phase::Asked) {
            self.clear();
        }
    }

    /// The user decides about each proposal again.
    fn end_auto(&mut self, auto: Auto) {
        self.is_end_untold |= self.auto == Auto::On && auto != Auto::Overruled;
        self.auto = auto;
        self.page_before = None;
    }

    /// The user made these changes themselves, so they decide again.
    fn overrule(&mut self, changes: &[String]) {
        if !changes.is_empty() {
            self.overruled_by = Some(changes.join(", "));
            self.end_auto(Auto::Overruled);
        }
    }

    fn undo_all(&mut self) {
        if let Some(mut chain) = self.chain.take() {
            chain.undo();
            (self.proposal, self.told) = (Some(chain), None);
            self.end_auto(Auto::Off);
        }
    }

    /// What the model doesn't know yet. While the user decides, that is always something.
    pub fn untold(&self) -> Option<News> {
        let again = "The user decides about each proposal again";
        let Some(proposal) = &self.proposal else {
            return self.is_end_untold.then(|| News {
                number: self.number,
                text: again.to_owned(),
                is_over: true,
                is_at_work: false,
                phase: Phase::Dismissed,
                follows: Vec::new(),
            });
        };
        let (phase, is_at_work) = (proposal.phase(), proposal.is_at_work());
        let is_over = !is_at_work && phase != Phase::Asked;
        let is_known = is_over && self.told == Some(phase);
        if is_known && !self.is_end_untold {
            return None;
        }
        let mut text = if is_known {
            again.to_owned()
        } else {
            proposal.text()
        };
        if let Some(changes) = self.overruled_by.as_ref().filter(|_| is_over) {
            text += &format!(
                ". Before that, they made changes of their own, so keep these: {changes}. Since then, nothing \
                 is applied without asking"
            );
        }
        if is_over && !is_known && self.is_end_untold {
            text += &format!(". {again}");
        } else if phase == Phase::Applied && self.auto == Auto::On && !proposal.is_by_itself() {
            text += ". They let you go on: what you propose on this tab is now applied without asking, until they press \
                     Stop or change something themselves";
        }
        Some(News {
            number: self.number,
            text,
            is_over,
            is_at_work,
            phase,
            follows: match phase {
                Phase::Applied if !is_known => proposal.follows().to_vec(),
                _ => Vec::new(),
            },
        })
    }

    /// The model knows `news`.
    pub fn tell(&mut self, news: &News) {
        self.told = Some(news.phase);
        self.is_end_untold &= !news.is_over;
        if news.is_over {
            self.overruled_by = None;
        }
    }

    /// The user can change the tab that the model may change. Then they decide again.
    fn watch(&mut self, page: &Seen, is_guided: bool) {
        let before = self.page_before.take();
        let was_maybe_changed = std::mem::take(&mut self.is_maybe_changed);
        // A guide asks them to change something. Another tab can also fill in values by itself when it opens
        let is_there = |chain: &Proposal| chain.is_for(&page.page);
        if is_guided || !self.chain.as_ref().is_some_and(is_there) {
            return;
        }
        let changes_since = |before: &Outline| page.page.changes_of(before, is_setting);
        let changes = before.as_ref().map(changes_since).unwrap_or_default();
        if !changes.is_empty() {
            if was_maybe_changed {
                self.overrule(&changes);
            } else {
                (self.page_before, self.is_maybe_changed) = (before, true);
            }
        } else if !page.is_catching_up() {
            // Otherwise a search may still change a size
            self.page_before = Some(page.page.clone());
        }
    }
}

impl egui::Plugin for Offer {
    fn debug_name(&self) -> &'static str {
        "assistant_proposal"
    }

    fn input_hook(&mut self, _: &Context, input: &mut RawInput) {
        let event = match self.act.take() {
            None => return,
            Some(Act::Click(node)) => act_on(node, Action::Click, None),
            Some(Act::SetNumber(node, number)) => {
                let data = ActionData::NumericValue(number);
                act_on(node, Action::SetValue, Some(data))
            }
            Some(Act::SetText(node, text)) => {
                let data = ActionData::Value(text.into());
                act_on(node, Action::SetValue, Some(data))
            }
            Some(Act::Copy | Act::PutBack) => unreachable!("they are no input"),
        };
        input.events.push(event);
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let guide = |lead: &mut Lead| lead.shown().to_vec();
        let guide: Vec<Rect> = ctx.with_plugin(guide).unwrap_or_default();
        let now_s = ui.input(|i| i.time);
        let phase = self.proposal.as_ref().map(Proposal::phase);
        let problem = self.proposal.as_ref().and_then(Proposal::problem);
        let is_all_back = phase == Some(Phase::Undone) && problem.is_none();
        self.is_closed |= is_all_back && now_s - self.changed_at_s > UNDONE_SHOWN_S;
        let is_read = self.auto != Auto::Off
            && phase == Some(Phase::Applied)
            && problem.is_none()
            && now_s - self.changed_at_s > LISTED_S;
        // The guide has a card of its own
        let has_proposal = !self.is_closed
            && !is_read
            && guide.is_empty()
            && phase.is_some_and(|phase| phase != Phase::Dismissed);
        if !has_proposal && self.auto == Auto::Off {
            return;
        }
        let tone = match (phase, problem) {
            (_, Some(_)) if has_proposal => Tone::Warn,
            (Some(Phase::Applied | Phase::Undone), _) if has_proposal => Tone::Pass,
            _ => Tone::Active,
        };
        let id = "assistant_proposal_card";
        let mut size = self.card_size;
        let shown = show_card(&ctx, id, tone, &mut size, &guide, |ui| {
            let mut shown = Shown::default();
            if has_proposal && let Some(proposal) = &mut self.proposal {
                let ticked = self.can_be_auto.then_some(&mut self.is_ticked);
                shown = card_ui(ui, proposal, &self.who, tone, self.auto, ticked);
            }
            if self.auto != Auto::Off {
                let is_at_work = self.proposal.as_ref().is_some_and(Proposal::is_at_work);
                let place = self.chain.as_ref().or(self.proposal.as_ref());
                let place = place.map(Proposal::place).unwrap_or_default();
                shown.pressed = auto_ui(ui, self.auto, &place, is_at_work, has_proposal);
            }
            shown
        });
        self.card_size = size;
        let shown = shown.inner;
        if let Some(control) = shown.hovered.and_then(|node| response(&ctx, node))
            && control.interact_rect.is_positive()
        {
            draw_ring(ui, control.interact_rect, f64::INFINITY);
        }
        self.is_closed |= shown.is_closed;
        match shown.pressed {
            None => {}
            Some(Pressed::Stop) => {
                if let Some(proposal) = &mut self.proposal {
                    proposal.halt();
                }
                self.end_auto(Auto::Stopped);
            }
            Some(Pressed::UndoAll) => self.undo_all(),
            Some(Pressed::Close) => {
                (self.auto, self.chain, self.is_closed) = (Auto::Off, None, true);
            }
        }
        let new_phase = self.proposal.as_ref().map(Proposal::phase);
        if (phase, new_phase) == (Some(Phase::Asked), Some(Phase::Applying)) {
            let is_chained = self.proposal.as_ref().is_some_and(Proposal::is_chained);
            if !is_chained {
                // On another tab. There is one Undo
                (self.auto, self.chain) = (Auto::Off, None);
            }
            if self.is_ticked {
                self.auto = Auto::On;
            }
        }
        if new_phase != phase || shown.pressed.is_some() {
            ctx.request_repaint();
        } else if has_proposal {
            ctx.request_repaint_after(Duration::from_secs_f64(LOOK_EVERY_S));
        }
    }

    fn output_hook(&mut self, ctx: &Context, output: &mut FullOutput) {
        if self.is_copying {
            self.copies = take_copies(ctx);
            self.is_copying = false;
        }
        let phase = self.proposal.as_ref().map(Proposal::phase);
        let is_at_work = self.proposal.as_ref().is_some_and(Proposal::is_at_work);
        let is_asked = phase == Some(Phase::Asked);
        if !is_at_work && !is_asked && self.auto != Auto::On {
            return;
        }
        let now_s = ctx.input(|i| i.time);
        if !is_at_work && now_s - self.looked_at_s < LOOK_EVERY_S {
            ctx.request_repaint_after(Duration::from_secs_f64(LOOK_EVERY_S));
            return;
        }
        let Some(page) = Seen::in_frame(ctx, output) else {
            return;
        };
        self.looked_at_s = now_s;
        if self.auto == Auto::On && !is_at_work {
            let is_guided = |lead: &mut Lead| !lead.shown().is_empty();
            self.watch(&page, ctx.with_plugin(is_guided).unwrap_or_default());
            if self.auto != Auto::On || self.is_maybe_changed {
                ctx.request_repaint();
            }
        }
        let Some(proposal) = self.proposal.as_mut().filter(|_| is_at_work || is_asked) else {
            return;
        };
        match proposal.follow(&page, now_s) {
            Some(Act::Copy) => {
                want_copies(ctx);
                self.is_copying = true;
            }
            // They stay, for what is applied after that
            Some(Act::PutBack) => put_back(ctx, self.copies.clone()),
            act => self.act = act,
        }
        if proposal.is_at_work() {
            ctx.request_repaint();
        } else if is_at_work {
            if self.auto != Auto::Off && proposal.phase() == Phase::Applied {
                self.chain = Some(proposal.clone());
            }
            self.page_before = None;
        }
        self.changed_at_s = now_s;
    }
}

#[derive(Clone, Copy)]
enum Pressed {
    Stop,
    UndoAll,
    Close,
}

#[derive(Default)]
struct Shown {
    /// The control of the row that the mouse is on.
    hovered: Option<NodeId>,
    is_closed: bool,
    pressed: Option<Pressed>,
}

/// Says whether the model applies without asking and on which tab, with the buttons to end that. `is_below` is whether
/// the card has more than this.
fn auto_ui(
    ui: &mut Ui,
    auto: Auto,
    place: &str,
    is_at_work: bool,
    is_below: bool,
) -> Option<Pressed> {
    let text = match auto {
        Auto::On => format!("The assistant may change {place}"),
        Auto::Stopped => "The assistant asks again before each change".to_owned(),
        Auto::Off | Auto::Overruled => {
            "The assistant asks again, as you changed something".to_owned()
        }
    };
    if is_below {
        ui.add(Label::new(RichText::new(text).weak()).wrap());
    } else {
        tone_label(ui, Tone::Active, icon_text(icons::ICON_INFO, text));
    }
    let mut pressed = None;
    ui.horizontal(|ui| {
        if auto == Auto::On {
            let hover = "Keeps what is applied, and asks you about what comes next";
            if ui.button("Stop").on_hover_text(hover).clicked() {
                pressed = Some(Pressed::Stop);
            }
        }
        let hover = "Goes back to how it was before the first change, also what you changed since";
        let undo = ui.add_enabled(!is_at_work, Button::new("Undo all"));
        if undo.on_hover_text(hover).clicked() {
            pressed = Some(Pressed::UndoAll);
        }
        if auto != Auto::On {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let hover = "Keeps the changes";
                let close = ui.add_enabled(!is_at_work, Button::new("Close"));
                if close.on_hover_text(hover).clicked() {
                    pressed = Some(Pressed::Close);
                }
            });
        }
    });
    pressed
}

/// `name` without its capital: "run 3D".
fn in_a_sentence(name: &str) -> String {
    let mut letters = name.chars();
    let first = letters.next().map(|first| first.to_lowercase().to_string());
    first.unwrap_or_default() + letters.as_str()
}

/// `ticked` is whether the user lets the model apply the next ones, if they can.
fn card_ui(
    ui: &mut Ui,
    proposal: &mut Proposal,
    who: &str,
    tone: Tone,
    auto: Auto,
    ticked: Option<&mut bool>,
) -> Shown {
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
    card_title(ui, tone, icon_text(icon, title), who);
    if let Some(problem) = proposal.problem() {
        let problem = tone_text(ui, Tone::Warn, problem);
        ui.add(Label::new(problem).wrap());
    }
    // Nobody has read what is applied without asking
    if phase == Phase::Asked
        || (proposal.is_by_itself() && phase != Phase::Undoing && phase != Phase::Undone)
    {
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
    if phase == Phase::Asked
        && auto != Auto::On
        && let Some(is_ticked) = ticked
    {
        checkbox(ui, is_ticked, "Apply the next changes on this tab without asking").on_hover_text(
            "Until you press Stop or change something yourself. You can take back all of them at once. Only you \
             start 3D and other solvers that have a button.",
        );
    }
    if auto != Auto::Off && phase != Phase::Asked {
        // The buttons below are for all that was applied
        return shown;
    }
    ui.horizontal(|ui| match phase {
        Phase::Asked => {
            if ui.add(filled_button("Apply")).clicked() {
                proposal.apply(None);
            }
            if let Some(start) = proposal.run()
                && ui
                    .button(format!("Apply and {}", in_a_sentence(start.button)))
                    .clicked()
            {
                proposal.apply(Some(start));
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
