//! Messages in a corner of the window, for what the user has to notice wherever they look: such as a
//! file that couldn't be opened.

use egui::{Align, Align2, Context, Frame, Id, Layout, Margin, RichText, Stroke, Ui, vec2};

use super::{Palette, Tone, icon_button, icon_text, icons, tone_label};

const WIDTH: f32 = 360.0;
/// How long a toast stays, unless it is a [`Tone::Fail`], which stays until it is closed.
const SECONDS: f64 = 6.0;
const MAX_TOASTS: usize = 4;

/// One message.
#[derive(Clone, Debug, PartialEq)]
pub struct Toast {
    pub tone: Tone,
    /// What happened, in a few words.
    pub title: String,
    /// Why, and what the user can do about it.
    pub text: String,
}

#[derive(Clone)]
struct Shown {
    id: Id,
    toast: Toast,
    /// When it closes by itself, in seconds of `InputState::time`.
    until: Option<f64>,
}

fn store() -> Id {
    Id::unique("workbench:toasts")
}

impl Toast {
    pub fn new(tone: Tone, title: impl Into<String>, text: impl Into<String>) -> Self {
        Self { tone, title: title.into(), text: text.into() }
    }

    /// Shows this toast, in place of the one with the same `id`.
    pub fn show(self, ctx: &Context, id: Id) {
        let until = (self.tone != Tone::Fail).then(|| ctx.input(|i| i.time) + SECONDS);
        ctx.data_mut(|data| {
            let shown: &mut Vec<Shown> = data.get_temp_mut_or_default(store());
            shown.retain(|s| s.id != id);
            shown.push(Shown { id, toast: self, until });
            let excess = shown.len().saturating_sub(MAX_TOASTS);
            shown.drain(..excess);
        });
        ctx.request_repaint();
    }

    /// Closes the toast with this `id`, for when what it says no longer holds.
    pub fn close(ctx: &Context, id: Id) {
        ctx.data_mut(|data| {
            data.get_temp_mut_or_default::<Vec<Shown>>(store()).retain(|s| s.id != id);
        });
    }

    /// Draws the toasts that are open, the newest at the bottom. The host of the pages calls this once
    /// per frame.
    pub fn window_ui(ctx: &Context) {
        let Some(mut shown) = ctx.data(|data| data.get_temp::<Vec<Shown>>(store())) else {
            return;
        };
        let now = ctx.input(|i| i.time);
        shown.retain(|s| s.until.is_none_or(|until| now < until));
        if let Some(next) = shown.iter().filter_map(|s| s.until).reduce(f64::min) {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(next - now));
        }
        if !shown.is_empty() {
            egui::Area::new(Id::unique("workbench:toast_area"))
                .order(egui::Order::Foreground)
                // Above the status bar that some pages have
                .anchor(Align2::RIGHT_BOTTOM, vec2(-16.0, -48.0))
                .show(ctx, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    shown.retain(|s| !s.toast.ui(ui));
                });
        }
        ctx.data_mut(|data| data.insert_temp(store(), shown));
    }

    /// Draws the toast, and returns whether its close button was clicked.
    pub(super) fn ui(&self, ui: &mut Ui) -> bool {
        let pal = Palette::of_ui(ui);
        let color = self.tone.in_ui(ui);
        let icon = match self.tone {
            Tone::Pass => icons::ICON_CHECK_CIRCLE,
            Tone::Fail => icons::ICON_ERROR,
            Tone::Warn => icons::ICON_WARNING,
            Tone::Active | Tone::Neutral => icons::ICON_INFO,
        };
        Frame::popup(ui.style())
            .fill(pal.window)
            .stroke(Stroke::new(1.0, color))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(WIDTH.min(ui.ctx().content_rect().width() - 64.0));
                ui.spacing_mut().item_spacing.y = 4.0;
                let is_closed = ui
                    .horizontal(|ui| {
                        tone_label(ui, self.tone, icon_text(icon, &self.title));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.add(icon_button(icons::ICON_CLOSE))
                                .accessible_name("Close")
                                .on_hover_text("Close")
                                .clicked()
                        })
                        .inner
                    })
                    .inner;
                // A path or a file's name may have no spaces to wrap at
                ui.add(egui::Label::new(RichText::new(&self.text).color(pal.text)).wrap());
                is_closed
            })
            .inner
    }
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;

    fn harness() -> Harness<'static> {
        Harness::builder()
            .with_size([800.0, 600.0])
            .with_context_setup(super::super::theme::install)
            .build_ui(|ui| Toast::window_ui(ui.ctx()))
    }

    #[test]
    fn an_error_stays_until_it_is_closed_and_others_time_out() {
        let mut h = harness();
        Toast::new(Tone::Fail, "Failed", "old").show(&h.ctx, Id::unique("a"));
        Toast::new(Tone::Fail, "Failed", "bad file").show(&h.ctx, Id::unique("a"));
        Toast::new(Tone::Pass, "Saved", "all good").show(&h.ctx, Id::unique("b"));
        h.run_steps(3);
        assert!(h.query_by_label("old").is_none(), "the same id replaces a toast");
        h.get_by_label("all good");
        for _ in 0..(1.1 * SECONDS / 0.25) as usize {
            h.run_steps(1);
        }
        assert!(h.query_by_label("all good").is_none());
        h.get_by_label("bad file");
        h.get_by_label("Close").click();
        h.run_steps(2);
        assert!(h.query_by_label("bad file").is_none());
    }

    #[test]
    fn a_toast_can_be_closed_by_its_page() {
        let mut h = harness();
        Toast::new(Tone::Fail, "Failed", "bad file").show(&h.ctx, Id::unique("a"));
        Toast::close(&h.ctx, Id::unique("a"));
        h.run_steps(2);
        assert!(h.query_by_label("bad file").is_none());
    }
}
