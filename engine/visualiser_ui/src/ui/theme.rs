//! Status palette shared by every workbench widget, with dark- and light-mode variants.

use egui::{Color32, Response, RichText, Ui};

/// Semantic colour of a status: what it means, not which RGB it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Pass,
    Fail,
    /// Pending, queued, unapplied or otherwise needing attention.
    Warn,
    /// Running, selected or in focus.
    Active,
    Neutral,
}

impl Tone {
    pub fn color(self, dark_mode: bool) -> Color32 {
        match (self, dark_mode) {
            (Tone::Pass, true) => Color32::from_rgb(65, 200, 95),
            (Tone::Pass, false) => Color32::from_rgb(25, 135, 55),
            (Tone::Fail, true) => Color32::from_rgb(235, 80, 80),
            (Tone::Fail, false) => Color32::from_rgb(190, 40, 40),
            (Tone::Warn, true) => Color32::from_rgb(220, 170, 55),
            (Tone::Warn, false) => Color32::from_rgb(165, 110, 0),
            (Tone::Active, true) => Color32::from_rgb(100, 170, 255),
            (Tone::Active, false) => Color32::from_rgb(30, 100, 200),
            (Tone::Neutral, true) => Color32::GRAY,
            (Tone::Neutral, false) => Color32::from_gray(110),
        }
    }

    /// This tone's colour for the current light/dark visuals of `ui`.
    pub fn in_ui(self, ui: &Ui) -> Color32 {
        self.color(ui.visuals().dark_mode)
    }
}

/// `text` coloured by `tone`, for buttons and headers.
pub fn tone_text(ui: &Ui, tone: Tone, text: impl Into<String>) -> RichText {
    RichText::new(text).color(tone.in_ui(ui))
}

/// Bold status label such as `● PASS`.
pub fn tone_label(ui: &mut Ui, tone: Tone, text: impl Into<String>) -> Response {
    let text = tone_text(ui, tone, text).strong();
    ui.label(text)
}

/// Bold button coloured by `tone` (e.g. a green "Run all", an amber "Stop").
pub fn tone_button(ui: &mut Ui, tone: Tone, text: impl Into<String>) -> Response {
    let text = tone_text(ui, tone, text).strong();
    ui.button(text)
}
