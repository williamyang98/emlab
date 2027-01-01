//! The search box and query of a panel that searches what is in a scene or on a board.
//!
//! @design(pcb_visualisation#dock-layer-layout)

use egui::Ui;

use super::icons;

/// A search with optional structured prefixes (`net:`, `layer:`, `role:`, `type:`) beside free-text terms.
/// Everything is in lower case.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchQuery {
    pub net: Option<String>,
    pub layer: Option<String>,
    pub role: Option<String>,
    /// `type:`
    pub kind: Option<String>,
    pub terms: Vec<String>,
}

impl SearchQuery {
    pub fn parse(raw: &str) -> Self {
        let mut out = Self::default();
        for token in raw.to_lowercase().split_whitespace() {
            let (field, value) = if let Some(v) = token.strip_prefix("net:") {
                (&mut out.net, v)
            } else if let Some(v) = token.strip_prefix("layer:") {
                (&mut out.layer, v)
            } else if let Some(v) = token.strip_prefix("role:") {
                (&mut out.role, v)
            } else if let Some(v) = token.strip_prefix("type:") {
                (&mut out.kind, v)
            } else {
                out.terms.push(token.to_owned());
                continue;
            };
            if !value.is_empty() {
                *field = Some(value.to_owned());
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Whether `haystack` contains all of the free-text terms.
    pub fn matches_terms(&self, haystack: &str) -> bool {
        let haystack = haystack.to_lowercase();
        self.terms.iter().all(|t| haystack.contains(t.as_str()))
    }
}

/// The text field of a search, with a button that clears it.
pub fn search_box(ui: &mut Ui, query: &mut String, hint: &str, help: &str) {
    let has_query = !query.is_empty();
    // `shrink_left` measures the button first, so that the field never asks for more than the panel has
    let (_, is_cleared) = egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            let width = (ui.available_width() - 2.0).max(40.0);
            let field = egui::TextEdit::singleline(query).desired_width(width).clip_text(true).hint_text(hint);
            ui.add(field).on_hover_text(help);
        },
        |ui| {
            let clear = |ui: &mut Ui| ui.small_button(icons::ICON_CLOSE).accessible_name("Clear search");
            has_query && clear(ui).on_hover_text("Clear search").clicked()
        },
    );
    if is_cleared {
        query.clear();
    }
}
