//! A table with the numbers of several solvers beside each other.

use egui::{Align, Color32, Layout, Response, RichText, Sides, TextStyle, Ui, vec2};

use super::theme::Palette;

/// Room for the longest label beside its numbers.
const LABEL_WIDTH: f32 = 165.0;
const GAP: f32 = 4.0;

/// The results of one solver in a [`comparison_table`].
pub struct ComparedColumn<'a> {
    pub title: &'a str,
    /// What the solver does, and when it runs.
    pub help: &'a str,
    pub color: Color32,
    /// The numbers of another design are grey.
    pub is_current: bool,
}

/// One number of every solver in a [`comparison_table`].
pub struct ComparedRow<'a> {
    pub label: String,
    /// More about it, or nothing.
    pub help: &'a str,
    /// By column. `None` is a dash.
    pub cells: Vec<Option<String>>,
}

/// A row for each number, with a column of `column_width` for each solver. In a narrow panel, the labels are above
/// their numbers.
pub fn comparison_table(ui: &mut Ui, column_width: f32, columns: &[ComparedColumn<'_>], rows: &[ComparedRow<'_>]) {
    let muted = Palette::of_ui(ui).text_muted;
    let is_narrow = ui.available_width() < columns.len() as f32 * column_width + LABEL_WIDTH;
    let with_help = |label: Response, help: &str| {
        if !help.is_empty() {
            label.on_hover_text(help);
        }
    };
    let row = |ui: &mut Ui, label: RichText, help: &str, cells: Vec<(RichText, String)>| {
        let height = ui.text_style_height(&TextStyle::Body);
        let label = if is_narrow && !label.is_empty() {
            with_help(ui.label(label.color(muted)), help);
            RichText::new("")
        } else {
            label
        };
        Sides::new().shrink_left().truncate().show(
            ui,
            |ui| with_help(ui.label(label), help),
            |ui| {
                ui.spacing_mut().item_spacing.x = GAP;
                // From the right
                for (cell, help) in cells.into_iter().rev() {
                    let layout = Layout::right_to_left(Align::Center);
                    ui.allocate_ui_with_layout(vec2(column_width, height), layout, |ui| {
                        ui.set_width(column_width);
                        with_help(ui.label(cell), &help);
                    });
                }
            },
        );
        ui.add_space(2.0);
    };
    let titles = columns.iter().map(|column| {
        (RichText::new(column.title).strong().color(column.color), column.help.to_owned())
    });
    row(ui, RichText::new(""), "", titles.collect());
    for ComparedRow { label, help, cells } in rows {
        let cells = cells.iter().zip(columns).map(|(cell, column)| match cell {
            None => (RichText::new("—").color(muted), format!("{} has no result for this yet", column.title)),
            Some(text) if column.is_current => (RichText::new(text), String::new()),
            Some(text) => (RichText::new(text).color(muted).italics(), "Of the design before".to_owned()),
        });
        row(ui, RichText::new(label), help, cells.collect());
    }
}
