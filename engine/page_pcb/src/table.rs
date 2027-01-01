//! Tables of results, whose columns can be dragged wider.

use egui_extras::{Column, TableBuilder};

pub(super) const ROW_HEIGHT: f32 = 24.0;

/// A column of a [`table`]: its title, what it means, and its width.
pub(super) type Title = (&'static str, &'static str, f32);

/// A table of `rows`, where `add_cell` draws a cell from its row and column.
pub(super) fn table(
    ui: &mut egui::Ui,
    id: &str,
    titles: &[Title],
    rows: usize,
    mut add_cell: impl FnMut(&mut egui::Ui, usize, usize),
) {
    let mut table = TableBuilder::new(ui)
        .id_salt(id)
        .striped(true)
        .auto_shrink(false)
        .cell_layout(egui::Layout::left_to_right(egui::Align::Center));
    for &(.., width) in titles {
        table = table.column(Column::initial(width).at_least(40.0).clip(true).resizable(true));
    }
    let table = table.header(ROW_HEIGHT, |mut header| {
        for (title, help, _) in titles {
            header.col(|ui| {
                ui.add_space(4.0);
                let title = ui.weak(*title);
                if !help.is_empty() {
                    title.on_hover_text(*help);
                }
            });
        }
    });
    table.body(|body| {
        body.rows(ROW_HEIGHT, rows, |mut row| {
            let index = row.index();
            for column in 0..titles.len() {
                row.col(|ui| {
                    ui.add_space(4.0);
                    add_cell(ui, index, column);
                });
            }
        });
    });
}
