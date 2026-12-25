//! Tabbed cartesian and polar plot views.

use egui::{AsIdSalt, Ui};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

use super::chrome::{page_tabs, tab};
use super::panels::padded;
use super::theme::{self, Palette};

use crate::{
    plot_panel::{PolarPlotState, render_polar_plot},
    report::{PlotData, PolarPlotData},
};

/// One plot that can sit in a [`plot_tabs`] strip.
#[derive(Clone, Copy, Debug)]
pub enum PlotItem<'a> {
    Cartesian(&'a PlotData),
    Polar(&'a PolarPlotData),
}

impl PlotItem<'_> {
    pub fn title(&self) -> &str {
        match self {
            PlotItem::Cartesian(p) => &p.title,
            PlotItem::Polar(p) => &p.title,
        }
    }
}

/// Row of [`tab`]s, one per title. With `active == false` no tab shows as selected, for when a
/// tab outside this strip owns the selection. Returns `true` when a tab was clicked. Wrap it in
/// [`page_tabs`] for the hairline underneath.
pub fn tab_strip<'a>(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    titles: impl IntoIterator<Item = &'a str>,
    selected: &mut usize,
    active: bool,
) -> bool {
    egui::ScrollArea::horizontal()
        .id_salt(id_salt)
        .show(ui, |ui| {
            let mut clicked = false;
            for (idx, title) in titles.into_iter().enumerate() {
                if tab(ui, active && *selected == idx, title).clicked() {
                    *selected = idx;
                    clicked = true;
                }
            }
            clicked
        })
        .inner
}

/// Line chart of `plot`, filling the available height. Dashed series draw dashed.
pub fn cartesian_plot(ui: &mut Ui, id_salt: impl AsIdSalt, plot: &PlotData) {
    let dark = ui.visuals().dark_mode;
    cartesian_plot_in_colors(ui, id_salt, plot, |i| theme::series(i, dark));
}

/// [`cartesian_plot`], where `color_of` gives the colour of the series with an index.
pub fn cartesian_plot_in_colors(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    plot: &PlotData,
    color_of: impl Fn(usize) -> egui::Color32,
) {
    let dark = ui.visuals().dark_mode;
    Plot::new((id_salt, plot.title.as_str()))
        .legend(Legend::default())
        .grid_color(Palette::of(dark).plot_axis)
        .x_axis_label(&plot.x_label)
        .y_axis_label(&plot.y_label)
        .height(ui.available_height().max(110.0))
        .show(ui, |plot_ui| {
            for (idx, series) in plot.series.iter().enumerate() {
                let mut line = Line::new(&series.name, PlotPoints::from(series.points.clone()))
                    .width(1.8)
                    .color(color_of(idx));
                if series.dashed {
                    line = line.style(LineStyle::dashed_dense());
                }
                plot_ui.line(line);
            }
        });
}

/// Draws `item` as a cartesian chart or a polar pattern.
pub fn plot_view(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    item: PlotItem<'_>,
    polar: &mut PolarPlotState,
) {
    match item {
        PlotItem::Cartesian(p) => cartesian_plot(ui, id_salt, p),
        PlotItem::Polar(p) => render_polar_plot(ui, p, polar),
    }
}

/// Tab strip over `items` and the selected plot below it, or `empty_hint` when there are none. For a tab
/// [with panels](super::TabSpec::with_panels): the strip reaches both edges.
pub fn plot_tabs(
    ui: &mut Ui,
    id_salt: impl AsIdSalt + Copy,
    items: &[PlotItem<'_>],
    selected: &mut usize,
    polar: &mut PolarPlotState,
    empty_hint: &str,
) {
    if items.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.weak(empty_hint);
        });
        return;
    }
    if *selected >= items.len() {
        *selected = 0;
    }
    page_tabs(ui, |ui| {
        tab_strip(
            ui,
            (id_salt, "tab_strip"),
            items.iter().map(PlotItem::title),
            selected,
            true,
        );
    });
    padded(ui, |ui| plot_view(ui, id_salt, items[*selected], polar));
}
