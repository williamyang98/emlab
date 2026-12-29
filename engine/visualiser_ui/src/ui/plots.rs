//! Tabbed cartesian and polar plot views.

use egui::{AsIdSalt, Rect, Role, Ui, UiBuilder, WidgetInfo, vec2};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, PlotResponse};

use super::chrome::{page_tabs, tab};
use super::describe::describe_view;
use super::material::icon_button;
use super::panels::padded;
use super::theme::{self, CONTROL_HEIGHT, Palette, icons};

use crate::{
    plot_panel::{PolarPlotState, render_polar_plot},
    report::{InfoRow, PlotData, PlotExport, PolarPlotData},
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

/// What the button of a plot can copy.
#[derive(Clone, Copy)]
enum CopyAs {
    Table,
    Text,
    Json,
}

impl CopyAs {
    const ALL: [Self; 3] = [Self::Table, Self::Text, Self::Json];

    fn name_and_help(self) -> (&'static str, &'static str) {
        match self {
            Self::Table => ("Copy table", "The points of every curve, to paste into a spreadsheet"),
            Self::Text => (
                "Copy as text",
                "What the plot shows, with its sections and helper lines, and some points of every curve. For notes, or \
                 to ask an AI model about it",
            ),
            Self::Json => ("Copy JSON", "Everything that the plot shows, with all digits, for a script"),
        }
    }

    fn text(self, plot: &PlotExport) -> String {
        match self {
            Self::Table => plot.to_table_text(),
            Self::Text => plot.to_details_text(),
            Self::Json => plot.to_json(),
        }
    }
}

/// Names the `plot` that `ui` has just drawn, and adds the button that copies its data. It is in the corner between the
/// two axes, where every plot has room for it, and nothing it would cover. Not needed after [`cartesian_plot`] or a
/// polar plot, which have both already.
///
/// `data` is only asked for on a click. It has all that the plot shows, and what it is of. The title and the range in
/// view are added to it.
pub fn copy_data_button<R>(ui: &mut Ui, plot: &PlotResponse<R>, title: &str, data: impl FnOnce() -> PlotExport) {
    describe_view(ui, &plot.response, title, || "A plot. Its numbers are in Copy data".to_owned());
    copy_button_in_corner(ui, ui.min_rect(), || {
        let bounds = plot.transform.bounds();
        let ([x0, y0], [x1, y1]) = (bounds.min(), bounds.max());
        PlotExport { title: title.to_owned(), shown: Some([[x0, x1], [y0, y1]]), ..data() }
    });
}

fn wanted_plots() -> egui::Id {
    egui::Id::unique("wanted_plots")
}

/// Makes every plot of the next frame hand over its data, for [`take_plots`].
pub fn want_plots(ctx: &egui::Context) {
    ctx.data_mut(|data| data.insert_temp(wanted_plots(), Vec::<PlotExport>::new()));
}

/// The plots that were drawn since [`want_plots`].
pub fn take_plots(ctx: &egui::Context) -> Vec<PlotExport> {
    let mut plots: Vec<PlotExport> = ctx.data_mut(|data| data.remove_temp(wanted_plots())).unwrap_or_default();
    // More than one frame may have passed
    let mut seen = std::collections::HashSet::new();
    plots.retain(|plot| seen.insert(plot.to_json()));
    plots
}

/// A button in the lower left corner of `rect` with a menu to copy `data`, which shows for a moment that it did.
pub(crate) fn copy_button_in_corner(ui: &mut Ui, rect: Rect, data: impl FnOnce() -> PlotExport) {
    const SHOWN_S: f64 = 1.5;
    let size = vec2(CONTROL_HEIGHT, CONTROL_HEIGHT);
    let corner = Rect::from_min_size(rect.left_bottom() - vec2(0.0, size.y), size);
    let mut ui = ui.new_child(UiBuilder::new().id_salt("copy_data").max_rect(corner));
    // Not its plain id, which is the same in every column beside each other
    let id = ui.unique_id();
    let now = ui.input(|i| i.time);
    let copied_at = ui.data(|data| data.get_temp::<f64>(id));
    let left_s = copied_at.map(|at| at + SHOWN_S - now).filter(|left| *left > 0.0);
    if let Some(left) = left_s {
        ui.ctx().request_repaint_after_secs(left as f32);
    }
    let icon = if left_s.is_some() { icons::ICON_CHECK } else { icons::ICON_CONTENT_COPY };
    let button = ui.add(icon_button(icon));
    let is_enabled = ui.is_enabled();
    button.widget_info(|| WidgetInfo::labeled(Role::Button, is_enabled, "Copy data"));
    let button = button.on_hover_text(if left_s.is_some() {
        "Copied"
    } else {
        "Copy data: opens a menu to copy the numbers for a spreadsheet such as Excel, as text, or as JSON"
    });
    let chosen = egui::Popup::menu(&button).show(|ui| {
        let clicked = CopyAs::ALL.map(|copy_as| {
            let (name, help) = copy_as.name_and_help();
            ui.button(name).on_hover_text(help).clicked().then_some(copy_as)
        });
        clicked.into_iter().flatten().next()
    });
    let chosen = chosen.and_then(|menu| menu.inner);
    let is_wanted = ui.data(|data| data.get_temp::<Vec<PlotExport>>(wanted_plots()).is_some());
    if chosen.is_none() && !is_wanted {
        return;
    }
    let export = data();
    if let Some(copy_as) = chosen {
        ui.ctx().copy_text(copy_as.text(&export));
        ui.data_mut(|data| data.insert_temp(id, now));
        ui.ctx().request_repaint();
    }
    if is_wanted {
        ui.data_mut(|data| data.get_temp_mut_or_default::<Vec<PlotExport>>(wanted_plots()).push(export));
    }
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
    cartesian_plot_with(ui, id_salt, plot, color_of, |_| ());
}

/// [`cartesian_plot_in_colors`], where `add_details` adds to what is copied of the plot, such as what it is of. It is only
/// asked on a click.
pub fn cartesian_plot_with(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    plot: &PlotData,
    color_of: impl Fn(usize) -> egui::Color32,
    add_details: impl FnOnce(&mut PlotExport),
) {
    let dark = ui.visuals().dark_mode;
    let shown = Plot::new((id_salt, plot.title.as_str()))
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
    copy_data_button(ui, &shown, &plot.title, || {
        let mut export = PlotExport::from(plot.clone());
        add_details(&mut export);
        export
    });
}

/// Draws `item` as a cartesian chart or a polar pattern. `context` says what it is of, for a copy of its data.
pub fn plot_view(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    item: PlotItem<'_>,
    context: &[InfoRow],
    polar: &mut PolarPlotState,
) {
    match item {
        PlotItem::Cartesian(p) => {
            let dark = ui.visuals().dark_mode;
            let color_of = |i| theme::series(i, dark);
            cartesian_plot_with(ui, id_salt, p, color_of, |export| export.context = context.to_vec());
        }
        PlotItem::Polar(p) => render_polar_plot(ui, p, context, polar),
    }
}

/// Tab strip over `items` and the selected plot below it, or `empty_hint` when there are none. For a tab
/// [with panels](super::TabSpec::with_panels): the strip reaches both edges.
pub fn plot_tabs(
    ui: &mut Ui,
    id_salt: impl AsIdSalt + Copy,
    items: &[PlotItem<'_>],
    context: &[InfoRow],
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
    padded(ui, |ui| plot_view(ui, id_salt, items[*selected], context, polar));
}
