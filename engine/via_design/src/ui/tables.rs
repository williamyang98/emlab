//! The tables of the calculator: the traces on their two layers, the copper layers with the via drawn beside them and
//! its drill below, and the dielectrics.
//!
//! A layer has the same number here as in the list of layers, and is selected in both at once.

use egui::{Align, DragValue, Label, Layout, Rect, Response, RichText, Sense, Ui, UiBuilder, vec2};
use pcb_stackup::{CopperContent, DielectricPreset, LengthUnit, StackupLayerKind};
use rf_math::max_loss_tangent;
use visualiser_ui::ui::{self, Palette, Tone, icons, theme};

use super::{diagrams, drawing, layers};
use super::form::{Cells, ICON_WIDTH, decimals, name, tune_button};
use super::panels::Fields;
use crate::{AntipadShape, FeedEnd, TraceWidth, ViaConfig, ViaSearchParam, preview3d::Editing};

/// Of a header with the units in the line of the titles, and of one with them under the titles.
const HEADER_HEIGHT: [f32; 2] = [24.0, 38.0];
const ROW_HEIGHT: f32 = 30.0;
/// Between two columns.
const GAP: f32 = 4.0;
/// Between the drawing and the first column, and right of the last one.
const MARGIN: f32 = 6.0;
/// Left of the drawing or the first column, so that they line up with the title of the panel. The rows start at its edge.
const PADDING: f32 = theme::PANEL_PADDING as f32;
/// The least width of the column of layers that has room for their names.
const NAMED_WIDTH: f32 = 64.0;
/// The least and most width of the diagram of the traces.
const DIAGRAM_WIDTH: [f32; 2] = [88.0, 240.0];

/// What the numbers of a column are in.
#[derive(Clone, Copy)]
enum Unit {
    None,
    Micrometres,
    /// The unit of all sizes.
    Size,
}

#[derive(Clone, Copy)]
struct Column {
    /// With the symbol, if it has one, after the last space.
    title: &'static str,
    unit: Unit,
    help: &'static str,
    /// The least and most width.
    width: [f32; 2],
}

const COPPER: [Column; 8] = [
    Column { title: "Layer", unit: Unit::None, help: "Number of the layer in the stackup", width: [24.0, 130.0] },
    Column {
        title: "Cu",
        unit: Unit::Micrometres,
        help: "Thickness of the copper: 1 oz is 35 µm. At 0 it is a thin sheet.",
        width: [38.0, 64.0],
    },
    Column {
        title: "Pour",
        unit: Unit::None,
        help: "Fill a signal layer with ground copper round its traces and the via (grounded coplanar). An \
               automatic trace width counts it in.",
        width: [28.0, 40.0],
    },
    Column {
        title: "Trace",
        unit: Unit::None,
        help: "Where the traces of port 1 (In) and port 2 (Out) are",
        width: [46.0, 64.0],
    },
    Column {
        title: "Pad Dp",
        unit: Unit::Size,
        help: "Whether the via has a pad, and its diameter. It needs one where a trace joins it or the barrel ends. \
               Elsewhere it is unused: it adds capacitance, and many fabs remove it. A grey diameter follows the \
               Default row; edit it to set this layer's own.",
        width: [62.0, 100.0],
    },
    Column {
        title: "Antipad Da",
        unit: Unit::Size,
        help: "Diameter of the opening in the ground copper round the via. Grey follows the Default row; edit it to \
               set this layer's own.",
        width: [54.0, 84.0],
    },
    Column {
        title: "Gap",
        unit: Unit::Size,
        help: "The antipad as the distance from the via to the ground copper: from the pad, or from the barrel \
               without one",
        width: [40.0, 84.0],
    },
    // The buttons of the selected layer
    Column { title: "", unit: Unit::None, help: "", width: [3.0 * ICON_WIDTH; 2] },
];

/// The shape of the antipads of a pair, after their size.
const SHAPE: Column = Column {
    title: "Shape",
    unit: Unit::None,
    help: "Of the antipad: a circle round each via of the pair, or one slot round both that is as wide. Grey follows \
           the Default row; pick one to set this layer's own.",
    width: [64.0, 70.0],
};

const DIELECTRICS: [Column; 6] = [
    Column { title: "Layer", unit: Unit::None, help: "Number of the layer in the stackup", width: [36.0, 180.0] },
    Column { title: "Material", unit: Unit::None, help: "Sets εr and tan δ", width: [90.0, 190.0] },
    Column { title: "Height", unit: Unit::Size, help: "Thickness of the layer", width: [56.0, 90.0] },
    Column { title: "", unit: Unit::None, help: "", width: [ICON_WIDTH; 2] },
    Column { title: "εr", unit: Unit::None, help: "Dielectric constant, at 10 GHz", width: [50.0, 90.0] },
    Column {
        title: "tan δ",
        unit: Unit::None,
        help: "Loss tangent, at 10 GHz: how much of the signal the material turns into heat. Empty is no loss.",
        width: [54.0, 90.0],
    },
];

/// The columns of the table of the traces.
#[derive(Clone, Copy)]
enum TraceColumn {
    Layer,
    /// Which port the trace is of.
    End,
    Width,
    PairGap,
    PourGap,
    Buttons,
}

/// Those that mean something for `config`.
fn trace_columns(config: &ViaConfig) -> (Vec<TraceColumn>, Vec<Column>) {
    let is_poured = FeedEnd::ALL.into_iter().any(|end| config.coplanar_gap_at(end).is_some());
    let gap = [70.0, 90.0];
    let columns = [
        (
            true,
            TraceColumn::Layer,
            Column { title: "Layer", unit: Unit::None, help: "Its number in the stackup", width: [24.0, 130.0] },
        ),
        (
            true,
            TraceColumn::End,
            Column {
                title: "Trace",
                unit: Unit::None,
                help: "Of port 1 (In) or port 2 (Out). Choose their layers in the table below.",
                width: [36.0, 48.0],
            },
        ),
        (
            true,
            TraceColumn::Width,
            Column {
                title: "Width W",
                unit: Unit::Size,
                help: "Width of the trace. Grey is solved or follows the other trace; edit it to set your own.",
                width: [66.0, 100.0],
            },
        ),
        (
            config.is_differential(),
            TraceColumn::PairGap,
            Column {
                title: "Pair gap S",
                unit: Unit::Size,
                help: "Between the edges of the two traces of the pair. Grey follows the In traces; edit it to set the \
                       Out traces' own.",
                width: gap,
            },
        ),
        (
            is_poured,
            TraceColumn::PourGap,
            Column {
                title: "Pour gap G",
                unit: Unit::Size,
                help: "From the outer edges of the traces to the pour on their layer. Grey follows the In trace; edit \
                       it to set the Out trace's own.",
                width: gap,
            },
        ),
        (
            config.is_differential() || is_poured,
            TraceColumn::Buttons,
            Column { title: "", unit: Unit::None, help: "", width: [2.0 * ICON_WIDTH; 2] },
        ),
    ];
    columns.into_iter().filter(|(is_shown, ..)| *is_shown).map(|(_, kind, column)| (kind, column)).unzip()
}

/// Where the rows and columns of a table are.
struct Grid {
    left: f32,
    top: f32,
    header_height: f32,
    columns: Vec<egui::Rangef>,
}

impl Grid {
    /// Room for `rows` rows below a header with the titles of `columns`, beside a drawing of a width within `drawing`,
    /// if there is one. The columns share what is left of the width, up to their most.
    fn new(
        ui: &mut Ui,
        columns: &[Column],
        header_height: f32,
        drawing: Option<[f32; 2]>,
        rows: usize,
    ) -> (Self, Rect) {
        // With the space between it and the first column
        let drawing = drawing.map_or([0.0; 2], |widths| widths.map(|width| width + MARGIN));
        let gaps = PADDING + MARGIN + GAP * (columns.len() - 1) as f32;
        let sum = |k: usize| drawing[k] + columns.iter().map(|c| c.width[k]).sum::<f32>() + gaps;
        let width = ui.available_width().max(sum(0));
        let share = ((width - sum(0)) / (sum(1) - sum(0))).min(1.0);
        let between = |[least, most]: [f32; 2]| egui::lerp(least..=most, share);

        let size = vec2(width, header_height + rows as f32 * ROW_HEIGHT);
        let rect = ui.allocate_exact_size(size, Sense::hover()).0;
        let left = rect.left() + PADDING;
        let mut x = left + between(drawing);
        let drawing = Rect::from_x_y_ranges(left..=x - MARGIN, rect.y_range());
        let columns: Vec<_> = columns
            .iter()
            .map(|column| {
                let span = egui::Rangef::new(x, x + between(column.width));
                x = span.max + GAP;
                span
            })
            .collect();
        (Self { left: rect.left(), top: rect.top() + header_height, header_height, columns }, drawing)
    }

    fn header(&self, ui: &mut Ui, columns: &[Column], unit: LengthUnit) {
        let is_one_line = self.header_height == HEADER_HEIGHT[0];
        for (i, column) in columns.iter().enumerate().filter(|(_, column)| !column.title.is_empty()) {
            let unit = match column.unit {
                Unit::None => String::new(),
                Unit::Micrometres => format!("({})", LengthUnit::Um.label()),
                Unit::Size => format!("({})", unit.label()),
            };
            let (title, under) = if is_one_line {
                (format!("{} {unit}", column.title), String::new())
            } else {
                (column.title.to_owned(), unit)
            };
            // As far as the next title
            let next = (i + 1..columns.len()).find(|&k| !columns[k].title.is_empty());
            let right = next.map_or(self.right(), |k| self.columns[k].min);
            let span = egui::Rangef::new(self.columns[i].min, right);
            let galley = |text: &str| {
                let text = egui::WidgetText::from(RichText::new(text.trim_end()).weak());
                text.into_galley(ui, None, f32::INFINITY, egui::TextStyle::Body)
            };
            let (mut title, mut under) = (galley(&title), under);
            // Its symbol goes to the line of the unit where the title has no room for it
            if let Some((name, symbol)) = column.title.rsplit_once(' ').filter(|_| !is_one_line)
                && title.size().x > span.span() - GAP
            {
                title = galley(name);
                under = format!("{symbol} {under}");
            }
            // The numbers of the layers speak for themselves
            if title.size().x > span.span() {
                continue;
            }
            let line = title.size().y;
            let lines = if is_one_line { 1.0 } else { 2.0 };
            let top = self.top - 0.5 * (self.header_height + lines * line);
            let rect = Rect::from_x_y_ranges(span, top..=top + line);
            cell(ui, rect, |ui| ui.label(title).on_hover_text(column.help));
            if !under.is_empty() {
                cell(ui, rect.translate(vec2(0.0, line)), |ui| ui.weak(under).on_hover_text(column.help));
            }
        }
    }

    fn row_centre(&self, row: usize) -> f32 {
        self.top + (row as f32 + 0.5) * ROW_HEIGHT
    }

    /// The strip of `row` from edge to edge, behind the drawing. A click on it selects `layer`. `what` starts its name.
    fn row(&self, ui: &mut Ui, what: &str, row: usize, layer: usize, selected: &mut Option<usize>) {
        let pal = Palette::of_ui(ui);
        let y = self.top + row as f32 * ROW_HEIGHT;
        let rect = Rect::from_x_y_ranges(self.left..=ui.max_rect().right().max(self.right()), y..=y + ROW_HEIGHT);
        let response = ui.interact(rect, ui.scope_id().with((what, "row", layer)), Sense::click());
        name(&response, format!("{what} L{layer}"));
        if response.clicked() {
            *selected = Some(layer);
        }
        if *selected == Some(layer) {
            ui.painter().rect_filled(rect, 0, pal.selection);
        } else if row % 2 == 1 {
            ui.painter().rect_filled(rect, 0, pal.stripe);
        }
    }

    fn right(&self) -> f32 {
        self.columns.last().map_or(self.left, |span| span.max) + MARGIN
    }

    fn cell<R>(&self, ui: &mut Ui, row: usize, column: usize, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        self.span(ui, row, column..=column, add_contents)
    }

    /// One cell over all of `columns`.
    fn span<R>(
        &self,
        ui: &mut Ui,
        row: usize,
        columns: std::ops::RangeInclusive<usize>,
        add_contents: impl FnOnce(&mut Ui) -> R,
    ) -> R {
        let y = self.row_centre(row);
        let x = self.columns[*columns.start()].min..=self.columns[*columns.end()].max;
        cell(ui, Rect::from_x_y_ranges(x, y - 0.5 * ROW_HEIGHT..=y + 0.5 * ROW_HEIGHT), add_contents)
    }
}

/// Adds to `rect`, centred between its top and bottom.
fn cell<R>(ui: &mut Ui, rect: Rect, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let layout = Layout::left_to_right(Align::Center);
    let mut ui = ui.new_child(UiBuilder::new().max_rect(rect).layout(layout));
    ui.spacing_mut().item_spacing.x = 2.0;
    ui.spacing_mut().button_padding.x = 4.0;
    add_contents(&mut ui)
}

/// Selects `layer` once the user does something in one of its cells.
fn select_with(response: &Response, layer: usize, selected: &mut Option<usize>) {
    if response.clicked() || response.drag_started() || response.gained_focus() || response.changed() {
        *selected = Some(layer);
    }
}

/// A number that fills its cell, grey unless `is_own`. It doesn't change a value that starts out of range.
fn number(ui: &mut Ui, is_own: bool, value: DragValue<'_>) -> Response {
    ui.scope(|ui| {
        if !is_own {
            ui.visuals_mut().override_text_color = Some(Palette::of_ui(ui).text_muted);
        }
        let size = vec2(ui.available_width(), theme::CONTROL_HEIGHT);
        ui.add_sized(size, value.clamp_existing_to_range(false))
    })
    .inner
}

/// A [`number`] for a length. Returns the new one once it is edited.
fn length(
    ui: &mut Ui,
    unit: LengthUnit,
    is_own: bool,
    value_m: f64,
    range_m: std::ops::RangeInclusive<f64>,
) -> (Response, Option<f64>) {
    let mut value = unit.from_m(value_m);
    let field = DragValue::new(&mut value)
        .speed(unit.drag_speed_in_unit())
        .range(unit.from_m(*range_m.start())..=unit.from_m(*range_m.end()))
        .max_decimals(decimals(unit));
    let response = number(ui, is_own, field);
    let edited = response.changed().then(|| unit.to_m(value));
    (response, edited)
}

/// The number of `layer`, and its name where there is room.
fn layer_cell(ui: &mut Ui, config: &ViaConfig, layer: usize) {
    let own = &config.stackup.layers[layer];
    let is_named = ui.available_width() >= NAMED_WIDTH;
    let number = ui.add(Label::new(RichText::new(format!("L{layer}")).strong()).selectable(false));
    if is_named {
        ui.add_space(2.0);
        ui.add(Label::new(RichText::new(&own.name).weak()).selectable(false).truncate());
    } else {
        number.on_hover_text(&own.name);
    }
}

/// All tables. Returns whether they changed `config`.
pub(super) fn tables_ui(
    ui: &mut Ui,
    config: &mut ViaConfig,
    unit: &mut LengthUnit,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) -> bool {
    let before = config.clone();
    ui::title_bar(ui, "Traces", |ui| {
        let picker = egui::ComboBox::from_id_salt("via_design:size_unit")
            .width(60.0)
            .selected_text(unit.label())
            .show_ui(ui, |ui| {
                for choice in LengthUnit::ALL {
                    ui.selectable_value(unit, choice, choice.label());
                }
            });
        name(&picker.response, "Size unit".to_owned());
        picker.response.on_hover_text("Unit of all sizes, except the thickness of copper");
    });
    fields.unit = *unit;
    table(ui, "via_design:traces", |ui| traces_ui(ui, config, selected, fields));
    ui::panel_body(ui, |ui| copper_loss_ui(ui, config));
    let kind = config.via_kind().label();
    ui::title_bar(ui, "Copper Layers and Signal Via", |ui| ui.weak(kind));
    let place = table(ui, "via_design:copper", |ui| copper_ui(ui, config, selected, fields));
    let cell = ui::panel_body(ui, |ui| layers::drill_ui(ui, config, fields));
    // After all cells, for the size that is in use
    let used = fields.spotlight.editing.or(fields.spotlight.pointed);
    let marked = match used {
        Some(Editing::PadDiameter | Editing::LayerPad { .. }) => Some("Dp"),
        Some(Editing::AntipadDiameter | Editing::LayerAntipad { .. } | Editing::PadGap { .. }) => Some("Da"),
        _ => cell.as_deref(),
    };
    drawing::drawing_ui(ui, &place, config, selected, marked, used);
    ui::title_bar(ui, "Dielectrics", |_| ());
    table(ui, "via_design:dielectrics", |ui| dielectrics_ui(ui, config, selected, fields));
    *config != before
}

/// A table from edge to edge of its panel. One that needs more width than there is scrolls sideways.
fn table<R>(ui: &mut Ui, id: &str, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
    let area = egui::ScrollArea::horizontal().id_salt(id).auto_shrink([false, true]).show(ui, add_contents);
    ui.spacing_mut().item_spacing.y = spacing;
    area.inner
}

/// The loss of the copper of the traces, below their sizes.
fn copper_loss_ui(ui: &mut Ui, config: &mut ViaConfig) {
    let cells = &mut Cells::new(ui, "traces");
    let mut has_loss = config.copper_roughness_m.is_some();
    let help = "The current flows in a thin skin of the traces and the ground under them, which turns some of the \
                signal into heat. Only 2.5D has this loss. In 3D, all copper is perfect.";
    if cells.checkbox(ui, &mut has_loss, "Copper loss (2.5D)", help) {
        config.copper_roughness_m = has_loss.then_some(0.0);
    }
    if let Some(roughness_m) = &mut config.copper_roughness_m {
        let help = "Rz of the copper foil, from its data sheet: how rough the side is that sticks to the board. 0 is \
                    smooth. Standard foils have 5 µm or more, low-profile (VLP) ones up to 4, and the smoothest (HVLP) \
                    up to 2.";
        let range = 0.0..=ViaConfig::MAX_COPPER_ROUGHNESS_M;
        cells.length(ui, ("Roughness", "Rz"), help, LengthUnit::Um, roughness_m, range);
    }
}

fn traces_ui(ui: &mut Ui, config: &mut ViaConfig, selected: &mut Option<usize>, fields: &mut Fields) {
    let (kinds, columns) = trace_columns(config);
    let rows: Vec<_> = FeedEnd::ALL.into_iter().filter_map(|end| Some((end, config.feed_idx(end)?))).collect();
    let (grid, diagram) = Grid::new(ui, &columns, HEADER_HEIGHT[1], Some(DIAGRAM_WIDTH), rows.len());
    grid.header(ui, &columns, fields.unit);
    for (row, (end, layer)) in rows.into_iter().enumerate() {
        grid.row(ui, "Traces on", row, layer, selected);
        for (column, kind) in kinds.iter().enumerate() {
            grid.cell(ui, row, column, |ui| match kind {
                TraceColumn::Layer => layer_cell(ui, config, layer),
                TraceColumn::End => {
                    ui.add(Label::new(end_name(end)).selectable(false));
                }
                TraceColumn::Width => width_cell(ui, config, end, layer, selected, fields),
                TraceColumn::PairGap => {
                    let Some(gap_m) = config.trace_gap_at(end) else { return };
                    let is_own = end == FeedEnd::Entry || config.exit_trace_gap_m.is_some();
                    if let Some(gap_m) = trace_gap_cell(ui, ("Pair", gap_m, is_own), layer, selected, fields) {
                        config.set_param(ViaSearchParam::TraceGap(end), gap_m);
                    }
                }
                TraceColumn::PourGap => {
                    let Some(gap_m) = config.coplanar_gap_at(end) else { return };
                    let is_own = end == FeedEnd::Entry || config.pour.exit_trace_gap_m.is_some();
                    match (trace_gap_cell(ui, ("Pour", gap_m, is_own), layer, selected, fields), end) {
                        (Some(gap_m), FeedEnd::Entry) => config.pour.trace_gap_m = gap_m,
                        (Some(gap_m), FeedEnd::Exit) => config.pour.exit_trace_gap_m = Some(gap_m),
                        (None, _) => {}
                    }
                }
                TraceColumn::Buttons => trace_buttons(ui, config, end, layer, fields),
            });
        }
    }
    let marked = fields.spotlight.editing.or(fields.spotlight.pointed).and_then(|what| match what {
        Editing::TraceWidth { .. } => Some("W"),
        Editing::TraceGap { .. } => Some("S"),
        Editing::PourGap { .. } => Some("G"),
        _ => None,
    });
    diagrams::traces(ui, diagram, config, marked);
}

/// The gap of a pair or to the pour on `layer`, grey if it isn't the trace's own. Returns what it was edited to.
fn trace_gap_cell(
    ui: &mut Ui,
    (kind, gap_m, is_own): (&str, f64, bool),
    layer: usize,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) -> Option<f64> {
    let what = if kind == "Pair" { Editing::TraceGap { layer } } else { Editing::PourGap { layer } };
    let unit = fields.unit;
    fields.watch_as(ui, what, |ui| {
        let (response, edited) = length(ui, unit, is_own, gap_m, 0.05e-3..=3.0e-3);
        name(&response, format!("{kind} gap on L{layer}"));
        select_with(&response, layer, selected);
        edited
    })
}

/// The button that tunes the gap of the pair, and a way back for an exit with gaps of its own.
fn trace_buttons(ui: &mut Ui, config: &mut ViaConfig, end: FeedEnd, layer: usize, fields: &mut Fields) {
    ui.spacing_mut().item_spacing.x = 0.0;
    if config.is_differential() {
        tune_button(ui, config, ViaSearchParam::TraceGap(end), fields);
    }
    if end == FeedEnd::Entry {
        return;
    }
    let own = [
        config.exit_trace_gap_m.filter(|_| config.is_differential()),
        config.pour.exit_trace_gap_m.filter(|_| config.coplanar_gap_at(end).is_some()),
    ];
    if own.iter().any(Option::is_some) {
        let reset = ui.add(ui::icon_button(icons::ICON_UNDO)).on_hover_text("Use the gaps of the In trace here again");
        name(&reset, format!("Reset the gaps on L{layer}"));
        if reset.clicked() {
            (config.exit_trace_gap_m, config.pour.exit_trace_gap_m) = (None, None);
        }
    }
}

/// The table of the copper layers. Returns the place that it leaves for the drawing of the via.
fn copper_ui(
    ui: &mut Ui,
    config: &mut ViaConfig,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) -> drawing::Place {
    let layers = config.copper_indices();
    let is_pair = config.is_differential();
    let mut columns = COPPER.to_vec();
    if is_pair {
        columns.insert(6, SHAPE);
    }
    let [gap, buttons] = [6, 7].map(|column| column + usize::from(is_pair));
    let width = drawing::width(config, ui.available_width());
    let (grid, rect) = Grid::new(ui, &columns, HEADER_HEIGHT[1], Some(width), layers.len() + 1);
    grid.header(ui, &columns, fields.unit);
    default_row(ui, &grid, config, fields);
    let rows: Vec<_> = layers.into_iter().zip(1..).collect();
    for &(layer, row) in &rows {
        grid.row(ui, "Layer", row, layer, selected);
        grid.cell(ui, row, 0, |ui| layer_cell(ui, config, layer));
        grid.cell(ui, row, 1, |ui| thickness_cell(ui, config, layer, selected, fields));
        // Later cells see what these changed
        if config.stackup.layers[layer].is_signal() {
            grid.cell(ui, row, 2, |ui| pour_cell(ui, config, layer, selected));
            grid.cell(ui, row, 3, |ui| trace_cell(ui, config, layer, selected));
        }
        if config.has_barrel(layer) {
            grid.cell(ui, row, 4, |ui| pad_cell(ui, config, layer, selected, fields));
        }
        if config.antipad_layers().contains(&layer) {
            grid.cell(ui, row, 5, |ui| antipad_cell(ui, config, layer, selected, fields));
            if is_pair {
                grid.cell(ui, row, 6, |ui| shape_cell(ui, config, layer, selected, fields));
            }
            grid.cell(ui, row, gap, |ui| gap_cell(ui, config, layer, selected, fields));
        }
        grid.cell(ui, row, buttons, |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            let is_selected = *selected == Some(layer);
            if is_selected && config.layers.contains_key(&layer) {
                let reset = ui
                    .add(ui::icon_button(icons::ICON_UNDO))
                    .on_hover_text("Use the pad and antipad of the Default row here again");
                name(&reset, format!("Reset L{layer}"));
                if reset.clicked() {
                    config.layers.remove(&layer);
                }
            }
            for param in [ViaSearchParam::LayerPad(layer), ViaSearchParam::LayerAntipad(layer)] {
                if is_selected || fields.tuned == Some(param) {
                    tune_button(ui, config, param, fields);
                }
            }
        });
    }
    let rows = rows.into_iter().map(|(layer, row)| (layer, grid.row_centre(row))).collect();
    drawing::Place { rect, clip: ui.clip_rect(), rows, row_height: ROW_HEIGHT }
}

/// The first row of the copper layers: the pad and antipad of all layers without their own.
fn default_row(ui: &mut Ui, grid: &Grid, config: &mut ViaConfig, fields: &mut Fields) {
    let is_pair = config.is_differential();
    // It has no thickness, so its title can be wider than the number of a layer
    let help = "For all layers without a pad or antipad of their own, whose values are grey";
    grid.span(ui, 0, 0..=1, |ui| {
        ui.add(Label::new(RichText::new("Default").strong()).selectable(false)).on_hover_text(help);
    });
    let unit = fields.unit;
    let mut size = |ui: &mut Ui, param, label: &str, help: &str, range_m, value_m: &mut f64| {
        let problem = fields.problem(param);
        fields.watch(ui, param, |ui| {
            let (response, edited) = ui::with_tone_outline(ui, problem.map(|_| Tone::Fail), |ui| {
                length(ui, unit, true, *value_m, range_m)
            });
            name(&response, label.to_owned());
            response.on_hover_text(problem.unwrap_or(help));
            *value_m = edited.unwrap_or(*value_m);
        });
    };
    grid.cell(ui, 0, 4, |ui| {
        let help = "Keep pads on the layers that the via passes without a trace, inside the antipads of planes and \
                    pour. They add capacitance along the barrel; many fabs remove them.";
        let unused = ui::checkbox(ui, &mut config.unused_pads, "").on_hover_text(help);
        name(&unused, "Default for unused pads".to_owned());
        let help = "Dp: diameter of the pads on all layers without one of their own";
        let value_m = &mut config.pad_diameter_m;
        size(ui, ViaSearchParam::PadDiameter, "Default pad diameter", help, 0.2e-3..=2.5e-3, value_m);
    });
    grid.cell(ui, 0, 5, |ui| {
        let help = "Da: diameter of the opening in the ground copper of all layers without one of their own";
        let value_m = &mut config.antipad_diameter_m;
        size(ui, ViaSearchParam::AntipadDiameter, "Default antipad", help, 0.3e-3..=5.0e-3, value_m);
    });
    if is_pair {
        grid.cell(ui, 0, 6, |ui| {
            let label = "Default antipad shape";
            let (response, picked) = shape_combo(ui, label, config.antipad_shape, true);
            response.on_hover_text(
                "A circle round each via of the pair, or one slot round both that is as wide. A slot takes away the \
                 copper between the vias, which raises their impedance a little.",
            );
            config.antipad_shape = picked.unwrap_or(config.antipad_shape);
        });
    }
    grid.cell(ui, 0, 7 + usize::from(is_pair), |ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        // Below the button that a layer has before these
        ui.add_space(ICON_WIDTH);
        for param in [ViaSearchParam::PadDiameter, ViaSearchParam::AntipadDiameter] {
            tune_button(ui, config, param, fields);
        }
    });
}

/// The choice of an antipad's shape, grey unless `is_own`. Returns the one that was picked.
fn shape_combo(ui: &mut Ui, label: &str, now: AntipadShape, is_own: bool) -> (Response, Option<AntipadShape>) {
    let mut text = RichText::new(now.label());
    if !is_own {
        text = text.color(Palette::of_ui(ui).text_muted);
    }
    let combo = egui::ComboBox::from_id_salt(("via_design:antipad_shape", label))
        .width(ui.available_width())
        .selected_text(text)
        .show_ui(ui, |ui| {
            let picked = |shape: &AntipadShape| ui.selectable_label(*shape == now, shape.label()).clicked();
            AntipadShape::ALL.into_iter().filter(picked).last()
        });
    name(&combo.response, label.to_owned());
    (combo.response, combo.inner.flatten())
}

fn thickness_cell(
    ui: &mut Ui,
    config: &mut ViaConfig,
    layer: usize,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) {
    fields.watch_as(ui, Editing::CopperThickness { layer }, |ui| {
        let thickness_m = config.stackup.layers[layer].thickness_m;
        let mut value = LengthUnit::Um.from_m(thickness_m);
        let field = DragValue::new(&mut value).speed(1.0).range(0.0..=210.0).max_decimals(1);
        let response = number(ui, true, field);
        name(&response, format!("Thickness of L{layer}"));
        select_with(&response, layer, selected);
        if response.changed() {
            config.stackup.layers[layer].thickness_m = LengthUnit::Um.to_m(value);
        }
    });
}

fn pour_cell(ui: &mut Ui, config: &mut ViaConfig, layer: usize, selected: &mut Option<usize>) {
    let mut poured = config.stackup.layers[layer].is_ground();
    let response = ui::checkbox(ui, &mut poured, "");
    name(&response, format!("Pour on L{layer}"));
    select_with(&response, layer, selected);
    if response.changed() {
        let content = if poured { CopperContent::SIGNAL_AND_GROUND } else { CopperContent::SIGNAL };
        config.stackup.set_copper_content(layer, content, &mut None);
    }
}

fn end_name(end: FeedEnd) -> &'static str {
    if end == FeedEnd::Entry { "In" } else { "Out" }
}

fn trace_cell(ui: &mut Ui, config: &mut ViaConfig, layer: usize, selected: &mut Option<usize>) {
    let now = FeedEnd::ALL.into_iter().find(|&end| config.feed_idx(end) == Some(layer));
    let mut picked = now;
    let combo = egui::ComboBox::from_id_salt(("via_design:trace", layer))
        .width(ui.available_width())
        .selected_text(now.map_or("–", end_name))
        .show_ui(ui, |ui| {
            for end in config.feeds_possible_on(layer) {
                let help = format!("Put the trace of port {} on this layer", end.port());
                ui.selectable_value(&mut picked, Some(end), end_name(end)).on_hover_text(help);
            }
        });
    name(&combo.response, format!("Trace on L{layer}"));
    select_with(&combo.response, layer, selected);
    if picked != now
        && let Some(end) = picked
    {
        config.set_feed_layer(end, layer);
    }
}

/// How the exit trace's width is chosen: without a setting of its own it is solved for the same target as an
/// automatic entry trace, or has a fixed one's width.
fn exit_width_mode(config: &ViaConfig) -> TraceWidth {
    match (config.exit_trace_width, config.trace_width) {
        (Some(width), _) => width,
        (None, auto @ TraceWidth::AutoTargetOhms(_)) => auto,
        (None, _) => TraceWidth::SameAsEntry,
    }
}

/// The width of the trace at `end`, and a menu for how it is chosen.
fn width_cell(
    ui: &mut Ui,
    config: &mut ViaConfig,
    end: FeedEnd,
    layer: usize,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) {
    let before = match end {
        FeedEnd::Entry => config.trace_width,
        FeedEnd::Exit => exit_width_mode(config),
    };
    let width_m = config.trace_width_at(end).unwrap_or(0.75e-3);
    let auto = TraceWidth::AutoTargetOhms(config.port_ohms);
    let entry = config.trace_width_symbol(FeedEnd::Entry);
    let same = (TraceWidth::SameAsEntry, format!("Same as {entry}"), "Whatever impedance that gives on this layer");
    let mut modes = vec![(
        auto,
        format!("Auto ({} Ω)", config.port_ohms),
        "Solve the width for the target impedance on this layer",
    )];
    modes.extend((end == FeedEnd::Exit).then_some(same));
    modes.push((TraceWidth::FixedM(width_m), "Custom".to_owned(), "Set the width yourself"));
    let is = |mode: &TraceWidth| std::mem::discriminant(mode) == std::mem::discriminant(&before);
    let now = modes.iter().find(|(mode, ..)| is(mode)).map_or("", |(_, label, _)| label);

    let mut setting = before;
    let unit = fields.unit;
    fields.watch_as(ui, Editing::TraceWidth { layer }, |ui| {
        ui.allocate_ui(vec2(ui.available_width() - ICON_WIDTH, theme::CONTROL_HEIGHT), |ui| {
            let is_own = matches!(before, TraceWidth::FixedM(_));
            let (response, edited) = length(ui, unit, is_own, width_m, 0.05e-3..=4.0e-3);
            name(&response, format!("Width on L{layer}"));
            select_with(&response, layer, selected);
            response.on_hover_text(now);
            if let Some(width_m) = edited {
                setting = TraceWidth::FixedM(width_m);
            }
        });
        let menu = ui.add(ui::icon_button(icons::ICON_ARROW_DROP_DOWN));
        let menu = menu.on_hover_text(format!("{now}. Click to change."));
        name(&menu, format!("Width mode on L{layer}"));
        select_with(&menu, layer, selected);
        egui::Popup::menu(&menu).show(|ui| {
            for (mode, label, help) in &modes {
                if ui.selectable_label(is(mode), label).on_hover_text(*help).clicked() && !is(mode) {
                    setting = *mode;
                }
            }
        });
    });
    if setting != before {
        match end {
            FeedEnd::Entry => {
                // The exit keeps the choice that its menu shows
                config.exit_trace_width = Some(exit_width_mode(config));
                config.trace_width = setting;
            }
            FeedEnd::Exit => config.exit_trace_width = Some(setting),
        }
    }
}

/// Whether there is a pad, and its diameter.
fn pad_cell(ui: &mut Ui, config: &mut ViaConfig, layer: usize, selected: &mut Option<usize>, fields: &mut Fields) {
    let is_needed = config.needs_pad(layer);
    let mut is_kept = is_needed || config.keeps_unused_pad(layer);
    let checkbox = ui.add_enabled_ui(!is_needed, |ui| ui::checkbox(ui, &mut is_kept, "")).inner;
    name(&checkbox, format!("Pad on L{layer}"));
    select_with(&checkbox, layer, selected);
    if checkbox.changed() {
        config.edit_layer(layer, |own| own.pad = Some(is_kept));
    }
    if is_needed {
        checkbox.on_disabled_hover_text("Needed: a trace joins the via here, or its barrel ends");
    } else if is_kept && !config.has_pad(layer) {
        checkbox.on_hover_text("Left out, as it would touch the ground copper: make the antipad wider than the pad");
    }
    if !config.has_pad(layer) {
        return;
    }
    let (is_own, problem, unit) =
        (config.has_own_pad_size(layer), fields.problem(config.pad_size_on(layer)), fields.unit);
    fields.watch_as(ui, Editing::LayerPad { layer }, |ui| {
        let diameter_m = config.pad_diameter_at(layer);
        let (response, edited) = ui::with_tone_outline(ui, problem.map(|_| Tone::Fail), |ui| {
            length(ui, unit, is_own, diameter_m, 0.2e-3..=2.5e-3)
        });
        let response = if let Some(why) = problem { response.on_hover_text(why) } else { response };
        name(&response, format!("Pad diameter on L{layer}"));
        select_with(&response, layer, selected);
        if edited.is_some() {
            config.edit_layer(layer, |own| own.pad_diameter_m = edited);
        }
    });
}

fn antipad_cell(ui: &mut Ui, config: &mut ViaConfig, layer: usize, selected: &mut Option<usize>, fields: &mut Fields) {
    let is_own = config.has_own_antipad(layer);
    let size = if is_own { ViaSearchParam::LayerAntipad(layer) } else { ViaSearchParam::AntipadDiameter };
    let (problem, unit) = (fields.problem(size), fields.unit);
    fields.watch_as(ui, Editing::LayerAntipad { layer }, |ui| {
        let diameter_m = config.antipad_diameter_at(layer);
        let (response, edited) = ui::with_tone_outline(ui, problem.map(|_| Tone::Fail), |ui| {
            length(ui, unit, is_own, diameter_m, 0.3e-3..=5.0e-3)
        });
        let response = if let Some(why) = problem { response.on_hover_text(why) } else { response };
        name(&response, format!("Antipad on L{layer}"));
        select_with(&response, layer, selected);
        if edited.is_some() {
            config.edit_layer(layer, |own| own.antipad_diameter_m = edited);
        }
    });
}

/// Whether the antipad of a pair is round or a slot.
fn shape_cell(ui: &mut Ui, config: &mut ViaConfig, layer: usize, selected: &mut Option<usize>, fields: &mut Fields) {
    let is_own = config.layers.get(&layer).is_some_and(|own| own.antipad_shape.is_some());
    fields.watch_as(ui, Editing::LayerAntipad { layer }, |ui| {
        let label = format!("Antipad shape on L{layer}");
        let (response, picked) = shape_combo(ui, &label, config.antipad_shape_at(layer), is_own);
        select_with(&response, layer, selected);
        if picked.is_some() {
            config.edit_layer(layer, |own| own.antipad_shape = picked);
        }
    });
}

fn gap_cell(ui: &mut Ui, config: &mut ViaConfig, layer: usize, selected: &mut Option<usize>, fields: &mut Fields) {
    let Some(gap_m) = config.antipad_gap_at(layer) else {
        return;
    };
    let is_own = config.has_own_antipad(layer);
    let unit = fields.unit;
    fields.watch_as(ui, Editing::PadGap { layer }, |ui| {
        let (response, edited) = length(ui, unit, is_own, gap_m, 0.05e-3..=3.0e-3);
        name(&response, format!("Gap on L{layer}"));
        select_with(&response, layer, selected);
        if let Some(gap_m) = edited {
            config.set_antipad_gap(layer, gap_m);
        }
    });
}

/// With at least three digits after the point, and a fourth if it isn't 0.
fn loss_text(tan: f64) -> String {
    let text = format!("{tan:.4}");
    text.strip_suffix('0').map_or(text.clone(), str::to_owned)
}

fn preset_label(preset: DielectricPreset) -> String {
    let (name, er, tan) = (preset.name(), preset.epsilon_r(), preset.loss_tangent());
    let loss = if tan > 0.0 { format!(", tan δ = {}", loss_text(tan.into())) } else { String::new() };
    format!("{name} (εr = {er:.2}{loss})")
}

/// Of the material that has these numbers.
fn material_name(epsilon_r: f32, loss_tangent: Option<f32>) -> String {
    let is_same = |p: &DielectricPreset| (p.epsilon_r(), p.loss_tangent()) == (epsilon_r, loss_tangent.unwrap_or(0.0));
    DielectricPreset::ALL.into_iter().find(is_same).map_or("Custom", DielectricPreset::name).to_owned()
}

fn dielectrics_ui(ui: &mut Ui, config: &mut ViaConfig, selected: &mut Option<usize>, fields: &mut Fields) {
    let layers = &config.stackup.layers;
    let rows: Vec<usize> = (0..layers.len()).filter(|&i| layers[i].is_dielectric()).collect();
    let (grid, _) = Grid::new(ui, &DIELECTRICS, HEADER_HEIGHT[0], None, rows.len());
    grid.header(ui, &DIELECTRICS, fields.unit);
    for (row, layer) in rows.into_iter().enumerate() {
        grid.row(ui, "Layer", row, layer, selected);
        grid.cell(ui, row, 0, |ui| layer_cell(ui, config, layer));
        let is_selected = *selected == Some(layer);
        let own = &mut config.stackup.layers[layer];
        let StackupLayerKind::Dielectric { epsilon_r, material, loss_tangent, .. } = &mut own.kind else {
            continue;
        };
        grid.cell(ui, row, 1, |ui| {
            let combo = egui::ComboBox::from_id_salt(("via_design:material", layer))
                .width(ui.available_width())
                .truncate()
                .selected_text(material.as_str())
                .show_ui(ui, |ui| {
                    let options = DielectricPreset::ALL;
                    let mut clicked = |p: &DielectricPreset| {
                        ui.selectable_label(material == p.name(), preset_label(*p)).clicked()
                    };
                    options.into_iter().filter(|preset| clicked(preset)).last()
                });
            name(&combo.response, format!("Material of L{layer}"));
            select_with(&combo.response, layer, selected);
            if let Some(preset) = combo.inner.flatten() {
                (*epsilon_r, *material) = (preset.epsilon_r(), preset.name().to_owned());
                *loss_tangent = Some(preset.loss_tangent()).filter(|tan| *tan > 0.0);
            }
        });
        grid.cell(ui, row, 4, |ui| {
            fields.watch_as(ui, Editing::Dielectric { layer }, |ui| {
                let response = number(ui, true, DragValue::new(epsilon_r).speed(0.05).range(1.0..=20.0));
                name(&response, format!("Dielectric constant of L{layer}"));
                select_with(&response, layer, selected);
                if response.changed() {
                    *material = material_name(*epsilon_r, *loss_tangent);
                }
            });
        });
        grid.cell(ui, row, 5, |ui| {
            fields.watch_as(ui, Editing::Dielectric { layer }, |ui| {
                let mut tan = loss_tangent.map_or(0.0, f64::from);
                let field = DragValue::new(&mut tan)
                    .speed(0.0002)
                    .range(0.0..=max_loss_tangent(f64::from(*epsilon_r)))
                    .custom_formatter(|tan, _| if tan > 0.0 { loss_text(tan) } else { String::new() })
                    .custom_parser(|text| if text.trim().is_empty() { Some(0.0) } else { text.trim().parse().ok() });
                let response = number(ui, true, field);
                name(&response, format!("Loss tangent of L{layer}"));
                select_with(&response, layer, selected);
                if response.changed() {
                    *loss_tangent = (tan > 0.0).then_some(tan as f32);
                    *material = material_name(*epsilon_r, *loss_tangent);
                }
            });
        });
        grid.cell(ui, row, 2, |ui| {
            let unit = fields.unit;
            fields.watch_as(ui, Editing::Dielectric { layer }, |ui| {
                let (response, edited) = length(ui, unit, true, own.thickness_m, 0.01e-3..=6.0e-3);
                name(&response, format!("Height of L{layer}"));
                select_with(&response, layer, selected);
                own.thickness_m = edited.unwrap_or(own.thickness_m);
            });
        });
        let param = ViaSearchParam::LayerThickness(layer);
        if is_selected || fields.tuned == Some(param) {
            grid.cell(ui, row, 3, |ui| tune_button(ui, config, param, fields));
        }
    }
}

#[cfg(test)]
mod tests {
    use egui::{accesskit::Role, pos2};
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;
    use crate::{Backdrill, ViaPreset, ViaSpan, ui::panels::{self, Spotlight}};

    struct State {
        config: ViaConfig,
        selected: Option<usize>,
        picked: Option<ViaSearchParam>,
        spotlight: Spotlight,
    }

    type Tables = Harness<'static, State>;

    fn harness(config: ViaConfig) -> Tables {
        let mut h = Harness::builder()
            .with_size([900.0, 1200.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, s: &mut State| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    let (config, selected) = (&mut s.config, &mut s.selected);
                    let (out, spotlight) =
                        panels::parameters_ui(ui, config, &mut LengthUnit::Mm, selected, None, true);
                    s.spotlight = spotlight;
                    s.picked = out.tuned.or(s.picked);
                },
                State { config, selected: None, picked: None, spotlight: Spotlight::default() },
            );
        h.run();
        h
    }

    fn click(h: &mut Tables, label: &str) {
        h.get_by_label(label).click();
        h.run();
    }

    /// Types `value` into the number called `label`.
    fn type_into(h: &mut Tables, label: &str, value: &str) {
        click(h, label);
        // The field holds the old number, all of it selected
        h.get_by_label(label).type_text(value);
        h.run();
        h.key_press(egui::Key::Enter);
        h.run();
    }

    fn pick(h: &mut Tables, menu: &str, choice: &str) {
        click(h, menu);
        h.get_by_role_and_label(Role::Button, choice).click();
        h.run();
    }

    fn has(h: &Tables, label: &str) -> bool {
        h.query_by_label(label).is_some()
    }

    #[test]
    fn looking_at_the_tables_changes_no_preset() {
        for (name, preset) in ViaConfig::presets() {
            let h = harness(preset.clone());
            assert_eq!(h.state().config, preset, "{name}");
        }
    }

    #[test]
    fn the_drawing_and_the_tables_line_up_with_the_titles_of_the_panels() {
        let h = harness(ViaConfig::stub_6layer_default());
        let left = |label: &str| h.get_by_label(label).rect().left();
        let edge = left("Layer L0");
        for row in ["Traces on L0", "Layer L1"] {
            assert_eq!(left(row), edge, "the rows of all tables reach the edge");
        }
        // A row of one table is another than that of the same layer in the other
        let mut h = h;
        for row in ["Layer L4", "Traces on L0", "Layer L4", "Traces on L4", "Layer L0"] {
            click(&mut h, row);
            assert_eq!(h.state().selected, row.rsplit('L').next().unwrap().parse().ok(), "{row}");
        }
        let left = |label: &str| h.get_by_label(label).rect().left();
        assert_eq!(left("L1 in the drawing"), edge + PADDING);
        let title = left("Copper Layers and Signal Via");
        assert!((title - edge - PADDING).abs() < 1.0, "title at {title}");
    }

    #[test]
    fn the_antipad_and_pad_of_one_layer_are_set_and_given_up_again() {
        let start = ViaConfig { unused_pads: false, ..ViaConfig::stub_6layer_default() };
        let mut h = harness(start.clone());
        let layer = start.antipad_layers()[1];
        type_into(&mut h, &format!("Antipad on L{layer}"), "1.3");
        assert_eq!(h.state().selected, Some(layer), "its row is selected");
        let config = &h.state().config;
        assert!((config.antipad_diameter_at(layer) - 1.3e-3).abs() < 1e-12);
        assert_eq!(config.antipad_diameter_m, start.antipad_diameter_m, "the others keep theirs");

        type_into(&mut h, &format!("Gap on L{layer}"), "0.4");
        let config = &h.state().config;
        assert!((config.antipad_diameter_at(layer) - start.drill_diameter_m - 0.8e-3).abs() < 1e-12);
        let own_m = config.antipad_diameter_at(layer);
        click(&mut h, &format!("Pad on L{layer}"));
        let config = &h.state().config;
        assert!(config.has_pad(layer));
        assert_eq!(config.antipad_diameter_at(layer), own_m);
        type_into(&mut h, &format!("Pad diameter on L{layer}"), "0.7");
        let config = &h.state().config;
        assert!((config.pad_diameter_at(layer) - 0.7e-3).abs() < 1e-12);
        assert_eq!(config.pad_diameter_m, start.pad_diameter_m, "the others keep theirs");

        click(&mut h, &format!("Reset L{layer}"));
        assert_eq!(h.state().config, start);
        assert!(!has(&h, &format!("Reset L{layer}")), "nothing is left to give up");
    }

    #[test]
    fn each_antipad_of_a_pair_has_its_own_shape() {
        let start = ViaConfig::from_preset(ViaPreset::FourLayerDifferential);
        let planes = start.antipad_layers();
        let mut h = harness(start.clone());
        pick(&mut h, &format!("Antipad shape on L{}", planes[1]), "slot");
        assert_eq!(h.state().config.slot_layers(), planes[1..2]);
        assert_eq!(h.state().config.antipad_shape, AntipadShape::Round, "that of the others");
        assert_eq!(h.state().selected, Some(planes[1]));

        // The Default row leaves layers with a shape of their own alone
        pick(&mut h, &format!("Antipad shape on L{}", planes[0]), "round");
        pick(&mut h, "Default antipad shape", "slot");
        assert_eq!(h.state().config.slot_layers(), planes[1..]);
        click(&mut h, &format!("Layer L{}", planes[1]));
        click(&mut h, &format!("Reset L{}", planes[1]));
        assert!(!h.state().config.layers.get(&planes[1]).is_some_and(|own| own.antipad_shape.is_some()));

        let single = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        assert!(!has(&single, "Antipad shape on L2") && !has(&single, "Default antipad shape"));
    }

    #[test]
    fn the_default_row_sets_the_layers_without_their_own() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        type_into(&mut h, "Antipad on L2", "1.3");
        type_into(&mut h, "Pad diameter on L6", "0.7");
        let selected = h.state().selected;
        type_into(&mut h, "Default antipad", "1.2");
        type_into(&mut h, "Default pad diameter", "0.5");
        let config = &h.state().config;
        let mm = |m: f64| (m * 1e5).round() / 100.0;
        assert_eq!([2, 4].map(|i| mm(config.antipad_diameter_at(i))), [1.3, 1.2]);
        assert_eq!([0, 6].map(|i| mm(config.pad_diameter_at(i))), [0.5, 0.7]);
        assert_eq!(h.state().selected, selected, "it is no layer");

        assert!(!h.state().config.has_pad(2));
        click(&mut h, "Default for unused pads");
        assert!(h.state().config.has_pad(2) && h.state().config.has_pad(4));
        for (button, param) in
            [("Tune Dp", ViaSearchParam::PadDiameter), ("Tune Da", ViaSearchParam::AntipadDiameter)]
        {
            click(&mut h, button);
            assert_eq!(h.state().picked, Some(param));
        }
    }

    #[test]
    fn each_layer_has_only_the_cells_that_mean_something() {
        let mut config = ViaConfig::stub_6layer_default();
        config.backdrill_bottom = Some(Backdrill::for_drill(config.drill_diameter_m));
        let h = harness(config.clone());
        let last_plane = *config.antipad_layers().last().unwrap();
        assert!(!config.has_barrel(last_plane));
        assert!(has(&h, &format!("Antipad on L{last_plane}")), "the drill still passes it");
        for gone in ["Pad", "Pad diameter", "Gap", "Pour", "Trace", "Width"] {
            assert!(!has(&h, &format!("{gone} on L{last_plane}")), "{gone}");
        }
        // A trace joins the via there, so its pad stays
        let mut h = harness(config.clone());
        click(&mut h, "Pad on L0");
        assert_eq!(h.state().config, config);
        for (layer, is_copper) in config.stackup.layers.iter().map(|l| l.is_copper()).enumerate() {
            assert_eq!(has(&h, &format!("Thickness of L{layer}")), is_copper, "L{layer}");
            assert_eq!(has(&h, &format!("Height of L{layer}")), !is_copper, "L{layer}");
        }
    }

    #[test]
    fn traces_and_pour_are_put_on_other_layers() {
        let mut h = harness(ViaConfig::stub_6layer_default());
        pick(&mut h, "Trace on L10", "Out");
        assert_eq!((h.state().config.entry_layer, h.state().config.exit_layer), (0, 10));
        assert!(has(&h, "Width on L10") && !has(&h, "Width on L4"));
        pick(&mut h, "Trace on L4", "In");
        assert_eq!((h.state().config.entry_layer, h.state().config.exit_layer), (4, 10));

        assert!(!has(&h, "Antipad on L10"));
        click(&mut h, "Pour on L10");
        assert_eq!(h.state().config.pour_layer_indices(), [10]);
        assert!(has(&h, "Antipad on L10"), "the pour is open round the via");
        click(&mut h, "Pour on L10");
        assert!(h.state().config.pour_layer_indices().is_empty());
        h.state().config.validate().unwrap();
    }

    #[test]
    fn trace_widths_are_set_apart_or_together() {
        let config = ViaConfig::from_preset(ViaPreset::FourLayerToInner);
        let mut h = harness(config.clone());
        let widths = |c: &ViaConfig| FeedEnd::ALL.map(|end| c.trace_width_at(end).unwrap());
        let start = widths(&config);
        assert!(start[1] < start[0], "the stripline is narrower: {start:?}");
        // The preset solves each trace on its own layer
        let exit = format!("Width mode on L{}", config.exit_layer);
        pick(&mut h, &exit, "Same as W0");
        assert_eq!(h.state().config.exit_trace_width, Some(TraceWidth::SameAsEntry));
        assert_eq!(widths(&h.state().config), [start[0]; 2], "the very same width");
        pick(&mut h, &exit, "Custom");
        assert_eq!(h.state().config.exit_trace_width, Some(TraceWidth::FixedM(start[0])));
        pick(&mut h, &exit, "Auto (50 Ω)");
        assert_eq!(widths(&h.state().config), start);

        // A width typed in is the trace's own, and leaves the exit on Auto, also when it had no setting
        h.state_mut().config.exit_trace_width = None;
        h.run();
        type_into(&mut h, "Width on L0", "0.5");
        let config = &h.state().config;
        assert!(matches!(config.trace_width, TraceWidth::FixedM(w) if (w - 0.5e-3).abs() < 1e-12));
        assert_eq!(config.exit_trace_width, Some(TraceWidth::AutoTargetOhms(50.0)));
        assert_eq!(widths(config)[1], start[1]);
        // "Same as W0" goes along with it
        pick(&mut h, &exit, "Same as W0");
        assert_eq!(widths(&h.state().config)[1], widths(&h.state().config)[0]);
    }

    #[test]
    fn the_gaps_of_the_traces_are_set_apart_or_together() {
        let config = ViaConfig::from_preset(ViaPreset::FourLayerToInnerDifferential);
        let exit = config.exit_layer;
        let mut h = harness(config);
        let gaps = |h: &Tables| {
            let c = &h.state().config;
            let um = |gap: Option<f64>| (gap.unwrap() * 1e6).round();
            FeedEnd::ALL.map(|end| [um(c.trace_gap_at(end)), um(c.coplanar_gap_at(end))])
        };
        let [start, _] = gaps(&h);
        // The exit follows until it is edited, and then keeps its own
        type_into(&mut h, "Pair gap on L0", "0.31");
        type_into(&mut h, "Pour gap on L0", "0.32");
        assert_eq!(gaps(&h), [[310.0, 320.0]; 2]);
        let reset = format!("Reset the gaps on L{exit}");
        assert!(!has(&h, &reset));
        type_into(&mut h, &format!("Pair gap on L{exit}"), "0.41");
        type_into(&mut h, &format!("Pour gap on L{exit}"), "0.42");
        type_into(&mut h, "Pair gap on L0", &format!("{}", start[0] * 1e-3));
        assert_eq!(gaps(&h), [[start[0], 320.0], [410.0, 420.0]]);
        assert_eq!(h.state().selected, Some(0));
        click(&mut h, &reset);
        assert_eq!(gaps(&h), [[start[0], 320.0]; 2]);
        for (end, layer) in [(FeedEnd::Entry, 0), (FeedEnd::Exit, exit)] {
            click(&mut h, &format!("Tune S{layer}"));
            assert_eq!(h.state().picked, Some(ViaSearchParam::TraceGap(end)));
        }

        // A single trace on a layer without pour has only its width
        h.state_mut().config = ViaConfig::stub_6layer_default();
        h.run();
        assert!(has(&h, "Width on L0"));
        assert!(!has(&h, "Pair gap on L0") && !has(&h, "Pour gap on L0"));
    }

    #[test]
    fn the_copper_has_loss_and_a_roughness_or_neither() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        assert_eq!(h.state().config.copper_roughness_m, Some(0.0));
        type_into(&mut h, "Roughness, traces", "2.5");
        assert!((h.state().config.copper_roughness_m.unwrap() - 2.5e-6).abs() < 1e-12);
        h.state().config.validate().unwrap();
        click(&mut h, "Copper loss (2.5D)");
        assert_eq!(h.state().config.copper_roughness_m, None);
        assert!(h.query_by_label("Roughness, traces").is_none());
        click(&mut h, "Copper loss (2.5D)");
        assert_eq!(h.state().config.copper_roughness_m, Some(0.0));
    }

    #[test]
    fn a_dielectric_has_its_height_and_material() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        type_into(&mut h, "Height of L3", "0.7");
        assert!((h.state().config.stackup.layers[3].thickness_m - 0.7e-3).abs() < 1e-12);
        let preset = DielectricPreset::Rogers4350B;
        pick(&mut h, "Material of L3", "RO4350B (εr = 3.48, tan δ = 0.0037)");
        let material = |h: &Tables| match &h.state().config.stackup.layers[3].kind {
            StackupLayerKind::Dielectric { epsilon_r, material, loss_tangent, .. } => {
                (*epsilon_r, *loss_tangent, material.clone())
            }
            StackupLayerKind::Copper { .. } => panic!("L3 is a dielectric"),
        };
        assert_eq!(material(&h), (preset.epsilon_r(), Some(preset.loss_tangent()), preset.name().to_owned()));
        type_into(&mut h, "Dielectric constant of L3", "3.1");
        assert_eq!(material(&h), (3.1, Some(0.0037), "Custom".to_owned()), "the loss that is shown stays");
        type_into(&mut h, "Loss tangent of L3", "0.012");
        assert_eq!(material(&h), (3.1, Some(0.012), "Custom".to_owned()));
        h.state().config.validate().unwrap();
        // Not more than fits the dielectric constant
        type_into(&mut h, "Loss tangent of L3", "2");
        assert!(material(&h).1.unwrap() < 0.45);
        h.state().config.validate().unwrap();
        pick(&mut h, "Material of L3", "Air (εr = 1.00)");
        assert_eq!(material(&h), (1.0, None, "Air".to_owned()));
        pick(&mut h, "Material of L3", "FR-4 (εr = 4.40, tan δ = 0.020)");
        assert_eq!(material(&h).1, Some(0.02));
        // Its numbers typed in are the same material
        type_into(&mut h, "Loss tangent of L3", "0.015");
        assert_eq!(material(&h).2, "Custom");
        type_into(&mut h, "Loss tangent of L3", "0.02");
        assert_eq!(material(&h), (4.4, Some(0.02), "FR-4".to_owned()));
        // An empty field is no loss
        click(&mut h, "Loss tangent of L3");
        h.key_press(egui::Key::Backspace);
        h.run();
        h.key_press(egui::Key::Enter);
        h.run();
        assert_eq!(material(&h).1, None);
    }

    #[test]
    fn a_selected_layer_has_the_buttons_that_tune_its_sizes() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        assert!(!has(&h, "Tune H3") && has(&h, "Tune Dp"));
        click(&mut h, "L3 in the drawing");
        assert_eq!(h.state().selected, Some(3));
        click(&mut h, "Tune H3");
        assert_eq!(h.state().picked, Some(ViaSearchParam::LayerThickness(3)));
        click(&mut h, "L2 in the drawing");
        assert!(!has(&h, "Tune H3"));
        click(&mut h, "Tune Da L2");
        assert_eq!(h.state().picked, Some(ViaSearchParam::LayerAntipad(2)));
        assert!(!has(&h, "Tune Dp L2") && !has(&h, "Pad diameter on L2"), "no pad there");
        click(&mut h, "L6 in the drawing");
        click(&mut h, "Tune Dp L6");
        assert_eq!(h.state().picked, Some(ViaSearchParam::LayerPad(6)));
    }

    #[test]
    fn the_ends_of_the_drill_are_dragged_between_layers() {
        let mut h = harness(ViaConfig::stub_6layer_default());
        assert!(!has(&h, "Start of the drill"), "the entry is on the top layer");
        let drag = |h: &mut Tables, to: &str| {
            let from = h.get_by_label("End of the drill").rect().center();
            let to = pos2(from.x, h.get_by_label(to).rect().center().y);
            h.drag_at(from);
            h.run_steps(2);
            h.hover_at(to);
            h.run_steps(2);
            h.drop_at(to);
            h.run();
        };
        drag(&mut h, "Layer L6");
        assert_eq!(h.state().config.drill, ViaSpan::Layers { top: 0, bottom: 6 });
        drag(&mut h, "Layer L2");
        assert_eq!(h.state().config.drill, ViaSpan::Layers { top: 0, bottom: 4 }, "it has to reach the exit");
        drag(&mut h, "Layer L10");
        assert_eq!(h.state().config.drill, ViaSpan::Through);
    }

    #[test]
    fn the_drawing_has_both_vias_of_a_pair() {
        let single = harness(ViaConfig::stub_6layer_default());
        let second = "End of the drill, second via";
        assert!(has(&single, "End of the drill") && !has(&single, second));

        let mut h = harness(ViaConfig::stub_6layer_default().with_differential(true));
        let ends = ["End of the drill", second].map(|end| h.get_by_label(end).rect().center());
        assert!(ends[0].x + 40.0 < ends[1].x && ends[0].y == ends[1].y, "{ends:?}");
        let to = pos2(ends[1].x, h.get_by_label("Layer L6").rect().center().y);
        h.drag_at(ends[1]);
        h.run_steps(2);
        h.hover_at(to);
        h.run_steps(2);
        h.drop_at(to);
        h.run();
        assert_eq!(h.state().config.drill, ViaSpan::Layers { top: 0, bottom: 6 }, "either moves both");
    }

    #[test]
    fn the_drill_is_set_below_the_copper_layers() {
        let mut h = harness(ViaConfig::stub_6layer_default());
        let top = |h: &Tables, label: &str| h.get_by_label(label).rect().top();
        for field in ["Drill Ø, signal via", "Drilled, signal via", "Backdrill bottom"] {
            assert!(top(&h, "Layer L10") < top(&h, field) && top(&h, field) < top(&h, "Dielectrics"), "{field}");
        }
        click(&mut h, "Backdrill bottom");
        assert!(h.state().config.backdrill_bottom.is_some() && has(&h, "Stub left, bottom"));
        h.state_mut().config.drill = ViaSpan::Layers { top: 0, bottom: 4 };
        h.run_steps(3);
        assert!(!has(&h, "Backdrill bottom"), "no stub is left");
        assert!(has(&h, "To, signal via") && h.state().config.backdrill_bottom.is_none());
    }

    #[test]
    fn a_symbol_goes_under_its_title_in_a_narrow_column() {
        let h = harness(ViaConfig::stub_6layer_default());
        assert!(has(&h, "Antipad Da") && has(&h, "Pad Dp"));
        let mut h = h;
        h.set_size(vec2(400.0, 1200.0));
        h.run();
        assert!(!has(&h, "Antipad Da") && has(&h, "Antipad") && has(&h, "Da (mm)"));
        assert!(has(&h, "Pour"), "a title without a symbol stays");
    }

    #[test]
    fn all_columns_of_the_dielectrics_fit_a_narrow_window() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        for width in [360.0, 500.0, 900.0] {
            h.set_size(vec2(width, 1200.0));
            h.run();
            let cell = h.get_by_label("Loss tangent of L3").rect();
            assert!(cell.right() < width && cell.width() >= 50.0, "{width}: {cell}");
        }
    }

    #[test]
    fn the_preview_follows_the_cell_being_dragged() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        for (label, editing) in [
            ("Default antipad", Editing::AntipadDiameter),
            ("Default pad diameter", Editing::PadDiameter),
            ("Antipad on L2", Editing::LayerAntipad { layer: 2 }),
            ("Gap on L2", Editing::PadGap { layer: 2 }),
            ("Pad diameter on L6", Editing::LayerPad { layer: 6 }),
            ("Width on L0", Editing::TraceWidth { layer: 0 }),
            ("Pour gap on L6", Editing::PourGap { layer: 6 }),
            ("Thickness of L2", Editing::CopperThickness { layer: 2 }),
            ("Height of L3", Editing::Dielectric { layer: 3 }),
        ] {
            let at = h.get_by_label(label).rect().center();
            h.drag_at(at);
            h.run_steps(2);
            h.hover_at(at + vec2(9.0, 0.0));
            h.run_steps(2);
            assert_eq!(h.state().spotlight.editing, Some(editing), "{label}");
            h.drop_at(at + vec2(9.0, 0.0));
            h.run();
            assert_eq!(h.state().spotlight.editing, None, "{label}");
        }
    }

    #[test]
    fn a_size_that_can_not_be_made_says_why() {
        let mut h = harness(ViaConfig::from_preset(ViaPreset::FourLayer));
        let why = "The drill is wider than the pad";
        for (drill, is_wrong) in [("0.3", false), ("0.9", true)] {
            type_into(&mut h, "Drill Ø, signal via", drill);
            for label in ["Drill Ø, signal via", "Default pad diameter"] {
                h.get_by_label(label).hover();
                h.run_steps(60);
                assert_eq!(h.query_all_by_label(why).count() > 0, is_wrong, "{drill}: {label}");
                h.hover_at(pos2(1.0, 1.0));
                h.run_steps(60);
            }
        }
    }
}
