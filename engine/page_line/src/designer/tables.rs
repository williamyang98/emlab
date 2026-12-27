//! The tables of the sizes: the traces, the copper layers and the dielectrics.
//!
//! A layer has the same number here as in the list of layers, and is selected in both at once.

use egui::{DragValue, Label, Response, RichText, Ui, vec2};
use line_design::{LineConfig, TraceEtch};
use pcb_stackup::LengthUnit;
use rf_math::LineParam;
use visualiser_ui::ui::{
    self, Spotlight,
    cells::{ICON_WIDTH, copper_loss_ui, name},
    icons,
    layer_table::{
        COPPER_THICKNESS, Column, DielectricsTable, Grid, HEADER_HEIGHT, Unit, copper_thickness, is_edited,
        layer_cell, length, number, select_with, size_unit_picker, table,
    },
    theme,
};

use super::Searching;

/// What the fields of the tables and panels share.
pub(super) struct Fields {
    pub unit: LengthUnit,
    pub searching: Searching,
    /// The size whose search button was clicked.
    pub clicked: Option<LineParam>,
    /// The symbol of the size in use, which the drawing of the board marks.
    pub spotlight: Spotlight<String>,
}

/// The button that finds the size that `param` stands for.
pub(super) fn search_button(ui: &mut Ui, line: &LineConfig, param: LineParam, fields: &mut Fields) {
    // Between the icon and the edges, to be no wider than its place
    ui.spacing_mut().button_padding.x = 2.0;
    let mut button = ui::icon_button(icons::ICON_SEARCH);
    if fields.searching.param == Some(param) {
        button = button.fill(ui.visuals().selection.bg_fill);
    }
    let symbol = line.param_symbol(param);
    let size = [ICON_WIDTH, theme::CONTROL_HEIGHT];
    let response = ui.add_enabled_ui(fields.searching.can_start, |ui| ui.add_sized(size, button)).inner;
    let response = response.on_hover_text(format!("Find {symbol} for the target"));
    name(&response, format!("Find {symbol}"));
    if response.clicked() {
        fields.clicked = Some(param);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum TraceColumn {
    Layer,
    Width,
    PairGap,
    Offset,
    TopWidth,
    Angle,
}

/// The columns that mean something for `line`.
fn trace_columns(line: &LineConfig) -> (Vec<TraceColumn>, Vec<Column>) {
    let size = |title, help| Column { title, unit: Unit::Size, help, width: [72.0, 110.0] };
    let columns = [
        (
            true,
            TraceColumn::Layer,
            Column { title: "Layer", unit: Unit::None, help: "Its number in the stackup", width: [24.0, 130.0] },
        ),
        (true, TraceColumn::Width, size("Width W", "Width of a trace at the bottom of its copper")),
        (line.has_pair_per_layer(), TraceColumn::PairGap, size("Gap S", "Between the edges of the traces of a layer")),
        (
            line.broadside.is_some(),
            TraceColumn::Offset,
            size("Offset BS", "Sideways distance from the centre of an upper trace to that of the trace below it"),
        ),
        (
            true,
            TraceColumn::TopWidth,
            Column {
                title: "Top W0",
                unit: Unit::Size,
                help: "Width of a trace at the top of its copper, which etching makes narrower. Grey follows from the \
                       angle; edit it to set the width instead. Guards get the same slope.",
                width: [54.0, 90.0],
            },
        ),
        (
            true,
            TraceColumn::Angle,
            Column {
                title: "Angle θ",
                unit: Unit::Degrees,
                help: "Of the sides of the traces and guards. 90° is upright, and 65° to 75° is usual for etched \
                       copper. It stays when the width changes. Grey follows from the top width; edit it to set the \
                       angle instead.",
                width: [54.0, 90.0],
            },
        ),
    ];
    columns.into_iter().filter(|(is_shown, ..)| *is_shown).map(|(_, kind, column)| (kind, column)).unzip()
}

/// The traces, with a row for each layer that has some.
pub(super) fn traces_ui(
    ui: &mut Ui,
    line: &mut LineConfig,
    unit: &mut LengthUnit,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) {
    ui::title_bar(ui, "Traces", |ui| size_unit_picker(ui, unit));
    fields.unit = *unit;
    table(ui, "line:traces", |ui| {
        let (kinds, columns) = trace_columns(line);
        let layers = line.signal_layers().unwrap_or_else(|_| vec![line.signal_layer_index]);
        let (grid, _) = Grid::new(ui, &columns, HEADER_HEIGHT[1], None, layers.len());
        grid.header(ui, &columns, fields.unit);
        for (row, &layer) in layers.iter().enumerate() {
            grid.row(ui, "Traces on", row, layer, selected);
            for (column, kind) in kinds.iter().enumerate() {
                grid.cell(ui, row, column, |ui| match kind {
                    TraceColumn::Layer if layer < line.stackup.layers.len() => layer_cell(ui, &line.stackup, layer),
                    TraceColumn::Layer => {}
                    // The offset is that of the lower traces. All else is the same on both layers
                    TraceColumn::Offset if row > 0 => {
                        param_cell(ui, line, LineParam::BroadsideOffset, layer, selected, fields);
                    }
                    TraceColumn::Offset => {}
                    _ if row > 0 => same_cell(ui, line, *kind, fields.unit),
                    TraceColumn::Width => param_cell(ui, line, LineParam::TraceWidth, layer, selected, fields),
                    TraceColumn::PairGap => param_cell(ui, line, LineParam::PairGap, layer, selected, fields),
                    TraceColumn::TopWidth | TraceColumn::Angle => {
                        etch_cell(ui, line, *kind == TraceColumn::Angle, layer, selected, fields);
                    }
                });
            }
        }
    });
    // The top is never wider than the bottom
    let width_m = line.trace_bottom_width_m();
    if let TraceEtch::TopWidthM(top_m) = &mut line.trace_etch {
        *top_m = top_m.min(width_m);
    }
    ui::panel_body(ui, |ui| copper_loss_ui(ui, &mut line.copper_roughness_m, "2D"));
}

/// The range that a length can be set to by hand.
pub(super) fn range_m(param: LineParam) -> std::ops::RangeInclusive<f64> {
    match param {
        LineParam::BroadsideOffset => 0.0..=5.0e-3,
        LineParam::PairGap => 0.05e-3..=5.0e-3,
        LineParam::GuardGap => 0.05e-3..=4.0e-3,
        _ => 0.05e-3..=8.0e-3,
    }
}

/// The value of `param` without the least that a search starts from.
fn length_m(line: &LineConfig, param: LineParam) -> Option<f64> {
    match (param, line.broadside) {
        (LineParam::BroadsideOffset, Some(broadside)) => Some(broadside.offset_m),
        _ => line.param_value(param),
    }
}

/// The length that `param` stands for, and the button that finds it.
fn param_cell(
    ui: &mut Ui,
    line: &mut LineConfig,
    param: LineParam,
    layer: usize,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) {
    let Some(value_m) = length_m(line, param) else { return };
    let symbol = line.param_symbol(param);
    let unit = fields.unit;
    let edited = fields.spotlight.watch(ui, symbol.clone(), |ui| {
        let size = vec2(ui.available_width() - ICON_WIDTH, theme::CONTROL_HEIGHT);
        ui.allocate_ui(size, |ui| {
            let (response, edited) = length(ui, unit, true, value_m, range_m(param));
            name(&response, format!("{symbol} on L{layer}"));
            select_with(&response, layer, selected);
            edited
        })
        .inner
    });
    if let Some(value_m) = edited {
        line.set_param(param, value_m);
    }
    search_button(ui, line, param, fields);
}

/// A size of the lower of two layers of traces, which is that of the upper one.
fn same_cell(ui: &mut Ui, line: &LineConfig, kind: TraceColumn, unit: LengthUnit) {
    let size = |value_m: f64| format!("{:.3}", unit.from_m(value_m));
    let text = match kind {
        TraceColumn::Width => size(line.trace_bottom_width_m()),
        TraceColumn::PairGap => size(line.param_value(LineParam::PairGap).unwrap_or_default()),
        TraceColumn::TopWidth => size(line.trace_top_width_m()),
        TraceColumn::Angle => format!("{:.1}", line.trace_etch_angle_deg()),
        TraceColumn::Layer | TraceColumn::Offset => return,
    };
    ui.add_space(4.0);
    ui.add(Label::new(RichText::new(text).weak()).selectable(false)).on_hover_text("The same as on the layer above");
}

/// The slope of the sides, as the width at the top or as an angle. The one that follows from the other is grey.
fn etch_cell(
    ui: &mut Ui,
    line: &mut LineConfig,
    is_angle: bool,
    layer: usize,
    selected: &mut Option<usize>,
    fields: &mut Fields,
) {
    let is_own = is_angle == matches!(line.trace_etch, TraceEtch::AngleDeg(_));
    let hover = line.trace_etch_factor().map(|factor| format!("Etch factor {factor:.2}"));
    let finish = |response: Response, label: &str, selected: &mut Option<usize>| {
        name(&response, format!("{label} on L{layer}"));
        select_with(&response, layer, selected);
        let response = match hover {
            Some(text) => response.on_hover_text(text),
            None => response,
        };
        response.on_disabled_hover_text("Copper without thickness has no sides");
    };
    let has_sides = line.signal_thickness_m() > 1e-12;
    let unit = fields.unit;
    fields.spotlight.watch(ui, "W0".to_owned(), |ui| {
        ui.add_enabled_ui(has_sides, |ui| {
            if is_angle {
                let before = line.trace_etch_angle_deg();
                let mut degrees = before;
                let field = DragValue::new(&mut degrees).speed(0.5).range(30.0..=90.0).fixed_decimals(1);
                let response = number(ui, is_own, field);
                if is_edited(&response, before, degrees, 1) {
                    line.trace_etch = TraceEtch::AngleDeg(degrees);
                }
                finish(response, "Angle", selected);
            } else {
                let width_m = line.trace_bottom_width_m();
                let range = 0.005e-3_f64.min(width_m)..=width_m;
                let (response, edited) = length(ui, unit, is_own, line.trace_top_width_m(), range);
                if let Some(top_m) = edited {
                    line.trace_etch = TraceEtch::TopWidthM(top_m);
                }
                finish(response, "Top width", selected);
            }
        });
    });
}

/// The thickness of every copper layer, and what the layer is for.
pub(super) fn copper_ui(ui: &mut Ui, line: &mut LineConfig, selected: &mut Option<usize>, fields: &mut Fields) {
    let columns = [
        Column { title: "Layer", unit: Unit::None, help: "Its number in the stackup", width: [90.0, 180.0] },
        COPPER_THICKNESS,
        Column { title: "Use", unit: Unit::None, help: "What the line has on this layer", width: [70.0, 190.0] },
    ];
    ui::title_bar(ui, "Copper Layers", |_| ());
    table(ui, "line:copper", |ui| {
        let traces = line.signal_layers().unwrap_or_default();
        let layers = line.stackup.copper_indices();
        let (grid, _) = Grid::new(ui, &columns, HEADER_HEIGHT[0], None, layers.len());
        grid.header(ui, &columns, fields.unit);
        for (row, layer) in layers.into_iter().enumerate() {
            grid.row(ui, "Layer", row, layer, selected);
            grid.cell(ui, row, 0, |ui| layer_cell(ui, &line.stackup, layer));
            grid.cell(ui, row, 1, |ui| {
                let symbol = line.param_symbol(LineParam::LayerThickness(layer));
                fields.spotlight.watch(ui, symbol, |ui| copper_thickness(ui, &mut line.stackup, layer, selected));
            });
            let content = &line.stackup.layers[layer];
            let has_traces = traces.contains(&layer);
            let text = match (has_traces, line.coplanar_guard.is_some(), content.is_signal()) {
                (true, true, _) => "Traces and guards",
                (true, false, _) => "Traces",
                (false, _, true) => "Empty",
                (false, _, false) => "Ground",
            };
            grid.cell(ui, row, 2, |ui| ui.add(Label::new(RichText::new(text).weak()).selectable(false)));
        }
    });
}

/// The material, height and εr of every dielectric, with the buttons that find the last two.
pub(super) fn dielectrics_ui(ui: &mut Ui, line: &mut LineConfig, selected: &mut Option<usize>, fields: &mut Fields) {
    use DielectricsTable as Table;
    ui::title_bar(ui, "Dielectrics", |_| ());
    table(ui, "line:dielectrics", |ui| {
        let Table { grid, layers } = Table::show(ui, &mut line.stackup, fields.unit, selected, true);
        for (row, layer) in layers.into_iter().enumerate() {
            let [height, epsilon_r] = [LineParam::LayerThickness(layer), LineParam::LayerEpsilonR(layer)];
            for (column, button, param) in
                [(Table::HEIGHT, Table::HEIGHT_BUTTON, height), (Table::EPSILON_R, Table::EPSILON_R_BUTTON, epsilon_r)]
            {
                fields.spotlight.note(ui, grid.rect(row, column), line.param_symbol(param));
                grid.cell(ui, row, button, |ui| search_button(ui, line, param, fields));
            }
        }
    });
}
