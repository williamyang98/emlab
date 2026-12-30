//! The tables of the sizes: the traces, the copper layers, the hatched planes and the dielectrics. They share their
//! columns, so that all fields line up.
//!
//! A layer has the same number here as in the list of layers, and is selected in both at once.

use egui::{DragValue, Label, Response, RichText, Ui};
use line_design::{HatchAngle, LineConfig, PlaneHatch, TraceEtch};
use pcb_stackup::LengthUnit;
use rf_math::LineParam;
use transmission_line_3d::LineSize;
use visualiser_ui::ui::{
    self, Spotlight,
    cells::{ICON_WIDTH, copper_loss_ui, name},
    icons,
    layer_table::{
        COPPER_THICKNESS, Column, DielectricsTable, Grid, Place, Unit, copper_thickness, is_edited, layer_cell, length,
        name_cell, number, select_with, size_unit_picker, table,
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
    /// The size in use, which the drawing of the board shows.
    pub spotlight: Spotlight<LineSize>,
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
    let why_not = match fields.searching.param {
        Some(_) => "2D is looking for a size",
        None => "This line can't be solved. Impedance says why",
    };
    let response = response
        .on_hover_text(format!("Find the {symbol} that gives the target impedance in 2D. It only changes that size"))
        .on_disabled_hover_text(why_not);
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

fn layer_column(help: &'static str) -> Column {
    Column::shared("Layer", Unit::None, help)
}

/// The columns that mean something for `line`.
fn trace_columns(line: &LineConfig) -> (Vec<TraceColumn>, Vec<Column>) {
    let size = |title, help| Column::shared(title, Unit::Size, help);
    let columns = [
        (true, TraceColumn::Layer, layer_column("Its number in the stackup")),
        (
            true,
            TraceColumn::Width,
            size("Width W", "Width of a trace at the bottom of its copper. A wider one has a lower impedance"),
        ),
        (
            line.has_pair_per_layer(),
            TraceColumn::PairGap,
            size("Gap S", "Between the edges of the traces of a layer. Closer ones have a lower differential impedance"),
        ),
        (
            line.broadside.is_some(),
            TraceColumn::Offset,
            size("Offset BS", "Sideways distance from the centre of an upper trace to that of the trace below it"),
        ),
        (
            true,
            TraceColumn::TopWidth,
            size(
                "Top W0",
                "Width of a trace at the top of its copper, which etching makes narrower. Grey follows from the angle; \
                 edit it to set the width instead. Guards get the same slope.",
            ),
        ),
        (
            true,
            TraceColumn::Angle,
            Column::shared(
                "Angle θ",
                Unit::Degrees,
                "Of the sides of the traces and guards. 90° is upright, and 65° to 75° is usual for etched copper. It \
                 stays when the width changes. Grey follows from the top width; edit it to set the angle instead.",
            ),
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
        let places: Vec<_> =
            (0..columns.len()).map(|i| i.checked_sub(1).map_or(Place::Layer, Place::Field)).collect();
        let grid = Grid::shared(ui, &columns, &places, layers.len());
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
                let param = match kind {
                    TraceColumn::Width => LineParam::TraceWidth,
                    TraceColumn::PairGap => LineParam::PairGap,
                    TraceColumn::Offset => LineParam::BroadsideOffset,
                    TraceColumn::Layer | TraceColumn::TopWidth | TraceColumn::Angle => continue,
                };
                // In the same row as the field
                if (row > 0) == (*kind == TraceColumn::Offset) {
                    grid.beside(ui, row, column, |ui| search_button(ui, line, param, fields));
                }
            }
        }
    });
    // The top is never wider than the bottom
    let width_m = line.trace_bottom_width_m();
    if let TraceEtch::TopWidthM(top_m) = &mut line.trace_etch {
        *top_m = top_m.min(width_m);
    }
    ui::panel_body(ui, |ui| copper_loss_ui(ui, &mut line.copper_roughness_m));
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

/// The length that `param` stands for.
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
    let edited = fields.spotlight.watch(ui, LineSize::of(line, param), |ui| {
        let (response, edited) = length(ui, unit, true, value_m, range_m(param));
        name_cell(ui, &response, format!("{symbol} on L{layer}"));
        select_with(&response, layer, selected);
        edited
    });
    if let Some(value_m) = edited {
        line.set_param(param, value_m);
    }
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
    let finish = |ui: &Ui, response: Response, label: &str, selected: &mut Option<usize>| {
        name_cell(ui, &response, format!("{label} on L{layer}"));
        select_with(&response, layer, selected);
        let response = match hover {
            Some(text) => response.on_hover_text(text),
            None => response,
        };
        response.on_disabled_hover_text("Copper without thickness has no sides");
    };
    let has_sides = line.signal_thickness_m() > 1e-12;
    let unit = fields.unit;
    fields.spotlight.watch(ui, LineSize::TopWidth, |ui| {
        ui.add_enabled_ui(has_sides, |ui| {
            if is_angle {
                let before = line.trace_etch_angle_deg();
                let mut degrees = before;
                let field = DragValue::new(&mut degrees).speed(0.5).range(30.0..=90.0).fixed_decimals(1);
                let response = number(ui, is_own, field);
                if is_edited(&response, before, degrees, 1) {
                    line.trace_etch = TraceEtch::AngleDeg(degrees);
                }
                finish(ui, response, "Angle", selected);
            } else {
                let width_m = line.trace_bottom_width_m();
                let range = 0.005e-3_f64.min(width_m)..=width_m;
                let (response, edited) = length(ui, unit, is_own, line.trace_top_width_m(), range);
                if let Some(top_m) = edited {
                    line.trace_etch = TraceEtch::TopWidthM(top_m);
                }
                finish(ui, response, "Top width", selected);
            }
        });
    });
}

/// The thickness of every copper layer, what the layer is for, and whether it is hatched.
pub(super) fn copper_ui(ui: &mut Ui, line: &mut LineConfig, selected: &mut Option<usize>, fields: &mut Fields) {
    let columns = [
        layer_column("Its number in the stackup"),
        COPPER_THICKNESS,
        Column::shared(
            "Fill",
            Unit::None,
            "Solid copper, or a hatch of bars that lets a flexible board bend. Only the planes right above and below the \
             traces can be hatched.",
        ),
        Column::shared("Use", Unit::None, "What the line has on this layer"),
    ];
    let places = [Place::Layer, Place::Field(0), Place::Choice(1), Place::Fields(2, 4)];
    ui::title_bar(ui, "Copper Layers", |_| ());
    table(ui, "line:copper", |ui| {
        let traces = line.signal_layers().unwrap_or_default();
        let layers = line.stackup.copper_indices();
        let grid = Grid::shared(ui, &columns, &places, layers.len());
        grid.header(ui, &columns, fields.unit);
        for (row, layer) in layers.into_iter().enumerate() {
            grid.row(ui, "Layer", row, layer, selected);
            grid.cell(ui, row, 0, |ui| layer_cell(ui, &line.stackup, layer));
            grid.cell(ui, row, 1, |ui| {
                let size = LineSize::CopperThickness { layer };
                fields.spotlight.watch(ui, size, |ui| copper_thickness(ui, &mut line.stackup, layer, selected));
            });
            let content = &line.stackup.layers[layer];
            let has_traces = traces.contains(&layer);
            let text = match (has_traces, line.coplanar_guard.is_some(), content.is_signal()) {
                (true, true, _) => "Traces and guards",
                (true, false, _) => "Traces",
                (false, _, true) => "Empty",
                (false, _, false) => "Ground",
            };
            grid.cell(ui, row, 2, |ui| fill_cell(ui, line, layer, selected));
            grid.cell(ui, row, 3, |ui| ui.add(Label::new(RichText::new(text).weak()).selectable(false)));
        }
    });
}

/// Whether the plane on `layer` is solid or hatched. Empty for layers that can't be hatched.
fn fill_cell(ui: &mut Ui, line: &mut LineConfig, layer: usize, selected: &mut Option<usize>) {
    // Two hatched planes have to fit each other
    let other = line.hatch().unwrap_or_default();
    let Some(hatch) = line.hatch_mut(layer) else { return };
    let mut is_hatched = hatch.is_some();
    let text = |is_hatched| if is_hatched { "Hatched" } else { "Solid" };
    let combo = egui::ComboBox::from_id_salt(("line:fill", layer))
        .width(ui.available_width())
        .selected_text(text(is_hatched))
        .show_ui(ui, |ui| {
            for choice in [false, true] {
                ui.selectable_value(&mut is_hatched, choice, text(choice));
            }
        });
    name_cell(ui, &combo.response, format!("Fill of L{layer}"));
    select_with(&combo.response, layer, selected);
    if is_hatched != hatch.is_some() {
        *hatch = is_hatched.then_some(other);
    }
}

/// The pattern of the hatched planes, if there are any.
pub(super) fn hatches_ui(ui: &mut Ui, line: &mut LineConfig, selected: &mut Option<usize>, fields: &mut Fields) {
    let unit = fields.unit;
    let layers = line.stackup.copper_indices().into_iter().filter(|&layer| line.hatch_of(layer).is_some());
    let layers: Vec<usize> = layers.collect();
    if layers.is_empty() {
        return;
    }
    let size = |title, help| Column::shared(title, Unit::Size, help);
    let columns = [
        layer_column("The plane that is hatched"),
        size("Bar HB", "Width of the copper bars. Two hatched planes have the same"),
        size("Gap HG", "Between the edges of two bars. A wider gap gives a higher impedance. Two hatched planes have the same"),
        Column::shared("Angle", Unit::None, "Of the bars to the line. At 45° it matters less where the trace is"),
        size("Shift HS", "How far the middle of the trace is moved sideways from where bars cross. A pair stays centred"),
        Column::shared(
            "Copper",
            Unit::None,
            "The part of the plane that is copper. It doesn't set the impedance: a finer hatch with the same part is \
             closer to solid copper",
        ),
    ];
    let places =
        [Place::Layer, Place::Field(0), Place::Field(1), Place::Choice(2), Place::Field(3), Place::Field(4)];
    ui::title_bar(ui, "Hatched Planes", |_| ());
    let is_pair = line.has_pair_per_layer();
    table(ui, "line:hatches", |ui| {
        let grid = Grid::shared(ui, &columns, &places, layers.len());
        grid.header(ui, &columns, unit);
        for (row, layer) in layers.into_iter().enumerate() {
            grid.row(ui, "Hatch of", row, layer, selected);
            grid.cell(ui, row, 0, |ui| layer_cell(ui, &line.stackup, layer));
            let Some(before) = line.hatch_of(layer) else { continue };
            let mut hatch = before;
            let mut field = |ui: &mut Ui, size: LineSize, label: &str, value_m: &mut f64, range_m| {
                fields.spotlight.watch(ui, size, |ui| {
                    let (response, edited) = length(ui, unit, true, *value_m, range_m);
                    name_cell(ui, &response, format!("{label} of L{layer}"));
                    select_with(&response, layer, selected);
                    *value_m = edited.unwrap_or(*value_m);
                });
            };
            let [bar, gap, shift] =
                [LineSize::HatchBar { layer }, LineSize::HatchGap { layer }, LineSize::HatchShift { layer }];
            grid.cell(ui, row, 1, |ui| field(ui, bar, "Hatch bar", &mut hatch.bar_m, 0.02e-3..=2.0e-3));
            grid.cell(ui, row, 2, |ui| field(ui, gap, "Hatch gap", &mut hatch.gap_m, 0.02e-3..=5.0e-3));
            grid.cell(ui, row, 4, |ui| {
                if is_pair {
                    ui.add(Label::new(RichText::new("centred").weak()).selectable(false))
                        .on_hover_text("Off the centre, the two traces of a pair would differ");
                } else {
                    let most_m = hatch.symmetric_shift_m();
                    field(ui, shift, "Hatch shift", &mut hatch.shift_m, 0.0..=most_m);
                }
            });
            grid.cell(ui, row, 3, |ui| {
                let combo = egui::ComboBox::from_id_salt(("line:hatch_angle", layer))
                    .width(ui.available_width())
                    .selected_text(hatch.angle.label())
                    .show_ui(ui, |ui| {
                        for angle in HatchAngle::ALL {
                            ui.selectable_value(&mut hatch.angle, angle, angle.label());
                        }
                    });
                name_cell(ui, &combo.response, format!("Hatch angle of L{layer}"));
                select_with(&combo.response, layer, selected);
            });
            grid.cell(ui, row, 5, |ui| {
                let text = format!("{:.0} %", 100.0 * hatch.copper_share());
                ui.add(Label::new(RichText::new(text).weak()).selectable(false));
            });
            if hatch != before {
                set_hatch(line, layer, hatch);
            }
            // Both planes get what is found
            if row == 0 {
                for (column, param) in [(1, LineParam::HatchBar), (2, LineParam::HatchGap)] {
                    grid.beside(ui, row, column, |ui| search_button(ui, line, param, fields));
                }
            }
        }
    });
}

/// Gives the plane on `layer` this hatch. A second hatched plane gets the same bars, and keeps its shift.
fn set_hatch(line: &mut LineConfig, layer: usize, hatch: PlaneHatch) {
    line.set_hatch_pattern(hatch);
    // A pair has no field for it
    if !line.has_pair_per_layer()
        && let Some(own) = line.hatch_mut(layer)
    {
        *own = Some(hatch);
    }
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
                fields.spotlight.note(ui, grid.rect(row, column), LineSize::of(line, param));
                grid.cell(ui, row, button, |ui| search_button(ui, line, param, fields));
            }
        }
    });
}
