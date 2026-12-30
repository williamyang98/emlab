//! The tables of a design: numbers that line up under a title with their unit, with room for a drawing beside the rows.
//!
//! Most have a row for a layer of the board, with the same number as in the list of layers. Selecting it in one place
//! selects it in all.

use egui::{Align, DragValue, Label, Layout, Rect, Response, RichText, Sense, Ui, UiBuilder, UiStackInfo, vec2};
use pcb_stackup::{
    DielectricPreset, LengthUnit, PcbStackup, StackupLayerKind,
    ui::{loss_tangent_number, material_name, preset_label},
};
use rf_math::max_loss_tangent;

use super::{
    FIELD_WIDTH, Palette, SettingGrid,
    cells::{ICON_WIDTH, decimals, name},
    settings::COLUMN_GAP,
    theme,
};

/// Of a header with the units in the line of the titles, and of one with them under the titles.
pub const HEADER_HEIGHT: [f32; 2] = [24.0, 38.0];
pub const ROW_HEIGHT: f32 = 30.0;
/// Between two columns.
const GAP: f32 = 4.0;
/// Between the drawing and the first column, and right of the last one.
const MARGIN: f32 = 6.0;
/// Left of the drawing or the first column, so that they line up with the title of the panel. Rows start at its edge.
pub const PADDING: f32 = theme::PANEL_PADDING as f32;
/// The least width of the column of layers that has room for their names.
const NAMED_WIDTH: f32 = 64.0;

/// What the numbers of a column are in.
#[derive(Clone, Copy)]
pub enum Unit {
    None,
    Micrometres,
    /// The unit of all sizes.
    Size,
    Degrees,
}

#[derive(Clone, Copy)]
pub struct Column {
    /// With the symbol, if it has one, after the last space.
    pub title: &'static str,
    pub unit: Unit,
    /// On hover, also of the controls below it that have a [`name_cell`].
    pub help: &'static str,
    /// The least and most width, in a table of its own ([`Grid::new`]).
    pub width: [f32; 2],
}

impl Column {
    /// Of a table that shares its columns with others ([`Grid::shared`]).
    pub fn shared(title: &'static str, unit: Unit, help: &'static str) -> Self {
        Self { title, unit, help, width: [0.0; 2] }
    }
}

/// The columns that the tables of a page share, so that their fields line up with each other: that of the layers, then
/// [`SharedColumns::FIELDS`] for fields, each with room for an icon beside it. The fields end where those of the forms
/// do ([`SettingGrid`]), or halfway between.
#[derive(Clone, Copy)]
pub struct SharedColumns {
    /// Where the first field ends.
    first: f32,
    /// From one field to the next.
    pitch: f32,
    /// The width of a field.
    field: f32,
}

/// Which of the [`SharedColumns`] a column of a table has. Fields count from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Layer,
    Field(usize),
    /// Over several fields, from the first to the last.
    Fields(usize, usize),
    /// A list of choices, which may take the room of the icon where the fields are narrow.
    Choice(usize),
    /// The icon beside a field.
    Beside(usize),
}

impl SharedColumns {
    pub const FIELDS: usize = 5;
    /// Room for `0.025` in a field, and for `L10`.
    const LEAST: [f32; 2] = [46.0, 40.0];
    /// Room for `Hatched` and the arrow.
    const CHOICE: f32 = 84.0;

    /// For a table of `width` that forms are above or below, with the padding of a panel.
    fn new(width: f32) -> Self {
        let available = width - 2.0 * PADDING;
        let (columns, form) = SettingGrid::columns_in(available);
        let (first, pitch) = match columns {
            1 => {
                let [field, layer] = Self::LEAST;
                let pitch = field + ICON_WIDTH + GAP;
                ((available - (Self::FIELDS - 1) as f32 * pitch).max(layer + GAP + field), pitch)
            }
            2 => {
                let pitch = (form + COLUMN_GAP) / 3.0;
                (form - pitch, pitch)
            }
            _ => (form, (form + COLUMN_GAP) / 2.0),
        };
        Self { first, pitch, field: (pitch - ICON_WIDTH - GAP).min(FIELD_WIDTH) }
    }

    /// From the left of the first column.
    fn span(&self, place: Place) -> egui::Rangef {
        let right = |k: usize| self.first + k as f32 * self.pitch;
        let from = |k: usize| right(k) - self.field;
        match place {
            Place::Layer => egui::Rangef::new(0.0, from(0) - 2.0 * GAP),
            Place::Field(k) => egui::Rangef::new(from(k), right(k)),
            Place::Fields(first, last) => egui::Rangef::new(from(first), right(last)),
            Place::Choice(k) => {
                let width = self.field.max(Self::CHOICE.min(self.pitch - GAP));
                egui::Rangef::new(from(k), from(k) + width)
            }
            Place::Beside(k) => egui::Rangef::new(right(k), right(k) + ICON_WIDTH),
        }
    }

    /// Of all columns.
    fn width(&self) -> f32 {
        self.span(Place::Field(Self::FIELDS - 1)).max
    }

    /// The height of a header whose titles have room for their units, or else have them below.
    fn header_height(&self) -> f32 {
        HEADER_HEIGHT[usize::from(self.pitch < 100.0)]
    }
}

/// Where the rows and columns of a table are.
pub struct Grid {
    left: f32,
    top: f32,
    header_height: f32,
    columns: Vec<egui::Rangef>,
    /// Of each column.
    helps: Vec<&'static str>,
}

/// The tag of a cell that has the help of its column.
const COLUMN_HELP: &str = "layer_table:column_help";

impl Grid {
    /// Room for `rows` rows below a header with the titles of `columns`, beside a drawing of a width within `drawing`,
    /// if there is one. The columns share what is left of the width, up to their most.
    pub fn new(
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
        let helps = columns.iter().map(|column| column.help).collect();
        let columns: Vec<_> = columns
            .iter()
            .map(|column| {
                let span = egui::Rangef::new(x, x + between(column.width));
                x = span.max + GAP;
                span
            })
            .collect();
        (Self { left: rect.left(), top: rect.top() + header_height, header_height, columns, helps }, drawing)
    }

    /// Room for `rows` rows below a header, with the `columns` in `places` of the [`SharedColumns`].
    pub fn shared(ui: &mut Ui, columns: &[Column], places: &[Place], rows: usize) -> Self {
        let shared = SharedColumns::new(ui.available_width());
        let header_height = shared.header_height();
        let width = ui.available_width().max(PADDING + shared.width() + MARGIN);
        let size = vec2(width, header_height + rows as f32 * ROW_HEIGHT);
        let rect = ui.allocate_exact_size(size, Sense::hover()).0;
        let left = rect.left() + PADDING;
        let helps = columns.iter().map(|column| column.help).collect();
        let columns = places.iter().map(|&place| {
            let span = shared.span(place);
            egui::Rangef::new(left + span.min, left + span.max)
        });
        let columns = columns.collect();
        Self { left: rect.left(), top: rect.top() + header_height, header_height, columns, helps }
    }

    pub fn header(&self, ui: &mut Ui, columns: &[Column], unit: LengthUnit) {
        let is_one_line = self.header_height == HEADER_HEIGHT[0];
        for (i, column) in columns.iter().enumerate().filter(|(_, column)| !column.title.is_empty()) {
            let unit = match column.unit {
                Unit::None => String::new(),
                Unit::Micrometres => format!("({})", LengthUnit::Um.label()),
                Unit::Size => format!("({})", unit.label()),
                Unit::Degrees => "(°)".to_owned(),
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
            cell(ui, rect, "", |ui| ui.label(title).on_hover_text(column.help));
            if !under.is_empty() {
                cell(ui, rect.translate(vec2(0.0, line)), "", |ui| ui.weak(under).on_hover_text(column.help));
            }
        }
    }

    pub fn row_centre(&self, row: usize) -> f32 {
        self.top + (row as f32 + 0.5) * ROW_HEIGHT
    }

    /// The strip of `row` from edge to edge, behind the drawing. A click on it selects `layer`. `what` starts its name.
    pub fn row(&self, ui: &mut Ui, what: &str, row: usize, layer: usize, selected: &mut Option<usize>) {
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

    /// Where the cell of `row` and `column` is.
    pub fn rect(&self, row: usize, column: usize) -> Rect {
        let y = self.row_centre(row);
        Rect::from_x_y_ranges(self.columns[column], y - 0.5 * ROW_HEIGHT..=y + 0.5 * ROW_HEIGHT)
    }

    fn right(&self) -> f32 {
        self.columns.last().map_or(self.left, |span| span.max) + MARGIN
    }

    pub fn cell<R>(&self, ui: &mut Ui, row: usize, column: usize, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        self.span(ui, row, column..=column, add_contents)
    }

    /// The place of an icon beside the field of `column`.
    pub fn beside<R>(&self, ui: &mut Ui, row: usize, column: usize, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        let right = self.columns[column].max;
        cell(ui, self.rect(row, column).with_min_x(right).with_max_x(right + ICON_WIDTH), "", add_contents)
    }

    /// One cell over all of `columns`.
    pub fn span<R>(
        &self,
        ui: &mut Ui,
        row: usize,
        columns: std::ops::RangeInclusive<usize>,
        add_contents: impl FnOnce(&mut Ui) -> R,
    ) -> R {
        let y = self.row_centre(row);
        let x = self.columns[*columns.start()].min..=self.columns[*columns.end()].max;
        let rect = Rect::from_x_y_ranges(x, y - 0.5 * ROW_HEIGHT..=y + 0.5 * ROW_HEIGHT);
        cell(ui, rect, self.helps[*columns.start()], add_contents)
    }
}

/// Adds to `rect`, centred between its top and bottom. `help` is for [`name_cell`].
fn cell<R>(ui: &mut Ui, rect: Rect, help: &'static str, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let layout = Layout::left_to_right(Align::Center);
    let info = UiStackInfo::default().with_tag_value(COLUMN_HELP, help);
    let mut ui = ui.new_child(UiBuilder::new().max_rect(rect).layout(layout).ui_stack_info(info));
    ui.spacing_mut().item_spacing.x = 2.0;
    ui.spacing_mut().button_padding.x = 4.0;
    add_contents(&mut ui)
}

/// Names the control of a cell, which also gets the help of its column. Screen readers and the assistant only see the
/// title of a column as a text somewhere above. A control with a help text of its own keeps that one for them, if it
/// has it before this.
pub fn name_cell(ui: &Ui, response: &Response, text: String) {
    name(response, text);
    let help = ui.stack().iter().find_map(|ui| ui.tags().get_downcast::<&'static str>(COLUMN_HELP));
    if let Some(help) = help.filter(|help| !help.is_empty()) {
        response.clone().on_hover_text(*help);
    }
}

/// Selects `layer` once the user does something in one of its cells.
pub fn select_with(response: &Response, layer: usize, selected: &mut Option<usize>) {
    if response.clicked() || response.drag_started() || response.gained_focus() || response.changed() {
        *selected = Some(layer);
    }
}

/// A number that fills its cell, grey unless `is_own`. It doesn't change a value that starts out of range.
pub fn number(ui: &mut Ui, is_own: bool, value: DragValue<'_>) -> Response {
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
pub fn length(
    ui: &mut Ui,
    unit: LengthUnit,
    is_own: bool,
    value_m: f64,
    range_m: std::ops::RangeInclusive<f64>,
) -> (Response, Option<f64>) {
    let shown = unit.from_m(value_m);
    let mut value = shown;
    let field = DragValue::new(&mut value)
        .speed(unit.drag_speed_in_unit())
        .range(unit.from_m(*range_m.start())..=unit.from_m(*range_m.end()))
        .max_decimals(decimals(unit));
    let response = number(ui, is_own, field);
    let edited = is_edited(&response, shown, value, decimals(unit)).then(|| unit.to_m(value));
    (response, edited)
}

/// Whether the user changed `before` to `after` in a field that shows it with `decimals`. Leaving a field without
/// typing gives the rounded number that it shows, which is no edit.
pub fn is_edited(response: &Response, before: f64, after: f64, decimals: usize) -> bool {
    let rounding = 0.501 * 0.1_f64.powi(decimals as i32);
    response.changed() && (response.dragged() || (after - before).abs() > rounding)
}

/// The number of `layer`, and its name where there is room.
pub fn layer_cell(ui: &mut Ui, stackup: &PcbStackup, layer: usize) {
    let own = &stackup.layers[layer];
    let is_named = ui.available_width() >= NAMED_WIDTH;
    let number = ui.add(Label::new(RichText::new(format!("L{layer}")).strong()).selectable(false));
    if is_named {
        ui.add_space(2.0);
        ui.add(Label::new(RichText::new(&own.name).weak()).selectable(false).truncate());
    } else {
        number.on_hover_text(&own.name);
    }
}

/// A table from edge to edge of its panel. One that needs more width than there is scrolls sideways.
pub fn table<R>(ui: &mut Ui, id: &str, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
    let area = egui::ScrollArea::horizontal().id_salt(id).auto_shrink([false, true]).show(ui, add_contents);
    ui.spacing_mut().item_spacing.y = spacing;
    area.inner
}

/// The choice of the unit of all sizes, for the title bar of the first table.
pub fn size_unit_picker(ui: &mut Ui, unit: &mut LengthUnit) {
    let picker = egui::ComboBox::from_id_salt("layer_table:size_unit")
        .width(60.0)
        .selected_text(unit.label())
        .show_ui(ui, |ui| {
            for choice in LengthUnit::ALL {
                ui.selectable_value(unit, choice, choice.label());
            }
        });
    name(&picker.response, "Size unit".to_owned());
    picker.response.on_hover_text("Unit of all sizes, except the thickness of copper");
}

/// The column of [`copper_thickness`].
pub const COPPER_THICKNESS: Column = Column {
    title: "Cu",
    unit: Unit::Micrometres,
    help: "Thickness of the copper: 1 oz is 35 µm. At 0 it is a thin sheet.",
    width: [38.0, 64.0],
};

/// The thickness of the copper on `layer`.
pub fn copper_thickness(ui: &mut Ui, stackup: &mut PcbStackup, layer: usize, selected: &mut Option<usize>) {
    let mut value = LengthUnit::Um.from_m(stackup.layers[layer].thickness_m);
    let field = DragValue::new(&mut value).speed(1.0).range(0.0..=210.0).max_decimals(1);
    let response = number(ui, true, field);
    name_cell(ui, &response, format!("Thickness of L{layer}"));
    select_with(&response, layer, selected);
    if response.changed() {
        stackup.layers[layer].thickness_m = LengthUnit::Um.to_m(value);
    }
}

const LAYER: Column =
    Column { title: "Layer", unit: Unit::None, help: "Number of the layer in the stackup", width: [36.0, 180.0] };

/// The columns of the dielectrics. The empty ones have room for a button of the page, or none.
fn dielectric_columns() -> [Column; 7] {
    let button = |width| Column { title: "", unit: Unit::None, help: "", width: [width; 2] };
    [
        LAYER,
        Column { title: "Material", unit: Unit::None, help: "Sets εr and tan δ", width: [78.0, 190.0] },
        Column {
            title: "Height",
            unit: Unit::Size,
            help: "Thickness of the layer. A trace further from its plane has a higher impedance",
            width: [56.0, 90.0],
        },
        button(ICON_WIDTH),
        Column {
            title: "εr",
            unit: Unit::None,
            help: "Dielectric constant, at 10 GHz. A higher one gives a lower impedance, and slower signals",
            width: [50.0, 90.0],
        },
        button(0.0),
        Column {
            title: "tan δ",
            unit: Unit::None,
            help: "Loss tangent, at 10 GHz: how much of the signal the material turns into heat. Empty is no loss.",
            width: [54.0, 90.0],
        },
    ]
}

/// The table of the dielectrics as drawn, for what a page adds to its cells.
pub struct DielectricsTable {
    pub grid: Grid,
    /// The layer of each row.
    pub layers: Vec<usize>,
}

impl DielectricsTable {
    // The columns
    pub const HEIGHT: usize = 2;
    /// Empty, for a button that belongs to the height.
    pub const HEIGHT_BUTTON: usize = 3;
    pub const EPSILON_R: usize = 4;
    /// Empty, for a button that belongs to the εr. It only has room in shared columns.
    pub const EPSILON_R_BUTTON: usize = 5;
    pub const LOSS_TANGENT: usize = 6;

    /// Where the columns are in a table that shares them. Both buttons have room.
    const PLACES: [Place; 7] = [
        Place::Layer,
        Place::Fields(0, 1),
        Place::Field(2),
        Place::Beside(2),
        Place::Field(3),
        Place::Beside(3),
        Place::Field(4),
    ];

    /// The material and height of every dielectric of `stackup`. With `is_shared`, its columns are those of
    /// [`SharedColumns`], which have room for a button beside εr too.
    pub fn show(
        ui: &mut Ui,
        stackup: &mut PcbStackup,
        unit: LengthUnit,
        selected: &mut Option<usize>,
        is_shared: bool,
    ) -> Self {
        let layers: Vec<usize> = (0..stackup.layers.len()).filter(|&i| stackup.layers[i].is_dielectric()).collect();
        let columns = dielectric_columns();
        let grid = if is_shared {
            Grid::shared(ui, &columns, &Self::PLACES, layers.len())
        } else {
            Grid::new(ui, &columns, HEADER_HEIGHT[0], None, layers.len()).0
        };
        grid.header(ui, &columns, unit);
        for (row, &layer) in layers.iter().enumerate() {
            grid.row(ui, "Layer", row, layer, selected);
            grid.cell(ui, row, 0, |ui| layer_cell(ui, stackup, layer));
            grid.cell(ui, row, 1, |ui| material_combo(ui, stackup, layer, selected));
            grid.cell(ui, row, Self::HEIGHT, |ui| {
                let own = &mut stackup.layers[layer];
                let (response, edited) = length(ui, unit, true, own.thickness_m, 0.005e-3..=10.0e-3);
                name_cell(ui, &response, format!("Height of L{layer}"));
                select_with(&response, layer, selected);
                own.thickness_m = edited.unwrap_or(own.thickness_m);
            });
            let StackupLayerKind::Dielectric { epsilon_r, material, loss_tangent, .. } =
                &mut stackup.layers[layer].kind
            else {
                continue;
            };
            grid.cell(ui, row, Self::EPSILON_R, |ui| {
                let response = number(ui, true, DragValue::new(epsilon_r).speed(0.05).range(1.0..=20.0));
                name_cell(ui, &response, format!("Dielectric constant of L{layer}"));
                select_with(&response, layer, selected);
                if response.changed() {
                    *material = material_name(*epsilon_r, *loss_tangent);
                }
            });
            grid.cell(ui, row, Self::LOSS_TANGENT, |ui| {
                let mut tan = loss_tangent.map_or(0.0, f64::from);
                let field = loss_tangent_number(&mut tan, max_loss_tangent(f64::from(*epsilon_r)));
                let response = number(ui, true, field);
                name_cell(ui, &response, format!("Loss tangent of L{layer}"));
                select_with(&response, layer, selected);
                if response.changed() {
                    *loss_tangent = (tan > 0.0).then_some(tan as f32);
                    *material = material_name(*epsilon_r, *loss_tangent);
                }
            });
        }
        Self { grid, layers }
    }
}

/// The choice of a material for the dielectric `layer`, with its εr and loss.
fn material_combo(ui: &mut Ui, stackup: &mut PcbStackup, layer: usize, selected: &mut Option<usize>) {
    let StackupLayerKind::Dielectric { epsilon_r, material, loss_tangent, .. } = &mut stackup.layers[layer].kind
    else {
        return;
    };
    let combo = egui::ComboBox::from_id_salt(("layer_table:material", layer))
        .width(ui.available_width())
        .truncate()
        .selected_text(material.as_str())
        .show_ui(ui, |ui| {
            let mut clicked =
                |p: &DielectricPreset| ui.selectable_label(material == p.name(), preset_label(*p)).clicked();
            DielectricPreset::ALL.into_iter().filter(|preset| clicked(preset)).last()
        });
    name_cell(ui, &combo.response, format!("Material of L{layer}"));
    select_with(&combo.response, layer, selected);
    if let Some(preset) = combo.inner.flatten() {
        (*epsilon_r, *material) = (preset.epsilon_r(), preset.name().to_owned());
        *loss_tangent = Some(preset.loss_tangent()).filter(|tan| *tan > 0.0);
    }
}
