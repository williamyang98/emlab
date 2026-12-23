//! How a page divides its area: resizable [`Split`]s, filled with [`panel`]s under title bars.
//!
//! ```text
//! | Split::left  | main_area   | Split::right |
//! |--------------|-------------|--------------|
//! | [title bar]  | [title bar] | [title bar]  |
//! | body         | body        | body         |
//! |              |-------------|              |   1 px, like the edges of the splits
//! |              | [title bar] |              |
//! |              | body        |              |
//! ```
//!
//! A panel looks the same beside another as below it. Splits have no padding, so that the title bars
//! reach both of their edges: the padding is in the bodies. The style guide says when to use which.

use egui::{
    AsIdSalt, Frame, InnerResponse, Margin, Panel, Rect, Sense, Stroke, Ui, UiBuilder, vec2,
};

use super::chrome::section_header_row;
use super::material::icon_button;
use super::settings::fold_button;
use super::theme::{AREA_PADDING, CONTROL_HEIGHT, PANEL_PADDING, Palette, TITLE_BAR_HEIGHT, icons};

/// What a [`Split`] leaves for what is after it, unless [`Split::leave`] says otherwise.
const MIN_REST: f32 = 240.0;
/// The least widths of the columns of a designer page.
const DESIGN_MIN: f32 = 320.0;
const PARAMETERS_MIN: f32 = 360.0;
const RESULTS_MIN: f32 = 260.0;

/// Splits a resizable part off one edge of the area that is left. Show the splits from the outside in,
/// then the [`main_area`].
///
/// Its size is only what the user drags it to: contents that don't fit are clipped, and never make
/// it grow.
#[must_use = "call `show`"]
pub struct Split {
    panel: Panel,
    is_beside: bool,
    default_size: f32,
    min_size: f32,
    leave: f32,
}

impl Split {
    /// A column at the left edge. `id` must be unique in the page.
    pub fn left(id: &'static str) -> Self {
        Self::new(Panel::left(id), true)
    }

    /// A column at the right edge.
    pub fn right(id: &'static str) -> Self {
        Self::new(Panel::right(id), true)
    }

    /// The left column of a designer page: what the design is made of, such as its stackup. What it
    /// leaves is for the parameters and [`Self::designer_right`].
    pub fn designer_left(id: &'static str) -> Self {
        Self::left(id)
            .default_size(480.0)
            .min_size(DESIGN_MIN)
            .leave(PARAMETERS_MIN + RESULTS_MIN)
    }

    /// The right column of a designer page: its results and `Calculate`. The parameters go in the
    /// [`main_area`].
    pub fn designer_right(id: &'static str) -> Self {
        Self::right(id).default_size(340.0).min_size(RESULTS_MIN).leave(PARAMETERS_MIN)
    }

    /// A row at the bottom edge, for contents that need a height of their own, such as a plot. Put
    /// forms and readouts below each other in a [`panel_stack`] instead.
    pub fn bottom(id: &'static str) -> Self {
        Self::new(Panel::bottom(id), false)
    }

    fn new(panel: Panel, is_beside: bool) -> Self {
        Self { panel, is_beside, default_size: 320.0, min_size: 200.0, leave: MIN_REST }
    }

    /// The width of a column, or the height of a row, until the user drags its edge.
    pub fn default_size(mut self, size: f32) -> Self {
        self.default_size = size;
        self
    }

    /// The least that its contents need to be legible.
    pub fn min_size(mut self, size: f32) -> Self {
        self.min_size = size;
        self
    }

    /// How much it must leave for what is after it: the sum of what that needs at least.
    pub fn leave(mut self, size: f32) -> Self {
        self.leave = size;
        self
    }

    pub fn show<R>(self, ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
        let available = if self.is_beside { ui.available_width() } else { ui.available_height() };
        let max_size = (available - self.leave).max(self.min_size);
        self.panel
            .frame(Frame::new())
            .resizable(true)
            .default_size(self.default_size)
            .size_range(self.min_size..=max_size)
            .show(ui, |ui| main_area(ui, add_contents))
    }
}

/// All that the [`Split`]s around it leave. Show it last.
pub fn main_area<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    // Clips what doesn't fit instead of reporting its size, which would resize a split
    let rect = ui.available_rect_before_wrap();
    ui.advance_cursor_after_rect(rect);
    ui.painter().rect_filled(rect, 0, Palette::of_ui(ui).panel);
    let mut contents = ui.new_child(UiBuilder::new().max_rect(rect));
    contents.shrink_clip_rect(rect);
    add_contents(&mut contents)
}

/// Panels below each other, which fill their split and scroll together. `id` must be unique in the
/// page.
pub fn panel_stack<R>(ui: &mut Ui, id: impl AsIdSalt, add_panels: impl FnOnce(&mut Ui) -> R) -> R {
    egui::ScrollArea::vertical().id_salt(id).auto_shrink(false).show(ui, add_panels).inner
}

/// A [`panel`] at the bottom edge that stays in view while what is above it scrolls. It is as high as its
/// contents. Show it before what is above. `id` must be unique in the page.
pub fn pinned_panel<R>(ui: &mut Ui, id: &'static str, add_panel: impl FnOnce(&mut Ui) -> R) -> R {
    let max_height = (ui.available_height() - 120.0).max(TITLE_BAR_HEIGHT);
    Panel::bottom(id)
        .frame(Frame::new().fill(Palette::of_ui(ui).panel))
        .resizable(false)
        .max_size(max_height)
        .show(ui, add_panel)
        .inner
}

/// Panels that take the height they need, but leave at least `rest` for what is shown next, such as a
/// plot that fills the rest of the column. Contents that don't fit must scroll.
pub fn panels_above<R>(ui: &mut Ui, rest: f32, add_panels: impl FnOnce(&mut Ui) -> R) -> R {
    let mut rect = ui.available_rect_before_wrap();
    rect.max.y = (rect.max.y - rest).max(rect.min.y + TITLE_BAR_HEIGHT);
    let spacing = ui.spacing().item_spacing;
    without_spacing(ui, |ui| {
        ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            ui.spacing_mut().item_spacing = spacing;
            add_panels(ui)
        })
    })
    .inner
}

/// Contents with space around them, for a tab that is not divided into [`panel`]s, such as a plot.
pub fn padded<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new().inner_margin(AREA_PADDING).show(ui, add_contents).inner
}

/// Controls or facts that belong together, under a [`title_bar`].
///
/// For actions or a status in the bar, call [`title_bar`] and [`panel_body`] instead.
pub fn panel<R>(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    title_bar(ui, title, |_| ());
    panel_body(ui, add_contents)
}

/// A [`panel`] that a click on its title bar folds away. It starts open. `changed` outlines the button in
/// the bar, so that a change stays visible when the panel is folded.
///
/// `id` is what its state is kept under, so it must be unique in the app.
pub fn foldable_panel(
    ui: &mut Ui,
    id: &str,
    title: &str,
    changed: bool,
    add_contents: impl FnOnce(&mut Ui),
) {
    fold(ui, id, title, changed, true, add_contents);
}

/// A [`foldable_panel`] that starts folded, for details that are rarely needed.
pub fn folded_panel(ui: &mut Ui, id: &str, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    fold(ui, id, title, false, false, add_contents);
}

fn fold(
    ui: &mut Ui,
    id: &str,
    title: &str,
    changed: bool,
    starts_open: bool,
    add_contents: impl FnOnce(&mut Ui),
) {
    // Below the button, which takes the clicks on itself
    let size = vec2(ui.available_width(), TITLE_BAR_HEIGHT);
    let bar = Rect::from_min_size(ui.cursor().min, size);
    let bar_clicked = ui.interact(bar, ui.scope_id().with(("fold_bar", id)), Sense::click()).clicked();
    let is_open = title_bar(ui, title, |ui| {
        fold_button(ui, id, title, changed, starts_open, bar_clicked)
    });
    if is_open {
        panel_body(ui, add_contents);
    }
}

/// The tinted strip that starts a [`panel`], from edge to edge: its title at the left, and at the right
/// what `add_actions` lays out from the right.
pub fn title_bar<R>(ui: &mut Ui, title: &str, add_actions: impl FnOnce(&mut Ui) -> R) -> R {
    let pal = Palette::of_ui(ui);
    let size = vec2(ui.available_width(), TITLE_BAR_HEIGHT);
    let rect = without_spacing(ui, |ui| ui.allocate_exact_size(size, Sense::hover()).0);
    ui.painter().rect_filled(rect, 0, pal.title_bar);
    // The upper line is on the last pixel of what is above. So it is hidden at the top of a split, and
    // below a folded panel it is the lower line of that bar.
    for y in [rect.top(), rect.bottom()] {
        ui.painter().hline(rect.x_range(), y - 0.5, Stroke::new(1.0, pal.border));
    }
    let padding = vec2(f32::from(PANEL_PADDING), (TITLE_BAR_HEIGHT - CONTROL_HEIGHT) / 2.0);
    let mut bar = ui.new_child(UiBuilder::new().max_rect(rect.shrink2(padding)));
    section_header_row(&mut bar, title, add_actions)
}

/// The button in the title bar of a diagram that switches its labels between numbers and symbols.
pub fn numbers_button(ui: &mut Ui, show_numbers: &mut bool) {
    let (icon, hover) = if *show_numbers {
        (icons::ICON_VISIBILITY, "Showing numeric values (click for symbolic labels)")
    } else {
        (icons::ICON_VISIBILITY_OFF, "Showing symbolic labels (click for numeric values)")
    };
    if ui.add(icon_button(icon)).on_hover_text(hover).clicked() {
        *show_numbers = !*show_numbers;
    }
}

/// The padded contents of a [`panel`], below its [`title_bar`]. Use it alone where a tab is the title.
pub fn panel_body<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let spacing = ui.spacing().item_spacing;
    without_spacing(ui, |ui| {
        Frame::new().inner_margin(Margin::same(PANEL_PADDING)).show(ui, |ui| {
            ui.spacing_mut().item_spacing = spacing;
            ui.set_width(ui.available_width());
            add_contents(ui)
        })
    })
    .inner
}

/// Lets what `add_contents` adds to `ui` touch what comes after it.
fn without_spacing<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
    let result = add_contents(ui);
    ui.spacing_mut().item_spacing.y = spacing;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `draw` for a few frames in an area of `width`.
    fn run(width: f32, mut draw: impl FnMut(&mut Ui)) {
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx);
        let screen = Rect::from_min_size(egui::Pos2::ZERO, vec2(width, 400.0));
        for _ in 0..4 {
            let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| draw(ui));
            out.textures_delta.clear();
        }
    }

    /// The widths of a left column, the main area and a right column whose contents are
    /// `content_width` wide.
    fn widths(width: f32, content_width: f32) -> [f32; 3] {
        let mut widths = [0.0; 3];
        run(width, |ui| {
            let contents = |ui: &mut Ui| {
                let width = ui.available_width();
                ui.allocate_space(vec2(content_width, 10.0));
                width
            };
            let left = Split::left("left").default_size(400.0).min_size(200.0).leave(500.0);
            let right = Split::right("right").default_size(300.0).min_size(200.0).leave(300.0);
            widths[0] = left.show(ui, contents).inner;
            widths[2] = right.show(ui, contents).inner;
            widths[1] = main_area(ui, contents);
        });
        widths
    }

    #[test]
    fn contents_never_change_the_size_of_a_split() {
        let narrow = widths(1200.0, 10.0);
        assert!((narrow[0] - 400.0).abs() <= 1.0 && (narrow[2] - 300.0).abs() <= 1.0, "{narrow:?}");
        assert_eq!(widths(1200.0, 900.0), narrow);
    }

    #[test]
    fn splits_leave_room_for_the_others() {
        let [left, main, right] = widths(760.0, 10.0);
        assert!(left <= 260.0 && right >= 199.0 && main >= 299.0, "{left} {main} {right}");
    }

    #[test]
    fn stacked_panels_touch_and_keep_their_contents_padded() {
        run(300.0, |ui| {
            let area = ui.max_rect();
            let padding = f32::from(PANEL_PADDING);
            let mut top = area.top();
            for title in ["One", "Two"] {
                let contents = panel(ui, title, |ui| {
                    ui.label("x");
                    ui.min_rect()
                });
                assert_eq!(contents.top(), top + TITLE_BAR_HEIGHT + padding);
                assert_eq!(contents.x_range(), area.x_range().shrink(padding));
                top = contents.bottom() + padding;
                assert_eq!(ui.cursor().top(), top);
            }
        });
    }
}
