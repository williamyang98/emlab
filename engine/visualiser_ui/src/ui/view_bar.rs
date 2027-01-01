//! The bar at the top of every page, which has all of its navigation: the page's own tabs, the workbench
//! and the profiler, then the page's tools.

use egui::{Frame, Id, Margin, MenuBar, Panel, Response, Role, Ui, WidgetInfo};

use super::StyleGallery;
use super::chrome::tab_of_height;
use super::theme::{MaterialIcon, icon_text, icons, theme_picker};
use crate::profiler_panel::{self, SharedProfiler};

const HEIGHT: f32 = 36.0;

/// A tab of a [`ViewBar`], which shows the view `id`.
#[derive(Clone, Debug)]
pub struct ViewTab<V> {
    pub id: V,
    /// Only the tabs that every page has, and a page's only tab, have an icon.
    pub icon: Option<MaterialIcon>,
    pub title: String,
    /// Shown on hover, unless it is empty.
    pub hover: String,
    /// Whether a narrow bar shows the icon alone.
    shrinks: bool,
}

impl<V> ViewTab<V> {
    /// One of several tabs of a page, such as its calculator.
    pub fn new(id: V, title: impl Into<String>) -> Self {
        Self { id, icon: None, title: title.into(), hover: String::new(), shrinks: false }
    }

    pub fn icon(mut self, icon: MaterialIcon) -> Self {
        self.icon = Some(icon);
        self
    }

    pub fn hover(mut self, hover: impl Into<String>) -> Self {
        self.hover = hover.into();
        self
    }

    /// The tab of the workbench, which is the same on every page.
    pub fn workbench(id: V) -> Self {
        let tab = Self::new(id, "Workbench")
            .icon(icons::ICON_DASHBOARD)
            .hover("The scene, its layers and mesh, and the fields in it");
        Self { shrinks: true, ..tab }
    }

    /// The same tab with another `id`.
    pub fn map_id<W>(self, to_id: impl FnOnce(V) -> W) -> ViewTab<W> {
        let Self { id, icon, title, hover, shrinks } = self;
        ViewTab { id: to_id(id), icon, title, hover, shrinks }
    }

    fn show(&self, ui: &mut Ui, is_shown: bool, is_narrow: bool) -> Response {
        let is_small = is_narrow && self.shrinks;
        let text = match self.icon {
            Some(icon) if is_small => icon_text(icon, ""),
            Some(icon) => icon_text(icon, &self.title),
            None => self.title.clone(),
        };
        let response = tab_of_height(ui, is_shown, text, HEIGHT);
        if is_small {
            let is_enabled = response.enabled();
            response.widget_info(|| {
                WidgetInfo::selected(Role::Tab, is_enabled, is_shown, &self.title)
            });
        }
        let hover = match (is_small, self.hover.is_empty()) {
            (false, true) => return response,
            (false, false) => self.hover.clone(),
            (true, true) => self.title.clone(),
            (true, false) => format!("{}: {}", self.title, self.hover),
        };
        response.on_hover_text(hover)
    }
}

/// The other parts of a page that has several, each with a shell of its own, as the tests do. The bar of the part that
/// shows has the tabs of the others beside its own, so that there is one bar.
#[derive(Clone, Debug, Default)]
pub struct OtherParts {
    /// The tabs before those of this part.
    pub before: Vec<ViewTab<()>>,
    /// The tabs after them, before the profiler.
    pub after: Vec<ViewTab<()>>,
    /// Put before the title of this part's workbench, if another part has one too.
    pub workbench_of: &'static str,
}

/// What a tab shows in a bar with [`OtherParts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartView<V> {
    Own(V),
    /// An index into [`OtherParts::before`], followed by [`OtherParts::after`].
    Other(usize),
}

impl OtherParts {
    /// The tabs of the whole bar, where `own` are those of this part. The others are only icons in a narrow bar.
    pub fn around<V>(&self, own: Vec<ViewTab<V>>) -> Vec<ViewTab<PartView<V>>> {
        let mut others = self.before.iter().chain(&self.after).cloned().enumerate();
        let mut others = |n: usize| -> Vec<_> {
            let to_other = |(i, tab): (usize, ViewTab<()>)| {
                ViewTab { shrinks: tab.icon.is_some(), ..tab.map_id(|()| PartView::Other(i)) }
            };
            others.by_ref().take(n).map(to_other).collect()
        };
        let mut tabs = others(self.before.len());
        tabs.extend(own.into_iter().map(|tab| tab.map_id(PartView::Own)));
        tabs.extend(others(self.after.len()));
        tabs
    }

    /// The tab of the workbench of this part.
    pub fn workbench<V>(&self, id: V) -> ViewTab<V> {
        let tab = ViewTab::workbench(id);
        if self.workbench_of.is_empty() {
            return tab;
        }
        ViewTab { title: format!("{} {}", self.workbench_of, tab.title), shrinks: false, ..tab }
    }
}

/// The bar above the views of a page. It ends with the profiler's tab and, at the right, the button of the
/// style gallery.
///
/// When its contents don't fit, it shows the shared tabs as icons, and tells the tools to do the same.
#[must_use = "call `show`"]
pub struct ViewBar<'a, V> {
    id: &'static str,
    tabs: &'a [ViewTab<V>],
    has_theme_picker: bool,
    has_pcb_palette: bool,
    /// Whether the view has a tab of its own for the profiler. `None` if that tab is in this bar.
    profiler_below: Option<bool>,
}

/// Draws the contents of a bar, and tells them whether their full size is wider than `available`. They return the
/// width that they took.
///
/// That width is only known once they are drawn. So a bar that turns out too narrow is drawn again, and what it needed
/// is kept until its `titles` change.
pub fn shrink_to_fit<R>(
    ui: &mut Ui,
    id: &'static str,
    titles: Vec<String>,
    available: f32,
    add_contents: impl FnOnce(&mut Ui, bool) -> (R, f32),
) -> R {
    let fit_id = Id::unique((id, "fit"));
    let is_narrow = ui
        .data(|data| data.get_temp::<Fit>(fit_id))
        .is_some_and(|fit| fit.titles == titles && available < fit.needed);
    let (result, needed) = add_contents(ui, is_narrow);
    if !is_narrow && needed > available + 0.5 {
        ui.data_mut(|data| data.insert_temp(fit_id, Fit { titles, needed }));
        ui.ctx().request_discard("the bar is too narrow");
    }
    result
}

/// What the last frame of a bar learnt: `needed` is the width at which its full contents did not fit.
#[derive(Clone, PartialEq)]
struct Fit {
    titles: Vec<String>,
    needed: f32,
}

impl<'a, V: Copy + PartialEq> ViewBar<'a, V> {
    /// `id` must be unique in the page.
    pub fn new(id: &'static str, tabs: &'a [ViewTab<V>]) -> Self {
        Self { id, tabs, has_theme_picker: false, has_pcb_palette: false, profiler_below: None }
    }

    /// Adds the theme picker, for a page without an app bar above it.
    pub fn theme_picker(mut self, is_shown: bool) -> Self {
        self.has_theme_picker = is_shown;
        self
    }

    /// Adds the choice of PCB colours, for a page that draws the layers of a board.
    pub fn pcb_palette(mut self, is_shown: bool) -> Self {
        self.has_pcb_palette = is_shown;
        self
    }

    /// Leaves out the profiler's tab, for a page whose tabs each have a row of tabs below. `is_in_view` is whether the
    /// row of the view that shows has it. The page then shows and hides the profiler itself.
    pub fn profiler_below(mut self, is_in_view: bool) -> Self {
        self.profiler_below = Some(is_in_view);
        self
    }

    /// Draws the bar and returns the view whose tab was clicked. That click also hides `profiler`, which
    /// is over all views while it shows. `add_tools` draws what comes after the tabs, and is told whether
    /// the bar is too narrow for their full size.
    pub fn show(
        self,
        ui: &mut Ui,
        view: V,
        profiler: &SharedProfiler,
        add_tools: impl FnOnce(&mut Ui, bool),
    ) -> Option<V> {
        let frame = Frame::side_top_panel(ui.style()).inner_margin(Margin::symmetric(8, 0));
        let bar = Panel::top(self.id).frame(frame).show(ui, |ui| {
            MenuBar::new()
                .ui(ui, |ui| {
                    ui.set_min_height(HEIGHT);
                    egui::Sides::new()
                        .shrink_left()
                        .height(HEIGHT)
                        .show(
                            ui,
                            |ui| self.left_ui(ui, view, profiler, add_tools),
                            |ui| {
                                if self.has_theme_picker {
                                    theme_picker(ui);
                                }
                                StyleGallery::button(ui);
                                if self.has_pcb_palette {
                                    // A menu bar's padding is for buttons without a frame
                                    let style = ui.ctx().global_style();
                                    ui.spacing_mut().button_padding = style.spacing.button_padding;
                                    pcb_stackup::ui::pcb_theme_picker(ui);
                                }
                                ui.add_space(8.0);
                            },
                        )
                        .0
                })
                .inner
        });
        bar.inner
    }

    fn left_ui(
        &self,
        ui: &mut Ui,
        view: V,
        profiler: &SharedProfiler,
        add_tools: impl FnOnce(&mut Ui, bool),
    ) -> Option<V> {
        let titles = self.tabs.iter().map(|tab| tab.title.clone()).collect();
        let available = ui.max_rect().width();
        shrink_to_fit(ui, self.id, titles, available, |ui, is_narrow| {
            let picked = self.tabs_ui(ui, view, profiler, is_narrow);
            add_tools(ui, is_narrow);
            (picked, ui.min_rect().width())
        })
    }

    fn tabs_ui(
        &self,
        ui: &mut Ui,
        view: V,
        profiler: &SharedProfiler,
        is_narrow: bool,
    ) -> Option<V> {
        let has_profiler = profiler.showing();
        let is_over_view = has_profiler && self.profiler_below != Some(true);
        let mut picked = None;
        for tab in self.tabs {
            if tab.show(ui, !is_over_view && tab.id == view, is_narrow).clicked() {
                picked = Some(tab.id);
            }
        }
        if self.profiler_below.is_some() {
            return picked;
        }
        if picked.is_some() {
            profiler.show(false);
        }
        let shortcut = ui.ctx().format_shortcut(&profiler_panel::SHORTCUT);
        let profiler_tab = ViewTab {
            shrinks: true,
            ..ViewTab::new((), "Profiler").icon(icons::ICON_SPEED).hover(format!(
                "CPU and GPU time on one timeline, a flamegraph, and why the GPU sat idle: {shortcut}"
            ))
        };
        if profiler_tab.show(ui, has_profiler, is_narrow).clicked() {
            profiler.show(true);
        }
        picked
    }
}
