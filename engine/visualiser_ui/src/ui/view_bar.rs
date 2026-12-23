//! The bar at the top of every page: its views, the workbench and the profiler as tabs, then the
//! page's own tools.

use egui::{Frame, Margin, MenuBar, Panel, Ui};

use super::StyleGallery;
use super::chrome::tab_of_height;
use super::theme::{MaterialIcon, icon_text, icons, theme_picker};
use crate::profiler_panel::{self, SharedProfiler};

const HEIGHT: f32 = 36.0;

/// A tab of a [`ViewBar`], which shows the view `id`.
#[derive(Clone, Copy, Debug)]
pub struct ViewTab<'a, V> {
    pub id: V,
    pub icon: MaterialIcon,
    pub title: &'a str,
    /// Shown on hover, unless it is empty.
    pub hover: &'a str,
}

impl<'a, V> ViewTab<'a, V> {
    pub fn new(id: V, icon: MaterialIcon, title: &'a str) -> Self {
        Self { id, icon, title, hover: "" }
    }

    /// The tab of the workbench, which is the same on every page.
    pub fn workbench(id: V) -> Self {
        Self {
            hover: "The scene, its layers and mesh, and the fields in it",
            ..Self::new(id, icons::ICON_DASHBOARD, "Workbench")
        }
    }
}

/// The bar above the views of a page. It ends with the profiler's tab and, at the right, the button of the
/// style gallery.
#[must_use = "call `show`"]
pub struct ViewBar<'a, V> {
    id: &'static str,
    tabs: &'a [ViewTab<'a, V>],
    has_theme_picker: bool,
}

impl<'a, V: Copy + PartialEq> ViewBar<'a, V> {
    /// `id` must be unique in the page.
    pub fn new(id: &'static str, tabs: &'a [ViewTab<'a, V>]) -> Self {
        Self { id, tabs, has_theme_picker: false }
    }

    /// Adds the theme picker, for a page without an app bar above it.
    pub fn theme_picker(mut self, is_shown: bool) -> Self {
        self.has_theme_picker = is_shown;
        self
    }

    /// Draws the bar and returns the view whose tab was clicked. That click also hides `profiler`, which
    /// is over all views while it shows. `add_tools` draws what comes after the tabs.
    pub fn show(
        self,
        ui: &mut Ui,
        view: V,
        profiler: &SharedProfiler,
        add_tools: impl FnOnce(&mut Ui),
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
                            |ui| {
                                let picked = self.tabs_ui(ui, view, profiler);
                                add_tools(ui);
                                picked
                            },
                            |ui| {
                                if self.has_theme_picker {
                                    theme_picker(ui);
                                }
                                StyleGallery::button(ui);
                            },
                        )
                        .0
                })
                .inner
        });
        bar.inner
    }

    fn tabs_ui(&self, ui: &mut Ui, view: V, profiler: &SharedProfiler) -> Option<V> {
        let has_profiler = profiler.showing();
        let mut picked = None;
        for tab in self.tabs {
            let is_shown = !has_profiler && tab.id == view;
            let text = icon_text(tab.icon, tab.title);
            let mut response = tab_of_height(ui, is_shown, text, HEIGHT);
            if !tab.hover.is_empty() {
                response = response.on_hover_text(tab.hover);
            }
            if response.clicked() {
                picked = Some(tab.id);
                profiler.show(false);
            }
        }
        let shortcut = ui.ctx().format_shortcut(&profiler_panel::SHORTCUT);
        let text = icon_text(icons::ICON_SPEED, "Profiler");
        let clicked = tab_of_height(ui, has_profiler, text, HEIGHT)
            .on_hover_text(format!(
                "CPU and GPU time on one timeline, a flamegraph, and why the GPU sat idle: {shortcut}"
            ))
            .clicked();
        if clicked {
            profiler.show(true);
        }
        picked
    }
}
