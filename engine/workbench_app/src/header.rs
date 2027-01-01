//! The app row: the bar above every page, which switches between them.

use egui::{Button, OpenUrl, Response, RichText, Role, Ui, WidgetInfo};
use visualiser_ui::ui::{self, MaterialIcon, icon_text, icons};

use crate::app::{GALLERY_SHORTCUT, PageId};

const NAME: &str = "Impedance Lab";
/// The height of a tab.
const HEIGHT: f32 = 30.0;
const ID: &str = "workbench_app_header";

/// Where the rest of the website is, relative to the workbench.
#[derive(Clone, Debug)]
pub struct SiteLinks {
    pub home: String,
    pub docs: String,
    pub rust_docs: String,
}

/// The name of the app, a tab for every page and the choice of theme. In the desktop app, the robot for AI agents is at the
/// far right.
///
/// On a website the name and the tabs are links, so that the browser's back button and new tabs work, and it also
/// links to the docs.
#[must_use = "call `show`"]
pub struct AppHeader<'a> {
    active: PageId,
    site: Option<&'a SiteLinks>,
}

impl<'a> AppHeader<'a> {
    pub fn new(active: PageId, site: Option<&'a SiteLinks>) -> Self {
        Self { active, site }
    }

    /// Returns the page to switch to. On a website that is always `None`: a click changes the address instead.
    pub fn show(self, ui: &mut Ui) -> Option<PageId> {
        self.show_with(ui, |_| ())
    }

    /// [`Self::show`], with what `add_last` draws at the far right.
    pub fn show_with(self, ui: &mut Ui, mut add_last: impl FnMut(&mut Ui)) -> Option<PageId> {
        // No vertical margin, so the selected tab's underline sits on the panel's edge.
        let frame = egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 0));
        let bar = egui::Panel::top(ID).frame(frame).show(ui, |ui| {
            // The docs become icons first, so that the pages keep their titles for as long as they can
            let available = ui.available_width();
            ui::shrink_to_fit(ui, ID, Vec::new(), available, |ui, has_small_docs| {
                if !has_small_docs {
                    return self.row_ui(ui, false, false, &mut add_last);
                }
                let picked = ui::shrink_to_fit(ui, "workbench_app_header_tabs", Vec::new(), available, |ui, is_narrow| {
                    self.row_ui(ui, true, is_narrow, &mut add_last)
                });
                (picked, available)
            })
        });
        bar.inner
    }

    /// Returns the page that was clicked, and the width that the row needs.
    fn row_ui(
        &self,
        ui: &mut Ui,
        has_small_docs: bool,
        is_narrow: bool,
        add_last: &mut dyn FnMut(&mut Ui),
    ) -> (Option<PageId>, f32) {
        let gap = ui.spacing().item_spacing.x;
        let ((picked, left), right) = egui::Sides::new().height(HEIGHT).shrink_left().show(
            ui,
            |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                self.name_ui(ui, is_narrow);
                ui.add_space(if is_narrow { 4.0 } else { 12.0 });
                let picked = self.tabs_ui(ui, is_narrow);
                (picked, ui.min_rect().width())
            },
            |ui| {
                add_last(ui);
                ui::theme_picker(ui);
                self.docs_ui(ui, has_small_docs);
                ui.min_rect().width()
            },
        );
        (picked, left + gap + right)
    }

    fn name_ui(&self, ui: &mut Ui, is_narrow: bool) {
        let Some(site) = self.site else {
            let shortcut = ui.ctx().format_shortcut(&GALLERY_SHORTCUT);
            ui.strong(NAME).on_hover_text(format!("Style gallery: {shortcut}"));
            return;
        };
        let response = if is_narrow {
            named(ui.add(ui::icon_button(icons::ICON_HOME)), "Home page")
        } else {
            ui.add(Button::new(RichText::new(NAME).strong()).frame_when_inactive(false)).on_hover_text("Home page")
        };
        open_on_click(ui, &response, &site.home, false);
    }

    fn tabs_ui(&self, ui: &mut Ui, is_narrow: bool) -> Option<PageId> {
        let mut picked = None;
        for &page in PageId::ALL {
            let is_active = self.active == page;
            let title = if is_narrow { "" } else { page.title() };
            let tab = ui::tab(ui, is_active, icon_text(page.icon(), title));
            if is_narrow {
                tab.widget_info(|| WidgetInfo::selected(Role::Tab, true, is_active, page.title()));
            }
            // An icon alone says its name first
            let tab = tab.on_hover_text(if is_narrow {
                format!("{}: {}", page.title(), page.about())
            } else {
                page.about().to_owned()
            });
            if self.site.is_some() {
                open_on_click(ui, &tab, &page.href(), false);
            } else if tab.clicked() {
                picked = Some(page);
            }
        }
        picked
    }

    /// Draws from right to left.
    fn docs_ui(&self, ui: &mut Ui, is_small: bool) {
        let Some(site) = self.site else { return };
        let mut link = |icon: MaterialIcon, title: &str, url: &str| {
            let response = if is_small {
                named(ui.add(ui::icon_button(icon)), title)
            } else {
                ui.add(Button::new(icon_text(icon, title)).frame_when_inactive(false))
                    .on_hover_text(format!("{title}, in a new tab"))
            };
            open_on_click(ui, &response, url, true);
        };
        link(icons::ICON_MENU_BOOK, "Docs", &site.docs);
        link(icons::ICON_CODE, "Rust Docs", &site.rust_docs);
    }
}

/// Gives an icon without text a name, for screen readers and on hover.
fn named(response: Response, name: &str) -> Response {
    let is_enabled = response.enabled();
    response.widget_info(|| WidgetInfo::labeled(Role::Button, is_enabled, name));
    response.on_hover_text(name)
}

/// Follows a link like a browser does: a middle click, or a click with Ctrl held, always opens a new tab.
fn open_on_click(ui: &Ui, response: &Response, url: &str, in_new_tab: bool) {
    let in_background = response.clicked_with_open_in_background();
    if in_background || response.clicked() {
        ui.ctx().open_url(OpenUrl { url: url.to_owned(), new_tab: in_new_tab || in_background });
    }
}
