//! The workbench as a page of the website: its address says which page shows, and the choice of theme is shared with the
//! home page and the docs.

use eframe::egui::ThemePreference;
use wasm_bindgen::{JsCast as _, closure::Closure};

use crate::{
    app::{PageId, WorkbenchApp},
    header::SiteLinks,
};

/// Where VitePress keeps the choice of theme, which the home page (`web_app/src/composables/useTheme.ts`) uses too.
const THEME_KEY: &str = "vitepress-theme-appearance";

/// The [`WorkbenchApp`] in a browser.
pub struct WebApp {
    app: WorkbenchApp,
    saved_theme: ThemePreference,
}

impl WebApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let saved_theme = read_theme();
        cc.egui_ctx.set_theme(saved_theme);
        follow_theme_of_other_tabs(cc.egui_ctx.clone());
        // The website is built with the workbench in `/app/`
        let site = SiteLinks {
            home: "../".to_owned(),
            docs: "../docs/".to_owned(),
            rust_docs: "../rustdocs/ec_fdtd_3d/".to_owned(),
        };
        let page = page_of(&cc.integration_info);
        Self { app: WorkbenchApp::new(page, Some(site)), saved_theme }
    }
}

impl eframe::App for WebApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // eframe keeps the hash up to date, and draws a frame when it changes
        self.app.show_page(page_of(frame.info()));
        self.app.ui(ui, frame);

        let theme = ui.ctx().options(|options| options.theme_preference);
        if theme != self.saved_theme {
            self.saved_theme = theme;
            save_theme(theme);
        }
    }
}

fn page_of(info: &eframe::IntegrationInfo) -> PageId {
    PageId::from_hash(&info.web_info.location.hash).unwrap_or(PageId::Tests)
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

fn parse_theme(saved: Option<&str>) -> ThemePreference {
    match saved {
        Some("dark") => ThemePreference::Dark,
        Some("light") => ThemePreference::Light,
        _ => ThemePreference::System,
    }
}

fn read_theme() -> ThemePreference {
    let saved = storage().and_then(|storage| storage.get_item(THEME_KEY).ok()?);
    parse_theme(saved.as_deref())
}

fn save_theme(theme: ThemePreference) {
    let value = match theme {
        ThemePreference::Dark => "dark",
        ThemePreference::Light => "light",
        ThemePreference::System => "auto",
    };
    if let Some(Err(err)) = storage().map(|storage| storage.set_item(THEME_KEY, value)) {
        log::warn!("The theme can't be saved: {err:?}");
    }
}

/// The browser only sends this event to the other tabs, not to the one that made the change.
fn follow_theme_of_other_tabs(ctx: egui::Context) {
    let Some(window) = web_sys::window() else { return };
    let on_storage = Closure::<dyn FnMut(web_sys::StorageEvent)>::new(move |event: web_sys::StorageEvent| {
        if event.key().as_deref() == Some(THEME_KEY) {
            ctx.set_theme(parse_theme(event.new_value().as_deref()));
            ctx.request_repaint();
        }
    });
    if let Err(err) = window.add_event_listener_with_callback("storage", on_storage.as_ref().unchecked_ref()) {
        log::warn!("The theme of other tabs can't be followed: {err:?}");
    }
    on_storage.forget();
}
