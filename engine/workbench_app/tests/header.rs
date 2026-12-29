//! The app row: it switches pages in the desktop app, and follows links on the website.
#![cfg(not(target_arch = "wasm32"))]

use egui::{Modifiers, OpenUrl, OutputCommand};
use egui_kittest::{Harness, kittest::Queryable as _};
use visualiser_ui::ui::theme;
use workbench_app::{
    app::PageId,
    header::{AppHeader, SiteLinks},
};

struct State {
    site: Option<SiteLinks>,
    picked: Option<PageId>,
    opened: Vec<OpenUrl>,
}

fn site() -> SiteLinks {
    SiteLinks { home: "../".into(), docs: "../docs/".into(), rust_docs: "../rustdocs/".into() }
}

fn harness(width: f32, site: Option<SiteLinks>) -> Harness<'static, State> {
    let mut h = Harness::builder().with_size([width, 100.0]).with_context_setup(theme::install).build_ui_state(
        |ui, state: &mut State| {
            if let Some(page) = AppHeader::new(PageId::Tests, state.site.as_ref()).show(ui) {
                state.picked = Some(page);
            }
            // A step can draw several frames, and only the output of the last one is kept
            state.opened.extend(ui.ctx().output(|out| {
                let urls = out.commands.iter().filter_map(|command| match command {
                    OutputCommand::OpenUrl(url) => Some(url.clone()),
                    _ => None,
                });
                urls.collect::<Vec<_>>()
            }));
        },
        State { site, picked: None, opened: Vec::new() },
    );
    h.run();
    h
}

/// The links that a click on `label` opens.
fn opened(h: &mut Harness<'static, State>, label: &str, modifiers: Modifiers) -> Vec<OpenUrl> {
    h.get_by_label_contains(label).click_modifiers(modifiers);
    h.run();
    std::mem::take(&mut h.state_mut().opened)
}

#[test]
fn the_desktop_app_switches_pages_itself() {
    let mut h = harness(1440.0, None);
    assert!(h.query_by_label_contains("Docs").is_none());
    assert_eq!(opened(&mut h, "PCB Import", Modifiers::NONE), []);
    assert_eq!(h.state().picked, Some(PageId::PcbImport));
}

#[test]
fn the_website_follows_links() {
    // In a narrow bar they are icons with the same names
    for width in [1440.0, 480.0] {
        let mut h = harness(width, Some(site()));
        assert_eq!(opened(&mut h, "PCB Import", Modifiers::NONE), [OpenUrl::same_tab("#/pcb-import")]);
        assert_eq!(opened(&mut h, "PCB Import", Modifiers::CTRL), [OpenUrl::new_tab("#/pcb-import")]);
        assert_eq!(opened(&mut h, "Rust Docs", Modifiers::NONE), [OpenUrl::new_tab("../rustdocs/")]);
        assert_eq!(h.state().picked, None);
    }
}

/// The docs become icons before the pages do.
#[test]
fn pages_keep_their_titles_the_longest() {
    let is_icon = |h: &Harness<'static, State>, name: &str| h.get_by_label_contains(name).rect().width() < 50.0;
    for (width, small_docs, small_tabs) in [(1440.0, false, false), (1024.0, true, false), (480.0, true, true)] {
        let h = harness(width, Some(site()));
        assert_eq!(is_icon(&h, "Rust Docs"), small_docs, "{width}");
        assert_eq!(is_icon(&h, "PCB Import"), small_tabs, "{width}");
    }
}

#[test]
fn a_narrow_bar_keeps_everything_in_view() {
    let h = harness(480.0, Some(site()));
    let mut names: Vec<_> = PageId::ALL.iter().map(|page| page.title()).collect();
    names.extend(["Home page", "Rust Docs"]);
    for name in names {
        let rect = h.get_by_label(name).rect();
        assert!(rect.left() >= 0.0 && rect.right() <= 480.0, "{name} is at {rect:?}");
    }
}

/// Writes pictures of the bar to `target/ui_previews/`, to look at after a change.
#[test]
#[ignore = "preview: run by hand"]
fn gpu_preview() {
    for (name, width, site) in
        [("wide", 1440.0, Some(site())), ("medium", 1024.0, Some(site())), ("narrow", 480.0, Some(site())), ("native", 1024.0, None)]
    {
        visualiser_ui::kittest::render_themes_to_png(&format!("app_header_{name}"), [width, 60.0], move |ui| {
            AppHeader::new(PageId::Via, site.as_ref()).show(ui);
        })
        .unwrap();
    }
}
