//! The assistant on the whole app, offscreen.
#![cfg(not(target_arch = "wasm32"))]

use std::{thread, time::Duration};

use app_assistant::{Assistant, outline::{Item, Outline}, tools::Answer};
use egui::accesskit::Role;
use egui_kittest::Harness;
use serde_json::{Value, json};
use visualiser_ui::{kittest, ui::theme};
use workbench_app::app::{PageId, WorkbenchApp};

struct App {
    window: Harness<'static, WorkbenchApp>,
    assistant: Assistant,
}

impl App {
    fn new(page: PageId) -> Self {
        let mut assistant = None;
        let window = Harness::builder()
            .with_size([1440.0, 900.0])
            .with_accessibility_check(false)
            .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(kittest::shared_render_state()))
            .build_eframe(|cc| {
                theme::install(&cc.egui_ctx);
                assistant = Some(Assistant::new(&cc.egui_ctx));
                WorkbenchApp::new(page, None)
            });
        let mut app = Self { window, assistant: assistant.unwrap() };
        // The first results of the quick solvers
        for _ in 0..200 {
            app.window.step();
            thread::sleep(Duration::from_millis(5));
        }
        app
    }

    /// Calls a tool as the model does, from another thread, while the app draws.
    fn call(&mut self, tool: &'static str, args: Value) -> Result<String, String> {
        let assistant = self.assistant.clone();
        let call = thread::spawn(move || assistant.call(tool, &args));
        while !call.is_finished() {
            self.window.step();
            thread::sleep(Duration::from_millis(1));
        }
        call.join().unwrap().map(|answer| match answer {
            Answer::Text(text) => text,
            Answer::Picture(png) => format!("{:?}", png.size),
        })
    }

    fn outline(&mut self) -> Outline {
        let assistant = self.assistant.clone();
        let call = thread::spawn(move || assistant.outline());
        while !call.is_finished() {
            self.window.step();
            thread::sleep(Duration::from_millis(1));
        }
        call.join().unwrap().unwrap()
    }
}

/// On all tabs of a page, every control has a name, and no two buttons or checkboxes of a panel share one. Otherwise
/// neither a screen reader nor the assistant can tell them apart.
fn check_names(page: PageId) {
    let mut app = App::new(page);
    let is_page = |name: &str| PageId::ALL.iter().any(|page| page.title() == name);
    let mut problems = std::collections::BTreeSet::new();
    // Each tab, after those that were open where it was found, as it may be inside of them
    let mut ways: Vec<Vec<String>> = vec![Vec::new()];
    let mut next = 0;
    while let Some(way) = ways.get(next).cloned() {
        next += 1;
        for (i, tab) in way.iter().enumerate() {
            let opened = app.call("open_tab", json!({"name": tab}));
            assert!(opened.is_ok() || i + 1 < way.len(), "{way:?}: {opened:?}");
        }
        let shown = way.last().map_or(page.title(), String::as_str);
        let outline = app.outline();
        let tabs = || outline.tabs().filter(|tab| !is_page(&tab.name));
        let open: Vec<_> = tabs().filter(|tab| tab.is_on == Some(true)).map(|tab| tab.name.clone()).collect();
        for tab in tabs() {
            if !ways.iter().any(|way| way.last() == Some(&tab.name)) {
                ways.push(open.iter().chain([&tab.name]).cloned().collect());
            }
        }
        let items = &outline.items;
        for item in items.iter().filter(|item| !matches!(item.role, Role::Label | Role::Image)) {
            // egui names a number after its unit if nothing else does
            let is_only_value = !matches!(item.role, Role::Button | Role::Tab) && item.value.contains(&item.name);
            if item.name.is_empty() || is_only_value {
                problems.insert(format!("{shown}: {:?} without a name, {:?} {:?}", item.role, item.value, item.help));
            }
            let is_same = |other: &&Item| {
                (other.role, other.panel, &other.name) == (item.role, item.panel, &item.name)
            };
            if matches!(item.role, Role::Button | Role::CheckBox) && items.iter().filter(is_same).count() > 1 {
                problems.insert(format!("{shown}: more than one {:?} {:?}", item.role, item.name));
            }
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// Goes over the app's own list, so that a new page is checked too. The pages are checked at the same time, as opening
/// all of their tabs takes some seconds.
#[test]
fn gpu_every_page_has_names() {
    let checks: Vec<_> = PageId::ALL.iter().map(|&page| (page, thread::spawn(move || check_names(page)))).collect();
    let failed: Vec<_> =
        checks.into_iter().filter_map(|(page, check)| check.join().is_err().then_some(page.title())).collect();
    assert!(failed.is_empty(), "see above for what is wrong on {failed:?}");
}

#[test]
fn gpu_the_tools_change_nothing_but_the_tab() {
    let mut app = App::new(PageId::TransmissionLine);
    let before = app.call("look", json!({})).unwrap();
    assert_eq!(app.call("point_at", json!({"control": " "})).unwrap_err(), "`point_at` needs `control`");
    for control in ["Remove L1", "Find W", "W on L1", "Run 3D", "Coplanar guard", "Phased Array 3D"] {
        app.call("point_at", json!({"control": control})).unwrap();
        assert_eq!(app.call("look", json!({})).unwrap(), before, "after pointing at {control}");
    }
    for name in ["Tests", "Phased Array 3D", "Via", "PCB Import", "Tests", "Transmission Line"] {
        app.call("open_tab", json!({"name": name})).unwrap();
        let page = app.call("look", json!({})).unwrap();
        assert!(page.contains(&format!("tab \"{name}\" (open)")), "{name} is open: {page}");
    }
    app.call("open_tab", json!({"name": "Measurements"})).unwrap();
    let plot = app.call("read_plot", json!({})).unwrap();
    assert!(plot.contains("Trace width W") && plot.contains("Target"), "{plot}");
    let shown = app.call("open_tab", json!({"name": "2D Workbench"})).unwrap();
    assert!(shown.contains("checkbox \"Show Mesh\""), "the layers can be hidden: {shown}");
    app.call("open_tab", json!({"name": "Calculator"})).unwrap();
    assert_eq!(app.call("look", json!({})).unwrap(), before, "after opening other tabs");
}

/// Apps without a window, to try models on: one for each of the files in `ASSISTANT_FILES`, until the first is deleted.
#[test]
#[ignore = "runs until it is stopped"]
fn gpu_serve() {
    let files = std::env::var("ASSISTANT_FILES").unwrap();
    let files: Vec<std::path::PathBuf> = files.split(';').map(Into::into).collect();
    std::fs::write(&files[0], "").unwrap();
    thread::scope(|scope| {
        for file in &files {
            scope.spawn(|| {
                let mut app = App::new(PageId::Tests);
                app_assistant::link::serve(app.assistant.clone(), file).unwrap();
                while files[0].exists() {
                    app.window.step();
                    thread::sleep(Duration::from_millis(60));
                }
            });
        }
    });
}
