//! The assistant on the whole app, offscreen.
#![cfg(not(target_arch = "wasm32"))]

use std::{io::Write as _, thread, time::{Duration, Instant}};

use app_assistant::{Assistant, outline::{Item, Outline}, tools::Answer};
use egui::accesskit::Role;
use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use serde_json::{Value, json};
use visualiser_ui::{kittest, ui::theme};
use workbench_app::app::{PageId, WorkbenchApp};

fn plots_folder() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("assistant_plots")
}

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
                assistant = Some(Assistant::new(&cc.egui_ctx, plots_folder()));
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
        self.call_while(tool, args, |_| ())
    }

    /// [`Self::call`], with what a `user` does half a second after that.
    fn call_while(
        &mut self,
        tool: &'static str,
        args: Value,
        user: impl FnOnce(&mut Harness<'static, WorkbenchApp>),
    ) -> Result<String, String> {
        let assistant = self.assistant.clone();
        let call = thread::spawn(move || assistant.call(tool, &args));
        let (start, mut user) = (Instant::now(), Some(user));
        while !call.is_finished() {
            if start.elapsed() > Duration::from_millis(500)
                && let Some(user) = user.take()
            {
                user(&mut self.window);
            }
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
/// neither a screen reader nor the assistant can tell them apart. What a design is made of, in the Calculator, also has a
/// help text.
fn check_names(page: PageId) {
    let mut app = App::new(page);
    let is_page = |name: &str| PageId::ALL.iter().any(|page| page.title() == name);
    let mut problems = std::collections::BTreeSet::new();
    // Each tab, after those that were open where it was found, as it may be inside of them
    let mut ways: Vec<Vec<String>> = vec![Vec::new()];
    // Two tools of a page can each have tabs with the same names
    let mut seen = std::collections::BTreeSet::new();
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
        let row = tabs().next().map(|tab| tab.rect.center().y);
        for tab in tabs() {
            let is_below = row.is_some_and(|row| (tab.rect.center().y - row).abs() > 1.0);
            if seen.insert((open.first().filter(|_| is_below).cloned(), tab.name.clone())) {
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
            let is_input = matches!(item.role, Role::SpinButton | Role::ComboBox | Role::CheckBox | Role::Slider);
            if shown == "Calculator" && is_input && item.help.is_empty() {
                problems.insert(format!("{shown}: {:?} {:?} without a help text", item.role, item.name));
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
    for control in ["Remove L1", "Find W", "W on L1", "Run 3D", "Coplanar guard", "Antenna"] {
        app.call("point_at", json!({"control": control})).unwrap();
        assert_eq!(app.call("look", json!({})).unwrap(), before, "after pointing at {control}");
    }
    for name in ["Tests", "Antenna", "Via", "PCB Import", "Tests", "Transmission Line"] {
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

#[test]
fn gpu_the_model_hears_what_the_user_and_the_solvers_do_to_a_line() {
    let mut app = App::new(PageId::TransmissionLine);
    let set_width = |mm: f64| move |window: &mut Harness<'static, WorkbenchApp>| {
        window.get_by_label("W on L1").set_value_accesskit(mm);
    };
    let page = app.call("look", json!({})).unwrap();
    let solvers = "Solvers\n  2D: done (runs by itself after each change)\n  3D: not started (only the user starts it";
    assert!(page.contains(solvers), "{page}");
    let nothing = app.call("wait_for", json!({"seconds": 1})).unwrap();
    assert!(nothing.starts_with("Not yet: the user has changed nothing"), "{nothing}");

    let widened = app.call_while("wait_for", json!({}), set_width(0.5)).unwrap();
    println!("{widened}\n");
    assert!(widened.contains("\"W on L1\": 0.34 → 0.5"), "{widened}");
    assert!(widened.contains("Z0 (Ω) | ") && widened.contains("2D: done"), "with the new result: {widened}");
    // What happens between two calls isn't missed
    set_width(0.4)(&mut app.window);
    app.window.run_steps(5);
    let between = app.call("wait_for", json!({})).unwrap();
    assert!(between.contains("\"W on L1\": 0.50 → 0.40"), "{between}");

    let ran = app.call_while("wait_for", json!({"solver": "3d", "seconds": 50}), |window| {
        window.get_by_label_contains("Run 3D").click();
    });
    let ran = ran.unwrap();
    println!("{ran}\n");
    assert!(ran.contains("3D: not started → done") && ran.contains("3D: done"), "{ran}");
    let outdated = app.call_while("wait_for", json!({}), set_width(0.3)).unwrap();
    println!("{outdated}\n");
    assert!(outdated.contains("3D: outdated, of a design before. Changed since: W"), "{outdated}");

    let moved = app.call_while("wait_for", json!({}), |window| window.get_by_label("Measurements").click()).unwrap();
    assert!(moved.contains("opened the tab \"Measurements\""), "{moved}");
    let unknown = app.call("wait_for", json!({"solver": "2.5D"})).unwrap_err();
    assert!(unknown.contains("There are: \"2D\", \"3D\""), "{unknown}");
}

#[test]
fn gpu_a_plot_is_saved_for_a_script() {
    let mut app = App::new(PageId::Via);
    let page = app.call("look", json!({})).unwrap();
    assert!(page.contains("Solvers\n  2.5D: done (runs by itself after each change)\n  3D: not started ("), "{page}");
    app.call("open_tab", json!({"name": "Measurements"})).unwrap();
    let saved = app.call("export_plot", json!({"name": "TDR"})).unwrap();
    println!("{saved}\n");
    let path = saved.lines().next().unwrap().split_once(" to ").unwrap().1;
    let plot: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(plot["title"].as_str().unwrap().contains("TDR"));
    assert!(plot["context"].to_string().contains("0.30 mm"), "which design it is of: {}", plot["context"]);
    assert!(plot["curves"][0]["x"].as_array().unwrap().len() > 10);
    // The same again is the same file, and another design doesn't write over it
    let again = app.call("export_plot", json!({"name": "TDR"})).unwrap();
    let elsewhere = app.call("propose", json!({"changes": [{"control": "Drill Ø, signal via", "value": 0.2}]}));
    assert!(elsewhere.unwrap_err().contains("It was on the tab \"Calculator\""));
    assert!(again.contains(path), "{again}");
    app.call("open_tab", json!({"name": "Calculator"})).unwrap();
    let change = json!({"changes": [{"control": "Drill Ø, signal via", "value": 0.2}]});
    app.call_while("propose", change, |window| window.get_by_label("Apply").click()).unwrap();
    app.call("open_tab", json!({"name": "Measurements"})).unwrap();
    let other = app.call("export_plot", json!({"name": "TDR"})).unwrap();
    assert!(!other.contains(path), "{other}");
    assert_eq!(serde_json::from_str::<Value>(&std::fs::read_to_string(path).unwrap()).unwrap(), plot);

    assert!(app.call("export_plot", json!({"name": "no such"})).unwrap_err().contains("There are: "));
}

#[test]
fn gpu_a_guide_leads_the_user_to_a_pair() {
    let mut app = App::new(PageId::TransmissionLine);
    let steps = json!({"steps": [
        {"control": "Calculator", "say": "Open the calculator."},
        {"control": "Single-ended or differential", "say": "Choose a pair.", "value": "differential"},
        {"control": "Zdiff target", "say": "Enter the impedance.", "value": 90},
        {"control": "Find S", "say": "Let the app find the gap."},
    ]});
    let through = app.call_while("guide", steps, |window| {
        // Longer than a value has to stay the same
        let wait = |window: &mut Harness<'static, WorkbenchApp>| window.run_steps(20);
        window.get_by_label_contains("Step 2 of 4");
        window.get_by_label("Single-ended or differential").click();
        wait(window);
        window.get_by_label_contains("Step 2 of 4");
        window.get_by_label("differential").click();
        wait(window);
        window.get_by_label_contains("Step 3 of 4");
        window.get_by_label("Zdiff target").set_value_accesskit(95.0);
        wait(window);
        window.get_by_label("Now 95.0 Ω. It should be 90");
        window.get_by_label("Zdiff target").set_value_accesskit(90.0);
        wait(window);
        window.get_by_label_contains("Step 4 of 4");
        window.get_by_label("Back").click();
        wait(window);
        window.get_by_label("Next").click();
        wait(window);
        window.get_by_label("Find S").click();
    });
    let through = through.unwrap();
    println!("{through}\n");
    assert!(through.starts_with("The user is through the guide with 4 steps\n"), "{through}");
    assert!(through.contains("single-ended → differential") && through.contains("2D: done"), "{through}");

    let unknown = json!({"steps": [{"control": "Find the gap", "say": "Not on the page."}]});
    let stuck = app.call("guide", unknown).unwrap();
    assert!(stuck.contains("\"Find the gap\" isn't on the page") && stuck.contains("Do you mean"), "{stuck}");
    let page = app.call("look", json!({})).unwrap();
    assert!(page.contains("Guide\n  The user is at step 1 of 1") && !page.contains("Not on the page."), "{page}");
    let stopped = app.call_while("wait_for", json!({}), |window| window.get_by_label("Stop").click()).unwrap();
    assert!(stopped.contains("The user stopped the guide at step 1"), "{stopped}");
    let page = app.call("look", json!({})).unwrap();
    assert!(!page.contains("Guide\n"), "it is over, and the model knows: {page}");

    let steps = json!({"steps": [{"control": "W on L1", "say": "Make it narrower.", "value": 0.2}]});
    let away = app.call_while("guide", steps, |window| {
        window.get_all_by_label_contains("Via").next().unwrap().click();
    }).unwrap();
    assert!(away.contains("\"W on L1\" isn't on the page") && away.contains("opened the tab \"Via\""), "{away}");
}

/// All fields, lists and checkboxes that the page shows, and what they are set to.
fn settings(app: &mut App) -> Vec<(String, String)> {
    let is_setting = |item: &Item| matches!(item.role, Role::SpinButton | Role::ComboBox | Role::CheckBox);
    let items = app.outline().items.into_iter().filter(is_setting);
    items.map(|item| (item.name, format!("{} {:?} {:?}", item.value, item.number, item.is_on))).collect()
}

/// That all are as `before`. A page can have more of them after a solver has run.
fn check_settings(app: &mut App, before: &[(String, String)]) {
    let now = settings(app);
    let missing: Vec<_> = before.iter().filter(|setting| !now.contains(setting)).collect();
    assert!(missing.is_empty(), "{missing:?}");
}

#[test]
fn gpu_a_proposal_is_applied_and_taken_back() {
    let mut app = App::new(PageId::TransmissionLine);
    let before = settings(&mut app);
    let refused = app.call("propose", json!({"changes": [{"control": "Zdiff target", "value": 90}]})).unwrap_err();
    assert!(refused.contains("no control \"Zdiff target\"") && refused.contains("\"Z0 target\""), "{refused}");

    let changes = json!({"say": "A pair with 90 Ω, on the same layers.", "changes": [
        {"control": "Colour theme", "value": "Light"},
        {"control": "Single-ended or differential", "value": "differential"},
        {"control": "Zdiff target", "value": 90},
        {"control": "W on L1", "value": "0.3"},
        {"control": "Find S"},
    ]});
    let applied = app.call_while("propose", changes, |window| {
        window.get_by_label("not there yet");
        window.get_by_label("Apply").click();
    });
    let applied = applied.unwrap();
    println!("{applied}\n");
    assert!(applied.starts_with("The user applied the proposal\n"), "{applied}");
    assert!(applied.contains("Zdiff (Ω) | 90.0") && applied.contains("\"W on L1\": 0.34 → 0.3"), "{applied}");

    // Also what the user changed since
    app.window.get_by_label("W on L1").set_value_accesskit(0.6);
    app.window.run_steps(5);
    let undone = app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo").click()).unwrap();
    println!("{undone}\n");
    assert!(undone.starts_with("The user took the proposal back with Undo\n"), "{undone}");
    let page = app.call("look", json!({})).unwrap();
    assert!(!page.contains("Proposal\n"), "{page}");
    check_settings(&mut app, &before);
    // The width of the top follows the width again
    app.window.get_by_label("W on L1").set_value_accesskit(0.5);
    app.window.run_steps(20);
    let top = app.outline().items.into_iter().find(|item| item.name == "Top width on L1").unwrap();
    assert!((top.number.unwrap() - 0.475).abs() < 0.001, "{top:?}");

    let dismissed = app.call_while(
        "propose",
        json!({"changes": [{"control": "W on L1", "value": 0.2}]}),
        |window| window.get_by_label("Dismiss").click(),
    );
    assert!(dismissed.unwrap().starts_with("The user dismissed the proposal"));
}

const WITHOUT_ASKING: &str = "Apply the next changes on this tab without asking";

/// Applies a change of the width with the tick, so that the next ones need no click.
fn allow_without_asking(app: &mut App) {
    let first = json!({"changes": [{"control": "W on L1", "value": 0.3}]});
    let allowed = app.call_while("propose", first, |window| {
        window.get_by_label(WITHOUT_ASKING).click();
        window.run_steps(3);
        window.get_by_label("Apply").click();
    });
    let allowed = allowed.unwrap();
    assert!(allowed.starts_with("The user applied the proposal. They let you go on"), "{allowed}");
}

fn allow_without_asking_again(app: &mut App) {
    let next = json!({"changes": [{"control": "W on L1", "value": 0.4}]});
    let next = app.call_while("propose", next, |window| {
        window.get_by_label("Undo all");
        window.get_by_label(WITHOUT_ASKING).click();
        window.run_steps(3);
        window.get_by_label("Apply").click();
    });
    assert!(next.unwrap().contains("without asking"));
}

/// The gap and the antipad of a via are one setting. A model that puts back the gap undoes its own change.
#[test]
fn gpu_the_model_hears_what_follows_from_its_changes() {
    let mut app = App::new(PageId::Via);
    fn propose(app: &mut App, changes: Value) -> (String, String) {
        let changes = json!({"changes": changes});
        let answer = app.call_while("propose", changes, |window| window.get_by_label("Apply").click()).unwrap();
        println!("{answer}\n");
        let (own, follows) = answer.split_once("Part of the same change").unwrap();
        (own.to_owned(), follows.split("\n\n").next().unwrap().to_owned())
    }
    let (own, follows) = propose(&mut app, json!([{"control": "Antipad on L0", "value": 1.3}]));
    assert!(own.contains("\"Antipad on L0\": 1.10 → 1.30") && !own.contains("\"Gap on L0\":"), "{own}");
    assert!(follows.contains("\"Gap on L0\": 0.25 → 0.35") && follows.contains("\"Setup\":"), "{follows}");

    let back = json!([{"control": "Gap on L0", "value": 0.25}]);
    let refused = app.call("propose", json!({"changes": back})).unwrap_err();
    println!("{refused}\n");
    assert!(refused.starts_with("\"Gap on L0\" changed because you set \"Antipad on L0\""), "{refused}");
    // It may still mean that
    let (_, follows) = propose(&mut app, back);
    assert!(follows.contains("\"Antipad on L0\": 1.30 → 1.10"), "{follows}");

    let both = json!([{"control": "Antipad on L0", "value": 1.3}, {"control": "Gap on L0", "value": 0.3}]);
    let (own, _) = propose(&mut app, both);
    assert!(own.contains("\"Antipad on L0\" didn't stay at 1.3") && own.contains("now 1.20"), "{own}");
}

#[test]
fn gpu_the_user_can_let_the_model_apply_without_asking() {
    let mut app = App::new(PageId::TransmissionLine);
    let before = settings(&mut app);
    allow_without_asking(&mut app);
    let page = app.call("look", json!({})).unwrap();
    assert!(!page.contains("without asking"), "the card isn't for the model: {page}");

    let pair = json!({"say": "A pair with 90 Ω.", "changes": [
        {"control": "Single-ended or differential", "value": "differential"},
        {"control": "Zdiff target", "value": 90},
        {"control": "Find S"},
    ]});
    let applied = app.call("propose", pair).unwrap();
    println!("{applied}\n");
    assert!(applied.starts_with("It is applied, as the user lets you"), "{applied}");
    assert!(applied.contains("Zdiff (Ω) | 90.0") && applied.contains("lead them to \"Run 3D\""), "{applied}");
    let refused = app.call("propose", json!({"changes": [{"control": "Run 3D"}]})).unwrap_err();
    assert!(refused.contains("only the user starts a solver"), "{refused}");

    // A guide has a card beside it, and what the user does there is what the model wants
    let steps = json!({"steps": [{"control": "Loss at", "value": "5", "say": "Set it to 5."}]});
    let guided = app.call_while("guide", steps, |window| {
        window.get_by_label("Undo all");
        window.get_by_label("Loss at").set_value_accesskit(5.0);
    });
    assert!(guided.unwrap().starts_with("The user is through the guide"));
    let again = app.call("propose", json!({"changes": [{"control": "W on L1", "value": 0.2}]})).unwrap();
    assert!(again.starts_with("It is applied"), "{again}");

    let undone = app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo all").click()).unwrap();
    println!("{undone}\n");
    assert!(undone.starts_with("The user took back all that was applied on this tab with Undo all. The user decides"));
    check_settings(&mut app, &before);
    app.window.get_by_label("W on L1").set_value_accesskit(0.5);
    app.window.run_steps(20);
    let top = app.outline().items.into_iter().find(|item| item.name == "Top width on L1").unwrap();
    assert!((top.number.unwrap() - 0.475).abs() < 0.001, "it follows the width again: {top:?}");
    let asked = json!({"changes": [{"control": "W on L1", "value": 0.2}]});
    let asked = app.call_while("propose", asked, |window| window.get_by_label("Dismiss").click()).unwrap();
    assert!(asked.starts_with("The user dismissed"), "{asked}");
}

#[test]
fn gpu_the_model_asks_again_after_stop_or_a_change_of_the_user() {
    let mut app = App::new(PageId::TransmissionLine);
    let before = settings(&mut app);
    allow_without_asking(&mut app);
    let stopped = app.call_while("wait_for", json!({}), |window| window.get_by_label("Stop").click()).unwrap();
    assert!(stopped.starts_with("The user decides about each proposal again"), "{stopped}");

    // Undo all is still there while the next one is asked, and is for that too
    allow_without_asking_again(&mut app);
    app.window.get_by_label("W on L1").set_value_accesskit(0.6);
    for _ in 0..4 {
        app.window.run_steps(5);
        thread::sleep(Duration::from_millis(100));
    }
    app.window.get_by_label_contains("as you changed something");
    let next = json!({"changes": [{"control": "W on L1", "value": 0.2}]});
    let next = app.call_while("propose", next, |window| window.get_by_label("Apply").click()).unwrap();
    assert!(next.starts_with("The user applied the proposal. Before that, they made changes of their own"), "{next}");
    assert!(next.lines().next().unwrap().contains("→ 0.6"), "{next}");
    app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo all").click()).unwrap();
    check_settings(&mut app, &before);

    // Only on that tab, and what it is told there can't be undone from another
    allow_without_asking(&mut app);
    app.call("open_tab", json!({"name": "Via"})).unwrap();
    let other = json!({"changes": [{"control": "Antipad on L0", "value": 1.5}]});
    let other = app.call_while("propose", other, |window| {
        window.get_by_label_contains("The assistant may change Transmission Line › Calculator");
        window.get_by_label("Undo all");
        window.get_by_label("Dismiss").click();
    });
    assert!(other.unwrap().starts_with("The user dismissed"));
    app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo all").click()).unwrap();
    check_settings(&mut app, &before);
}

#[test]
fn gpu_the_model_knows_what_is_in_a_closed_list() {
    let mut app = App::new(PageId::TransmissionLine);
    let row = app.call("look", json!({"about": "Single-ended or differential"})).unwrap();
    println!("{row}\n");
    assert!(row.contains("Single-ended or differential can be: \"single-ended\", \"differential\""), "{row}");

    // The setups are a grid with drawings, but have names too
    let row = app.call("look", json!({"about": "Setup"})).unwrap();
    assert!(row.contains("list \"Setup\" = Microstrip Single") && row.contains("\"Stripline Differential\""), "{row}");
    let before = settings(&mut app);
    let stripline = json!({"changes": [{"control": "Setup", "value": "Stripline Differential"}]});
    let applied = app.call_while("propose", stripline, |window| window.get_by_label("Apply").click()).unwrap();
    assert!(applied.contains("\"Setup\": Microstrip Single → Stripline Differential"), "{applied}");
    let undone = app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo").click()).unwrap();
    assert!(undone.starts_with("The user took the proposal back with Undo\n"), "{undone}");
    check_settings(&mut app, &before);

    // The user isn't asked to apply what can't work
    let change = json!([{"control": "Single-ended or differential", "value": "coplanar"}]);
    let refused = app.call("propose", json!({"changes": change})).unwrap_err();
    assert!(refused.contains("has no \"coplanar\" now. It has: \"single-ended\""), "{refused}");
    let steps = json!([{"control": "Single-ended or differential", "value": "coplanar", "say": "Pick it"}]);
    assert_eq!(app.call("guide", json!({"steps": steps})).unwrap_err(), refused);

    // Every list of every tab can be read
    for page in PageId::ALL {
        app.call("open_tab", json!({"name": page.title()})).unwrap();
        let lists: Vec<_> = app.outline().items.into_iter().filter(|item| item.role == Role::ComboBox).collect();
        for list in lists {
            let row = app.call("look", json!({"about": list.name})).unwrap();
            assert!(row.contains(&format!("{} can be: ", list.name)), "{}: {row}", page.title());
        }
    }
}

#[test]
fn gpu_the_impedance_of_a_board_is_told_when_it_is_done() {
    let mut app = App::new(PageId::PcbImport);
    let page = app.call("open_tab", json!({"name": "Trace Impedance"})).unwrap();
    assert!(page.contains("Impedance: not started"), "{page}");
    // It can take a minute, so only the user starts it
    let refused = app.call("propose", json!({"changes": [{"control": "Calculate"}]})).unwrap_err();
    assert!(refused.contains("the card has a button for that"), "{refused}");
    let done = app.call_while("propose", json!({"changes": [{"control": "Sample step", "value": 2}]}), |window| {
        window.get_by_label("Apply and calculate").click();
    });
    println!("{}\n", done.unwrap());
    let done = app.call("wait_for", json!({"solver": "Impedance", "seconds": 50})).unwrap();
    println!("{done}\n");
    assert!(done.contains("Impedance: done"), "{done}");
    app.window.get_by_label("Sample step").set_value_accesskit(3.0);
    let changed = app.call("wait_for", json!({})).unwrap();
    assert!(changed.contains("Impedance: outdated"), "{changed}");
}

#[test]
fn gpu_the_tests_are_told_when_they_are_done() {
    let mut app = App::new(PageId::Tests);
    let page = app.call("look", json!({})).unwrap();
    assert!(page.contains("Tests: not started"), "{page}");
    let run = app.outline().items.into_iter().find(|item| item.name.starts_with("Run Microstrip")).unwrap();
    println!("{}", run.name);
    let done = app.call_while("wait_for", json!({"solver": "Tests", "seconds": 50}), |window| {
        window.get_by_label(&run.name).click();
    });
    println!("{}\n", done.unwrap());

    let page = app.call("open_tab", json!({"name": "2D"})).unwrap();
    println!("{page}\n");
    let done = app.call_while("wait_for", json!({"solver": "2D"}), |window| {
        window.get_by_label("Run Selected").click();
    });
    assert!(done.unwrap().contains("2D: done"));
    app.call("look", json!({})).unwrap();
    let again = app.call_while("wait_for", json!({}), |window| window.get_by_label("Run Selected").click()).unwrap();
    assert!(again.contains("2D: ran, now done"), "it has the same result: {again}");
    let page = app.call("open_tab", json!({"name": "3D FDTD"})).unwrap();
    assert!(page.contains("3D: done"), "it has the result of the summary: {page}");
}

#[test]
fn gpu_a_proposal_can_start_3d() {
    let mut app = App::new(PageId::Via);
    let before = settings(&mut app);
    let changes = json!({"changes": [
        {"control": "Antipad on L0", "value": 1.5},
        {"control": "Antipad on L6", "value": 1.5},
    ]});
    let started = app.call_while("propose", changes, |window| {
        window.get_by_label("Apply and run 3D").click();
    });
    let started = started.unwrap();
    println!("{started}\n");
    assert!(started.starts_with("The user applied the proposal and started 3D"), "{started}");
    assert!(started.contains("3D: running"), "{started}");
    app.window.get_by_label("Undo").click();
    app.window.run_steps(40);
    let after = app.call("look", json!({})).unwrap();
    check_settings(&mut app, &before);
    assert!(after.contains("The user took the proposal back with Undo"), "{after}");
}

#[test]
fn gpu_only_the_user_starts_the_optimiser() {
    let mut app = App::new(PageId::Via);
    app.call("open_tab", json!({"name": "Optimiser"})).unwrap();
    let choice = |app: &mut App| {
        let is_it = |item: &Item| ["2.5D", "3D"].contains(&&*item.name) && item.is_on == Some(true);
        app.outline().items.into_iter().find(is_it).unwrap().name
    };
    assert_eq!(choice(&mut app), "3D");
    let start = json!({"changes": [{"control": "2.5D"}, {"control": "Optimise"}]});
    let refused = app.call("propose", start).unwrap_err();
    assert!(refused.contains("Leave out \"Optimise\""), "{refused}");
    let started = app.call_while("propose", json!({"changes": [{"control": "2.5D"}]}), |window| {
        window.get_by_label("Apply and optimise").click();
    });
    let started = started.unwrap();
    println!("{started}\n");
    assert!(started.starts_with("The user applied the proposal and started Optimiser"), "{started}");
    let done = app.call("wait_for", json!({"solver": "Optimiser", "seconds": 50})).unwrap();
    println!("{done}\n");
    assert!(done.contains("  Optimiser: done"), "{done}");
    assert!(!done.contains("opened the tab \"Optimiser"), "only its title is different: {done}");
    app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo").click()).unwrap();
    assert_eq!(choice(&mut app), "3D");
}

#[test]
fn gpu_a_steered_antenna_is_told_once_it_has_settled() {
    let mut app = App::new(PageId::Antenna);
    app.window.get_by_label("Phased array").click();
    app.window.run_steps(5);
    app.window.get_by_label_contains("Run 3D").click();
    app.window.run_steps(5);
    let settled = app.call("wait_for", json!({"solver": "3D", "seconds": 50})).unwrap();
    assert!(settled.contains("3D: done"), "{settled}");
    let before = settings(&mut app);
    let text = json!({"changes": [{"control": "Taper:", "value": "Binomial"}]});
    let refused = app.call("propose", text).unwrap_err();
    assert!(refused.contains("beside it: Taper: | button \"Uniform\" (on) | button \"Binomial\""), "{refused}");
    let steer = json!({"changes": [{"control": "Elevation θ₀ (°)", "value": 30}]});
    let steered = app.call_while("propose", steer, |window| window.get_by_label("Apply").click()).unwrap();
    println!("{steered}\n");
    assert!(steered.contains("Solvers\n  3D: done") && steered.contains("Elevation of the beam | 30.0° | 2"), "{steered}");
    app.call_while("wait_for", json!({}), |window| window.get_by_label("Undo").click()).unwrap();
    check_settings(&mut app, &before);
}

/// Does what is in `file`, once: a line for each, such as `click Run 3D` or `set W on L1 = 0.3`. Lines after
/// `at Step 2 of 5` are only done if the window shows that.
fn act_as_user(file: &std::path::Path, window: &mut Harness<'static, WorkbenchApp>) {
    let Ok(todo) = std::fs::read_to_string(file) else { return };
    // Something else can have it open for a moment, such as a virus scanner. It is done in the next frame then
    if std::fs::remove_file(file).is_err() {
        return;
    }
    let mut is_there = true;
    for line in todo.lines() {
        if let Some(label) = line.strip_prefix("at ") {
            is_there = window.query_all_by_label_contains(label).next().is_some();
            continue;
        }
        if !is_there {
            continue;
        }
        let (what, name) = line.split_once(' ').unwrap();
        let (name, value) = name.split_once(" = ").unwrap_or((name, ""));
        // An icon is a letter in the label too
        let is_name = |label: &str| label.trim_start_matches(|c: char| !c.is_ascii() || c == ' ') == name;
        let has_name = |node: &egui_kittest::Node<'_>| {
            node.accesskit_node().label().is_some_and(|label| is_name(&label.to_string()))
        };
        let part = || window.query_all_by_label_contains(name).find(has_name);
        match (what, window.query_all_by_label(name).next().or_else(part)) {
            (_, None) => {
                let log = file.with_extension("log");
                let mut log = std::fs::File::options().create(true).append(true).open(log).unwrap();
                writeln!(log, "The user can't find \"{name}\"").unwrap();
            }
            ("set", Some(field)) => field.set_value_accesskit(value.parse().unwrap()),
            (_, Some(control)) => control.click_accesskit(),
        }
        window.run_steps(5);
    }
}

/// Apps without a window, to try models on: one for each of the files in `ASSISTANT_FILES`, until the first is deleted.
/// What is written to a file with `.user` after that name is done as the user does it, see [`act_as_user`].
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
                let assistant = app.assistant.clone();
                let server = app_assistant::server::Server::new(file.clone(), move |who| assistant.visit(who), || ());
                server.start(None);
                let user = file.with_added_extension("user");
                while files[0].exists() {
                    act_as_user(&user, &mut app.window);
                    app.window.step();
                    thread::sleep(Duration::from_millis(60));
                }
            });
        }
    });
}
