//! The robot in the bar of the app and its window, with real agents that connect to the app, offscreen.
#![cfg(not(target_arch = "wasm32"))]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use app_assistant::{
    link::{Bridge, Reply, Who},
    server::Status,
    settings::Settings,
    window::Agents,
};
use egui::{OutputCommand, accesskit::Role};
use egui_kittest::{Harness, kittest::Queryable as _};
use serde_json::{Value, json};
use visualiser_ui::{kittest, ui::theme};
use workbench_app::app::{PageId, WorkbenchApp};

struct App {
    window: Harness<'static, WorkbenchApp>,
    folder: PathBuf,
}

impl App {
    /// Each test has a folder of its own.
    fn new(test: &str) -> Self {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("agents-{test}"));
        fs::remove_dir_all(&folder).ok();
        let file = folder.join("assistant.json");
        let mut window = Harness::builder()
            .with_size([1280.0, 800.0])
            .with_accessibility_check(false)
            .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(kittest::shared_render_state()))
            .build_eframe(move |cc| {
                theme::install(&cc.egui_ctx);
                let mut agents = Agents::new(&cc.egui_ctx, file, |_| ());
                agents.set_program(r"C:\Tools\impedance-lab\workbench_app.exe");
                WorkbenchApp::new(PageId::TransmissionLine, None).with_agents(agents)
            });
        window.run_steps(5);
        Self { window, folder }
    }

    fn status(&mut self) -> Status {
        self.window.state_mut().agents().unwrap().server().status()
    }

    fn step_until(&mut self, what: &str, is_so: impl Fn(&Harness<'static, WorkbenchApp>) -> bool) {
        let start = Instant::now();
        while !is_so(&self.window) {
            assert!(start.elapsed() < Duration::from_secs(20), "{what}");
            self.window.step();
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// An agent that has just connected.
    fn agent(&mut self, name: &str) -> Arc<Bridge> {
        let agent = Bridge::new(self.folder.join("assistant.json"));
        agent.introduce(Who::from_client_info(&json!({"name": name, "version": "2.1.0"})));
        let start = Instant::now();
        let is_there = |app: &mut Self| {
            let agents = app.window.state_mut().agents().unwrap().server().agents();
            agents.iter().any(|agent| agent.who.name == name)
        };
        while !is_there(self) {
            assert!(start.elapsed() < Duration::from_secs(10), "{name} didn't connect");
            self.window.step();
        }
        agent
    }

    /// Calls a tool while the app draws.
    fn call(&mut self, agent: &Arc<Bridge>, tool: &'static str, args: Value) -> Reply {
        let agent = Arc::clone(agent);
        let call = thread::spawn(move || agent.call(tool, &args));
        self.finish(call)
    }

    fn finish(&mut self, call: thread::JoinHandle<Reply>) -> Reply {
        while !call.is_finished() {
            self.window.step();
            thread::sleep(Duration::from_millis(2));
        }
        call.join().unwrap()
    }

    fn press(&mut self, role: Role, name: &str) {
        self.window.get_by_role_and_label(role, name).click();
        self.window.run_steps(3);
    }

    fn press_robot(&mut self) {
        self.window.get_by_label_contains("AI agents:").click();
        self.window.run_steps(3);
    }
}

#[test]
fn gpu_the_window_shows_an_agent_that_connects() {
    let mut app = App::new("shows");
    assert!(matches!(app.status(), Status::On { .. }), "nobody has to turn it on");
    app.window.get_by_label("AI agents: on, none is connected");
    app.press_robot();
    app.window.get_by_label_contains("no agent is connected");
    app.window.get_by_role_and_label(Role::Button, "\u{e14d}  Copy").click();
    app.window.step();
    let commands = &app.window.output().platform_output.commands;
    let setup = r#"claude mcp add impedance-lab -- "C:\Tools\impedance-lab\workbench_app.exe" mcp"#;
    assert!(commands.contains(&OutputCommand::CopyText(setup.to_owned())), "{commands:?}");
    app.window.run_steps(2);
    app.window.get_by_label_contains("Copied");

    let agent = app.agent("Claude Code");
    app.window.run_steps(2);
    app.window.get_by_label("AI agents: Claude Code is connected");
    app.window.get_by_label("1 agent is connected");
    app.window.get_by_label("Has asked nothing yet");

    let page = app.call(&agent, "look", json!({})).text;
    assert!(page.contains("Z0 target"), "{page}");
    for hidden in ["AI agents", "Turn off", "Claude Code"] {
        assert!(!page.contains(hidden), "an agent can't change what it may do: {hidden} in {page}");
    }
    assert!(app.call(&agent, "point_at", json!({"control": "Turn off"})).is_error);

    app.press(Role::Tab, "Activity");
    app.window.get_by_label("control: Turn off");
    app.window.get_by_label("failed");
    drop(agent);
    app.step_until("it is gone", |window| window.query_by_label("AI agents: on, none is connected").is_some());
}

#[test]
fn gpu_it_stays_off_once_it_is_turned_off() {
    let mut app = App::new("off");
    let agent = app.agent("One");
    app.press_robot();
    // What it asks of the user goes too
    let guide = {
        let agent = Arc::clone(&agent);
        let steps = json!({"steps": [{"control": "Z0 target", "say": "Type 75 here", "value": "75"}]});
        thread::spawn(move || agent.call("guide", &steps))
    };
    app.step_until("the card", |window| window.query_by_label_contains("Step 1 of 1").is_some());
    app.press(Role::Button, "Turn off");
    assert!(app.finish(guide).is_error);
    app.window.run_steps(3);
    assert!(app.window.query_by_label_contains("Step 1 of 1").is_none());
    assert_eq!(app.status(), Status::Off);
    app.window.get_by_label("AI agents: off");
    assert!(app.call(&agent, "look", json!({})).is_error);
    let settings = app.folder.join("assistant-settings.json");
    assert!(!Settings::read(&settings).is_on, "also the next time");

    app.press(Role::Button, "Turn on");
    assert!(Settings::read(&settings).is_on);
    assert!(!app.call(&agent, "look", json!({})).is_error);
}

#[test]
fn gpu_only_one_agent_has_a_card_with_the_user() {
    let mut app = App::new("two");
    let (one, two) = (app.agent("One"), app.agent("Two"));
    app.window.run_steps(2);
    app.window.get_by_label("AI agents: 2 are connected");
    assert!(!app.call(&one, "look", json!({})).is_error);
    assert!(!app.call(&two, "look", json!({})).is_error);

    let steps = |say: &str| json!({"steps": [{"control": "Z0 target", "say": say, "value": "75"}]});
    let guide = {
        let (one, steps) = (Arc::clone(&one), steps("From one"));
        thread::spawn(move || one.call("guide", &steps))
    };
    app.step_until("the card", |window| window.query_by_label("From one").is_some());
    // It says whose it is
    app.window.get_by_label("One");
    for (tool, args) in [
        ("guide", steps("From two")),
        ("propose", json!({"changes": [{"control": "Z0 target", "value": "60"}]})),
    ] {
        let refused = app.call(&two, tool, args);
        assert!(refused.is_error && refused.text.contains("another agent, \"One\""), "{}", refused.text);
    }
    app.window.get_by_label("From one");
    let page = app.call(&two, "look", json!({})).text;
    assert!(!page.contains("Guide\n"), "it isn't its guide: {page}");

    app.press(Role::Button, "Stop");
    let ended = app.finish(guide);
    assert!(!ended.is_error, "{}", ended.text);
    let guide = thread::spawn(move || two.call("guide", &steps("From two")));
    app.step_until("the other one can now", |window| window.query_by_label("From two").is_some());
    app.press(Role::Button, "Stop");
    app.finish(guide);
}

#[test]
fn gpu_settings_hold_at_once() {
    let mut app = App::new("settings");
    let agent = app.agent("One");
    app.press_robot();
    app.press(Role::Tab, "Settings");
    app.press(Role::CheckBox, "Agents may take pictures of the window");
    let refused = app.call(&agent, "screenshot", json!({}));
    assert!(refused.is_error && refused.text.contains("turned screenshots off"), "{}", refused.text);
    app.press(Role::CheckBox, "Always use the same port");
    app.press(Role::Button, "Apply");
    let Status::On { port, .. } = app.status() else { panic!("{:?}", app.status()) };
    let kept = Settings::read(&app.folder.join("assistant-settings.json"));
    assert_eq!(kept, Settings { is_on: true, port: Some(port), allows_screenshots: false });
    assert!(!app.call(&agent, "look", json!({})).is_error, "it connects again");
}

/// Writes pictures of the window to `target/ui_previews/`, to look at after a change.
#[test]
#[ignore = "preview: run by hand"]
fn gpu_preview() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/ui_previews");
    fs::create_dir_all(&folder).unwrap();
    let mut app = App::new("preview");
    app.step_until("the quick solver", |window| window.query_by_label_contains("2D up to date").is_some() || window.query_by_label("2D only").is_some());
    let save = |app: &mut App, name: &str| {
        for (theme, suffix) in [(egui::Theme::Light, "light"), (egui::Theme::Dark, "dark")] {
            app.window.ctx.set_theme(theme);
            app.window.run_steps(4);
            app.window.render().unwrap().save(folder.join(format!("agents_{name}_{suffix}.png"))).unwrap();
        }
    };
    app.press_robot();
    save(&mut app, "none");
    app.press_robot();
    let one = app.agent("Claude Code");
    app.window.run_steps(3);
    save(&mut app, "notice");
    let two = app.agent("LM Studio");
    for agent in [&one, &two, &one] {
        app.call(agent, "look", json!({}));
    }
    app.call(&one, "look", json!({"about": "Z0"}));
    app.call(&two, "point_at", json!({"control": "Impedance of the whole board"}));
    let waits = {
        let two = Arc::clone(&two);
        thread::spawn(move || two.call("wait_for", &json!({"seconds": 6})))
    };
    app.window.run_steps(10);
    app.press_robot();
    save(&mut app, "two");
    app.press(Role::Tab, "Activity");
    save(&mut app, "activity");
    app.press(Role::Tab, "Settings");
    save(&mut app, "settings");
    app.press(Role::Tab, "Agents");
    app.press(Role::Button, "Turn off");
    save(&mut app, "off");
    app.finish(waits);
}
