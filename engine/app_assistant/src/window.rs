//! What the user sees of the agents: a robot in the bar of the app, and a window with a switch, who is connected, how to
//! connect, and what was called. Agents see neither, see `outline::AGENTS`.
//!
//! @design(assistant#in-the-app)

use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use egui::{
    Align2, Area, Button, Color32, Context, DragValue, FontId, Frame, Grid, Id, Label, Margin, Order, Response, RichText, Role,
    ScrollArea, Sides, Stroke, TextEdit, Ui, WidgetInfo, pos2, vec2,
};
use serde_json::json;
use visualiser_ui::ui::{self, Palette, Tone, icon_text, icons};

use crate::{
    assistant::Assistant,
    outline::{AGENTS, CARD},
    server::{Agent, CallRecord, Server, Status},
    settings::Settings,
};

const WIDTH: f32 = 560.0;
const HELP: &str = "https://williamyang98.github.io/emlab/docs/guide/connect_an_agent.html";
/// How long the message about a new agent stays.
const NOTICE_S: f64 = 6.0;
/// A call is often too short to see, so the robot shows it for this long.
const WORK_SHOWN: Duration = Duration::from_secs(1);
const COPIED_SHOWN_S: f64 = 2.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Agents,
    Activity,
    Settings,
}

/// The kinds of AI programs, by how a server is added to them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Program {
    ClaudeCode,
    Json,
}

impl Program {
    /// What the user has to run or to paste, for the app at `path`.
    fn setup(self, path: &str) -> String {
        match self {
            Self::ClaudeCode => format!("claude mcp add impedance-lab -- \"{path}\" mcp"),
            Self::Json => {
                let servers = json!({"mcpServers": {"impedance-lab": {"command": path, "args": ["mcp"]}}});
                serde_json::to_string_pretty(&servers).unwrap_or_default()
            }
        }
    }
}

/// The server for agents, and what shows it.
pub struct Agents {
    server: Server,
    assistant: Arc<OnceLock<Assistant>>,
    /// What is kept for the next start.
    saved: Settings,
    /// What holds now. It differs from that if the app was started with other settings.
    now: Settings,
    settings_file: PathBuf,
    plots_folder: PathBuf,
    /// The path of this program.
    program: String,
    is_open: bool,
    tab: Tab,
    setup: Program,
    /// The port that the user is about to choose.
    port: Option<u16>,
    copied_at_s: f64,
    /// The names of those that the user was told about.
    known: HashSet<String>,
    /// What to tell them, and since when.
    notice: Option<(String, f64)>,
}

impl Agents {
    /// `file` is where agents look for the app. The settings and plots are beside it. `change` is for this run only.
    pub fn new(ctx: &Context, file: impl Into<PathBuf>, change: impl FnOnce(&mut Settings)) -> Self {
        let file = file.into();
        let settings_file = file.with_file_name("assistant-settings.json");
        let plots_folder = file.with_file_name("plots");
        let saved = Settings::read(&settings_file);
        let mut now = saved.clone();
        change(&mut now);

        let assistant = Arc::new(OnceLock::new());
        let server = {
            let (assistant, app, plots) = (Arc::clone(&assistant), ctx.clone(), plots_folder.clone());
            // Nothing reads the page before there is somebody to read it for
            let open = move |who: &_| {
                let assistant: &Assistant = assistant.get_or_init(|| Assistant::new(&app, plots.clone()));
                assistant.visit(who)
            };
            let app = ctx.clone();
            Server::new(file, open, move || app.request_repaint())
        };
        server.allow_screenshots(now.allows_screenshots);
        if now.is_on {
            server.start(now.port);
        }
        let program = std::env::current_exe().map_or_else(|_| "workbench_app".to_owned(), |path| path.display().to_string());
        Self {
            server,
            assistant,
            saved,
            port: now.port,
            now,
            settings_file,
            plots_folder,
            program,
            is_open: false,
            tab: Tab::Agents,
            setup: Program::ClaudeCode,
            copied_at_s: f64::NEG_INFINITY,
            known: HashSet::new(),
            notice: None,
        }
    }

    /// Hangs up, for when the app closes.
    pub fn stop(&self) {
        self.server.stop();
    }

    pub fn server(&self) -> &Server {
        &self.server
    }

    /// Shows another path of this program, for pictures and tests.
    pub fn set_program(&mut self, path: impl Into<String>) {
        self.program = path.into();
    }

    fn set(&mut self, change: impl Fn(&mut Settings)) {
        change(&mut self.now);
        change(&mut self.saved);
        if let Err(e) = self.saved.write(&self.settings_file) {
            log::warn!("can't keep the settings for agents: {e}");
        }
    }

    fn turn(&mut self, is_on: bool) {
        self.set(|settings| settings.is_on = is_on);
        if is_on {
            self.server.start(self.now.port);
        } else {
            self.server.stop();
            if let Some(assistant) = self.assistant.get() {
                assistant.withdraw();
            }
        }
    }

    /// The robot, which opens and closes the window.
    pub fn button(&mut self, ui: &mut Ui) -> Response {
        let look = Look::of(&self.server);
        let pal = Palette::of_ui(ui);
        let color = match look.tone {
            Tone::Neutral => pal.text_muted,
            tone => tone.in_ui(ui),
        };
        let icon = RichText::from(icons::ICON_SMART_TOY).color(color);
        let response = ui.add(Button::new(icon).small().frame_when_inactive(false).selected(self.is_open));
        let (rect, painter) = (response.rect, ui.painter());
        if look.is_off {
            let line = [rect.center() + vec2(-7.0, -7.0), rect.center() + vec2(7.0, 7.0)];
            painter.line_segment(line, Stroke::new(3.5, pal.panel));
            painter.line_segment(line, Stroke::new(1.5, color));
        }
        if look.count > 1 {
            let at = rect.center() + vec2(8.0, -6.0);
            painter.circle_filled(at, 6.5, color);
            let text = if look.count > 9 { "9+".to_owned() } else { look.count.to_string() };
            painter.text(at, Align2::CENTER_CENTER, text, FontId::proportional(9.0), on(color));
        }
        if look.is_working {
            let at = rect.center() + vec2(8.0, 7.0);
            painter.circle_filled(at, 4.5, pal.panel);
            painter.circle_filled(at, 3.0, Tone::Active.in_ui(ui));
            ui.ctx().request_repaint_after(WORK_SHOWN);
        }
        let name = format!("{AGENTS}: {}", look.text);
        let (is_enabled, is_open) = (ui.is_enabled(), self.is_open);
        response.widget_info(|| WidgetInfo::selected(Role::Button, is_enabled, is_open, &name));
        if response.clicked() {
            self.is_open = !self.is_open;
            self.notice = None;
        }
        response.on_hover_text(name)
    }

    /// Draws the window while it is open, and tells the user about new agents.
    pub fn window_ui(&mut self, ctx: &Context) {
        let agents = self.server.agents();
        self.notice_ui(ctx, &agents);
        if !self.is_open {
            return;
        }
        let mut is_open = true;
        let right = ctx.content_rect().right();
        egui::Window::new(AGENTS)
            .open(&mut is_open)
            .collapsible(false)
            .resizable([true, false])
            .default_width(WIDTH)
            .default_pos(pos2((right - WIDTH - 24.0).max(8.0), 40.0))
            .show(ctx, |ui| self.ui(ui, &agents));
        self.is_open = is_open;
        // How long ago things were
        ctx.request_repaint_after(Duration::from_secs(1));
    }

    fn notice_ui(&mut self, ctx: &Context, agents: &[Agent]) {
        let now_s = ctx.input(|i| i.time);
        for agent in agents {
            if self.known.insert(agent.who.name.clone()) && !self.is_open {
                self.notice = Some((agent.who.name.clone(), now_s));
            }
        }
        let Some((name, since_s)) = &self.notice else { return };
        let left_s = since_s + NOTICE_S - now_s;
        if left_s <= 0.0 {
            self.notice = None;
            return;
        }
        ctx.request_repaint_after(Duration::from_secs_f64(left_s));
        Area::new(Id::unique("assistant_notice"))
            .order(Order::Foreground)
            .anchor(Align2::RIGHT_TOP, vec2(-8.0, 38.0))
            .interactable(false)
            .role(Role::Note)
            .accessible_name(CARD)
            .show(ctx, |ui| {
                Frame::popup(ui.style())
                    .fill(Palette::of_ui(ui).window)
                    .stroke(Stroke::new(1.0, Tone::Pass.in_ui(ui)))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui::tone_label(ui, Tone::Pass, icon_text(icons::ICON_SMART_TOY, format!("{name} is connected")));
                        ui.label("It can see this window and suggest values. Click the robot for more.");
                    });
            });
    }

    fn ui(&mut self, ui: &mut Ui, agents: &[Agent]) {
        ui::page_tabs(ui, |ui| {
            for (tab, title) in [(Tab::Agents, "Agents"), (Tab::Activity, "Activity"), (Tab::Settings, "Settings")] {
                if ui::tab(ui, self.tab == tab, title).clicked() {
                    self.tab = tab;
                }
            }
        });
        match self.tab {
            Tab::Agents => self.agents_ui(ui, agents),
            Tab::Activity => ui::panel_body(ui, |ui| activity_ui(ui, &self.server.calls())),
            Tab::Settings => ui::panel_body(ui, |ui| self.settings_ui(ui)),
        }
    }

    fn agents_ui(&mut self, ui: &mut Ui, agents: &[Agent]) {
        let status = self.server.status();
        ui::panel_body(ui, |ui| {
            let (tone, text) = match &status {
                Status::Off => (Tone::Neutral, "Off".to_owned()),
                Status::Failed(why) => (Tone::Fail, why.clone()),
                Status::On { is_elsewhere: true, .. } => (Tone::Warn, "Agents are in another window".to_owned()),
                Status::On { .. } if agents.is_empty() => (Tone::Active, "On, no agent is connected".to_owned()),
                Status::On { .. } if agents.len() == 1 => (Tone::Pass, "1 agent is connected".to_owned()),
                Status::On { .. } => (Tone::Pass, format!("{} agents are connected", agents.len())),
            };
            Sides::new().show(
                ui,
                |ui| ui::tone_chip(ui, tone, text),
                |ui| match status {
                    Status::On { .. } => {
                        if ui.button("Turn off").on_hover_text("Agents can't connect until you turn it on again").clicked() {
                            self.turn(false);
                        }
                    }
                    Status::Off | Status::Failed(_) => {
                        let text = if status == Status::Off { "Turn on" } else { "Try again" };
                        if ui.add(ui::filled_button(text)).clicked() {
                            self.turn(true);
                        }
                    }
                },
            );
            let about = match &status {
                Status::Off => "No agent can see this app.",
                Status::Failed(_) => "No agent can connect. Choose another port under Settings, or try again.",
                Status::On { is_elsewhere: true, .. } => {
                    "Another window of the app was opened after this one, and agents go there."
                }
                Status::On { .. } => {
                    "An agent sees this window, can show you where to click, and suggests values. They only change when you \
                     press Apply."
                }
            };
            ui.add(Label::new(RichText::new(about).weak()).wrap());
            if matches!(status, Status::On { is_elsewhere: true, .. }) && ui.button("Use this window").clicked() {
                self.server.take_over();
            }
        });
        if !agents.is_empty() {
            let calls = self.server.calls();
            ui::panel(ui, "Connected", |ui| connected_ui(ui, agents, &calls));
        }
        if agents.is_empty() {
            ui::foldable_panel(ui, "assistant_connect", "Connect an Agent", false, |ui| self.connect_ui(ui));
        } else {
            ui::folded_panel(ui, "assistant_connect_another", "Connect Another Agent", |ui| self.connect_ui(ui));
        }
    }

    fn connect_ui(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            for (program, name) in [(Program::ClaudeCode, "Claude Code"), (Program::Json, "Other programs")] {
                ui.selectable_value(&mut self.setup, program, name);
            }
        });
        let about = match self.setup {
            Program::ClaudeCode => "1. Run this in a terminal, once:",
            Program::Json => "1. Add this to the file for MCP servers of your AI program, such as mcp.json in LM Studio:",
        };
        ui.add(Label::new(about).wrap());
        let setup = self.setup.setup(&self.program);
        let mut text = setup.as_str();
        ui.add(
            TextEdit::multiline(&mut text)
                .font(egui::TextStyle::Monospace)
                .desired_rows(1)
                .desired_width(f32::INFINITY),
        )
        .on_hover_text("With the path of this app");
        let now_s = ui.input(|i| i.time);
        ui.horizontal(|ui| {
            let is_copied = now_s - self.copied_at_s < COPIED_SHOWN_S;
            let text = if is_copied {
                icon_text(icons::ICON_CHECK, "Copied")
            } else {
                icon_text(icons::ICON_CONTENT_COPY, "Copy")
            };
            if ui.button(text).clicked() {
                ui.ctx().copy_text(setup);
                self.copied_at_s = now_s;
            }
        });
        ui.add(Label::new("2. Start a new chat there, and keep this app open.").wrap());
        ui.add(Label::new("3. Ask it something, such as \"How do I get 50 ohm?\"").wrap());
        ui.hyperlink_to("More help", HELP);
    }

    fn settings_ui(&mut self, ui: &mut Ui) {
        let is_on = matches!(self.server.status(), Status::On { .. });
        let mut allows_screenshots = self.now.allows_screenshots;
        ui::setting_row(
            ui,
            "Agents may take pictures of the window",
            "Without that, they still read it as text",
            |ui| ui::checkbox(ui, &mut allows_screenshots, ""),
        );
        if allows_screenshots != self.now.allows_screenshots {
            self.set(|settings| settings.allows_screenshots = allows_screenshots);
            self.server.allow_screenshots(allows_screenshots);
        }

        let mut is_fixed = self.port.is_some();
        let help = "Agents find the app by themselves at any port. Fix it if a firewall has to know it";
        ui::setting_row(ui, "Always use the same port", help, |ui| ui::checkbox(ui, &mut is_fixed, ""));
        if is_fixed != self.port.is_some() {
            let current = match self.server.status() {
                Status::On { port, .. } => port,
                _ => 4750,
            };
            self.port = is_fixed.then_some(current);
        }
        if let Some(port) = &mut self.port {
            ui::setting_row(ui, "Port", "From 1024 to 65535", |ui| {
                ui.add(DragValue::new(port).range(1024..=65535))
            });
        }
        if self.port != self.now.port {
            ui.horizontal(|ui| {
                let hover = if is_on { "Agents connect again by themselves" } else { "For when it is turned on" };
                if ui.add(ui::filled_button("Apply")).on_hover_text(hover).clicked() {
                    let port = self.port;
                    self.set(|settings| settings.port = port);
                    if self.now.is_on {
                        self.server.start(port);
                    }
                }
                if ui.button("Cancel").clicked() {
                    self.port = self.now.port;
                }
            });
        } else if let Status::On { port, .. } = self.server.status()
            && self.port.is_none()
        {
            ui.weak(format!("It is at port {port} now."));
        }

        ui.add_space(12.0);
        ui.strong("Plots that agents save");
        let folder = self.plots_folder.display().to_string();
        ui.horizontal(|ui| {
            let copy = ui.add(ui::icon_button(icons::ICON_CONTENT_COPY)).on_hover_text("Copy the path");
            copy.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Copy the path"));
            if copy.clicked() {
                ui.ctx().copy_text(folder.clone());
            }
            ui.add(Label::new(&folder).truncate());
        });
    }
}

/// Black or white, whichever can be read on `color`.
fn on(color: Color32) -> Color32 {
    if color.intensity() > 0.5 { Color32::BLACK } else { Color32::WHITE }
}

/// What the robot shows.
struct Look {
    tone: Tone,
    is_off: bool,
    count: usize,
    is_working: bool,
    text: String,
}

impl Look {
    fn of(server: &Server) -> Self {
        let agents = server.agents();
        let is_recent = |call: &CallRecord| call.took.is_none_or(|took| call.at.elapsed() < took + WORK_SHOWN);
        let is_working = !agents.is_empty() && server.calls().iter().any(is_recent);
        let (tone, text) = match server.status() {
            Status::Off => (Tone::Neutral, "off".to_owned()),
            Status::Failed(why) => (Tone::Fail, why),
            Status::On { is_elsewhere: true, .. } => (Tone::Neutral, "in another window".to_owned()),
            Status::On { .. } => match &agents[..] {
                [] => (Tone::Neutral, "on, none is connected".to_owned()),
                [one] => (Tone::Pass, format!("{} is connected", one.who.name)),
                _ => (Tone::Pass, format!("{} are connected", agents.len())),
            },
        };
        Self { tone, is_off: server.status() == Status::Off, count: agents.len(), is_working, text }
    }
}

/// `5 s`, `12 min` or `3 h`.
fn duration_text(duration: Duration) -> String {
    match duration.as_secs() {
        s @ 0..60 => format!("{s} s"),
        s @ 60..3600 => format!("{} min", s / 60),
        s => format!("{} h", s / 3600),
    }
}

fn ago(at: Instant) -> String {
    match at.elapsed() {
        short if short < Duration::from_secs(1) => "now".to_owned(),
        long => format!("{} ago", duration_text(long)),
    }
}

fn connected_ui(ui: &mut Ui, agents: &[Agent], calls: &[CallRecord]) {
    Grid::new("assistant_agents").num_columns(4).striped(true).spacing([16.0, 6.0]).show(ui, |ui| {
        for title in ["Agent", "Connected", "Calls", "Now"] {
            ui.strong(title);
        }
        ui.end_row();
        for agent in agents {
            ui.label(&agent.who.name).on_hover_text(if agent.who.version.is_empty() {
                "It didn't say its version".to_owned()
            } else {
                format!("Version {}", agent.who.version)
            });
            ui.label(duration_text(agent.since.elapsed()));
            ui.label(match agent.errors {
                0 => agent.calls.to_string(),
                errors => format!("{}, {errors} failed", agent.calls),
            });
            let mut mine = calls.iter().filter(|call| call.agent == agent.number);
            match (mine.clone().find(|call| call.took.is_none()), mine.next()) {
                (Some(running), _) => ui::tone_label(ui, Tone::Active, format!("Runs {}", running.tool)),
                (None, Some(last)) => ui.label(format!("Idle, {} {}", last.tool, ago(last.at))),
                (None, None) => ui.weak("Has asked nothing yet"),
            };
            ui.end_row();
        }
    });
}

fn activity_ui(ui: &mut Ui, calls: &[CallRecord]) {
    if calls.is_empty() {
        ui.weak("No agent has asked anything since the app was started.");
        return;
    }
    ScrollArea::vertical().max_height(360.0).auto_shrink([false, true]).show(ui, |ui| {
        Grid::new("assistant_calls").num_columns(5).striped(true).spacing([16.0, 6.0]).show(ui, |ui| {
            for title in ["When", "Agent", "Tool", "With", "Took"] {
                ui.strong(title);
            }
            ui.end_row();
            for call in calls {
                ui.label(ago(call.at));
                ui.label(&call.who);
                ui.label(&call.tool);
                ui.scope(|ui| {
                    ui.set_max_width(180.0);
                    ui.add(Label::new(&call.input).truncate());
                });
                match (call.took, &call.error) {
                    (None, _) => ui::tone_label(ui, Tone::Active, "runs"),
                    (Some(_), Some(error)) => ui::tone_label(ui, Tone::Fail, "failed").on_hover_text(error),
                    (Some(took), None) => ui.label(match took.as_millis() {
                        ms @ 0..1000 => format!("{ms} ms"),
                        _ => format!("{:.1} s", took.as_secs_f64()),
                    }),
                };
                ui.end_row();
            }
        });
    });
}
