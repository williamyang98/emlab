//! What a model can ask of the running app.

use std::{sync::mpsc, time::Duration};

use egui::{
    Context, Event, ViewportCommand, ViewportId,
    accesskit::{Action, ActionRequest, NodeId, Role, TreeId},
};
use egui_inspection::{EncodedPng, InspectionPlugin, Request, Response};
use serde_json::Value;
use visualiser_ui::{report::PlotExport, ui::plots};

use crate::{
    outline::{Item, Outline},
    ring::Ring,
};

/// The most points of a curve in an answer.
const POINTS: usize = 50;

/// What a tool says. An error is for the model too, and says what to do next.
pub enum Answer {
    Text(String),
    Picture(EncodedPng),
}

type Result<T> = std::result::Result<T, String>;

/// The tools, on a running app. A call waits for the next frame, so it has to come from another thread than the app's.
#[derive(Clone)]
pub struct Assistant {
    ctx: Context,
}

impl Assistant {
    /// Makes egui collect the tree from now on.
    pub fn new(ctx: &Context) -> Self {
        ctx.add_plugin(InspectionPlugin::new(None));
        ctx.add_plugin(Ring::default());
        Self { ctx: ctx.clone() }
    }

    pub fn call(&self, tool: &str, args: &Value) -> Result<Answer> {
        let text = |name: &str| {
            args.get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
        };
        let needed = |name: &str| text(name).ok_or_else(|| format!("`{tool}` needs `{name}`"));
        match tool {
            "look" => self.look(text("about")).map(Answer::Text),
            "point_at" => self.point_at(needed("control")?).map(Answer::Text),
            "open_tab" => self.open_tab(needed("name")?).map(Answer::Text),
            "read_plot" => {
                let number = |name: &str| args.get(name).and_then(Value::as_f64);
                self.read_plot(text("name"), text("curve"), number("from"), number("to"))
                    .map(Answer::Text)
            }
            "screenshot" => match self.ask(Request::GetScreenshot {
                pixels_per_point: Some(1.0),
            })? {
                Response::Screenshot(png) => Ok(Answer::Picture(png)),
                other => Err(format!("no picture: {other:?}")),
            },
            _ => Err(format!("there is no tool `{tool}`")),
        }
    }

    fn look(&self, about: Option<&str>) -> Result<String> {
        let page = self.outline()?;
        let Some(about) = about else {
            return Ok(page.text());
        };
        page.text_about(about).ok_or_else(|| {
            format!(
                "Nothing on this page is about \"{about}\". Call `look` without `about` for all of it, or open another tab"
            )
        })
    }

    fn point_at(&self, control: &str) -> Result<String> {
        let page = self.outline()?;
        let found = page.find(control);
        let one = match found[..] {
            [] => {
                let similar = page
                    .similar(control)
                    .iter()
                    .map(|name| format!("\"{name}\""))
                    .collect::<Vec<_>>()
                    .join(", ");
                let hint = if similar.is_empty() {
                    String::new()
                } else {
                    format!(" Do you mean one of these: {similar}?")
                };
                return Err(format!(
                    "Nothing on this page is called \"{control}\".{hint} It may be on another tab: `look` names them"
                ));
            }
            [one] => one,
            _ => {
                let names = found
                    .iter()
                    .map(|item| format!("\"{}\"", item.any_name()))
                    .collect::<Vec<_>>();
                if names.iter().any(|name| *name != names[0]) {
                    return Err(format!("Several match. Which one: {}?", names.join(", ")));
                }
                // The same name several times: the first one is as good as any
                found[0]
            }
        };
        self.act(one.id, Action::ScrollIntoView)?;
        let now = self.ctx.input(|i| i.time);
        self.ctx
            .with_plugin(|ring: &mut Ring| ring.show(one.id, now));
        self.ctx.request_repaint();
        let place = self.place(one);
        if found.len() > 1 {
            let (name, count, row) = (one.any_name(), found.len(), page.row_of(one.id));
            return Ok(format!(
                "There are {count} called \"{name}\". The user sees a ring around the first, {place}, in this row: {row}"
            ));
        }
        Ok(format!(
            "The user sees a ring around \"{}\", {place}, for some seconds",
            one.any_name()
        ))
    }

    fn open_tab(&self, name: &str) -> Result<String> {
        let page = self.outline()?;
        let tabs: Vec<&Item> = page
            .find(name)
            .into_iter()
            .filter(|item| item.role == Role::Tab)
            .collect();
        let Some(tab) = tabs.first() else {
            let names = page
                .tabs()
                .map(|tab| format!("\"{}\"", tab.name))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!("There is no tab \"{name}\". There are: {names}"));
        };
        self.act(tab.id, Action::Click)?;
        // Pages are laid out over a few frames. `Request::Settle` waits for ever when the app is idle and hidden
        for _ in 0..3 {
            self.outline()?;
        }
        Ok(format!(
            "Opened \"{}\". It shows:\n\n{}",
            tab.name,
            self.outline()?.text()
        ))
    }

    fn read_plot(
        &self,
        name: Option<&str>,
        curve: Option<&str>,
        from: Option<f64>,
        to: Option<f64>,
    ) -> Result<String> {
        plots::want_plots(&self.ctx);
        self.outline()?;
        let plots = plots::take_plots(&self.ctx);
        let is_it = |plot: &&PlotExport| {
            name.is_none_or(|name| plot.title.to_lowercase().contains(&name.to_lowercase()))
        };
        let titles = || {
            plots
                .iter()
                .map(|plot| format!("\"{}\"", plot.title))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let found: Vec<&PlotExport> = plots.iter().filter(is_it).collect();
        match (found.as_slice(), curve) {
            ([], _) if plots.is_empty() => {
                Err("There is no plot on this page. Open the tab that has one".to_owned())
            }
            ([], _) => Err(format!("No plot has that name. There are: {}", titles())),
            (found, None) => Ok(found
                .iter()
                .map(|plot| plot.to_summary_text())
                .collect::<Vec<_>>()
                .join("\n\n")),
            ([plot, ..], Some(curve)) => {
                let range = from.unwrap_or(f64::NEG_INFINITY)..=to.unwrap_or(f64::INFINITY);
                plot.points_text(curve, range, POINTS).ok_or_else(|| {
                    let names = plot
                        .curves
                        .iter()
                        .map(|curve| format!("\"{}\"", curve.name))
                        .collect::<Vec<_>>();
                    format!(
                        "\"{}\" has no curve \"{curve}\". It has: {}",
                        plot.title,
                        names.join(", ")
                    )
                })
            }
        }
    }

    fn place(&self, item: &Item) -> String {
        let window = self.ctx.content_rect();
        let part = |at: f32, names: [&'static str; 3]| names[((3.0 * at) as usize).min(2)];
        let at = (item.rect.center() - window.min) / window.size();
        format!(
            "{} {}",
            part(at.y, ["at the top", "in the middle", "at the bottom"]),
            part(at.x, ["left", "centre", "right"])
        )
    }

    fn act(&self, target: NodeId, action: Action) -> Result<()> {
        let request = ActionRequest {
            action,
            target_tree: TreeId::ROOT,
            target_node: target,
            data: None,
        };
        self.ask(Request::ApplyEvents {
            events: vec![Event::AccessKitActionRequest(request)],
        })
        .map(drop)
    }

    pub fn outline(&self) -> Result<Outline> {
        match self.ask(Request::GetTree)? {
            Response::Tree {
                accesskit: Some(update),
                ..
            } => Ok(Outline::new(&update)),
            _ => Err("The app has drawn nothing yet. Try again".to_owned()),
        }
    }

    /// Waits for the app to draw a frame, which it does for this even if its window is hidden.
    fn ask(&self, request: Request) -> Result<Response> {
        let (send, answer) = mpsc::sync_channel(1);
        self.ctx.with_plugin(|plugin: &mut InspectionPlugin| {
            plugin.submit(request, move |response| drop(send.send(response)));
        });
        self.ctx
            .send_viewport_cmd_to(ViewportId::ROOT, ViewportCommand::RequestPaintWhileHidden);
        let wait = Duration::from_secs(10);
        answer
            .recv_timeout(wait)
            .map_err(|_| "The app doesn't answer. It may be busy: try again".to_owned())
    }
}
