//! The tools at work on the running app.

use std::{
    collections::HashSet,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

use egui::{
    Context, ViewportCommand, ViewportId,
    accesskit::{Action, NodeId, Role},
};
use egui_inspection::{EncodedPng, InspectionPlugin, Request, Response};
use serde_json::Value;
use visualiser_ui::{
    kept_state::{take_copies, want_copies},
    report::PlotExport,
    ui::plots,
};

use crate::{
    controls::act_on,
    guide::{self, Guide, Step},
    lead::Lead,
    lists::Lists,
    memory::{Memories, Memory},
    offer::{News, Offer},
    outline::{Item, Outline, Places},
    proposal::{self, Change, Proposal},
    ring::Ring,
    seen::{Seen, Solvers},
    tools::{Answer, Inputs, Result, TOOLS},
    waiting::{WAIT, lock},
};

/// The most points of a curve in an answer.
const POINTS: usize = 50;
/// The most lists that `look` tells the entries of. Each takes some frames.
const MOST_LISTS: usize = 12;

/// `title` with only what every system takes in the name of a file.
fn file_name(title: &str) -> String {
    let words = title
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty());
    let name = words
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("-");
    // `plot-` keeps clear of names that Windows reserves, such as `con`
    format!("plot-{name}")
        .trim_end_matches('-')
        .chars()
        .take(80)
        .collect()
}

/// The tools, on a running app. A call waits for the next frame, so it has to come from another thread than the app's.
#[derive(Clone)]
pub struct Assistant {
    pub(crate) ctx: Context,
    /// Where `export_plot` saves.
    plots_folder: PathBuf,
    /// Of the agent that this is for.
    pub(crate) memory: Arc<Memory>,
    pub(crate) memories: Arc<Mutex<Memories>>,
    places: Arc<Mutex<Places>>,
    /// Held while the plots of a frame are collected, as there is one place for them.
    plots: Arc<Mutex<()>>,
    /// Held while lists are read, for the same reason.
    reading_lists: Arc<Mutex<()>>,
}

impl Assistant {
    /// Makes egui collect the tree from now on. Plots are saved in `plots_folder`, which is made when it is needed.
    pub fn new(ctx: &Context, plots_folder: impl Into<PathBuf>) -> Self {
        ctx.add_plugin(InspectionPlugin::new(None));
        ctx.add_plugin(Ring::default());
        ctx.add_plugin(Solvers::default());
        // After the solvers, as it reads them
        ctx.add_plugin(Lead::default());
        ctx.add_plugin(Offer::default());
        ctx.add_plugin(Lists::default());
        Self {
            ctx: ctx.clone(),
            plots_folder: plots_folder.into(),
            memory: Arc::default(),
            memories: Arc::default(),
            places: Arc::default(),
            plots: Arc::default(),
            reading_lists: Arc::default(),
        }
    }

    pub fn call(&self, tool: &str, args: &Value) -> Result<Answer> {
        let found = TOOLS.iter().find(|known| known.name == tool);
        let Some(found) = found else {
            return Err(format!("there is no tool `{tool}`"));
        };
        let inputs = Inputs(args);
        let missing = found
            .inputs
            .iter()
            .find(|input| input.is_needed && !inputs.has(input));
        if let Some(missing) = missing {
            return Err(format!("`{tool}` needs `{}`", missing.name));
        }
        (found.run)(self, &inputs)
    }

    pub(crate) fn screenshot(&self) -> Result<EncodedPng> {
        match self.ask(Request::GetScreenshot {
            pixels_per_point: Some(1.0),
        })? {
            Response::Screenshot(png) => Ok(png),
            other => Err(format!("no picture: {other:?}")),
        }
    }

    pub(crate) fn look(&self, about: Option<&str>) -> Result<String> {
        let Some(about) = about else {
            return self.look_at_all();
        };
        let mut now = self.see()?;
        let lists: HashSet<NodeId> = {
            let rows = now.page.rows_about(about).into_iter().flatten();
            let lists = rows.filter(|item| item.role == Role::ComboBox);
            lists.map(|item| item.id).take(MOST_LISTS).collect()
        };
        self.read_lists(&mut now.page, |item| lists.contains(&item.id))?;
        let found = now.page.text_about(about).ok_or_else(|| {
            format!(
                "Nothing on this page is about \"{about}\". Call `look` without `about` for all of it, or open \
                 another tab"
            )
        });
        Ok(now.with_solvers(found?))
    }

    /// The whole page, which the model has seen from now on.
    fn look_at_all(&self) -> Result<String> {
        let now = self.see()?;
        let text = now.text();
        // Unless the guide went on since then
        let told = now.guide.clone();
        let decided = now.proposal.clone();
        self.ctx.with_plugin(|offer: &mut Offer| {
            if let Some(news) = offer.untold()
                && decided.as_ref() == Some(&news.text)
            {
                offer.tell(&news);
            }
        });
        self.ctx.with_plugin(|lead: &mut Lead| {
            if lead.untold().map(|(_, guide)| guide.text()) == told {
                lead.tell();
            }
        });
        *lock(&self.memory.seen) = Some(now);
        Ok(text)
    }

    /// The page and the solvers as they are now.
    pub(crate) fn see(&self) -> Result<Seen> {
        let page = self.outline()?;
        lock(&self.places).note(&page);
        Ok(Seen {
            guide: self.lead().map(|(_, guide)| guide.text()),
            proposal: self.offer().map(|news| news.text),
            ..Seen::new(&self.ctx, page)
        })
    }

    /// Finds out what there is to choose from in the lists that are wanted, which takes some frames for each.
    fn read_lists(&self, page: &mut Outline, is_wanted: impl Fn(&Item) -> bool) -> Result<()> {
        let is_list = |item: &&mut Item| item.role == Role::ComboBox && is_wanted(item);
        let mut lists: Vec<&mut Item> = page.items.iter_mut().filter(is_list).collect();
        if lists.is_empty() {
            return Ok(());
        }
        let _one_at_a_time = lock(&self.reading_lists);
        let ids: Vec<NodeId> = lists.iter().map(|item| item.id).collect();
        self.ctx.with_plugin(|lists: &mut Lists| lists.want(ids));
        // Not for ever, as the user can have one open
        for _ in 0..3 * lists.len() + 3 {
            self.outline()?;
            if self.ctx.with_plugin(|lists: &mut Lists| lists.is_done()) == Some(true) {
                break;
            }
        }
        let mut found = self.ctx.with_plugin(Lists::take).unwrap_or_default();
        for item in &mut lists {
            item.choices = found.remove(&item.id).unwrap_or_default();
        }
        Ok(())
    }

    /// [`Self::read_lists`] of those that `names` mean.
    fn read_lists_of<'a>(
        &self,
        page: &mut Outline,
        names: impl Iterator<Item = &'a String>,
    ) -> Result<()> {
        let ids: HashSet<NodeId> = names
            .filter_map(|name| page.control(name).map(|item| item.id))
            .collect();
        self.read_lists(page, |item| ids.contains(&item.id))
    }

    /// Where `control` is, which isn't on the page, or what else it could mean. Empty if nothing is like it.
    pub(crate) fn hint(&self, page: &Outline, control: &str) -> String {
        let mut texts = page.items.iter().filter(|item| item.role == Role::Label);
        if let Some(text) = texts.find(|text| text.value.eq_ignore_ascii_case(control.trim())) {
            let row = page.row_of(text.id);
            return format!(" That is only a text. Name one of the controls beside it: {row}");
        }
        if let Some(tab) = lock(&self.places).tab_of(control, page) {
            return format!(
                " It was on the tab \"{tab}\": open that with `open_tab`, and try again."
            );
        }
        let names = page.similar(control);
        let names: Vec<String> = names.iter().map(|name| format!("\"{name}\"")).collect();
        if names.is_empty() {
            return String::new();
        }
        format!(" Do you mean one of these: {}?", names.join(", "))
    }

    /// The guide of this agent that the user is on, with its number.
    pub(crate) fn lead(&self) -> Option<(u64, Guide)> {
        if !self.has_user() {
            return None;
        }
        let lead = |lead: &mut Lead| lead.untold().map(|(number, guide)| (number, guide.clone()));
        self.ctx.with_plugin(lead).flatten()
    }

    pub(crate) fn guide(&self, steps: Vec<Step>) -> Result<String> {
        if steps.is_empty() {
            return Err("`guide` needs at least one step".to_owned());
        }
        self.check_user_is_free()?;
        self.check_not_at_work()?;
        // What is there before the user begins
        let mut now = self.see()?;
        self.read_lists_of(&mut now.page, steps.iter().map(|step| &step.control))?;
        guide::check(&steps, &now.page)?;
        lock(&self.memory.seen).get_or_insert(now);
        self.take_user();
        self.ctx.with_plugin(Offer::clear);
        let who = &self.memory.name;
        self.ctx
            .with_plugin(|lead: &mut Lead| lead.start(Guide::new(steps), who));
        self.ctx.request_repaint();
        self.wait_for_guide(WAIT)
    }

    /// What the model doesn't know yet of its proposal that the user has.
    pub(crate) fn offer(&self) -> Option<News> {
        if !self.has_user() {
            return None;
        }
        self.ctx
            .with_plugin(|offer: &mut Offer| offer.untold())
            .flatten()
    }

    /// To stop halfway would leave some of the changes there, without Undo.
    fn check_not_at_work(&self) -> Result<()> {
        match self.offer() {
            Some(news) if news.is_at_work => Err(format!("{}. Call `wait_for` first", news.text)),
            _ => Ok(()),
        }
    }

    pub(crate) fn propose(&self, changes: Vec<Change>, say: &str) -> Result<String> {
        if changes.is_empty() {
            return Err("`propose` needs at least one change".to_owned());
        }
        self.check_user_is_free()?;
        self.check_not_at_work()?;
        // The page gives out copies if it keeps its design
        want_copies(&self.ctx);
        self.see()?;
        let mut now = self.see()?;
        let keeps_design = !take_copies(&self.ctx).is_empty();
        self.read_lists_of(&mut now.page, changes.iter().map(|change| &change.control))?;
        proposal::check(&changes, &now, keeps_design).map_err(|why| {
            let missing = changes.iter().map(|change| &change.control);
            let missing = missing
                .filter(|name| now.page.control(name).is_none())
                .find(|name| why.contains(*name));
            why + &missing.map_or_else(String::new, |name| self.hint(&now.page, name))
        })?;
        self.take_user();
        self.ctx
            .with_plugin(|offer: &mut Offer| offer.check(&changes, &now.page))
            .unwrap_or(Ok(()))?;
        let proposal = Proposal::new(changes, say.to_owned(), &now);
        lock(&self.memory.seen).get_or_insert_with(|| now.clone());
        self.ctx.with_plugin(Lead::clear);
        self.ctx
            .with_plugin(|offer: &mut Offer| offer.start(proposal, &now, keeps_design, &self.memory.name));
        self.ctx.request_repaint();
        self.wait_for_proposal(WAIT)
    }

    pub(crate) fn point_at(&self, control: &str) -> Result<String> {
        let now = self.see()?;
        let page = &now.page;
        let found = page.find(control);
        let one = match found[..] {
            [] => {
                let hint = self.hint(page, control);
                // While a solver runs, the button that starts it has another name
                return Err(now.with_solvers(format!(
                    "Nothing on this page is called \"{control}\".{hint} It may be on another tab: `look` names them"
                )));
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

    pub(crate) fn open_tab(&self, name: &str) -> Result<String> {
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
            self.look_at_all()?
        ))
    }

    pub(crate) fn read_plot(
        &self,
        name: Option<&str>,
        curve: Option<&str>,
        from: Option<f64>,
        to: Option<f64>,
    ) -> Result<String> {
        let found = self.plots(name)?;
        let text = match (found.as_slice(), curve) {
            (found, None) => Ok(found
                .iter()
                .map(|plot| plot.to_summary_text())
                .collect::<Vec<_>>()
                .join("\n\n")),
            ([], Some(_)) => unreachable!("it is an error if there is none"),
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
        };
        // Whether they are of the design on the page
        Ok(self.see()?.with_solvers(text?))
    }

    /// The plots that the page shows, with `name` in their title. An error if there is none.
    fn plots(&self, name: Option<&str>) -> Result<Vec<PlotExport>> {
        let plots = {
            let _one_at_a_time = lock(&self.plots);
            plots::want_plots(&self.ctx);
            self.outline()?;
            plots::take_plots(&self.ctx)
        };
        if plots.is_empty() {
            return Err("There is no plot on this page. Open the tab that has one".to_owned());
        }
        let titles: Vec<String> = plots
            .iter()
            .map(|plot| format!("\"{}\"", plot.title))
            .collect();
        let is_it = |plot: &PlotExport| {
            name.is_none_or(|name| plot.title.to_lowercase().contains(&name.to_lowercase()))
        };
        let found: Vec<PlotExport> = plots.into_iter().filter(is_it).collect();
        if found.is_empty() {
            return Err(format!(
                "No plot has that name. There are: {}",
                titles.join(", ")
            ));
        }
        Ok(found)
    }

    /// Numbers that go through the model are slow, and it can get digits wrong. So a script gets a file.
    pub(crate) fn export_plot(&self, name: Option<&str>) -> Result<String> {
        let plots = self.plots(name)?;
        let failed =
            |e: std::io::Error| format!("Can't save in {}: {e}", self.plots_folder.display());
        fs::create_dir_all(&self.plots_folder).map_err(failed)?;
        let mut text = String::new();
        for plot in &plots {
            let path = self.save(&file_name(&plot.title), &plot.to_json());
            let path = path.map_err(failed)?;
            text += &format!("Saved \"{}\" to {}\n", plot.title, path.display());
            for (i, curve) in plot.curves.iter().enumerate() {
                text += &format!(
                    "  curves[{i}]: \"{}\", {} points\n",
                    curve.name,
                    curve.points.len()
                );
            }
        }
        text += "\nIn Python:\n  import json\n  plot = json.load(open(path, encoding=\"utf-8\"))\n  \
                 x, y = plot[\"curves\"][0][\"x\"], plot[\"curves\"][0][\"y\"]\n\
                 plot[\"x\"][\"label\"] and plot[\"y\"][\"label\"] have the units. Also in it: context, \
                 lines, bands, sections";
        // Whether they are of the design on the page
        Ok(self.see()?.with_solvers(text))
    }

    /// Saves `json` under a name of its own, so that a script can compare it with those from before.
    fn save(&self, name: &str, json: &str) -> std::io::Result<PathBuf> {
        for number in 1.. {
            let number = if number == 1 {
                String::new()
            } else {
                format!("-{number}")
            };
            let path = self.plots_folder.join(format!("{name}{number}.json"));
            match fs::read_to_string(&path) {
                Ok(old) if old == json => return Ok(path),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    fs::write(&path, json)?;
                    return Ok(path);
                }
                Err(e) => return Err(e),
            }
        }
        unreachable!("there is always another number")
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
        self.ask(Request::ApplyEvents {
            events: vec![act_on(target, action, None)],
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
