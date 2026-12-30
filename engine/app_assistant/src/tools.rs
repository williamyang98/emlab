//! What a model can ask of the running app.

use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

use egui::{
    Context, Event, ViewportCommand, ViewportId,
    accesskit::{Action, ActionRequest, NodeId, Role, TreeId},
};
use egui_inspection::{EncodedPng, InspectionPlugin, Request, Response};
use serde::de::DeserializeOwned;
use serde_json::Value;
use visualiser_ui::{
    kept_state::{take_copies, want_copies},
    report::PlotExport,
    ui::plots,
};

use crate::{
    card::Lead,
    guide::{Guide, Step},
    offer::Offer,
    outline::{Item, Outline},
    proposal::{self, Change, Phase, Proposal},
    ring::Ring,
    seen::{Seen, Solvers},
};

/// The most points of a curve in an answer.
const POINTS: usize = 50;

/// How long `wait_for` waits, unless the model asks for something else.
const WAIT_S: f64 = 30.0;
/// Many programs give up on a tool after a minute.
const LONGEST_WAIT_S: f64 = 50.0;
/// A value that changed less than this ago may still be typed or dragged.
const SETTLED_AFTER: Duration = Duration::from_secs(1);
/// Something that never stops changing is told anyway.
const TOLD_AFTER: Duration = Duration::from_secs(8);
/// Each look makes the app draw a frame.
const LOOK_EVERY: Duration = Duration::from_millis(200);

/// What a tool says. An error is for the model too, and says what to do next.
pub enum Answer {
    Text(String),
    Picture(EncodedPng),
}

type Result<T> = std::result::Result<T, String>;

/// A tool, with all that is known of it: what the model is told, and what it does.
pub struct Tool {
    pub name: &'static str,
    pub help: &'static str,
    pub inputs: &'static [Input],
    /// Whether everything is the same afterwards, in the app and on the disk. A ring that goes away by itself doesn't count.
    pub is_read_only: bool,
    run: fn(&Assistant, &Inputs) -> Result<Answer>,
}

/// What a tool can be given.
pub struct Input {
    pub name: &'static str,
    pub help: &'static str,
    pub kind: InputKind,
    pub is_needed: bool,
}

#[derive(Clone, Copy)]
pub enum InputKind {
    Text,
    Number,
    /// Of what the function describes, as JSON Schema.
    List(fn() -> Value),
}

impl Input {
    const fn text(name: &'static str, help: &'static str) -> Self {
        Self {
            name,
            help,
            kind: InputKind::Text,
            is_needed: false,
        }
    }

    const fn number(name: &'static str, help: &'static str) -> Self {
        Self {
            name,
            help,
            kind: InputKind::Number,
            is_needed: false,
        }
    }

    const fn list(name: &'static str, help: &'static str, schema: fn() -> Value) -> Self {
        Self {
            name,
            help,
            kind: InputKind::List(schema),
            is_needed: false,
        }
    }

    const fn needed(self) -> Self {
        Self {
            is_needed: true,
            ..self
        }
    }
}

/// What a tool was given.
struct Inputs<'a>(&'a Value);

impl<'a> Inputs<'a> {
    fn text(&self, name: &str) -> Option<&'a str> {
        let text = self.0.get(name)?.as_str()?;
        (!text.trim().is_empty()).then_some(text)
    }

    fn number(&self, name: &str) -> Option<f64> {
        self.0.get(name)?.as_f64()
    }

    /// Some models write the list as text.
    fn list<T: DeserializeOwned>(&self, name: &str) -> Result<Vec<T>> {
        let list = match self.0.get(name) {
            Some(Value::String(text)) => serde_json::from_str(text),
            list => serde_json::from_value(list.cloned().unwrap_or_default()),
        };
        list.map_err(|e| format!("`{name}` isn't as described: {e}"))
    }

    fn has(&self, input: &Input) -> bool {
        match input.kind {
            InputKind::Text => self.text(input.name).is_some(),
            InputKind::Number => self.number(input.name).is_some(),
            InputKind::List(_) => match self.0.get(input.name) {
                None | Some(Value::Null) => false,
                Some(Value::Array(steps)) => !steps.is_empty(),
                Some(_) => true,
            },
        }
    }
}

/// All tools. A new one only has to be added here.
pub const TOOLS: &[Tool] = &[
    Tool {
        name: "look",
        help: "What the user has on the screen now, as text, a row of the screen per line. Names are in quotes. Call it \
               again after the user has done something.",
        inputs: &[Input::text(
            "about",
            "Only the rows with these words, but with what each control in them does",
        )],
        is_read_only: true,
        run: |app, inputs| app.look(inputs.text("about")).map(Answer::Text),
    },
    Tool {
        name: "point_at",
        help: "Shows the user where a control is: scrolls to it and draws a ring around it. Doesn't click it.",
        inputs: &[Input::text("control", "Its name as in `look`").needed()],
        is_read_only: true,
        run: |app, inputs| {
            app.point_at(inputs.text("control").unwrap_or_default())
                .map(Answer::Text)
        },
    },
    Tool {
        name: "guide",
        help: "Leads the user through steps: each has a ring around its control and a card with what to do, and the app \
               goes on by itself when it is done. Steps that are already done are passed by. If a step \
               adds controls to the page that you haven't seen yet, end with it, and send a new guide after that. It \
               answers when the user is through, has stopped or can't go on, with what is different then. If it \
               answers \"Not yet\", call `wait_for` to go on waiting.",
        inputs: &[Input::list("steps", "All steps, in order", Step::schema).needed()],
        is_read_only: true,
        run: |app, inputs| app.guide(inputs.list("steps")?).map(Answer::Text),
    },
    Tool {
        name: "propose",
        help: "Suggests values to the user, on a card that shows them beside those on the page. The user applies all \
               of them or none, and can undo it. The card also has a button to run a slow solver such as 3D after \
               that, so leave \"Run 3D\" out. If a change adds controls that you haven't seen yet, such as \
               \"differential\", end with it, and send the rest after that. It answers when the user has decided and \
               the quick solvers are done, with what is different then. If it answers \"Not yet\", call `wait_for`.",
        inputs: &[
            Input::list("changes", "What to set, in this order", Change::schema).needed(),
            Input::text(
                "say",
                "What this is for, for the user, in a sentence or two",
            ),
        ],
        is_read_only: false,
        run: |app, inputs| {
            let say = inputs.text("say").unwrap_or_default();
            app.propose(inputs.list("changes")?, say).map(Answer::Text)
        },
    },
    Tool {
        name: "open_tab",
        help: "Opens a page or a tab for the user. The answer is what `look` says of it, so don't call that too.",
        inputs: &[Input::text("name", "The name of the tab, as in `look`").needed()],
        is_read_only: false,
        run: |app, inputs| {
            app.open_tab(inputs.text("name").unwrap_or_default())
                .map(Answer::Text)
        },
    },
    Tool {
        name: "read_plot",
        help: "The numbers in the plots on the page: what each is of, and its lowest, highest and mean values. With a \
               curve, some of its points.",
        inputs: &[
            Input::text("name", "Only the plot with this title"),
            Input::text("curve", "The name of a curve, for its points"),
            Input::number("from", "Only the points from this x"),
            Input::number("to", "Only the points up to this x"),
        ],
        is_read_only: true,
        run: |app, inputs| {
            let (name, curve) = (inputs.text("name"), inputs.text("curve"));
            app.read_plot(name, curve, inputs.number("from"), inputs.number("to"))
                .map(Answer::Text)
        },
    },
    Tool {
        name: "export_plot",
        help: "Saves plots of the page as JSON files with all of their points, and tells you the paths. For when you want \
               to work with the numbers in a script, instead of reading them here.",
        inputs: &[Input::text(
            "name",
            "Only the plot with this title. Without it, all on the page",
        )],
        is_read_only: false,
        run: |app, inputs| app.export_plot(inputs.text("name")).map(Answer::Text),
    },
    Tool {
        name: "wait_for",
        help: "Waits until the user has changed something or a solver is finished, and says what is different since you \
               last looked. While the user is on a `guide` or decides about \
               a proposal, it waits for the end of that. It answers \"Not yet\" if nothing happens: \
               call it again to go on waiting.",
        inputs: &[
            Input::text(
                "solver",
                "Wait until this solver is finished, such as \"3D\". Without it, until the user changes something",
            ),
            Input::number(
                "seconds",
                "The longest to wait: 30 if you don't say, and at most 50",
            ),
        ],
        is_read_only: true,
        run: |app, inputs| {
            app.wait_for(inputs.text("solver"), inputs.number("seconds"))
                .map(Answer::Text)
        },
    },
    Tool {
        name: "screenshot",
        help: "A picture of the window, if you can see pictures and `look` isn't enough.",
        inputs: &[],
        is_read_only: true,
        run: |app, _| app.screenshot().map(Answer::Picture),
    },
];

/// The names on the page that are like `control`, as a question to the model. Empty if there is none.
fn did_you_mean(page: &Outline, control: &str) -> String {
    let names = page.similar(control);
    let names: Vec<String> = names.iter().map(|name| format!("\"{name}\"")).collect();
    if names.is_empty() {
        return String::new();
    }
    format!(" Do you mean one of these: {}?", names.join(", "))
}

/// A panic elsewhere leaves nothing half done in these.
fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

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
    ctx: Context,
    /// Where `export_plot` saves.
    plots_folder: PathBuf,
    /// What the model saw last. Two models at once would share it.
    seen: Arc<Mutex<Option<Seen>>>,
    /// Held while the plots of a frame are collected, as there is one place for them.
    plots: Arc<Mutex<()>>,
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
        Self {
            ctx: ctx.clone(),
            plots_folder: plots_folder.into(),
            seen: Arc::default(),
            plots: Arc::default(),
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

    fn screenshot(&self) -> Result<EncodedPng> {
        match self.ask(Request::GetScreenshot {
            pixels_per_point: Some(1.0),
        })? {
            Response::Screenshot(png) => Ok(png),
            other => Err(format!("no picture: {other:?}")),
        }
    }

    fn look(&self, about: Option<&str>) -> Result<String> {
        let Some(about) = about else {
            return self.look_at_all();
        };
        let now = self.see()?;
        let found = now.page.text_about(about).ok_or_else(|| {
            format!(
                "Nothing on this page is about \"{about}\". Call `look` without `about` for all of it, or open another tab"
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
            let shown = offer
                .untold()
                .map(|(_, proposal, _)| (proposal.phase(), proposal.text()));
            if let Some((phase, text)) = shown
                && decided.as_ref() == Some(&text)
            {
                offer.tell(phase);
            }
        });
        self.ctx.with_plugin(|lead: &mut Lead| {
            if lead.untold().map(|(_, guide)| guide.text()) == told {
                lead.tell();
            }
        });
        *lock(&self.seen) = Some(now);
        Ok(text)
    }

    /// The page and the solvers as they are now.
    fn see(&self) -> Result<Seen> {
        let page = self.outline()?;
        let solvers = self
            .ctx
            .with_plugin(|solvers: &mut Solvers| solvers.0.clone());
        Ok(Seen {
            page,
            solvers: solvers.unwrap_or_default(),
            guide: self.lead().map(|(_, guide)| guide.text()),
            proposal: self.offer().map(|(_, proposal, _)| proposal.text()),
        })
    }

    /// The guide that the user is on, with its number.
    fn lead(&self) -> Option<(u64, Guide)> {
        let lead = |lead: &mut Lead| lead.untold().map(|(number, guide)| (number, guide.clone()));
        self.ctx.with_plugin(lead).flatten()
    }

    fn guide(&self, steps: Vec<Step>) -> Result<String> {
        if steps.is_empty() {
            return Err("`guide` needs at least one step".to_owned());
        }
        self.check_not_at_work()?;
        // What is there before the user begins
        let now = self.see()?;
        lock(&self.seen).get_or_insert(now);
        self.ctx.with_plugin(Offer::clear);
        self.ctx
            .with_plugin(|lead: &mut Lead| lead.start(Guide::new(steps)));
        self.ctx.request_repaint();
        self.wait_for_guide(Duration::from_secs_f64(WAIT_S))
    }

    /// The proposal that the user has, with its number, and whether they are done with it.
    fn offer(&self) -> Option<(u64, Proposal, bool)> {
        let offer = |offer: &mut Offer| {
            let (number, proposal, is_over) = offer.untold()?;
            Some((number, proposal.clone(), is_over))
        };
        self.ctx.with_plugin(offer).flatten()
    }

    /// To stop halfway would leave some of the changes there, without Undo.
    fn check_not_at_work(&self) -> Result<()> {
        match self.offer() {
            Some((_, proposal, _)) if proposal.is_at_work() => {
                Err(format!("{}. Call `wait_for` first", proposal.text()))
            }
            _ => Ok(()),
        }
    }

    fn propose(&self, changes: Vec<Change>, say: &str) -> Result<String> {
        if changes.is_empty() {
            return Err("`propose` needs at least one change".to_owned());
        }
        self.check_not_at_work()?;
        // The page gives out copies if it keeps its design
        want_copies(&self.ctx);
        self.see()?;
        let now = self.see()?;
        let keeps_design = !take_copies(&self.ctx).is_empty();
        proposal::check(&changes, &now, keeps_design).map_err(|why| {
            let missing = changes.iter().map(|change| &change.control);
            let missing = missing
                .filter(|name| now.page.control(name).is_none())
                .find(|name| why.contains(*name));
            why + &missing.map_or_else(String::new, |name| did_you_mean(&now.page, name))
        })?;
        let proposal = Proposal::new(changes, say.to_owned(), &now);
        lock(&self.seen).get_or_insert(now);
        self.ctx.with_plugin(Lead::clear);
        self.ctx
            .with_plugin(|offer: &mut Offer| offer.start(proposal));
        self.ctx.request_repaint();
        self.wait_for_proposal(Duration::from_secs_f64(WAIT_S))
    }

    /// Waits until the user has decided, and what they decided is done.
    fn wait_for_proposal(&self, longest: Duration) -> Result<String> {
        let start = Instant::now();
        let mut now = self.see()?;
        let before = lock(&self.seen).get_or_insert_with(|| now.clone()).clone();
        let first = self.offer().map(|(number, ..)| number);
        loop {
            // It is told here in full
            now.proposal = None;
            let offer = self.offer().filter(|(number, ..)| Some(*number) == first);
            let Some((_, proposal, is_over)) = offer else {
                return Ok(now.with_solvers(
                    "Another proposal or guide took the place of this one".to_owned(),
                ));
            };
            let text = proposal.text();
            if is_over {
                let phase: Phase = proposal.phase();
                self.ctx.with_plugin(|offer: &mut Offer| offer.tell(phase));
                // With what the last change did
                now = self.see()?;
                let changes = now.changes_since(&before);
                let changes = now.text_since(&before, &changes);
                *lock(&self.seen) = Some(now);
                return Ok(format!("{text}\n\n{changes}"));
            }
            if start.elapsed() >= longest {
                return Ok(
                    now.with_solvers(format!("Not yet: {text}. Call `wait_for` to go on waiting"))
                );
            }
            thread::sleep(LOOK_EVERY);
            now = self.see()?;
        }
    }

    /// Waits until the user is through the guide, has stopped it, or can't go on.
    fn wait_for_guide(&self, longest: Duration) -> Result<String> {
        let start = Instant::now();
        let mut now = self.see()?;
        let before = lock(&self.seen).get_or_insert_with(|| now.clone()).clone();
        let first = self.lead().map(|(number, _)| number);
        let mut ended_at = None;
        loop {
            let now_s = self.ctx.input(|input| input.time);
            let has_news = |lead: &mut Lead| lead.has_news_of_trouble(now_s);
            let has_news = self.ctx.with_plugin(has_news).unwrap_or_default();
            // It is told here in full
            now.guide = None;
            let Some((_, guide)) = self.lead().filter(|(number, _)| Some(*number) == first) else {
                return Ok(
                    now.with_solvers("This guide is over, or another took its place".to_owned())
                );
            };
            if guide.end().is_some() {
                let ended_at = *ended_at.get_or_insert_with(Instant::now);
                if !now.is_catching_up() || ended_at.elapsed() >= TOLD_AFTER {
                    let changes = now.changes_since(&before);
                    let text = now.text_since(&before, &changes);
                    *lock(&self.seen) = Some(now);
                    self.ctx.with_plugin(Lead::tell);
                    return Ok(format!("{}\n\n{text}", guide.text()));
                }
            } else if has_news {
                self.ctx.with_plugin(Lead::tell);
                let hint = match guide.node() {
                    Some(_) => String::new(),
                    None => did_you_mean(&now.page, &guide.step().0.control),
                };
                let text = format!(
                    "The guide can't go on. {}.{hint} Send better steps with `guide`, or tell the user what to do",
                    guide.text()
                );
                // Such as that the user opened another page
                let changes = now.changes_since(&before);
                if changes.is_empty() {
                    return Ok(now.with_solvers(text));
                }
                let changes = now.text_since(&before, &changes);
                *lock(&self.seen) = Some(now);
                return Ok(format!("{text}\n\n{changes}"));
            } else if start.elapsed() >= longest {
                return Ok(now.with_solvers(format!(
                    "Not yet: {}. Call `wait_for` to go on waiting",
                    guide.text()
                )));
            }
            thread::sleep(LOOK_EVERY);
            now = self.see()?;
        }
    }

    fn wait_for(&self, solver: Option<&str>, seconds: Option<f64>) -> Result<String> {
        let start = Instant::now();
        let longest = Duration::from_secs_f64(seconds.unwrap_or(WAIT_S).clamp(0.0, LONGEST_WAIT_S));
        if solver.is_none() && self.offer().is_some() {
            return self.wait_for_proposal(longest);
        }
        if solver.is_none() && self.lead().is_some() {
            return self.wait_for_guide(longest);
        }
        let mut now = self.see()?;
        let before = lock(&self.seen).get_or_insert_with(|| now.clone()).clone();
        if let Some(name) = solver
            && now.solver(name).is_none()
        {
            let names: Vec<String> = now
                .solvers
                .iter()
                .map(|solver| format!("\"{}\"", solver.name))
                .collect();
            return Err(if names.is_empty() {
                "The solvers of this page don't say how they are doing. Call `wait_for` without `solver`, or `look`".to_owned()
            } else {
                format!(
                    "There is no solver \"{name}\" on this page. There are: {}",
                    names.join(", ")
                )
            });
        }
        let mut was_running = false;
        let mut changes = now.changes_since(&before);
        let mut changed_at = Instant::now();
        // `None` while there is no change
        let mut first_change = (!changes.is_empty()).then_some(changed_at);
        loop {
            if solver.is_none() && now.proposal.is_some() {
                // The user pressed Undo
                return self.wait_for_proposal(longest.saturating_sub(start.elapsed()));
            }
            let is_over = start.elapsed() >= longest;
            let is_settled = changed_at.elapsed() >= SETTLED_AFTER
                && !now.is_catching_up()
                && !self.ctx.input(|input| input.pointer.any_down());
            let is_done = match solver {
                Some(name) => {
                    // It is gone if the user opened another page
                    let state = now.solver(name).map(|solver| &solver.state);
                    let is_running = state.is_some_and(|state| state.is_running());
                    let has_ended = was_running && !is_running;
                    was_running |= is_running;
                    has_ended || state.is_none_or(|state| state.is_settled())
                }
                None => {
                    let is_long_ago = first_change.is_some_and(|at| at.elapsed() >= TOLD_AFTER);
                    !changes.is_empty() && (is_settled || is_long_ago || is_over)
                }
            };
            if is_done {
                let text = now.text_since(&before, &changes);
                *lock(&self.seen) = Some(now);
                return Ok(text);
            }
            if is_over {
                let what = match solver {
                    Some(name) => format!("{name} isn't finished"),
                    None => "the user has changed nothing".to_owned(),
                };
                return Ok(now.with_solvers(format!(
                    "Not yet: {what}. Call `wait_for` again to go on waiting"
                )));
            }
            thread::sleep(LOOK_EVERY);
            now = self.see()?;
            let new = now.changes_since(&before);
            if new != changes {
                (changes, changed_at) = (new, Instant::now());
                first_change = (!changes.is_empty()).then(|| first_change.unwrap_or(changed_at));
            }
        }
    }

    fn point_at(&self, control: &str) -> Result<String> {
        let now = self.see()?;
        let page = &now.page;
        let found = page.find(control);
        let one = match found[..] {
            [] => {
                let hint = did_you_mean(page, control);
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
            self.look_at_all()?
        ))
    }

    fn read_plot(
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

    fn export_plot(&self, name: Option<&str>) -> Result<String> {
        let plots = self.plots(name)?;
        let failed =
            |e: std::io::Error| format!("Can't save in {}: {e}", self.plots_folder.display());
        fs::create_dir_all(&self.plots_folder).map_err(failed)?;
        let mut used: HashMap<String, usize> = HashMap::new();
        let mut text = String::new();
        for plot in &plots {
            let name = file_name(&plot.title);
            let count = used.entry(name.clone()).or_default();
            *count += 1;
            let name = if *count > 1 {
                format!("{name}-{count}")
            } else {
                name
            };
            let path = self.plots_folder.join(name + ".json");
            fs::write(&path, plot.to_json()).map_err(failed)?;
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
                 plot[\"x\"][\"label\"] and plot[\"y\"][\"label\"] have the units. Also in it: context, lines, bands, sections";
        // Whether they are of the design on the page
        Ok(self.see()?.with_solvers(text))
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
