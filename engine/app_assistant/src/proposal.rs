//! Values that the model suggests, and how they are applied and taken back, without drawing anything.
//!
//! It sets the controls themselves, as the user would. So their limits and units hold, and no page needs a list of its
//! settings. Undo puts back the copy that the page [keeps](visualiser_ui::kept_state), and sets what isn't in that by its
//! control. What can't work is refused before the user sees it.
//!
//! @design(assistant#using-it)

use egui::accesskit::{NodeId, Role};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    outline::{Item, Outline},
    seen::Seen,
    values::{any_text, is_value, set_to, split_number},
};

/// How long to wait for a control that the change before may bring, or for a value to be taken.
const PATIENCE_S: f64 = 2.0;
/// The quick solvers and searches need a moment. After this, it goes on without them.
const SETTLE_S: f64 = 20.0;
/// What a click does shows in the frames after it.
const LOOKS: usize = 3;

#[derive(Clone, Debug, Deserialize)]
pub struct Change {
    pub control: String,
    /// `None` presses a button or opens a tab.
    #[serde(default, deserialize_with = "any_text")]
    pub value: Option<String>,
}

impl Change {
    /// A list of changes as a model is told about it.
    pub fn schema() -> Value {
        let text = |help: &str| json!({"type": "string", "description": help});
        json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "control": text("The name of the control, as in `look`"),
                    "value": text(
                        "What to set it to, as the page writes it, such as \"0.3\", \"differential\", or \"on\" for a \
                         checkbox. Leave it out to press a button such as \"Find W\"",
                    ),
                },
                "required": ["control"],
            },
        })
    }
}

/// Something to do in the app.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    Click(NodeId),
    SetNumber(NodeId, f64),
    SetText(NodeId, String),
    /// Copy what the page keeps of its design, or put that back.
    Copy,
    PutBack,
}

#[derive(Clone, Debug, PartialEq)]
enum Aim {
    Text(String),
    /// With all digits, to take a change back.
    Number(f64),
    Press,
}

#[derive(Clone, Debug)]
enum Job {
    Open(String),
    Copy,
    Set(String, Aim),
    PutBack,
    /// Until the quick solvers are done.
    Settle,
    /// Presses the button of a slow solver.
    Run(Start),
}

/// How far a job is.
#[derive(Clone, Copy, Debug)]
struct Attempt {
    since_s: f64,
    /// How often the page was looked at since it did something.
    looks: usize,
    has_acted: bool,
    /// An entry of the list was picked.
    has_picked: bool,
    has_closed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The user hasn't decided.
    Asked,
    Applying,
    /// Maybe not all of it: see [`Proposal::problem`].
    Applied,
    Undoing,
    Undone,
    Dismissed,
}

/// How to start a slow solver, which only the user can.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Start {
    pub solver: &'static str,
    pub button: &'static str,
}

/// A change as the card shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub control: String,
    pub node: Option<NodeId>,
    /// Empty for a button, and if it isn't on the page yet.
    pub now: String,
    pub value: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Proposal {
    pub say: String,
    changes: Vec<Change>,
    /// The tabs that were open, to come back to.
    tabs: Vec<String>,
    phase: Phase,
    /// What is left to do, the next one last.
    jobs: Vec<Job>,
    attempt: Option<Attempt>,
    /// The page before Apply, and what each control was set to, in the order of the changes.
    before: Outline,
    old: Vec<(String, Aim)>,
    problem: Option<String>,
    has_run: Option<Start>,
    rows: Vec<Row>,
    run: Option<Start>,
    /// Undo goes back to before others that were applied earlier too.
    is_chained: bool,
    /// The user lets the model apply without asking.
    is_by_itself: bool,
    /// The page before its first change. Unlike `before`, this isn't that of an earlier proposal.
    start: Option<Outline>,
    /// The controls that it set or pressed, as the page calls them.
    own: Vec<String>,
    /// Other settings that changed with them, such as the gap of a via with its antipad.
    follows: Vec<String>,
    /// Those of its own that a later one changed again.
    moved: Vec<String>,
}

/// Whether such a control holds a value that somebody sets, and not what is selected or shown.
pub(crate) fn is_setting(role: Role) -> bool {
    matches!(
        role,
        Role::SpinButton | Role::Slider | Role::ComboBox | Role::CheckBox | Role::TextInput
    )
}

/// Whether `item` starts a solver. Quick ones only count if `with_quick`.
fn starts_solver(item: &Item, page: &Seen, with_quick: bool) -> bool {
    page.solvers.iter().any(|solver| {
        // Its name can be longer, such as "Run all (12)"
        let button = solver.button().and_then(|button| page.page.control(button));
        (with_quick || !solver.is_quick) && button.is_some_and(|button| button.id == item.id)
    })
}

/// The tabs that are open, the pages first.
fn open_tabs(page: &Outline) -> Vec<String> {
    let open = page.tabs().filter(|tab| tab.is_on == Some(true));
    open.map(|tab| tab.name.clone()).collect()
}

fn is_number(item: &Item) -> bool {
    matches!(item.role, Role::SpinButton | Role::Slider)
}

/// Whether `text` is on or off, if it is one of those.
fn on_or_off(text: &str) -> Option<bool> {
    match text.trim().to_lowercase().as_str() {
        "on" | "true" | "yes" => Some(true),
        "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// The number in `value`, if `item` can have it. Otherwise why not.
fn number_for(value: &str, item: &Item) -> Result<f64, String> {
    let name = &item.name;
    let shown_unit = split_number(&item.value).map_or("", |(_, _, unit)| unit);
    let number = match split_number(value) {
        Some(("", number, unit)) if unit.is_empty() || unit.eq_ignore_ascii_case(shown_unit) => {
            number.parse::<f64>().ok()
        }
        // The page can have the unit in another place, such as the head of a table. The model can't be sure of it then
        Some(("", _, unit)) if shown_unit.is_empty() => {
            return Err(format!(
                "\"{name}\" shows no unit. Give the number without \"{unit}\", in the unit that the page has for it"
            ));
        }
        Some(("", _, _)) => {
            return Err(format!(
                "\"{name}\" is in {shown_unit}. Give the number in that"
            ));
        }
        _ => None,
    };
    let number = number.ok_or_else(|| format!("\"{name}\" needs a number, and not \"{value}\""))?;
    match item.range {
        Some((low, high)) if !(low..=high).contains(&number) => Err(format!(
            "\"{name}\" goes from {} to {}, so it can't be {number}",
            low as f32, high as f32
        )),
        _ => Ok(number),
    }
}

/// Why `changes` can't work on this page, for the model. `keeps_design` is whether the page can go back exactly.
pub fn check(changes: &[Change], page: &Seen, keeps_design: bool) -> Result<(), String> {
    // A choice before can bring controls that aren't there yet
    let mut can_be_new = false;
    let mut is_new = false;
    let mut pressed: Option<&str> = None;
    for change in changes {
        // After "Remove L0", "L2" can be another layer, and the wrong one would be set without a word
        if let Some(pressed) = pressed {
            return Err(format!(
                "\"{pressed}\" is a button, and what comes after it can have another name then. End with it, look \
                 at what it did, and send the rest after that"
            ));
        }
        let name = &change.control;
        let Some(item) = page.page.control(name) else {
            if !can_be_new {
                return Err(format!("There is no control \"{name}\" on this page."));
            }
            is_new = true;
            continue;
        };
        let name = &item.name;
        if item.is_disabled && !can_be_new {
            return Err(format!(
                "\"{name}\" can't be changed now, as it is disabled"
            ));
        }
        match (&change.value, item.role) {
            (_, Role::Tab) => (can_be_new, is_new) = (true, true),
            (Some(value), _) if is_number(item) => {
                is_new |= !is_value(value, &item.value);
                number_for(value, item)?;
            }
            (Some(value), Role::TextInput | Role::ComboBox) => {
                // A choice before can bring others
                if !can_be_new {
                    item.check_choice(value)?;
                }
                is_new |= !is_value(value, &item.value);
                can_be_new |= item.role == Role::ComboBox;
            }
            (Some(value), _) if item.is_on.is_some() => {
                let is_on = on_or_off(value).ok_or_else(|| {
                    format!("\"{name}\" is \"on\" or \"off\", and not \"{value}\"")
                })?;
                is_new |= item.is_on != Some(is_on);
                can_be_new = true;
            }
            (Some(_), _) => {
                return Err(format!(
                    "\"{name}\" is a button. Leave out `value` to press it"
                ));
            }
            (None, Role::Button) if item.is_on.is_none() => {
                if starts_solver(item, page, false) {
                    return Err(format!(
                        "Leave out \"{name}\": the card has a button for that, as only the user starts a solver"
                    ));
                }
                if !keeps_design {
                    return Err(format!(
                        "Undo couldn't take back \"{name}\" on this page. Use `guide`, so that the user presses it"
                    ));
                }
                (pressed, is_new) = (Some(name.as_str()), true);
            }
            // One of several buttons, such as "2.5D | 3D"
            (None, Role::Button) => {
                is_new |= item.is_on != Some(true);
                can_be_new = true;
            }
            (None, _) => return Err(format!("\"{name}\" needs a `value`")),
        }
    }
    if is_new {
        Ok(())
    } else {
        Err("The page has all of these values already".to_owned())
    }
}

impl Proposal {
    pub fn new(changes: Vec<Change>, say: String, page: &Seen) -> Self {
        let mut proposal = Self {
            say,
            changes,
            tabs: open_tabs(&page.page),
            phase: Phase::Asked,
            jobs: Vec::new(),
            attempt: None,
            before: Outline::default(),
            old: Vec::new(),
            problem: None,
            has_run: None,
            rows: Vec::new(),
            run: None,
            is_chained: false,
            is_by_itself: false,
            start: None,
            own: Vec::new(),
            follows: Vec::new(),
            moved: Vec::new(),
        };
        proposal.follow(page, 0.0);
        proposal
    }

    /// Makes Undo go back to before `last`, which was applied. Only if this one is for the same tab, as only that is put
    /// back.
    pub fn continue_from(&mut self, last: &Self) {
        if self.phase == Phase::Asked && self.tabs == last.tabs {
            self.before = last.before.clone();
            self.old = last.old.clone();
            self.is_chained = true;
        }
    }

    /// The tab that it is for, after those that it is in.
    pub fn place(&self) -> String {
        self.tabs.join(" › ")
    }

    /// Whether `page` has the tab open that it is for.
    pub fn is_for(&self, page: &Outline) -> bool {
        open_tabs(page) == self.tabs
    }

    pub fn is_chained(&self) -> bool {
        self.is_chained
    }

    pub fn is_by_itself(&self) -> bool {
        self.is_by_itself
    }

    /// Whether the user has to agree, even if they let the model apply by itself: it opens a tab or starts a solver.
    pub fn needs_user(&self, page: &Seen) -> bool {
        self.changes.iter().any(|change| {
            let item = page.page.control(&change.control);
            item.is_some_and(|item| item.role == Role::Tab || starts_solver(item, page, true))
        })
    }

    /// Applies it without asking.
    pub fn apply_by_itself(&mut self) {
        self.is_by_itself = true;
        self.apply(None);
    }

    /// Ends after the change that it is at. Undo still takes back what was done.
    pub fn halt(&mut self) {
        let is_setting = matches!(
            self.jobs.last(),
            Some(Job::Copy | Job::Open(_) | Job::Set(..))
        );
        if self.phase != Phase::Applying || !is_setting {
            return;
        }
        let current = self.jobs.pop();
        self.jobs = [Job::Settle].into_iter().chain(current).collect();
        self.problem = Some("the user pressed Stop".to_owned());
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// What changed with it, though it wasn't in it.
    pub fn follows(&self) -> &[String] {
        &self.follows
    }

    /// Why `changes` would only put back what followed from this one, for the model. That mostly undoes it, as the
    /// gap of a via is its antipad in another way.
    pub fn is_put_back_by(&self, changes: &[Change], page: &Outline) -> Option<String> {
        // What a button such as "Find S" changed can only be put back so
        let has_pressed = self.changes.iter().any(|change| change.value.is_none());
        if self.phase != Phase::Applied || has_pressed {
            return None;
        }
        let is_put_back = |change: &Change| {
            let (Some(value), Some(item)) = (&change.value, page.control(&change.control)) else {
                return false;
            };
            let start = format!("\"{}\": ", item.name);
            let mut follows = self.follows.iter();
            let values = follows.find_map(|change| change.strip_prefix(&start)?.split_once(" → "));
            values.is_some_and(|(old, new)| is_value(value, old) && item.value == new)
        };
        if !changes.iter().all(is_put_back) {
            return None;
        }
        let quoted = |names: &mut dyn Iterator<Item = &String>| {
            let names: Vec<String> = names.map(|name| format!("\"{name}\"")).collect();
            names.join(", ")
        };
        let back = quoted(&mut changes.iter().map(|change| &change.control));
        let own = quoted(&mut self.changes.iter().map(|change| &change.control));
        Some(format!(
            "{back} changed because you set {own}, so it is part of that change and no other one. To put it back would \
             most likely undo yours. Leave it as it is, or set {own} to something else. If you still want \
             this, send the same proposal again"
        ))
    }

    /// The solver that the user can start with it.
    pub fn run(&self) -> Option<Start> {
        self.run
    }

    /// Why not all was applied, or taken back.
    pub fn problem(&self) -> Option<&str> {
        self.problem.as_deref()
    }

    /// Whether it changes the page in this moment.
    pub fn is_at_work(&self) -> bool {
        matches!(self.phase, Phase::Applying | Phase::Undoing)
    }

    fn begin(&mut self, phase: Phase, jobs: Vec<Job>) {
        let open = self.tabs.iter().cloned().map(Job::Open);
        self.jobs = open.chain(jobs).collect();
        self.jobs.reverse();
        (self.phase, self.attempt, self.problem) = (phase, None, None);
    }

    pub fn apply(&mut self, run: Option<Start>) {
        if self.phase != Phase::Asked {
            return;
        }
        // The copy from before the first one stays
        let mut jobs = Vec::from_iter((!self.is_chained).then_some(Job::Copy));
        jobs.extend(self.changes.iter().map(|change| {
            let aim = change.value.clone().map_or(Aim::Press, Aim::Text);
            Job::Set(change.control.clone(), aim)
        }));
        jobs.push(Job::Settle);
        jobs.extend(run.map(Job::Run));
        self.begin(Phase::Applying, jobs);
    }

    pub fn undo(&mut self) {
        if self.phase != Phase::Applied {
            return;
        }
        let old = self.old.drain(..).rev();
        let old: Vec<Job> = old.map(|(control, aim)| Job::Set(control, aim)).collect();
        let jobs = [Job::PutBack].into_iter().chain(old).chain([Job::Settle]);
        self.begin(Phase::Undoing, jobs.collect());
    }

    pub fn dismiss(&mut self) {
        if self.phase == Phase::Asked {
            self.phase = Phase::Dismissed;
        }
    }

    /// Looks at the page, and tells what to do next in the app.
    pub fn follow(&mut self, page: &Seen, now_s: f64) -> Option<Act> {
        if self.phase == Phase::Asked {
            self.look(page);
        }
        while self.is_at_work() {
            let Some(job) = self.jobs.last().cloned() else {
                self.end(page);
                return None;
            };
            let attempt = self.attempt.get_or_insert(Attempt {
                since_s: now_s,
                looks: 0,
                has_acted: false,
                has_picked: false,
                has_closed: false,
            });
            attempt.looks += usize::from(attempt.has_acted);
            let mut attempt = *attempt;
            let step = self.step(&job, page, &mut attempt, now_s);
            self.attempt = Some(attempt);
            match step {
                Step::Wait => return None,
                Step::Do(act) => {
                    // A list needs a second click, with time of its own
                    self.attempt = Some(Attempt {
                        since_s: now_s,
                        looks: 0,
                        has_acted: true,
                        ..attempt
                    });
                    return Some(act);
                }
                Step::Next => {
                    self.jobs.pop();
                    self.attempt = None;
                }
                Step::Fail(why, act) => {
                    self.attempt = None;
                    self.jobs.pop();
                    // What went missing with the rest needs no undoing
                    if self.phase == Phase::Applying {
                        self.problem = Some(why);
                        self.jobs = vec![Job::Settle];
                    }
                    if act.is_some() {
                        return act;
                    }
                }
            }
        }
        None
    }

    fn look(&mut self, page: &Seen) {
        let rows = self.changes.iter().map(|change| {
            let item = page.page.control(&change.control);
            Row {
                control: item.map_or(&change.control, |item| &item.name).clone(),
                node: item.map(|item| item.id),
                now: item.map(set_to).unwrap_or_default(),
                value: change.value.clone(),
            }
        });
        self.rows = rows.collect();
        let mut starts = page.solvers.iter().filter_map(|solver| {
            let button = solver.button().filter(|_| !solver.is_quick)?;
            let name = solver.name;
            Some(Start {
                solver: name,
                button,
            })
        });
        self.run = starts.find(|start| {
            let button = page.page.control(start.button);
            button.is_some_and(|button| !button.is_disabled)
        });
    }

    fn end(&mut self, page: &Seen) {
        if self.phase == Phase::Applying {
            self.phase = Phase::Applied;
            self.remember_choices(&page.page);
            self.compare(&page.page);
            return;
        }
        self.phase = Phase::Undone;
        // Rows can be selected by what was done, which is no setting
        let left = page.page.changes_of(&self.before, is_setting);
        if !left.is_empty() {
            self.problem = Some(format!("Still different from before: {}", left.join(", ")));
        }
    }

    /// Finds what is different now, other than what was asked for.
    fn compare(&mut self, now: &Outline) {
        let Some(start) = self.start.take() else {
            return;
        };
        let own: Vec<String> = self
            .own
            .iter()
            .map(|name| format!("\"{name}\": "))
            .collect();
        self.follows = now.changes_of(&start, is_setting);
        self.follows
            .retain(|change| !own.iter().any(|own| change.starts_with(own)));
        // It had each value once, or it would have stopped there
        if self.problem.is_some() {
            return;
        }
        for (i, change) in self.changes.iter().enumerate() {
            let is_again = |later: &Change| later.control == change.control;
            let item = now.control(&change.control).filter(|item| is_number(item));
            if let (Some(value), Some(item)) = (&change.value, item)
                && !self.changes[i + 1..].iter().any(is_again)
                && !is_value(value, &item.value)
            {
                self.moved.push(format!(
                    "\"{}\" didn't stay at {value}: a later change of yours moved it, and it is now {}",
                    item.name, item.value
                ));
            }
        }
    }

    fn step(&mut self, job: &Job, page: &Seen, attempt: &mut Attempt, now_s: f64) -> Step {
        let is_late = now_s - attempt.since_s > PATIENCE_S;
        let has_looked = attempt.has_acted && attempt.looks >= LOOKS;
        match job {
            Job::Copy if attempt.has_acted => {
                self.before = page.page.clone();
                Step::Next
            }
            Job::Copy => Step::Do(Act::Copy),
            Job::PutBack if has_looked => Step::Next,
            Job::PutBack if attempt.has_acted => Step::Wait,
            Job::PutBack => Step::Do(Act::PutBack),
            Job::Settle => {
                attempt.has_acted = true;
                let is_over = now_s - attempt.since_s > SETTLE_S;
                if is_over || (has_looked && !page.is_catching_up()) {
                    Step::Next
                } else {
                    Step::Wait
                }
            }
            Job::Open(name) => {
                let tab = page.page.tabs().find(|tab| tab.name == *name);
                match tab {
                    Some(tab) if tab.is_on == Some(true) => Step::Next,
                    Some(tab) if !attempt.has_acted => Step::Do(Act::Click(tab.id)),
                    _ if is_late => Step::Fail(format!("the tab \"{name}\" didn't open"), None),
                    _ => Step::Wait,
                }
            }
            Job::Run(start) => {
                let solver = start.solver;
                let state = page.solver(solver).map(|solver| &solver.state);
                if attempt.has_acted
                    && state.is_some_and(|state| state.is_running() || state.is_done())
                {
                    self.has_run = Some(*start);
                    return Step::Next;
                }
                match page.page.control(start.button) {
                    Some(button) if !attempt.has_acted && !button.is_disabled => {
                        Step::Do(Act::Click(button.id))
                    }
                    _ if is_late => {
                        let state =
                            state.map_or("not on this page".to_owned(), |state| state.text());
                        Step::Fail(format!("{solver} didn't start: {state}"), None)
                    }
                    _ => Step::Wait,
                }
            }
            Job::Set(name, aim) => self.set(name, aim, page, attempt, is_late),
        }
    }

    fn set(
        &mut self,
        name: &str,
        aim: &Aim,
        page: &Seen,
        attempt: &mut Attempt,
        is_late: bool,
    ) -> Step {
        let has_looked = attempt.has_acted && attempt.looks >= LOOKS;
        if *aim == Aim::Press && attempt.has_acted {
            // The button can be gone or have another name now. A search that it started has to end
            return match has_looked && !page.is_catching_up() {
                true => Step::Next,
                false => Step::Wait,
            };
        }
        let Some(item) = page.page.control(name).filter(|item| !item.is_disabled) else {
            return match is_late {
                true => Step::Fail(format!("\"{name}\" isn't there or is disabled"), None),
                false => Step::Wait,
            };
        };
        // Those that weren't there when it was checked
        if *aim == Aim::Press && self.phase == Phase::Applying {
            let is_tab = self.is_by_itself && item.role == Role::Tab;
            if is_tab || starts_solver(item, page, self.is_by_itself) {
                return Step::Fail(format!("only the user presses \"{name}\""), None);
            }
        }
        if self.phase == Phase::Applying {
            self.start.get_or_insert_with(|| page.page.clone());
            self.own.push(item.name.clone());
        }
        let shown = set_to(item);
        let is_met = match aim {
            Aim::Press => item.is_on == Some(true),
            Aim::Number(number) => item.number == Some(*number),
            Aim::Text(text) => match item.is_on {
                Some(is_on) => on_or_off(text) == Some(is_on),
                None => is_value(text, &shown),
            },
        };
        if item.role == Role::ComboBox && (attempt.has_picked || !is_met) {
            return self.pick(item, aim, page, attempt, is_late);
        }
        if is_met {
            return Step::Next;
        }
        if attempt.has_acted {
            return match is_late {
                true => Step::Fail(format!("\"{name}\" stays at {shown}"), None),
                false => Step::Wait,
            };
        }
        let act = match aim {
            Aim::Number(number) => Act::SetNumber(item.id, *number),
            Aim::Text(text) if is_number(item) => match number_for(text, item) {
                Ok(number) => Act::SetNumber(item.id, number),
                Err(why) => return Step::Fail(why, None),
            },
            Aim::Text(text) if item.role == Role::TextInput => Act::SetText(item.id, text.clone()),
            Aim::Text(text) if item.is_on.is_none() || on_or_off(text).is_none() => {
                return Step::Fail(format!("\"{name}\" can't be set to {text}"), None);
            }
            Aim::Text(_) | Aim::Press => Act::Click(item.id),
        };
        self.remember(name, item, aim);
        Step::Do(act)
    }

    /// Opens a list, and picks the entry.
    fn pick(
        &mut self,
        list: &Item,
        aim: &Aim,
        page: &Seen,
        attempt: &mut Attempt,
        is_late: bool,
    ) -> Step {
        let Aim::Text(wanted) = aim else {
            return Step::Fail(
                format!("\"{}\" is a list, which needs a `value`", list.name),
                None,
            );
        };
        if !attempt.has_acted {
            self.remember(&list.name, list, aim);
            return Step::Do(Act::Click(list.id));
        }
        let entries = || page.page.items.iter().filter(|item| item.is_in_list);
        if attempt.has_picked {
            // An entry can have a longer name than the list shows for it, so that isn't compared
            if entries().next().is_none() {
                return Step::Next;
            }
            // Only a click of the mouse closes the list by itself
            if attempt.looks >= LOOKS && !attempt.has_closed {
                attempt.has_closed = true;
                return Step::Do(Act::Click(list.id));
            }
            return if is_late { Step::Next } else { Step::Wait };
        }
        let entry = entries().find(|entry| entry.name.eq_ignore_ascii_case(wanted.trim()));
        if let Some(entry) = entry {
            attempt.has_picked = true;
            return Step::Do(Act::Click(entry.id));
        }
        if !is_late {
            return Step::Wait;
        }
        let names: Vec<String> = entries()
            .map(|entry| format!("\"{}\"", entry.name))
            .collect();
        let why = format!(
            "\"{}\" has no \"{wanted}\". It has: {}",
            list.name,
            names.join(", ")
        );
        // Closes the list again
        Step::Fail(why, (!names.is_empty()).then_some(Act::Click(list.id)))
    }

    /// Keeps what a control was set to, for Undo.
    fn remember(&mut self, name: &str, item: &Item, aim: &Aim) {
        let is_choice = item.is_on.is_some() && item.role != Role::Tab;
        if self.phase != Phase::Applying || (*aim == Aim::Press && !is_choice) {
            return;
        }
        let first;
        let item = if self.is_chained {
            // What it was before the first of them. What wasn't there then goes away with the rest
            if self.old.iter().any(|(old, _)| old == name) {
                return;
            }
            let Some(item) = self.before.control(name) else {
                return;
            };
            first = item.clone();
            &first
        } else {
            item
        };
        let old = match item.number {
            Some(number) => Aim::Number(number),
            None => Aim::Text(set_to(item)),
        };
        self.old.push((name.to_owned(), old));
    }

    /// If one of several buttons beside each other was chosen, the one from before has to be pressed to go back.
    fn remember_choices(&mut self, now: &Outline) {
        let button = |page: &Outline, name: &str| {
            let is_it = |item: &&Item| item.role == Role::Button && item.name == name;
            page.items.iter().find(is_it).cloned()
        };
        for (name, aim) in &mut self.old {
            let Some(chosen) = button(&self.before, name).filter(|item| item.is_on == Some(false))
            else {
                continue;
            };
            let is_beside = |item: &&Item| {
                item.role == Role::Button
                    && item.is_on == Some(true)
                    && item.panel == chosen.panel
                    && (item.rect.center().y - chosen.rect.center().y).abs() < 1.0
            };
            let mut others = self.before.items.iter().filter(is_beside);
            let left = others.find(|other| {
                button(now, &other.name).is_some_and(|other| other.is_on == Some(false))
            });
            if let Some(left) = left {
                (*name, *aim) = (left.name.clone(), Aim::Press);
            }
        }
    }

    /// What became of it, for the model.
    pub fn text(&self) -> String {
        let mut text = self.phase_text();
        if self.phase == Phase::Applied {
            for moved in &self.moved {
                text += &format!(". {moved}");
            }
        }
        text
    }

    fn phase_text(&self) -> String {
        let problem = self.problem.as_deref();
        match self.phase {
            Phase::Asked => "The user hasn't decided about the proposal".to_owned(),
            Phase::Applying => "The changes are being applied".to_owned(),
            Phase::Applied if self.is_by_itself => match problem {
                Some(why) => format!("It was applied without asking, but stopped there: {why}"),
                None => {
                    let start = self.run.map(|Start { solver, button }| {
                        format!(". Only the user can start {solver}: lead them to \"{button}\" with `guide` if needed")
                    });
                    "It is applied, as the user lets you do that on this tab without asking"
                        .to_owned()
                        + &start.unwrap_or_default()
                }
            },
            Phase::Applied => match (problem, self.has_run) {
                (Some(why), _) => {
                    format!(
                        "The user pressed Apply, but it stopped where something didn't work: {why}"
                    )
                }
                (None, Some(Start { solver, .. })) => format!(
                    "The user applied the proposal and started {solver}. Call `wait_for` with this solver for its results"
                ),
                (None, None) => "The user applied the proposal".to_owned(),
            },
            Phase::Undoing => "The changes are being taken back".to_owned(),
            Phase::Undone => {
                let problem = problem.map(|why| format!(". {why}")).unwrap_or_default();
                if self.is_chained || self.is_by_itself {
                    format!(
                        "The user took back all that was applied on this tab with Undo all{problem}"
                    )
                } else {
                    format!("The user took the proposal back with Undo{problem}")
                }
            }
            Phase::Dismissed => "The user dismissed the proposal".to_owned(),
        }
    }
}

enum Step {
    Wait,
    Do(Act),
    Next,
    /// With why, and what to clean up.
    Fail(String, Option<Act>),
}

#[cfg(test)]
mod tests {
    use egui::Rect;
    use visualiser_ui::solver_report::{SolverReport, SolverState, Starts};

    use super::*;

    /// A page with a list that brings a field, to apply proposals to.
    struct Page {
        width: f64,
        is_pair: bool,
        is_open: bool,
        gap: f64,
        state: SolverState,
        now_s: f64,
        copy: Option<(f64, bool, f64)>,
    }

    const RUN: Start = Start {
        solver: "3D",
        button: "Run 3D",
    };
    const IDS: [&str; 7] = ["Kind", "single", "pair", "W", "S", "Find S", "Run 3D"];

    impl Page {
        fn new() -> Self {
            Self {
                width: 0.342,
                is_pair: false,
                is_open: false,
                gap: 0.2,
                state: SolverState::NotStarted,
                now_s: 0.0,
                copy: None,
            }
        }

        fn seen(&self) -> Seen {
            let item = |name: &str, role, value: String| Item {
                id: NodeId(IDS.iter().position(|id| *id == name).unwrap() as u64),
                role,
                name: name.to_owned(),
                value,
                number: None,
                range: None,
                is_in_list: false,
                choices: Vec::new(),
                help: String::new(),
                rect: Rect::ZERO,
                is_disabled: false,
                is_on: None,
                panel: 0,
            };
            let number = |name: &str, number: f64| Item {
                number: Some(number),
                range: Some((0.1, 5.0)),
                ..item(name, Role::SpinButton, format!("{number:.2} mm"))
            };
            let button = |name: &str| item(name, Role::Button, String::new());
            let kind = if self.is_pair { "pair" } else { "single" };
            let mut items = vec![
                item("Kind", Role::ComboBox, kind.to_owned()),
                number("W", self.width),
            ];
            if self.is_open {
                let entry = |name| Item {
                    is_in_list: true,
                    ..button(name)
                };
                items.extend([entry("single"), entry("pair")]);
            }
            if self.is_pair {
                items.extend([number("S", self.gap), button("Find S")]);
            }
            items.push(button("Run 3D"));
            let solver = SolverReport {
                name: "3D",
                is_quick: false,
                starts: Starts::With("Run 3D"),
                state: self.state.clone(),
            };
            Seen {
                page: Outline { items },
                solvers: vec![solver],
                ..Seen::default()
            }
        }

        fn act(&mut self, act: Act) {
            match act {
                Act::Copy => self.copy = Some((self.width, self.is_pair, self.gap)),
                Act::PutBack => (self.width, self.is_pair, self.gap) = self.copy.unwrap(),
                Act::SetNumber(NodeId(3), number) => self.width = number,
                Act::SetNumber(NodeId(4), number) => self.gap = number.max(0.15),
                Act::Click(NodeId(0)) => self.is_open = !self.is_open,
                // As in egui, the list stays open
                Act::Click(NodeId(id @ (1 | 2))) => self.is_pair = id == 2,
                Act::Click(NodeId(5)) => self.gap = 0.3281,
                Act::Click(NodeId(6)) => self.state = SolverState::Done,
                other => panic!("{other:?}"),
            }
        }

        fn follow(&mut self, proposal: &mut Proposal) {
            for _ in 0..200 {
                if let Some(act) = proposal.follow(&self.seen(), self.now_s) {
                    self.act(act);
                }
                self.now_s += 0.1;
            }
            assert!(!proposal.is_at_work(), "{proposal:?}");
        }
    }

    fn changes(changes: &[(&str, &str)]) -> Vec<Change> {
        let change = |&(control, value): &(&str, &str)| Change {
            control: control.to_owned(),
            value: (!value.is_empty()).then(|| value.to_owned()),
        };
        changes.iter().map(change).collect()
    }

    fn proposal(all: &[(&str, &str)], page: &Page) -> Proposal {
        Proposal::new(changes(all), String::new(), &page.seen())
    }

    #[test]
    fn a_list_brings_the_field_for_the_next_change_and_undo_is_exact() {
        let mut page = Page::new();
        let all = [("Kind", "pair"), ("W", "0.5"), ("Find S", "")];
        check(&changes(&all), &page.seen(), true).unwrap();
        let mut proposal = proposal(&all, &page);
        page.follow(&mut proposal);
        assert_eq!(
            (page.is_pair, page.width),
            (false, 0.342),
            "nothing happens without Apply"
        );
        assert_eq!(proposal.rows()[1].now, "0.34 mm");
        assert_eq!(proposal.run(), Some(RUN));
        proposal.apply(proposal.run());
        page.follow(&mut proposal);
        assert_eq!((page.is_pair, page.width, page.gap), (true, 0.5, 0.3281));
        assert!(!page.is_open);
        assert!(page.state == SolverState::Done && proposal.text().contains("started 3D"));
        proposal.undo();
        page.follow(&mut proposal);
        assert_eq!((page.is_pair, page.width, page.gap), (false, 0.342, 0.2));
        assert_eq!(proposal.text(), "The user took the proposal back with Undo");
    }

    #[test]
    fn undo_goes_back_to_before_the_first_of_several() {
        let mut page = Page::new();
        let mut first = proposal(&[("Kind", "pair"), ("W", "0.5")], &page);
        first.apply(None);
        page.follow(&mut first);
        let mut second = proposal(&[("W", "0.7"), ("S", "0.4")], &page);
        second.continue_from(&first);
        second.apply_by_itself();
        page.follow(&mut second);
        assert_eq!((page.is_pair, page.width, page.gap), (true, 0.7, 0.4));
        let text = second.text();
        assert!(
            text.contains("without asking") && text.contains("lead them to \"Run 3D\""),
            "{text}"
        );
        second.undo();
        // As if the page kept nothing
        page.copy = Some((page.width, page.is_pair, page.gap));
        page.follow(&mut second);
        assert_eq!((page.is_pair, page.width), (false, 0.342));
        assert_eq!(second.problem(), None);
        assert!(second.text().contains("Undo all"), "{second:?}");
    }

    #[test]
    fn what_follows_from_a_change_is_told_apart() {
        let mut page = Page {
            is_pair: true,
            ..Page::new()
        };
        let mut found = proposal(&[("W", "0.5"), ("Find S", "")], &page);
        found.apply(None);
        page.follow(&mut found);
        assert_eq!(found.follows(), ["\"S\": 0.20 mm → 0.33 mm"]);
        assert_eq!(found.text(), "The user applied the proposal");
        let back = changes(&[("S", "0.2")]);
        assert_eq!(
            found.is_put_back_by(&back, &page.seen().page),
            None,
            "a search has no other way back"
        );

        // As if the gap came with the width
        found.changes.pop();
        let why = found.is_put_back_by(&back, &page.seen().page).unwrap();
        assert!(
            why.starts_with("\"S\" changed because you set \"W\""),
            "{why}"
        );
        for other in [&[("S", "0.3")][..], &[("S", "0.2"), ("W", "0.4")]] {
            assert_eq!(
                found.is_put_back_by(&changes(other), &page.seen().page),
                None
            );
        }
        page.gap = 0.6;
        assert_eq!(
            found.is_put_back_by(&back, &page.seen().page),
            None,
            "the user changed it since"
        );

        let mut moved = proposal(&[("S", "0.4"), ("Find S", "")], &page);
        moved.apply(None);
        page.follow(&mut moved);
        assert!(moved.follows().is_empty(), "{moved:?}");
        let text = moved.text();
        assert!(
            text.contains("\"S\" didn't stay at 0.4") && text.contains("now 0.33 mm"),
            "{text}"
        );
    }

    #[test]
    fn stop_ends_it_after_the_change_that_it_is_at() {
        let mut page = Page::new();
        let mut stopped = proposal(&[("Kind", "pair"), ("W", "0.5"), ("S", "0.4")], &page);
        stopped.apply_by_itself();
        while !page.is_open {
            if let Some(act) = stopped.follow(&page.seen(), page.now_s) {
                page.act(act);
            }
        }
        stopped.halt();
        page.follow(&mut stopped);
        assert_eq!(
            (page.is_pair, page.is_open, page.width),
            (true, false, 0.342)
        );
        assert!(
            stopped.text().contains("the user pressed Stop"),
            "{stopped:?}"
        );
        stopped.undo();
        page.follow(&mut stopped);
        assert!(!page.is_pair);
    }

    #[test]
    fn a_solver_still_needs_the_user() {
        let mut page = Page {
            is_pair: true,
            ..Page::new()
        };
        assert!(proposal(&[("W", "0.5"), ("Run 3D", "")], &page).needs_user(&page.seen()));
        assert!(!proposal(&[("W", "0.5"), ("Find S", "")], &page).needs_user(&page.seen()));
        // Even if it got past the check, as when a change before brings the button
        let mut sneaky = proposal(&[("W", "0.5"), ("Run 3D", "")], &page);
        sneaky.apply_by_itself();
        page.follow(&mut sneaky);
        assert_eq!(page.state, SolverState::NotStarted);
        let problem = sneaky.problem().unwrap();
        assert!(problem.contains("only the user presses"), "{problem}");
    }

    #[test]
    fn a_page_that_keeps_nothing_goes_back_through_its_controls() {
        let mut page = Page::new();
        let mut proposal = proposal(&[("Kind", "pair"), ("W", "0.5"), ("S", "0.4")], &page);
        proposal.apply(None);
        page.follow(&mut proposal);
        assert!(page.is_pair && page.state == SolverState::NotStarted);
        // As if there were no copy
        page.copy = Some((page.width, page.is_pair, page.gap));
        proposal.undo();
        page.follow(&mut proposal);
        assert_eq!((page.is_pair, page.width, page.gap), (false, 0.342, 0.2));
        assert_eq!(proposal.problem(), None);
    }

    #[test]
    fn it_stops_at_a_change_that_doesnt_take_and_starts_no_solver() {
        for (all, why) in [
            (
                [("Kind", "pair"), ("S", "0.12"), ("W", "0.5")],
                "\"S\" stays at 0.15 mm",
            ),
            (
                [("Kind", "pair"), ("T", "1"), ("W", "0.5")],
                "\"T\" isn't there or is disabled",
            ),
            (
                [("Kind", "both"), ("S", "1"), ("W", "0.5")],
                "has no \"both\". It has: \"single\", \"pair\"",
            ),
        ] {
            let mut page = Page::new();
            let mut proposal = proposal(&all, &page);
            proposal.apply(Some(RUN));
            page.follow(&mut proposal);
            assert!(proposal.problem().unwrap().contains(why), "{proposal:?}");
            assert!(page.width == 0.342 && page.state == SolverState::NotStarted && !page.is_open);
            proposal.undo();
            page.follow(&mut proposal);
            assert!(!page.is_pair && page.gap == 0.2);
        }
    }

    #[test]
    fn what_cant_work_is_refused() {
        let page = Page::new().seen();
        for (all, why) in [
            (&[("S", "0.3")][..], "no control \"S\""),
            (&[("W", "0.3"), ("S", "0.3")], "no control \"S\""),
            (&[("W", "9")], "goes from 0.1 to 5, so it can't be 9"),
            (&[("W", "12 mil")], "is in mm"),
            (&[("W", "wide")], "needs a number"),
            (&[("W", "")], "needs a `value`"),
            (&[("Run 3D", "")], "only the user starts a solver"),
            (&[("Run 3D", "on")], "is a button"),
            (
                &[("W", "0.34"), ("Kind", "single")],
                "has all of these values already",
            ),
        ] {
            let refused = check(&changes(all), &page, true).unwrap_err();
            assert!(refused.contains(why), "{all:?}: {refused}");
        }
        let pair = Page {
            is_pair: true,
            ..Page::new()
        }
        .seen();
        check(&changes(&[("W", "0.5"), ("Find S", "")]), &pair, true).unwrap();
        let refused = check(&changes(&[("Find S", ""), ("W", "0.5")]), &pair, true).unwrap_err();
        assert!(refused.contains("End with it"), "{refused}");
        let refused = check(&changes(&[("Find S", "")]), &pair, false).unwrap_err();
        assert!(refused.contains("Undo couldn't take back"), "{refused}");
    }
}
