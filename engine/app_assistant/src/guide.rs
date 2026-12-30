//! Leads the user through steps that the model wrote. What a step waits for, without drawing anything. See "One step
//! after the other" in the design page.

use egui::accesskit::{NodeId, Role};
use serde::Deserialize;
use serde_json::{Value, json};
use visualiser_ui::solver_report::SolverState;

use crate::{outline::Item, seen::Seen};

/// A value that changed less than this ago may still be typed.
const VALUE_SETTLED_S: f64 = 0.6;
/// If a step says no value, any could be the last.
const CHANGE_SETTLED_S: f64 = 1.2;
/// After this, the model hears that a step can't go on.
const TROUBLE_AFTER_S: f64 = 3.0;

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Step {
    pub control: String,
    pub say: String,
    /// Models also write a number or `true` here.
    #[serde(default, deserialize_with = "any_text")]
    pub value: Option<String>,
    #[serde(default)]
    pub solver: Option<String>,
}

impl Step {
    /// A list of steps as a model is told about it.
    pub fn schema() -> Value {
        let text = |help: &str| json!({"type": "string", "description": help});
        json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "control": text("The name of the control to change or press, as in `look`"),
                    "say": text("What to do and why, for the user, in a sentence or two"),
                    "value": text(
                        "What the control should be, such as \"90\" or \"differential\", as the page writes it. The \
                         step is done when it is. Leave it out for a button or a tab",
                    ),
                    "solver": text(
                        "Only if the step starts a solver: its name, such as \"3D\". The step is done when the solver \
                         is",
                    ),
                },
                "required": ["control", "say"],
            },
        })
    }
}

fn any_text<'de, D: serde::Deserializer<'de>>(value: D) -> Result<Option<String>, D::Error> {
    Ok(match Value::deserialize(value)? {
        Value::Null => None,
        Value::String(text) => Some(text).filter(|text| !text.trim().is_empty()),
        Value::Bool(is_on) => Some(if is_on { "on" } else { "off" }.to_owned()),
        other => Some(other.to_string()),
    })
}

/// What the user does in this moment.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hands {
    pub is_mouse_down: bool,
    /// The control of the step was clicked since the last time.
    pub has_pressed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Done,
    Stopped,
}

/// What is known of the step that the user is at.
#[derive(Clone, Debug, Default)]
struct Progress {
    /// The control, once it was found: its role and exact name.
    control: Option<(Role, String)>,
    node: Option<NodeId>,
    /// What the control was set to first, and what it is now, and since when.
    first: Option<String>,
    now: Option<(String, f64)>,
    was_pressed: bool,
    was_running: bool,
    /// The user went back to it, so it only ends when they say so.
    is_held: bool,
    is_met: bool,
    /// Since when it can't go on. The note says why.
    trouble_since_s: Option<f64>,
    /// How far it is.
    note: String,
}

#[derive(Clone, Debug)]
pub struct Guide {
    steps: Vec<Step>,
    at: usize,
    progress: Progress,
    skipped: Vec<usize>,
    end: Option<(End, f64)>,
}

impl Guide {
    pub fn new(steps: Vec<Step>) -> Self {
        Self {
            steps,
            at: 0,
            progress: Progress::default(),
            skipped: Vec::new(),
            end: None,
        }
    }

    /// The step that the user is at, its number from 1, and how many there are.
    pub fn step(&self) -> (&Step, usize, usize) {
        (&self.steps[self.at], self.at + 1, self.steps.len())
    }

    /// How it ended, and when.
    pub fn end(&self) -> Option<(End, f64)> {
        self.end
    }

    /// The control of the step, if it is on the page.
    pub fn node(&self) -> Option<NodeId> {
        self.progress.node
    }

    /// How far the step is. Can be empty.
    pub fn note(&self) -> &str {
        &self.progress.note
    }

    pub fn is_met(&self) -> bool {
        self.progress.is_met
    }

    /// Why the step can't go on, if that didn't pass by itself.
    pub fn trouble(&self, now_s: f64) -> Option<&str> {
        let since_s = self.progress.trouble_since_s?;
        (now_s - since_s >= TROUBLE_AFTER_S).then_some(self.note())
    }

    /// Whether the user changed the control, but not to what it should be.
    pub fn is_wrong(&self) -> bool {
        let progress = &self.progress;
        let now = progress.now.as_ref().map(|(now, _)| now);
        self.step().0.value.is_some() && !progress.is_met && now != progress.first.as_ref()
    }

    /// Whether the step waits for its solver, which is at work.
    pub fn is_running(&self) -> bool {
        self.progress.was_running && self.progress.trouble_since_s.is_none()
    }

    /// To the next step, also if this one isn't done.
    pub fn next(&mut self, now_s: f64) {
        if self.end.is_some() {
            return;
        }
        if !self.progress.is_met {
            self.skipped.push(self.at);
        }
        self.progress = Progress::default();
        if self.at + 1 == self.steps.len() {
            self.end = Some((End::Done, now_s));
        } else {
            self.at += 1;
        }
    }

    /// To the step before, which then stays until the user says so.
    pub fn back(&mut self) {
        if self.at == 0 || self.end.is_some() {
            return;
        }
        self.at -= 1;
        self.skipped.retain(|&step| step != self.at);
        self.progress = Progress {
            is_held: true,
            ..Progress::default()
        };
    }

    pub fn stop(&mut self, now_s: f64) {
        self.end.get_or_insert((End::Stopped, now_s));
    }

    /// Looks at the page, and goes on as far as the steps are done.
    pub fn follow(&mut self, page: &Seen, mut hands: Hands, now_s: f64) {
        while self.end.is_none() {
            self.look(page, hands, now_s);
            if !self.progress.is_met || self.progress.is_held {
                return;
            }
            self.next(now_s);
            // The click was for the step before
            hands.has_pressed = false;
        }
    }

    fn look(&mut self, page: &Seen, hands: Hands, now_s: f64) {
        let step = &self.steps[self.at];
        let progress = &mut self.progress;
        let mut is_in_trouble = false;

        let item = match &progress.control {
            Some((role, name)) => {
                // While a number is typed, egui gives the field another role
                let is_same = |item: &&Item| Some(item.id) == progress.node && item.name == *name;
                let is_like = |item: &&Item| (item.role, &item.name) == (*role, name);
                let items = &page.page.items;
                items
                    .iter()
                    .find(is_same)
                    .or_else(|| items.iter().find(is_like))
            }
            None => page.page.control(&step.control),
        };
        progress.node = item.map(|item| item.id);
        if let Some(item) = item {
            progress.control = Some((item.role, item.name.clone()));
            let set = set_to(item);
            progress.first.get_or_insert_with(|| set.clone());
            if progress.now.as_ref().is_none_or(|(old, _)| *old != set) {
                progress.now = Some((set, now_s));
            }
            // A click into a field or on a list isn't a change yet
            let is_field = matches!(
                item.role,
                Role::SpinButton | Role::TextInput | Role::ComboBox | Role::Slider
            );
            progress.was_pressed |= hands.has_pressed && !item.is_disabled && !is_field;
        }
        let settled_for = |seconds: f64| {
            let since_s = progress.now.as_ref().map(|(_, since_s)| now_s - since_s);
            !hands.is_mouse_down && since_s.is_some_and(|since_s| since_s >= seconds)
        };

        progress.note.clear();
        let is_control_met = match (&step.value, item) {
            (Some(value), Some(item)) => {
                let shown = set_to(item);
                let is_it = is_value(value, &shown);
                if !is_it {
                    progress.note = format!("Now {shown}");
                }
                // Without a change there is nothing to wait for
                is_it && (progress.first.as_ref() == Some(&shown) || settled_for(VALUE_SETTLED_S))
            }
            (Some(_), None) => false,
            (None, Some(item)) if item.role == Role::Tab => item.is_on == Some(true),
            (None, _) => {
                let is_changed =
                    progress.now.as_ref().map(|(now, _)| now) != progress.first.as_ref();
                // A button can be gone or have another name after a click
                progress.was_pressed || (is_changed && settled_for(CHANGE_SETTLED_S))
            }
        };
        progress.is_met = match &step.solver {
            None => is_control_met,
            Some(name) => match page.solver(name) {
                None => {
                    progress.note = format!("The page that is open has no solver \"{name}\"");
                    is_in_trouble = true;
                    false
                }
                Some(solver) => {
                    let state = &solver.state;
                    progress.note = format!("{}: {}", solver.name, state.text());
                    // A state from before the step is what the step is there to change
                    let has_ended = progress.was_running && !state.is_running();
                    is_in_trouble = match state {
                        SolverState::Done | SolverState::Running { .. } => false,
                        SolverState::Impossible(_) => true,
                        SolverState::Failed(_) => has_ended || progress.was_pressed,
                        SolverState::NotStarted | SolverState::Outdated(_) => has_ended,
                    };
                    if has_ended && matches!(state, SolverState::NotStarted) {
                        progress.note = format!("{} was stopped before it was done", solver.name);
                    }
                    progress.was_running |= state.is_running();
                    state.is_done() && (step.value.is_none() || is_control_met)
                }
            },
        };
        // While its solver runs, the button that starts it has another name
        let is_running = progress.was_running && !is_in_trouble;
        if item.is_none() && !progress.is_met && !is_running && !is_in_trouble {
            progress.note = format!("\"{}\" isn't on the page that is open", step.control);
            is_in_trouble = true;
        }
        progress.trouble_since_s = is_in_trouble.then(|| progress.trouble_since_s.unwrap_or(now_s));
    }

    /// Where the user is, for the model.
    pub fn text(&self) -> String {
        let (step, number, count) = self.step();
        let skipped = self
            .skipped
            .iter()
            .map(|&i| format!("{} (\"{}\")", i + 1, self.steps[i].control));
        let skipped = match skipped.collect::<Vec<_>>().join(", ") {
            none if none.is_empty() => String::new(),
            some => format!(". They skipped step {some}"),
        };
        let place = format!("step {number} of {count}, \"{}\"", step.control);
        match self.end {
            Some((End::Done, _)) => {
                let steps = if count == 1 { "step" } else { "steps" };
                format!("The user is through the guide with {count} {steps}{skipped}")
            }
            Some((End::Stopped, _)) => format!("The user stopped the guide at {place}{skipped}"),
            None => {
                let wanted = step
                    .value
                    .as_ref()
                    .map(|value| format!(", which should be {value}"));
                let note = match self.note() {
                    "" => String::new(),
                    note => format!(". {note}"),
                };
                format!(
                    "The user is at {place}{}{note}{skipped}",
                    wanted.unwrap_or_default()
                )
            }
        }
    }
}

/// What a control is set to.
fn set_to(item: &Item) -> String {
    match item.is_on {
        Some(true) => "on".to_owned(),
        Some(false) => "off".to_owned(),
        None => item.value.clone(),
    }
}

/// Whether a control that shows `shown` has the value that a step asks for.
fn is_value(wanted: &str, shown: &str) -> bool {
    let (wanted, shown) = (wanted.trim(), shown.trim());
    if wanted.eq_ignore_ascii_case(shown) {
        return true;
    }
    let (Some(("", wanted, wanted_unit)), Some((_, shown, shown_unit))) =
        (split_number(wanted), split_number(shown))
    else {
        return false;
    };
    let same_unit = wanted_unit.is_empty()
        || shown_unit.is_empty()
        || wanted_unit.eq_ignore_ascii_case(shown_unit);
    // A field with 0.33 can be of 0.328
    let digits = shown.split_once('.').map_or(0, |(_, digits)| digits.len());
    let half_a_digit = 0.5001 * 0.1_f64.powi(digits as i32);
    let (Ok(wanted), Ok(shown)) = (wanted.parse::<f64>(), shown.parse::<f64>()) else {
        return false;
    };
    same_unit && (wanted - shown).abs() <= half_a_digit
}

/// What is before the first number in `text`, the number, and what is after it.
fn split_number(text: &str) -> Option<(&str, &str, &str)> {
    let start = text.find(|c: char| c.is_ascii_digit())?;
    let start = if text[..start].ends_with('-') {
        start - 1
    } else {
        start
    };
    let is_part = |c: char| c.is_ascii_digit() || c == '.';
    let end = text[start + 1..]
        .find(|c| !is_part(c))
        .map_or(text.len(), |i| start + 1 + i);
    Some((text[..start].trim(), &text[start..end], text[end..].trim()))
}

#[cfg(test)]
mod tests {
    use egui::Rect;
    use visualiser_ui::solver_report::{SolverReport, SolverState};

    use super::*;
    use crate::outline::Outline;

    fn item(role: Role, name: &str, value: &str, is_on: Option<bool>) -> Item {
        let id = NodeId(name.bytes().map(u64::from).sum());
        Item {
            id,
            role,
            name: name.to_owned(),
            value: value.to_owned(),
            help: String::new(),
            rect: Rect::ZERO,
            is_disabled: false,
            is_on,
            panel: 0,
        }
    }

    fn page(items: Vec<Item>) -> Seen {
        Seen {
            page: Outline { items },
            ..Seen::default()
        }
    }

    fn target(value: &str) -> Seen {
        page(vec![item(Role::SpinButton, "Z0 target", value, None)])
    }

    fn step(control: &str, value: Option<&str>) -> Step {
        Step {
            control: control.to_owned(),
            value: value.map(str::to_owned),
            ..Step::default()
        }
    }

    fn at(guide: &Guide) -> usize {
        guide.step().1
    }

    const IDLE: Hands = Hands {
        is_mouse_down: false,
        has_pressed: false,
    };
    const PRESS: Hands = Hands {
        is_mouse_down: false,
        has_pressed: true,
    };

    #[test]
    fn values_are_compared_as_the_field_shows_them() {
        for (wanted, shown) in [
            ("90", "90.0 Ω"),
            ("90 Ω", "90.0 Ω"),
            ("0.328", "0.33 mm"),
            ("4.4", "εr 4.40"),
            ("-3", "-3.0 dB"),
            ("Differential", "differential"),
            ("on", "on"),
        ] {
            assert!(is_value(wanted, shown), "{wanted} is {shown}");
        }
        for (wanted, shown) in [
            ("90", "95.0 Ω"),
            ("90", "9 Ω"),
            ("8 mil", "8.0 mm"),
            ("3", "-3.0 dB"),
            ("differential", "single-ended"),
            ("L2", "2"),
        ] {
            assert!(!is_value(wanted, shown), "{wanted} isn't {shown}");
        }
    }

    #[test]
    fn a_wrong_value_stays_and_the_right_one_goes_on() {
        let mut guide = Guide::new(vec![
            step("Z0 target", Some("90")),
            step("Z0 target", Some("80")),
        ]);
        guide.follow(&target("50.0 Ω"), IDLE, 0.0);
        guide.follow(&target("95.0 Ω"), IDLE, 5.0);
        assert_eq!((at(&guide), guide.note()), (1, "Now 95.0 Ω"));
        assert!(
            guide.text().ends_with("which should be 90. Now 95.0 Ω"),
            "{}",
            guide.text()
        );
        // It could become 900, or the drag goes on
        guide.follow(&target("90.0 Ω"), IDLE, 6.0);
        assert_eq!(at(&guide), 1);
        let drag = Hands {
            is_mouse_down: true,
            ..IDLE
        };
        guide.follow(&target("90.0 Ω"), drag, 9.0);
        assert_eq!(at(&guide), 1);
        guide.follow(&target("90.0 Ω"), IDLE, 9.2);
        assert_eq!(at(&guide), 2);
    }

    #[test]
    fn what_is_already_so_is_passed_by_unless_the_user_goes_back() {
        let tab = item(Role::Tab, "Calculator", "", Some(true));
        let page = page(vec![tab, item(Role::SpinButton, "W", "0.3 mm", None)]);
        let steps = vec![
            step("Calculator", None),
            step("W", Some("0.3")),
            step("W", Some("0.5")),
        ];
        let mut guide = Guide::new(steps);
        guide.follow(&page, IDLE, 0.0);
        assert_eq!(at(&guide), 3);
        guide.back();
        guide.follow(&page, IDLE, 5.0);
        assert!(at(&guide) == 2 && guide.is_met(), "it waits for Next");
        guide.next(5.0);
        guide.next(5.0);
        assert_eq!(guide.end(), Some((End::Done, 5.0)));
        assert_eq!(
            guide.text(),
            "The user is through the guide with 3 steps. They skipped step 3 (\"W\")"
        );
    }

    #[test]
    fn a_button_is_done_when_it_is_pressed_even_if_it_goes_away() {
        let button = page(vec![item(Role::Button, "Find W", "", None)]);
        let mut guide = Guide::new(vec![step("Find W", None), step("Find W", None)]);
        guide.follow(&button, IDLE, 0.0);
        guide.follow(&button, IDLE, 60.0);
        assert_eq!(at(&guide), 1);
        guide.follow(&page(Vec::new()), PRESS, 61.0);
        assert_eq!(at(&guide), 1, "it isn't known if that was the button");
        guide.follow(&button, PRESS, 61.2);
        assert_eq!(at(&guide), 2, "one click is for one step");
        guide.stop(62.0);
        guide.follow(&button, PRESS, 63.0);
        assert_eq!(
            guide.text(),
            "The user stopped the guide at step 2 of 2, \"Find W\""
        );
    }

    #[test]
    fn a_solver_has_to_be_done() {
        let with = |button: &str, state: SolverState| Seen {
            solvers: vec![SolverReport {
                name: "3D",
                follows_design: false,
                state,
            }],
            ..page(vec![item(Role::Button, button, "", None)])
        };
        let run = Step {
            solver: Some("3d".to_owned()),
            ..step("Run 3D", None)
        };
        let running = || SolverState::Running {
            fraction: Some(0.4),
            is_paused: false,
            other: None,
        };
        let mut guide = Guide::new(vec![run]);
        guide.follow(&with("Run 3D", SolverState::NotStarted), IDLE, 0.0);
        guide.follow(&with("Cancel 3D", running()), PRESS, 1.0);
        guide.follow(&with("Cancel 3D", running()), IDLE, 60.0);
        assert_eq!(
            (guide.note(), guide.trouble(60.0)),
            ("3D: running, 40 %", None)
        );
        let mut cancelled = guide.clone();
        guide.follow(&with("Run 3D", SolverState::Done), IDLE, 61.0);
        assert!(guide.end().is_some());
        for now_s in [61.0, 65.0] {
            cancelled.follow(&with("Run 3D", SolverState::NotStarted), IDLE, now_s);
        }
        assert_eq!(
            cancelled.trouble(65.0),
            Some("3D was stopped before it was done")
        );
    }

    #[test]
    fn the_model_hears_of_a_control_that_isnt_there() {
        let mut guide = Guide::new(vec![step("S on L1", Some("0.2"))]);
        guide.follow(&target("50"), IDLE, 0.0);
        assert_eq!(guide.trouble(1.0), None, "it may still come");
        guide.follow(&target("50"), IDLE, 4.0);
        assert_eq!(
            guide.trouble(4.0),
            Some("\"S on L1\" isn't on the page that is open")
        );
        let pair = page(vec![item(Role::SpinButton, "S on L1", "0.3 mm", None)]);
        guide.follow(&pair, IDLE, 5.0);
        assert_eq!((guide.trouble(9.0), guide.note()), (None, "Now 0.3 mm"));
    }

    #[test]
    fn a_model_can_write_values_as_it_likes() {
        let steps = r#"[{"control": "A", "say": "a", "value": 90}, {"control": "B", "say": "b", "value": true},
                        {"control": "C", "say": "c", "value": ""}, {"control": "D", "say": "d"}]"#;
        let steps: Vec<Step> = serde_json::from_str(steps).unwrap();
        let values: Vec<_> = steps.iter().map(|step| step.value.as_deref()).collect();
        assert_eq!(values, [Some("90"), Some("on"), None, None]);
    }
}
