//! What a model can call: the name, help and inputs of each tool.
//!
//! @design(assistant#using-it)

use egui_inspection::EncodedPng;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::{assistant::Assistant, guide::Step, proposal::Change};

/// What a tool says. An error is for the model too, and says what to do next.
pub enum Answer {
    Text(String),
    Picture(EncodedPng),
}

pub(crate) type Result<T> = std::result::Result<T, String>;

/// A tool, with all that is known of it: what the model is told, and what it does.
pub struct Tool {
    pub name: &'static str,
    pub help: &'static str,
    pub inputs: &'static [Input],
    /// Whether everything is the same afterwards, in the app and on the disk. A ring that goes away by itself doesn't count.
    pub is_read_only: bool,
    pub(crate) run: fn(&Assistant, &Inputs) -> Result<Answer>,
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
pub(crate) struct Inputs<'a>(pub &'a Value);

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

    pub fn has(&self, input: &Input) -> bool {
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
            "Only the rows with these words, but with what each control in them does, and what there is to choose from \
             in a list",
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
               that, so leave \"Run 3D\" out. A button such as \"Find W\" can only come last. If a change adds or \
               renames controls, such as \"differential\" or another \"Setup\", end with it, look, and send the rest \
               after that. It answers when the user has decided and the quick solvers are done, with what is \
               different then. If it answers \"Not yet\", call `wait_for`. \
               The user can let you apply the next ones without asking, which the answer then says.",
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
        help: "Saves plots of the page as JSON files with all of their points, and tells you the paths. \
               Files from before stay. For when you want to work with the numbers in a script, instead of reading \
               them here.",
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
