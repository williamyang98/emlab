# Help from an Assistant

How somebody new to the desktop app can ask their own AI model "how do I use this?", and get an answer about what is on
their screen.

## In short

1. The user starts the app with `--assistant`, and connects their model to it once, over
   [MCP](https://modelcontextprotocol.io). It can be a local model.
2. The model gets **nine tools**. With them it reads the page and its plots, leads the user through steps, suggests values, and
   hears what the user and the solvers do.
3. **The user stays in charge.** The model can open a tab, but a value only changes when
   [the user presses Apply](#values-that-the-user-applies), or has
   [allowed it to go on without asking](#without-asking). Only the user starts a long run.
4. **A page doesn't describe itself a second time for the model.** The tools read what egui collects for screen readers
   (AccessKit): the name, value and help text of each control. So a new page works with the assistant if its controls have
   [good names and help texts](#what-a-page-has-to-do).

For example, somebody has the Transmission Line page open and asks "How do I get 50 ohm?":

| The model | What it gets, or what happens |
| --- | --- |
| `look()` | The Transmission Line page. `Z0 target` is 50 Ω, and `Z0` in 2D is 61.3 |
| `look("Find W")` | The help text of that button: it looks for the width that gives the target |
| `guide([{control: "Find W", …}])` | The app draws a ring around the button, and a card says what to do. The user presses it |
| Answers | "Your line was at 61 Ω. It is at 50 Ω now, with a width of 0.34 mm." |

What it doesn't do yet is in [To Do](../todo/assistant).

### What it is not for

| To | Use |
| --- | --- |
| Calculate, sweep, optimise or automate | [`em_lab`](../python/), the scripting layer. A model writes Python with it |
| Test a page | `egui_kittest`, see [Testing](../guide/testing#egui-kittest-ui-tests) |
| Let a coding agent click through the app while working on it | [`egui_mcp`](https://github.com/rerun-io/egui_crates/tree/main/crates/egui_mcp), from the makers of egui. It needs eframe's `inspection` feature, which releases should not have |

## Connecting a model

The user starts the app with `workbench_app --assistant`. Without that, it listens to nothing. `--help` says what a
model can see and do, and how to connect one. For Claude Code:

```bash
claude mcp add impedance-lab -- "C:\Tools\impedance-lab\workbench_app.exe" mcp
```

For programs with an `mcp.json`, such as LM Studio, which runs local models:

```json
{ "mcpServers": { "impedance-lab": { "command": "C:\\Tools\\impedance-lab\\workbench_app.exe", "args": ["mcp"] } } }
```

Nothing else has to be installed, as the server is the app's own program.

What the model reads goes to where it runs. If that is in the cloud, so do the names of the user's boards and nets.

## The tools

There are few, with short answers, as small models get lost in many tools and long texts.

| Tool | Answer |
| --- | --- |
| `look(about?)` | The page and tab that are open, and an [outline](#the-outline) of what is on them. With `about`, only the rows with these words, with their help texts and what is in their lists |
| `point_at(control)` | Scrolls to the control and draws a ring around it for some seconds |
| `guide(steps)` | Leads the user through [some steps](#one-step-after-the-other), each with a ring and a card |
| `propose(changes, say?)` | Suggests [new values](#values-that-the-user-applies), which the user applies or not |
| `wait_for(solver?, seconds?)` | Waits until that solver is finished. Without one, until the user has [changed something](#what-the-user-and-the-solvers-do) |
| `open_tab(name)` | Opens a page or a tab, and nothing else. Phased Array 3D starts to simulate when it opens, as it does for a person |
| `read_plot(name?, curve?, from?, to?)` | What a [plot](#the-plots) on the page shows, in numbers. With a curve, some of its points |
| `export_plot(name?)` | Saves [plots](#the-plots) as JSON for a script, and answers with the paths |
| `screenshot()` | A picture of the window, for models that can see |

- **A tool is described where it is written**: one table in `app_assistant/src/tools.rs` has its name, help, inputs and code.
- **An error says what to do next**, such as the names that are closest, the tab that the control is on, or how to start the app.
  Models repeat a call that only says "not found".
- **The server introduces itself** in `mcp.rs` with a few sentences: what the app is, to look before answering, and when to
  use `guide`, `propose` and `em_lab`. The list of pages in it comes from the app (`PageId::about`).

## The outline

`look` turns the AccessKit tree into text, a row of the screen per line. From the Transmission Line page:

```text
Impedance | 2D only
field "Z0 target" = 50.0 Ω
field "Loss at" = 10.0 GHz
2D | 3D
Z0 (Ω) | 50.16 | —
Cells of 0.025 mm | button "Run 3D"

Traces | list "Size unit" = mm
Layer | Width W (mm) | Top W0 (mm) | Angle θ (°)
L1 | Signal | field "W on L1" = 0.34 | button "Find W" | field "Top width on L1" = 0.315 | field "Angle on L1" = 70.0
checkbox "Copper loss" on | Roughness | Rz | field "Roughness, traces" = 0 µm
```

The tree isn't enough as it is:

- **Rows are put together by position.** What is laid out from the right is also in the tree from the right. A model would
  read `—`, `50.16`, `Z0 (Ω)`, and take the 2D result for the 3D one.
- **Controls stand under the title of their panel.** Both meshers have a "Fine cell".
- **Names are in quotes**, so that nobody takes `(open)` or `on` for part of one.
- **A label that only names a control is left out**, as the control has the same name. So are the letters of the icon font.
- **A control without a name is shown as such**, as the user sees it too.
- **Help texts are left out** unless `about` asks for them. On some pages they are more than half of the text.

The size matters for local models, which often have little room. In December 2026, the pages had 1,800 (PCB Import) to 5,900
characters (Via) as they open, which is less than 2,000 tokens.

**Views that are only drawn say what they show**, in one line that `about` brings up. For the workbench of a via:

> Cross-section: 5.758 × 3.480 mm, with 141 × 158 cells. Solved for Via (+1 V). Layers: Electric Field Vectors, Voltage V (V)
> from 0.0000 to 1.0000, Mesh, Analytical Geometry

The outline can't tell where something is in such a view.

### What is in a closed list

egui only draws the entries of a list while it is open, so nobody knows them before that. The assistant opens the list for
itself, and the user doesn't see it. egui can throw away what it has drawn and draw the frame again (`request_discard`), so
one frame has three passes:

1. The list opens. egui doesn't show it yet, as it only measures how large it will be.
2. Now the entries have names, which are kept. The list closes again.
3. The frame that the user sees, without the list.

This is in `lists.rs` and works for every `egui::ComboBox`. The grid of setups isn't one, but opens a list with their names if
egui is asked to. While the user has a list open, no other is read, as egui only has one open at a time.

`propose` and `guide` refuse an entry that isn't in the list before the user sees anything. If a change before it could bring
other entries, that is only known once it was applied.

## The plots

A model is bad at working things out from hundreds of numbers, and at matching two long lists. So `read_plot` answers with what
sums the plot up:

```text
TDR
2.5D: 2D cuts, joined to a circuit, ports of 50 Ω
Drill: through-hole · L0 → L6
x: Round-trip time (ps), in view from -78 to 322
y: Z (Ω), in view from 44 to 72

Lines
Line    Axis  At
Target  y     50

Sections
Curve  Section           x from  to     Lowest y  Mean y  Highest y  Std
2.5D   Entry transition  77.3    80.8   45.2      45.3    45.5       0.09
2.5D   Via core          80.8    103.2  45.3      51.0    55.7       3.83
```

- **Points only on request.** With a curve and a range, the answer is a table of about 50 points. It keeps the highest and
  lowest of each stretch, so that no spike is lost.
- **For Python, a file.** Numbers that go through the model are slow, and it can get digits wrong. So `export_plot` saves a
  JSON file with everything, in `.impedance-lab/plots` in the home folder. A script reads it in
  [a few lines](../python/viewing#from-a-plot-of-the-app), without `em_lab`. That needs a model that can run Python on the same
  computer.
- **A plot that is different gets a file of its own**, so that a script can compare two designs. Each file says which design it
  is of.

`PlotExport` in `engine/sim_report/src/export.rs` has all three: `to_summary_text`, `points_text` and `to_json`. The button in
the corner of each plot copies the same data for people.

## What the user and the solvers do

A model only hears something when a tool answers. So this is what it can count on, and how it finds out.

**The state, not a list of events.** An event that nobody listened to is lost, but the state can always be read. `wait_for`
answers at once if what it waits for is already so, and otherwise as soon as it is.

**The app remembers what the model saw last**, and compares with that. So the model has no number to keep and hand back,
which small models get wrong. A change that was undone in between isn't told.

### Solvers

Each solver of the open page is in one of these states, which are at the end of most answers:

| State | Says |
| --- | --- |
| **not started** | It has no results. 3D only runs when the user starts it |
| **running**, or **paused** | How far it is, and if it is for another design than the one on the page |
| **done** | The results are of the design on the page |
| **outdated** | The results are of a design before, and what was changed since |
| **failed** | Why |
| **can't run** | Why the design on the page isn't possible |

egui can't know about solvers, so the code that runs them reports them, with `report_solver` from
`engine/visualiser_ui/src/solver_report.rs`. `Following` and `Lazy3d` in `engine/design_runs` do that for every page that uses
them, such as Transmission Line and Via. Other solvers report themselves where they are drawn:

| Page | Solver | Done means |
| --- | --- | --- |
| Via | Optimiser | It has found its best design |
| Phased Array 3D | 3D | The pattern has settled |
| PCB Import | Impedance | The profile is of the chosen trace, with the settings and the stackup of now |
| Tests | Tests, or 2D and 3D on their own tabs | They have run. If they passed is in the table |

"Build & Mesh" of PCB Import doesn't report, as the app stands still until the mesh is there.

A report also says whether the solver is quick, and what starts it: each change, or a button. The model hears that in the same
line, so no page or help text has to say it:

```text
Solvers
  2D: done (runs by itself after each change)
  3D: not started (only the user starts it, with "Run 3D")
```

Quick ones are waited for after each change.

### What the user did

`wait_for` without a solver ends when the value of a control, the open tab or the state of a solver is different from what
the model saw last. The answer has each change from and to, such as `"Z0 target": 50.0 Ω → 90.0 Ω`, and the rows of the page that
are different now, which includes the results. It compares two [outlines](#the-outline), so a page needs nothing for it.

- **Only what is finished.** Nothing is told while a mouse button is down or a value was changed in the last second. So a drag
  is one change, and the results fit it.
- **The result, not the click.** "3D: running" also holds if it was started in another way. A run that gives the same results as
  before is told too.
- **Only the open page**, nothing outside of the window, and nothing is written down.

### It always answers in time

Programs give up on a tool that takes too long, often after a minute. So `wait_for`, `guide` and `propose` answer "Not yet" after
30 seconds, with the state as it is, and the model calls `wait_for` to go on. Once it has ended its turn, it hears nothing until
the user writes again.

## One step after the other

With `guide`, the model sends all steps at once, and the app leads the user through them. Each has a ring around its
control, and a card at the bottom of the window with what to do. So nobody waits for the model between two steps.

| Part of a step | Means | The step is done when |
| --- | --- | --- |
| `control` | Its name as in `look` | It was changed or pressed, or the tab is open, if the step has no more than this |
| `say` | What the card tells the user | |
| `value` | What the control should be, such as `90` or `differential` | It has this value |
| `solver` | The solver that the step starts, such as `3D` | That is done. It doesn't matter who started it. A quick one also needs the press, as it was mostly done before |

- **What is already so is passed by.** So a guide can start in the middle of a design.
- **A wrong value is told at once, by the app.** The card says "Now 95.0 Ω" until it is 90. A number fits if it is the same with
  the digits that the field shows. One in another unit doesn't.
- **The card has Back, Skip and Stop.** After Back, a step waits for Next, as it is mostly done already. The guide never presses
  or changes anything.
- **Later steps can name what isn't there yet**, such as the fields that only a pair has. If it still isn't there when it is its
  turn, the model hears that once, after 3 seconds, with what the user changed. So it can send better steps.

The card isn't in what `look` shows, as the model wrote it. `look` says which step the user is at.

## Values that the user applies

With `propose`, the model sends the new values, and a card shows them beside those on the page. Nothing changes until the
user presses a button:

| Button | Does |
| --- | --- |
| Apply | Sets one control after the other, as the user would |
| Apply and run 3D | Presses "Run 3D" after that. It is there if the page has that button, and is "Apply and optimise" in the Optimiser |
| Dismiss | Closes the card |
| Undo | Brings back what was there before Apply, also what the user changed since |

- **It sets the controls themselves**, so their limits and units hold, and no page needs a list of its settings. A change
  can also press a button such as "Find S", but only on a page where Undo can take that back, and never one that starts a slow
  solver.
- **What can't work is refused before the user sees it**: a control that isn't there, a number out of its range or in another
  unit. A control may only be missing if a change before it can bring it, such as the choice of a pair.
- **If a change doesn't take, it stops there.** The card and the model hear which one, and Undo still takes back the rest.
- **Undo is exact.** Some values follow others until somebody edits them, such as the width of the top of a trace. To set the old
  number again would not make it follow again. So a page hands out a copy of its design, with `keep_state` in
  `engine/visualiser_ui/src/kept_state.rs`. What isn't in that goes back through its control.
- **There is one card**: a new proposal or guide takes the place of the one before, and its Undo with it.

`propose` answers when the user has decided and the quick solvers are done, with what is different then. Settings that changed
without being in the proposal are listed apart, as part of the same change:

```text
Changed since you last looked:
  "Antipad on L0": 1.10 → 1.30

Part of the same change, as the page works these out from what you set, or shows the same in another way. Leave them as they are:
  "Setup": 4-layer, through-hole → Custom design
  "Gap on L0": 0.25 → 0.35
```

If two changes of one proposal set the same thing, such as that antipad and that gap, it says which one didn't stay.
No page has to say what depends on what: the app compares the page before and after.

A proposal that only puts such a setting back is refused once, as that mostly undoes the change before. The model can send it
again if it means that.

### Without asking

The card has a checkbox, "Apply the next changes on this tab without asking". Once the user has applied a proposal with it, the
app applies the next ones by itself, with the same checks. A card says which tab the model may change, and has two buttons:

| Button | Does |
| --- | --- |
| Stop | The model asks again. If it is in the middle of a proposal, that ends after the control that it is at |
| Undo all | Brings back what was there before the first change since the user allowed it, and the model asks again |

- **Only the user can allow it**, as the card isn't in what the model sees. It ends with the app.
- **It ends when the user changes a value on that tab**, unless a guide asked for it. Otherwise both would work against each other.
  The next answer names what they changed, so that the model keeps it.
- **It only is for that tab.** On another one the card asks as before. To apply something there ends it, as there is one Undo.
- **It is only offered where Undo is exact**, so on pages with `keep_state`.
- **Some things still need a click**: to open a tab in a proposal, and to press a button that starts a solver, such as "Run 3D" or
  "Optimise". The model can lead the user to that button with `guide`.
- **What was applied is listed for 15 seconds**, so that the card doesn't cover the page for good.

## What a page has to do

This helps screen readers and tests as much as the assistant:

1. **Every input has a name**: `labelled_by` the label beside it, or else `accessible_name`. An icon alone has one in words, which
   says what it acts on: "Move L1 down".
2. **A setting has a help text that says what it does**, and what a larger or smaller value changes. `setting_row` in
   `engine/visualiser_ui/src/ui/settings.rs` asks for one, and gives the control its name too.
3. **What is drawn by hand has a name and says what it shows**, with `describe_view` in
   `engine/visualiser_ui/src/ui/describe.rs`.
4. **A solver reports its state**, see [above](#solvers).
5. **A page keeps its design** with one line, `keep_state`, at the start of its `ui`, so that
   [Undo](#values-that-the-user-applies) is exact. Transmission Line and Via do.
6. **A plot has its sections, helper lines and context** in its `PlotExport`.

`engine/workbench_app/tests/assistant.rs` opens every tab of the app. It fails if a control has no name, if two buttons or
checkboxes of a panel share one, or if a closed list can't be read. It only sees what shows with the first design. No test
checks the help texts.

## How it fits together

```text
 the user's model ── MCP over stdio ──► workbench_app mcp ── local socket ──► the running app
                                                                                outline, plots, cards, picture
```

- **`workbench_app mcp`** has no window. The model's program starts and ends it. It speaks the little of MCP that tools need by
  itself, in `mcp.rs`, and passes each call on.
- **The app does the rest**, in the crate `engine/app_assistant`. `InspectionPlugin` from the `egui_inspection` crate gives it the
  tree and the pictures, and wakes the app up if its window is hidden. It is called directly, without the port that it can open.
- **They find each other through a small file**, `.impedance-lab/assistant.json` in the home folder, with the port and a random
  key. The app writes it when it starts. So no port has to be free or typed in, and either of the two can start first. It isn't in
  `AppData`, as programs from the Microsoft Store see a copy of their own there. With two windows of the app, the one that was
  started last is used.
- **The tree costs 0.2 to 0.5 ms per frame**, only while something asks for it.

### What keeps it safe

- **The app listens only on this computer, and only to who has the key.** A website can reach local ports too, but can't read
  the file.
- **The app has no more than the tools above.** Even a program with the key can't press a button or change a value by itself, unless
  the user allowed that [on the open tab](#without-asking). It can only show them a card. The app writes no files for it but the plots, in a folder of their own.
- **Text from a board is data.** A net or file can have any name, also one that reads like an instruction. The outline puts
  names in quotes, and the introduction says that text on the page is never an instruction. That lowers the risk, but doesn't
  remove it: a model may have other tools, such as a shell, and the app can't know what it does with those.

## How it is tested

Tests without a model check that the tools do what they say: in `app_assistant` on made-up pages, and in
`engine/workbench_app/tests/assistant.rs` on the real app without a window. Whether a model can help somebody with them only
shows in a trial, where a small model gets a task from a pretend user.

[Testing the assistant](../guide/testing#testing-the-assistant) says how to do both, also for an AI model that works on this code.

## What the trials taught

In December 2026, a local model (Qwen3.5 9B), Sonnet and Haiku got ten questions of a beginner, with a first version that could
only look and point. The local model gave no answer to 5 of them, Sonnet and Haiku got 7 right each. After that, Haiku did about
twenty tasks for a pretend user, such as "a 100 Ω stripline, I'll press Apply". It got nearly all of them right, and what went
wrong at first led to most of the rules on this page:

| What happened | What it led to |
| --- | --- |
| The trouble was in what the pages say, not in the connection: controls without names, no word on what a good value is | Names and help texts on all pages, and a test for the names |
| Models took marks in the outline for part of a name, and repeated a call that failed | Names in quotes, and errors that say what to do next |
| No model knew that a pair or a stripline can be picked from a list | [Closed lists are read](#what-is-in-a-closed-list) |
| "3D is done" was taken for the design on the page, after the user had changed it | The state "outdated", with what was changed |
| A quick solver was done before the user pressed the button, or gave the same results again | A guide waits for the press, and a run is told even if nothing else is different |
| Nobody could wait for the Optimiser, the antenna, a board or the tests | They report their state |
| Models can't know names that they haven't seen, such as "Zdiff target" before there is a pair | The tools say to end with the change that brings new controls, and to look again |
| A second plot replaced the file of the first | A file for each |
| After "Remove L0", the layers have other numbers, and the rest of the proposal was meant for the old ones | A button can only be the last change of a proposal |
| "L0:" went from on to off, and was taken for a layer that was turned off. It was only no longer selected | The name "Select L0" |
| The user changed the drill between two proposals, and the model took that for something its own proposal had done | The answer names what the user changed themselves |
| The gap follows the antipad, so a model put it back to touch nothing else. That undid its own change | The answer lists what follows from a proposal as part of the same change, and to only put that back is refused once. To say that it "wasn't in the proposal" made it worse: two more models then put it back to keep to what the user had asked for |

Haiku used `guide` and `propose` by itself, asked how to go on when the user pressed Stop or Dismiss, and noticed an Undo. It also
said so when a page doesn't have what the user asked for.

## Why not something else

| Instead | Why not |
| --- | --- |
| **`egui_mcp` as it is** | Made for developers: it has to be installed on its own, and can press everything. It also leaves out the help texts, which are what a beginner needs |
| **The app as an MCP server over HTTP** | Without the second process, but Claude Desktop only starts local servers as programs, and a model's program that starts before the app finds nothing. Worth adding if somebody needs it: Open WebUI only takes HTTP |
| **A crate for MCP, such as `rmcp`** | Tools only need four kinds of messages, which `mcp.rs` answers by itself |
| **A chat inside the app** | It would need keys, a choice of models and a chat window. The user already has all three |
| **Tools that press and type by themselves** | Beginners learn less, and a small model makes mistakes. [`propose`](#values-that-the-user-applies) leaves the last word to the user, who can let it go on for one tab |
| **Written guides for the model** | Names, help texts and `guide` were enough for Haiku. They would be one more text to keep true |
