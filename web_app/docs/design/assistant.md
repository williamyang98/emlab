# Help from an Assistant

How somebody new to the desktop app can ask their own AI model "how do I use this?", and get an answer about what is on
their screen.

::: warning Proposed
A prototype in `engine/app_assistant` has all of the tools but `read_guide`, and answers with `workbench_app --assistant`,
which `--help` explains. It was made to [find out what gets in the way](#what-the-first-trial-showed). The Assistant window
and the written guides are still a plan.
:::

## In short

1. The user connects their model to the app once, over [MCP](https://modelcontextprotocol.io). It can be a local model.
2. The model gets **ten tools**: look at the page, read a guide, read a plot, save a plot for a script, point at a control,
   open a tab, lead the user through some steps, suggest values, wait for the user or a solver, take a picture.
3. **It explains and points. The user does the clicking.** No tool changes a design. The
   model can fill in values, but [the user applies them](#values-that-the-user-applies).
4. What it reads is what egui already collects for screen readers (AccessKit): the name, value and help text of each
   control. So a page needs no code for the assistant, only good names and help texts.

For example, somebody has the Transmission Line page open and asks "How do I get 50 ohm?":

| The model | What it gets, or what happens |
| --- | --- |
| `look()` | The Transmission Line page, Calculator tab. `Z0 target` is 50 Ω, and `Z0` in 2D is 61.3 |
| `read_guide("transmission-line")` | How to set the target, and that `Find W` looks for the width |
| `point_at("Find W")` | The app draws a ring around that button |
| Answers | "Your line is at 61 Ω. Press the button I marked, beside the width. It finds the width for 50 Ω." |

## What the first trial showed

In December 2026, three models got the same ten questions of a beginner, such as "How do I get a 90 ohm differential pair?" and
"Is my via any good?". They only had the tools.

| Model | Result |
| --- | --- |
| **Qwen3.5 9B**, local, with the first version of the outline | 5 of 10 without an answer. It called `point_at` with a name that wasn't found, over and over |
| **Sonnet**, with the outline changed as below | 7 good, two half (the differential pair and Excel), and one wrong (how to load a KiCad board) |
| **Haiku**, the same | 7 good, two half (the pair and Excel), and one without a result (the electric field) |

The local model wasn't tried again after the changes, so whether they are enough for it is open.

**The connection was the easy part.** An answer takes 6 ms, or 220 ms with the window minimised. The trouble is in what the
pages say.

### What the pages didn't say

All but the last have names and help texts now. No model has tried the pages again since.

| Found | What it led to |
| --- | --- |
| **What a list offers** isn't in the tree while it is closed, and the one with "single-ended" has no name either | No model could say how to get a differential pair. All guessed that the list has one |
| **What can be opened.** Nothing on PCB Import says that it takes a `.kicad_pcb` file | Sonnet told the user to export Gerber files first, which isn't needed |
| **What a good value is**, for the TDR, S11 and S21 of a via. "Core alone" has no help text | Models used rules of thumb of their own |
| **Where something is, if not on this page.** The Calculator doesn't mention that plots can be copied, or where the electric field is | Four searches for "export", "CSV" and the like. Haiku didn't find the field, which is in the 2.5D Workbench |
| **What a button does next.** Copy data doesn't say that it opens a menu, or that a spreadsheet takes the table | Both models said "press it and paste", which leaves out a step |
| **What a dash means** in the 3D column | Both worked it out from "2D only" and Run 3D |
| **Which one.** Four buttons are called "Remove layer". Those that are off are called "Cannot place two copper layers directly adjacent", which is the reason and not the name | `point_at` can only ring the first of them |
| **That a checkbox shows a layer.** The ones in the workbenches have no name | The outline left them out at first, so nobody could see if a layer is shown |
| **Where to start.** The app opens on Tests | The 9B model called it "a good starting point for basic calculations" |

### What was wrong with the tools

These are changed in the prototype. No model has tried the third and the fourth yet:

- **Marks such as `{Via}` and `(Run 3D)` were taken for part of the name.** The outline now says `tab "Via"` and `button "Run 3D"`,
  and names are found with or without marks and values.
- **An error that only says "not found" is repeated.** It now lists the names that are closest.
- **A control without a name was left out without a word.** It is shown as "without a name".
- **`about` found nothing with one word too many.** It now takes the rows with the most of the words.
- **`Settle` of `egui_inspection` can wait for ever** if the app is idle, as it doesn't ask for frames. `open_tab` asks for the
  tree a few times instead.

### What to keep in mind

- **The user and the model share one window.** Somebody used it during the first trial, and the model described another page
  than the one that it was asked about. The other way round, models open tabs to look around, which moves the page away from the user.
- **Whether a picture helps is still open.** Sonnet took two, but the script of the trial couldn't show them.
- **`about` was used a lot**, and is how models get at help texts. The Tests page is mostly twenty nearly equal rows.
- **Trials don't need a window.** The test `gpu_serve` in `engine/workbench_app/tests/assistant.rs` runs apps offscreen, so
  that several questions go at once and nobody clicks in between.
- **Screen readers got nothing from the desktop app**, as it was built without the `accesskit` feature of eframe. The assistant
  doesn't need it, but it is on now, also for agents of the operating system. It adds three crates and 0.4 MB to the 39 MB of
  the program. Making the tree takes 0.2 to 0.5 ms per frame, only while something asks for it. Windows then sees the names and
  roles of the controls, but with the letters of the icon font in them, which only the outline takes out.

## What it is not for

| To | Use |
| --- | --- |
| Calculate, sweep, optimise or automate | [`em_lab`](../python/), the scripting layer. A model writes Python with it |
| Test a page | `egui_kittest`, see [Testing](../guide/testing#egui-kittest-ui-tests) |
| Let a coding agent click through the app while working on it | [`egui_mcp`](https://github.com/rerun-io/egui_crates/tree/main/crates/egui_mcp), from the makers of egui. It needs eframe's `inspection` feature, which releases should not have |

The app has prebuilt tools for people. If a question is really a script, such as "try 40 widths", the guides tell the
model to say so and to use `em_lab`.

## Connecting a model

The header of the desktop app gets an **Assistant** button, which opens a window with:

- **A switch**, which is off at first. While it is off, the app listens to nothing, and collects nothing for it.
- **What to copy**, with the path of the program filled in. One is a command for Claude Code:

  ```bash
  claude mcp add impedance-lab -- "C:\Tools\impedance-lab\workbench_app.exe" mcp
  ```

  The other is for programs with an `mcp.json`, such as LM Studio, which runs local models:

  ```json
  { "mcpServers": { "impedance-lab": { "command": "C:\\Tools\\impedance-lab\\workbench_app.exe", "args": ["mcp"] } } }
  ```

- **What the model can see**: the text on the page, and pictures of the window if it asks for one. It goes to the model
  that the user chose. If that one runs in the cloud, so do the names of their boards and nets.
- **When it last asked for something**, so that the user can tell that it works.

Nothing else has to be installed: the server is the app's own program, started with `mcp`.

## The tools

There are only ten, with short answers, as small local models get lost in many tools and long texts.

| Tool | Answer |
| --- | --- |
| `look(about?)` | The page and tab that are open, and an outline of what is on them. With `about`, only the controls whose name or section matches, with their full help texts |
| `read_guide(topic?)` | A [guide](#the-guides). Without a topic, the list of them |
| `read_plot(name?, curve?, from?, to?)` | What a [plot](#the-plots) on the page shows, in numbers. With a curve, some of its points |
| `export_plot(name?)` | Saves [plots](#the-plots) as JSON for a script, and answers with the paths. Without a name, all on the page |
| `wait_for(solver?, seconds?)` | Waits until that solver is finished. Without one, until the user has changed something. See [the contract](#what-the-user-and-the-solvers-do) |
| `guide(steps)` | Leads the user through [some steps](#one-step-after-the-other), each with a ring and a card |
| `propose(changes, say?)` | Suggests [new values](#values-that-the-user-applies), which the user applies or not |
| `point_at(control)` | Scrolls to the control and draws a ring around it for some seconds. If several match, their names instead |
| `open_tab(name)` | Opens a page or a tab. It only takes tabs, so it can't press another button. Phased Array 3D starts to simulate when it opens, as it does for a person |
| `screenshot()` | A picture of the window, for models that can see. The only way to see what a 3D view looks like |

- **An error says what to do next.** "No control is called `Grading`. Did you mean `Grading ratio`, in 2D Mesher?"
- **If the app is closed or the switch is off**, every tool says so, and how to turn it on. `read_guide` still works, as the
  guides are part of the program.
- **The assistant names no page or control itself.** What it knows comes from the app: the tree, the plots, and what each page is for,
  which is also on its tab (`PageId::about`). So a new page needs no code or text for the assistant.
- **A tool is described where it is written**: one table in `app_assistant/src/tools.rs` has its name, help, inputs and code.
- **The server introduces itself** with a few sentences that every model gets: what the app is, to look before answering, to
  point rather than describe a place, and when to use `em_lab`.

## The outline

`look` turns the AccessKit tree into text. For the Transmission Line page:

```text
Page: Transmission Line. Tab: Calculator (others: Measurements, 2D Workbench, 3D Workbench, Profiler)

Traces
  Layer | Width W (mm) | Top W0 (mm) | Angle θ (°)
  L1 Signal | field "W on L1" = 0.34 | button "Find W" | field "Top width on L1" = 0.315 | field "Angle on L1" = 70.0
  checkbox "Copper loss" on | field "Roughness, traces" = 0 µm
Impedance
  field "Z0 target" = 50.0 Ω
  field "Loss at" = 10.0 GHz
  2D | 3D
  Z0 (Ω) | 50.16 | —
  button "Run 3D"
```

The tree isn't enough as it is. These rules come from reading that of each page, in December 2026:

- **Rows are put together by position.** Rows that are laid out from the right are also in the tree from the right. The one for
  the impedance is `—`, `50.16`, `Z0 (Ω)`, so a model would take the 2D result for the 3D one.
- **Controls stand under the title of their panel.** Both meshers have a "Fine cell".
- **A label that only names a control is left out**, as the control has the same name.
- **Icons are taken out of names.** They are letters of the icon font, which mean nothing to a model.
- **A control without a name is shown as such**, as it is there and the user sees it.
- **Help texts are left out** unless `about` asks for them. On the Transmission Line and Via pages they are more than half of the
  text.

The size matters for local models, which often have little room:

| Page, as it opens | Controls | With a help text | Outline | With help texts |
| --- | --- | --- | --- | --- |
| Transmission Line | 88 | 51 | 3 800 characters | 10 200 |
| Via | 150 | 83 | 6 800 | 17 900 |
| PCB Import | 40 | 11 | 1 800 | 2 400 |
| Phased Array 3D | 49 | 18 | 2 600 | 4 500 |
| Tests | 59 | 55 | 4 500 | 8 700 |

These are from before the rules above. At about 4 characters per token, even the Via page needs less than 2 000 tokens
without help texts.

**Views that are only drawn say what they show**, in one line that `about` brings up. For the workbench of a via:

> Cross-section: 5.758 × 3.480 mm, with 141 × 158 cells. Solved for Via (+1 V). Layers: Electric Field Vectors, Voltage V (V)
> from 0.0000 to 1.0000, Mesh, Analytical Geometry

**What the outline can't tell:** where something is in such a view. The guides have to cover that. Of a plot it only has the name,
for `read_plot`.

### What is in a closed list

egui only draws the entries of a list while it is open, so nobody knows them before that, not even egui. The assistant opens the list
for itself, and the user doesn't see it. egui can throw away what it has drawn and draw the frame again (`request_discard`), so one
frame has three passes:

1. The list opens. egui doesn't show it yet, as it only measures how large it will be.
2. Now the entries have names, which are kept. The list closes again.
3. The frame that the user sees, without the list.

This works for every `egui::ComboBox`, so a page has nothing to do for it. The grid of setups isn't one, but opens a list with
their names if egui is asked to. It is in `engine/app_assistant/src/lists.rs`. `look`
with `about` tells the entries of the lists that it finds. `propose` and `guide` refuse an entry that isn't there, before the user
sees anything. If a change before it could bring other entries, that is only known once it was applied.

While the user has a list open, no other is read, as egui only has one open at a time.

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

- **Points only on request.** With a curve and a range, the answer is a table of about 50 points. It keeps the highest and lowest
  of each stretch, so that no spike is lost.
- **For Python, a file.** Numbers that go through the model are slow, and it can get digits wrong. So `export_plot` saves a JSON
  file with everything, in `.impedance-lab/plots` in the home folder, and answers with its path. A script reads it in
  [a few lines](../python/viewing#from-a-plot-of-the-app), without `em_lab`. That needs a model that can run Python on the same
  computer. A new calculation should use `em_lab`.
- **These files are the only thing that the app writes for the model**, and only when it asks for them. A plot that is different
  gets a file of its own, so that a script can compare two designs. Each file says which design it is of.

`PlotExport` in `engine/sim_report/src/export.rs` has all three: `to_summary_text`, `points_text` and `to_json`. The button in the
corner of each plot copies the same data for people, and the table for a spreadsheet is made from it too. JSON is the
full format, as the others can be made from it, but not the other way round.

## What the user and the solvers do

A model only hears something when a tool answers. So this is what it can count on, and how it finds out.

**The state, not a list of events.** An event that nobody listened to is lost, but the state can always be read. `wait_for`
answers at once if what it waits for is already so, and otherwise as soon as it is.

**The app remembers what the model saw last**, and compares with that. So nothing is missed between two calls, and the model has no
number to keep and hand back, which small models get wrong. A change that was undone in between isn't told.

### Solvers

Each solver of the open page is in one of these states. `look`, `open_tab`, `read_plot`, `export_plot` and `wait_for` end with them:

| State | Says |
| --- | --- |
| **not started** | It has no results. 3D only runs when the user starts it |
| **running**, or **paused** | How far it is, and if it is for another design than the one on the page |
| **done** | The results are of the design on the page |
| **outdated** | The results are of a design before, and what was changed since |
| **failed** | Why |
| **can't run** | Why the design on the page isn't possible |

`wait_for` with a solver ends when that one is done, has failed or can't run, or when a run ends that was going.

### What the user did

`wait_for` without a solver ends when one of these is different from what the model saw last:

- the value of a field, a list or a checkbox,
- the page or tab that is open,
- the state of a solver.

The answer has each change from and to, such as `"Z0 target": 50.0 Ω → 90.0 Ω`, and the rows of the page that are different now, which
includes the results. Three rules keep it useful:

- **Only what is finished.** Nothing is told while a mouse button is down or a value was changed in the last second. A drag is one
  change. Solvers that follow the design by themselves are waited for too, so that the results fit the change.
- **The result, not the click.** "3D: running" also holds if it was started in another way.
- **Only the open page**, nothing outside of the window, and nothing is written down.

### It always answers in time

Programs give up on a tool that takes too long, often after a minute. So `wait_for` answers "Not yet" after 30 seconds, or up to 50 if
asked, with the state as it is, and the model can call it again. The other tools can be used in the meantime. Once the model has ended
its turn, it hears nothing until the user writes again.

### Where it comes from

Changes are found by comparing two [outlines](#the-outline), so a page needs nothing for them. egui can't know about solvers. Those are
reported by the code that runs them, `Following` and `Lazy3d` in `engine/design_runs`, with `report_solver` from
`engine/visualiser_ui/src/solver_report.rs`. So a page that uses these has nothing to do either. Transmission Line and Via do.
These report themselves, in a line or two where they are drawn:

| Page | Solver | Done means |
| --- | --- | --- |
| Via | Optimiser | It has found its best design |
| Phased Array 3D | 3D | The pattern has settled |
| PCB Import | Impedance | The profile is of the chosen trace, with the settings and the stackup of now |
| Tests | Tests, or 2D and 3D on their own tabs | They have run. If they passed is in the table |

"Build & Mesh" of PCB Import doesn't report. It only makes the mesh, and the app stands still until it is there.

A report also says whether the solver is quick, and which button starts it. Quick ones are waited for after each change. Only the
user starts the others.

### What a trial of it showed

In December 2026, Haiku got four tasks on apps without a window, with a script that did what a user might do:

| Task | What the script did | Result |
| --- | --- | --- |
| **Guide me to a 90 Ω pair, and check it in 3D** | Set the target to 95 Ω first | It saw the 95 and asked for 90, then led on to 90.0 Ω in 2D and 92.0 Ω in 3D |
| **Tell me when 3D is done, and if 2D agrees** | Changed the width while 3D ran | It said that the result is of the old width, asked for another run, and compared that one |
| **For how long is the TDR more than 5 % off? Use Python** | Nothing | Right, with three calls and a script of its own |
| **Tell me what each change did** | Changed the antipad of a via twice | Named both changes and their effect with the right numbers. It chose the best one by the middle of the TDR, although S11 and S21 were better with another |

The last one is still open: [the page doesn't say what a good via is](#what-the-pages-didn-t-say). Three things in the tools got in its way,
and are changed. No model has tried them since:

- **`about` was used like `grep`**, as in `Z0|Loss`, and found nothing. It takes that now.
- **"3D is now done" didn't say that it had just run.** The change is now told from and to, such as "3D: not started → done".
- **"Run 3D" can't be found while 3D runs**, as the button is then called "Cancel 3D". The error now has the states of the solvers.

### What builds on it

- **[`guide`](#one-step-after-the-other)** leads the user through steps, which each wait for a value or a solver.
- **[`propose`](#values-that-the-user-applies)** fills in values that the user then applies.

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
- **The user is in charge.** The card has Back, Skip and Stop. After Back, a step waits for Next, as it is mostly done
  already. The guide never presses or changes anything.
- **Later steps can name what isn't there yet**, such as the fields that only a pair has. If the control of a step
  isn't on the page when it is its turn, the card says so. The model hears it once, after 3 seconds, with what the user
  changed, such as the page. So it can send better steps.

`guide` answers like `wait_for`: when the user is through, has stopped, or can't go on, and otherwise with "Not yet"
and the step that they are at. While a guide is on, `wait_for` waits for its end and not for each change. A new guide
takes the place of the old one.

The card isn't in what `look` shows, as the model wrote it. `look` says which step the user is at.

In a trial, Haiku led a pretend user to a 90 Ω pair, to a coplanar line and through a change to a via:

- **It used `guide` by itself**, with one to four steps at a time, and needed two or three guides for each task.
- **It can't know names that it hasn't seen.** It asked for "Z0 target" after the step that makes a pair, where the field
  is "Zdiff target". It heard that and sent the right name. The tool now tells it to end a guide at such a step.
- **It knew what to do when the user did something else.** One pressed Stop, and it asked if they want to go on. One opened
  another page, and it brought them back. For that it had to `look` first, so the answer now says what was opened.

## Values that the user applies

With `propose`, the model sends the new values, and a card shows them beside those on the page. Nothing changes until the
user presses a button:

| Button | Does |
| --- | --- |
| Apply | Sets one control after the other, as the user would |
| Apply and run 3D | Presses "Run 3D" after that. It is there if the page has that button, and is "Apply and optimise" in the Optimiser. Only the user can start a long run |
| Dismiss | Closes the card |
| Undo | Brings back what was there before Apply, also what the user changed since |

- **It sets the controls themselves**, so their limits and units hold, and no page needs a list of its settings. A change
  can also press a button such as "Find S", but only on a page where Undo can take that back, and never one that starts a solver.
- **What can't work is refused before the user sees it**: a control that isn't there, a number out of its range or in another unit.
  A control may only be missing if a change before it can bring it, such as the choice of a pair.
- **If a change doesn't take, it stops there.** The card and the model hear which one, and Undo still takes back the rest.
- **Undo is exact.** Some values follow others until somebody edits them, such as the width of the top of a trace. To set the old
  number again would not make it follow again. So a page hands out a copy of its design, with `keep_state` in
  `engine/visualiser_ui/src/kept_state.rs`. What isn't in that goes back through its control.
- **There is one card**: a new proposal or guide takes the place of the one before, and its Undo with it.

`propose` answers when the user has decided and the quick solvers are done, with what is different then. Otherwise it
answers "Not yet", like `wait_for`.

In a trial, Haiku filled in three designs for a pretend user, and all came out right:

- **A pair with 90 Ω**: it chose the pair first, and then sent the target, the width and "Find S" together. The user started
  3D from the card.
- **A coplanar line on a stackup of the user**, with seven values at once. The user dismissed it at first. It asked how to
  go on, and didn't just send it again.
- **Two antipads of a via**: the user took the first one back with Undo. It noticed that, and tried the other size.

It put "Run 3D" into the changes once, was told that the card has a button for that, and sent the rest. The help of the
tool now says so.

### What more trials showed

Haiku then got five tasks on three pages, and three of them again after the changes:

| Task | Result |
| --- | --- |
| **How do I even use this?** A 90 Ω pair for USB, on the stackup of a board house | Right, with two proposals |
| **Improve my via, and teach me how** | At first the step "Optimise" was over before the user pressed it. Then right: S11 went from -9.6 to -14.5 dB |
| **Compare two drills, in Python** | Right both times. At first, the second file replaced the first |
| **Steer an antenna array, and compare two tapers** | Right, but it had to find the side lobes among the points of the plot |
| **A 100 Ω stripline, checked in 3D** | Right. It had to try twice, as it couldn't see what is in a closed list |

What got in the way, and is changed:

- **The Optimiser and the antenna didn't report how they are doing**, so nobody could wait for them.
- **A control on another tab was just "not there".** The answer now names the tab that it was on.
- **"Taper:" is a text beside two buttons**, and was taken for a control. The answer now shows the buttons.
- **A choice of two buttons, such as "2.5D" and "3D"**, didn't go back with Undo.

After that, the assistant could [read closed lists](#what-is-in-a-closed-list), and all pages reported their solvers. Seven more trials
with Haiku:

| Task | Result |
| --- | --- |
| **A 100 Ω stripline** | Right. First with five proposals, as it built the layers one by one. With the setups in a list, two were enough |
| **Is the pair on my board 100 Ω?** On PCB Import | Right: about 98 Ω, but 83 Ω at the via |
| **Do the 2D tests pass here?** On Tests | Right, but it didn't notice a second run that had the same results. Now it does |
| **Make the antipads of my via square** | It said that a single via has no such choice, and changed nothing |
| **Try the other antipad shape of a pair** | Right: "slot" instead of "round", and S11 went from -18.2 to -18.8 dB |

What came up:

- **The button with the setups** only had the name of the setup, so nobody could tell that there are others. It is a list called "Setup"
  now, also for screen readers.
- **A quick run with the same results looks like no run.** The assistant counts them now.
- **A setup can rename a control**: "Z0 target" is "Zdiff target" for a pair. If both are in one proposal, it stops halfway, and says so.
- **The table of the tests has no errors in numbers**, only how many checks passed. To find the worst one, each test has to be opened.

## What a page has to do

This helps screen readers and tests as much as the assistant:

1. **Every input has a name**: `labelled_by` the label beside it, or else `accessible_name`. `egui_kittest` checks that in the
   tests of each page.
2. **An icon alone has a name in words**, which says what it acts on: "Move L1 down". The check above accepts the icon itself as
   a name. So `engine/workbench_app/tests/assistant.rs` opens every tab of the app, and fails if a control has no name, or if two
   buttons or checkboxes of a panel share one. A number without a name fails too, although egui calls it after its unit.
   The test only sees what shows with the first design. Another one there checks that every closed list can be read.
3. **A setting has a help text that says what it does**, and what a larger or smaller value changes. `setting_row` in
   `engine/visualiser_ui/src/ui/settings.rs` asks for one, and gives the control its name too. No test checks this,
   and some settings of the workbenches still have none.
4. **What is drawn by hand has a name and says what it shows.** The large views do: the 3D scene, the design preview, the 2D
   fields, the board, the hatched planes, the plots and the charts of the profiler. `describe_view` in
   `engine/visualiser_ui/src/ui/describe.rs` does it, and the test of each page looks for large views without a name.
5. **A solver reports its state**, see [above](#where-it-comes-from).
6. **A page keeps its design** with one line, `keep_state`, at the start of its `ui`, so that
   [Undo](#values-that-the-user-applies) is exact. Transmission Line and Via do.
7. **A plot has its sections, helper lines and context** in its `PlotExport`. Missing are the context
   of the mesh comparison in Tests, and all of the lumped load there and of the memory plot of the profiler.

## The guides

Help texts say what each control is, but not where to start. So each page gets a short guide, for people first:

- **What the page is for**, and what it can't do.
- **The usual steps**, from opening it to a result.
- **How to read the results**, and what to do if they look wrong.
- **When to use `em_lab` instead.**

One more has the words that a beginner may not know, such as impedance, stackup and TDR.

**They are pages of this website**, in a new section "Using the app", and are also built into the program. So there is one
text for three readers: people, the assistant, and models that can only read the web.

**A test keeps them true.** Names of controls are in bold, and a headless test looks each of them up on its page. When a button
is renamed, the guide that still has the old name fails.

## How it fits together

```text
 the user's model ── MCP over stdio ──► workbench_app mcp ── local socket ──► the running app
                                          guides                                outline, plots, ring, tabs, picture
```

- **`workbench_app mcp`** has no window. The model's program starts and ends it. The prototype
  speaks the little of MCP that tools need by itself, and `rmcp` is the plan. It answers `read_guide` itself, and passes
  everything else on.
- **The app does the rest.** A new crate, `app_assistant`, has the outline and the tools. `InspectionPlugin` from the
  `egui_inspection` crate gives it the tree and the pictures, and wakes the app up if its window is hidden. It is called
  directly, without the port that it can open.
- **The outline is a plain function** from an AccessKit tree to text, so it is tested without a window, GPU or model.
- **They find each other through a small file** in the user's home folder, with the port and a random key, which the app
  writes when the switch is turned on. So no port has to be free or typed in, and the order in which the two start
  doesn't matter. Not in `AppData`, as programs from the Microsoft Store see a copy of their own there.
  With two windows of the app, the one that was switched on last is used.

### What keeps it safe

- **The app listens only on this computer, and only to who has the key.** A website can reach local ports too, but can't read
  the file.
- **The app itself has no more than the tools above.** Even a program with the key can't press a button or change a value. The only
  files that it writes are the plots, in a folder of their own.
- **Text from a board is data.** A net or file can have any name, also one that reads like an instruction. The outline puts
  them in quotes, and the introduction says what those are. That lowers the risk, but doesn't remove it: a model may have other
  tools, such as a shell, and the app can't know what it does with those. So the window says to be careful with boards from
  strangers.

## How it is tested

Nearly all of it is tested without a window, a socket or a model, so each part can start with a test that fails:

| Part | The test calls | With |
| --- | --- | --- |
| **Outline** | the function from a tree to text | the tree of a page in `egui_kittest`, which is the same one that the app gives to a screen reader |
| **Tools** | `look`, `point_at` and the others, as functions | a page in `egui_kittest`. After `point_at`, the ring is there in the next frame, and nothing in the design has changed |
| **MCP** | the server, as a client | both ends of `rmcp` in one process, joined in memory. The app is a fake with fixed answers |
| **Connection** | `workbench_app mcp`, as a program | an app that runs in the test, without a window. The key is wrong, the app is closed, the switch is off |
| **Usefulness** | the ten questions of the last step, by hand | a real model, as its answers differ each time |

- **The outline comes first**, as everything else sends its text, and a mistake in it misleads the model without a sign. Its first
  test is the table with the impedance on the Transmission Line page, which reads from the right today.
- **Tests compare the text**, not pictures. So a change of a page shows up as a few changed lines that can be read.
- **Most pages need a GPU to be created**, also when nothing is rendered. Those tests are named `gpu_` and don't run on CI. So
  the rules of the outline have tests of their own, on small layouts that need none.

## In the browser

A web page can't be an MCP server, so this is only for the desktop app. In the browser, the Docs button leads to the same
guides, and a model that can read the web can be given their address.

[WebMCP](https://github.com/webmachinelearning/webmcp) would let a page offer tools to the browser's own model. As of December
2026, only Chrome has it, as a trial. The outline and tools don't depend on how they are called, so they could be offered
that way later.

### Screen readers in the browser

They get nothing today, and neither do browser agents that read the page. egui makes the same tree as on the desktop, but the web part
of eframe drops it, and a browser only knows HTML elements. So something has to keep invisible elements over the canvas that
match the tree. No setting of eframe does that.

[`egui-web-accesskit`](https://github.com/Spodeian/egui-web-accesskit) does, as a plugin for egui. **It is left for later**, and
hasn't been tried here. What its docs and parts of its code say, as of December 2026:

| For it | Against it |
| --- | --- |
| Version 0.37.7 is for egui 0.37 | Newer fixes are only in the version for egui 0.38 |
| Clicks, focus, text fields and dialogs work too, not only reading | From November 2026, with one maintainer |
| It has tests in three browsers | No results with a real screen reader are written down |
| It can wait until somebody turns it on. A page can't tell if a screen reader runs | No limit on how often it updates was found, and a running simulation changes numbers in every frame |

To try it: only in the web build, with the exact version, and behind a button. Then measure the size of the download and the time
per frame while a simulation runs, and use each page with NVDA or Narrator.

## Why not something else

| Instead | Why not |
| --- | --- |
| **`egui_mcp` as it is** | Made for developers: it has to be installed on its own, and can press everything. It also leaves out the help texts, which are what a beginner needs. No guides |
| **The app as an MCP server over HTTP** | Without the second process, but Claude Desktop only starts local servers as programs, and a model's program that starts before the app finds nothing. Worth adding if somebody needs it: Open WebUI only takes HTTP |
| **A chat inside the app** | It would need keys, a choice of models and a chat window. The user already has all three |
| **Tools that press and type by themselves** | Beginners learn less, a small model makes mistakes, and there was no undo. [`propose`](#values-that-the-user-applies) leaves the last word to the user |
| **Only a website with guides** | Needed anyway, and one of the steps. But it doesn't know what is on the screen |

## Steps

Each is of use without the next, and starts with [its test](#how-it-is-tested):

1. **Names.** Done, with the help texts that [the trial](#what-the-first-trial-showed) missed.
2. **The outline** in `app_assistant`, with the text of each page kept beside its test. Reading those shows what a page
   doesn't say yet.
3. **The tools**, as functions that a test calls.
4. **Guides.** Write one for each page and one for the words, with the test for the names of controls. Add them to the website.
5. **The connection**: `workbench_app mcp`, the file with the key, and the Assistant window.
6. **Try it** with ten questions that a beginner would ask, on one small local model and one large one. Write down the
   questions and what a good answer has in it, to try them again after changes.

It works if somebody who has never seen the app gets a line to 50 Ω with only the help of a local model.

## Open questions

- **Should the app remember that the switch is on?** It saves nothing today on the desktop, not even the theme. Without that,
  the switch has to be turned on after every start.
- **Which local model is the smallest that has to work?** That decides how short the outline has to be.
- **Is a picture worth it?** Many small models can't see. It could wait until somebody misses it.
